"""Owner-scoped reads and transaction-bound PostgreSQL snapshot publication."""
from __future__ import annotations

import asyncio
import json
from functools import lru_cache

from pydantic import ValidationError
from sqlalchemy import create_engine, func, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import SQLAlchemyError

from app.core.config import settings
from app.models.project import Project
from app.models.project_snapshot import ProjectSnapshot
from app.services.project_snapshots import (
    SnapshotConfigurationError, SnapshotValidationError, SourceSnapshot,
    _validated_manifest, prepare_snapshot,
)

MAX_STORED_BYTES = 22_000_000
# Dedicated transaction advisory lock for the global and per-owner byte budgets.
QUOTA_LOCK = 619467235877032114


class SnapshotQuotaExceeded(ValueError):
    """The encoded snapshot exceeds an upload or storage allowance."""


@lru_cache(maxsize=1)
def _reader():
    url = make_url(settings.database_url)
    if url.get_backend_name() != "postgresql":
        raise SnapshotConfigurationError("PostgreSQL snapshot storage requires PostgreSQL")
    query = dict(url.query)
    ssl = query.pop("ssl", None)
    if ssl is not None:
        if "sslmode" in query and query["sslmode"] != ssl:
            raise SnapshotConfigurationError("Conflicting PostgreSQL SSL modes")
        query["sslmode"] = ssl
    return create_engine(
        url.set(drivername="postgresql+psycopg", query=query),
        hide_parameters=True,
        pool_size=2, max_overflow=0, pool_timeout=5, pool_pre_ping=True,
        connect_args={"connect_timeout": 5},
    )


def _owned(owner, project, *columns):
    return select(*columns).select_from(ProjectSnapshot).join(
        Project, Project.id == ProjectSnapshot.project_id,
    ).where(Project.id == project, Project.user_id == owner)


def _prepared_manifest(snapshot_id, manifest, sha256):
    expected = _validated_manifest(manifest, snapshot_id)
    if expected.sha256 != sha256:
        raise SnapshotValidationError("Snapshot metadata checksum mismatch")
    return expected


def _active_query(owner, project):
    # The outer join distinguishes a new project from a dangling publication
    # pointer. Legacy pointers must be reconciled before enabling this backend.
    return select(
        Project.snapshot_publication_id, ProjectSnapshot.manifest, ProjectSnapshot.sha256,
    ).outerjoin(ProjectSnapshot, (ProjectSnapshot.project_id == Project.id)
                & (ProjectSnapshot.id == Project.snapshot_publication_id)).where(
        Project.id == project, Project.user_id == owner,
    )


def _active_manifest(row):
    if row is None or row[0] is None:
        return None
    if row[1] is None:
        raise SnapshotValidationError("Published snapshot is missing from PostgreSQL storage")
    return _prepared_manifest(*row)


def read_manifest(owner, project):
    try:
        with _reader().connect() as db:
            return _active_manifest(db.execute(_active_query(owner, project)).one_or_none())
    except (SQLAlchemyError, ImportError) as exc:
        raise SnapshotConfigurationError("PostgreSQL snapshot storage is unavailable") from exc


def list_versions(owner, project):
    try:
        with _reader().connect() as db:
            return set(db.scalars(_owned(owner, project, ProjectSnapshot.id)))
    except (SQLAlchemyError, ImportError) as exc:
        raise SnapshotConfigurationError("PostgreSQL snapshot storage is unavailable") from exc


def decode_sources(snapshot_id, metadata, sha256, payload):
    expected = _prepared_manifest(snapshot_id, metadata, sha256)
    if not 0 < len(payload) <= MAX_STORED_BYTES:
        raise SnapshotValidationError("Stored snapshot exceeds the payload limit")
    try:
        files, actual = prepare_snapshot(SourceSnapshot.model_validate_json(payload))
    except (ValidationError, UnicodeError):
        raise SnapshotValidationError("Stored snapshot payload is invalid") from None
    if (actual.sha256, actual.file_count, actual.total_bytes, actual.asset_paths) != (
        expected.sha256, expected.file_count, expected.total_bytes, expected.asset_paths,
    ):
        raise SnapshotValidationError("Snapshot checksum mismatch")
    return [(path.as_posix(), data.decode("utf-8")) for path, data in files]


def read_sources(owner, project, snapshot_id):
    query = _owned(owner, project, ProjectSnapshot.manifest, ProjectSnapshot.sha256,
                   ProjectSnapshot.payload).where(ProjectSnapshot.id == snapshot_id)
    try:
        with _reader().connect() as db:
            row = db.execute(query).one_or_none()
    except (SQLAlchemyError, ImportError) as exc:
        raise SnapshotConfigurationError("PostgreSQL snapshot storage is unavailable") from exc
    if row is None:
        raise SnapshotValidationError("Snapshot is unavailable")
    return decode_sources(snapshot_id, *row)


def encode_snapshot(prepared):
    files, manifest = prepared
    return json.dumps({
        "files": [{"relative_path": path.as_posix(), "content": data.decode("utf-8")} for path, data in files],
        "asset_paths": list(manifest.asset_paths),
    }, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


async def stage_snapshot(db, project, current, prepared, encoded):
    """Stage source in the caller's locked project transaction."""
    _, manifest = prepared
    if current and (current.sha256, current.total_bytes, current.file_count, current.asset_paths) == (
        manifest.sha256, manifest.total_bytes, manifest.file_count, manifest.asset_paths,
    ):
        existing = (await db.execute(_owned(
            project.user_id, project.id, ProjectSnapshot.manifest, ProjectSnapshot.sha256, ProjectSnapshot.payload,
        ).where(ProjectSnapshot.id == current.snapshot_id))).one_or_none()
        if existing is None:
            raise SnapshotValidationError("Published snapshot is unavailable")
        await asyncio.to_thread(decode_sources, current.snapshot_id, *existing)
        return current
    owner_limit = settings.project_snapshot_owner_quota_bytes
    global_limit = settings.project_snapshot_global_quota_bytes
    if db.get_bind().dialect.name != "postgresql" or not owner_limit or not global_limit or owner_limit > global_limit:
        raise SnapshotConfigurationError("PostgreSQL snapshot storage quota is not configured")
    if len(encoded) > MAX_STORED_BYTES:
        raise SnapshotQuotaExceeded("Encoded snapshot exceeds the storage limit")

    await db.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": QUOTA_LOCK})
    totals = select(
        func.coalesce(func.sum(ProjectSnapshot.stored_bytes), 0),
        func.coalesce(func.sum(ProjectSnapshot.stored_bytes).filter(Project.user_id == project.user_id), 0),
    ).select_from(ProjectSnapshot).join(Project, Project.id == ProjectSnapshot.project_id)
    global_bytes, owner_bytes = (await db.execute(totals)).one()
    if global_bytes + len(encoded) > global_limit or owner_bytes + len(encoded) > owner_limit:
        raise SnapshotQuotaExceeded("Source snapshot storage quota is exhausted")

    db.add(ProjectSnapshot(
        project_id=project.id, id=manifest.snapshot_id, sha256=manifest.sha256,
        stored_bytes=len(encoded), payload=encoded, manifest={
            "snapshot_id": str(manifest.snapshot_id), "sha256": manifest.sha256,
            "file_count": manifest.file_count, "total_bytes": manifest.total_bytes,
            "asset_paths": list(manifest.asset_paths),
        },
    ))
    project.snapshot_publication_id = manifest.snapshot_id
    return manifest
