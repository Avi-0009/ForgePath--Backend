"""Authenticated browser-to-backend source transfer for user-owned projects."""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from typing import Annotated
from uuid import UUID

from app.api.dependencies import get_current_user
from app.core.config import settings
from app.db.session import get_db
from app.models.project import Project
from app.models.project_review_task import ProjectReviewTask, requires_bound_candidate_approval
from app.models.user import User
from app.services.project_snapshots import (
    MAX_SNAPSHOT_BYTES,
    SnapshotConfigurationError,
    SnapshotValidationError,
    SourceSnapshot,
    list_project_snapshot_ids,
    read_snapshot_manifest,
    prepare_snapshot,
    stage_prepared_snapshot,
    begin_snapshot_publication,
    resolve_snapshot_publication,
)
from app.services.snapshot_recovery import durable_io
from app.services.postgres_snapshots import SnapshotQuotaExceeded, encode_snapshot, stage_snapshot
from app.services.project_semantic_index import index_lifecycle_lock, remove_project_semantic_indexes
from app.services.project_patch_reconciliation import find_applied_patch_task_ids
from app.services.bound_patch_upload import parse_patch_precondition, verify_bound_patch_upload


router = APIRouter(prefix="/projects", tags=["Project Sources"])
logger = logging.getLogger(__name__)
MAX_REQUEST_BYTES = MAX_SNAPSHOT_BYTES + 1_000_000


async def _owned_project(db: AsyncSession, user_id: UUID, project_id: UUID, *, lock: bool = False) -> Project:
    query = select(Project).where(Project.id == project_id, Project.user_id == user_id)
    if lock:
        query = query.with_for_update().execution_options(populate_existing=True)
    result = await db.execute(query)
    project = result.scalar_one_or_none()
    if project is None or project.status == "archived":
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Project not found")
    return project


async def _resolve_failed_upload(db: AsyncSession, owner_id: UUID, project_id: UUID, journal_possible: bool) -> None:
    """Discard the failed transaction, then read the actual commit decision.

    A failed commit response can be ambiguous. Never restore a pointer based
    solely on an exception. Acquire locks in the same order as upload/deletion.
    If recovery cannot be proven, the durable journal stays for retry/startup.
    """
    try:
        await db.rollback()
        if journal_possible:
            try:
                row = (await db.execute(select(Project.snapshot_publication_id).where(
                    Project.id == project_id, Project.user_id == owner_id,
                ).with_for_update())).one_or_none()
                if row is not None:
                    async with index_lifecycle_lock:
                        await durable_io(resolve_snapshot_publication, owner_id, project_id, row[0])
            finally:
                await db.rollback()
    except Exception as exc:
        logger.warning("Snapshot publication recovery remains pending (%s)", type(exc).__name__)


@router.put("/{project_id}/snapshot", status_code=status.HTTP_201_CREATED)
async def upload_project_snapshot(
    project_id: UUID,
    request: Request,
    user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> dict:
    """Stage bounded source and publish only a confirmed PostgreSQL decision."""
    owner_id = user.id
    # Authenticate and authorize first, but do not lock a project or keep the
    # dependency's read transaction/connection during an untrusted slow upload.
    await _owned_project(db, owner_id, project_id)
    if not settings.project_snapshot_uploads_enabled:
        raise HTTPException(503, "Source snapshot uploads are temporarily unavailable. Try again later.")
    await db.rollback()
    declared_size = request.headers.get("content-length")
    if declared_size and (not declared_size.isdecimal() or int(declared_size) > MAX_REQUEST_BYTES):
        raise HTTPException(413, "Source upload exceeds the request limit")

    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > MAX_REQUEST_BYTES:
            raise HTTPException(413, "Source upload exceeds the request limit")
        body.extend(chunk)
    try:
        payload = SourceSnapshot.model_validate_json(body)
        prepared = await asyncio.to_thread(prepare_snapshot, payload)
    except (ValidationError, SnapshotValidationError, UnicodeError):
        raise HTTPException(422, "Source snapshot contains invalid or prohibited files") from None

    expected_snapshot = request.headers.get("x-forgepath-expected-snapshot-id")
    expected_snapshot_id = None
    if expected_snapshot and expected_snapshot != "missing":
        try:
            expected_snapshot_id = UUID(expected_snapshot)
        except ValueError:
            raise HTTPException(400, "Invalid expected snapshot identifier") from None

    patch_precondition = parse_patch_precondition(
        request.headers.get("x-forgepath-expected-patch"), expected_snapshot_id,
    )
    cleanup_pending = False
    journal_possible = False
    postgres_storage = settings.project_snapshot_backend == "postgresql"
    encoded = await asyncio.to_thread(encode_snapshot, prepared) if postgres_storage else None
    try:
        # Same lock ordering as project deletion: project row, then lifecycle.
        # Recheck ownership/archival state after the body is completely ready.
        project = await _owned_project(db, owner_id, project_id, lock=True)
        async with index_lifecycle_lock:
            # Reconcile any prior interrupted request using the locked DB row.
            if not postgres_storage:
                await durable_io(resolve_snapshot_publication, owner_id, project_id, project.snapshot_publication_id)
            current = await asyncio.to_thread(read_snapshot_manifest, owner_id, project_id)
            if expected_snapshot == "missing" and current is not None:
                raise HTTPException(409, "A snapshot already exists. Refresh the project before restoring.")
            if expected_snapshot_id is not None and (
                current is None or current.snapshot_id != expected_snapshot_id
            ):
                raise HTTPException(409, "The project snapshot changed before this update was uploaded")

            approved_tasks = (
                await db.execute(
                    select(ProjectReviewTask)
                    .where(
                        ProjectReviewTask.user_id == owner_id,
                        ProjectReviewTask.project_id == project_id,
                        ProjectReviewTask.patch_status == "approved",
                    )
                    .with_for_update().execution_options(populate_existing=True)
                )
            ).scalars().all()
            if patch_precondition is not None:
                await verify_bound_patch_upload(db, owner_id, project_id, current, approved_tasks,
                    ((source.relative_path, source.content) for source in payload.files), patch_precondition)
            applied_ids = find_applied_patch_task_ids(
                approved_tasks,
                ((source.relative_path, source.content) for source in payload.files),
            )
            if any(task.id in applied_ids and requires_bound_candidate_approval(task)
                   and (patch_precondition is None or task.id != patch_precondition[0]) for task in approved_tasks):
                raise HTTPException(409, "Synchronize the exact test-approved patch with its application precondition.")
            if patch_precondition is not None and patch_precondition[0] not in applied_ids:
                raise HTTPException(409, "The exact approved patch was not present in the submitted source.")

            if encoded is not None:
                manifest = await stage_snapshot(db, project, current, prepared, encoded)
            else:
                manifest = await durable_io(stage_prepared_snapshot, owner_id, project_id, prepared)
            previous_id = current.snapshot_id if current is not None else None
            if not postgres_storage and manifest.snapshot_id != previous_id:
                # Mark possible before the I/O: a disk error after atomic
                # replacement may still have created the durable journal.
                journal_possible = True
                await durable_io(begin_snapshot_publication, owner_id, project_id, previous_id, manifest.snapshot_id)
                project.snapshot_publication_id = manifest.snapshot_id

            applied_at = datetime.now(timezone.utc)
            for task in approved_tasks:
                if task.id in applied_ids:
                    task.patch_status = "applied"
                    task.applied_snapshot_id = manifest.snapshot_id
                    task.applied_at = applied_at

            project.status = "ready"
            # The decision UUID, project status and applied patches commit in
            # one transaction. No CURRENT or vector cleanup before this point.
            await db.commit()
            if journal_possible:
                if not await durable_io(resolve_snapshot_publication, owner_id, project_id, manifest.snapshot_id):
                    raise OSError("Committed snapshot publication journal is missing")
                journal_possible = False

            # Cleanup is best effort, only after committed publication.
            service = getattr(request.app.state, "workspace_indexing_service", None)
            try:
                if service is not None:
                    await durable_io(
                        remove_project_semantic_indexes, service, owner_id, project_id,
                        keep_snapshot_id=manifest.snapshot_id,
                    )
                    jobs = getattr(request.app.state, "project_index_jobs", None)
                    if jobs is not None:
                        await durable_io(jobs.prune, owner_id, project_id, keep_snapshot_id=manifest.snapshot_id)
                else:
                    cleanup_pending = len(await asyncio.to_thread(
                        list_project_snapshot_ids, owner_id, project_id,
                    )) > 1
            except Exception as exc:
                logger.warning("Obsolete semantic index cleanup remains pending (%s)", type(exc).__name__)
                cleanup_pending = True
    except asyncio.CancelledError:
        # Disk writes are drained by durable_io before releasing lifecycle
        # locks. Session teardown rolls back uncommitted DB state; if commit
        # was ambiguous, the journal remains for startup/next upload.
        raise
    except SnapshotQuotaExceeded as exc:
        await db.rollback()
        raise HTTPException(413, str(exc)) from None
    except HTTPException:
        await _resolve_failed_upload(db, owner_id, project_id, journal_possible)
        raise
    except Exception as exc:
        await _resolve_failed_upload(db, owner_id, project_id, journal_possible)
        logger.warning("Snapshot upload could not be confirmed (%s)", type(exc).__name__)
        raise HTTPException(503, "Snapshot upload could not be confirmed. Refresh the project or retry after recovery.") from None

    return {
        "project_id": str(project_id),
        "snapshot_id": str(manifest.snapshot_id),
        "file_count": manifest.file_count,
        "total_bytes": manifest.total_bytes,
        "sha256": manifest.sha256,
        "status": "ready",
        "index_cleanup_pending": cleanup_pending,
        "applied_patch_count": len(applied_ids),
        "applied_patch_task_ids": [str(task_id) for task_id in sorted(applied_ids, key=str)],
    }


@router.get("/{project_id}/snapshot")
async def get_project_snapshot(
    project_id: UUID,
    user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> dict:
    """Only disclose snapshot metadata after project ownership is verified."""
    await _owned_project(db, user.id, project_id)
    try:
        manifest = await asyncio.to_thread(read_snapshot_manifest, user.id, project_id)
    except (SnapshotConfigurationError, OSError, ValueError, KeyError):
        raise HTTPException(503, "Project snapshot is unavailable") from None
    if manifest is None:
        raise HTTPException(404, "Project snapshot not found")
    return {
        "project_id": str(project_id),
        "snapshot_id": str(manifest.snapshot_id),
        "file_count": manifest.file_count,
        "total_bytes": manifest.total_bytes,
        "sha256": manifest.sha256,
    }
