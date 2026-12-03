"""Bounded, user-owned, read-only source snapshots from browser folder picks.

No shell commands, AI calls, network fetching or user-selected server paths occur
here. A snapshot is immutable once written; the active pointer is atomic.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field

from app.core.config import settings
from app.services.snapshot_publication import (
    atomic_text, begin_publication, finish_publication, fsync_directory,
    read_pending, require_no_pending, safe_project_directory,
)
from app.services.workspace import (
    EXCLUDED_DIRECTORIES,
    LANGUAGE_BY_EXTENSION,
    SENSITIVE_FILENAMES,
    SENSITIVE_SUFFIXES,
)


MAX_SNAPSHOT_FILES = 1_000
MAX_SNAPSHOT_BYTES = 20 * 1024 * 1024
MAX_FILE_BYTES = 1_000_000
MAX_DEPTH = 12

_SKIP_DIRECTORIES = EXCLUDED_DIRECTORIES | {
    ".svn", ".hg", ".next", ".nuxt", "coverage", "vendor", "target",
    ".config", ".idea", ".vscode", ".terraform", ".local", "tmp",
}
_SKIP_FILENAMES = SENSITIVE_FILENAMES | {
    ".env", ".npmrc", ".pypirc", ".netrc", "secrets.json",
    "credentials.json", "service-account.json", "docker-compose.override.yml",
}
_SKIP_SUFFIXES = SENSITIVE_SUFFIXES | {
    ".p12", ".pfx", ".jks", ".keystore", ".sqlite", ".db",
}
_SUSPICIOUS = re.compile(
    r"(?:^|\r?\n)[ \t]*-----BEGIN [A-Z ]*PRIVATE KEY-----|"
    r"authorization\s*[:=]\s*bearer\s+[A-Za-z0-9_+./=-]{18,}|"
    r"(?:aws_secret_access_key|api[_-]?key|password|access[_-]?token)\s*[:=]\s*"
    r"(['\"])[A-Za-z0-9_+\-/=]{18,}\1|"
    r"(?:aws_secret_access_key|api[_-]?key|password|access[_-]?token)\s*[:=]\s*"
    r"(?:sk-[A-Za-z0-9_-]{18,}|ghp_[A-Za-z0-9]{18,}|AKIA[A-Z0-9]{16})(?![A-Za-z0-9_])",
    re.IGNORECASE | re.MULTILINE,
)


class SnapshotValidationError(ValueError):
    """The candidate snapshot is not safe to store."""


class SnapshotConfigurationError(RuntimeError):
    """The dedicated server snapshot directory is missing or unsafe."""


class SourceFile(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    relative_path: str = Field(min_length=1, max_length=1024)
    content: str


class SourceSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    files: list[SourceFile] = Field(
        min_length=1,
        max_length=MAX_SNAPSHOT_FILES,
    )

    asset_paths: list[str] = Field(
        default_factory=list,
        max_length=1000,
    )


@dataclass(frozen=True)
class SnapshotManifest:
    snapshot_id: UUID
    file_count: int
    total_bytes: int
    sha256: str
    asset_paths: tuple[str, ...] = ()


def _safe_path(relative_path: str) -> PurePosixPath:
    if "\\" in relative_path or ":" in relative_path or "\x00" in relative_path:
        raise SnapshotValidationError("Source path contains an unsafe character")
    path = PurePosixPath(relative_path)
    if path.is_absolute() or len(path.parts) > MAX_DEPTH or not path.parts:
        raise SnapshotValidationError("Invalid source path")
    if any(
        part in {"", ".", ".."} or part.startswith(".") or
        part.casefold() in _SKIP_DIRECTORIES
        for part in path.parts[:-1]
    ):
        raise SnapshotValidationError("Unsafe source directory")
    name = path.name.casefold()
    if (
        name.startswith(".") or name in _SKIP_FILENAMES or
        "secret" in name or "credential" in name or "private_key" in name or
        any(name.endswith(suffix) for suffix in _SKIP_SUFFIXES) or
        (
            path.suffix.casefold() not in LANGUAGE_BY_EXTENSION
            and path.name not in {"go.mod", "go.sum"}
        ) or
        name.endswith((".min.js", ".min.css"))
    ):
        raise SnapshotValidationError("Sensitive or unsupported source filename")
    return path


def _prepare(snapshot: SourceSnapshot) -> tuple[list[tuple[PurePosixPath, bytes]], SnapshotManifest]:
    seen: set[str] = set()
    files: list[tuple[PurePosixPath, bytes]] = []
    total = 0
    digest = hashlib.sha256()
    for item in snapshot.files:
        path = _safe_path(item.relative_path)
        canonical = path.as_posix().casefold()
        if canonical in seen:
            raise SnapshotValidationError("Duplicate source filename")
        seen.add(canonical)
        if "\x00" in item.content or _SUSPICIOUS.search(item.content):
            raise SnapshotValidationError(
                f"Source file {path.as_posix()} contains binary data or suspected credentials"
            )
        data = item.content.encode("utf-8")
        if len(data) > MAX_FILE_BYTES:
            raise SnapshotValidationError("A source file exceeds the per-file size limit")
        total += len(data)
        if total > MAX_SNAPSHOT_BYTES:
            raise SnapshotValidationError("Codebase exceeds the snapshot size limit")
        files.append((path, data))
    files.sort(key=lambda entry: entry[0].as_posix())
    if any(parent.as_posix().casefold() in seen for path, _ in files for parent in path.parents):
        raise SnapshotValidationError("A source file is also a parent directory")

    asset_paths = tuple(sorted(
        _safe_svg_path(path).as_posix()
        for path in snapshot.asset_paths
    ))

    if len({path.casefold() for path in asset_paths}) != len(asset_paths):
        raise SnapshotValidationError("Duplicate SVG asset path")
    
    for path, data in files:
        digest.update(path.as_posix().encode("utf-8"))
        digest.update(b"\x00")
        digest.update(hashlib.sha256(data).digest())
    return files, SnapshotManifest(
        uuid4(),
        len(files),
        total,
        digest.hexdigest(),
        asset_paths,
    )


def _safe_svg_path(relative_path: str) -> PurePosixPath:
    if "\\" in relative_path or ":" in relative_path or "\x00" in relative_path:
        raise SnapshotValidationError("Unsafe SVG path")

    path = PurePosixPath(relative_path)

    if (
        path.is_absolute()
        or len(path.parts) > MAX_DEPTH
        or not path.parts
        or path.suffix.casefold() != ".svg"
        or any(
            part in {"", ".", ".."}
            or part.startswith(".")
            or part.casefold() in _SKIP_DIRECTORIES
            for part in path.parts
        )
    ):
        raise SnapshotValidationError("Invalid SVG asset path")

    if any(
        word in path.name.casefold()
        for word in ("secret", "credential", "private_key")
    ):
        raise SnapshotValidationError("Sensitive SVG filename")

    return path


def _validated_manifest(data: object, expected_snapshot_id: UUID) -> SnapshotManifest:
    """Parse untrusted on-disk metadata into one bounded manifest."""
    if not isinstance(data, dict):
        raise SnapshotValidationError("Snapshot manifest is invalid")
    try:
        raw_snapshot_id = data["snapshot_id"]
        raw_file_count = data["file_count"]
        raw_total_bytes = data["total_bytes"]
        raw_sha256 = data["sha256"]
        raw_asset_paths = data.get("asset_paths", [])
    except KeyError as exc:
        raise SnapshotValidationError("Snapshot manifest is invalid") from exc

    if (
        not isinstance(raw_snapshot_id, str)
        or type(raw_file_count) is not int
        or type(raw_total_bytes) is not int
        or not isinstance(raw_sha256, str)
        or not isinstance(raw_asset_paths, list)
        or any(not isinstance(path, str) for path in raw_asset_paths)
    ):
        raise SnapshotValidationError("Snapshot manifest is invalid")
    try:
        manifest_snapshot_id = UUID(raw_snapshot_id)
    except ValueError as exc:
        raise SnapshotValidationError("Snapshot manifest identifier is invalid") from exc
    if manifest_snapshot_id != expected_snapshot_id:
        raise SnapshotValidationError("Snapshot manifest identifier mismatch")
    if not 1 <= raw_file_count <= MAX_SNAPSHOT_FILES:
        raise SnapshotValidationError("Snapshot manifest file count is invalid")
    if not 0 <= raw_total_bytes <= MAX_SNAPSHOT_BYTES:
        raise SnapshotValidationError("Snapshot manifest size is invalid")
    if re.fullmatch(r"[a-f0-9]{64}", raw_sha256) is None:
        raise SnapshotValidationError("Snapshot manifest checksum is invalid")

    asset_paths = tuple(
        _safe_svg_path(path).as_posix()
        for path in raw_asset_paths
    )
    if (
        len(asset_paths) > 1000
        or len({path.casefold() for path in asset_paths}) != len(asset_paths)
    ):
        raise SnapshotValidationError("Snapshot manifest assets are invalid")
    return SnapshotManifest(
        manifest_snapshot_id,
        raw_file_count,
        raw_total_bytes,
        raw_sha256,
        asset_paths,
    )


def _storage_root(*, read_only: bool = False) -> Path:
    configured = settings.project_snapshot_directory
    if not configured or not Path(configured).is_absolute():
        raise SnapshotConfigurationError("PROJECT_SNAPSHOT_DIRECTORY must be an absolute private path")
    path = Path(configured)
    try:
        if path.is_symlink() or (getattr(path, "is_junction", None) and path.is_junction()):
            raise SnapshotConfigurationError("Snapshot storage cannot be a symlink or junction")
        if not read_only:
            path.mkdir(mode=0o700, parents=True, exist_ok=True)
        resolved = path.resolve(strict=True)
        if resolved != path.absolute() or not resolved.is_dir():
            raise SnapshotConfigurationError("Unsafe snapshot storage root")
        if os.name != "nt" and (resolved.stat().st_mode & 0o077):
            # Named Docker volumes can preserve permissions from an older
            # image. Tightening an owned storage directory is safe and keeps
            # an otherwise valid private volume usable after an upgrade.
            if not read_only:
                resolved.chmod(0o700)
            if resolved.stat().st_mode & 0o077:
                raise SnapshotConfigurationError(
                    "Snapshot storage must not be accessible by group or others"
                )
        return resolved
    except OSError as exc:
        raise SnapshotConfigurationError("Snapshot storage is unavailable") from exc


def _project_directory(user_id: UUID, project_id: UUID, *, read_only: bool = False) -> Path:
    return _storage_root(read_only=read_only) / str(user_id) / str(project_id)


def list_project_snapshot_ids(user_id: UUID, project_id: UUID) -> set[UUID]:
    """Enumerate only version directories belonging to this exact project."""
    if settings.project_snapshot_backend == "postgresql":
        from app.services.postgres_snapshots import list_versions
        return list_versions(user_id, project_id)
    directory = _project_directory(user_id, project_id)
    if not directory.exists():
        return set()
    if directory.is_symlink() or not directory.is_dir():
        raise SnapshotConfigurationError("Unsafe project snapshot directory")
    versions: set[UUID] = set()
    for entry in directory.iterdir():
        if entry.is_symlink() or (getattr(entry, "is_junction", None) and entry.is_junction()):
            raise SnapshotConfigurationError("Unsafe project snapshot entry")
        if not entry.is_dir():
            continue
        try:
            version_id = UUID(entry.name)
        except ValueError:
            continue
        if str(version_id) == entry.name:
            versions.add(version_id)
    return versions


def delete_project_snapshot_storage(user_id: UUID, project_id: UUID) -> None:
    """Delete only this project's private snapshot copies after link checks."""
    directory = _project_directory(user_id, project_id)
    if not directory.exists():
        return
    if directory.is_symlink() or not directory.is_dir():
        raise SnapshotConfigurationError("Unsafe project snapshot directory")
    for item in directory.rglob("*"):
        if item.is_symlink() or (getattr(item, "is_junction", None) and item.is_junction()):
            raise SnapshotConfigurationError("Unsafe project snapshot entry")
    shutil.rmtree(directory)


def prepare_snapshot(snapshot: SourceSnapshot):
    """Perform bounded payload validation before taking project write locks."""
    return _prepare(snapshot)


def stage_prepared_snapshot(user_id: UUID, project_id: UUID, prepared) -> SnapshotManifest:
    """Durably stage immutable source without replacing the active pointer."""
    files, manifest = prepared
    previous = read_snapshot_manifest(user_id, project_id)
    if (
        previous is not None and previous.sha256 == manifest.sha256 and
        previous.file_count == manifest.file_count and
        previous.total_bytes == manifest.total_bytes
    ):
        return previous
    project_directory = _project_directory(user_id, project_id)
    safe_project_directory(project_directory)
    project_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    version_directory = project_directory / str(manifest.snapshot_id)
    version_directory.mkdir(mode=0o700)
    try:
        for relative, data in files:
            destination = version_directory.joinpath(*relative.parts)
            destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with destination.open("xb") as destination_file:
                os.chmod(destination, 0o600)
                destination_file.write(data)
                destination_file.flush()
                os.fsync(destination_file.fileno())
        manifest_path = version_directory / "manifest.json"
        with manifest_path.open("x", encoding="utf-8") as metadata_file:
            os.chmod(manifest_path, 0o600)
            json.dump({
                "snapshot_id": str(manifest.snapshot_id),
                "file_count": manifest.file_count,
                "total_bytes": manifest.total_bytes,
                "sha256": manifest.sha256,
                "asset_paths": list(manifest.asset_paths),
            }, metadata_file)
            metadata_file.flush()
            os.fsync(metadata_file.fileno())
        for directory, _, _ in os.walk(version_directory, topdown=False):
            fsync_directory(Path(directory))
        for directory in (project_directory, project_directory.parent, project_directory.parent.parent):
            fsync_directory(directory)
    except BaseException:
        # The version has never been referenced by CURRENT or PostgreSQL.
        shutil.rmtree(version_directory)
        raise
    return manifest


def begin_snapshot_publication(user_id: UUID, project_id: UUID, previous: UUID | None, candidate: UUID) -> None:
    begin_publication(_project_directory(user_id, project_id), previous, candidate)


def resolve_snapshot_publication(user_id: UUID, project_id: UUID, committed: UUID | None) -> bool:
    directory = _project_directory(user_id, project_id)
    if read_pending(directory) is None:
        return False
    return finish_publication(directory, committed, lambda candidate: read_snapshot_sources(user_id, project_id, candidate))


def store_snapshot(user_id: UUID, project_id: UUID, snapshot: SourceSnapshot) -> SnapshotManifest:
    """Offline fixture utility. The authenticated upload route uses the DB protocol."""
    manifest = stage_prepared_snapshot(user_id, project_id, prepare_snapshot(snapshot))
    directory = _project_directory(user_id, project_id)
    require_no_pending(directory)
    atomic_text(directory / "CURRENT", str(manifest.snapshot_id))
    return manifest


def read_snapshot_manifest(user_id: UUID, project_id: UUID, *, read_only: bool = False) -> SnapshotManifest | None:
    if settings.project_snapshot_backend == "postgresql":
        from app.services.postgres_snapshots import read_manifest
        return read_manifest(user_id, project_id)
    project_directory = _project_directory(user_id, project_id, read_only=read_only)
    pointer = project_directory / "CURRENT"
    for directory in (project_directory.parent, project_directory):
        if directory.is_symlink() or (getattr(directory, "is_junction", None) and directory.is_junction()):
            raise SnapshotValidationError("Snapshot directory is invalid")
        if directory.exists() and not directory.is_dir():
            raise SnapshotValidationError("Snapshot directory is invalid")
    require_no_pending(project_directory)
    if pointer.is_symlink() or (getattr(pointer, "is_junction", None) and pointer.is_junction()):
        raise SnapshotValidationError("Snapshot pointer is invalid")
    if not pointer.exists():
        return None
    if not pointer.is_file():
        raise SnapshotValidationError("Snapshot pointer is invalid")
    snapshot_id = UUID(pointer.read_text(encoding="ascii").strip())
    snapshot_directory = project_directory / str(snapshot_id)
    if (
        snapshot_directory.is_symlink()
        or (
            getattr(snapshot_directory, "is_junction", None)
            and snapshot_directory.is_junction()
        )
        or not snapshot_directory.is_dir()
    ):
        raise SnapshotValidationError("Snapshot directory is invalid")
    manifest_path = snapshot_directory / "manifest.json"
    if not manifest_path.is_file() or manifest_path.is_symlink():
        raise SnapshotValidationError("Snapshot manifest is invalid")
    return _validated_manifest(
        json.loads(manifest_path.read_text(encoding="utf-8")),
        snapshot_id,
    )


def read_snapshot_sources(
    user_id: UUID, project_id: UUID, snapshot_id: UUID, *, read_only: bool = False,
) -> list[tuple[str, str]]:
    """Read a pinned immutable snapshot; refuse links and changed contents."""
    if settings.project_snapshot_backend == "postgresql":
        from app.services.postgres_snapshots import read_sources
        return read_sources(user_id, project_id, snapshot_id)
    root = _project_directory(user_id, project_id, read_only=read_only) / str(snapshot_id)
    if (
        root.is_symlink()
        or (getattr(root, "is_junction", None) and root.is_junction())
        or not root.is_dir()
    ):
        raise SnapshotValidationError("Snapshot directory is invalid")
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file() or manifest_path.is_symlink():
        raise SnapshotValidationError("Snapshot is unavailable")
    expected = _validated_manifest(
        json.loads(manifest_path.read_text(encoding="utf-8")),
        snapshot_id,
    )
    results: list[tuple[str, str]] = []
    digest = hashlib.sha256()
    total = 0
    for path in sorted(
        root.rglob("*"),
        key=lambda item: item.relative_to(root).as_posix(),
    ):
        if path == manifest_path:
            continue
        if (
            path.is_symlink()
            or (getattr(path, "is_junction", None) and path.is_junction())
        ):
            raise SnapshotValidationError("Snapshot contains an invalid entry")
        if path.is_dir():
            continue
        if not path.is_file():
            raise SnapshotValidationError("Snapshot contains an invalid entry")
        relative = path.relative_to(root)
        if any(
            part.is_symlink()
            or (getattr(part, "is_junction", None) and part.is_junction())
            for part in (root, *path.parents)
        ):
            raise SnapshotValidationError("Snapshot contains a symbolic link")
        safe = _safe_path(relative.as_posix())
        if path.stat().st_size > MAX_FILE_BYTES:
            raise SnapshotValidationError("Snapshot file limit exceeded")
        data = path.read_bytes()
        total += len(data)
        if total > MAX_SNAPSHOT_BYTES or len(results) >= MAX_SNAPSHOT_FILES:
            raise SnapshotValidationError("Snapshot limit exceeded")
        digest.update(safe.as_posix().encode("utf-8"))
        digest.update(b"\x00")
        digest.update(hashlib.sha256(data).digest())
        results.append((safe.as_posix(), data.decode("utf-8")))
    if (
        len(results) != expected.file_count or
        total != expected.total_bytes or
        digest.hexdigest() != expected.sha256
    ):
        raise SnapshotValidationError("Snapshot checksum mismatch")
    return results
