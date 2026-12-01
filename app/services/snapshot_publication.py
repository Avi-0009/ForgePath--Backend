"""Crash-recoverable filesystem projection of a PostgreSQL commit decision.

Protocol (under the project row and API lifecycle locks):
  stage and fsync immutable source; persist PENDING; commit the database's
  publication UUID with patch reconciliation; project CURRENT; clear PENDING.
A pending decision is never inferred from an exception or process-local state.
The caller resolves it using a fresh, locked database read.
"""
from dataclasses import dataclass
import json
import os
from pathlib import Path
from uuid import UUID, uuid4

PENDING_NAME = ".snapshot-publication-pending"


class PublicationError(OSError):
    """Snapshot publication cannot be verified safely."""


@dataclass(frozen=True)
class PendingPublication:
    previous: UUID | None
    candidate: UUID


def is_link(path: Path) -> bool:
    return path.is_symlink() or bool(getattr(path, "is_junction", lambda: False)())


def safe_project_directory(directory: Path) -> None:
    for path in (directory.parent, directory):
        if is_link(path) or (path.exists() and not path.is_dir()):
            raise PublicationError("Unsafe snapshot publication directory")


def fsync_directory(directory: Path) -> None:
    # Directory fsync is supported by local Linux filesystems. Windows process
    # interruption is supported; Windows power-loss durability is not promised.
    if os.name == "nt":
        return
    fd = os.open(directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_text(path: Path, value: str) -> None:
    if is_link(path) or (path.exists() and not path.is_file()):
        raise PublicationError("Unsafe snapshot publication file")
    temporary = path.parent / f".pub-{uuid4().hex[:12]}.tmp"
    try:
        with temporary.open("x", encoding="ascii", newline="\n") as file:
            os.chmod(temporary, 0o600)
            file.write(value)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
        fsync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def _read_uuid(value: str) -> UUID:
    try:
        result = UUID(value)
    except (ValueError, TypeError, AttributeError) as exc:
        raise PublicationError("Invalid snapshot publication identifier") from exc
    if str(result) != value:
        raise PublicationError("Noncanonical snapshot publication identifier")
    return result


def read_pointer(directory: Path) -> UUID | None:
    safe_project_directory(directory)
    pointer = directory / "CURRENT"
    if is_link(pointer):
        raise PublicationError("Unsafe snapshot pointer")
    if not pointer.exists():
        return None
    if not pointer.is_file():
        raise PublicationError("Unsafe snapshot pointer")
    return _read_uuid(pointer.read_text(encoding="ascii").strip())


def read_pending(directory: Path) -> PendingPublication | None:
    safe_project_directory(directory)
    path = directory / PENDING_NAME
    if is_link(path):
        raise PublicationError("Unsafe snapshot publication journal")
    if not path.exists():
        return None
    if not path.is_file() or path.stat().st_size > 1024:
        raise PublicationError("Invalid snapshot publication journal")
    try:
        value = json.loads(path.read_text(encoding="ascii"))
        if not isinstance(value, dict) or set(value) != {"previous", "candidate"}:
            raise ValueError("Invalid journal fields")
        previous = None if value["previous"] is None else _read_uuid(value["previous"])
        candidate = _read_uuid(value["candidate"])
        if previous == candidate:
            raise ValueError("Invalid publication transition")
        return PendingPublication(previous, candidate)
    except (ValueError, TypeError, UnicodeError) as exc:
        raise PublicationError("Invalid snapshot publication journal") from exc


def begin_publication(directory: Path, previous: UUID | None, candidate: UUID) -> None:
    if candidate == previous or read_pending(directory) is not None or read_pointer(directory) != previous:
        raise PublicationError("Snapshot publication base changed")
    version = directory / str(candidate)
    if is_link(version) or not version.is_dir():
        raise PublicationError("Staged snapshot unavailable")
    atomic_text(directory / PENDING_NAME, json.dumps({
        "previous": str(previous) if previous is not None else None,
        "candidate": str(candidate),
    }))


def finish_publication(directory: Path, committed: UUID | None, verify_candidate) -> bool:
    """Apply the confirmed database decision. Never remove source versions.

    True means the staged candidate was committed (including an idempotent
    recovery after CURRENT replacement). False means nothing was published.
    A bad/ambiguous journal is retained, making readers fail closed.
    """
    pending = read_pending(directory)
    if pending is None:
        return False
    active = read_pointer(directory)
    published = committed == pending.candidate
    if published:
        if active not in (pending.previous, pending.candidate):
            raise PublicationError("Snapshot pointer conflicts with committed publication")
        verify_candidate(pending.candidate)
        if active != pending.candidate:
            atomic_text(directory / "CURRENT", str(pending.candidate))
        else:
            # Reconfirm durability if the previous projection was interrupted.
            fsync_directory(directory)
    else:
        if active != pending.previous or (committed is not None and committed != pending.previous):
            raise PublicationError("Snapshot pointer conflicts with database publication decision")
    (directory / PENDING_NAME).unlink()
    fsync_directory(directory)
    return published


def require_no_pending(directory: Path) -> None:
    if read_pending(directory) is not None:
        raise PublicationError("Snapshot publication is pending; retry after recovery")
