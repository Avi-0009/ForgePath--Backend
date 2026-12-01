"""Single API process ownership for mutable snapshot/index storage.

Local filesystems only. Never remove the lock file: replacing its inode could
let a second process acquire a different lock. Workers that only read snapshots
must not acquire this API writer lock.
"""
from contextlib import ExitStack, contextmanager
import os
from pathlib import Path
import stat


class StorageOwnershipError(RuntimeError):
    """Another API process owns the storage, or safe locking is unavailable."""


def _is_link(path: Path) -> bool:
    return path.is_symlink() or bool(getattr(path, "is_junction", lambda: False)())


@contextmanager
def storage_owner(directory: Path):
    directory = directory.expanduser()
    if _is_link(directory):
        raise StorageOwnershipError("Unsafe API storage directory")
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    directory = directory.resolve(strict=True)
    path = directory / ".forgepath-api.lock"
    fd = None
    try:
        if _is_link(path):
            raise StorageOwnershipError("Unsafe API storage lock file")
        fd = os.open(path, os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0), 0o600)
        opened = os.fstat(fd)
        if not stat.S_ISREG(opened.st_mode) or opened.st_nlink != 1 or _is_link(path):
            raise StorageOwnershipError("Unsafe API storage lock file")
        named = path.stat()
        if not os.path.samestat(opened, named):
            raise StorageOwnershipError("API storage lock file changed")
        if os.name == "nt":
            import msvcrt
            os.lseek(fd, 0, os.SEEK_SET)
            # Windows permits locking a byte beyond EOF. No file writes are needed.
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        elif os.name == "posix":
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        else:
            raise StorageOwnershipError("Unsupported API storage locking platform")
    except BaseException as exc:
        if fd is not None:
            os.close(fd)
        if isinstance(exc, OSError):
            raise StorageOwnershipError("API storage is locked or unavailable. Run one API process per storage directory.") from None
        raise
    try:
        yield
    finally:
        # The OS releases the lock on close, including after a process crash.
        os.close(fd)


@contextmanager
def api_storage_ownership(*directories: Path):
    # Resolve aliases to the same canonical path before acquiring locks.
    unique = sorted({p.expanduser().resolve() for p in directories}, key=lambda p: os.path.normcase(str(p)))
    with ExitStack() as stack:
        for path in unique:
            stack.enter_context(storage_owner(path))
        yield
