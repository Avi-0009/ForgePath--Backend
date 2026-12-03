"""Recover pending snapshot publications without guessing commit outcomes."""
import asyncio
import logging
from pathlib import Path
from uuid import UUID

from sqlalchemy import select

from app.core.config import settings
from app.db.session import SessionLocal
from app.models.project import Project
from app.services.project_snapshots import _storage_root, resolve_snapshot_publication
from app.services.snapshot_publication import read_pending, is_link, PublicationError

logger = logging.getLogger(__name__)


async def durable_io(function, *args, **kwargs):
    """Do not release the caller's locks while a cancelled disk write continues."""
    task = asyncio.create_task(asyncio.to_thread(function, *args, **kwargs))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        # A second cancellation must not release the locks either.
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                continue
            except Exception:
                break
        if not task.cancelled():
            task.exception()  # consume an error; preserve the caller's cancellation
        raise


def _uuid_directories(root: Path):
    for path in root.iterdir():
        try:
            key = UUID(path.name)
        except ValueError:
            continue
        if str(key) != path.name:
            continue
        if is_link(path) or not path.is_dir():
            raise PublicationError("Unsafe UUID snapshot directory")
        yield key, path


def pending_projects(root: Path) -> list[tuple[UUID, UUID]]:
    pending = []
    for owner, owner_path in _uuid_directories(root):
        for project, project_path in _uuid_directories(owner_path):
            if read_pending(project_path) is not None:
                pending.append((owner, project))
    return pending


async def recover_snapshot_publications():
    """Called during API startup, under exclusive API storage ownership."""
    if settings.project_snapshot_backend != "filesystem" or not settings.project_snapshot_directory:
        return
    root = await asyncio.to_thread(_storage_root)
    for owner, project in await asyncio.to_thread(pending_projects, root):
        async with SessionLocal.begin() as db:
            row = (await db.execute(select(Project.snapshot_publication_id).where(
                Project.id == project, Project.user_id == owner,
            ).with_for_update())).one_or_none()
            if row is None:
                # No owned project exists. Never activate orphaned source.
                logger.warning("Orphaned snapshot publication left untouched")
                continue
            await durable_io(resolve_snapshot_publication, owner, project, row[0])
