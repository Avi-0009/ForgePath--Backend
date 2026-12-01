"""Single-process, durable-status indexing jobs for private project snapshots.

Job metadata is persisted locally. Interrupted jobs are never resumed without
another explicit, owner-authenticated confirmation (which may incur charges).
"""

from __future__ import annotations

from app.services.platform_quota import PlatformQuotaError
import asyncio
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID, uuid4

from app.core.ai_usage_context import ai_usage_context
from app.services.project_semantic_index import index_lifecycle_lock, index_project_snapshot
from app.services.project_snapshots import read_snapshot_manifest
from app.services.snapshot_publication import is_link
from app.services.embedding_service import EmbeddingAuthorizationError
from app.services.workspace_indexing import WorkspaceIndexingService

logger = logging.getLogger(__name__)
ACTIVE_STATES = {"queued", "running"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ProjectIndexJobManager:
    def __init__(self, service: WorkspaceIndexingService) -> None:
        self.service = service
        self._jobs: dict[UUID, dict] = {}
        self._tasks: dict[UUID, asyncio.Task] = {}

    def _directory(self, user_id: UUID, project_id: UUID) -> Path:
        # Compact UUID names keep nested pytest/Windows paths below MAX_PATH.
        return (self.service.vector_store.persist_directory / "jobs"
                / user_id.hex / project_id.hex)

    def _save(self, job: dict) -> None:
        directory = self._directory(UUID(job["user_id"]), UUID(job["project_id"]))
        if directory.is_symlink():
            raise OSError("Unsafe project indexing job directory")
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        target = directory / f"{UUID(job['job_id']).hex}.json"
        if target.is_symlink():
            raise OSError("Unsafe project indexing job file")
        temporary = directory / f".{uuid4().hex[:12]}.tmp"
        try:
            with temporary.open("x", encoding="utf-8") as output:
                os.chmod(temporary, 0o600)
                json.dump(job, output)
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)

    def _update(self, job: dict, **changes) -> None:
        job.update(changes)
        job["updated_at"] = _now()
        self._save(job)

    def get(self, user_id: UUID, project_id: UUID, job_id: UUID) -> dict | None:
        job = self._jobs.get(job_id)
        if job is None:
            path = self._directory(user_id, project_id) / f"{job_id.hex}.json"
            if not path.is_file() or path.is_symlink():
                return None
            job = json.loads(path.read_text(encoding="utf-8"))
        if job.get("user_id") != str(user_id) or job.get("project_id") != str(project_id):
            return None
        return self._public(job)

    def recover_interrupted(self) -> None:
        """Startup only, after exclusive API storage ownership is acquired.

        Status reads never write interruption state. A restart never resumes AI.
        """
        if self._tasks:
            raise RuntimeError("Cannot recover indexing jobs while tasks are running")
        root = self.service.vector_store.persist_directory / "jobs"
        if is_link(root):
            raise OSError("Unsafe indexing job directory")
        if not root.exists():
            return
        if not root.is_dir():
            raise OSError("Unsafe indexing job directory")
        for owner_path in root.iterdir():
            try:
                owner = UUID(owner_path.name)
            except ValueError:
                continue
            if owner.hex != owner_path.name:
                continue
            if is_link(owner_path) or not owner_path.is_dir():
                raise OSError("Unsafe indexing owner directory")
            for project_path in owner_path.iterdir():
                try:
                    project = UUID(project_path.name)
                except ValueError:
                    continue
                if project.hex != project_path.name:
                    continue
                if is_link(project_path) or not project_path.is_dir():
                    raise OSError("Unsafe indexing project directory")
                for path in project_path.glob("*.json"):
                    if is_link(path) or not path.is_file():
                        raise OSError("Unsafe indexing job record")
                    try:
                        job_id = UUID(path.stem)
                        if job_id.hex != path.stem:
                            continue
                        job = json.loads(path.read_text(encoding="utf-8"))
                        if (job.get("job_id") != str(job_id) or job.get("user_id") != str(owner)
                                or job.get("project_id") != str(project)):
                            continue
                        if job.get("status") in ACTIVE_STATES:
                            self._update(job, status="interrupted", message="Server restarted. Confirm indexing again to retry.")
                    except (ValueError, KeyError, TypeError, AttributeError):
                        logger.warning("Invalid indexing job record left untouched")

    def latest(self, user_id: UUID, project_id: UUID, snapshot_id: UUID) -> dict | None:
        directory = self._directory(user_id, project_id)
        if not directory.is_dir() or directory.is_symlink():
            return None
        latest_job = None
        for path in directory.glob("*.json"):
            if path.is_symlink():
                continue
            try:
                job_id = UUID(path.stem)
                job = self.get(user_id, project_id, job_id)
            except (ValueError, KeyError, OSError, json.JSONDecodeError):
                continue
            if (job and job.get("snapshot_id") == str(snapshot_id)
                    and job.get("embedding_model") == getattr(
                        self.service.vector_store, "embedding_model", "unknown"
                    )
                    and job.get("embedding_dimensions") == getattr(self.service.vector_store, "dimensions", 0)
                    and job.get("collection_name") == getattr(
                        self.service.vector_store, "collection_name", "forgepath_code_v1"
                    )):
                if latest_job is None or job["created_at"] > latest_job["created_at"]:
                    latest_job = job
        return latest_job

    @staticmethod
    def _public(job: dict) -> dict:
        return {key: value for key, value in job.items() if key != "user_id"}

    def start(
        self, user_id: UUID, project_id: UUID, snapshot_id: UUID,
        snapshot_sha256: str, sources: list[tuple[str, str]], total_chunks: int,
    ) -> dict:
        if any(job["status"] in ACTIVE_STATES for job in self._jobs.values()):
            raise ValueError("An indexing job is already running")
        job_id = uuid4()
        job = {
            "job_id": str(job_id), "user_id": str(user_id), "project_id": str(project_id),
            "snapshot_id": str(snapshot_id), "status": "queued",
            "embedding_model": getattr(self.service.vector_store, "embedding_model", "unknown"),
            "embedding_dimensions": getattr(self.service.vector_store, "dimensions", 0),
            "collection_name": getattr(
                self.service.vector_store, "collection_name", "forgepath_code_v1"
            ),
            "files_done": 0, "total_files": sum(bool(content.strip()) for _, content in sources),
            "chunks_embedded": 0, "estimated_chunks": total_chunks,
            "message": "Waiting to start", "created_at": _now(), "updated_at": _now(),
        }
        self._save(job)
        self._jobs[job_id] = job
        task = asyncio.create_task(self._run(job, snapshot_sha256, sources))
        self._tasks[job_id] = task
        task.add_done_callback(lambda _done: self._tasks.pop(job_id, None))
        return self._public(job)

    async def _run(self, job: dict, digest: str, sources: list[tuple[str, str]]) -> None:
        user_id, project_id = UUID(job["user_id"]), UUID(job["project_id"])
        snapshot_id = UUID(job["snapshot_id"])
        try:
            async with index_lifecycle_lock:
                current = await asyncio.to_thread(read_snapshot_manifest, user_id, project_id)
                if current is None or current.snapshot_id != snapshot_id or current.sha256 != digest:
                    self._update(job, status="interrupted", message="Snapshot changed. Preview and confirm again.")
                    return
                self._update(job, status="running", message="Embedding source batches")

                async def report(done: int, total: int, chunks: int) -> None:
                    self._update(job, files_done=done, total_files=total, chunks_embedded=chunks)

                with ai_usage_context(user_id=user_id, operation="project_embedding"):
                    result = await index_project_snapshot(
                        self.service, user_id, project_id, snapshot_id, digest, sources,
                        progress=report,
                    )
                self._update(job, status="completed", message="Index ready", result=result)
        except asyncio.CancelledError:
            self._update(job, status="interrupted", message="Indexing was interrupted. Confirm to retry.")
            raise
        except PlatformQuotaError as exc:
            self._update(job, status="failed", message=exc.detail)
        except EmbeddingAuthorizationError:
            self._update(
                job, status="failed",
                message="NVIDIA embedding credential was rejected. Check backend configuration.",
            )
        except Exception:
            logger.exception("Background project indexing failed")
            self._update(job, status="failed", message="Indexing failed. Confirm to retry.")

    async def shutdown(self) -> None:
        tasks = list(self._tasks.values())
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    def prune(self, user_id: UUID, project_id: UUID, *, keep_snapshot_id: UUID | None = None) -> int:
        """Erase only owned job records; preserve current snapshot history on replacement."""
        directory = self._directory(user_id, project_id)
        if not directory.exists():
            return 0
        if directory.is_symlink() or not directory.is_dir():
            raise OSError("Unsafe project index job directory")
        removed = 0
        for path in directory.iterdir():
            if path.is_symlink() or not path.is_file():
                raise OSError("Unsafe project index job entry")
            if path.suffix != ".json":
                continue
            job = json.loads(path.read_text(encoding="utf-8"))
            if job.get("user_id") != str(user_id) or job.get("project_id") != str(project_id):
                raise OSError("Unexpected project indexing job ownership")
            if keep_snapshot_id is not None and job.get("snapshot_id") == str(keep_snapshot_id):
                continue
            job_id = UUID(job["job_id"])
            if (job_id in self._tasks and not self._tasks[job_id].done()
                    and job.get("status") in ACTIVE_STATES):
                raise OSError("Cannot delete metadata for an active indexing job")
            path.unlink()
            self._jobs.pop(job_id, None)
            removed += 1
        if keep_snapshot_id is None and not list(directory.iterdir()):
            directory.rmdir()
        return removed
