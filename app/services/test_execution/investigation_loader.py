"""Owner-scoped, read-only resolution of an investigation preview."""
from __future__ import annotations

import asyncio
from uuid import UUID

from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.project import Project
from app.models.project_test_job import ProjectTestJob
from app.services.project_snapshots import (
    SnapshotConfigurationError, SnapshotValidationError, read_snapshot_manifest, read_snapshot_sources,
)
from app.services.snapshot_publication import PublicationError
from app.services.test_execution.candidate import CandidateChanged, CandidateIdentity, resolve_candidate
from app.services.test_execution.failure_investigation import (
    InvestigationPreview, InvestigationSelection, InvestigationUnavailable, build_context,
)
from app.services.test_execution.result_analysis import build_analysis


async def load_investigation(db: AsyncSession, owner: UUID, project_id: UUID, job_id: UUID,
                             selection: InvestigationSelection) -> InvestigationPreview:
    project = (await db.scalars(select(Project).where(Project.id == project_id, Project.user_id == owner))).one_or_none()
    if project is None:
        raise HTTPException(404, "Project not found.")
    if project.status != "ready":
        raise HTTPException(409, "Project is not ready for failure investigation.")
    jobs = select(ProjectTestJob).where(ProjectTestJob.user_id == owner, ProjectTestJob.project_id == project_id)
    job = (await db.scalars(jobs.where(ProjectTestJob.id == job_id))).one_or_none()
    if job is None:
        raise HTTPException(404, "Test job not found.")
    try:
        if job.status != "failed" or job.runner != "pytest" or job.exit_code != 1:
            raise InvestigationUnavailable("Only completed failed pytest cases are supported by this investigation version.")
        manifest = await asyncio.to_thread(read_snapshot_manifest, owner, project_id, read_only=True)
        if manifest is None or (manifest.snapshot_id, manifest.sha256) != (job.snapshot_id, job.snapshot_sha256):
            raise InvestigationUnavailable("The tested snapshot is no longer current. Run tests on the current snapshot.")
        baseline, identity, proposed = None, None, None
        if job.execution_target == "proposed_patch":
            identity = CandidateIdentity.model_validate(job.candidate)
            resolved = await resolve_candidate(db, owner, project_id, job.snapshot_id, identity)
            proposed = resolved.proposed_code
            baseline = (await db.scalars(jobs.where(
                ProjectTestJob.execution_target == "saved_snapshot",
                ProjectTestJob.snapshot_id == job.snapshot_id,
                ProjectTestJob.snapshot_sha256 == job.snapshot_sha256,
                ProjectTestJob.runner == job.runner,
                ProjectTestJob.timeout_seconds == job.timeout_seconds,
                ProjectTestJob.created_at < job.created_at,
            ).order_by(ProjectTestJob.created_at.desc(), ProjectTestJob.id.desc()).limit(1))).one_or_none()
        sources = await asyncio.to_thread(read_snapshot_sources, owner, project_id, job.snapshot_id, read_only=True)
        files = dict(sources)
        if not files or len(files) != len(sources):
            raise InvestigationUnavailable("The verified snapshot sources are unavailable.")
        analysis = build_analysis(job, baseline)
        preview = build_context(analysis, selection, files,
            candidate=identity.model_dump(mode="json") if identity else None, proposed_code=proposed)
        if await asyncio.to_thread(read_snapshot_manifest, owner, project_id, read_only=True) != manifest:
            raise InvestigationUnavailable("The snapshot changed during context preparation.")
        return preview
    except InvestigationUnavailable as exc:
        raise HTTPException(409, str(exc), headers={"Cache-Control": "no-store"}) from None
    except (CandidateChanged, SnapshotValidationError, PublicationError, ValueError, KeyError):
        raise HTTPException(409, "The tested source or proposal is no longer eligible or intact.",
                            headers={"Cache-Control": "no-store"}) from None
    except (SnapshotConfigurationError, OSError):
        raise HTTPException(503, "Private snapshot storage is unavailable.", headers={"Cache-Control": "no-store"}) from None
