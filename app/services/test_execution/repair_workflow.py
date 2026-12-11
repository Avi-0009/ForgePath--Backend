"""TL07/TL08 owner-scoped durable workflow. No writes to project source or test jobs.

Lock order matches existing test submission and approval: project, then task.
Release read/row locks before external AI, and revalidate on return before commit.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from uuid import UUID, uuid4

from fastapi import HTTPException
from sqlalchemy import select

from app.core.ai_provider import AIProviderError, generate_completion
from app.core.ai_usage_context import ai_usage_context
from app.core.config import settings
from app.services.test_execution.paid_request_guard import paid_test_ai_request
from app.models.project import Project
from app.models.project_review_task import ProjectReviewTask
from app.models.project_test_job import ProjectTestJob
from app.services.code_patch import CodePatchError, _build_patch_response, _PatchProposal
from app.services.platform_quota import PlatformQuotaError
from app.services.project_snapshots import read_snapshot_manifest, read_snapshot_sources, SnapshotValidationError, SnapshotConfigurationError
from app.services.test_execution.candidate import CandidateIdentity, CandidateChanged, ResolvedCandidate, resolve_candidate, overlay_candidate
from app.services.test_execution.evidence import evidence_state, latest_matching_attempt, prior_saved_snapshot_attempt
from app.services.test_execution.result_analysis import summarize_job
from app.services.test_execution.failure_investigation import InvestigationSelection, InvestigationPreview, InvestigationResult
from app.services.test_execution.investigation_loader import load_investigation
from app.services.test_execution.repair_contract import (
    ApprovalCheck, RepairRequest, SavedInvestigation, RepairUnavailable, MAX_INVESTIGATIONS, MAX_REVISIONS,
    REPAIR_INSTRUCTIONS, repair_prompt, source_pair, stamp, validate_saved, validate_proposal, evaluate_repair,
    evaluate_saved_snapshot_patch,
)


def conflict(message):
    return HTTPException(409, message)


def workflow(task):
    value = getattr(task, "repair_workflow", None)
    if value is None:
        return {"investigations": [], "revisions": []}
    if (not isinstance(value, dict) or set(value) - {"investigations", "revisions", "candidate_approval"}
            or not isinstance(value.get("investigations"), list) or not isinstance(value.get("revisions"), list)
            or ("candidate_approval" in value and not isinstance(value["candidate_approval"], dict))):
        raise conflict("Stored repair workflow is invalid.")
    return value


def active_revision(task):
    revisions = workflow(task)["revisions"]
    if not revisions:
        return None
    if task.id in settings.project_test_bound_patch_tasks:
        raise conflict("This checkpoint requires the pinned original proposal, not a repair revision.")
    record = revisions[-1]
    if not isinstance(task.patch, dict) or record.get("proposed_sha256") != task.patch.get("proposed_sha256"):
        raise conflict("Current patch does not match its saved repair revision.")
    return record


async def owned_project(db, owner, project_id, *, lock=False):
    q = select(Project).where(Project.id == project_id, Project.user_id == owner)
    if lock:
        q = q.with_for_update()
    row = (await db.scalars(q.execution_options(populate_existing=True))).one_or_none()
    if row is None:
        raise HTTPException(404, "Project not found.")
    return row


async def owned_task(db, owner, project_id, task_id, *, lock=False):
    q = select(ProjectReviewTask).where(ProjectReviewTask.id == task_id,
        ProjectReviewTask.user_id == owner, ProjectReviewTask.project_id == project_id)
    if lock:
        q = q.with_for_update()
    row = (await db.scalars(q.execution_options(populate_existing=True))).one_or_none()
    if row is None:
        raise HTTPException(404, "Review task not found.")
    return row


async def owned_job(db, owner, project_id, job_id):
    return (await db.scalars(select(ProjectTestJob).where(ProjectTestJob.id == job_id,
        ProjectTestJob.user_id == owner, ProjectTestJob.project_id == project_id)
        .execution_options(populate_existing=True))).one_or_none()


async def no_active_test(db, owner, project_id):
    active = await db.scalar(select(ProjectTestJob.id).where(ProjectTestJob.user_id == owner,
        ProjectTestJob.project_id == project_id, ProjectTestJob.status.in_(("queued", "running"))).limit(1))
    if active is not None:
        raise conflict("Finish or cancel the active project test before changing the repair proposal.")


async def save_investigation(db, owner, preview: InvestigationPreview, result: InvestigationResult) -> bool:
    """Persist only server-produced, validated candidate investigations. Never trust a client diagnosis."""
    c = preview.context
    if c.candidate is None:
        return False
    project = await owned_project(db, owner, c.project_id, lock=True)
    task = await owned_task(db, owner, c.project_id, UUID(c.candidate["task_id"]), lock=True)
    if project.status != "ready" or task.patch_status != "ready":
        return False
    selection = InvestigationSelection(failure_name=c.failure_name, additional_paths=c.additional_paths)
    current = await load_investigation(db, owner, c.project_id, c.job_id, selection)
    if current.context_sha256 != preview.context_sha256:
        raise conflict("Investigation changed before saving. Charges may have applied.")
    saved = SavedInvestigation(id=uuid4(), saved_at=datetime.now(timezone.utc), context=c, result=result)
    validate_saved(saved)
    state = workflow(task)
    if len(state["investigations"]) >= MAX_INVESTIGATIONS:
        raise conflict("Saved investigation limit reached. Existing records were preserved.")
    task.repair_workflow = {**state, "investigations": [*state["investigations"], saved.model_dump(mode="json")]}
    await db.commit()
    return True


def saved_by_id(task, investigation_id: UUID) -> SavedInvestigation:
    try:
        for record in workflow(task)["investigations"]:
            if record.get("id") == str(investigation_id):
                saved = SavedInvestigation.model_validate(record)
                validate_saved(saved)
                return saved
    except ValueError:
        raise conflict("Stored investigation is invalid.") from None
    raise HTTPException(404, "Saved investigation not found for this task.")


async def repair_inputs(db, owner, project_id, job_id, payload: RepairRequest):
    project = await owned_project(db, owner, project_id, lock=True)
    if project.status != "ready":
        raise conflict("Project is not ready.")
    job = await owned_job(db, owner, project_id, job_id)
    if job is None:
        raise HTTPException(404, "Test job not found.")
    if job.execution_target != "proposed_patch" or not job.candidate_task_id:
        raise conflict("Repair generation requires a failed proposed-patch test.")
    task = await owned_task(db, owner, project_id, job.candidate_task_id, lock=True)
    if task.patch_status != "ready":
        raise conflict("Only a ready, unapproved proposal can be revised.")
    if task.id in settings.project_test_bound_patch_tasks:
        raise conflict("This checkpoint requires testing the existing proposal without revising it.")
    active_revision(task)
    if len(workflow(task)["revisions"]) >= MAX_REVISIONS:
        raise conflict("Repair revision limit reached. Existing history was preserved.")
    saved = saved_by_id(task, payload.investigation_id)
    c = saved.context
    if (c.job_id != job_id or c.project_id != project_id or saved.result.context_sha256 != payload.context_sha256):
        raise conflict("Repair consent does not match the saved investigation.")
    selection = InvestigationSelection(failure_name=c.failure_name, additional_paths=c.additional_paths)
    preview = await load_investigation(db, owner, project_id, job_id, selection)
    if preview.context_sha256 != payload.context_sha256:
        raise conflict("The investigated proposal or snapshot changed.")
    identity = CandidateIdentity.model_validate(job.candidate)
    latest = await latest_matching_attempt(db, owner, project_id, job.snapshot_id, identity)
    if latest is None or latest.id != job_id or evidence_state(latest) != "failed":
        raise conflict("Investigate the latest failed test of this exact proposal before generating a repair.")
    await no_active_test(db, owner, project_id)
    try:
        source_pair(saved)
    except ValueError as exc:
        raise conflict(str(exc)) from None
    return task, saved, identity


async def generate_repair(db, owner, project_id, job_id, payload: RepairRequest):
    # Acquire before reloading paid inputs; release the ORM transaction first.
    await owned_project(db, owner, project_id)
    await db.rollback()
    async with paid_test_ai_request(db, owner, project_id) as verify_claim:
        return await _generate_repair(db, owner, project_id, job_id, payload, verify_claim)


async def _generate_repair(db, owner, project_id, job_id, payload: RepairRequest, verify_claim):
    task, saved, identity = await repair_inputs(db, owner, project_id, job_id, payload)
    prompt = repair_prompt(saved)
    await db.rollback()
    await verify_claim()
    try:
        with ai_usage_context(operation="test_failure_repair"):
            completion = await generate_completion(instructions=REPAIR_INSTRUCTIONS, prompt=prompt, max_output_tokens=4000)
    except PlatformQuotaError:
        raise
    except AIProviderError:
        raise HTTPException(502, "The configured provider could not generate a repair. No automatic retry or fallback.") from None
    except Exception:
        raise HTTPException(502, "Repair generation failed; the prior proposal is unchanged.") from None
    try:
        proposal = validate_proposal(completion.text, saved)
        path, original, _ = source_pair(saved)
        patch = _build_patch_response(path, original, identity.original_sha256,
            _PatchProposal(summary=proposal.summary, proposed_code=proposal.proposed_code))
    except (ValueError, CodePatchError) as exc:
        raise HTTPException(502, "Provider did not return a valid, changed repair. The prior proposal is unchanged.") from exc
    await verify_claim()
    # Reacquire both locks; another request might have replaced or approved the prior proposal.
    task, current, current_identity = await repair_inputs(db, owner, project_id, job_id, payload)
    if current != saved or current_identity != identity:
        raise conflict("Repair input changed during the AI request. Charges may have applied.")
    state = workflow(task)
    known_hashes = {identity.proposed_sha256}
    for old in state["revisions"]:
        known_hashes.update((old["proposed_sha256"], old["parent_candidate"]["proposed_sha256"]))
    if patch.proposed_sha256 in known_hashes:
        raise conflict("The repair repeats an existing proposal version; existing evidence cannot be reused.")
    new_identity = identity.model_copy(update={"proposed_sha256": patch.proposed_sha256})
    try:
        sources = await asyncio.to_thread(read_snapshot_sources, owner, project_id, saved.context.snapshot_id, read_only=True)
        await asyncio.to_thread(overlay_candidate, dict(sources), ResolvedCandidate(new_identity, patch.proposed_code))
        await resolve_candidate(db, owner, project_id, saved.context.snapshot_id, identity)
    except (CandidateChanged, SnapshotValidationError, SnapshotConfigurationError, OSError, ValueError):
        raise conflict("Repair or current snapshot failed integrity validation.") from None
    record = {"id": str(uuid4()), "created_at": stamp(), "investigation_id": str(saved.id),
        "parent_job_id": str(job_id), "parent_candidate": identity.model_dump(mode="json"),
        "parent_patch": task.patch, "parent_patched_at": task.patched_at.isoformat() if task.patched_at else None,
        "proposed_sha256": patch.proposed_sha256, "provider": completion.provider, "model_id": completion.model_id,
        "api_model": completion.api_model, "approval": None, "approval_history": []}
    task.patch = patch.model_dump(mode="json")
    task.patched_at = datetime.now(timezone.utc)
    # The revised candidate is unapproved. Previous evidence remains immutable and hash-pinned.
    task.patch_status = "ready"
    task.repair_workflow = {**state, "revisions": [*state["revisions"], record]}
    await verify_claim()
    await db.commit()
    return {"task_id": str(identity.task_id), "snapshot_id": str(saved.context.snapshot_id),
            "candidate": new_identity.model_dump(mode="json"), "patch": patch.model_dump(mode="json"),
            "revision_id": record["id"], "parent_job_id": str(job_id)}


async def repair_approval_check(db, owner, project_id, task) -> ApprovalCheck:
    record = active_revision(task)
    if record is None:
        return ApprovalCheck(reason="This proposal is not a generated repair.")
    if task.patch_status not in ("ready", "approved"):
        return ApprovalCheck(reason="The repair is no longer eligible for approval.")
    saved = saved_by_id(task, UUID(record["investigation_id"]))
    parent_identity = CandidateIdentity.model_validate(record["parent_candidate"])
    if (saved.context.job_id != UUID(record["parent_job_id"]) or saved.context.candidate != parent_identity.model_dump(mode="json")
            or saved.context.project_id != project_id or saved.context.snapshot_id != task.snapshot_id
            or parent_identity.task_id != task.id or parent_identity.relative_path != task.path):
        raise conflict("Repair provenance does not match the task.")
    identity = parent_identity.model_copy(update={"proposed_sha256": record["proposed_sha256"]})
    try:
        await resolve_candidate(db, owner, project_id, task.snapshot_id, identity)
    except CandidateChanged:
        return ApprovalCheck(reason="The repair or snapshot is no longer current.")
    parent = await owned_job(db, owner, project_id, saved.context.job_id)
    latest = await latest_matching_attempt(db, owner, project_id, task.snapshot_id, identity)
    if parent is None or CandidateIdentity.model_validate(parent.candidate) != parent_identity:
        return ApprovalCheck(reason="The exact investigated parent test is unavailable.")
    selected = next((f for f in summarize_job(parent).failures if f.name == saved.context.failure_name), None)
    if selected is None or selected.detail != saved.context.failure_detail:
        return ApprovalCheck(reason="The recorded parent failure no longer matches its saved investigation.")
    if latest is not None:
        created = latest.created_at if latest.created_at.tzinfo else latest.created_at.replace(tzinfo=timezone.utc)
        if created <= datetime.fromisoformat(record["created_at"]):
            return ApprovalCheck(reason="Test predates the saved repair revision.")
    return evaluate_repair(parent, latest, saved.context.failure_name)


def required_candidate_failure(task, state):
    configured = settings.project_test_bound_patch_tasks.get(task.id)
    if configured is not None:
        if not isinstance(task.patch, dict) or task.patch.get("proposed_sha256") != configured.proposed_sha256:
            raise conflict("The proposal does not match the pinned test-bound patch.")
        return configured.failure_name
    approval = state.get("candidate_approval")
    if approval is None:
        return None
    failure = approval.get("failure_name")
    if not isinstance(failure, str) or not failure:
        raise conflict("Stored candidate approval is invalid.")
    return failure


async def candidate_approval_check(db, owner, project_id, task, failure_name) -> ApprovalCheck:
    if task.patch_status not in ("ready", "approved") or not isinstance(task.patch, dict):
        return ApprovalCheck(reason="The proposal is no longer eligible for approval.")
    try:
        manifest = await asyncio.to_thread(read_snapshot_manifest, owner, project_id, read_only=True)
        if manifest is None or manifest.snapshot_id != task.snapshot_id:
            raise CandidateChanged
        identity = CandidateIdentity(task_id=task.id, relative_path=task.path, snapshot_sha256=manifest.sha256,
            original_sha256=task.patch.get("original_sha256"), proposed_sha256=task.patch.get("proposed_sha256"))
        await resolve_candidate(db, owner, project_id, task.snapshot_id, identity)
    except (CandidateChanged, SnapshotConfigurationError, SnapshotValidationError, ValueError):
        return ApprovalCheck(reason="The proposal or snapshot is no longer current.")
    latest = await latest_matching_attempt(db, owner, project_id, task.snapshot_id, identity)
    if latest is None:
        return ApprovalCheck(reason="A completed test of the exact proposal is required.")
    if task.patched_at is None or _utc(latest.created_at) <= _utc(task.patched_at):
        return ApprovalCheck(reason="The matching test predates the saved proposal.", job_id=latest.id)
    baseline = await prior_saved_snapshot_attempt(db, latest)
    return evaluate_saved_snapshot_patch(baseline, latest, failure_name)


def _utc(value):
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def _require_test_decision(check, job_id, acknowledge_remaining):
    if not check.eligible or job_id is None or check.job_id != job_id:
        raise conflict("Open the latest exact test in Test Lab and approve using its qualifying evidence. " + check.reason)
    if check.remaining_failures and not acknowledge_remaining:
        raise conflict("Explicitly acknowledge the remaining reported failures before approving this targeted patch.")


async def bind_repair_approval(db, owner, project_id, task, job_id, acknowledge_remaining: bool):
    record = active_revision(task)
    state = workflow(task)
    if record is None:
        failure = required_candidate_failure(task, state)
        if failure is None:
            if job_id is not None or acknowledge_remaining:
                raise conflict("Test approval evidence does not apply to this proposal.")
            return
        check = await candidate_approval_check(db, owner, project_id, task, failure)
        _require_test_decision(check, job_id, acknowledge_remaining)
        evidence = check.model_dump(mode="json")
        previous = state.get("candidate_approval")
        if previous and previous.get("failure_name") == failure and previous.get("evidence") == evidence:
            return False
        history = previous.get("history", []) if previous else []
        if previous:
            if not isinstance(history, list) or len(history) >= 16:
                raise conflict("Candidate approval history limit reached; existing decisions were preserved.")
            history = [*history, {key: value for key, value in previous.items() if key != "history"}]
        task.repair_workflow = {**state, "candidate_approval": {"failure_name": failure, "evidence": evidence,
            "approved_at": stamp(), "acknowledged_remaining_failures": acknowledge_remaining, "history": history}}
        return True
    check = await repair_approval_check(db, owner, project_id, task)
    _require_test_decision(check, job_id, acknowledge_remaining)
    previous = record.get("approval")
    if previous and previous.get("evidence") == check.model_dump(mode="json"):
        return False
    approval_history = record.get("approval_history", [])
    if previous:
        if len(approval_history) >= 16:
            raise conflict("Repair approval history limit reached; existing decisions were preserved.")
        approval_history = [*approval_history, previous]
    approval = {"evidence": check.model_dump(mode="json"), "approved_at": stamp(),
                "acknowledged_remaining_failures": acknowledge_remaining}
    task.repair_workflow = {**state, "revisions": [*state["revisions"][:-1], {**record, "approval": approval, "approval_history": approval_history}]}
    return True


async def require_repair_export(db, owner, project_id, task):
    record = active_revision(task)
    if record is None:
        state = workflow(task)
        failure = required_candidate_failure(task, state)
        if failure is None:
            return
        approval = state.get("candidate_approval")
        if approval is None or approval.get("failure_name") != failure:
            raise conflict("The proposal has no current matching approved test evidence.")
        check = await candidate_approval_check(db, owner, project_id, task, failure)
    else:
        check = await repair_approval_check(db, owner, project_id, task)
        approval = record.get("approval")
    if (not check.eligible or not isinstance(approval, dict) or approval.get("evidence") != check.model_dump(mode="json")
            or (check.remaining_failures and approval.get("acknowledged_remaining_failures") is not True)):
        raise conflict("The patch has no current matching approved test evidence. Do not apply or export it.")


async def get_repair_state(db, owner, project_id, job_id):
    project = await owned_project(db, owner, project_id)
    job = await owned_job(db, owner, project_id, job_id)
    if job is None:
        raise HTTPException(404, "Test job not found.")
    if job.execution_target != "proposed_patch" or job.candidate_task_id is None:
        raise conflict("Repair workflow is available for proposed-patch jobs only.")
    task = await owned_task(db, owner, project_id, job.candidate_task_id)
    state = workflow(task)
    record = active_revision(task)
    saved = next((item for item in reversed(state["investigations"]) if item["context"]["job_id"] == str(job_id)), None)
    current = bool(isinstance(task.patch, dict) and task.snapshot_id == job.snapshot_id
        and task.path == job.candidate_relative_path and task.patch.get("relative_path") == task.path
        and task.patch.get("original_sha256") == job.candidate_original_sha256
        and task.patch.get("proposed_sha256") == job.candidate_proposed_sha256)
    can_generate = False
    reason = "Run and investigate the latest failed current proposed patch."
    if (current and saved and project.status == "ready" and task.patch_status == "ready"
            and task.id not in settings.project_test_bound_patch_tasks):
        try:
            parsed = SavedInvestigation.model_validate(saved)
            source_pair(parsed)
            preview = await load_investigation(db, owner, project_id, job_id,
                InvestigationSelection(failure_name=parsed.context.failure_name, additional_paths=parsed.context.additional_paths))
            latest = await latest_matching_attempt(db, owner, project_id, job.snapshot_id, CandidateIdentity.model_validate(job.candidate))
            can_generate = bool(preview.context_sha256 == parsed.result.context_sha256 and latest and latest.id == job_id
                and evidence_state(latest) == "failed" and len(state["revisions"]) < MAX_REVISIONS)
            if can_generate:
                reason = "Saved investigation is eligible for a separate authorized AI repair request."
        except (HTTPException, ValueError) as exc:
            reason = str(exc.detail) if isinstance(exc, HTTPException) else str(exc)
    check, approval = None, None
    if current:
        if record:
            check = await repair_approval_check(db, owner, project_id, task)
            approval = record.get("approval")
        else:
            failure = required_candidate_failure(task, state)
            if failure is not None:
                check = await candidate_approval_check(db, owner, project_id, task, failure)
                approval = state.get("candidate_approval")
                reason = "The existing proposal requires a matching saved-snapshot baseline and exact candidate test."
    # Only the owner receives archived diffs; the previous patch is retained, not reactivated.
    return {"project_id": str(project_id), "job_id": str(job_id), "task_id": str(task.id),
        "snapshot_id": str(task.snapshot_id), "current": current, "patch_status": task.patch_status,
        "current_patch": task.patch, "investigation": saved, "can_generate": can_generate, "reason": reason,
        "revision_id": record["id"] if record else None,
        "approval_check": check.model_dump(mode="json") if check else None,
        "approval": approval,
        "history": [{"id": row["id"], "parent_job_id": row["parent_job_id"], "created_at": row["created_at"],
            "parent_sha256": row["parent_candidate"]["proposed_sha256"], "proposed_sha256": row["proposed_sha256"],
            "parent_diff": row["parent_patch"]["diff"]} for row in state["revisions"]]}
