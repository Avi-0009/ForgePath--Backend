"""Deterministic repair and test-gate contracts; no real model, sandbox or database."""
import asyncio
import hashlib
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from app.core.config import TestBoundPatchPolicy as BoundPatchPolicy
from app.services.test_execution import repair_workflow
from app.services.test_execution.failure_investigation import (
    InvestigationSelection, InvestigationResult, build_context, context_digest, validate_diagnosis,
)
from app.services.test_execution.result_analysis import build_analysis
from app.services.test_execution.repair_contract import (
    RepairRequest, SavedInvestigation, RepairUnavailable, source_pair, repair_prompt,
    validate_proposal, validate_saved, evaluate_repair, evaluate_saved_snapshot_patch,
)

NOW = datetime.now(timezone.utc)
SELECTED = "tests/test_cancellation.py::test_repeated_cancel"
OTHER = "tests/test_checkout.py::test_checkout"
ORIGINAL = "release_stock()\naudit()\n"
PRIOR = "if not cancelled: release_stock()\naudit()\n"
REPAIR = "if not cancelled:\n    release_stock()\n    audit()\n"
TEST_SOURCE = "def test_repeated_cancel():\n    assert audit_count == 1\n"


def sha(value):
    return hashlib.sha256(value.encode()).hexdigest()


def report(failures, passed, skipped=0, suffix=""):
    lines = ["= short test summary info ="] if failures else []
    lines += [f"FAILED {name} - {reason}" for name, reason in failures]
    counts = ([f"{len(failures)} failed"] if failures else []) + [f"{passed} passed"]
    if skipped:
        counts.append(f"{skipped} skipped")
    return "\n".join([*lines, ", ".join(counts) + f" in 0.1s{suffix}"]) + "\n"


def pair():
    parent = SimpleNamespace(id=uuid4(), user_id=uuid4(), project_id=uuid4(), snapshot_id=uuid4(),
        snapshot_sha256=sha("snapshot"), runner="pytest", timeout_seconds=120, execution_target="proposed_patch",
        candidate_claimed=True, candidate_task_id=uuid4(), candidate_relative_path="stockroom/orders.py",
        candidate_original_sha256=sha(ORIGINAL), candidate_proposed_sha256=sha(PRIOR),
        status="failed", exit_code=1, worker_id="worker", duration_ms=10,
        created_at=NOW - timedelta(seconds=5), started_at=NOW - timedelta(seconds=4), finished_at=NOW,
        cancel_requested_at=None, cleanup_blocked_at=None, lease_expires_at=None,
        stdout=report([(SELECTED, "AssertionError: assert 2 == 1"), (OTHER, "assert 6 == 8")], 30),
        stderr="", stdout_truncated=False, stderr_truncated=False)
    current = SimpleNamespace(**{**vars(parent), "id": uuid4(), "candidate_proposed_sha256": sha(REPAIR),
        "created_at": NOW + timedelta(seconds=1), "started_at": NOW + timedelta(seconds=2),
        "finished_at": NOW + timedelta(seconds=3), "stdout": report([(OTHER, "assert 6 == 8")], 31)})
    return parent, current


def saved():
    parent, _ = pair()
    identity = {"task_id": str(parent.candidate_task_id), "relative_path": parent.candidate_relative_path,
        "snapshot_sha256": parent.snapshot_sha256, "original_sha256": parent.candidate_original_sha256,
        "proposed_sha256": parent.candidate_proposed_sha256}
    data = build_context(build_analysis(parent), InvestigationSelection(failure_name=SELECTED),
        {"tests/test_cancellation.py": TEST_SOURCE, "stockroom/orders.py": ORIGINAL}, candidate=identity, proposed_code=PRIOR)
    diagnosis = validate_diagnosis(json.dumps({"summary": "Audit repeats", "likely_cause": "audit remains unconditional",
        "patch_effect": "Stock release guarded", "evidence": [{"source_id": "failure", "quote": "assert 2 == 1"},
        {"source_id": "source_3", "quote": "audit()"}], "files_to_inspect": ["stockroom/orders.py"],
        "recommended_checks": ["Verify one audit"], "limitations": []}), data.context)
    result = InvestigationResult(context_sha256=data.context_sha256, project_id=parent.project_id,
        job_id=parent.id, snapshot_id=parent.snapshot_id, failure_name=SELECTED, provider="mock", model_id="mock",
        api_model="mock", diagnosis=diagnosis)
    return SavedInvestigation(id=uuid4(), saved_at=NOW, context=data.context, result=result)


def test_saved_prompt_exact_and_new_proposal_valid():
    record = saved()
    assert source_pair(record) == ("stockroom/orders.py", ORIGINAL, PRIOR)
    prompt = json.loads(repair_prompt(record))
    assert prompt == {"context": record.context.model_dump(mode="json"), "diagnosis": record.result.diagnosis.model_dump(mode="json")}
    result = validate_proposal(json.dumps({"summary": "Fix repeated audit", "proposed_code": REPAIR}), record)
    assert result.proposed_code == REPAIR


@pytest.mark.parametrize("change", [
    {"proposed_code": ORIGINAL}, {"proposed_code": PRIOR}, {"proposed_code": "if:"},
    {"proposed_code": " "}, {"proposed_code": "x" * 4001}, {"summary": " "}, {"path": "different.py"},
    {"files": []},
])
def test_invalid_or_noop_repairs_rejected(change):
    with pytest.raises(RepairUnavailable):
        validate_proposal(json.dumps({"summary": "Fix", "proposed_code": REPAIR, **change}), saved())


@pytest.mark.parametrize("change", [
    {"approval": "investigate"}, {"context_sha256": "bad"}, {"proposed_code": REPAIR}, {"diagnosis": {}},
])
def test_explicit_consent_cannot_inject_client_code_or_diagnosis(change):
    with pytest.raises(ValidationError):
        RepairRequest.model_validate({"investigation_id": str(uuid4()), "context_sha256": "a" * 64,
            "approval": "generate_repair", **change})


def test_context_change_or_forged_quote_is_rejected():
    record = saved()
    record.context.failure_detail = "different"
    with pytest.raises(RepairUnavailable):
        validate_saved(record)
    record = saved()
    record.result.diagnosis.evidence[1].quote = "invented"
    with pytest.raises(ValueError):
        validate_saved(record)


@pytest.mark.parametrize("change", ["truncated", "test_file", "non_python", "hash", "same_test_file", "saved_snapshot"])
def test_ineligible_source_blocks_repair(change):
    record = saved()
    if change == "truncated":
        record.context.excerpts[-1].truncated = True
    if change in ("test_file", "non_python", "same_test_file"):
        record.context.candidate["relative_path"] = {"test_file": "tests/test_orders.py", "non_python": "package.json", "same_test_file": "tests/test_cancellation.py"}[change]
    if change == "hash":
        record.context.candidate["proposed_sha256"] = "0" * 64
    if change == "saved_snapshot":
        record.context.execution_target = "saved_snapshot"
    record.result.context_sha256 = context_digest(record.context)
    with pytest.raises(RepairUnavailable):
        source_pair(record)


def test_targeted_improvement_with_residual_failure_and_full_pass():
    old, new = pair()
    check = evaluate_repair(old, new, SELECTED)
    assert check.eligible and check.remaining_failures == [OTHER] and check.before_passed == 30 and check.after_passed == 31
    new.status, new.exit_code, new.stdout = "passed", 0, report([], 32)
    check = evaluate_repair(old, new, SELECTED)
    assert check.eligible and check.remaining_failures == []


@pytest.mark.parametrize("change", [
    {"user_id": uuid4()}, {"project_id": uuid4()}, {"snapshot_id": uuid4()}, {"snapshot_sha256": "b" * 64},
    {"candidate_task_id": uuid4()}, {"candidate_relative_path": "other.py"}, {"candidate_original_sha256": "c" * 64},
    {"candidate_proposed_sha256": sha(PRIOR)}, {"execution_target": "saved_snapshot"}, {"runner": "go"},
    {"timeout_seconds": 60}, {"created_at": NOW - timedelta(seconds=2)}, {"status": "queued", "exit_code": None},
    {"status": "timed_out"}, {"candidate_claimed": False}, {"stdout_truncated": True}, {"stderr_truncated": True},
    {"lease_expires_at": NOW}, {"cleanup_blocked_at": NOW}, {"cancel_requested_at": NOW}, {"worker_id": None},
    {"stdout": report([(SELECTED, "assert 3 == 1")], 31)}, {"stdout": report([("new.py::test_regression", "failed")], 31)},
    {"stdout": report([(OTHER, "assert 6 == 8")], 30)}, {"stdout": report([(OTHER, "assert 6 == 8")], 30, 1)},
    {"stdout": "1 failed, 31 passed in 0.1s"}, {"stdout": "1 failed, 30 passed, 1 xfailed in 0.1s"},
    {"stdout": "1 failed, 31 passed in 0.1s\ntrailing junk"},
])
def test_approval_gate_rejects_stale_wrong_inconclusive_or_nonimproving_evidence(change):
    old, new = pair()
    for key, value in change.items():
        setattr(new, key, value)
    assert not evaluate_repair(old, new, SELECTED).eligible


def test_no_evidence_or_wrong_selected_failure_is_not_approval():
    old, new = pair()
    assert not evaluate_repair(old, None, SELECTED).eligible
    assert not evaluate_repair(None, new, SELECTED).eligible
    assert not evaluate_repair(old, new, "unknown.py::test_unknown").eligible
    assert not evaluate_repair(old, new, OTHER).eligible


def original_proposal_runs():
    baseline, candidate = pair()
    baseline.execution_target = "saved_snapshot"
    baseline.candidate_claimed = False
    return baseline, candidate


@pytest.mark.parametrize("changed", ["scope", "timeout", "timing", "truncated", "different_failure", "new_failure"])
def test_original_proposal_requires_a_complete_matched_baseline_and_target_fix(changed):
    baseline, candidate = original_proposal_runs()
    assert evaluate_saved_snapshot_patch(baseline, candidate, SELECTED).eligible
    if changed == "scope":
        baseline.project_id = uuid4()
    elif changed == "timeout":
        baseline.timeout_seconds = 10
    elif changed == "timing":
        baseline.finished_at = candidate.created_at
    elif changed == "truncated":
        baseline.stdout_truncated = True
    elif changed == "different_failure":
        candidate.stdout = report([(SELECTED, "target still fails")], 31)
    else:
        candidate.stdout = report([("tests/test_other.py::test_regression", "failed")], 31)
    assert not evaluate_saved_snapshot_patch(baseline, candidate, SELECTED).eligible


def test_existing_proposal_binds_exact_evidence_and_rechecks_before_export(monkeypatch):
    baseline, candidate = original_proposal_runs()
    patch = {"relative_path": candidate.candidate_relative_path, "original_sha256": candidate.candidate_original_sha256,
             "proposed_sha256": candidate.candidate_proposed_sha256}
    task = SimpleNamespace(id=candidate.candidate_task_id, snapshot_id=candidate.snapshot_id,
                           path=candidate.candidate_relative_path, patch_status="ready",
                           patched_at=baseline.created_at, patch=dict(patch), repair_workflow=None)
    owner, project = candidate.user_id, candidate.project_id
    monkeypatch.setattr(repair_workflow.settings, "project_test_bound_patch_tasks", {
        task.id: BoundPatchPolicy(proposed_sha256=patch["proposed_sha256"], failure_name=SELECTED),
    })
    monkeypatch.setattr(repair_workflow, "read_snapshot_manifest", lambda *args, **kwargs:
                        SimpleNamespace(snapshot_id=task.snapshot_id, sha256=candidate.snapshot_sha256))

    async def resolve(db, found_owner, found_project, snapshot_id, identity):
        assert (found_owner, found_project, snapshot_id, identity.task_id) == (owner, project, task.snapshot_id, task.id)
        assert identity.proposed_sha256 == patch["proposed_sha256"]

    latest = candidate

    async def matching(*args):
        return latest

    async def before(db, found_candidate):
        assert found_candidate.user_id == owner
        return baseline

    async def found_project(*args):
        return SimpleNamespace(status="ready")

    async def found_job(*args):
        return candidate

    async def found_task(*args):
        return task

    monkeypatch.setattr(repair_workflow, "resolve_candidate", resolve)
    monkeypatch.setattr(repair_workflow, "latest_matching_attempt", matching)
    monkeypatch.setattr(repair_workflow, "prior_saved_snapshot_attempt", before)
    monkeypatch.setattr(repair_workflow, "owned_project", found_project)
    monkeypatch.setattr(repair_workflow, "owned_job", found_job)
    monkeypatch.setattr(repair_workflow, "owned_task", found_task)

    async def verify():
        nonlocal latest
        preview = await repair_workflow.get_repair_state(None, owner, project, candidate.id)
        assert preview["revision_id"] is None and preview["approval_check"]["eligible"]
        assert preview["current_patch"] == patch and not preview["can_generate"]
        for job_id, acknowledge in ((None, False), (baseline.id, True), (candidate.id, False)):
            with pytest.raises(HTTPException) as exc:
                await repair_workflow.bind_repair_approval(None, owner, project, task, job_id, acknowledge)
            assert exc.value.status_code == 409
            assert task.repair_workflow is None
        assert await repair_workflow.bind_repair_approval(None, owner, project, task, candidate.id, True)
        assert not await repair_workflow.bind_repair_approval(None, owner, project, task, candidate.id, True)
        assert task.patch == patch and task.repair_workflow["revisions"] == []
        receipt = task.repair_workflow["candidate_approval"]
        assert receipt["evidence"]["job_id"] == str(candidate.id)
        assert receipt["evidence"]["parent_job_id"] == str(baseline.id)
        assert receipt["evidence"]["remaining_failures"] == [OTHER]
        task.patch_status = "approved"
        await repair_workflow.require_repair_export(None, owner, project, task)

        # A bound receipt stays mandatory even when rollout configuration is removed.
        with monkeypatch.context() as temporary:
            temporary.setattr(repair_workflow.settings, "project_test_bound_patch_tasks", {})
            latest = SimpleNamespace(**{**vars(candidate), "id": uuid4()})
            with pytest.raises(HTTPException) as exc:
                await repair_workflow.require_repair_export(None, owner, project, task)
            assert exc.value.status_code == 409

    asyncio.run(verify())
