"""Deterministic repair and test-gate contracts; no real model, sandbox or database."""
import hashlib
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from uuid import uuid4

import pytest
from pydantic import ValidationError

from app.services.test_execution.failure_investigation import (
    InvestigationSelection, InvestigationResult, build_context, context_digest, validate_diagnosis,
)
from app.services.test_execution.result_analysis import build_analysis
from app.services.test_execution.repair_contract import (
    RepairRequest, SavedInvestigation, RepairUnavailable, source_pair, repair_prompt,
    validate_proposal, validate_saved, evaluate_repair,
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
