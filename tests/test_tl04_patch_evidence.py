from datetime import datetime, timezone
from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.models.project_test_job import ProjectTestJob
from app.services.test_execution.candidate import CandidateIdentity
from app.services.test_execution.evidence import evidence_state, matching_attempt_query, build_evidence


def identity():
    return CandidateIdentity(task_id=uuid4(), relative_path="sample.py", snapshot_sha256="a" * 64,
                             original_sha256="b" * 64, proposed_sha256="c" * 64)


def attempt(**changes):
    now = datetime.now(timezone.utc)
    return SimpleNamespace(**{**dict(id=uuid4(), runner="pytest", timeout_seconds=120,
        status="passed", phase="passed", created_at=now, started_at=now, finished_at=now,
        exit_code=0, duration_ms=10, stdout_truncated=False, stderr_truncated=False,
        candidate_claimed=True, worker_id="worker", lease_expires_at=None, cleanup_blocked_at=None,
        cancel_requested_at=None), **changes})


@pytest.mark.parametrize("changes,state", [
    ({}, "passed"), ({"status": "failed", "exit_code": 1}, "failed"),
    ({"status": "queued", "phase": "queued"}, "pending"),
    ({"status": "running", "phase": "running"}, "pending"),
    ({"status": "running", "phase": "cleanup_blocked"}, "inconclusive"),
    ({"status": "running", "phase": "awaiting_recovery"}, "inconclusive"),
    ({"status": "running", "phase": "cancelling"}, "inconclusive"),
    ({"status": "timed_out"}, "inconclusive"), ({"status": "stale"}, "inconclusive"),
    ({"status": "cancelled"}, "inconclusive"), ({"status": "error"}, "inconclusive"),
    ({"candidate_claimed": False}, "inconclusive"), ({"worker_id": None}, "inconclusive"),
    ({"exit_code": 1}, "inconclusive"), ({"status": "failed"}, "inconclusive"),
    ({"exit_code": None}, "inconclusive"), ({"finished_at": None}, "inconclusive"),
    ({"started_at": None}, "inconclusive"), ({"duration_ms": None}, "inconclusive"),
    ({"duration_ms": -1}, "inconclusive"),
    ({"cleanup_blocked_at": datetime.now(timezone.utc)}, "inconclusive"),
    ({"cancel_requested_at": datetime.now(timezone.utc)}, "inconclusive"),
    ({"lease_expires_at": datetime.now(timezone.utc)}, "inconclusive"),
])
def test_evidence_classification(changes, state):
    assert evidence_state(attempt(**changes)) == state


def test_evidence_contract_and_empty_history():
    candidate = identity()
    project, snapshot = uuid4(), uuid4()
    empty = build_evidence(project, snapshot, candidate, None)
    assert empty.state == "not_tested" and empty.latest_attempt is None
    failed = build_evidence(project, snapshot, candidate, attempt(status="failed", exit_code=1))
    assert failed.state == "failed" and failed.latest_attempt.exit_code == 1
    assert failed.candidate == candidate and failed.snapshot_id == snapshot and failed.project_id == project
    assert "stdout" not in failed.latest_attempt.model_dump()


def test_exact_query_filters_every_identity_field_and_target():
    candidate, owner, project, snapshot = identity(), uuid4(), uuid4(), uuid4()
    statement = matching_attempt_query(owner, project, snapshot, candidate)
    params = statement.compile().params
    assert set(params.values()) >= {owner, project, snapshot, candidate.task_id, candidate.relative_path,
                                    candidate.snapshot_sha256, candidate.original_sha256, candidate.proposed_sha256,
                                    "proposed_patch", 1}
    sql = str(statement)
    for field in ("user_id", "project_id", "snapshot_id", "snapshot_sha256", "execution_target",
                  "candidate_task_id", "candidate_relative_path", "candidate_original_sha256", "candidate_proposed_sha256"):
        assert f"project_test_jobs.{field} =" in sql
    assert "ORDER BY project_test_jobs.created_at DESC, project_test_jobs.id DESC" in sql
