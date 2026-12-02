"""TL05 parser/comparison regressions, no AI, Docker, or source writes."""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.services.test_execution.result_analysis import build_analysis, summarize_job


NOW = datetime.now(timezone.utc)
BEFORE = """...F.....F..F......F....F....... [100%]
=========================== short test summary info ============================
FAILED tests/test_cancellation.py::test_repeated_cancel_is_idempotent - AssertionError: assert 22 == 20
FAILED tests/test_checkout.py::test_partial_cart - AssertionError: assert 6 == 8
FAILED tests/test_inventory.py::test_negative - Failed: DID NOT RAISE ValidationError
FAILED tests/test_pricing.py::test_threshold - assert 0 == 1000
FAILED tests/test_reports.py::test_revenue - assert 1500 == 0
5 failed, 27 passed in 0.07s
"""
AFTER = BEFORE.replace("assert 22 == 20", "assert 2 == 1")


def job(**changes):
    return SimpleNamespace(**{**dict(id=uuid4(), user_id=uuid4(), project_id=uuid4(), snapshot_id=uuid4(),
        snapshot_sha256="a" * 64, runner="pytest", timeout_seconds=120, execution_target="saved_snapshot",
        candidate_claimed=False, status="failed", exit_code=1, worker_id="worker", duration_ms=10,
        created_at=NOW - timedelta(seconds=5), started_at=NOW - timedelta(seconds=4), finished_at=NOW,
        cancel_requested_at=None, cleanup_blocked_at=None, lease_expires_at=None,
        stdout=BEFORE, stderr="", stdout_truncated=False, stderr_truncated=False), **changes})


def candidate(base, **changes):
    return job(**{**vars(base), "id": uuid4(), "execution_target": "proposed_patch", "candidate_claimed": True,
        "created_at": NOW + timedelta(seconds=1), "started_at": NOW + timedelta(seconds=2),
        "finished_at": NOW + timedelta(seconds=3), "stdout": AFTER, **changes})


def test_stockroom_same_totals_changed_failure():
    base = job()
    result = build_analysis(candidate(base), base)
    assert result.report.summary.counts.passed == 27
    assert result.report.summary.counts.failed == 5
    comparison = result.comparison
    assert comparison.state == "compared" and comparison.baseline.job_id == base.id
    assert comparison.delta.passed == comparison.delta.failed == 0
    assert comparison.failure_comparison_available
    assert not comparison.resolved and not comparison.introduced
    changed = [item for item in comparison.persistent if item.detail_status == "changed"]
    assert len(comparison.persistent) == 5 and len(changed) == 1
    assert changed[0].name.endswith("test_repeated_cancel_is_idempotent")
    assert changed[0].before == "AssertionError: assert 22 == 20"
    assert changed[0].after == "AssertionError: assert 2 == 1"


def test_resolved_new_and_persistent_failures():
    base = job(stdout="= short test summary info =\nFAILED a.py::test_one - old\nFAILED a.py::test_two - same\n2 failed, 3 passed in 0.2s\n")
    result = build_analysis(candidate(base, stdout="= short test summary info =\nFAILED a.py::test_two - same\nFAILED a.py::test_three - new\n2 failed, 3 passed in 0.1s\n"), base).comparison
    assert result.resolved == ["a.py::test_one"] and result.introduced == ["a.py::test_three"]
    assert result.persistent[0].detail_status == "same"


@pytest.mark.parametrize("updates", [
    {"status": "queued"}, {"status": "running"}, {"status": "cancelled"}, {"status": "stale"},
    {"status": "timed_out"}, {"stdout_truncated": True}, {"stderr_truncated": True},
    {"stdout": ""}, {"stdout": "27 passed"}, {"stdout": "no tests ran in 0.07s"},
    {"stdout": "1 passed in 0.1s"}, {"stdout": "5 failed, 27 passed in 0.07s\nother output"},
    {"stdout": "5 failed, 5 failed in 0.1s"}, {"stdout": "99999999 failed in 0.1s"},
    {"started_at": None}, {"finished_at": None}, {"cleanup_blocked_at": NOW}, {"cancel_requested_at": NOW},
    {"lease_expires_at": NOW}, {"worker_id": None}, {"duration_ms": -1},
    {"execution_target": "proposed_patch", "candidate_claimed": False},
])
def test_incomplete_and_conflicting_runs_are_unavailable(updates):
    result = summarize_job(job(**updates))
    assert result.state == "unavailable" and result.counts is None


def test_pytest_counts_skip_xfail_warnings():
    result = summarize_job(job(status="passed", exit_code=0,
        stdout="\x1b[32m=== 3 passed, 1 skipped, 2 xfailed, 1 xpassed, 2 warnings in 0.2s ===\x1b[0m"))
    assert result.counts.passed == 3 and result.counts.skipped == 1 and result.counts.xfailed == 2
    assert result.counts.xpassed == 1 and not result.failure_list_complete


def test_incomplete_failure_lists_do_not_infer_resolved():
    base = job(stdout="5 failed, 27 passed in 0.1s")
    comp = build_analysis(candidate(base), base).comparison
    assert comp.state == "compared" and not comp.failure_comparison_available
    assert not comp.resolved and not comp.introduced and not comp.persistent


def test_missing_details_not_marked_unchanged():
    base = job(stdout="= short test summary info =\nFAILED a.py::test_one\n1 failed in 0.1s")
    comp = build_analysis(candidate(base, stdout=base.stdout), base).comparison
    assert comp.persistent[0].detail_status == "unavailable"


@pytest.mark.parametrize("prefix", ["#", "ℹ"])
def test_node_reporter_counts(prefix):
    output = "\n".join(f"{prefix} {key} {value}" for key, value in
        [("tests", 5), ("suites", 1), ("pass", 2), ("fail", 1), ("cancelled", 0), ("skipped", 1), ("todo", 1), ("duration_ms", 17)])
    result = summarize_job(job(runner="npm", stdout=output))
    assert result.format == "node_test" and result.counts.passed == 2 and result.counts.todo == 1
    assert not result.failure_list_complete
    assert summarize_job(job(runner="npm", stdout=output.replace("tests 5", "tests 9"))).state == "unavailable"


def test_go_package_counts_not_test_counts():
    output = "ok\t example.com/one\t0.002s\nFAIL\t example.com/two\t0.003s\n?\t example.com/three\t[no test files]\nFAIL\n"
    result = summarize_job(job(runner="go", stdout=output))
    assert result.unit == "package" and result.counts.passed == result.counts.failed == result.counts.skipped == 1
    assert result.failures[0].name == "example.com/two"
    build = summarize_job(job(runner="go", stdout="FAIL\texample.com/a [build failed]\nFAIL\n"))
    assert build.counts.errors == 1 and not build.failure_list_complete


@pytest.mark.parametrize("changes", [{"user_id": uuid4()}, {"project_id": uuid4()}, {"snapshot_id": uuid4()},
    {"snapshot_sha256": "b" * 64}, {"runner": "npm"}, {"timeout_seconds": 60},
    {"created_at": NOW + timedelta(seconds=10)}])
def test_wrong_baseline_rejected(changes):
    base = job()
    with pytest.raises(ValueError, match="baseline identity"):
        build_analysis(candidate(base), job(**{**vars(base), **changes}))


def test_no_baseline_and_pending_baseline():
    base = job()
    assert build_analysis(candidate(base)).comparison.state == "no_baseline"
    base.finished_at = NOW + timedelta(seconds=2)
    assert build_analysis(candidate(base), base).comparison.state == "unavailable"


def test_saved_snapshot_has_no_comparison():
    assert build_analysis(job()).comparison is None
