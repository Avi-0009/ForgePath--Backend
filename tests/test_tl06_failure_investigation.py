"""TL06 pure contract tests: no Docker, database, filesystem or provider calls."""
import hashlib
import json
from uuid import uuid4

import pytest
from pydantic import ValidationError

from app.services.test_execution.failure_investigation import (
    InvestigationSelection, InvestigationRequest, InvestigationUnavailable, build_context, validate_diagnosis,
    canonical_context, MAX_EXCERPT,
)
from app.services.test_execution.result_analysis import JobAnalysis, RunReport, TestSummary as RunnerSummary, Failure, ReportedCounts, compare_reports


def sha(value):
    return hashlib.sha256(value.encode()).hexdigest()


def fixture():
    files = {"tests/test_cancellation.py": "def test_cancel():\n    assert audit_count == 1\n",
             "stockroom/orders.py": "release_stock()\naudit()\n", "stockroom/application.py": "cancel_order()\n"}
    proposed = "if not cancelled: release_stock()\naudit()\n"
    snapshot = sha("snapshot")
    identity = {"task_id": str(uuid4()), "relative_path": "stockroom/orders.py", "snapshot_sha256": snapshot,
                "original_sha256": sha(files["stockroom/orders.py"]), "proposed_sha256": sha(proposed)}
    name = "tests/test_cancellation.py::test_cancel"
    def report(detail):
        return RunReport(job_id=uuid4(), status="failed", runner="pytest", timeout_seconds=120, finished_at=None,
            summary=RunnerSummary(state="parsed", format="pytest", unit="test", counts=ReportedCounts(passed=27, failed=5, skipped=0),
                failures=[Failure(name=name, detail=detail)], failure_list_complete=True))
    before, after = report("AssertionError: assert 22 == 20"), report("AssertionError: assert 2 == 1")
    analysis = JobAnalysis(project_id=uuid4(), snapshot_id=uuid4(), snapshot_sha256=snapshot,
        execution_target="proposed_patch", report=after, comparison=compare_reports(after, before))
    return analysis, InvestigationSelection(failure_name=name), files, identity, proposed


def preview():
    analysis, selection, files, identity, proposed = fixture()
    return build_context(analysis, selection, files, candidate=identity, proposed_code=proposed)


def test_exact_candidate_source_and_baseline():
    analysis, selection, files, identity, proposed = fixture()
    before = dict(files)
    data = build_context(analysis, selection, files, candidate=identity, proposed_code=proposed)
    assert data.context.failure_detail == "AssertionError: assert 2 == 1"
    assert data.context.baseline_detail == "AssertionError: assert 22 == 20"
    assert [x.version for x in data.context.excerpts] == ["saved_snapshot", "saved_snapshot", "proposed_patch"]
    assert data.context.excerpts[-1].text == proposed
    assert data.context.candidate == identity and files == before
    assert data.context_sha256 == sha(canonical_context(data.context))
    assert build_context(analysis, selection, files, candidate=identity, proposed_code=proposed).context_sha256 == data.context_sha256


@pytest.mark.parametrize("field", ["snapshot_sha256", "original_sha256", "proposed_sha256", "relative_path"])
def test_candidate_identity_cannot_be_substituted(field):
    analysis, selection, files, identity, proposed = fixture()
    with pytest.raises(InvestigationUnavailable):
        build_context(analysis, selection, files, candidate={**identity, field: "wrong"}, proposed_code=proposed)


@pytest.mark.parametrize("change", ["unknown_failure", "unparsed", "partial", "passed", "npm", "no_detail", "missing_path", "candidate_missing"])
def test_unusable_evidence_rejected(change):
    analysis, selection, files, identity, proposed = fixture()
    if change == "unknown_failure": selection = InvestigationSelection(failure_name="test_unknown")
    if change == "unparsed": analysis.report.summary.state = "unavailable"
    if change == "partial": analysis.report.summary.failure_list_complete = False
    if change == "passed": analysis.report.status = "passed"
    if change == "npm": analysis.report.runner = "npm"
    if change == "no_detail": analysis.report.summary.failures[0].detail = None
    if change == "missing_path": files.pop("tests/test_cancellation.py")
    if change == "candidate_missing": identity, proposed = None, None
    with pytest.raises(InvestigationUnavailable):
        build_context(analysis, selection, files, candidate=identity, proposed_code=proposed)


def test_saved_snapshot_has_no_candidate_and_optional_paths_are_exact():
    analysis, selection, files, _, _ = fixture()
    analysis.execution_target = "saved_snapshot"
    analysis.comparison = None
    selection = InvestigationSelection(failure_name=selection.failure_name, additional_paths=["stockroom/application.py"])
    result = build_context(analysis, selection, files)
    assert result.context.candidate is None and result.context.baseline_detail is None
    assert len(result.context.excerpts) == 2
    with pytest.raises(InvestigationUnavailable):
        build_context(analysis, InvestigationSelection(failure_name=selection.failure_name, additional_paths=["../secret"]), files)


def test_context_digest_changes_and_truncation_is_explicit():
    analysis, selection, files, identity, proposed = fixture()
    original = build_context(analysis, selection, files, candidate=identity, proposed_code=proposed)
    files["tests/test_cancellation.py"] = "x" * (MAX_EXCERPT + 100)
    changed = build_context(analysis, selection, files, candidate=identity, proposed_code=proposed)
    assert changed.context_sha256 != original.context_sha256
    assert changed.context.excerpts[0].truncated and len(changed.context.excerpts[0].text) == MAX_EXCERPT


@pytest.mark.parametrize("change", [{"additional_paths": ["a", "a"]}, {"additional_paths": ["a", "b", "c"]}, {"additional_paths": [""]}, {"source": "untrusted code"}, {"failure_name": ""}])
def test_selection_strict(change):
    with pytest.raises(ValidationError):
        InvestigationSelection.model_validate({"failure_name": "sample.py::test_x", **change})


@pytest.mark.parametrize("change", [{"approval": "run"}, {"context_sha256": "bad"}, {"proposed_code": "untrusted"}])
def test_request_requires_explicit_consent(change):
    with pytest.raises(ValidationError):
        InvestigationRequest.model_validate({"failure_name": "sample.py::test_x", "context_sha256": "a" * 64, "approval": "investigate", **change})


def diagnosis():
    return {"summary": "The failure changed.", "likely_cause": "The audit call remains unconditional.",
            "patch_effect": "The inventory change did not fix duplicate auditing.",
            "evidence": [{"source_id": "failure", "quote": "assert 2 == 1"}, {"source_id": "source_3", "quote": "audit()"}],
            "files_to_inspect": ["stockroom/orders.py"], "recommended_checks": ["Verify one audit event."], "limitations": []}


def test_diagnosis_quotes_are_checked():
    data = preview()
    result = validate_diagnosis(json.dumps(diagnosis()), data.context)
    assert result.evidence[1].quote == "audit()"


@pytest.mark.parametrize("change", [
    {"evidence": [{"source_id": "failure", "quote": "fabricated"}]},
    {"evidence": [{"source_id": "foreign", "quote": "audit()"}]},
    {"evidence": [{"source_id": "failure", "quote": "assert 2 == 1"}]},
    {"evidence": [{"source_id": "source_3", "quote": "audit()"}]},
    {"files_to_inspect": ["../outside.py"]}, {"patch": "replacement code"}, {"summary": " "},
    {"recommended_checks": []}, {"limitations": ["x" * 2001]},
])
def test_invalid_ai_output_rejected(change):
    with pytest.raises(InvestigationUnavailable):
        validate_diagnosis(json.dumps({**diagnosis(), **change}), preview().context)
