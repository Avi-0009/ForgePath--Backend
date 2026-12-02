"""Candidate staging, request boundaries and migration guard without a live DB or Docker."""
import hashlib
import runpy
from pathlib import Path
from uuid import uuid4

import pytest
from pydantic import ValidationError
from sqlalchemy import create_engine
from sqlalchemy.exc import IntegrityError
from alembic.migration import MigrationContext
from alembic.operations import Operations

from app.api.v1.routes.project_test_jobs import SubmitTestJob
from app.api.v1.routes.project_execution import ProjectTestRequest
from app.services import project_snapshots as snapshots
from app.services.test_execution import project_runner, sandbox
from app.services.test_execution.candidate import CandidateIdentity, CandidateChanged, ResolvedCandidate, overlay_candidate


def sha(value):
    return hashlib.sha256(value.encode()).hexdigest()


def candidate(snapshot_hash, *, code="value = 2\n", path="sample.py", original="value = 1\n"):
    return ResolvedCandidate(CandidateIdentity(task_id=uuid4(), relative_path=path,
        snapshot_sha256=snapshot_hash, original_sha256=sha(original), proposed_sha256=sha(code)), code)


def test_queued_candidate_contract_requires_full_identity_and_no_source_content():
    base = dict(request_id=uuid4(), expected_snapshot_id=uuid4(), runner="pytest", approval="run")
    identity = candidate("a" * 64).identity
    assert SubmitTestJob(**base).execution_target == "saved_snapshot"
    payload = SubmitTestJob(**base, execution_target="proposed_patch", candidate=identity)
    assert payload.candidate == identity
    for changes in ({"execution_target": "proposed_patch"}, {"candidate": identity},
                    {"execution_target": "proposed_patch", "candidate": {**identity.model_dump(), "proposed_code": "x"}},
                    {"execution_target": "proposed_patch", "candidate": {**identity.model_dump(), "snapshot_sha256": "bad"}}):
        with pytest.raises(ValidationError):
            SubmitTestJob(**base, **changes)
    with pytest.raises(ValidationError):
        ProjectTestRequest(expected_snapshot_id=base["expected_snapshot_id"], runner="pytest", approval="run",
                           execution_target="proposed_patch", candidate=identity)


def test_overlay_does_not_mutate_original_and_rejects_forgery():
    files = {"sample.py": "value = 1\n", "other.py": "other = True\n"}
    selected = candidate("a" * 64)
    assert overlay_candidate(files, selected) == {"sample.py": "value = 2\n", "other.py": "other = True\n"}
    assert files["sample.py"] == "value = 1\n"
    for invalid in (ResolvedCandidate(selected.identity, "value = 9\n"),
                    candidate("a" * 64, original="other"),
                    candidate("a" * 64, path="../sample.py"),
                    candidate("a" * 64, code="value = 1\n"),
                    candidate("a" * 64, code="bad\x00content")):
        with pytest.raises(CandidateChanged):
            overlay_candidate(files, invalid)


def test_candidate_runs_disposable_overlay_and_preserves_snapshot(tmp_path, monkeypatch):
    root = tmp_path / "private"
    monkeypatch.setattr(snapshots.settings, "project_snapshot_directory", str(root))
    owner, project = uuid4(), uuid4()
    manifest = snapshots.store_snapshot(owner, project, snapshots.SourceSnapshot(files=[
        {"relative_path": "sample.py", "content": "value = 1\n"},
        {"relative_path": "test_sample.py", "content": "def test_ok(): assert True\n"}]))
    selected = candidate(manifest.sha256)
    before = {p.relative_to(root): (p.read_bytes(), p.stat().st_mtime_ns) for p in root.rglob("*") if p.is_file()}
    staged = []
    def fake_run(*, snapshot, **_):
        staged.append(snapshot)
        expected = "value = 2\n" if len(staged) == 1 else "value = 1\n"
        assert (snapshot / "sample.py").read_text() == expected
        assert (snapshot / "test_sample.py").read_text() == "def test_ok(): assert True\n"
        return sandbox.SandboxResult(0, False, "passed", "", False, False)
    monkeypatch.setattr(sandbox, "_run_prepared_snapshot", fake_run)
    args = dict(user_id=owner, project_id=project, expected_snapshot_id=manifest.snapshot_id,
                expected_snapshot_sha256=manifest.sha256, runner="pytest", timeout_seconds=120, streamed=True)
    assert project_runner.execute_project_tests(**args, candidate=selected).status == "passed"
    assert project_runner.execute_project_tests(**args).status == "passed"
    assert all(not path.exists() for path in staged)
    assert before == {p.relative_to(root): (p.read_bytes(), p.stat().st_mtime_ns) for p in root.rglob("*") if p.is_file()}
    assert snapshots.read_snapshot_manifest(owner, project) == manifest
    monkeypatch.setattr(sandbox, "_run_prepared_snapshot", lambda **_: pytest.fail("invalid candidate executed"))
    with pytest.raises(CandidateChanged):
        project_runner.execute_project_tests(**args, candidate=ResolvedCandidate(selected.identity, "tampered"))
    with pytest.raises(CandidateChanged):
        project_runner.execute_project_tests(**{**args, "streamed": False}, candidate=selected)
    snapshots.store_snapshot(owner, project, snapshots.SourceSnapshot(files=[{"relative_path": "sample.py", "content": "value = 3\n"}]))
    with pytest.raises(project_runner.ProjectSnapshotChanged):
        project_runner.execute_project_tests(**args, candidate=selected)


def test_tl03_migration_preserves_history_and_old_worker_cannot_claim():
    migration = runpy.run_path(str(Path(__file__).resolve().parents[1] / "alembic/versions/e9b4a2c71360_candidate_test_jobs.py"))
    engine = create_engine("sqlite:///:memory:")
    try:
        with engine.begin() as conn:
            conn.exec_driver_sql("CREATE TABLE project_test_jobs (id INTEGER PRIMARY KEY, status TEXT, stdout TEXT)")
            conn.exec_driver_sql("INSERT INTO project_test_jobs VALUES (1, 'passed', 'old result')")
            with Operations.context(MigrationContext.configure(conn)):
                migration["upgrade"]()
                assert conn.exec_driver_sql("SELECT execution_target, stdout FROM project_test_jobs WHERE id=1").one() == ("saved_snapshot", "old result")
                conn.exec_driver_sql("INSERT INTO project_test_jobs (id,status,execution_target,candidate_task_id,candidate_relative_path,candidate_original_sha256,candidate_proposed_sha256) VALUES (2,'queued','proposed_patch',?,?,?,?)", (uuid4().hex, "sample.py", "a"*64, "b"*64))
                with pytest.raises(IntegrityError):
                    conn.exec_driver_sql("UPDATE project_test_jobs SET status='running' WHERE id=2")
                conn.exec_driver_sql("UPDATE project_test_jobs SET status='running',candidate_claimed=true WHERE id=2")
                with pytest.raises(RuntimeError, match="preserve the evidence"):
                    migration["downgrade"]()
                # Only the disposable test fixture is deleted to test safe downgrade.
                conn.exec_driver_sql("DELETE FROM project_test_jobs WHERE id=2")
                migration["downgrade"]()
                assert conn.exec_driver_sql("SELECT * FROM project_test_jobs").one() == (1, "passed", "old result")
    finally:
        engine.dispose()
