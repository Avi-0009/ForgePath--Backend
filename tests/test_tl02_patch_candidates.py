"""TL02 contract and read-only source validation; no real database or AI calls."""
import hashlib
from uuid import uuid4

import pytest
from pydantic import ValidationError

from app.api.v1.routes.project_execution import ProjectTestRequest
from app.api.v1.routes.project_test_jobs import SubmitTestJob
from app.services.code_patch import _PatchProposal, _build_patch_response, verified_candidate_patch
from app.services import project_snapshots as snapshots


def test_candidate_patch_requires_exact_persisted_proposal():
    source = "value = 1\n"
    patch = _build_patch_response("sample.py", source, hashlib.sha256(source.encode()).hexdigest(),
                                  _PatchProposal(summary="Update value", proposed_code="value = 2\n")).model_dump(mode="json")
    assert verified_candidate_patch("sample.py", source, patch) is not None
    assert verified_candidate_patch("other.py", source, patch) is None
    assert verified_candidate_patch("sample.py", "value = 3\n", patch) is None
    for change in ({"original_sha256": "0" * 64}, {"proposed_sha256": "0" * 64},
                   {"proposed_code": "value = 4\n"}, {"diff": "forged"}, {"patch_applied": True}, {"unexpected": True}):
        assert verified_candidate_patch("sample.py", source, {**patch, **change}) is None
    incomplete = {key: value for key, value in patch.items() if key != "patch_applied"}
    assert verified_candidate_patch("sample.py", source, incomplete) is None


@pytest.mark.parametrize("model,extra", [(ProjectTestRequest, {}), (SubmitTestJob, {"request_id": uuid4()})])
def test_candidate_execution_is_rejected_and_snapshot_is_backward_compatible(model, extra):
    payload = dict(expected_snapshot_id=uuid4(), runner="pytest", approval="run", **extra)
    assert model.model_validate(payload).execution_target == "saved_snapshot"
    assert model.model_validate({**payload, "execution_target": "saved_snapshot"}).execution_target == "saved_snapshot"
    with pytest.raises(ValidationError):
        model.model_validate({**payload, "execution_target": "proposed_patch"})
    with pytest.raises(ValidationError):
        model.model_validate({**payload, "task_id": uuid4()})


def test_read_only_snapshot_access_does_not_create_storage(tmp_path, monkeypatch):
    missing = tmp_path / "not-created"
    monkeypatch.setattr(snapshots.settings, "project_snapshot_directory", str(missing))
    with pytest.raises(snapshots.SnapshotConfigurationError):
        snapshots.read_snapshot_manifest(uuid4(), uuid4(), read_only=True)
    assert not missing.exists()


def test_read_only_snapshot_access_preserves_source_and_manifest(tmp_path, monkeypatch):
    root = tmp_path / "private"
    monkeypatch.setattr(snapshots.settings, "project_snapshot_directory", str(root))
    user, project = uuid4(), uuid4()
    manifest = snapshots.store_snapshot(user, project, snapshots.SourceSnapshot(files=[
        snapshots.SourceFile(relative_path="sample.py", content="value = 1\n")]))
    before = {p.relative_to(root): (p.read_bytes(), p.stat().st_mtime_ns, p.stat().st_mode) for p in root.rglob("*") if p.is_file()}
    assert snapshots.read_snapshot_manifest(user, project, read_only=True) == manifest
    assert snapshots.read_snapshot_sources(user, project, manifest.snapshot_id, read_only=True) == [("sample.py", "value = 1\n")]
    after = {p.relative_to(root): (p.read_bytes(), p.stat().st_mtime_ns, p.stat().st_mode) for p in root.rglob("*") if p.is_file()}
    assert before == after
