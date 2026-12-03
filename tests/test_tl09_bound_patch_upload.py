"""Exact source and approval preconditions; no provider requests."""
import asyncio
import hashlib
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import HTTPException
from app.services import bound_patch_upload as bound


def fixture(monkeypatch):
    owner, project, task_id, snapshot = (uuid4() for _ in range(4))
    base = {"target.py": "x = 1\n", "other.py": "y = 1\n"}
    after = {**base, "target.py": "x = 2\n"}
    digest = lambda content: hashlib.sha256(content.encode()).hexdigest()
    task = SimpleNamespace(id=task_id, snapshot_id=snapshot, path="target.py", patch_status="approved", patch={
        "relative_path": "target.py", "proposed_code": after["target.py"],
        "original_sha256": digest(base["target.py"]), "proposed_sha256": digest(after["target.py"]),
    })
    calls = []
    async def evidence(*args):
        calls.append("evidence")
    monkeypatch.setattr(bound, "require_repair_export", evidence)
    monkeypatch.setattr(bound, "read_snapshot_sources", lambda *args, **kwargs: list(base.items()))
    current = SimpleNamespace(snapshot_id=snapshot)
    precondition = (task_id, task.patch["proposed_sha256"])
    def run(uploaded=None, tasks=None):
        return asyncio.run(bound.verify_bound_patch_upload(None, owner, project, current,
            [task] if tasks is None else tasks, (after if uploaded is None else uploaded).items(), precondition))
    return SimpleNamespace(task=task, run=run, base=base, after=after, calls=calls, precondition=precondition, snapshot=snapshot)


def test_bound_patch_allows_only_exact_overlay(monkeypatch):
    f = fixture(monkeypatch)
    f.run()
    assert f.calls == ["evidence"]


@pytest.mark.parametrize("change", ["extra", "unrelated", "missing", "wrong_target"])
def test_bound_patch_rejects_other_source_changes(monkeypatch, change):
    f = fixture(monkeypatch); uploaded = dict(f.after)
    if change == "extra": uploaded["extra.py"] = "z = 1"
    elif change == "unrelated": uploaded["other.py"] = "y = 2"
    elif change == "missing": del uploaded["other.py"]
    else: uploaded["target.py"] = f.base["target.py"]
    with pytest.raises(HTTPException) as exc: f.run(uploaded)
    assert exc.value.status_code == 409


@pytest.mark.parametrize("change", ["revoked", "snapshot", "hash", "missing"])
def test_bound_patch_rejects_changed_authorization(monkeypatch, change):
    f = fixture(monkeypatch)
    if change == "revoked": f.task.patch_status = "rejected"
    elif change == "snapshot": f.task.snapshot_id = uuid4()
    elif change == "hash": f.task.patch["proposed_sha256"] = "f" * 64
    with pytest.raises(HTTPException) as exc: f.run(tasks=[] if change == "missing" else None)
    assert exc.value.status_code == 409 and not f.calls


def test_bound_patch_rejects_stale_test_evidence(monkeypatch):
    f = fixture(monkeypatch)
    async def stale(*args): raise HTTPException(409, "Stale test evidence")
    monkeypatch.setattr(bound, "require_repair_export", stale)
    with pytest.raises(HTTPException) as exc: f.run()
    assert exc.value.status_code == 409


def test_header_requires_exact_uuid_hash_and_base(monkeypatch):
    f = fixture(monkeypatch)
    task, digest = f.precondition
    assert bound.parse_patch_precondition(None, None) is None
    assert bound.parse_patch_precondition(f"{task}:{digest}", f.snapshot) == f.precondition
    for value, base in [("wrong", f.snapshot), (f"{task}:short", f.snapshot), (f"{task}:{digest}", None)]:
        with pytest.raises(HTTPException) as exc: bound.parse_patch_precondition(value, base)
        assert exc.value.status_code == 400
