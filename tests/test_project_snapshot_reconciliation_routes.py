"""Route regressions using real temporary immutable snapshots and simulated DB decisions.

The fake DB models definite and ambiguous commits. Real PostgreSQL transaction
and deployment testing remains a separate required check.
"""
import asyncio
import copy
import hashlib
import json
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from fastapi import HTTPException

from app.api.v1.routes import project_snapshots as routes
from app.core.config import TestBoundPatchPolicy as BoundPatchPolicy, settings
from app.services import project_snapshots as storage
from app.services.snapshot_publication import read_pending, read_pointer


class Result:
    def __init__(self, value):
        self.value = value

    def scalar_one_or_none(self):
        return self.value

    def one_or_none(self):
        return self.value

    def scalars(self):
        return self

    def all(self):
        return self.value


class Database:
    def __init__(self, project, tasks, failure=None):
        self.project = project
        self.tasks = tasks
        self.saved_project = copy.deepcopy(project)
        self.saved_tasks = copy.deepcopy(tasks)
        self.failure = failure
        self.commits = 0
        self.rollbacks = 0
        self.locked = False
        self.exists = True
        self.before_commit = None

    async def execute(self, query):
        if query._for_update_arg is not None:
            self.locked = True
        sql = str(query)
        if "FROM project_review_tasks" in sql:
            return Result(self.tasks)
        if not self.exists:
            return Result(None)
        if sql.startswith("SELECT projects.snapshot_publication_id "):
            return Result((self.saved_project.snapshot_publication_id,))
        return Result(self.project)

    async def rollback(self):
        self.rollbacks += 1
        self.locked = False
        self.project.__dict__.update(copy.deepcopy(self.saved_project.__dict__))
        for task, saved in zip(self.tasks, self.saved_tasks):
            task.__dict__.update(copy.deepcopy(saved.__dict__))

    async def commit(self):
        assert self.locked
        if self.before_commit:
            self.before_commit()
        if self.failure == "rollback":
            raise OSError("definite commit failure")
        self.saved_project = copy.deepcopy(self.project)
        self.saved_tasks = copy.deepcopy(self.tasks)
        self.commits += 1
        self.locked = False
        if self.failure == "ambiguous":
            raise OSError("commit succeeded but response was lost")


class Request:
    def __init__(self, body, db, expected_snapshot_id=None, *, on_stream=None, service=None):
        self.headers = {"content-length": str(len(body))}
        if expected_snapshot_id is not None:
            self.headers["x-forgepath-expected-snapshot-id"] = str(expected_snapshot_id)
        self.app = SimpleNamespace(state=SimpleNamespace(workspace_indexing_service=service))
        self._body = body
        self._db = db
        self._on_stream = on_stream
        self.streamed = False

    async def stream(self):
        self.streamed = True
        assert not self._db.locked, "Upload streamed while holding a row lock"
        assert self._db.rollbacks > 0, "Initial read transaction was not released"
        if self._on_stream:
            self._on_stream()
        yield self._body


@pytest.fixture
def scenario(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "project_snapshot_directory", str(tmp_path / "sources"))
    owner, project_id = uuid4(), uuid4()
    project = SimpleNamespace(id=project_id, status="created", snapshot_publication_id=None)
    proposed = "def main():\n    return 'fixed'\n"
    task = SimpleNamespace(
        id=uuid4(), path="app/main.py", patch_status="approved",
        patch={"relative_path": "app/main.py", "proposed_sha256": hashlib.sha256(proposed.encode()).hexdigest()},
        applied_snapshot_id=None, applied_at=None,
    )
    db = Database(project, [task])
    body = json.dumps({"files": [{"relative_path": "app/main.py", "content": proposed}]}).encode()
    directory = tmp_path / "sources" / str(owner) / str(project_id)
    return SimpleNamespace(owner=owner, project_id=project_id, directory=directory, db=db, task=task, body=body)


def upload(s, expected=None, **kwargs):
    request = Request(s.body, s.db, expected, **kwargs)
    return asyncio.run(routes.upload_project_snapshot(s.project_id, request, SimpleNamespace(id=s.owner), s.db))


def old_snapshot(s):
    old = storage.store_snapshot(s.owner, s.project_id, storage.SourceSnapshot(files=[
        {"relative_path": "app/main.py", "content": "print('old')\n"},
    ]))
    s.db.project.status = "ready"
    s.db.saved_project.status = "ready"
    return old


def test_upload_pause_rejects_before_reading_source_without_hiding_current_snapshot(scenario, monkeypatch):
    s = scenario
    old = old_snapshot(s)
    monkeypatch.setattr(settings, "project_snapshot_uploads_enabled", False)
    request = Request(s.body, s.db)
    user = SimpleNamespace(id=s.owner)

    with pytest.raises(HTTPException) as exc:
        asyncio.run(routes.upload_project_snapshot(s.project_id, request, user, s.db))

    assert exc.value.status_code == 503
    assert not request.streamed
    assert s.db.commits == 0
    assert asyncio.run(routes.get_project_snapshot(s.project_id, user, s.db))["snapshot_id"] == str(old.snapshot_id)


def test_upload_marks_exact_approved_patch_as_applied(scenario):
    s = scenario
    response = upload(s)
    snapshot_id = UUID(response["snapshot_id"])
    assert response["applied_patch_count"] == 1
    assert response["applied_patch_task_ids"] == [str(s.task.id)]
    assert s.task.patch_status == "applied"
    assert s.task.applied_snapshot_id == snapshot_id
    assert s.task.applied_at is not None
    assert s.db.commits == 1
    assert s.db.saved_project.snapshot_publication_id == snapshot_id
    assert storage.read_snapshot_manifest(s.owner, s.project_id).snapshot_id == snapshot_id


def test_upload_cannot_reconcile_test_bound_patch_without_rechecking_evidence(scenario, monkeypatch):
    s = scenario
    old = old_snapshot(s)
    monkeypatch.setattr(settings, "project_test_bound_patch_tasks", {
        s.task.id: BoundPatchPolicy(proposed_sha256=s.task.patch["proposed_sha256"],
                                    failure_name="tests/test_main.py::test_main"),
    })
    with pytest.raises(HTTPException) as exc:
        upload(s, old.snapshot_id)
    assert exc.value.status_code == 409 and "application precondition" in exc.value.detail
    assert s.db.commits == 0 and s.task.patch_status == "approved"
    assert storage.read_snapshot_manifest(s.owner, s.project_id) == old


def test_upload_rejects_changed_expected_base_snapshot(scenario):
    s = scenario
    old = old_snapshot(s)
    with pytest.raises(HTTPException) as exc:
        upload(s, uuid4())
    assert exc.value.status_code == 409
    assert s.db.commits == 0
    assert storage.read_snapshot_manifest(s.owner, s.project_id) == old


@pytest.mark.parametrize("already_present", [False, True])
def test_recovery_requires_missing_snapshot(scenario, already_present):
    s = scenario
    if already_present:
        old = old_snapshot(s)
        with pytest.raises(HTTPException) as exc:
            upload(s, "missing")
        assert exc.value.status_code == 409
        assert s.db.commits == 0
        assert storage.read_snapshot_manifest(s.owner, s.project_id) == old
    else:
        response = upload(s, "missing")
        assert response["snapshot_id"] == str(storage.read_snapshot_manifest(s.owner, s.project_id).snapshot_id)
        assert s.db.commits == 1


@pytest.mark.parametrize("already_present", [False, True])
def test_commit_failure_keeps_previous_pointer_and_patch_and_index(scenario, monkeypatch, already_present):
    s = scenario
    old = old_snapshot(s) if already_present else None
    s.db.failure = "rollback"
    def before_commit():
        assert read_pointer(s.directory) == (old.snapshot_id if old else None)
        assert read_pending(s.directory) is not None
        with pytest.raises(OSError):
            storage.read_snapshot_manifest(s.owner, s.project_id)
    s.db.before_commit = before_commit
    monkeypatch.setattr(routes, "remove_project_semantic_indexes", lambda *_a, **_k: pytest.fail("Cleanup before commit"))
    with pytest.raises(HTTPException) as exc:
        upload(s, old.snapshot_id if old else "missing", service=object())
    assert exc.value.status_code == 503
    assert read_pending(s.directory) is None
    assert storage.read_snapshot_manifest(s.owner, s.project_id) == old
    assert s.task.patch_status == "approved"
    assert s.task.applied_snapshot_id is None
    assert s.db.commits == 0


def test_ambiguous_commit_is_resolved_using_database_not_exception(scenario):
    s = scenario
    old = old_snapshot(s)
    s.db.failure = "ambiguous"
    with pytest.raises(HTTPException) as exc:
        upload(s, old.snapshot_id)
    assert exc.value.status_code == 503
    committed = s.db.saved_project.snapshot_publication_id
    assert committed != old.snapshot_id
    assert storage.read_snapshot_manifest(s.owner, s.project_id).snapshot_id == committed
    assert s.task.applied_snapshot_id == committed
    assert read_pending(s.directory) is None
    assert storage.read_snapshot_sources(s.owner, s.project_id, old.snapshot_id) == [("app/main.py", "print('old')\n")]


def test_identical_content_reuses_snapshot(scenario):
    s = scenario
    first = upload(s)
    second = upload(s, first["snapshot_id"])
    assert first["snapshot_id"] == second["snapshot_id"]
    assert read_pending(s.directory) is None
    assert len(storage.list_project_snapshot_ids(s.owner, s.project_id)) == 1


def test_deleted_project_is_rejected_after_streaming(scenario):
    s = scenario
    with pytest.raises(HTTPException) as exc:
        upload(s, on_stream=lambda: setattr(s.db, "exists", False))
    assert exc.value.status_code == 404
    assert s.db.commits == 0
    assert not s.directory.exists()


def test_cleanup_runs_only_after_publication(scenario, monkeypatch):
    s = scenario
    old = old_snapshot(s)
    cleanup = []
    def remove(_service, owner, project_id, *, keep_snapshot_id):
        assert s.db.commits == 1
        assert s.db.saved_project.snapshot_publication_id == keep_snapshot_id
        assert read_pending(s.directory) is None
        assert storage.read_snapshot_manifest(owner, project_id).snapshot_id == keep_snapshot_id
        cleanup.append(keep_snapshot_id)
    monkeypatch.setattr(routes, "remove_project_semantic_indexes", remove)
    result = upload(s, old.snapshot_id, service=object())
    assert cleanup == [UUID(result["snapshot_id"])]
    assert not result["index_cleanup_pending"]


def test_cancelled_disk_mutation_is_drained_before_return():
    import threading
    from app.services.snapshot_recovery import durable_io

    async def run():
        started = threading.Event()
        release = threading.Event()
        finished = threading.Event()
        def write():
            started.set()
            if not release.wait(timeout=5):
                raise TimeoutError("test did not release worker")
            finished.set()
        task = asyncio.create_task(durable_io(write))
        try:
            assert await asyncio.to_thread(started.wait, 5)
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert finished.is_set()
    asyncio.run(run())

# TL09.5: real temporary snapshot storage + simulated database decision.
def bound_upload_request(s, old):
    original = "print('old')\n"
    proposed = json.loads(s.body)["files"][0]["content"]
    s.task.snapshot_id = old.snapshot_id
    s.task.patch.update({"original_sha256": hashlib.sha256(original.encode()).hexdigest(), "proposed_code": proposed})
    s.db.saved_tasks = copy.deepcopy(s.db.tasks)
    request = Request(s.body, s.db, old.snapshot_id)
    request.headers["x-forgepath-expected-patch"] = f'{s.task.id}:{s.task.patch["proposed_sha256"]}'
    return request


def test_tl09_bound_upload_publishes_exact_approved_source(scenario):
    s = scenario; old = old_snapshot(s); request = bound_upload_request(s, old)
    result = asyncio.run(routes.upload_project_snapshot(s.project_id, request, SimpleNamespace(id=s.owner), s.db))
    assert result["applied_patch_task_ids"] == [str(s.task.id)]
    assert s.db.commits == 1
    assert s.task.patch_status == "applied"


@pytest.mark.parametrize("change", ["revoked", "other_file", "wrong_hash"])
def test_tl09_bound_upload_rejects_invalid_transition_before_publication(scenario, change):
    s = scenario; old = old_snapshot(s); request = bound_upload_request(s, old)
    if change == "revoked":
        s.task.patch_status = "rejected"
        s.db.saved_tasks = copy.deepcopy(s.db.tasks)
    elif change == "other_file":
        payload = json.loads(s.body)
        payload["files"].append({"relative_path": "extra.py", "content": "x = 2\n"})
        request._body = json.dumps(payload).encode()
        request.headers["content-length"] = str(len(request._body))
    else:
        request.headers["x-forgepath-expected-patch"] = f'{s.task.id}:{"f" * 64}'
    with pytest.raises(HTTPException) as exc:
        asyncio.run(routes.upload_project_snapshot(s.project_id, request, SimpleNamespace(id=s.owner), s.db))
    assert exc.value.status_code == 409
    assert s.db.commits == 0
    assert read_pending(s.directory) is None
    assert storage.read_snapshot_manifest(s.owner, s.project_id) == old
