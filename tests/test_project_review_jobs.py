"""Offline lease SQL and worker behavior checks; no model or database connections."""
import asyncio
import pytest
from fastapi import HTTPException
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

from sqlalchemy.dialects import postgresql
from app.core.config import settings
from app.services import project_review_agent as worker
from app.services.project_review_jobs import expire_reviews, write_owned_review
from app.api.v1.routes import project_reviews as routes


def test_disabled_review_submissions_do_not_enqueue(monkeypatch):
    async def check():
        snapshot_id = uuid4()
        user = SimpleNamespace(id=uuid4())
        project = SimpleNamespace(status="ready")
        db = SimpleNamespace(
            execute=AsyncMock(side_effect=[
                None,
                SimpleNamespace(scalar_one_or_none=lambda: project),
                SimpleNamespace(scalar_one_or_none=lambda: None),
            ]),
            add=AsyncMock(),
            commit=AsyncMock(),
        )
        monkeypatch.setattr(routes.settings, "project_review_submissions_enabled", False)
        monkeypatch.setattr(routes, "read_snapshot_manifest", lambda *_: SimpleNamespace(snapshot_id=snapshot_id))
        monkeypatch.setattr(routes, "expire_reviews", AsyncMock())
        with pytest.raises(HTTPException) as error:
            await routes.start_project_review(uuid4(), user, db)
        assert error.value.status_code == 503
        db.add.assert_not_called()
        db.commit.assert_not_awaited()

    asyncio.run(check())


def test_claim_and_progress_are_fenced_by_token_status_and_database_time():
    async def check():
        db = SimpleNamespace(execute=AsyncMock(return_value=SimpleNamespace(rowcount=1)), commit=AsyncMock())
        token = uuid4()
        assert await write_owned_review(db, uuid4(), token, claim=True, status="running")
        statement = db.execute.call_args.args[0]
        compiled = statement.compile(dialect=postgresql.dialect())
        sql = str(compiled)
        assert "lease_token =" in sql and "lease_expires_at > now()" in sql
        assert "queued" in compiled.params.values() and token in compiled.params.values()
        db.execute.return_value.rowcount = 0
        assert not await write_owned_review(db, uuid4(), token, status="completed")
        assert db.execute.call_args.args[0].compile().params["lease_expires_at"] is None
    asyncio.run(check())


def test_recovery_is_owner_scoped_and_does_not_requeue_work():
    async def check():
        db = SimpleNamespace(execute=AsyncMock())
        owner = uuid4()
        await expire_reviews(db, owner)
        assert db.execute.await_count == 2
        queued = db.execute.await_args_list[0].args[0].compile(dialect=postgresql.dialect())
        running = db.execute.await_args_list[1].args[0].compile(dialect=postgresql.dialect())
        assert owner in queued.params.values() and owner in running.params.values()
        assert "queued" in queued.params.values()
        assert "interrupted" in running.params.values()
        assert "lease_expires_at <= now()" in str(running)
    asyncio.run(check())


def setup_worker(monkeypatch, writes, answer=None):
    class Session:
        async def __aenter__(self):
            return self
        async def __aexit__(self, *_):
            pass
    monkeypatch.setattr(worker, "SessionLocal", Session)
    monkeypatch.setattr(worker, "write_owned_review", writes)
    monkeypatch.setattr(worker, "load_user_ai_choice", AsyncMock(return_value=None))
    class MatchingSnapshot:
        def __eq__(self, _other):
            return True
    monkeypatch.setattr(
        worker,
        "read_snapshot_manifest",
        lambda *_: SimpleNamespace(snapshot_id=MatchingSnapshot()),
    )
    monkeypatch.setattr(worker, "read_snapshot_sources", lambda *_: [("src/a.py", "value = 1")])
    completion = AsyncMock(return_value=answer or SimpleNamespace(text='{"summary":"OK","findings":[]}', finish_reason="stop"))
    monkeypatch.setattr(worker, "generate_completion", completion)
    return completion


def run_worker(arguments=None):
    asyncio.run(worker.run_initial_review(*(arguments or tuple(uuid4() for _ in range(5)))))


def test_duplicate_or_expired_worker_never_reads_sources_or_calls_ai(monkeypatch):
    completion = setup_worker(monkeypatch, AsyncMock(return_value=False))
    def forbidden(*_):
        raise AssertionError("Unclaimed worker must not read private snapshots")
    monkeypatch.setattr(worker, "read_snapshot_sources", forbidden)
    run_worker()
    completion.assert_not_awaited()


@pytest.mark.parametrize("public_registration", [False, True])
def test_hosted_worker_does_not_fall_back_to_platform(monkeypatch, public_registration):
    writes = AsyncMock(return_value=True)
    completion = setup_worker(monkeypatch, writes)
    monkeypatch.setattr(settings, "forgepath_public_registration_enabled", public_registration)
    monkeypatch.setattr(settings, "forgepath_private_beta_emails", [] if public_registration else ["beta-reviewer@example.com"])
    monkeypatch.setattr(worker, "_hosted_reviewer_admitted", AsyncMock(return_value=True))
    run_worker()
    completion.assert_not_awaited()
    assert writes.await_args_list[-1].kwargs["status"] == "failed"


def test_lost_lease_stops_before_paid_call(monkeypatch):
    completion = setup_worker(monkeypatch, AsyncMock(side_effect=[True, True, False]))
    run_worker()
    completion.assert_not_awaited()


def test_late_result_cannot_complete_interrupted_attempt(monkeypatch):
    writes = AsyncMock(side_effect=[True, True, True, False])
    completion = setup_worker(monkeypatch, writes)
    run_worker()
    completion.assert_awaited_once()
    assert all(call.kwargs.get("status") != "completed" for call in writes.await_args_list)


def test_snapshot_replacement_during_paid_call_discards_result(monkeypatch):
    writes = AsyncMock(return_value=True)
    completion = setup_worker(monkeypatch, writes)
    arguments = tuple(uuid4() for _ in range(5))
    snapshot_id = arguments[3]
    manifests = iter((
        SimpleNamespace(snapshot_id=snapshot_id),
        SimpleNamespace(snapshot_id=snapshot_id),
        SimpleNamespace(snapshot_id=uuid4()),
    ))
    monkeypatch.setattr(worker, "read_snapshot_manifest", lambda *_: next(manifests))

    run_worker(arguments)

    completion.assert_awaited_once()
    assert writes.await_args_list[-1].kwargs["status"] == "interrupted"
    assert all(
        call.kwargs.get("status") not in {"completed", "partial"}
        for call in writes.await_args_list
    )


def test_invalid_ai_output_does_not_count_as_reviewed(monkeypatch):
    writes = AsyncMock(return_value=True)
    setup_worker(monkeypatch, writes, SimpleNamespace(text="invalid", finish_reason="stop"))
    run_worker()
    final = writes.await_args_list[-1].kwargs
    assert final["status"] == "partial"
    assert final["files_reviewed"] == 0


def test_timeout_fails_attempt_without_retry(monkeypatch):
    writes = AsyncMock(return_value=True)
    completion = setup_worker(monkeypatch, writes)
    completion.side_effect = TimeoutError()
    run_worker()
    completion.assert_awaited_once()
    assert writes.await_args_list[-1].kwargs["status"] == "failed"


def test_graceful_cancellation_marks_interrupted_and_does_not_retry(monkeypatch):
    writes = AsyncMock(return_value=True)
    completion = setup_worker(monkeypatch, writes)
    completion.side_effect = asyncio.CancelledError()
    with pytest.raises(asyncio.CancelledError):
        run_worker()
    completion.assert_awaited_once()
    assert writes.await_args_list[-1].kwargs["status"] == "interrupted"


def test_worker_quota_denial_uses_claimed_owner_and_stops(monkeypatch):
    from app.core.ai_usage_context import get_ai_usage_context
    from app.services.platform_quota import PlatformQuotaError

    writes = AsyncMock(return_value=True)
    completion = setup_worker(monkeypatch, writes)
    arguments = tuple(uuid4() for _ in range(5))

    async def denied(**kwargs):
        assert get_ai_usage_context().user_id == arguments[1]
        raise PlatformQuotaError(429, "ForgePath AI quota exhausted. Retry later.")

    completion.side_effect = denied
    run_worker(arguments)
    completion.assert_awaited_once()
    final = writes.await_args_list[-1].kwargs
    assert final["status"] == "failed" and "quota exhausted" in final["error_message"]


@pytest.mark.parametrize("previous_status,queued", [("interrupted", True), ("running", False), ("completed", False)])
def test_explicit_start_recovers_before_reuse_and_queues_only_retry(monkeypatch, previous_status, queued):
    from app.api.v1.routes import project_reviews as routes

    owner, project, snapshot, previous_id = (uuid4() for _ in range(4))
    previous = SimpleNamespace(id=previous_id, project_id=project, snapshot_id=snapshot,
                               status=previous_status, files_scanned=1, files_reviewed=0,
                               ai_calls=0, result_text=None, findings=[], error_message=None)
    events = []
    replies = iter([None, SimpleNamespace(status="ready"), previous, None])
    class DB:
        async def execute(self, statement):
            events.append(str(statement))
            value = next(replies)
            return SimpleNamespace(scalar_one_or_none=lambda: value)
        def add(self, review):
            review.id = uuid4()
            review.files_scanned = review.files_reviewed = review.ai_calls = 0
            self.added = review
        async def commit(self):
            pass
        async def refresh(self, _):
            pass
    async def expire(_db, user_id):
        assert user_id == owner
        events.append("recover-expired")
    monkeypatch.setattr(routes, "expire_reviews", expire)
    monkeypatch.setattr(routes, "read_snapshot_manifest", lambda *_: SimpleNamespace(snapshot_id=snapshot))
    database = DB()
    result = asyncio.run(routes.start_project_review(project, SimpleNamespace(id=owner), database))
    assert "FOR UPDATE" in events[0]
    assert events[2] == "recover-expired"
    if queued:
        assert result["id"] != str(previous_id)
        assert result["status"] == "queued"
        assert database.added.lease_token is None
        assert database.added.lease_expires_at is None
    else:
        assert result["id"] == str(previous_id)


def test_active_review_blocks_project_archive_or_deletion():
    from fastapi import HTTPException
    from app.api.v1.routes import projects

    responses = iter([None, uuid4()])

    class DB:
        async def execute(self, _statement):
            value = next(responses)
            return SimpleNamespace(scalar_one_or_none=lambda: value)

    with pytest.raises(HTTPException) as exc:
        asyncio.run(projects._require_no_active_tests(DB(), uuid4(), uuid4()))
    assert exc.value.status_code == 409
    assert "initial review" in exc.value.detail
