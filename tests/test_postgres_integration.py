from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

import pytest
from sqlalchemy import inspect, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.db.base import Base
import app.models
from app.models.user import User
from app.schemas.auth import ProfileUpdateRequest
from app.services.auth import AccountAlreadyExistsError, update_user_profile


TEST_DATABASE_URL = os.getenv("FORGEPATH_M10_TEST_DATABASE_URL")

pytestmark = pytest.mark.skipif(
    not TEST_DATABASE_URL,
    reason="Dedicated M10 PostgreSQL database not configured",
)


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture(scope="module")
def migrated_database():
    """Run Alembic migrations against the dedicated M10 database."""

    if not TEST_DATABASE_URL:
        pytest.skip("Test database not configured")

    url = make_url(TEST_DATABASE_URL)

    assert (
        url.drivername == "postgresql+asyncpg"
        and url.host in {"127.0.0.1", "localhost"}
        and url.port in {5545, 5546}
        and url.database == "forgepath_m10"
        and url.username == "forgepath_test"
    ), "Refusing to migrate a non-M10 disposable test database"

    root = Path(__file__).resolve().parents[1]

    environment = os.environ.copy()
    environment["DATABASE_URL"] = TEST_DATABASE_URL

    result = subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        cwd=root,
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    assert result.returncode == 0, (
        "Alembic migration failed:\n"
        f"{result.stdout}\n{result.stderr}"
    )

    return TEST_DATABASE_URL


def _user_values(*, prefix: str = "test") -> dict:
    """Generate valid user data respecting the 20-character username limit."""

    suffix = uuid4().hex[:10]
    username = f"{prefix}_{suffix}"

    assert len(username) <= 20

    return {
        "id": uuid4(),
        "name": "Integration Test",
        "username": username,
        "email": f"{username}@example.com",
        "password": "test-hash",
    }


@pytest.mark.anyio
async def test_durable_snapshot_publication_quota_and_cascade(migrated_database, monkeypatch):
    import asyncio
    from types import SimpleNamespace
    from fastapi import HTTPException, Request
    from sqlalchemy import select
    from app.api.v1.routes.project_snapshots import upload_project_snapshot
    from app.models.project import Project
    from app.services import postgres_snapshots as store
    from app.services.project_snapshots import SnapshotValidationError, SourceSnapshot, prepare_snapshot

    engine = create_async_engine(migrated_database)
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    one, two = _user_values(), _user_values()
    project_ids = [uuid4(), uuid4()]
    prepared = prepare_snapshot(SourceSnapshot(files=[
        {"relative_path": "main.py", "content": "answer = 42\n"},
    ]))
    encoded = store.encode_snapshot(prepared)
    monkeypatch.setattr(store.settings, "database_url", migrated_database)
    monkeypatch.setattr(store.settings, "project_snapshot_backend", "postgresql")
    monkeypatch.setattr(store.settings, "project_snapshot_owner_quota_bytes", len(encoded))
    monkeypatch.setattr(store.settings, "project_snapshot_global_quota_bytes", len(encoded))
    store._reader.cache_clear()

    async def rollback_publication(project_id):
        async with sessions() as db:
            project = await db.scalar(select(Project).where(Project.id == project_id).with_for_update())
            await store.stage_snapshot(db, project, None, prepared, encoded)
            await db.rollback()

    async def upload(project_id, owner_id, expected=None):
        async def receive():
            return {"type": "http.request", "body": encoded, "more_body": False}

        headers = [(b"x-forgepath-expected-snapshot-id", str(expected).encode())] if expected else []
        request = Request({"type": "http", "headers": headers, "app": SimpleNamespace(state=SimpleNamespace())},
                          receive)
        async with sessions() as db:
            return await upload_project_snapshot(project_id, request, SimpleNamespace(id=owner_id), db)

    try:
        async with engine.begin() as db:
            await _insert_user(db, one)
            await _insert_user(db, two)
            await db.execute(Project.__table__.insert(), [
                {"id": project_id, "user_id": owner["id"], "name": "Snapshot test"}
                for project_id, owner in zip(project_ids, (one, two), strict=True)
            ])
        await rollback_publication(project_ids[0])
        assert await asyncio.to_thread(store.read_manifest, one["id"], project_ids[0]) is None
        results = await asyncio.gather(upload(project_ids[0], one["id"]), upload(project_ids[1], two["id"]),
                                       return_exceptions=True)
        assert sum(isinstance(result, HTTPException) and result.status_code == 413 for result in results) == 1
        winner = next(i for i, result in enumerate(results) if not isinstance(result, BaseException))
        owner, foreign = ((one, two) if winner == 0 else (two, one))
        project_id, receipt = project_ids[winner], results[winner]
        store._reader().dispose()
        manifest = await asyncio.to_thread(store.read_manifest, owner["id"], project_id)
        assert str(manifest.snapshot_id) == receipt["snapshot_id"]
        assert manifest.sha256 == receipt["sha256"]
        assert (await upload(project_id, owner["id"], manifest.snapshot_id))["snapshot_id"] == receipt["snapshot_id"]
        with pytest.raises(HTTPException) as stale:
            await upload(project_id, owner["id"], uuid4())
        assert stale.value.status_code == 409
        assert await asyncio.to_thread(store.read_sources, owner["id"], project_id, manifest.snapshot_id) == [
            ("main.py", "answer = 42\n"),
        ]
        assert await asyncio.to_thread(store.read_manifest, foreign["id"], project_id) is None
        with pytest.raises(SnapshotValidationError):
            await asyncio.to_thread(store.read_sources, foreign["id"], project_id, manifest.snapshot_id)
        async with engine.begin() as db:
            await db.execute(Project.__table__.delete().where(Project.id == project_id))
        assert await asyncio.to_thread(store.list_versions, owner["id"], project_id) == set()
        async with sessions() as db:
            assert await db.scalar(select(store.ProjectSnapshot.id).where(
                store.ProjectSnapshot.project_id == project_id,
            )) is None
    finally:
        store._reader().dispose()
        store._reader.cache_clear()
        async with engine.begin() as db:
            await db.execute(User.__table__.delete().where(User.id.in_([one["id"], two["id"]])))
        await engine.dispose()


@pytest.mark.anyio
async def test_platform_quota_contention_and_rollover(migrated_database, monkeypatch):
    import asyncio
    from app.core.ai_usage_context import ai_usage_context
    from app.core.config import CompletionQuota, RequestQuota
    from app.services import platform_quota as quota

    engine = create_async_engine(migrated_database)
    sessions = async_sessionmaker(engine)
    monkeypatch.setattr(quota, "SessionLocal", sessions)
    common = dict(window_seconds=60, user_requests=1, global_requests=2)
    monkeypatch.setattr(quota.settings, "platform_completion_quota", CompletionQuota(**common))
    monkeypatch.setattr(quota.settings, "platform_embedding_quota", RequestQuota(**common))
    first, second, third = uuid4(), uuid4(), uuid4()

    async def admit(owner, kind="completion"):
        with ai_usage_context(user_id=owner):
            return await quota.reserve(kind)

    try:
        results = await asyncio.gather(*(admit(first) for _ in range(8)), return_exceptions=True)
        denied = [r for r in results if isinstance(r, quota.PlatformQuotaError)]
        assert len(denied) == 7 and all(r.status_code == 429 for r in denied)
        assert all(int(r.headers["Retry-After"]) > 0 for r in denied)
        results = await asyncio.gather(admit(second), admit(third), return_exceptions=True)
        assert sum(isinstance(r, quota.PlatformQuotaError) and r.status_code == 429 for r in results) == 1
        await admit(first, "embedding")
        async with sessions.begin() as db:
            await db.execute(text("UPDATE platform_ai_attempts SET admitted_at=now()-interval '2 minutes' WHERE owner_id=:owner"), {"owner": first})
        await admit(first)
        budget = CompletionQuota(window_seconds=60, user_requests=10, global_requests=20,
                                 user_output_tokens=8, global_output_tokens=10)
        monkeypatch.setattr(quota.settings, "platform_completion_quota", budget)
        with ai_usage_context(user_id=first):
            attempt = await quota.reserve("completion", 8)
            with pytest.raises(quota.PlatformQuotaError):
                await quota.reserve("completion", 1)
            await quota.reconcile(attempt, 8, 2)
            await quota.reconcile(attempt, 8, 0)
            await quota.reserve("completion", 6)
            with pytest.raises(quota.PlatformQuotaError):
                await quota.reserve("completion", 1)
        with ai_usage_context(user_id=second):
            with pytest.raises(quota.PlatformQuotaError):
                await quota.reserve("completion", 3)
    finally:
        async with sessions.begin() as db:
            await db.execute(text("DELETE FROM platform_ai_attempts WHERE owner_id IN (:a,:b,:c)"),
                             dict(a=first, b=second, c=third))
        await engine.dispose()


async def _insert_user(connection, values: dict) -> None:
    """Insert a temporary integration-test user."""

    await connection.execute(
        text("""
            INSERT INTO users
                (id, full_name, username, email, password_hash)
            VALUES
                (:id, :name, :username, :email, :password)
        """),
        values,
    )


async def _insert_session(
    connection,
    *,
    user_id,
    token_hash: str,
    session_id=None,
) -> None:
    """Insert a temporary authentication session."""

    await connection.execute(
        text("""
            INSERT INTO auth_sessions
                (id, user_id, refresh_token_hash, expires_at)
            VALUES
                (:id, :user_id, :token_hash, NOW() + INTERVAL '1 day')
        """),
        {
            "id": session_id or uuid4(),
            "user_id": user_id,
            "token_hash": token_hash,
        },
    )


# PostgreSQL connectivity

@pytest.mark.anyio
async def test_project_test_jobs_concurrency(migrated_database, monkeypatch):
    """Real row locks serialize identical approvals and different requests."""
    import asyncio
    from types import SimpleNamespace
    from fastapi import HTTPException
    from app.api.v1.routes import project_test_jobs as routes
    from app.models.project import Project
    engine = create_async_engine(migrated_database)
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    values = _user_values(prefix="job")
    owner = SimpleNamespace(id=values["id"])
    project_id, snapshot_id = uuid4(), uuid4()
    monkeypatch.setattr(routes, "read_snapshot_manifest", lambda *_: SimpleNamespace(snapshot_id=snapshot_id, sha256="a" * 64))
    request = routes.SubmitTestJob(request_id=uuid4(), expected_snapshot_id=snapshot_id, runner="pytest", approval="run")
    async def submit(candidate):
        async with sessions() as db:
            return await routes.submit_job(project_id, candidate, owner, db)
    try:
        async with engine.begin() as connection:
            await _insert_user(connection, values)
        async with sessions() as db:
            db.add(Project(id=project_id, user_id=owner.id, name="Queue test", status="ready"))
            await db.commit()
        first, duplicate = await asyncio.gather(submit(request), submit(request))
        assert first.id == duplicate.id
        results = await asyncio.gather(*[submit(request.model_copy(update={"request_id": uuid4()})) for _ in range(2)], return_exceptions=True)
        assert all(isinstance(result, HTTPException) and result.status_code == 409 for result in results)
        async with sessions() as db:
            rows = await routes.list_jobs(project_id, owner, db, limit=25, offset=0)
            assert [job.id for job in rows] == [first.id]
            await routes.cancel_job(project_id, first.id, owner, db)
    finally:
        async with engine.begin() as connection:
            await connection.execute(text("DELETE FROM users WHERE id = :id"), {"id": owner.id})
        await engine.dispose()


@pytest.mark.anyio
async def test_project_test_worker_claim_is_exclusive(migrated_database, monkeypatch):
    """The dedicated PostgreSQL queue never gives one approval to two workers."""
    import asyncio
    from types import SimpleNamespace
    from app.api.v1.routes import project_test_jobs as routes
    from app.models.project import Project
    from app.models.project_test_job import ProjectTestJob
    from app.services.test_execution import worker

    engine = create_async_engine(migrated_database)
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(worker, "SessionLocal", sessions)
    values = _user_values(prefix="worker")
    owner = SimpleNamespace(id=values["id"])
    project_id, snapshot_id = uuid4(), uuid4()
    monkeypatch.setattr(routes, "read_snapshot_manifest",
                        lambda *_: SimpleNamespace(snapshot_id=snapshot_id, sha256="b" * 64))
    try:
        async with engine.begin() as connection:
            await _insert_user(connection, values)
        async with sessions() as db:
            db.add(Project(id=project_id, user_id=owner.id, name="Claim test", status="ready"))
            await db.commit()
        async with sessions() as db:
            job = await routes.submit_job(project_id, routes.SubmitTestJob(
                request_id=uuid4(), expected_snapshot_id=snapshot_id,
                runner="pytest", approval="run",
            ), owner, db)
        second_project = uuid4()
        async with sessions() as db:
            db.add(Project(id=second_project, user_id=owner.id, name="Second claim test", status="ready"))
            await db.commit()
            second = await routes.submit_job(second_project, routes.SubmitTestJob(
                request_id=uuid4(), expected_snapshot_id=snapshot_id, runner="pytest", approval="run",
            ), owner, db)
        claims = await asyncio.gather(worker.claim_job("claim-a"), worker.claim_job("claim-b"))
        assert claims.count(None) == 1
        claimed = next(value for value in claims if value is not None)
        assert claimed in (job.id, second.id)
        async with sessions() as db:
            saved = await db.get(ProjectTestJob, claimed)
            assert saved.status == "running" and saved.lease_expires_at
            assert saved.worker_id in {"claim-a", "claim-b"}
        await worker._finish(claimed, saved.worker_id, status="error", message="Test cleanup")
        assert await worker.claim_job("next") == (second.id if claimed == job.id else job.id)
    finally:
        async with engine.begin() as connection:
            await connection.execute(text("DELETE FROM users WHERE id = :id"), {"id": owner.id})
        await engine.dispose()


@pytest.mark.anyio
async def test_auth_rate_limit_is_shared_across_postgres_sessions(migrated_database):
    """Concurrent API workers share one authentication throttle counter."""
    import asyncio
    from app.services.auth_rate_limit import RateLimitPolicy, consume_rate_limit

    engine = create_async_engine(migrated_database)
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    policy = RateLimitPolicy(f"pg_{uuid4().hex[:20]}", 1, 60)

    async def consume():
        async with sessions() as db:
            return await consume_rate_limit(db, policy, "same-account")

    try:
        outcomes = await asyncio.gather(consume(), consume())
        assert outcomes.count(None) == 1
        assert sum(isinstance(value, int) for value in outcomes) == 1
    finally:
        async with engine.begin() as connection:
            await connection.execute(
                text("DELETE FROM auth_rate_limits WHERE scope = :scope"),
                {"scope": policy.scope},
            )
        await engine.dispose()


@pytest.mark.anyio
async def test_public_signup_requires_email_verification_and_preserves_ownership(migrated_database, monkeypatch):
    from unittest.mock import AsyncMock

    import httpx
    from sqlalchemy import update
    from app.core.config import PublicEmailBudget, settings
    from app.db.session import get_db
    from app.main import app
    from app.models.project import Project
    from app.services import auth_rate_limit, email_verification, password_reset

    engine = create_async_engine(migrated_database)
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    existing, outsider = _user_values(prefix="admitted"), _user_values(prefix="public")
    existing_project = uuid4()
    monkeypatch.setattr(settings, "forgepath_private_beta_emails", [existing["email"]])
    monkeypatch.setattr(settings, "forgepath_public_registration_enabled", True)
    monkeypatch.setattr(settings, "forgepath_public_email_budget",
                        PublicEmailBudget(verification_sends=20, recovery_requests=20))
    # Even an accidental opt-in cannot reopen either form of execution in public mode.
    monkeypatch.setattr(settings, "project_test_submissions_enabled", True)
    monkeypatch.setattr(settings, "forgepath_allow_direct_project_tests", True)
    monkeypatch.setattr(auth_rate_limit, "SessionLocal", sessions)
    send_verify, send_reset = AsyncMock(), AsyncMock()
    monkeypatch.setattr(email_verification, "send_email_verification_otp", send_verify)
    monkeypatch.setattr(password_reset, "send_password_reset_otp", send_reset)

    async def database():
        async with sessions() as db:
            yield db

    monkeypatch.setitem(app.dependency_overrides, get_db, database)
    origin = "https://testserver"
    auth = "/api/v1/auth"
    projects = "/api/v1/projects"
    transport = httpx.ASGITransport(app=app, client=("198.51.100.25", 1234))
    payload = dict(full_name="Public User", username=outsider["username"],
                   email=outsider["email"], password="Strong-local-fixture-password")
    try:
        async with engine.begin() as db:
            await _insert_user(db, existing)
        async with sessions.begin() as db:
            await db.execute(update(User).where(User.id == existing["id"]).values(is_email_verified=True))
            db.add(Project(id=existing_project, user_id=existing["id"], name="Existing project", status="ready"))

        async with httpx.AsyncClient(transport=transport, base_url=origin) as client:
            accepted = await client.post(f"{auth}/signup", json=payload)
            assert accepted.status_code == 202
            assert list(accepted.json()) == ["message"]
            for duplicate in [dict(payload, email=payload["email"].upper()),
                              dict(payload, email=f"{uuid4().hex}@example.com"),
                              dict(payload, username=f"other_{uuid4().hex[:10]}")]:
                response = await client.post(f"{auth}/signup", json=duplicate)
                assert (response.status_code, response.json()) == (202, accepted.json())
            send_verify.assert_not_awaited()
            credentials = dict(identifier=payload["email"], password=payload["password"])
            login = await client.post(f"{auth}/login", json=credentials)
            assert login.status_code == 200
            owner = login.json()["user"]
            assert not owner["is_email_verified"] and login.json()["email_verification_required"]
            old_token = {"Authorization": f"Bearer {login.json()['access_token']}"}
            assert (await client.get(f"{auth}/me", headers=old_token)).status_code == 200
            assert (await client.patch(f"{auth}/me", json={"full_name": "Changed"}, headers=old_token)).status_code == 403
            assert (await client.post(projects, json={"name": "Pending"}, headers=old_token)).status_code == 403

            reset = await client.post(f"{auth}/forgot-password", json={"email": owner["email"]})
            assert reset.status_code == 202
            send_reset.assert_awaited_once()
            credentials["password"] = "Different-local-fixture-password"
            recovered = await client.post(f"{auth}/reset-password", json={
                "email": owner["email"], "otp": send_reset.await_args.kwargs["otp"],
                "new_password": credentials["password"],
            })
            assert recovered.status_code == 200
            assert (await client.get(f"{auth}/me", headers=old_token)).status_code == 401
            assert (await client.post(f"{auth}/refresh")).status_code == 401
            assert (await client.post(f"{auth}/login", json=credentials)).status_code == 200

            refreshed = await client.post(f"{auth}/refresh")
            assert refreshed.status_code == 200
            assert refreshed.json()["email_verification_required"]
            assert not refreshed.json()["user"]["is_email_verified"]
            headers = {"Authorization": f"Bearer {refreshed.json()['access_token']}"}
            assert (await client.get(projects, headers=headers)).status_code == 403
            requested = await client.post(f"{auth}/email-verification/request", headers=headers)
            assert requested.status_code == 200
            send_verify.assert_awaited_once()
            assert send_verify.await_args.kwargs["recipient_email"] == owner["email"]
            otp = send_verify.await_args.kwargs["otp"]
            wrong = "000000" if otp != "000000" else "000001"
            assert (await client.post(f"{auth}/email-verification/verify", json={"otp": wrong}, headers=headers)).status_code == 400
            verified = await client.post(f"{auth}/email-verification/verify", json={"otp": otp}, headers=headers)
            assert verified.status_code == 200
            assert verified.json()["id"] == owner["id"] and verified.json()["is_email_verified"]

            own_project = await client.post(projects, json={"name": "New account's project"}, headers=headers)
            assert own_project.status_code == 201
            own_id = own_project.json()["id"]
            listing = await client.get(projects, headers=headers)
            assert [item["id"] for item in listing.json()["items"]] == [own_id]
            assert (await client.get(f"{projects}/{existing_project}", headers=headers)).status_code == 404
            assert (await client.get(f"{projects}/{existing_project}/snapshot", headers=headers)).status_code == 404

            async with sessions.begin() as db:
                await db.execute(update(Project).where(Project.id == own_id).values(status="ready"))
            tests = f"{projects}/{own_id}/tests"
            caps = await client.get(f"{tests}/capabilities", headers=headers)
            assert caps.status_code == 200
            assert not caps.json()["queue_enabled"] and not caps.json()["direct_enabled"]
            execution = dict(expected_snapshot_id=str(uuid4()), runner="pytest", approval="run")
            assert (await client.post(f"{tests}/jobs", json=dict(execution, request_id=str(uuid4())), headers=headers)).status_code == 503
            assert (await client.post(f"{tests}/run", json=execution, headers=headers)).status_code == 409

            # The canonical email limit remains effective with spoofed forwarding headers.
            for index in range(2):
                response = await client.post(f"{auth}/signup", json=payload,
                                             headers={"X-Forwarded-For": f"203.0.113.{index}"})
                assert response.status_code == 202
            limited = await client.post(f"{auth}/signup", json=dict(payload, email=payload["email"].upper()),
                                        headers={"X-Forwarded-For": "203.0.113.10"})
            assert limited.status_code == 429 and "Retry-After" in limited.headers

            # The retained allowlist is also the rollback boundary for existing sessions.
            monkeypatch.setattr(settings, "forgepath_public_registration_enabled", False)
            assert (await client.get(projects, headers=headers)).status_code == 401
    finally:
        async with engine.begin() as db:
            await db.execute(User.__table__.delete().where(User.email.in_([existing["email"], outsider["email"]])))
        await engine.dispose()


@pytest.mark.anyio
async def test_public_email_budget_is_shared_and_reserves_recovery(migrated_database, monkeypatch):
    import asyncio
    from fastapi import HTTPException
    from app.core.config import PublicEmailBudget
    from app.models.auth_rate_limit import AuthRateLimit
    from app.services import auth_rate_limit as limiter

    engine = create_async_engine(migrated_database)
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(limiter, "SessionLocal", sessions)
    monkeypatch.setattr(limiter.settings, "forgepath_public_email_budget",
                        PublicEmailBudget(verification_sends=1, recovery_requests=1))
    scopes = ("public_email_verification_sends", "public_email_recovery_requests")
    try:
        async with sessions.begin() as db:
            await db.execute(AuthRateLimit.__table__.delete().where(AuthRateLimit.scope.in_(scopes)))
        results = await asyncio.gather(
            limiter.limit_email_delivery("verification_sends"),
            limiter.limit_email_delivery("verification_sends"),
            return_exceptions=True,
        )
        assert results.count(None) == 1
        denied = next(item for item in results if isinstance(item, HTTPException))
        assert denied.status_code == 429 and 0 < int(denied.headers["Retry-After"]) <= 86400
        await limiter.limit_email_delivery("recovery_requests")
        with pytest.raises(HTTPException) as exhausted:
            await limiter.limit_email_delivery("recovery_requests")
        assert exhausted.value.status_code == 429
        monkeypatch.setattr(limiter.settings, "forgepath_public_email_budget", None)
        with pytest.raises(HTTPException) as unconfigured:
            await limiter.limit_email_delivery("verification_sends")
        assert unconfigured.value.status_code == 503
    finally:
        async with sessions.begin() as db:
            await db.execute(AuthRateLimit.__table__.delete().where(AuthRateLimit.scope.in_(scopes)))
        await engine.dispose()


@pytest.mark.anyio
@pytest.mark.parametrize("public_registration", [False, True])
async def test_beta_review_admission_and_worker_claim_are_global(migrated_database, monkeypatch, public_registration):
    import asyncio
    from types import SimpleNamespace
    from fastapi import HTTPException
    from sqlalchemy import select, update
    from app.api.v1.routes import project_reviews as routes
    from app.models.project import Project
    from app.models.project_review import ProjectReview
    from app.models.user_ai_configuration import UserAIConfiguration
    from app.services.project_review_jobs import claim_next_review, write_owned_review

    engine = create_async_engine(migrated_database)
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    accounts = [_user_values(prefix="beta"), _user_values(prefix="beta")]
    projects = [uuid4(), uuid4()]
    snapshots = dict(zip(projects, (uuid4(), uuid4()), strict=True))
    monkeypatch.setattr(routes.settings, "forgepath_private_beta_emails", [] if public_registration else [a["email"] for a in accounts])
    monkeypatch.setattr(routes.settings, "forgepath_public_registration_enabled", public_registration)
    monkeypatch.setattr(routes.settings, "forgepath_public_review_hourly_limit", 1)
    monkeypatch.setattr(routes, "hosted_worker_ready", lambda: True)
    monkeypatch.setattr(routes, "read_snapshot_manifest", lambda _owner, project: SimpleNamespace(snapshot_id=snapshots[project]))

    async def submit(i):
        async with sessions() as db:
            return await routes.start_project_review(projects[i], SimpleNamespace(id=accounts[i]["id"]), db)

    async def claim():
        async with sessions() as db:
            return await claim_next_review(db)

    try:
        async with engine.begin() as db:
            for account in accounts:
                await _insert_user(db, account)
        async with sessions.begin() as db:
            for account, project in zip(accounts, projects, strict=True):
                db.add(Project(id=project, user_id=account["id"], name="Beta project", status="ready"))
                db.add(UserAIConfiguration(user_id=account["id"], provider="openai",
                                           model_identifier="fixture", encrypted_api_key="fixture"))

        outcomes = await asyncio.gather(submit(0), submit(1), return_exceptions=True)
        assert sum(isinstance(v, HTTPException) and v.status_code == 409 for v in outcomes) == 1
        accepted = next(v for v in outcomes if isinstance(v, dict))
        ready_index = next(i for i, v in enumerate(outcomes) if v is accepted)
        assert (await submit(ready_index))["id"] == accepted["id"]
        # Exercise the worker guard with another legacy queued row, as can
        # happen before a private beta deployment drains older queue entries.
        other = 1 - ready_index
        async with sessions.begin() as db:
            db.add(ProjectReview(user_id=accounts[other]["id"], project_id=projects[other],
                                 snapshot_id=snapshots[projects[other]], status="queued", findings=[]))

        claims = [v for v in await asyncio.gather(claim(), claim()) if v is not None]
        assert len(claims) == 1
        first = claims[0]
        async with sessions() as db:
            assert await write_owned_review(db, first[0], first[4], claim=True, status="running", ai_calls=1)
        assert await claim() is None

        async with sessions.begin() as db:
            await db.execute(update(ProjectReview).where(ProjectReview.id == first[0])
                             .values(lease_expires_at=text("now() - interval '1 second'")))
        second = await claim()
        assert second is not None and second[0] != first[0]
        async with sessions() as db:
            interrupted = await db.scalar(select(ProjectReview).where(ProjectReview.id == first[0]))
            assert interrupted.status == "interrupted" and interrupted.ai_calls == 1
            assert not await write_owned_review(db, first[0], first[4], status="completed")
        if public_registration:
            async with sessions.begin() as db:
                await db.execute(update(ProjectReview).where(ProjectReview.id == second[0]).values(status="completed"))
            snapshots[projects[ready_index]] = uuid4()
            with pytest.raises(HTTPException) as throttled:
                await submit(ready_index)
            assert throttled.value.status_code == 429 and "Retry-After" in throttled.value.headers
    finally:
        async with engine.begin() as db:
            await db.execute(User.__table__.delete().where(User.id.in_([a["id"] for a in accounts])))
        await engine.dispose()


@pytest.mark.anyio
async def test_project_review_worker_claim_is_exclusive(migrated_database):
    """Two review workers cannot claim the same queued paid operation."""
    import asyncio
    from app.models.project import Project
    from app.models.project_review import ProjectReview
    from app.services.project_review_jobs import claim_next_review

    engine = create_async_engine(migrated_database)
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    values = _user_values(prefix="reviewq")
    project_id, snapshot_id = uuid4(), uuid4()

    async def claim():
        async with sessions() as db:
            return await claim_next_review(db)

    try:
        async with engine.begin() as connection:
            await _insert_user(connection, values)
        async with sessions() as db:
            db.add(Project(
                id=project_id,
                user_id=values["id"],
                name="Review queue test",
                status="ready",
            ))
            db.add(ProjectReview(
                user_id=values["id"],
                project_id=project_id,
                snapshot_id=snapshot_id,
                status="queued",
                findings=[],
            ))
            await db.commit()

        claims = await asyncio.gather(claim(), claim())
        claimed = [item for item in claims if item is not None]
        assert len(claimed) == 1
        assert claimed[0][1:4] == (values["id"], project_id, snapshot_id)
    finally:
        async with engine.begin() as connection:
            await connection.execute(
                text("DELETE FROM users WHERE id = :id"),
                {"id": values["id"]},
            )
        await engine.dispose()

@pytest.mark.anyio
async def test_postgres_connection(migrated_database):
    """Verify PostgreSQL accepts real queries."""

    engine = create_async_engine(migrated_database)

    try:
        async with engine.connect() as connection:
            result = await connection.execute(text("SELECT 1"))

            assert result.scalar_one() == 1

    finally:
        await engine.dispose()


# Application tables

@pytest.mark.anyio
async def test_all_application_tables_exist(migrated_database):
    """Every registered SQLAlchemy table must exist after migration."""

    engine = create_async_engine(migrated_database)

    try:
        async with engine.connect() as connection:

            def inspect_tables(sync_connection):
                inspector = inspect(sync_connection)
                return set(inspector.get_table_names())

            existing_tables = await connection.run_sync(inspect_tables)

        expected_tables = set(Base.metadata.tables.keys())

        assert expected_tables, "No SQLAlchemy models registered"

        missing = expected_tables - existing_tables

        assert not missing, (
            f"Missing PostgreSQL tables: {sorted(missing)}"
        )

    finally:
        await engine.dispose()


# Alembic revision

@pytest.mark.anyio
async def test_alembic_version_exists(migrated_database):
    """Verify Alembic recorded the applied migration."""

    engine = create_async_engine(migrated_database)

    try:
        async with engine.connect() as connection:
            result = await connection.execute(
                text("SELECT version_num FROM alembic_version")
            )

            revisions = result.scalars().all()

            from alembic.script import ScriptDirectory
            scripts = ScriptDirectory(str(Path(__file__).resolve().parents[1] / "alembic"))
            assert revisions == [scripts.get_current_head()]

    finally:
        await engine.dispose()


@pytest.mark.anyio
async def test_personal_ai_provider_constraint_includes_anthropic(migrated_database):
    engine = create_async_engine(migrated_database)
    try:
        async with engine.connect() as connection:
            definition = (await connection.execute(text("""
                SELECT pg_get_constraintdef(oid)
                FROM pg_constraint
                WHERE conrelid = 'user_ai_configurations'::regclass
                  AND conname = 'ck_user_ai_provider'
            """))).scalar_one()
        for provider in ("nvidia", "openai", "anthropic", "huggingface"):
            assert provider in definition
    finally:
        await engine.dispose()


@pytest.mark.anyio
async def test_anthropic_byok_configuration_persists(migrated_database):
    """The migrated schema accepts an owner-scoped Anthropic configuration."""

    engine = create_async_engine(migrated_database)
    values = _user_values(prefix="anthropic")
    try:
        async with engine.begin() as connection:
            await _insert_user(connection, values)
            await connection.execute(text("""
                INSERT INTO user_ai_configurations
                    (user_id, provider, model_identifier, encrypted_api_key)
                VALUES
                    (:user_id, 'anthropic', :model_identifier, :ciphertext)
            """), {
                "user_id": values["id"],
                "model_identifier": "claude-sonnet-4-5",
                "ciphertext": "opaque-test-ciphertext",
            })

        async with engine.connect() as connection:
            record = (await connection.execute(text("""
                SELECT provider, model_identifier, encrypted_api_key
                FROM user_ai_configurations
                WHERE user_id = :user_id
            """), {"user_id": values["id"]})).mappings().one()

        assert dict(record) == {
            "provider": "anthropic",
            "model_identifier": "claude-sonnet-4-5",
            "encrypted_api_key": "opaque-test-ciphertext",
        }
    finally:
        async with engine.begin() as connection:
            await connection.execute(
                text("DELETE FROM users WHERE id = :id"),
                {"id": values["id"]},
            )
        await engine.dispose()


@pytest.mark.anyio
async def test_postgres_auth_rate_limit_schema_is_hardened(migrated_database):
    """The shared throttle must retain its pruning index and positive counter."""
    engine = create_async_engine(migrated_database)
    try:
        async with engine.connect() as connection:
            constraints = set((await connection.execute(text("""
                SELECT conname
                FROM pg_constraint
                WHERE conrelid = 'auth_rate_limits'::regclass
            """))).scalars())
            indexes = set((await connection.execute(text("""
                SELECT indexname
                FROM pg_indexes
                WHERE schemaname = current_schema()
                  AND tablename = 'auth_rate_limits'
            """))).scalars())

        assert "ck_auth_rate_limits_attempts" in constraints
        assert "ix_auth_rate_limits_window" in indexes
    finally:
        await engine.dispose()


# Foreign-key relationships

@pytest.mark.anyio
async def test_postgres_foreign_keys(migrated_database):
    """Verify PostgreSQL foreign keys match registered SQLAlchemy models."""

    engine = create_async_engine(migrated_database)

    try:
        async with engine.connect() as connection:

            def check_foreign_keys(sync_connection):
                inspector = inspect(sync_connection)

                for table in Base.metadata.sorted_tables:
                    expected = {
                        (
                            tuple(fk.column_keys),
                            fk.referred_table.name,
                        )
                        for fk in table.foreign_key_constraints
                    }

                    actual = {
                        (
                            tuple(fk["constrained_columns"]),
                            fk["referred_table"],
                        )
                        for fk in inspector.get_foreign_keys(table.name)
                    }

                    assert expected == actual, (
                        f"Foreign-key mismatch: {table.name}\n"
                        f"Expected: {expected}\n"
                        f"Actual: {actual}"
                    )

            await connection.run_sync(check_foreign_keys)

    finally:
        await engine.dispose()


# Username/email uniqueness

@pytest.mark.anyio
async def test_postgres_user_unique_constraints(migrated_database):
    """Username and email must have database-level uniqueness."""

    engine = create_async_engine(migrated_database)

    try:
        async with engine.connect() as connection:

            def check_uniqueness(sync_connection):
                inspector = inspect(sync_connection)

                constraints = inspector.get_unique_constraints("users")
                indexes = inspector.get_indexes("users")

                unique_columns = {
                    column
                    for constraint in constraints
                    for column in constraint["column_names"]
                    if column is not None
                }

                unique_columns.update(
                    column
                    for index in indexes
                    if index["unique"]
                    for column in index["column_names"]
                    if column is not None
                )

                assert "username" in unique_columns
                assert "email" in unique_columns

            await connection.run_sync(check_uniqueness)

    finally:
        await engine.dispose()


# Duplicate username rejection

@pytest.mark.anyio
async def test_postgres_rejects_duplicate_username(migrated_database):
    """PostgreSQL must reject duplicate usernames."""

    engine = create_async_engine(migrated_database)

    first = _user_values(prefix="dup")
    second = _user_values(prefix="dup")

    second["username"] = first["username"]

    try:
        async with engine.connect() as connection:
            transaction = await connection.begin()

            try:
                await _insert_user(connection, first)

                with pytest.raises(IntegrityError):
                    async with connection.begin_nested():
                        await _insert_user(connection, second)

            finally:
                await transaction.rollback()

    finally:
        await engine.dispose()


# Profile update persistence and uniqueness

@pytest.mark.anyio
async def test_postgres_profile_update_persists_and_rejects_duplicate_username(
    migrated_database,
):
    """Profile updates survive a new session and preserve unique usernames."""

    engine = create_async_engine(migrated_database)
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    profile_user = _user_values(prefix="profile")
    other_user = _user_values(prefix="other")
    updated_username = f"updated_{uuid4().hex[:8]}"

    try:
        async with engine.begin() as connection:
            await _insert_user(connection, profile_user)
            await _insert_user(connection, other_user)

        async with session_factory() as session:
            current_user = await session.get(User, profile_user["id"])
            assert current_user is not None
            updated = await update_user_profile(
                session,
                current_user,
                ProfileUpdateRequest(
                    full_name="  Persisted Profile Name  ",
                    username=updated_username.upper(),
                ),
            )
            assert updated.full_name == "Persisted Profile Name"
            assert updated.username == updated_username
            assert updated.email == profile_user["email"]

        async with session_factory() as session:
            persisted = await session.get(User, profile_user["id"])
            assert persisted is not None
            assert persisted.full_name == "Persisted Profile Name"
            assert persisted.username == updated_username
            assert persisted.email == profile_user["email"]

            with pytest.raises(AccountAlreadyExistsError) as exception:
                await update_user_profile(
                    session,
                    persisted,
                    ProfileUpdateRequest(username=other_user["username"]),
                )
            assert exception.value.field == "username"

        async with session_factory() as session:
            unchanged = await session.get(User, profile_user["id"])
            assert unchanged is not None
            assert unchanged.username == updated_username
            assert unchanged.email == profile_user["email"]
    finally:
        async with engine.begin() as connection:
            await connection.execute(
                text("DELETE FROM users WHERE id IN (:profile_id, :other_id)"),
                {
                    "profile_id": profile_user["id"],
                    "other_id": other_user["id"],
                },
            )
        await engine.dispose()


# Invalid foreign-key rejection

@pytest.mark.anyio
async def test_postgres_rejects_invalid_session_user(migrated_database):
    """An auth session must reference an existing user."""

    engine = create_async_engine(migrated_database)

    try:
        async with engine.connect() as connection:
            transaction = await connection.begin()

            try:
                with pytest.raises(IntegrityError):
                    async with connection.begin_nested():
                        await _insert_session(
                            connection,
                            user_id=uuid4(),
                            token_hash=uuid4().hex,
                        )

            finally:
                await transaction.rollback()

    finally:
        await engine.dispose()


# User deletion cascades to sessions

@pytest.mark.anyio
async def test_postgres_user_session_cascade(migrated_database):
    """Deleting a user must delete their refresh sessions."""

    engine = create_async_engine(migrated_database)

    user = _user_values(prefix="cascade")
    session_id = uuid4()

    try:
        async with engine.connect() as connection:
            transaction = await connection.begin()

            try:
                await _insert_user(connection, user)

                await _insert_session(
                    connection,
                    user_id=user["id"],
                    token_hash=uuid4().hex,
                    session_id=session_id,
                )

                await connection.execute(
                    text("DELETE FROM users WHERE id = :id"),
                    {"id": user["id"]},
                )

                result = await connection.execute(
                    text("""
                        SELECT COUNT(*)
                        FROM auth_sessions
                        WHERE id = :id
                    """),
                    {"id": session_id},
                )

                assert result.scalar_one() == 0

            finally:
                await transaction.rollback()

    finally:
        await engine.dispose()


# Duplicate email rejection

@pytest.mark.anyio
async def test_postgres_rejects_duplicate_email(migrated_database):
    """PostgreSQL must reject duplicate email addresses."""

    engine = create_async_engine(migrated_database)

    first = _user_values(prefix="email")
    second = _user_values(prefix="email")

    second["email"] = first["email"]

    try:
        async with engine.connect() as connection:
            transaction = await connection.begin()

            try:
                await _insert_user(connection, first)

                with pytest.raises(IntegrityError):
                    async with connection.begin_nested():
                        await _insert_user(connection, second)

            finally:
                await transaction.rollback()

    finally:
        await engine.dispose()


# Duplicate refresh-token rejection

@pytest.mark.anyio
async def test_postgres_rejects_duplicate_refresh_token(migrated_database):
    """Two auth sessions must not share a refresh-token hash."""

    engine = create_async_engine(migrated_database)

    user = _user_values(prefix="session")
    token_hash = uuid4().hex

    try:
        async with engine.connect() as connection:
            transaction = await connection.begin()

            try:
                await _insert_user(connection, user)

                await _insert_session(
                    connection,
                    user_id=user["id"],
                    token_hash=token_hash,
                )

                with pytest.raises(IntegrityError):
                    async with connection.begin_nested():
                        await _insert_session(
                            connection,
                            user_id=user["id"],
                            token_hash=token_hash,
                        )

            finally:
                await transaction.rollback()

    finally:
        await engine.dispose()


# ON DELETE SET NULL

@pytest.mark.anyio
async def test_postgres_ai_usage_user_set_null(migrated_database):
    """Deleting a user must preserve AI usage with user_id set to NULL."""

    engine = create_async_engine(migrated_database)

    user = _user_values(prefix="usage")
    usage_id = uuid4()

    try:
        async with engine.connect() as connection:
            transaction = await connection.begin()

            try:
                await _insert_user(connection, user)

                await connection.execute(
                    text("""
                        INSERT INTO ai_usage_events
                            (
                                id, user_id, provider, model_id,
                                api_model, operation, status
                            )
                        VALUES
                            (
                                :id, :user_id, :provider, :model_id,
                                :api_model, :operation, :status
                            )
                    """),
                    {
                        "id": usage_id,
                        "user_id": user["id"],
                        "provider": "openai",
                        "model_id": "integration-test",
                        "api_model": "integration-test",
                        "operation": "code_review",
                        "status": "succeeded",
                    },
                )

                await connection.execute(
                    text("DELETE FROM users WHERE id = :id"),
                    {"id": user["id"]},
                )

                result = await connection.execute(
                    text("""
                        SELECT user_id
                        FROM ai_usage_events
                        WHERE id = :id
                    """),
                    {"id": usage_id},
                )

                row = result.one_or_none()

                assert row is not None, (
                    "AI usage event was incorrectly deleted"
                )

                assert row.user_id is None, (
                    "User reference was not set to NULL"
                )

            finally:
                await transaction.rollback()

    finally:
        await engine.dispose()


# Transaction rollback integrity

@pytest.mark.anyio
async def test_postgres_transaction_rollback(migrated_database):
    """Rolled-back database writes must not persist."""

    engine = create_async_engine(migrated_database)

    user = _user_values(prefix="rb")

    try:
        async with engine.connect() as connection:
            transaction = await connection.begin()

            try:
                await _insert_user(connection, user)

                result = await connection.execute(
                    text("""
                        SELECT COUNT(*)
                        FROM users
                        WHERE id = :id
                    """),
                    {"id": user["id"]},
                )

                assert result.scalar_one() == 1

            finally:
                await transaction.rollback()

        async with engine.connect() as connection:
            result = await connection.execute(
                text("""
                    SELECT COUNT(*)
                    FROM users
                    WHERE id = :id
                """),
                {"id": user["id"]},
            )

            assert result.scalar_one() == 0, (
                "Rolled-back user record still exists"
            )

    finally:
        await engine.dispose()


@pytest.mark.anyio
async def test_snapshot_publication_transaction_and_upload_locks(migrated_database, monkeypatch, tmp_path):
    """Real PostgreSQL, temporary source directory, and no external AI calls."""
    import asyncio
    import json
    from types import SimpleNamespace
    from uuid import UUID
    from fastapi import HTTPException
    from sqlalchemy import select
    from sqlalchemy.ext.asyncio import AsyncSession
    from app.api.v1.routes import project_snapshots as routes
    from app.core.config import settings
    from app.models.project import Project
    from app.services.project_snapshots import read_snapshot_manifest
    from app.services.snapshot_publication import read_pending

    engine = create_async_engine(migrated_database)
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    values = _user_values(prefix="snap")
    owner = SimpleNamespace(id=values["id"])
    project_id = uuid4()
    root = tmp_path / "sources"
    monkeypatch.setattr(settings, "project_snapshot_directory", str(root))
    directory = root / str(owner.id) / str(project_id)

    class Request:
        def __init__(self, content, expected=None, started=None, release=None):
            self.body = json.dumps({"files": [{"relative_path": "main.py", "content": content}]}).encode()
            self.headers = {"content-length": str(len(self.body))}
            if expected is not None:
                self.headers["x-forgepath-expected-snapshot-id"] = str(expected)
            self.app = SimpleNamespace(state=SimpleNamespace(workspace_indexing_service=None))
            self.started, self.release = started, release

        async def stream(self):
            if self.started is not None:
                self.started.set()
                await self.release.wait()
            yield self.body

    class FailedCommit(AsyncSession):
        async def commit(self):
            await self.flush()
            raise OSError("simulated failure before database commit")

    class AmbiguousCommit(AsyncSession):
        async def commit(self):
            await super().commit()
            raise OSError("simulated lost response after database commit")

    async def upload(request, factory=sessions):
        async with factory() as db:
            return await routes.upload_project_snapshot(project_id, request, owner, db)

    async def committed_id():
        async with sessions() as db:
            return (await db.execute(select(Project.snapshot_publication_id).where(Project.id == project_id))).scalar_one()

    try:
        async with engine.begin() as connection:
            await _insert_user(connection, values)
        async with sessions.begin() as db:
            db.add(Project(id=project_id, user_id=owner.id, name="Snapshot publication test", status="created"))
        first = await upload(Request("x = 1", "missing"))
        first_id = UUID(first["snapshot_id"])
        assert await committed_id() == first_id

        failing = async_sessionmaker(engine, class_=FailedCommit, expire_on_commit=False)
        with pytest.raises(HTTPException) as failure:
            await upload(Request("x = 2", first_id), failing)
        assert failure.value.status_code == 503
        assert await committed_id() == first_id
        assert read_snapshot_manifest(owner.id, project_id).snapshot_id == first_id
        assert read_pending(directory) is None

        ambiguous = async_sessionmaker(engine, class_=AmbiguousCommit, expire_on_commit=False)
        with pytest.raises(HTTPException) as uncertain:
            await upload(Request("x = 3", first_id), ambiguous)
        assert uncertain.value.status_code == 503
        second_id = await committed_id()
        assert second_id != first_id
        assert read_snapshot_manifest(owner.id, project_id).snapshot_id == second_id
        assert read_pending(directory) is None

        # A real NOWAIT row lock must be obtainable during a paused upload.
        started, release = asyncio.Event(), asyncio.Event()
        slow = asyncio.create_task(upload(Request("x = 4", second_id, started, release)))
        try:
            await asyncio.wait_for(started.wait(), timeout=5)
            async with sessions.begin() as db:
                await db.execute(select(Project.id).where(Project.id == project_id).with_for_update(nowait=True))
        finally:
            release.set()
            third = await asyncio.wait_for(slow, timeout=10)
        third_id = UUID(third["snapshot_id"])
        assert await committed_id() == third_id

        results = await asyncio.gather(
            upload(Request("x = 5", third_id)), upload(Request("x = 6", third_id)),
            return_exceptions=True,
        )
        successes = [r for r in results if isinstance(r, dict)]
        conflicts = [r for r in results if isinstance(r, HTTPException) and r.status_code == 409]
        assert len(successes) == 1 and len(conflicts) == 1
        assert await committed_id() == UUID(successes[0]["snapshot_id"])
        assert read_snapshot_manifest(owner.id, project_id).snapshot_id == await committed_id()
        assert read_pending(directory) is None
    finally:
        async with engine.begin() as connection:
            await connection.execute(text("DELETE FROM users WHERE id=:owner"), {"owner": owner.id})
        await engine.dispose()


@pytest.mark.anyio
async def test_tl02_candidate_discovery_scope_lifecycle_and_integrity(migrated_database, monkeypatch, tmp_path):
    import hashlib
    from types import SimpleNamespace
    from fastapi import HTTPException
    from app.api.v1.routes import project_review_tasks as routes
    from app.models.project import Project
    from app.models.project_review import ProjectReview
    from app.models.project_review_task import ProjectReviewTask
    from app.services import project_snapshots as snapshots
    from app.services.code_patch import _PatchProposal, _build_patch_response
    from app.schemas.task_planning import TaskPlanningResponse

    root = tmp_path / "private"
    monkeypatch.setattr(snapshots.settings, "project_snapshot_directory", str(root))
    engine = create_async_engine(migrated_database)
    sessions = async_sessionmaker(engine, expire_on_commit=False)

    def make_test_user():
        values = _user_values()
        return User(
            id=values["id"],
            full_name=values["name"],
            username=values["username"],
            email=values["email"],
            password_hash=values["password"],
        )

    owner, foreign = make_test_user(), make_test_user()
    project, other, foreign_project = uuid4(), uuid4(), uuid4()
    source = "value = 1\n"
    test_source = "def test_value():\n    assert True\n\ndef test_other():\n    assert True\n"
    manifest = snapshots.store_snapshot(owner.id, project, snapshots.SourceSnapshot(files=[
        snapshots.SourceFile(relative_path="sample.py", content=source),
        snapshots.SourceFile(relative_path="tests/test_value.py", content=test_source)]))
    patch = _build_patch_response("sample.py", source, hashlib.sha256(source.encode()).hexdigest(),
        _PatchProposal(summary="Update value", proposed_code="value = 2\n")).model_dump(mode="json")
    plan = TaskPlanningResponse(workspace_root="private-project-snapshot", task_summary="Fix value",
        objective="Update the value", complexity="low", steps=[dict(step_number=1, title="Fix value",
        description="Update sample.py", acceptance_criteria=["Value is updated"])]).model_dump(mode="json")
    review, other_review, foreign_review = uuid4(), uuid4(), uuid4()
    index = 0
    def task(**changes):
        nonlocal index
        index += 1
        return ProjectReviewTask(**{**dict(id=uuid4(), user_id=owner.id, project_id=project,
            review_id=review, snapshot_id=manifest.snapshot_id, finding_index=index, title="Fix value",
            path="sample.py", severity="medium", evidence="value = 1", explanation="Update value",
            status="approved", planning_status="ready", plan=plan, plan_decision="approved",
            patch_status="ready", patch=patch), **changes})
    ready, approved = task(), task(patch_status="approved")
    invalid = [task(patch_status="rejected"), task(patch_status="applied"), task(patch_status="failed"),
        task(snapshot_id=uuid4()), task(patch={**patch, "proposed_sha256": "0" * 64}),
        task(path="../sample.py"), task(plan={"plan_id": str(uuid4())}), task(plan_decision="pending"),
        task(project_id=other, review_id=other_review),
        task(user_id=foreign.id, project_id=foreign_project, review_id=foreign_review)]
    try:
        async with sessions.begin() as db:
            db.add_all([owner, foreign])
            await db.flush()
            db.add_all([Project(id=project, user_id=owner.id, name="Candidate test", status="ready"),
                Project(id=other, user_id=owner.id, name="Other project", status="ready"),
                Project(id=foreign_project, user_id=foreign.id, name="Foreign project", status="ready")])
            await db.flush()
            db.add_all([ProjectReview(id=review, user_id=owner.id, project_id=project, snapshot_id=manifest.snapshot_id, status="completed"),
                ProjectReview(id=other_review, user_id=owner.id, project_id=other, snapshot_id=manifest.snapshot_id, status="completed"),
                ProjectReview(id=foreign_review, user_id=foreign.id, project_id=foreign_project, snapshot_id=manifest.snapshot_id, status="completed")])
            await db.flush()
            db.add_all([ready, approved, *invalid])
        def tree():
            return {p.relative_to(root): (p.read_bytes(), p.stat().st_mtime_ns) for p in root.rglob("*") if p.is_file()}
        before = tree()
        seen, after = [], None
        for _ in range(20):
            async with sessions() as db:
                page = await routes.list_test_patch_candidates(project, SimpleNamespace(id=owner.id), db, after=after, limit=2)
            assert page.project_id == project and page.snapshot_id == manifest.snapshot_id
            assert page.snapshot_sha256 == manifest.sha256
            for item in page.items:
                assert item.original_sha256 == patch["original_sha256"]
                assert item.proposed_sha256 == patch["proposed_sha256"]
                assert "proposed_code" not in item.model_dump() and "diff" not in item.model_dump()
                seen.append(item.task_id)
            if page.next_after is None:
                break
            assert page.next_after != after
            after = page.next_after
        else:
            pytest.fail("Candidate pagination did not terminate")
        assert set(seen) == {ready.id, approved.id} and len(seen) == 2
        assert tree() == before
        async with sessions() as db:
            with pytest.raises(HTTPException) as exc:
                await routes.list_test_patch_candidates(project, SimpleNamespace(id=foreign.id), db, limit=10)
            assert exc.value.status_code == 404
        # TL03: use the exact discovered identity, not client-supplied source.
        from app.api.v1.routes import project_test_jobs as jobs
        from app.services.test_execution import worker, sandbox
        from app.models.project_test_job import ProjectTestJob
        from app.services.test_execution.candidate import CandidateIdentity
        from sqlalchemy import update
        identity = CandidateIdentity(task_id=ready.id, relative_path="sample.py", snapshot_sha256=manifest.sha256,
            original_sha256=patch["original_sha256"], proposed_sha256=patch["proposed_sha256"])
        request = jobs.SubmitTestJob(execution_target="proposed_patch", candidate=identity,
            request_id=uuid4(), expected_snapshot_id=manifest.snapshot_id, runner="pytest", approval="run")
        actor = SimpleNamespace(id=owner.id)
        from fastapi import Response
        from datetime import datetime, timedelta, timezone

        async def evidence(db, candidate=identity, selected_snapshot=manifest.snapshot_id, who=actor, selected_project=project):
            response = Response()
            result = await jobs.get_patch_evidence(selected_project, who, db, response,
                selected_snapshot, **candidate.model_dump())
            assert response.headers["Cache-Control"] == "no-store"
            return result

        async with sessions() as db:
            empty = await evidence(db)
            assert empty.state == "not_tested" and empty.latest_attempt is None
            with pytest.raises(HTTPException) as exc:
                await evidence(db, who=SimpleNamespace(id=foreign.id))
            assert exc.value.status_code == 404
            with pytest.raises(HTTPException) as exc:
                await evidence(db, selected_project=other)
            assert exc.value.status_code == 409
        for forged in (identity.model_copy(update={"task_id": invalid[0].id}),
                       identity.model_copy(update={"task_id": invalid[-1].id}),
                       identity.model_copy(update={"proposed_sha256": "0" * 64}),
                       identity.model_copy(update={"relative_path": "../sample.py"})):
            async with sessions() as db:
                with pytest.raises(HTTPException) as exc:
                    await jobs.submit_job(project, request.model_copy(update={"candidate": forged}), actor, db)
                assert exc.value.status_code == 409
        async with sessions() as db:
            with pytest.raises(HTTPException) as exc:
                await jobs.submit_job(project, request, SimpleNamespace(id=foreign.id), db)
            assert exc.value.status_code == 404
        # TL05: seed the actual saved-snapshot baseline and distractors with
        # incompatible identity. The existing worker will execute the candidate.
        baseline_time = datetime.now(timezone.utc) - timedelta(minutes=5)
        baseline_output = "= short test summary info =\nFAILED tests/test_value.py::test_value - AssertionError: assert 1 == 2\n1 failed, 2 passed in 0.1s\n"
        def baseline_row(**changes):
            return ProjectTestJob(**{**dict(id=uuid4(), user_id=owner.id, project_id=project,
                request_id=uuid4(), snapshot_id=manifest.snapshot_id, snapshot_sha256=manifest.sha256,
                runner="pytest", timeout_seconds=120, execution_target="saved_snapshot",
                status="failed", worker_id="baseline-worker", exit_code=1, duration_ms=100,
                created_at=baseline_time, started_at=baseline_time, finished_at=baseline_time,
                stdout=baseline_output), **changes})
        baseline_job = baseline_row()
        later = baseline_time + timedelta(seconds=10)
        async with sessions.begin() as db:
            db.add_all([baseline_job,
                baseline_row(created_at=later, snapshot_sha256="0" * 64),
                baseline_row(created_at=later, snapshot_id=uuid4()),
                baseline_row(created_at=later, runner="npm"),
                baseline_row(created_at=later, timeout_seconds=60),
                baseline_row(created_at=later, project_id=other),
                baseline_row(created_at=later, user_id=foreign.id, project_id=foreign_project),
            ])
        async with sessions() as db:
            queued = await jobs.submit_job(project, request, actor, db)
            assert queued.execution_target == "proposed_patch" and queued.candidate == identity.model_dump()
        async with sessions() as db:
            pending = await evidence(db)
            assert pending.state == "pending" and pending.latest_attempt.id == queued.id
        async with sessions() as db:
            assert (await jobs.submit_job(project, request, actor, db)).id == queued.id
            with pytest.raises(HTTPException) as exc:
                await jobs.submit_job(project, request.model_copy(update={"candidate": identity.model_copy(update={"task_id": approved.id})}), actor, db)
            assert exc.value.status_code == 409
        # An old worker's running transition cannot claim a candidate.
        async with sessions() as db:
            with pytest.raises(IntegrityError):
                await db.execute(update(ProjectTestJob).where(ProjectTestJob.id == queued.id).values(status="running"))
            await db.rollback()
        monkeypatch.setattr(worker, "SessionLocal", sessions)
        def execute_copy(*, snapshot, **_):
            assert (snapshot / "sample.py").read_text() == "value = 2\n"
            return sandbox.SandboxResult(0, False, "3 passed in 0.1s\n", "", False, False)
        monkeypatch.setattr(sandbox, "_run_prepared_snapshot", execute_copy)
        assert await worker.process_once("tl03-test-worker")
        async with sessions() as db:
            result = await jobs.get_job(project, queued.id, actor, db)
            assert result.status == "passed" and result.candidate == identity.model_dump()
            assert jobs.TestJobResponse.model_validate(result).candidate == identity
            assert (await db.get(ProjectReviewTask, ready.id)).patch_status == "ready"
            passed = await evidence(db)
            assert passed.state == "passed" and passed.latest_attempt.id == queued.id
            assert passed.candidate == identity and passed.snapshot_id == manifest.snapshot_id
            response = Response()
            analysis = await jobs.get_job_analysis(project, queued.id, actor, db, response)
            assert response.headers["Cache-Control"] == "no-store"
            assert analysis.report.summary.counts.passed == 3
            assert analysis.comparison.state == "compared"
            assert analysis.comparison.baseline.job_id == baseline_job.id
            assert analysis.comparison.delta.failed == -1 and analysis.comparison.delta.passed == 1
            assert analysis.comparison.resolved == ["tests/test_value.py::test_value"]
            assert not analysis.comparison.introduced
            original = await jobs.get_job_analysis(project, baseline_job.id, actor, db, Response())
            assert original.comparison is None and original.report.summary.counts.failed == 1
            with pytest.raises(HTTPException) as exc:
                await jobs.get_job_analysis(project, queued.id, SimpleNamespace(id=foreign.id), db, Response())
            assert exc.value.status_code == 404
            with pytest.raises(HTTPException) as exc:
                await jobs.get_job_analysis(other, queued.id, actor, db, Response())
            assert exc.value.status_code == 404
            # Another eligible task on the same snapshot has no matching evidence.
            empty = await evidence(db, identity.model_copy(update={"task_id": approved.id}))
            assert empty.state == "not_tested"
            for changed in ({"original_sha256": "0" * 64}, {"proposed_sha256": "0" * 64},
                            {"snapshot_sha256": "0" * 64}, {"relative_path": "other.py"}):
                with pytest.raises(HTTPException) as exc:
                    await evidence(db, identity.model_copy(update=changed))
                assert exc.value.status_code == 409
        # Newer unrelated terminal rows must not hide the exact matching attempt.
        now = datetime.now(timezone.utc) + timedelta(seconds=30)
        def unrelated(**changes):
            return ProjectTestJob(**{**dict(user_id=owner.id, project_id=project, request_id=uuid4(),
                snapshot_id=manifest.snapshot_id, snapshot_sha256=manifest.sha256, runner="pytest",
                timeout_seconds=120, status="passed", created_at=now, started_at=now, finished_at=now,
                worker_id="other-worker", exit_code=0, duration_ms=1, execution_target="proposed_patch",
                candidate_claimed=True, candidate_task_id=ready.id, candidate_relative_path=identity.relative_path,
                candidate_original_sha256=identity.original_sha256,
                candidate_proposed_sha256=identity.proposed_sha256), **changes})
        async with sessions.begin() as db:
            db.add_all([
                unrelated(candidate_proposed_sha256="0" * 64),
                unrelated(candidate_original_sha256="0" * 64),
                unrelated(snapshot_id=uuid4()), unrelated(snapshot_sha256="0" * 64),
                unrelated(candidate_task_id=approved.id), unrelated(candidate_relative_path="other.py"),
                unrelated(project_id=other), unrelated(user_id=foreign.id, project_id=foreign_project),
                unrelated(execution_target="saved_snapshot", candidate_claimed=False, candidate_task_id=None,
                          candidate_relative_path=None, candidate_original_sha256=None, candidate_proposed_sha256=None),
            ])
        async with sessions() as db:
            assert (await evidence(db)).latest_attempt.id == queued.id
            # The newer saved-snapshot distractor cannot retroactively replace
            # the baseline of a historical candidate.
            analysis = await jobs.get_job_analysis(project, queued.id, actor, db, Response())
            assert analysis.comparison.baseline.job_id == baseline_job.id
        # Regeneration of the same task with a different valid hash starts untested.
        replacement = _build_patch_response("sample.py", source, hashlib.sha256(source.encode()).hexdigest(),
            _PatchProposal(summary="Alternative", proposed_code="value = 5\n")).model_dump(mode="json")
        async with sessions.begin() as db:
            (await db.get(ProjectReviewTask, ready.id)).patch = replacement
        async with sessions() as db:
            with pytest.raises(HTTPException) as exc:
                await evidence(db)
            assert exc.value.status_code == 409
            assert (await evidence(db, identity.model_copy(update={"proposed_sha256": replacement["proposed_sha256"]}))).state == "not_tested"
        async with sessions.begin() as db:
            (await db.get(ProjectReviewTask, ready.id)).patch = patch
        assert tree() == before
        # A second execution of the exact same proposal returns a failed runner result.
        async with sessions() as db:
            failed_job = await jobs.submit_job(project, request.model_copy(update={"request_id": uuid4()}), actor, db)
        def execute_failure(*, snapshot, **_):
            assert (snapshot / "sample.py").read_text() == "value = 2\n"
            return sandbox.SandboxResult(1, False, "= short test summary info =\nFAILED tests/test_value.py::test_value - AssertionError: assert 2 == 3\n1 failed, 2 passed in 0.1s\n", "", False, False)
        monkeypatch.setattr(sandbox, "_run_prepared_snapshot", execute_failure)
        assert await worker.process_once("tl04-test-worker")
        async with sessions() as db:
            failed = await evidence(db)
            assert failed.state == "failed" and failed.latest_attempt.id == failed_job.id
            assert failed.latest_attempt.exit_code == 1
        assert tree() == before
        # TL06: bind explicitly approved context to the same failed candidate, with no real AI calls.
        from app.services.test_execution.failure_investigation import InvestigationSelection, InvestigationRequest
        import json
        selection = InvestigationSelection(failure_name="tests/test_value.py::test_value")
        calls = []
        async def fake_completion(**kwargs):
            calls.append(kwargs)
            ctx = json.loads(kwargs["prompt"])
            assert ctx["failure_detail"] == "AssertionError: assert 2 == 3"
            assert ctx["baseline_detail"] == "AssertionError: assert 1 == 2"
            assert [item["text"] for item in ctx["excerpts"]] == [test_source, "value = 1\n", "value = 2\n"]
            return SimpleNamespace(provider="test", model_id="fake", api_model="fake", text=json.dumps({
                "summary": "A persistent assertion failure.", "likely_cause": "The value differs.",
                "patch_effect": "The value changed but the test still fails.",
                "evidence": [{"source_id": "failure", "quote": "assert 2 == 3"},
                             {"source_id": "source_3", "quote": "value = 2"}],
                "files_to_inspect": ["sample.py"], "recommended_checks": ["Check the expected value."],
                "limitations": ["Only an excerpt was provided."],
            }))
        monkeypatch.setattr(jobs, "generate_completion", fake_completion)
        async with sessions() as db:
            response = Response()
            preview = await jobs.preview_test_investigation(project, failed_job.id, selection, actor, db, response)
            assert response.headers["Cache-Control"] == "no-store"
            assert preview.context.job_id == failed_job.id and preview.context.candidate["task_id"] == str(ready.id)
            assert not calls
            approved_request = InvestigationRequest(**selection.model_dump(), approval="investigate", context_sha256=preview.context_sha256)
            with pytest.raises(HTTPException) as exc:
                await jobs.investigate_test_failure(project, failed_job.id,
                    approved_request.model_copy(update={"context_sha256": "0" * 64}), actor, db, Response())
            assert exc.value.status_code == 409 and not calls
            with pytest.raises(HTTPException) as exc:
                await jobs.investigate_test_failure(project, failed_job.id, approved_request,
                    SimpleNamespace(id=foreign.id), db, Response())
            assert exc.value.status_code == 404 and not calls
            with pytest.raises(HTTPException) as exc:
                await jobs.preview_test_investigation(other, failed_job.id, selection, actor, db, Response())
            assert exc.value.status_code == 404 and not calls
            with pytest.raises(HTTPException) as exc:
                await jobs.preview_test_investigation(project, failed_job.id,
                    selection.model_copy(update={"additional_paths": ["../foreign.py"]}), actor, db, Response())
            assert exc.value.status_code == 409 and not calls
            result = await jobs.investigate_test_failure(project, failed_job.id, approved_request, actor, db, Response())
            assert len(calls) == 1 and result.job_id == failed_job.id and result.context_sha256 == preview.context_sha256
            assert result.diagnosis.evidence[1].quote == "value = 2"
            assert (await db.get(ProjectReviewTask, ready.id)).patch_status == "ready"
        async with sessions.begin() as db:
            (await db.get(ProjectReviewTask, ready.id)).patch = replacement
        async with sessions() as db:
            with pytest.raises(HTTPException) as exc:
                await jobs.investigate_test_failure(project, failed_job.id, approved_request, actor, db, Response())
            assert exc.value.status_code == 409 and len(calls) == 1
        async with sessions.begin() as db:
            (await db.get(ProjectReviewTask, ready.id)).patch = patch
        assert tree() == before
        # A rejected proposal after queuing fails closed instead of running the saved snapshot.
        async with sessions() as db:
            second = await jobs.submit_job(project, request.model_copy(update={"request_id": uuid4()}), actor, db)
        async with sessions() as db:
            newest = await evidence(db)
            assert newest.state == "pending" and newest.latest_attempt.id == second.id
        async with sessions.begin() as db:
            (await db.get(ProjectReviewTask, ready.id)).patch_status = "rejected"
        monkeypatch.setattr(sandbox, "_run_prepared_snapshot", lambda **_: pytest.fail("rejected proposal executed"))
        assert await worker.process_once("tl03-test-worker")
        async with sessions() as db:
            assert (await jobs.get_job(project, second.id, actor, db)).status == "stale"
            with pytest.raises(HTTPException) as exc:
                await evidence(db)
            assert exc.value.status_code == 409
            # History is not deleted by revocation.
            assert (await jobs.get_job(project, queued.id, actor, db)).status == "passed"
            historical = await jobs.get_job_analysis(project, queued.id, actor, db, Response())
            assert historical.comparison.baseline.job_id == baseline_job.id
        assert tree() == before
        # TL07 + TL08: a separate ready task exercises revision persistence,
        # sandbox isolation and the exact test-bound approval route. AI is mocked.
        from app.services.test_execution import repair_workflow as repairs
        from app.services.test_execution.repair_contract import RepairRequest
        repair_task = task()
        async with sessions.begin() as db:
            db.add(repair_task)
        parent_identity = identity.model_copy(update={"task_id": repair_task.id})
        repair_submit = request.model_copy(update={"request_id": uuid4(), "candidate": parent_identity})
        async with sessions() as db:
            repair_parent = await jobs.submit_job(project, repair_submit, actor, db)
        def parent_failure(*, snapshot, **_):
            assert (snapshot / "sample.py").read_text() == "value = 2\n"
            return sandbox.SandboxResult(1, False,
                "= short test summary info =\nFAILED tests/test_value.py::test_value - AssertionError: assert 2 == 3\n"
                "FAILED tests/test_value.py::test_other - AssertionError: assert 0 == 1\n2 failed, 1 passed in 0.1s\n", "", False, False)
        monkeypatch.setattr(sandbox, "_run_prepared_snapshot", parent_failure)
        assert await worker.process_once("tl07-parent-worker")
        async def repair_investigation(**kwargs):
            context = json.loads(kwargs["prompt"])
            assert context["job_id"] == str(repair_parent.id)
            assert context["failure_detail"] == "AssertionError: assert 2 == 3"
            assert [item["text"] for item in context["excerpts"]] == [test_source, "value = 1\n", "value = 2\n"]
            return SimpleNamespace(provider="test", model_id="fake", api_model="fake", text=json.dumps({
                "summary": "Value still incorrect", "likely_cause": "The proposed value is 2, not 3",
                "patch_effect": "The value changed but still fails the selected check",
                "evidence": [{"source_id": "failure", "quote": "assert 2 == 3"},
                             {"source_id": "source_3", "quote": "value = 2"}],
                "files_to_inspect": ["sample.py"], "recommended_checks": ["Check expected value"], "limitations": []}))
        monkeypatch.setattr(jobs, "generate_completion", repair_investigation)
        async with sessions() as db:
            preview = await jobs.preview_test_investigation(project, repair_parent.id, selection, actor, db, Response())
            result = await jobs.investigate_test_failure(project, repair_parent.id,
                InvestigationRequest(**selection.model_dump(), approval="investigate", context_sha256=preview.context_sha256), actor, db, Response())
            assert result.context_sha256 == preview.context_sha256
        async with sessions() as db:
            state = await jobs.read_test_repair_state(project, repair_parent.id, actor, db, Response())
            assert state["can_generate"] and state["investigation"]["result"]["context_sha256"] == preview.context_sha256
            assert state["history"] == []
        repair_payload = RepairRequest(investigation_id=state["investigation"]["id"],
            context_sha256=preview.context_sha256, approval="generate_repair")
        repair_calls = []
        async def fake_repair(**kwargs):
            repair_calls.append(kwargs)
            context = json.loads(kwargs["prompt"])
            assert context["context"]["job_id"] == str(repair_parent.id)
            assert context["diagnosis"]["evidence"][1]["quote"] == "value = 2"
            return SimpleNamespace(provider="test", model_id="fake", api_model="fake", text=json.dumps({
                "summary": "Repair selected value", "proposed_code": "value = 3\n"}))
        monkeypatch.setattr(repairs, "generate_completion", fake_repair)
        async with sessions() as db:
            with pytest.raises(HTTPException) as exc:
                await jobs.create_test_repair(project, repair_parent.id, repair_payload, SimpleNamespace(id=foreign.id), db, Response())
            assert exc.value.status_code == 404 and not repair_calls
            with pytest.raises(HTTPException) as exc:
                await jobs.create_test_repair(project, repair_parent.id, repair_payload.model_copy(update={"context_sha256": "0" * 64}), actor, db, Response())
            assert exc.value.status_code == 409 and not repair_calls
            generated = await jobs.create_test_repair(project, repair_parent.id, repair_payload, actor, db, Response())
            assert len(repair_calls) == 1 and generated["parent_job_id"] == str(repair_parent.id)
        revision_identity = CandidateIdentity.model_validate(generated["candidate"])
        assert revision_identity.proposed_sha256 != parent_identity.proposed_sha256
        assert revision_identity.original_sha256 == parent_identity.original_sha256
        assert tree() == before
        decision = routes.ProjectReviewTaskPatchDecision(status="approved", expected_snapshot_id=manifest.snapshot_id,
            expected_proposed_sha256=revision_identity.proposed_sha256)
        application = routes.ProjectReviewTaskPatchApplicationRequest(expected_snapshot_id=manifest.snapshot_id,
            expected_proposed_sha256=revision_identity.proposed_sha256)
        async with sessions() as db:
            state = await jobs.read_test_repair_state(project, repair_parent.id, actor, db, Response())
            assert not state["current"] and not state["can_generate"] and len(state["history"]) == 1
            assert state["history"][0]["parent_sha256"] == parent_identity.proposed_sha256
            assert state["current_patch"]["proposed_code"] == "value = 3\n"
            stored = await db.get(ProjectReviewTask, repair_task.id)
            assert stored.patch_status == "ready" and stored.repair_workflow["revisions"][0]["parent_patch"] == patch
            assert (await jobs.get_job(project, repair_parent.id, actor, db)).status == "failed"
            with pytest.raises(HTTPException) as exc:
                await routes.decide_project_review_task_patch(project, repair_task.id, decision, actor, db)
            assert exc.value.status_code == 409
            with pytest.raises(HTTPException) as exc:
                await routes.prepare_project_review_task_patch_application(project, repair_task.id, application, Response(), actor, db)
            assert exc.value.status_code == 409
        async with sessions() as db:
            with pytest.raises(HTTPException) as exc:
                await jobs.create_test_repair(project, repair_parent.id, repair_payload, actor, db, Response())
            assert exc.value.status_code == 409 and len(repair_calls) == 1
            new_job = await jobs.submit_job(project, repair_submit.model_copy(update={"request_id": uuid4(), "candidate": revision_identity}), actor, db)
        def repaired_run(*, snapshot, **_):
            assert (snapshot / "sample.py").read_text() == "value = 3\n"
            assert (snapshot / "tests" / "test_value.py").read_text() == test_source
            return sandbox.SandboxResult(1, False,
                "= short test summary info =\nFAILED tests/test_value.py::test_other - AssertionError: assert 0 == 1\n1 failed, 2 passed in 0.1s\n", "", False, False)
        monkeypatch.setattr(sandbox, "_run_prepared_snapshot", repaired_run)
        assert await worker.process_once("tl08-repair-worker")
        async with sessions() as db:
            state = await jobs.read_test_repair_state(project, new_job.id, actor, db, Response())
            assert state["approval_check"]["eligible"] and state["approval_check"]["remaining_failures"] == ["tests/test_value.py::test_other"]
            with pytest.raises(HTTPException) as exc:
                await routes.decide_project_review_task_patch(project, repair_task.id,
                    decision.model_copy(update={"repair_test_job_id": repair_parent.id, "acknowledge_remaining_failures": True}), actor, db)
            assert exc.value.status_code == 409
            with pytest.raises(HTTPException) as exc:
                await routes.decide_project_review_task_patch(project, repair_task.id,
                    decision.model_copy(update={"repair_test_job_id": new_job.id}), actor, db)
            assert exc.value.status_code == 409
            decided = await routes.decide_project_review_task_patch(project, repair_task.id,
                decision.model_copy(update={"repair_test_job_id": new_job.id, "acknowledge_remaining_failures": True}), actor, db)
            assert decided.patch_status == "approved"
        async with sessions() as db:
            state = await jobs.read_test_repair_state(project, new_job.id, actor, db, Response())
            assert state["approval"]["evidence"]["job_id"] == str(new_job.id)
            assert state["approval"]["acknowledged_remaining_failures"] is True
            authorized = await routes.prepare_project_review_task_patch_application(project, repair_task.id, application, Response(), actor, db)
            assert authorized.proposed_code == "value = 3\n"
            exported = await routes.download_project_review_task_patch(project, repair_task.id, actor, db)
            assert b"+value = 3" in exported.body
        # A newer exact attempt invalidates export until the user authorizes that evidence.
        async with sessions() as db:
            later_repair = await jobs.submit_job(project, repair_submit.model_copy(update={"request_id": uuid4(), "candidate": revision_identity}), actor, db)
        async with sessions() as db:
            with pytest.raises(HTTPException) as exc:
                await routes.download_project_review_task_patch(project, repair_task.id, actor, db)
            assert exc.value.status_code == 409
        assert await worker.process_once("tl08-retest-worker")
        async with sessions() as db:
            with pytest.raises(HTTPException) as exc:
                await routes.prepare_project_review_task_patch_application(project, repair_task.id, application, Response(), actor, db)
            assert exc.value.status_code == 409
            decided = await routes.decide_project_review_task_patch(project, repair_task.id,
                decision.model_copy(update={"repair_test_job_id": later_repair.id, "acknowledge_remaining_failures": True}), actor, db)
            assert decided.repair_workflow["revisions"][0]["approval"]["evidence"]["job_id"] == str(later_repair.id)
            assert len(decided.repair_workflow["revisions"][0]["approval_history"]) == 1
        assert tree() == before
        # A superseded snapshot no longer exposes either proposal.
        snapshots.store_snapshot(owner.id, project, snapshots.SourceSnapshot(files=[
            snapshots.SourceFile(relative_path="sample.py", content="value = 3\n")]))
        async with sessions() as db:
            page = await routes.list_test_patch_candidates(project, SimpleNamespace(id=owner.id), db, limit=10)
            assert page.items == [] and page.snapshot_id != manifest.snapshot_id
            with pytest.raises(HTTPException) as exc:
                await evidence(db, identity.model_copy(update={"task_id": approved.id}))
            assert exc.value.status_code == 409
    finally:
        await engine.dispose()
