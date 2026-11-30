"""Focused SQLite-compatible checks for shared authentication throttling."""

import asyncio
from datetime import datetime, timedelta, timezone

from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.models.auth_rate_limit import AuthRateLimit
from app.services.auth_rate_limit import (
    RateLimitPolicy,
    consume_rate_limit,
    limit_login,
    limit_password_reset_request,
    limit_password_reset_verify,
    limit_signup,
)


async def _database():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as connection:
        await connection.run_sync(AuthRateLimit.__table__.create)
    return engine, async_sessionmaker(engine, expire_on_commit=False)


def test_fixed_window_blocks_and_then_resets_without_storing_subject():
    async def check():
        engine, sessions = await _database()
        policy = RateLimitPolicy("test_login", 2, 60)
        now = datetime(2026, 1, 1, tzinfo=timezone.utc)
        try:
            async with sessions() as db:
                assert await consume_rate_limit(db, policy, "private@example.test", now=now) is None
            async with sessions() as db:
                assert await consume_rate_limit(db, policy, "private@example.test", now=now) is None
            async with sessions() as db:
                assert await consume_rate_limit(db, policy, "private@example.test", now=now) == 61
            async with sessions() as db:
                assert await consume_rate_limit(
                    db, policy, "private@example.test", now=now + timedelta(seconds=61),
                ) is None
                row = (await db.execute(select(AuthRateLimit))).scalar_one()
                assert row.attempts == 1
                assert row.subject_hash != "private@example.test"
                assert len(row.subject_hash) == 64
        finally:
            await engine.dispose()

    asyncio.run(check())


def test_rate_limit_subjects_are_isolated():
    async def check():
        engine, sessions = await _database()
        policy = RateLimitPolicy("test_signup", 1, 60)
        try:
            async with sessions() as db:
                assert await consume_rate_limit(db, policy, "client-a") is None
            async with sessions() as db:
                assert await consume_rate_limit(db, policy, "client-b") is None
            async with sessions() as db:
                rows = (await db.execute(select(AuthRateLimit))).scalars().all()
                assert len(rows) == 2
        finally:
            await engine.dispose()

    asyncio.run(check())


def test_rate_limit_normalizes_case_and_surrounding_whitespace():
    async def check():
        engine, sessions = await _database()
        policy = RateLimitPolicy("test_account", 1, 60)
        try:
            async with sessions() as db:
                assert await consume_rate_limit(db, policy, " UserName ") is None
            async with sessions() as db:
                assert isinstance(
                    await consume_rate_limit(db, policy, "username"),
                    int,
                )
        finally:
            await engine.dispose()

    asyncio.run(check())


def test_public_auth_routes_install_shared_rate_limit_dependencies():
    from app.api.v1.routes.auth import router

    expected = {
        "/auth/signup": limit_signup,
        "/auth/login": limit_login,
        "/auth/forgot-password": limit_password_reset_request,
        "/auth/reset-password": limit_password_reset_verify,
    }
    routes = {route.path: route for route in router.routes}
    for path, dependency in expected.items():
        calls = {item.call for item in routes[path].dependant.dependencies}
        assert dependency in calls


def test_out_of_order_requests_cannot_reset_counter():
    async def check():
        engine, sessions = await _database()
        policy = RateLimitPolicy("test_out_of_order", 1, 60)
        now = datetime(2026, 1, 1, tzinfo=timezone.utc)

        try:
            async with sessions() as db:
                assert await consume_rate_limit(
                    db, policy, "same-account", now=now
                ) is None

            async with sessions() as db:
                result = await consume_rate_limit(
                    db,
                    policy,
                    "same-account",
                    now=now - timedelta(seconds=1),
                )

                assert result == 61

                row = (
                    await db.execute(select(AuthRateLimit))
                ).scalar_one()

                assert row.attempts == 2

        finally:
            await engine.dispose()

    asyncio.run(check())