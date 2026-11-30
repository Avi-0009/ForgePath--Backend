"""PostgreSQL-backed request throttling for unauthenticated auth operations.

Only keyed hashes are persisted. Raw IP addresses, usernames and email addresses
never enter the rate-limit table.
"""

from __future__ import annotations

import hashlib
import hmac
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from fastapi import HTTPException, Request
from sqlalchemy import case, delete, or_
from sqlalchemy.dialects.postgresql import insert as postgresql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.db.session import SessionLocal
from app.models.auth_rate_limit import AuthRateLimit


@dataclass(frozen=True, slots=True)
class RateLimitPolicy:
    scope: str
    limit: int
    window_seconds: int


# Peer limits are deliberately higher than account limits because nginx/Vite
# can make several browser users share one immediate backend peer address.
LOGIN_IP = RateLimitPolicy("login_ip", 300, 15 * 60)
LOGIN_ACCOUNT = RateLimitPolicy("login_account", 12, 15 * 60)
SIGNUP_IP = RateLimitPolicy("signup_ip", 60, 60 * 60)
RESET_REQUEST_IP = RateLimitPolicy("reset_request_ip", 120, 60 * 60)
RESET_REQUEST_ACCOUNT = RateLimitPolicy("reset_request_account", 5, 60 * 60)
RESET_VERIFY_IP = RateLimitPolicy("reset_verify_ip", 300, 60 * 60)
RESET_VERIFY_ACCOUNT = RateLimitPolicy("reset_verify_account", 10, 60 * 60)

_last_prune_monotonic = 0.0
PRUNE_INTERVAL_SECONDS = 10 * 60
RETAIN_COUNTERS_SECONDS = 24 * 60 * 60


def _subject_hash(policy: RateLimitPolicy, subject: str) -> str:
    key = settings.password_reset_secret_key.get_secret_value().encode("utf-8")
    value = f"{policy.scope}:{subject.strip().casefold()}".encode("utf-8")
    return hmac.new(key, value, hashlib.sha256).hexdigest()


def _client_subject(request: Request) -> str:
    # Never parse X-Forwarded-For here because a directly exposed API could
    # receive a caller-controlled value. Shared reverse proxies are accounted
    # for by the higher peer ceilings above.
    return request.client.host if request.client is not None else "unknown-client"


async def _body_subject(request: Request, field: str) -> str:
    try:
        body = await request.json()
    except (ValueError, UnicodeDecodeError, RuntimeError):
        return "invalid-request-body"
    value = body.get(field) if isinstance(body, dict) else None
    return value if isinstance(value, str) and value.strip() else "invalid-request-body"


def _as_utc(value: datetime) -> datetime:
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


async def consume_rate_limit(
    db: AsyncSession,
    policy: RateLimitPolicy,
    subject: str,
    *,
    now: datetime | None = None,
) -> int | None:
    """Consume one allowance, returning retry seconds when already exhausted."""

    current_time = now or datetime.now(timezone.utc)
    key = _subject_hash(policy, subject)
    window = timedelta(seconds=policy.window_seconds)
    expired = or_(
        AuthRateLimit.window_started_at <= current_time - window,
        AuthRateLimit.window_started_at > current_time,
    )
    dialect = db.get_bind().dialect.name
    if dialect == "postgresql":
        statement = postgresql_insert(AuthRateLimit)
    elif dialect == "sqlite":
        statement = sqlite_insert(AuthRateLimit)
    else:
        raise RuntimeError("Authentication rate limiting requires PostgreSQL or SQLite")

    statement = statement.values(
        scope=policy.scope,
        subject_hash=key,
        window_started_at=current_time,
        attempts=1,
    ).on_conflict_do_update(
        index_elements=[AuthRateLimit.scope, AuthRateLimit.subject_hash],
        set_={
            "window_started_at": case(
                (expired, current_time),
                else_=AuthRateLimit.window_started_at,
            ),
            "attempts": case(
                (expired, 1),
                (
                    AuthRateLimit.attempts < policy.limit + 1,
                    AuthRateLimit.attempts + 1,
                ),
                else_=AuthRateLimit.attempts,
            ),
        },
    ).returning(
        AuthRateLimit.window_started_at,
        AuthRateLimit.attempts,
    )
    row = (await db.execute(statement)).one()
    await db.commit()

    started = _as_utc(row.window_started_at)
    elapsed = current_time - started
    if row.attempts <= policy.limit:
        return None
    return max(1, int((window - elapsed).total_seconds()) + 1)


async def _enforce(items: tuple[tuple[RateLimitPolicy, str], ...]) -> None:
    global _last_prune_monotonic
    try:
        async with SessionLocal() as db:
            monotonic_now = time.monotonic()
            if monotonic_now - _last_prune_monotonic >= PRUNE_INTERVAL_SECONDS:
                await db.execute(delete(AuthRateLimit).where(
                    AuthRateLimit.window_started_at
                    < datetime.now(timezone.utc) - timedelta(seconds=RETAIN_COUNTERS_SECONDS)
                ))
                await db.commit()
                _last_prune_monotonic = monotonic_now
            for policy, subject in items:
                retry_after = await consume_rate_limit(db, policy, subject)
                if retry_after is not None:
                    raise HTTPException(
                        status_code=429,
                        detail="Too many authentication requests. Try again later.",
                        headers={"Retry-After": str(retry_after)},
                    )
    except HTTPException:
        raise
    except (SQLAlchemyError, RuntimeError):
        raise HTTPException(
            status_code=503,
            detail="Authentication request protection is temporarily unavailable.",
        ) from None


async def limit_login(request: Request) -> None:
    await _enforce((
        (LOGIN_IP, _client_subject(request)),
        (LOGIN_ACCOUNT, await _body_subject(request, "identifier")),
    ))


async def limit_signup(request: Request) -> None:
    await _enforce(((SIGNUP_IP, _client_subject(request)),))


async def limit_password_reset_request(request: Request) -> None:
    await _enforce((
        (RESET_REQUEST_IP, _client_subject(request)),
        (RESET_REQUEST_ACCOUNT, await _body_subject(request, "email")),
    ))


async def limit_password_reset_verify(request: Request) -> None:
    await _enforce((
        (RESET_VERIFY_IP, _client_subject(request)),
        (RESET_VERIFY_ACCOUNT, await _body_subject(request, "email")),
    ))
