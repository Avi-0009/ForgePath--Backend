"""Admission control for requests billed to the shared platform credential."""
from datetime import timedelta
from uuid import uuid4
from math import ceil

from fastapi import HTTPException
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from app.core.ai_usage_context import get_ai_usage_context
from app.core.config import settings
from app.db.session import SessionLocal


class PlatformQuotaError(HTTPException):
    pass


def unavailable():
    return PlatformQuotaError(503, "ForgePath AI quota enforcement is unavailable.")


async def reserve(kind, output_tokens=0):
    owner = get_ai_usage_context().user_id
    policy = getattr(settings, f"platform_{kind}_quota")
    if owner is None or policy is None:
        raise unavailable()
    attempt = uuid4()
    try:
        async with SessionLocal.begin() as db:
            # READ COMMITTED gives the aggregate a fresh snapshot after waiting.
            await db.execute(text("SET TRANSACTION ISOLATION LEVEL READ COMMITTED"))
            await db.execute(text("SET LOCAL statement_timeout = '5s'"))
            await db.execute(text("SELECT pg_advisory_xact_lock(723410, :kind)"),
                             {"kind": 1 if kind == "completion" else 2})
            now = (await db.execute(text("SELECT clock_timestamp()"))).scalar_one()
            cutoff = now - timedelta(seconds=policy.window_seconds)
            counts = (await db.execute(text("""
                SELECT count(*) AS requests, coalesce(sum(tokens),0) AS tokens,
                       min(admitted_at) AS oldest,
                       count(*) FILTER (WHERE owner_id=:owner),
                       coalesce(sum(tokens) FILTER (WHERE owner_id=:owner),0),
                       min(admitted_at) FILTER (WHERE owner_id=:owner)
                FROM platform_ai_attempts
                WHERE kind=:kind AND admitted_at > :cutoff
            """), dict(kind=kind, cutoff=cutoff, owner=owner))).one()
            limits = [(policy.global_requests, getattr(policy, "global_output_tokens", None)),
                      (policy.user_requests, getattr(policy, "user_output_tokens", None))]
            for (count, used, oldest), (requests, tokens) in zip((counts[:3], counts[3:]), limits):
                if tokens is not None and output_tokens > tokens:
                    raise PlatformQuotaError(429, "Requested output exceeds the configured token budget.")
                if count >= requests or (tokens is not None and used + output_tokens > tokens):
                    retry = max(1, ceil((oldest - cutoff).total_seconds()))
                    raise PlatformQuotaError(429, "ForgePath AI quota exhausted. Retry later.",
                                             headers={"Retry-After": str(retry)})
            await db.execute(text("""
                INSERT INTO platform_ai_attempts (id, owner_id, kind, admitted_at, tokens)
                VALUES (:id, :owner, :kind, :now, :tokens)
            """), dict(id=attempt, owner=owner, kind=kind, now=now, tokens=output_tokens))
    except (SQLAlchemyError, OSError, TimeoutError):
        raise unavailable() from None
    return attempt


async def reconcile(attempt, reserved, actual):
    if type(actual) is not int or not 0 <= actual < reserved:
        return
    try:
        async with SessionLocal.begin() as db:
            await db.execute(text("""
                UPDATE platform_ai_attempts SET tokens=:actual
                WHERE id=:id AND tokens=:reserved
            """), dict(id=attempt, actual=actual, reserved=reserved))
    except (SQLAlchemyError, OSError, TimeoutError):
        # The original reservation remains the conservative upper bound.
        return
