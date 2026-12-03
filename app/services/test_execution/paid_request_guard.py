"""Serialize explicitly authorized Test Lab provider calls, never retry them.

PostgreSQL transaction-scoped advisory locks supplement the process-local guard.
The advisory transaction uses a separate connection and holds no application row
locks. It is released when the operation ends, including errors/cancellation.
SQLite is supported for single-process isolated regression tests only.
"""
from contextlib import asynccontextmanager
import hashlib

from fastapi import HTTPException
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

_active: set[tuple[str, str]] = set()
# Leave normal request/usage-accounting pool capacity available.
MAX_LOCAL_REQUESTS = 2


def advisory_key(owner, project_id) -> int:
    data = f"forgepath:test-lab-ai:v1:{owner}:{project_id}".encode()
    return int.from_bytes(hashlib.sha256(data).digest()[:8], "big", signed=True)


def busy():
    return HTTPException(409, "A Test Lab AI request is already in progress for this project. Refresh after it finishes. No additional provider request was started.")


@asynccontextmanager
async def paid_test_ai_request(db, owner, project_id):
    """Caller must authorize ownership and release its read transaction first."""
    key = (str(owner), str(project_id))
    if key in _active:
        raise busy()
    if len(_active) >= MAX_LOCAL_REQUESTS:
        raise HTTPException(503, "Test Lab AI capacity is busy. No provider request was started; retry only with fresh consent.")
    _active.add(key)
    try:
        bind = db.bind
        if not isinstance(bind, AsyncEngine):
            raise HTTPException(503, "Test Lab AI request coordination is unavailable. No provider request was started.")
        dialect = bind.dialect.name
        if dialect == "sqlite":
            async def verify():
                if key not in _active:
                    raise HTTPException(409, "Test Lab AI request coordination was lost.")
            yield verify
        elif dialect == "postgresql":
            async with bind.connect() as conn:
                async with conn.begin():
                    acquired = await conn.scalar(text("SELECT pg_try_advisory_xact_lock(:key)"), {"key": advisory_key(owner, project_id)})
                    if acquired is not True:
                        raise busy()

                    async def verify():
                        # A dead/invalidated connection must not be transparently
                        # replaced by a new one and mistaken for the original lock.
                        if conn.closed or conn.invalidated or not conn.in_transaction():
                            raise HTTPException(409, "Test Lab AI coordination was lost. Charges may have applied; refresh before authorizing another request.")
                        try:
                            await conn.scalar(text("SELECT 1"))
                        except Exception as exc:
                            raise HTTPException(503, "Test Lab AI coordination could not be verified. Charges may have applied; refresh before authorizing another request.") from exc
                    yield verify
                    # End the read-only advisory transaction by rollback. No
                    # session advisory lock is left on a pooled connection.
                    await conn.rollback()
        else:
            raise HTTPException(503, "Test Lab AI request coordination is unavailable. No provider request was started.")
    finally:
        _active.discard(key)
