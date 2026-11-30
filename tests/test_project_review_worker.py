"""Offline behavior checks for the durable initial-review worker loop."""

import asyncio
from unittest.mock import AsyncMock
from uuid import uuid4

from app.services import project_review_worker as worker


class Session:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return None


def test_process_once_runs_exactly_the_claimed_review(monkeypatch):
    claim = tuple(uuid4() for _ in range(5))
    claim_next = AsyncMock(return_value=claim)
    run_review = AsyncMock()
    monkeypatch.setattr(worker, "SessionLocal", lambda: Session())
    monkeypatch.setattr(worker, "claim_next_review", claim_next)
    monkeypatch.setattr(worker, "run_initial_review", run_review)

    assert asyncio.run(worker.process_once()) is True
    run_review.assert_awaited_once_with(*claim)


def test_process_once_is_idle_without_a_claim(monkeypatch):
    monkeypatch.setattr(worker, "SessionLocal", lambda: Session())
    monkeypatch.setattr(worker, "claim_next_review", AsyncMock(return_value=None))
    run_review = AsyncMock()
    monkeypatch.setattr(worker, "run_initial_review", run_review)

    assert asyncio.run(worker.process_once()) is False
    run_review.assert_not_awaited()
