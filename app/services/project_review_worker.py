"""Durable PostgreSQL worker for queued initial project reviews."""

from __future__ import annotations

import asyncio
import logging

from app.db.session import SessionLocal
from app.services.project_review_agent import run_initial_review
from app.services.project_review_jobs import claim_next_review


logger = logging.getLogger(__name__)
IDLE_SECONDS = 2.0
ERROR_SECONDS = 5.0


async def process_once() -> bool:
    async with SessionLocal() as db:
        claim = await claim_next_review(db)
    if claim is None:
        return False
    await run_initial_review(*claim)
    return True


async def run_forever() -> None:
    logger.info("ForgePath project review worker started")
    while True:
        try:
            processed = await process_once()
            if not processed:
                await asyncio.sleep(IDLE_SECONDS)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Project review worker iteration failed safely")
            await asyncio.sleep(ERROR_SECONDS)


if __name__ == "__main__":
    try:
        asyncio.run(run_forever())
    except KeyboardInterrupt:
        pass
