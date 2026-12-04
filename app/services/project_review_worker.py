"""Durable PostgreSQL worker for queued initial project reviews."""

from __future__ import annotations

import asyncio
import argparse
import logging
import signal
import sys
from contextlib import suppress
from pathlib import Path

from app.core.config import settings
from app.db.session import SessionLocal
from app.services.project_review_agent import run_initial_review
from app.services.project_review_jobs import claim_next_review
from app.services.project_review_readiness import hosted_worker_ready, publish_hosted_readiness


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


async def run_forever(*, pause_when_disabled: bool = False) -> None:
    logger.info("ForgePath project review worker started")
    while True:
        try:
            if pause_when_disabled and not settings.project_review_submissions_enabled:
                await asyncio.sleep(IDLE_SECONDS)
                continue
            if pause_when_disabled and not hosted_worker_ready():
                await asyncio.sleep(IDLE_SECONDS)
                continue
            processed = await process_once()
            if not processed:
                await asyncio.sleep(IDLE_SECONDS)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("Project review worker iteration failed safely (%s)", type(exc).__name__)
            await asyncio.sleep(ERROR_SECONDS)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("--pause-when-disabled", action="store_true")
    arguments = parser.parse_args()

    async def _run_until_stopped():
        heartbeat = (
            asyncio.create_task(publish_hosted_readiness(Path(settings.project_review_heartbeat_path)))
            if settings.project_review_heartbeat_path else None
        )
        worker = asyncio.create_task(run_forever(pause_when_disabled=arguments.pause_when_disabled))
        loop = asyncio.get_running_loop()
        if hasattr(signal, "SIGTERM") and not sys.platform.startswith("win"):
            loop.add_signal_handler(signal.SIGTERM, worker.cancel)
        try:
            await worker
        except asyncio.CancelledError:
            pass
        finally:
            if heartbeat is not None:
                heartbeat.cancel()
                with suppress(asyncio.CancelledError):
                    await heartbeat

    try:
        asyncio.run(_run_until_stopped())
    except KeyboardInterrupt:
        pass
