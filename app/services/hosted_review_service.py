"""Opt-in Linux process supervisor for a single hosted API and review worker."""
import asyncio
import logging
import os
import signal
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from app.core.config import settings
from app.services.project_review_jobs import uses_hosted_review_policy


logger = logging.getLogger(__name__)
SHUTDOWN_SECONDS = 15


async def _stop(children):
    for child in children:
        if child.returncode is None:
            try:
                child.terminate()
            except ProcessLookupError:
                pass
    try:
        await asyncio.wait_for(
            asyncio.gather(*(child.wait() for child in children)), SHUTDOWN_SECONDS,
        )
    except TimeoutError:
        for child in children:
            if child.returncode is None:
                try:
                    child.kill()
                except ProcessLookupError:
                    pass
        await asyncio.gather(*(child.wait() for child in children))


async def supervise(shutdown):
    with TemporaryDirectory(prefix="forgepath-review-") as directory:
        heartbeat_path = str(Path(directory) / "heartbeat")
        return await _supervise(shutdown, heartbeat_path)


async def _supervise(shutdown, heartbeat_path):
    children = []
    waits = []
    try:
        for name, args in (
            ("api", ("uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1")),
            ("review-worker", ("app.services.project_review_worker", "--pause-when-disabled")),
        ):
            child = await asyncio.create_subprocess_exec(
                sys.executable, "-B", "-m", *args,
                env={**os.environ, "PROJECT_REVIEW_HEARTBEAT_PATH": heartbeat_path},
            )
            children.append(child)
            waits.append(asyncio.create_task(child.wait(), name=name))
            logger.info("Hosted service child started: %s", name)
        stop_signal = asyncio.create_task(shutdown.wait())
        waits.append(stop_signal)
        completed, _ = await asyncio.wait(waits, return_when=asyncio.FIRST_COMPLETED)
        if stop_signal in completed:
            return 0
        for task in completed:
            logger.error("Hosted child exited: %s (exit %s)", task.get_name(), task.result())
        return 1
    finally:
        await _stop(children)
        logger.info("Hosted service children stopped (exit codes: %s)", [child.returncode for child in children])
        for task in waits:
            task.cancel()
        await asyncio.gather(*waits, return_exceptions=True)


def _validate_settings():
    if settings.project_snapshot_backend != "postgresql":
        raise SystemExit("Hosted review supervision requires PostgreSQL snapshot storage.")
    if settings.forgepath_allow_direct_project_tests:
        raise SystemExit("Hosted review supervision requires direct project test execution disabled.")
    if settings.forgepath_public_registration_enabled:
        if settings.project_test_submissions_enabled:
            raise SystemExit("Public registration requires hosted Test Lab submissions disabled.")
        if settings.forgepath_public_email_budget is None:
            raise SystemExit("Public registration requires a transactional email budget.")
        if settings.project_review_submissions_enabled and settings.forgepath_public_review_hourly_limit is None:
            raise SystemExit("Public registration requires a per-account review limit for hosted reviews.")
    if settings.project_review_submissions_enabled and not uses_hosted_review_policy():
        raise SystemExit("Hosted review submissions require an explicit private beta allowlist or public registration.")
    if settings.project_test_submissions_enabled:
        if not settings.forgepath_private_beta_emails:
            raise SystemExit("Hosted Test Lab submissions require an explicit private beta allowlist.")
        if settings.project_test_allowed_runners != {"pytest"}:
            raise SystemExit("Hosted Test Lab submissions require the pytest-only queue.")


async def main():
    _validate_settings()
    loop = asyncio.get_running_loop()
    shutdown = asyncio.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, shutdown.set)
    return await supervise(shutdown)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    raise SystemExit(asyncio.run(main()))
