"""Container-local readiness receipt and bounded hosted worker diagnostics."""
import asyncio
import logging
import time
from pathlib import Path

from sqlalchemy import text

from app.core.config import settings
from app.db.session import SessionLocal


logger = logging.getLogger(__name__)
HEARTBEAT_SECONDS = 10
STALE_SECONDS = 25


def hosted_worker_ready() -> bool:
    configured_path = settings.project_review_heartbeat_path
    if not configured_path:
        return False
    try:
        age = time.monotonic() - float(Path(configured_path).read_text(encoding="ascii"))
    except (OSError, ValueError):
        return False
    return 0 <= age < STALE_SECONDS


def _cgroup_memory() -> tuple[str, str]:
    for usage, maximum in (
        ("/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory.max"),
        ("/sys/fs/cgroup/memory/memory.usage_in_bytes", "/sys/fs/cgroup/memory/memory.limit_in_bytes"),
    ):
        try:
            current = Path(usage).read_text(encoding="ascii").strip()
            limit = Path(maximum).read_text(encoding="ascii").strip()
            if current.isdecimal() and (limit.isdecimal() or limit == "max"):
                return current, limit
        except OSError:
            continue
    return "unavailable", "unavailable"


def _worker_rss_bytes() -> int | str:
    try:
        with Path("/proc/self/status").open(encoding="ascii") as status:
            for line in status:
                if line.startswith("VmRSS:"):
                    _, value, unit = line.split()
                    if unit == "kB" and value.isdecimal():
                        return int(value) * 1024
                    break
    except (OSError, ValueError):
        pass
    return "unavailable"


async def publish_hosted_readiness(path: Path) -> None:
    """Probe the database even while submissions are paused or a review is active."""
    pending = path.with_suffix(".next")
    report_at = 0.0
    try:
        while True:
            try:
                if settings.project_snapshot_backend != "postgresql":
                    raise RuntimeError("Hosted reviews require durable storage")
                async with asyncio.timeout(5), SessionLocal() as db:
                    # Require access to both the queue and persisted source payloads.
                    await db.execute(text("SELECT id FROM project_reviews LIMIT 1"))
                    await db.execute(text("SELECT length(payload) FROM project_snapshots LIMIT 1"))
                now = time.monotonic()
                pending.write_text(str(now), encoding="ascii")
                pending.replace(path)
                if now >= report_at:
                    used, limit = _cgroup_memory()
                    logger.info(
                        "Hosted review ready: database=ok snapshot_store=ok worker_rss_bytes=%s container_memory_bytes=%s limit_bytes=%s",
                        _worker_rss_bytes(), used, limit,
                    )
                    report_at = now + 60
            except Exception as exc:
                path.unlink(missing_ok=True)
                logger.warning("Hosted review readiness probe failed (%s)", type(exc).__name__)
                report_at = 0
            await asyncio.sleep(HEARTBEAT_SECONDS)
    finally:
        path.unlink(missing_ok=True)
        pending.unlink(missing_ok=True)
