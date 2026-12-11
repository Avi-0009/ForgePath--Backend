import asyncio
import time
from unittest.mock import AsyncMock
import pytest

from app.core.config import PublicEmailBudget
from app.services import hosted_review_service as service
from app.services import project_review_worker as worker
from app.services import project_review_readiness as readiness


@pytest.mark.parametrize(("queue", "direct", "runners", "private", "error"), [
    (False, False, {"pytest", "npm", "go"}, False, None),
    (True, False, {"pytest"}, True, None),
    (True, False, {"pytest", "npm"}, True, "pytest-only"),
    (True, False, set(), True, "pytest-only"),
    (True, False, {"pytest"}, False, "private beta allowlist"),
    (True, True, {"pytest"}, True, "direct project test execution disabled"),
    (False, True, {"pytest"}, True, "direct project test execution disabled"),
])
def test_hosted_supervisor_configuration(monkeypatch, queue, direct, runners, private, error):
    monkeypatch.setattr(service.settings, "project_snapshot_backend", "postgresql")
    monkeypatch.setattr(service.settings, "project_review_submissions_enabled", False)
    monkeypatch.setattr(service.settings, "project_test_submissions_enabled", queue)
    monkeypatch.setattr(service.settings, "forgepath_allow_direct_project_tests", direct)
    monkeypatch.setattr(service.settings, "project_test_allowed_runners", frozenset(runners))
    monkeypatch.setattr(service.settings, "forgepath_private_beta_emails", ["allowed@example.test"] if private else [])
    if error:
        with pytest.raises(SystemExit, match=error):
            service._validate_settings()
    else:
        service._validate_settings()


@pytest.mark.parametrize(("queue", "budget", "review_limit", "error"), [
    (False, True, 1, None),
    (True, True, 1, "Test Lab submissions disabled"),
    (False, False, 1, "transactional email budget"),
    (False, True, None, "per-account review limit"),
])
def test_public_hosted_configuration_keeps_reviews_protected(monkeypatch, queue, budget, review_limit, error):
    monkeypatch.setattr(service.settings, "project_snapshot_backend", "postgresql")
    monkeypatch.setattr(service.settings, "forgepath_public_registration_enabled", True)
    monkeypatch.setattr(service.settings, "forgepath_private_beta_emails", [])
    monkeypatch.setattr(service.settings, "project_review_submissions_enabled", True)
    monkeypatch.setattr(service.settings, "project_test_submissions_enabled", queue)
    monkeypatch.setattr(service.settings, "forgepath_allow_direct_project_tests", False)
    monkeypatch.setattr(service.settings, "forgepath_public_email_budget",
                        PublicEmailBudget(verification_sends=1, recovery_requests=1) if budget else None)
    monkeypatch.setattr(service.settings, "forgepath_public_review_hourly_limit", review_limit)
    if error:
        with pytest.raises(SystemExit, match=error):
            service._validate_settings()
    else:
        service._validate_settings()


class Child:
    def __init__(self):
        self.exited = asyncio.Event()
        self.returncode = None

    async def wait(self):
        await self.exited.wait()
        return self.returncode

    def exit(self, code):
        self.returncode = code
        self.exited.set()

    def terminate(self):
        self.exit(-15)


def test_supervisor_stops_both_children_on_shutdown(monkeypatch):
    async def check():
        shutdown = asyncio.Event()
        children = [Child(), Child()]
        launch = AsyncMock(side_effect=children)
        monkeypatch.setattr(service.asyncio, "create_subprocess_exec", launch)
        shutdown.set()
        assert await service.supervise(shutdown) == 0
        assert [child.returncode for child in children] == [-15, -15]
        assert launch.await_args_list[1].args[-2:] == (
            "app.services.project_review_worker", "--pause-when-disabled",
        )

    asyncio.run(check())


def test_worker_exit_stops_api_and_reports_failure(monkeypatch):
    async def check():
        api, background = Child(), Child()
        background.exit(2)
        monkeypatch.setattr(service.asyncio, "create_subprocess_exec", AsyncMock(side_effect=[api, background]))
        assert await service.supervise(asyncio.Event()) == 1
        assert api.returncode == -15

    asyncio.run(check())


@pytest.mark.parametrize("submissions_enabled", [False, True])
def test_hosted_worker_claims_nothing_when_disabled_or_unready(monkeypatch, submissions_enabled):
    async def check():
        monkeypatch.setattr(worker.settings, "project_review_submissions_enabled", submissions_enabled)
        monkeypatch.setattr(worker, "hosted_worker_ready", lambda: False)
        claim = AsyncMock()
        monkeypatch.setattr(worker, "process_once", claim)
        task = asyncio.create_task(worker.run_forever(pause_when_disabled=True))
        await asyncio.sleep(0)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        claim.assert_not_awaited()

    asyncio.run(check())


def test_readiness_requires_fresh_receipt(tmp_path, monkeypatch):
    path = tmp_path / "heartbeat"
    monkeypatch.setattr(readiness.settings, "project_review_heartbeat_path", str(path))
    assert not readiness.hosted_worker_ready()
    path.write_text(str(time.monotonic() - readiness.STALE_SECONDS), encoding="ascii")
    assert not readiness.hosted_worker_ready()
    path.write_text(str(time.monotonic()), encoding="ascii")
    assert readiness.hosted_worker_ready()


def test_hosted_readiness_probes_database_and_removes_receipt_on_shutdown(tmp_path, monkeypatch):
    path = tmp_path / "heartbeat"
    execute = AsyncMock()

    class Session:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            pass

    async def check():
        task = asyncio.create_task(readiness.publish_hosted_readiness(path))
        await asyncio.sleep(0)
        assert readiness.hosted_worker_ready()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        assert not path.exists()
        assert [str(call.args[0]).split("FROM ")[-1] for call in execute.await_args_list] == [
            "project_reviews LIMIT 1", "project_snapshots LIMIT 1",
        ]

    Session.execute = execute
    monkeypatch.setattr(readiness, "SessionLocal", Session)
    monkeypatch.setattr(readiness.settings, "project_snapshot_backend", "postgresql")
    monkeypatch.setattr(readiness.settings, "project_review_heartbeat_path", str(path))
    asyncio.run(check())
