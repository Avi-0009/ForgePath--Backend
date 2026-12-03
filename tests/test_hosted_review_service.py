import asyncio
from unittest.mock import AsyncMock

from app.services import hosted_review_service as service
from app.services import project_review_worker as worker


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


def test_disabled_hosted_worker_does_not_claim_existing_jobs(monkeypatch):
    async def check():
        monkeypatch.setattr(worker.settings, "project_review_submissions_enabled", False)
        claim = AsyncMock()
        monkeypatch.setattr(worker, "process_once", claim)
        task = asyncio.create_task(worker.run_forever(pause_when_disabled=True))
        await asyncio.sleep(0)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        claim.assert_not_awaited()

    asyncio.run(check())
