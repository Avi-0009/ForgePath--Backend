"""Application shutdown releases process-level resources."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

from app import main


def test_unit_suite_uses_isolated_database_engine():
    expected = "sqlite+aiosqlite:///:memory:"

    assert main.settings.database_url == expected
    assert main.engine.url.drivername == "sqlite+aiosqlite"
    assert main.engine.url.database == ":memory:"


def test_lifespan_disposes_application_database_pool(monkeypatch):
    database_engine = SimpleNamespace(dispose=AsyncMock())
    monkeypatch.setattr(main, "engine", database_engine)
    monkeypatch.setattr(main.settings, "embedding_provider", None)

    async def run_lifespan():
        async with main.lifespan(main.app):
            pass

    asyncio.run(run_lifespan())

    database_engine.dispose.assert_awaited_once_with()
