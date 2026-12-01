"""Shared test fixtures for ForgePath."""

import os
from types import SimpleNamespace

import pytest

# Importing application modules constructs the process-level SQLAlchemy engine.
# Force that engine onto an isolated in-memory database before any app import;
# PostgreSQL integration tests create and migrate their own disposable engine.
os.environ["DATABASE_URL"] = "sqlite+aiosqlite:///:memory:"

from app.api import dependencies


@pytest.fixture
def mock_platform_admission(monkeypatch):
    """Provider contract tests exercise mocked transports without PostgreSQL."""
    from unittest.mock import AsyncMock
    from app.services import platform_quota

    admission = AsyncMock()
    monkeypatch.setattr(platform_quota, "reserve", admission)
    monkeypatch.setattr(platform_quota, "reconcile", AsyncMock())
    return admission


@pytest.fixture(autouse=True)
def support_legacy_database_mocks(monkeypatch):
    """
    Preserve existing isolated route tests.

    Older route tests use SimpleNamespace as a database
    placeholder. Those tests do not exercise AI credentials.

    Real database sessions continue through the actual
    credential-loading implementation.
    """

    original_loader = dependencies.load_user_ai_choice

    async def load_test_ai_choice(db, user_id):
        if isinstance(db, SimpleNamespace):
            return None

        return await original_loader(db, user_id)

    monkeypatch.setattr(
        dependencies,
        "load_user_ai_choice",
        load_test_ai_choice,
    )


@pytest.fixture(autouse=True)
def isolate_best_effort_telemetry(monkeypatch, request):
    """Keep ordinary tests out of the developer's configured database.

    Telemetry persistence has dedicated unit and PostgreSQL schema coverage.
    Tests of providers, routes and workflows must not open the process-global
    database pool merely because a mocked operation completed successfully.
    """

    if request.node.path.name in {
        "test_ai_usage_tracking.py",
        "test_postgres_integration.py",
    }:
        return

    from app.api.v1.routes import execution, project_execution
    from app.services import ai_usage_tracking
    from app.services.agent_orchestration import nodes

    async def record_metadata_without_database(*_args, **_kwargs):
        return True

    monkeypatch.setattr(
        ai_usage_tracking,
        "record_ai_usage_event",
        record_metadata_without_database,
    )
    monkeypatch.setattr(
        ai_usage_tracking,
        "record_agent_test_run",
        record_metadata_without_database,
    )
    monkeypatch.setattr(
        nodes,
        "record_agent_test_run",
        record_metadata_without_database,
    )
    monkeypatch.setattr(
        execution,
        "record_agent_test_run",
        record_metadata_without_database,
    )
    monkeypatch.setattr(
        project_execution,
        "record_agent_test_run",
        record_metadata_without_database,
    )


@pytest.fixture(autouse=True)
def prohibit_configured_database_in_unit_tests(monkeypatch, request):
    """Require tests to supply an isolated database session explicitly."""

    if request.node.path.name == "test_postgres_integration.py":
        return

    from app.db import session as database_session
    from app.services import (
        ai_usage_tracking,
        auth_rate_limit,
        project_review_agent,
        project_review_worker,
    )
    from app.services.test_execution import worker as test_worker

    def configured_database_is_forbidden(*_args, **_kwargs):
        raise AssertionError(
            "Unit tests must not use ForgePath's configured database. "
            "Provide an isolated SQLite session or disposable PostgreSQL "
            "session explicitly."
        )

    for module in (
        database_session,
        ai_usage_tracking,
        auth_rate_limit,
        project_review_agent,
        project_review_worker,
        test_worker,
    ):
        monkeypatch.setattr(
            module,
            "SessionLocal",
            configured_database_is_forbidden,
        )
