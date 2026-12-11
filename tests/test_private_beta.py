import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from fastapi import HTTPException, Response
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.api import dependencies
from app.api.v1.routes import auth
from app.core.config import settings


APPROVED = "beta-reviewer@example.com"
OUTSIDER = "outsider@example.com"


@pytest.fixture(autouse=True)
def private_beta(monkeypatch):
    monkeypatch.setattr(settings, "forgepath_private_beta_emails", [APPROVED])


def test_beta_configuration_normalizes_and_caps_allowlist(monkeypatch):
    monkeypatch.setenv("FORGEPATH_PRIVATE_BETA_EMAILS", '["Beta-Reviewer@EXAMPLE.COM"]')
    assert type(settings)().forgepath_private_beta_emails == [APPROVED]
    monkeypatch.setenv("FORGEPATH_PRIVATE_BETA_EMAILS", '["a@example.com","b@example.com","c@example.com","d@example.com","e@example.com"]')
    with pytest.raises(ValidationError, match="forgepath_private_beta_emails"):
        type(settings)()


def test_registration_checks_email_before_creating_account(monkeypatch):
    register = AsyncMock()
    monkeypatch.setattr(auth, "register_user", register)
    with pytest.raises(HTTPException) as denied:
        asyncio.run(auth.signup(SimpleNamespace(email=OUTSIDER), None))
    assert denied.value.status_code == 403
    register.assert_not_called()
    asyncio.run(auth.signup(SimpleNamespace(email=APPROVED.upper()), None))
    register.assert_awaited_once()


def test_existing_unapproved_account_cannot_login_or_refresh(monkeypatch):
    user = SimpleNamespace(id=uuid4(), email=OUTSIDER, is_active=True)
    monkeypatch.setattr(auth, "authenticate_user", AsyncMock(return_value=user))
    create_session = AsyncMock()
    monkeypatch.setattr(auth, "create_auth_session", create_session)
    with pytest.raises(HTTPException) as denied:
        asyncio.run(auth.login(None, Response(), None))
    assert denied.value.status_code == 401
    create_session.assert_not_called()

    rotated = SimpleNamespace(session=SimpleNamespace(user_id=user.id), refresh_token="fixture")
    monkeypatch.setattr(auth, "rotate_auth_session", AsyncMock(return_value=rotated))
    monkeypatch.setattr(auth.user_repository, "get_by_id", AsyncMock(return_value=user))
    revoke = AsyncMock()
    monkeypatch.setattr(auth, "revoke_auth_session", revoke)
    with pytest.raises(HTTPException) as denied:
        asyncio.run(auth.refresh_access_token(Response(), None, "fixture"))
    assert denied.value.status_code == 401
    revoke.assert_awaited_once_with(None, "fixture")


def test_existing_bearer_session_is_gated_and_verified_user_can_continue(monkeypatch):
    user = SimpleNamespace(id=uuid4(), email=OUTSIDER, is_active=True, is_email_verified=False)
    session = SimpleNamespace(user_id=user.id, revoked_at=None,
                              expires_at=datetime.now(timezone.utc) + timedelta(minutes=5))
    monkeypatch.setattr(dependencies, "decode_access_token", lambda _: {
        "sub": str(user.id), "sid": str(uuid4()), "type": "access",
    })
    monkeypatch.setattr(dependencies.user_repository, "get_by_id", AsyncMock(return_value=user))
    monkeypatch.setattr(dependencies, "get_session_by_id", AsyncMock(return_value=session))
    credentials = SimpleNamespace(credentials="fixture")
    account = SimpleNamespace(method="GET", url=SimpleNamespace(path="/api/v1/auth/me"))
    engineering = SimpleNamespace(method="GET", url=SimpleNamespace(path="/api/v1/projects"))
    with pytest.raises(HTTPException) as denied:
        asyncio.run(dependencies.get_current_user(account, credentials, None))
    assert denied.value.status_code == 401
    user.email = APPROVED
    assert asyncio.run(dependencies.get_current_user(account, credentials, None)) is user
    with pytest.raises(HTTPException) as unverified:
        asyncio.run(dependencies.get_current_user(engineering, credentials, None))
    assert unverified.value.status_code == 403
    user.is_email_verified = True
    assert asyncio.run(dependencies.get_current_user(engineering, credentials, None)) is user


def test_unverified_account_can_reach_profile_but_not_project_routes(monkeypatch):
    from app.main import app

    now = datetime.now(timezone.utc)
    user = SimpleNamespace(id=uuid4(), email=APPROVED, username="betareviewer",
                           full_name="Beta Reviewer", is_active=True, is_email_verified=False,
                           created_at=now, updated_at=now)
    session = SimpleNamespace(user_id=user.id, revoked_at=None, expires_at=now + timedelta(minutes=5))
    monkeypatch.setattr(dependencies, "decode_access_token", lambda _: {
        "sub": str(user.id), "sid": str(uuid4()), "type": "access",
    })
    monkeypatch.setattr(dependencies.user_repository, "get_by_id", AsyncMock(return_value=user))
    monkeypatch.setattr(dependencies, "get_session_by_id", AsyncMock(return_value=session))
    app.dependency_overrides[dependencies.get_db] = lambda: None
    try:
        client = TestClient(app, headers={"Authorization": "Bearer fixture"})
        assert client.get("/api/v1/auth/me").status_code == 200
        assert client.get("/api/v1/projects").status_code == 403
    finally:
        del app.dependency_overrides[dependencies.get_db]
