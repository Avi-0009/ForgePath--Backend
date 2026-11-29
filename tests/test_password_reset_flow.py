"""Password recovery keeps account existence private and consumes reset codes."""

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import HTTPException

from app.api.v1.routes import auth as auth_routes
from app.schemas.auth import ForgotPasswordRequest, ResetPasswordRequest
from app.services import password_reset
from app.services.brevo_email import BrevoEmailError


class FakeSession:
    def __init__(self):
        self.commits = 0
        self.rollbacks = 0
        self.statements = []

    async def commit(self):
        self.commits += 1

    async def rollback(self):
        self.rollbacks += 1

    async def execute(self, statement):
        self.statements.append(statement)


def test_forgot_password_has_same_public_response_for_unknown_and_email_failure(monkeypatch):
    db = FakeSession()
    request = ForgotPasswordRequest(email="user@example.com")

    async def unavailable(**_kwargs):
        return False

    monkeypatch.setattr(auth_routes, "request_password_reset_otp", unavailable)
    unknown = asyncio.run(auth_routes.forgot_password(request, db))

    async def email_failed(**_kwargs):
        raise BrevoEmailError("test delivery failure")

    monkeypatch.setattr(auth_routes, "request_password_reset_otp", email_failed)
    failed = asyncio.run(auth_routes.forgot_password(request, db))
    assert unknown == failed


def test_reset_route_rejects_invalid_or_expired_code(monkeypatch):
    async def invalid(**_kwargs):
        return False

    monkeypatch.setattr(auth_routes, "reset_password_with_otp", invalid)
    request = ResetPasswordRequest(
        email="user@example.com", otp="123456", new_password="new-password",
    )
    with pytest.raises(HTTPException) as error:
        asyncio.run(auth_routes.reset_password(request, FakeSession()))
    assert error.value.status_code == 400


def test_reset_consumes_code_and_revokes_sessions_once(monkeypatch):
    db = FakeSession()
    user = SimpleNamespace(id=uuid4(), is_active=True, password_hash="old-hash")
    record = SimpleNamespace(
        otp_hash="hashed-code", expires_at=datetime.now(timezone.utc) + timedelta(minutes=5),
        attempts=0, used_at=None,
    )

    async def get_user(_db, email):
        assert email == "user@example.com"
        return user

    async def get_code(_db, user_id, *, for_update):
        assert user_id == user.id and for_update is True
        return record

    monkeypatch.setattr(password_reset.user_repository, "get_by_email", get_user)
    monkeypatch.setattr(password_reset.otp_repository, "get_by_user_id", get_code)
    monkeypatch.setattr(password_reset, "_hash_otp", lambda code: "hashed-code" if code == "123456" else "wrong")
    monkeypatch.setattr(password_reset, "hash_password", lambda _: "new-hash")

    assert asyncio.run(password_reset.reset_password_with_otp(db, " USER@example.com ", "123456", "new-password")) is True
    assert user.password_hash == "new-hash"
    assert record.used_at is not None
    assert len(db.statements) == 1
    assert db.commits == 1

    assert asyncio.run(password_reset.reset_password_with_otp(db, "user@example.com", "123456", "new-password")) is False
    assert len(db.statements) == 1
    assert db.commits == 1
    assert db.rollbacks == 1


def test_wrong_reset_code_counts_attempt_without_changing_password(monkeypatch):
    db = FakeSession()
    user = SimpleNamespace(id=uuid4(), is_active=True, password_hash="old-hash")
    record = SimpleNamespace(
        otp_hash="hashed-code", expires_at=datetime.now(timezone.utc) + timedelta(minutes=5),
        attempts=0, used_at=None,
    )

    async def get_user(*_args):
        return user

    async def get_code(*_args, **_kwargs):
        return record

    monkeypatch.setattr(password_reset.user_repository, "get_by_email", get_user)
    monkeypatch.setattr(password_reset.otp_repository, "get_by_user_id", get_code)
    monkeypatch.setattr(password_reset, "_hash_otp", lambda _: "wrong")

    assert asyncio.run(password_reset.reset_password_with_otp(db, "user@example.com", "000000", "new-password")) is False
    assert record.attempts == 1
    assert record.used_at is None
    assert user.password_hash == "old-hash"
    assert db.statements == []
    assert db.commits == 1
