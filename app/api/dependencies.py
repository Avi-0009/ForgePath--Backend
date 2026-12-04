import asyncio
from collections.abc import AsyncGenerator
from typing import Annotated
from uuid import UUID
from datetime import datetime, timezone

import jwt
from fastapi import Depends, HTTPException, status, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.security import decode_access_token
from app.core.config import settings
from app.core.private_beta import email_admitted
from app.core.ai_usage_context import ai_usage_context
from app.core.user_ai_context import user_ai_choice
from app.services.user_ai_configuration import load_user_ai_choice
from app.db.session import get_db
from app.models.user import User
from app.repositories import user as user_repository
from app.repositories.auth_session import get_session_by_id
from app.services.workspace_indexing import WorkspaceIndexingService
from app.core.workspace_access import owned_workspaces
from app.services.workspace import (
    WorkspaceAccessDenied, WorkspaceConfigurationError,
    owned_workspace_roots, resolve_allowed_workspace_root,
)


bearer_scheme = HTTPBearer(auto_error=False)
BETA_ACCOUNT_PATHS = frozenset({
    "/api/v1/auth/me",
    "/api/v1/auth/email-verification/request",
    "/api/v1/auth/email-verification/verify",
})


async def get_current_user(
    request: Request,
    credentials: Annotated[
        HTTPAuthorizationCredentials | None,
        Depends(bearer_scheme),
    ],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> User:
    unauthorized = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or expired access token",
        headers={"WWW-Authenticate": "Bearer"},
    )

    if credentials is None:
        raise unauthorized

    try:
        payload = decode_access_token(credentials.credentials)

        if payload.get("type") != "access":
            raise ValueError("Unexpected token type")

        subject = payload.get("sub")
        session_subject = payload.get("sid")

        if not isinstance(subject, str):
            raise ValueError("Invalid token subject")

        if not isinstance(session_subject, str):
            raise ValueError("Missing authentication session")

        user_id = UUID(subject)
        session_id = UUID(session_subject)

    except (jwt.InvalidTokenError, ValueError, TypeError):
        raise unauthorized from None

    user = await user_repository.get_by_id(db, user_id)

    if user is None or not user.is_active:
        raise unauthorized
    if settings.forgepath_private_beta_emails and not email_admitted(user.email):
        raise unauthorized

    auth_session = await get_session_by_id(db, session_id)

    if (
        auth_session is None
        or auth_session.user_id != user.id
        or auth_session.revoked_at is not None
        or auth_session.expires_at <= datetime.now(timezone.utc)
    ):
        raise unauthorized

    if (
        settings.forgepath_private_beta_emails
        and not user.is_email_verified
        and request.url.path not in BETA_ACCOUNT_PATHS
    ):
        raise HTTPException(403, "Verify your approved email before using the private beta.")

    return user


async def require_owned_workspaces(
    request: Request,
    current_user: Annotated[User, Depends(get_current_user)],
) -> AsyncGenerator[None, None]:
    """Bind every legacy router to the authenticated owner's explicit grants."""
    try:
        roots = await asyncio.to_thread(owned_workspace_roots, current_user.id)
    except (WorkspaceConfigurationError, WorkspaceAccessDenied, OSError, ValueError):
        raise HTTPException(503, "Workspace ownership configuration is unavailable.") from None

    with owned_workspaces(current_user.id, roots):
        # Check direct filesystem targets before history writes, AI calls or service
        # fallbacks. The same policy also runs inside filesystem services.
        target = request.query_params.get("workspace_root")
        if request.method in {"POST", "PUT", "PATCH"}:
            try:
                body = await request.json()
            except ValueError:
                body = None  # Let FastAPI report the normal request validation error.
            if isinstance(body, dict):
                target = body.get("workspace_root", target)
        if isinstance(target, str):
            try:
                await asyncio.to_thread(resolve_allowed_workspace_root, target)
            except WorkspaceAccessDenied:
                raise HTTPException(403, "Workspace access denied.") from None
            except WorkspaceConfigurationError:
                raise HTTPException(503, "Workspace ownership configuration is unavailable.") from None
        yield


async def get_current_user_with_usage_context(
    current_user: Annotated[
        User,
        Depends(get_current_user),
    ],
    db: Annotated[
        AsyncSession,
        Depends(get_db),
    ],
) -> AsyncGenerator[User, None]:
    """
    Authenticate the user and load their personal AI configuration.

    Both AI usage attribution and personal model selection are
    isolated to the current request.
    """

    try:
        choice = await load_user_ai_choice(
            db,
            current_user.id,
        )

    except RuntimeError:
        raise HTTPException(
            status_code=503,
            detail="Personal AI credentials are unavailable",
        ) from None

    with (
        ai_usage_context(user_id=current_user.id),
        user_ai_choice(choice),
    ):
        yield current_user


def get_workspace_indexing_service(
    request: Request,
) -> WorkspaceIndexingService:
    """
    Retrieve the application-level workspace indexing service.

    The service is initialized during FastAPI lifespan startup.
    Return 503 until an embedding provider has been configured.
    """

    indexing_service = getattr(
        request.app.state,
        "workspace_indexing_service",
        None,
    )

    if indexing_service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Workspace semantic indexing is not configured. "
                "Configure an embedding provider before using this endpoint."
            ),
        )

    return indexing_service
