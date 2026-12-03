import logging
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.routes.health import router as health_router
from app.api.v1.router import router as api_v1_router
from app.core.config import settings
from app.db.session import engine, get_db

from app.services.embedding_service import EmbeddingService
from app.services.nvidia_embedding_provider import NvidiaEmbeddingProvider
from app.services.vector_store import ChromaVectorStore, compatible_collection_name, get_vector_store_path
from app.services.storage_ownership import api_storage_ownership
from app.services.project_snapshots import _storage_root
from app.services.snapshot_recovery import recover_snapshot_publications
from app.services.workspace_indexing import (
    WorkspaceIndexingService,
    get_embedding_model_identifier,
)
from app.services.agent_orchestration.runtime import AgentRuntimeManager
from app.services.project_index_jobs import ProjectIndexJobManager


logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # All API mutations (even deletion with embeddings disabled) must share
    # one writer. Review and test workers do not run this API lifespan.
    roots = [get_vector_store_path()]
    if settings.project_snapshot_directory:
        roots.append(_storage_root())
    with api_storage_ownership(*roots):
        await recover_snapshot_publications()
        async with _application_lifespan(app):
            yield


@asynccontextmanager
async def _application_lifespan(app: FastAPI):
    """
    Initialize and clean up application-level resources.
    """

    embedding_provider = None
    vector_store = None

    app.state.workspace_indexing_service = None
    app.state.project_index_jobs = None

    # The agent runtime is initialized lazily when first requested.
    agent_runtime_manager = AgentRuntimeManager()
    app.state.agent_runtime_manager = agent_runtime_manager

    try:
        if settings.embedding_provider is None:
            logger.warning(
                "Workspace semantic indexing is disabled. "
                "Configure EMBEDDING_PROVIDER to enable it."
            )

        elif settings.embedding_provider == "openai":
            logger.warning(
                "Legacy EMBEDDING_PROVIDER=openai is disabled. "
                "Set EMBEDDING_PROVIDER=nvidia to enable semantic indexing."
            )

        elif settings.embedding_provider == "nvidia":

            if (
                settings.nvidia_api_key is None
                or not settings.nvidia_api_key.get_secret_value().strip()
            ):
                raise RuntimeError(
                    "NVIDIA_API_KEY is required when "
                    "EMBEDDING_PROVIDER=nvidia."
                )

            embedding_provider = NvidiaEmbeddingProvider(
                api_key=settings.nvidia_api_key.get_secret_value(),
                model_name=settings.embedding_model,
                dimensions=settings.embedding_dimensions,
                max_batch_inputs=settings.embedding_batch_size,
            )

            embedding_service = EmbeddingService(
                provider=embedding_provider,
                batch_size=settings.embedding_batch_size,
            )

            vector_store = ChromaVectorStore(
                dimensions=embedding_service.dimensions,
                embedding_model=get_embedding_model_identifier(
                    embedding_service
                ),
                collection_name=compatible_collection_name(
                    get_embedding_model_identifier(embedding_service),
                    embedding_service.dimensions,
                ),
            )

            app.state.workspace_indexing_service = (
                WorkspaceIndexingService(
                    embedding_service=embedding_service,
                    vector_store=vector_store,
                )
            )
            app.state.project_index_jobs = ProjectIndexJobManager(
                app.state.workspace_indexing_service
            )
            app.state.project_index_jobs.recover_interrupted()

            logger.info(
                "Workspace semantic indexing initialized. "
                "Provider=%s, model=%s, dimensions=%s",
                embedding_service.provider_name,
                embedding_service.model_name,
                embedding_service.dimensions,
            )

        yield

    finally:
        if app.state.project_index_jobs is not None:
            await app.state.project_index_jobs.shutdown()
        app.state.project_index_jobs = None
        app.state.workspace_indexing_service = None

        try:
            if vector_store is not None:
                vector_store.close()

        finally:
            try:
                if embedding_provider is not None:
                    await embedding_provider.close()

            finally:
                try:
                    await agent_runtime_manager.close()

                finally:
                    app.state.agent_runtime_manager = None

                    try:
                        await engine.dispose()
                    except Exception:
                        logger.exception(
                            "Could not release the application database pool."
                        )

        logger.info(
            "Workspace, agent runtime and database resources released."
        )


app: FastAPI = FastAPI(
    title="ForgePath API",
    version="1.0.0",
    lifespan=lifespan,
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=[
        "GET",
        "POST",
        "PUT",
        "PATCH",
        "DELETE",
        "OPTIONS",
    ],
    allow_headers=[
        "Authorization",
        "Content-Type",
        "Accept",
        "X-ForgePath-Expected-Snapshot-Id",
        "X-ForgePath-Expected-Patch",
    ],
)

app.add_middleware(
    TrustedHostMiddleware,
    allowed_hosts=settings.trusted_host_list,
)


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    """Apply defensive headers to every backend response."""
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    response.headers.setdefault(
        "Permissions-Policy",
        "camera=(), microphone=(), geolocation=(), payment=(), usb=()",
    )

    path = request.url.path
    if path.startswith("/api/") or path in {"/", "/health", "/health/db"}:
        response.headers.setdefault("Cache-Control", "no-store")
        response.headers.setdefault("Pragma", "no-cache")
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'none'; frame-ancestors 'none'; "
            "base-uri 'none'; form-action 'none'",
        )

    hostname = request.url.hostname
    if request.url.scheme == "https" and hostname not in {
        "localhost",
        "127.0.0.1",
        "testserver",
    }:
        response.headers.setdefault(
            "Strict-Transport-Security",
            "max-age=31536000; includeSubDomains",
        )

    return response


app.include_router(health_router)
app.include_router(api_v1_router)


@app.get("/", tags=["Root"])
async def root() -> dict[str, str]:
    return {
        "message": "ForgePath API is running",
        "docs": "/docs",
        "health": "/health",
        "db_health": "/health/db",
    }


@app.get("/health/db", tags=["Health"])
async def database_health_check(
    db: Annotated[AsyncSession, Depends(get_db)],
) -> dict[str, str]:
    await db.execute(text("SELECT 1"))

    return {
        "status": "ok",
        "database": "connected",
    }
