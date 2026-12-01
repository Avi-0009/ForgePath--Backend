from __future__ import annotations

import asyncio
import logging
import math
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Sequence

import httpx

from app.core.ai_usage_context import ai_usage_context
from app.services.embedding_service import (
    EmbeddingAuthorizationError,
    EmbeddingConfigurationError,
    EmbeddingProviderError,
    EmbeddingTransientError,
)


logger = logging.getLogger(__name__)
NVIDIA_EMBEDDINGS_URL = "https://integrate.api.nvidia.com/v1/embeddings"
TRANSIENT_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})


class NvidiaEmbeddingProvider:
    """NVIDIA text embeddings with bounded retries and metadata-only telemetry."""

    def __init__(
        self,
        *,
        api_key: str | None,
        model_name: str = "nvidia/nemotron-3.5-embed-1b",
        dimensions: int = 2048,
        timeout_seconds: float = 60.0,
        connect_timeout_seconds: float = 15.0,
        max_retries: int = 2,
        max_retry_delay_seconds: float = 10.0,
        max_total_retry_delay_seconds: float = 20.0,
        max_batch_inputs: int = 32,
        max_concurrency: int = 2,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if not api_key or not api_key.strip():
            raise EmbeddingConfigurationError(
                "NVIDIA_API_KEY is required to initialize NVIDIA embeddings."
            )
        if not model_name.strip():
            raise EmbeddingConfigurationError("An NVIDIA embedding model is required.")
        if not 128 <= dimensions <= 2048:
            raise EmbeddingConfigurationError(
                "NVIDIA embedding dimensions must be between 128 and 2048."
            )
        if timeout_seconds <= 0 or connect_timeout_seconds <= 0:
            raise EmbeddingConfigurationError("NVIDIA embedding timeouts must be positive.")
        if max_retries < 0:
            raise EmbeddingConfigurationError("NVIDIA embedding retries cannot be negative.")
        if max_retry_delay_seconds < 0 or max_total_retry_delay_seconds < 0:
            raise EmbeddingConfigurationError("NVIDIA embedding retry budgets cannot be negative.")
        if not 1 <= max_batch_inputs <= 128:
            raise EmbeddingConfigurationError("NVIDIA embedding batch size must be between 1 and 128.")
        if not 1 <= max_concurrency <= 8:
            raise EmbeddingConfigurationError("NVIDIA embedding concurrency must be between 1 and 8.")

        self._api_key = api_key.strip()
        self._model_name = model_name.strip()
        self._dimensions = dimensions
        self._max_retries = max_retries
        self._max_retry_delay = max_retry_delay_seconds
        self._max_total_retry_delay = max_total_retry_delay_seconds
        self._max_batch_inputs = max_batch_inputs
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._closed = False
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_seconds, connect=connect_timeout_seconds),
        )

    @property
    def provider_name(self) -> str:
        return "nvidia"

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimensions(self) -> int:
        return self._dimensions

    async def _record_usage(
        self, *, status: str, duration_ms: int, input_tokens: int | None = None,
        total_tokens: int | None = None, request_id: str | None = None,
        error_type: str | None = None,
    ) -> None:
        try:
            from app.services.ai_usage_tracking import record_ai_usage_event

            await record_ai_usage_event(
                provider="nvidia",
                model_id=f"embedding.nvidia.{self._model_name}",
                api_model=self._model_name,
                operation="workspace_embedding",
                request_type="embedding",
                status=status,
                input_tokens=input_tokens,
                output_tokens=0 if input_tokens is not None else None,
                total_tokens=total_tokens,
                duration_ms=duration_ms,
                provider_request_id=request_id,
                error_type=error_type,
            )
        except Exception:
            logger.warning(
                "Embedding usage tracking hook failed; continuing with embeddings.",
                exc_info=True,
            )

    def _retry_delay(self, response: httpx.Response | None, attempt: int) -> float:
        fallback = min(self._max_retry_delay, 0.5 * (2 ** attempt))
        if response is None:
            return fallback
        value = response.headers.get("Retry-After", "").strip()
        if not value:
            return fallback
        try:
            seconds = float(value)
        except ValueError:
            try:
                retry_at = parsedate_to_datetime(value)
                if retry_at.tzinfo is None:
                    retry_at = retry_at.replace(tzinfo=timezone.utc)
                seconds = (retry_at - datetime.now(timezone.utc)).total_seconds()
            except (TypeError, ValueError, OverflowError):
                return fallback
        if not math.isfinite(seconds):
            return fallback
        return max(0.0, min(self._max_retry_delay, seconds))

    async def _request(self, payload: dict) -> httpx.Response:
        delay_spent = 0.0
        from app.services import platform_quota
        for attempt in range(self._max_retries + 1):
            await platform_quota.reserve("embedding")
            response = None
            try:
                response = await self._client.post(
                    NVIDIA_EMBEDDINGS_URL,
                    headers={
                        "Authorization": f"Bearer {self._api_key}",
                        "Content-Type": "application/json",
                        "Accept": "application/json",
                    },
                    json=payload,
                )
                if response.status_code in (401, 403):
                    raise EmbeddingAuthorizationError(
                        "NVIDIA rejected the configured embedding credential."
                    )
                if response.status_code not in TRANSIENT_STATUS_CODES:
                    response.raise_for_status()
                    return response
            except EmbeddingAuthorizationError:
                raise
            except httpx.HTTPStatusError as exc:
                raise EmbeddingProviderError(
                    f"NVIDIA embedding request failed with HTTP {exc.response.status_code}."
                ) from None
            except (httpx.TimeoutException, httpx.RequestError) as exc:
                if attempt >= self._max_retries:
                    raise EmbeddingTransientError(
                        "NVIDIA embedding request was temporarily unavailable."
                    ) from exc

            if attempt >= self._max_retries:
                raise EmbeddingTransientError(
                    "NVIDIA embedding request was temporarily unavailable."
                )
            delay = self._retry_delay(response, attempt)
            if delay_spent + delay > self._max_total_retry_delay:
                raise EmbeddingTransientError(
                    "NVIDIA embedding retry budget was exhausted."
                )
            delay_spent += delay
            await asyncio.sleep(delay)
        raise EmbeddingTransientError("NVIDIA embedding request failed.")

    async def _embed(self, texts: Sequence[str], *, input_type: str) -> list[list[float]]:
        if self._closed:
            raise EmbeddingProviderError("The NVIDIA embedding provider has been closed.")
        if not texts:
            return []
        if len(texts) > self._max_batch_inputs:
            raise ValueError(
                f"An NVIDIA embedding request cannot contain more than {self._max_batch_inputs} inputs."
            )
        if input_type not in ("passage", "query"):
            raise ValueError("Invalid NVIDIA embedding input type.")
        for text in texts:
            if not isinstance(text, str):
                raise ValueError("Embedding input must be text.")
            if not text.strip():
                raise ValueError("Embedding input cannot be empty.")

        payload = {
            "model": self._model_name,
            "input": list(texts),
            "input_type": input_type,
            "modality": "text",
            "encoding_format": "float",
            "embedding_type": "float",
            "dimensions": self._dimensions,
            "truncate": "NONE",
        }
        started_at = time.perf_counter()
        response = None
        with ai_usage_context(operation="workspace_embedding"):
            try:
                async with self._semaphore:
                    response = await self._request(payload)
                result = response.json()
                if not isinstance(result, dict) or not isinstance(result.get("data"), list):
                    raise ValueError("invalid response structure")
                data = result["data"]
                if len(data) != len(texts):
                    raise ValueError("unexpected vector count")
                if any(
                    not isinstance(item, dict)
                    or type(item.get("index")) is not int
                    for item in data
                ):
                    raise ValueError("invalid vector entries")
                ordered = sorted(data, key=lambda item: item.get("index", -1))
                if [item.get("index") for item in ordered] != list(range(len(texts))):
                    raise ValueError("invalid vector ordering")
                vectors = []
                for item in ordered:
                    vector = item.get("embedding")
                    if not isinstance(vector, list) or len(vector) != self._dimensions:
                        raise ValueError("unexpected vector dimensions")
                    if any(
                        isinstance(value, bool)
                        or not isinstance(value, (int, float))
                        or not math.isfinite(float(value))
                        for value in vector
                    ):
                        raise ValueError("invalid vector values")
                    vectors.append([float(value) for value in vector])

                usage = result.get("usage") if isinstance(result.get("usage"), dict) else {}
                input_tokens = usage.get("prompt_tokens")
                total_tokens = usage.get("total_tokens")
                request_id = response.headers.get("x-request-id") or result.get("id")
                if not isinstance(request_id, str):
                    request_id = None
                await self._record_usage(
                    status="succeeded",
                    duration_ms=max(0, round((time.perf_counter() - started_at) * 1000)),
                    input_tokens=input_tokens if type(input_tokens) is int and input_tokens >= 0 else None,
                    total_tokens=total_tokens if type(total_tokens) is int and total_tokens >= 0 else None,
                    request_id=request_id,
                )
                return vectors
            except (EmbeddingProviderError, ValueError, TypeError, httpx.HTTPError) as exc:
                await self._record_usage(
                    status="failed",
                    duration_ms=max(0, round((time.perf_counter() - started_at) * 1000)),
                    error_type=type(exc).__name__,
                )
                if isinstance(exc, EmbeddingProviderError):
                    raise
                raise EmbeddingProviderError(
                    "NVIDIA returned an invalid embedding response."
                ) from exc

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return await self._embed(texts, input_type="passage")

    async def embed_query(self, text: str) -> list[float]:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Embedding query cannot be empty.")
        return (await self._embed([text], input_type="query"))[0]

    async def close(self) -> None:
        if self._closed:
            return
        if self._owns_client:
            await self._client.aclose()
        self._closed = True
