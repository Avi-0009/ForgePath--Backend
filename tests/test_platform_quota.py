import asyncio
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest

from app.core import ai_provider
from app.core.ai_usage_context import ai_usage_context
from app.core.config import CompletionQuota
from app.services import platform_quota as quota
from app.services.nvidia_embedding_provider import NvidiaEmbeddingProvider


@pytest.mark.parametrize("failure", ["missing_owner", "missing_policy", "unavailable_db"])
def test_completion_rejected_before_transport(monkeypatch, failure):
    policy = CompletionQuota(user_requests=1, global_requests=2, window_seconds=60)
    monkeypatch.setattr(quota.settings, "platform_completion_quota",
                        None if failure == "missing_policy" else policy)
    monkeypatch.setattr(quota, "SessionLocal", Mock(begin=Mock(side_effect=OSError())))
    monkeypatch.setattr(ai_provider, "_get_api_key", lambda *_: "dummy")
    send = AsyncMock()
    monkeypatch.setattr(ai_provider, "_request_nvidia", send)
    with ai_usage_context(user_id=None if failure == "missing_owner" else uuid4()):
        with pytest.raises(quota.PlatformQuotaError) as denied:
            asyncio.run(ai_provider.generate_completion(instructions="test", prompt="test"))
    assert denied.value.status_code == 503
    send.assert_not_awaited()


def test_embedding_retry_requires_new_admission(monkeypatch):
    import httpx
    client = Mock(post=AsyncMock(side_effect=httpx.ConnectError("offline")))
    reserve = AsyncMock(side_effect=[uuid4(), quota.PlatformQuotaError(429, "Retry later")])
    monkeypatch.setattr(quota, "reserve", reserve)
    provider = NvidiaEmbeddingProvider(api_key="dummy", client=client, max_retries=1)
    with pytest.raises(quota.PlatformQuotaError) as denied:
        asyncio.run(provider.embed_query("test"))
    assert denied.value.status_code == 429
    assert reserve.await_count == 2
    client.post.assert_awaited_once()


@pytest.mark.parametrize("failure", [ai_provider.AIProviderError("offline"), asyncio.CancelledError()])
def test_failed_or_cancelled_completion_keeps_admission(monkeypatch, failure):
    from app.services import ai_usage_tracking

    reserve = AsyncMock(return_value=uuid4())
    reconcile = AsyncMock()
    send = AsyncMock(side_effect=failure)
    monkeypatch.setattr(quota, "reserve", reserve)
    monkeypatch.setattr(quota, "reconcile", reconcile)
    monkeypatch.setattr(ai_provider, "_get_api_key", lambda *_: "dummy")
    monkeypatch.setattr(ai_provider, "_request_nvidia", send)
    monkeypatch.setattr(ai_usage_tracking, "record_ai_usage_event", AsyncMock())
    with ai_usage_context(user_id=uuid4()), pytest.raises(type(failure)):
        asyncio.run(ai_provider.generate_completion(instructions="test", prompt="test", max_output_tokens=16))
    reserve.assert_awaited_once_with("completion", 16)
    send.assert_awaited_once()
    reconcile.assert_not_awaited()
