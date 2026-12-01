import asyncio

import httpx
import pytest

pytestmark = pytest.mark.usefixtures("mock_platform_admission")

from app.services import ai_usage_tracking
from app.services.embedding_service import EmbeddingProviderError
from app.services.nvidia_embedding_provider import NvidiaEmbeddingProvider

DIMENSIONS = 128

class FakeClient:
    def __init__(self, response):
        self.response = response

    async def post(self, *_args, **_kwargs):
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


def make_response(payload, headers=None):
    return httpx.Response(
        200,
        request=httpx.Request("POST", "https://integrate.api.nvidia.com/v1/embeddings"),
        headers=headers,
        json=payload,
    )


def test_success_records_metadata_only(monkeypatch):
    recorded = []

    async def record(**kwargs):
        recorded.append(kwargs)

    monkeypatch.setattr(ai_usage_tracking, "record_ai_usage_event", record)
    client = FakeClient(make_response({
        "data": [{"index": 0, "embedding": [0.1] * DIMENSIONS}],
        "usage": {"prompt_tokens": 5, "total_tokens": 5},
    }, {"x-request-id": "request-1"}))
    instance = NvidiaEmbeddingProvider(
        api_key="private-key", dimensions=DIMENSIONS, client=client,
    )

    assert asyncio.run(instance.embed_documents(["private source"])) == [[0.1] * DIMENSIONS]
    assert recorded[0]["provider"] == "nvidia"
    assert recorded[0]["input_tokens"] == 5
    assert recorded[0]["provider_request_id"] == "request-1"
    assert "private-key" not in str(recorded[0])
    assert "private source" not in str(recorded[0])


def test_failure_records_only_sanitized_error_type(monkeypatch):
    recorded = []

    async def record(**kwargs):
        recorded.append(kwargs)

    monkeypatch.setattr(ai_usage_tracking, "record_ai_usage_event", record)
    client = FakeClient(make_response({"data": "private provider body"}))
    instance = NvidiaEmbeddingProvider(api_key="private-key", dimensions=DIMENSIONS, client=client)

    with pytest.raises(EmbeddingProviderError):
        asyncio.run(instance.embed_documents(["private source"]))
    assert recorded[0]["status"] == "failed"
    assert recorded[0]["error_type"] == "ValueError"
    assert "private" not in str(recorded[0])
