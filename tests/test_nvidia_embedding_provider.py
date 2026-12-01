import asyncio

import httpx
import pytest

pytestmark = pytest.mark.usefixtures("mock_platform_admission")

from app.services import ai_usage_tracking
from app.services.embedding_service import (
    EmbeddingAuthorizationError,
    EmbeddingProviderError,
    EmbeddingService,
    EmbeddingTransientError,
)
from app.services.nvidia_embedding_provider import NvidiaEmbeddingProvider

DIMENSIONS = 128


@pytest.fixture(autouse=True)
def avoid_database_telemetry(monkeypatch):
    async def record_usage(**_kwargs):
        return None

    monkeypatch.setattr(ai_usage_tracking, "record_ai_usage_event", record_usage)


def vector(value):
    return [value] * DIMENSIONS


class FakeClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []
        self.closed = False

    async def post(self, url, headers, json):
        self.calls.append({"url": url, "headers": headers, "json": json})
        result = self.responses.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    async def aclose(self):
        self.closed = True


def response(status=200, *, data=None, headers=None, usage=None):
    request = httpx.Request("POST", "https://integrate.api.nvidia.com/v1/embeddings")
    return httpx.Response(
        status,
        request=request,
        headers=headers,
        json={"data": data or [], "usage": usage or {}},
    )


def provider(client, **kwargs):
    return NvidiaEmbeddingProvider(
        api_key="test-nvidia-key",
        dimensions=DIMENSIONS,
        client=client,
        max_retry_delay_seconds=0,
        max_total_retry_delay_seconds=0,
        **kwargs,
    )


def test_passage_and_query_payloads_are_distinct():
    client = FakeClient([
        response(data=[{"index": 0, "embedding": vector(0.1)}]),
        response(data=[{"index": 0, "embedding": vector(0.4)}]),
    ])
    instance = provider(client)

    documents = asyncio.run(instance.embed_documents(["source code"]))
    query = asyncio.run(instance.embed_query("where is authentication"))

    assert documents == [vector(0.1)]
    assert query == vector(0.4)
    passage = client.calls[0]["json"]
    search = client.calls[1]["json"]
    assert passage["input_type"] == "passage"
    assert search["input_type"] == "query"
    for payload in (passage, search):
        assert payload["model"] == "nvidia/nemotron-3.5-embed-1b"
        assert payload["modality"] == "text"
        assert payload["encoding_format"] == "float"
        assert payload["embedding_type"] == "float"
        assert payload["dimensions"] == DIMENSIONS
        assert payload["truncate"] == "NONE"


def test_vectors_are_ordered_by_provider_indices():
    client = FakeClient([response(data=[
        {"index": 1, "embedding": vector(0.4)},
        {"index": 0, "embedding": vector(0.1)},
    ])])
    assert asyncio.run(provider(client).embed_documents(["first", "second"])) == [
        vector(0.1), vector(0.4),
    ]


@pytest.mark.parametrize("embedding", [
    [0.1] * (DIMENSIONS - 1),
    [float("nan")] + [0.1] * (DIMENSIONS - 1),
    [True] + [0.1] * (DIMENSIONS - 1),
])
def test_invalid_vectors_are_rejected(embedding):
    if any(isinstance(value, float) and value != value for value in embedding):
        # A decoded provider payload can contain non-finite values, even though
        # httpx's JSON response constructor refuses to serialize them.
        class DecodedResponse:
            status_code = 200
            headers = {}

            def raise_for_status(self):
                return None

            def json(self):
                return {"data": [{"index": 0, "embedding": embedding}]}

        provider_response = DecodedResponse()
    else:
        provider_response = response(data=[{"index": 0, "embedding": embedding}])
    client = FakeClient([provider_response])
    with pytest.raises(EmbeddingProviderError, match="invalid embedding response"):
        asyncio.run(provider(client).embed_documents(["source code"]))


@pytest.mark.parametrize("status", [400, 401, 403, 404, 413, 422])
def test_permanent_failures_are_not_retried(status):
    client = FakeClient([response(status)])
    expected = EmbeddingAuthorizationError if status in (401, 403) else EmbeddingProviderError
    with pytest.raises(expected):
        asyncio.run(provider(client).embed_documents(["source code"]))
    assert len(client.calls) == 1


def test_transient_failure_retries_with_a_bound():
    client = FakeClient([response(429, headers={"Retry-After": "0"}), response(503), response(200, data=[
        {"index": 0, "embedding": vector(0.1)},
    ])])
    result = asyncio.run(provider(client).embed_documents(["source code"]))
    assert result == [vector(0.1)]
    assert len(client.calls) == 3


def test_transient_failure_stops_after_retry_limit():
    client = FakeClient([response(503), response(503)])
    with pytest.raises(EmbeddingTransientError):
        asyncio.run(provider(client, max_retries=1).embed_documents(["source code"]))
    assert len(client.calls) == 2


def test_batch_and_configuration_limits_are_enforced():
    client = FakeClient([])
    instance = provider(client, max_batch_inputs=2)
    with pytest.raises(ValueError, match="more than 2"):
        asyncio.run(instance.embed_documents(["one", "two", "three"]))
    with pytest.raises(Exception, match="between 128 and 2048"):
        NvidiaEmbeddingProvider(api_key="key", dimensions=127)


def test_configured_service_batch_fits_provider_limit():
    texts = [f"document {index}" for index in range(64)]
    client = FakeClient([response(data=[
        {"index": index, "embedding": vector(0.1)} for index in range(64)
    ])])
    instance = provider(client, max_batch_inputs=64)
    service = EmbeddingService(instance, batch_size=64)

    assert len(asyncio.run(service.embed_documents(texts))) == 64
    assert len(client.calls) == 1


def test_close_does_not_close_injected_client():
    client = FakeClient([])
    instance = provider(client)
    asyncio.run(instance.close())
    assert instance._closed is True
    assert client.closed is False
