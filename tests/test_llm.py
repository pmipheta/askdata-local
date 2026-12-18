from __future__ import annotations

import httpx
import pytest

from askdata.llm import GatewayLLMClient, LLMError, extract_json_object


class DummyResponse:
    def __init__(self, payload=None, status_error=None):
        self.payload = payload
        self.status_error = status_error

    def raise_for_status(self):
        if self.status_error:
            raise self.status_error

    def json(self):
        return self.payload


class DummyClient:
    last = None

    def __init__(self, timeout):
        self.timeout = timeout

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def post(self, url, json, **kwargs):
        DummyClient.last = {"url": url, "json": json, "timeout": self.timeout, "headers": kwargs.get("headers", {})}
        return self.response


def test_extract_json_accepts_direct_fenced_prose_and_truncated_json():
    assert extract_json_object('{"sql":"SELECT 1"}') == {"sql": "SELECT 1"}
    assert extract_json_object("Here is the plan:\n\x60\x60\x60json\n{\"sql\":\"SELECT 2\"}\n\x60\x60\x60") == {"sql": "SELECT 2"}
    assert extract_json_object('Sure: {"sql":"SELECT 3","assumptions":[]} thanks') == {"sql": "SELECT 3", "assumptions": []}
    with pytest.raises(LLMError):
        extract_json_object('{"sql":"SELECT 4", "chart": {')


@pytest.mark.parametrize("text", ["", "plain text", "{not json}", "[1,2,3]"])
def test_extract_json_rejects_non_objects(text):
    with pytest.raises(LLMError):
        extract_json_object(text)


def test_gateway_llm_client_posts_openai_payload(monkeypatch):
    class Client(DummyClient):
        response = DummyResponse({"choices": [{"message": {"content": '{"answer":"ok"}'}}]})

    monkeypatch.setattr("askdata.llm.httpx.Client", Client)
    client = GatewayLLMClient("http://127.0.0.1:8000/v1/", "auto", 12.5)
    result = client.complete([{"role": "user", "content": "hello"}], max_tokens=50, temperature=0.1)
    assert result == '{"answer":"ok"}'
    assert DummyClient.last["url"] == "http://127.0.0.1:8000/v1/chat/completions"
    assert DummyClient.last["json"]["model"] == "auto"
    assert DummyClient.last["json"]["stream"] is False
    assert DummyClient.last["json"]["max_tokens"] == 50
    assert DummyClient.last["headers"] == {}


def test_gateway_client_can_bypass_cache_for_fresh_evaluation(monkeypatch):
    class Client(DummyClient):
        response = DummyResponse({"choices": [{"message": {"content": "fresh"}}]})

    monkeypatch.setattr("askdata.llm.httpx.Client", Client)
    assert GatewayLLMClient("http://127.0.0.1:8000/v1", "auto", bypass_cache=True).complete([{"role": "user", "content": "x"}]) == "fresh"
    assert DummyClient.last["headers"] == {"x-gateway-no-cache": "true"}


def test_gateway_llm_client_reports_network_and_malformed_errors(monkeypatch):
    class FailingClient(DummyClient):
        def post(self, url, json, **kwargs):
            raise httpx.ConnectError("connection refused")

    monkeypatch.setattr("askdata.llm.httpx.Client", FailingClient)
    with pytest.raises(LLMError, match="Could not reach"):
        GatewayLLMClient("http://127.0.0.1:8000/v1", "auto").complete([{"role": "user", "content": "x"}])

    class BadShapeClient(DummyClient):
        def post(self, url, json, **kwargs):
            return DummyResponse({"unexpected": []})

    monkeypatch.setattr("askdata.llm.httpx.Client", BadShapeClient)
    with pytest.raises(LLMError, match="did not contain"):
        GatewayLLMClient("http://127.0.0.1:8000/v1", "auto").complete([{"role": "user", "content": "x"}])
