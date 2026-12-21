"""API tests for the Docker code route using a fake sandbox service."""

from __future__ import annotations

from fastapi.testclient import TestClient

from askdata.main import create_app


class FakeCodeService:
    def __init__(self, available=True):
        self.is_available = available
        self.calls = []
        self.payload = {
            "answer": "The median revenue is 2400.",
            "code": "print(1)",
            "sandbox": {"ok": True, "duration_ms": 21.0},
            "assumptions": [],
            "chart": {"type": "table"},
            "result": {
                "columns": ["metric", "value"],
                "rows": [["median", 2400.0]],
                "row_count": 1,
                "truncated": False,
                "execution_ms": 21.0,
            },
            "attempts": 1,
            "latency_ms": 55.0,
        }

    def available(self):
        return self.is_available

    def health(self):
        return {
            "available": self.is_available,
            "daemon": True,
            "image": self.is_available,
            "image_name": "fake-sandbox",
        }

    def answer(self, dataset_id, question):
        self.calls.append((dataset_id, question))
        return dict(self.payload)


class DummyLLM:
    def complete(self, messages, **kwargs):
        raise AssertionError("LLM should not be called")


def test_sandbox_health_endpoint(settings):
    code = FakeCodeService()
    with TestClient(create_app(settings, llm=DummyLLM(), code_service=code)) as client:
        data = client.get("/api/sandbox/health").json()
        assert data["available"] is True and data["image_name"] == "fake-sandbox"


def test_code_route_returns_code_sandbox_and_table(settings):
    code = FakeCodeService()
    with TestClient(create_app(settings, llm=DummyLLM(), code_service=code)) as client:
        dataset = client.post("/api/datasets/sample").json()["dataset"]
        response = client.post(
            "/api/datasets/" + dataset["id"] + "/ask",
            json={"question": "Use pandas to calculate the correlation between units and revenue."},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["route"] == "code" and data["route_confidence"] > 0.8
        assert data["answer"].startswith("The median") and data["code"] == "print(1)"
        assert data["sandbox"]["ok"] is True and data["result"]["columns"] == ["metric", "value"]
        assert len(code.calls) == 1


def test_code_route_unavailable_abstains_with_no_sandbox(settings):
    code = FakeCodeService(available=False)
    with TestClient(create_app(settings, llm=DummyLLM(), code_service=code)) as client:
        dataset = client.post("/api/datasets/sample").json()["dataset"]
        data = client.post(
            "/api/datasets/" + dataset["id"] + "/ask",
            json={"question": "Use pandas to calculate the correlation between units and revenue."},
        ).json()
        assert data["route"] == "clarify"
        assert "sandbox" in data["answer"].lower() and not code.calls
