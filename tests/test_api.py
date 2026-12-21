from __future__ import annotations

import json

from fastapi.testclient import TestClient

from askdata.main import create_app


class ApiFakeLLM:
    def __init__(self):
        self.calls = 0

    def complete(self, messages, *, max_tokens=800, temperature=0.0):
        self.calls += 1
        if self.calls % 2 == 1:
            return json.dumps({
                "sql": "SELECT region, ROUND(SUM(revenue), 2) AS total_revenue FROM data GROUP BY region ORDER BY total_revenue DESC",
                "chart": {"type": "bar", "x": "region", "y": "total_revenue", "title": "Revenue by region"},
                "assumptions": ["Revenue is summed over the whole dataset."],
            })
        return json.dumps({"answer": "West had the highest total revenue.", "assumptions": []})


def test_root_serves_askdata_browser_ui(settings):
    with TestClient(create_app(settings)) as client:
        response = client.get("/")
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]
        assert "AskData Local" in response.text
        assert "/api/datasets" in response.text
        assert "/health" in response.text


def test_health_and_demo_endpoints(settings):
    with TestClient(create_app(settings)) as client:
        health = client.get("/health").json()
        assert health["status"] == "ok" and health["service"] == "askdata-local"
        assert health["model"] == "auto"
        demo = client.get("/api/demo").json()
        assert demo["sample_dataset"] == "retail_sales.csv"
        assert len(demo["sample_questions"]) == 7


def test_sample_upload_and_dataset_lookup(settings):
    with TestClient(create_app(settings)) as client:
        response = client.post("/api/datasets/sample")
        assert response.status_code == 200
        payload = response.json()
        dataset = payload["dataset"]
        assert dataset["row_count"] == 192
        assert len(payload["preview"]["rows"]) == 5
        assert len(payload["sample_questions"]) == 7
        looked_up = client.get("/api/datasets/" + dataset["id"]).json()
        assert looked_up["dataset"]["id"] == dataset["id"]


def test_csv_upload_endpoint(settings):
    csv_bytes = b"name,score\nAda,10\nGrace,20\nLinus,30\n"
    with TestClient(create_app(settings)) as client:
        response = client.post("/api/datasets", files={"file": ("scores.csv", csv_bytes, "text/csv")})
        assert response.status_code == 200
        dataset = response.json()["dataset"]
        assert dataset["filename"] == "scores.csv"
        assert dataset["row_count"] == 3
        assert [c["name"] for c in dataset["columns"]] == ["name", "score"]


def test_upload_endpoint_rejects_non_csv(settings):
    with TestClient(create_app(settings)) as client:
        response = client.post("/api/datasets", files={"file": ("notes.txt", b"hello", "text/plain")})
        assert response.status_code == 400
        assert "Unsupported file type" in response.json()["detail"]


def test_ask_endpoint_with_fake_llm(settings):
    app = create_app(settings, llm=ApiFakeLLM())
    with TestClient(app) as client:
        dataset = client.post("/api/datasets/sample").json()["dataset"]
        response = client.post("/api/datasets/" + dataset["id"] + "/ask", json={"question": "Show revenue by region."})
        assert response.status_code == 200
        data = response.json()
        assert data["answer"] == "West had the highest total revenue."
        assert data["chart"]["type"] == "bar"
        assert data["result"]["row_count"] == 4
        assert len(data["conversation_id"]) == 32
        assert data["attempts"] == 1
        clear = client.post("/api/conversations/clear", json={"conversation_id": data["conversation_id"]})
        assert clear.json() == {"cleared": True}


def test_ask_endpoint_rejects_empty_question(settings):
    with TestClient(create_app(settings, llm=ApiFakeLLM())) as client:
        dataset = client.post("/api/datasets/sample").json()["dataset"]
        response = client.post("/api/datasets/" + dataset["id"] + "/ask", json={"question": ""})
        assert response.status_code == 422


def test_ask_and_lookup_missing_dataset_return_404(settings):
    with TestClient(create_app(settings, llm=ApiFakeLLM())) as client:
        assert client.get("/api/datasets/" + "a" * 32).status_code == 404
        response = client.post("/api/datasets/" + "a" * 32 + "/ask", json={"question": "Show revenue"})
        assert response.status_code == 404


def test_ask_endpoint_includes_grounded_route_fields(settings):
    fake = ApiFakeLLM()
    with TestClient(create_app(settings, llm=fake)) as client:
        dataset = client.post("/api/datasets/sample").json()["dataset"]
        data = client.post("/api/datasets/" + dataset["id"] + "/ask", json={"question": "Show revenue by region."}).json()
        assert data["route"] == "sql"
        assert data["route_confidence"] >= 0.90
        assert data["sources"] == [] and data["code"] is None and data["sandbox"] is None
        assert fake.calls == 2


def test_ask_endpoint_clarify_does_not_call_model(settings):
    fake = ApiFakeLLM()
    with TestClient(create_app(settings, llm=fake)) as client:
        dataset = client.post("/api/datasets/sample").json()["dataset"]
        response = client.post("/api/datasets/" + dataset["id"] + "/ask", json={"question": "What do you think about this?"})
        assert response.status_code == 200
        data = response.json()
        assert data["route"] == "clarify"
        assert data["result"]["rows"] == []
        assert "specific" in data["answer"].lower()
        assert fake.calls == 0


class ChatFakeLLM:
    def __init__(self):
        self.calls = 0
    def complete(self, messages, *, max_tokens=800, temperature=0.0):
        self.calls += 1
        return "This is a general answer."


def test_general_chat_without_dataset(settings):
    fake = ChatFakeLLM()
    with TestClient(create_app(settings, llm=fake)) as client:
        response = client.post("/api/chat", json={"question": "What is a language model?"})
        assert response.status_code == 200
        data = response.json()
        assert data["route"] == "chat" and data["answer"] == "This is a general answer."
        assert data["result"]["rows"] == [] and data["sources"] == []
        assert fake.calls == 1


def test_upload_json_dataset_endpoint(settings):
    with TestClient(create_app(settings)) as client:
        payload = json.dumps([{"name": "Ada", "score": 10}, {"name": "Grace", "score": 20}]).encode()
        response = client.post("/api/datasets", files={"file": ("scores.json", payload, "application/json")})
        assert response.status_code == 200
        assert response.json()["dataset"]["row_count"] == 2


def test_ui_exposes_export_and_saved_analysis_controls(settings):
    with TestClient(create_app(settings)) as client:
        html = client.get("/").text
        for marker in ("Export CSV", "Download PNG", "Copy answer", "Saved analyses", "askdata.saved.v1", "/api/chat", ".pdf"):
            assert marker in html
