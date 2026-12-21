"""AgentService routing and compatibility tests."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from askdata.agent import AgentService
from askdata.router import RouteDecision
from askdata.service import AskError
from askdata.store import DatasetError


class StubSql:
    def __init__(self, missing=False):
        self.settings = SimpleNamespace(max_question_chars=2000)
        self.calls = []
        self.store = SimpleNamespace(load_metadata=self._load)
        self.missing = missing
        self.response = {
            "conversation_id": "conv-sql",
            "dataset_id": "a" * 32,
            "question": "q",
            "answer": "Furniture leads.",
            "sql": "SELECT category FROM data",
            "assumptions": [],
            "chart": {"type": "table"},
            "result": {
                "columns": ["category"],
                "rows": [["Furniture"]],
                "row_count": 1,
                "truncated": False,
                "execution_ms": 0.2,
            },
            "attempts": 1,
            "latency_ms": 5.0,
        }

    def _load(self, dataset_id):
        if self.missing:
            raise DatasetError("Dataset not found.")
        return {"id": dataset_id}

    def ask(self, dataset_id, question, conversation_id=None):
        self.calls.append((dataset_id, question, conversation_id))
        return dict(self.response, conversation_id=conversation_id or "conv-sql")


class StubRouter:
    def __init__(self, family, confidence=0.95, probabilities=None, abstained=False):
        self.decision = RouteDecision(
            family,
            confidence,
            probabilities or {"sql": 0.05, "docs": 0.05, "code": 0.05, "clarify": 0.05},
            0.6,
            abstained,
        )
        self.calls = []

    def predict(self, question):
        self.calls.append(question)
        return self.decision


class StubDocs:
    def __init__(self, available=True):
        self.available = available
        self.calls = []
        self.list_calls = []
        self.payload = {
            "answer": "Revenue means net sales [doc-1#c0].",
            "sources": [{"id": "doc-1#c0", "title": "Glossary"}],
            "assumptions": ["From glossary."],
        }

    def has_documents(self, dataset_id):
        self.list_calls.append(dataset_id)
        return self.available

    def answer(self, dataset_id, question):
        self.calls.append((dataset_id, question))
        return dict(self.payload)


class StubCode:
    def __init__(self, available=True):
        self.is_available = available
        self.calls = []
        self.payload = {
            "answer": "Median is 42.",
            "code": "print(42)",
            "sandbox": {"ok": True, "duration_ms": 20},
            "chart": {"type": "table"},
            "result": {"columns": ["value"], "rows": [[42]], "row_count": 1, "truncated": False, "execution_ms": 1.0},
            "assumptions": [],
        }

    def available(self):
        return self.is_available

    def answer(self, dataset_id, question):
        self.calls.append((dataset_id, question))
        return dict(self.payload)


def test_sql_route_delegates_and_adds_route_fields():
    sql = StubSql()
    service = AgentService(sql, StubRouter("sql"), settings=sql.settings)
    result = service.ask("a" * 32, "What is total revenue by region?")
    assert sql.calls == [("a" * 32, "What is total revenue by region?", None)]
    assert result["route"] == "sql" and result["route_confidence"] == 0.95
    assert (
        result["answer"] == "Furniture leads."
        and result["sources"] == []
        and result["code"] is None
        and result["sandbox"] is None
    )
    assert result["result"]["rows"] == [["Furniture"]]


def test_low_confidence_clarify_does_not_call_sql():
    sql = StubSql()
    result = AgentService(sql, StubRouter("clarify", 0.4), settings=sql.settings).ask("a" * 32, "Analyze this.")
    assert result["route"] == "clarify" and result["result"]["rows"] == [] and result["chart"]["type"] == "table"
    assert "specific" in result["answer"].lower() and not sql.calls


def test_docs_route_without_documents_abstains_to_clarify():
    sql = StubSql()
    docs = StubDocs(False)
    result = AgentService(sql, StubRouter("docs"), docs=docs, settings=sql.settings).ask(
        "a" * 32, "What does revenue mean?"
    )
    assert result["route"] == "clarify" and "document" in result["answer"].lower() and not docs.calls and not sql.calls


def test_docs_route_with_documents_uses_docs_handler():
    sql = StubSql()
    docs = StubDocs()
    result = AgentService(sql, StubRouter("docs"), docs=docs, settings=sql.settings).ask(
        "a" * 32, "What does revenue mean?"
    )
    assert result["route"] == "docs" and result["answer"].startswith("Revenue means")
    assert result["sources"][0]["id"] == "doc-1#c0" and len(docs.calls) == 1 and not sql.calls


def test_code_route_unavailable_abstains_to_clarify():
    sql = StubSql()
    code = StubCode(False)
    result = AgentService(sql, StubRouter("code"), code=code, settings=sql.settings).ask(
        "a" * 32, "Compute the median with pandas."
    )
    assert result["route"] == "clarify" and "sandbox" in result["answer"].lower() and not code.calls and not sql.calls


def test_code_route_available_uses_code_handler():
    sql = StubSql()
    code = StubCode()
    result = AgentService(sql, StubRouter("code"), code=code, settings=sql.settings).ask(
        "a" * 32, "Compute the median with pandas."
    )
    assert (
        result["route"] == "code"
        and result["code"] == "print(42)"
        and result["sandbox"]["ok"] is True
        and result["result"]["rows"] == [[42]]
    )
    assert len(code.calls) == 1 and not sql.calls


def test_missing_dataset_is_checked_before_routing():
    sql = StubSql(True)
    router = StubRouter("sql")
    with pytest.raises(DatasetError):
        AgentService(sql, router, settings=sql.settings).ask("b" * 32, "Show revenue")
    assert not router.calls


@pytest.mark.parametrize("question", ["", "   "])
def test_empty_question_rejected_by_agent(question):
    sql = StubSql()
    router = StubRouter("sql")
    with pytest.raises(AskError, match="enter a question"):
        AgentService(sql, router, settings=sql.settings).ask("a" * 32, question)
    assert not router.calls


def test_too_long_question_rejected_by_agent():
    sql = StubSql()
    router = StubRouter("sql")
    with pytest.raises(AskError, match="too long"):
        AgentService(sql, router, settings=sql.settings).ask("a" * 32, "x" * 2001)
    assert not router.calls


def test_followup_conversation_id_forwarded_to_sql():
    sql = StubSql()
    service = AgentService(sql, StubRouter("sql"), settings=sql.settings)
    first = service.ask("a" * 32, "Show revenue by region.")
    second = service.ask("a" * 32, "Only North now.", first["conversation_id"])
    assert sql.calls[-1][2] == first["conversation_id"] and second["conversation_id"] == "conv-sql"


def test_existing_sql_conversation_bypasses_router_for_followup():
    from askdata.service import ConversationStore
    sql = StubSql()
    sql.conversations = ConversationStore()
    sql.conversations.append('conv-existing', {'question': 'Show revenue by region.', 'sql': 'SELECT region FROM data', 'answer': 'North leads.'})
    router = StubRouter('clarify', 0.624)
    result = AgentService(sql, router, settings=sql.settings).ask('a' * 32, 'What about 2023?', 'conv-existing')
    assert result['route'] == 'sql' and result['conversation_id'] == 'conv-existing'
    assert not router.calls and sql.calls[-1][2] == 'conv-existing'
    assert 'continuing sql conversation' in result['route_notes'].lower()
