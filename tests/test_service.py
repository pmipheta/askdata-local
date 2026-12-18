from __future__ import annotations

import json
import re

import pytest

from askdata.llm import LLMError
from askdata.service import AskError, AskService, ConversationStore, normalize_chart
from askdata.store import DatasetError

PLAN_SQL = "SELECT category, ROUND(SUM(revenue), 2) AS total_revenue FROM data GROUP BY category ORDER BY total_revenue DESC"
PLAN = json.dumps({
    "sql": PLAN_SQL,
    "chart": {"type": "bar", "x": "category", "y": "total_revenue", "title": "Revenue by category"},
    "assumptions": ["All rows are in 2024."],
})
EXPLAIN = json.dumps({"answer": "Furniture had the highest total revenue.", "assumptions": []})


class FakeLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def complete(self, messages, *, max_tokens=800, temperature=0.0):
        self.calls.append(messages)
        if not self.replies:
            raise AssertionError("unexpected extra LLM call")
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


@pytest.fixture
def service(store, settings):
    llm = FakeLLM([PLAN, EXPLAIN])
    return AskService(store, llm, settings), llm


def test_ask_runs_safe_sql_and_returns_answer_chart_result(service, sample_dataset):
    svc, llm = service
    result = svc.ask(sample_dataset["id"], "Which category had the highest revenue?")
    assert result["answer"] == "Furniture had the highest total revenue."
    assert result["sql"] == PLAN_SQL
    assert result["chart"]["type"] == "bar"
    assert result["chart"]["x"] == "category"
    assert result["attempts"] == 1
    assert result["result"]["rows"][0] == ["Furniture", 217993.13]
    assert result["assumptions"] == ["All rows are in 2024."]
    assert len(llm.calls) == 2


def test_schema_prompt_has_only_sample_rows_not_whole_dataset(service, sample_dataset):
    svc, llm = service
    svc.ask(sample_dataset["id"], "Which category had the highest revenue?")
    prompt = llm.calls[0][1]["content"]
    assert "Dataset schema" in prompt
    assert "Sample rows" in prompt
    assert "Furniture" in prompt
    ids = set(re.findall(r"ORD-\d+", prompt))
    assert 1 <= len(ids) <= 8
    assert "Question: Which category had the highest revenue?" in prompt


def test_invalid_sql_is_repaired_once_and_recorded(store, settings, sample_dataset):
    llm = FakeLLM([
        json.dumps({"sql": "DELETE FROM data", "chart": {}, "assumptions": []}),
        PLAN,
        EXPLAIN,
    ])
    result = AskService(store, llm, settings).ask(sample_dataset["id"], "Which category had the highest revenue?")
    assert result["attempts"] == 2
    assert result["sql"] == PLAN_SQL
    assert "previous attempt failed" in llm.calls[1][-1]["content"].lower()
    assert len(llm.calls) == 3


def test_two_invalid_attempts_raise_ask_error_with_detail(store, settings, sample_dataset):
    llm = FakeLLM([
        json.dumps({"sql": "DROP TABLE data", "chart": {}, "assumptions": []}),
        json.dumps({"sql": "SELECT nope FROM data", "chart": {}, "assumptions": []}),
    ])
    with pytest.raises(AskError, match="after two attempts"):
        AskService(store, llm, settings).ask(sample_dataset["id"], "Do something bad")


def test_llm_gateway_failure_gives_helpful_ask_error(store, settings, sample_dataset):
    llm = FakeLLM([LLMError("gateway offline"), LLMError("gateway offline")])
    with pytest.raises(AskError, match="gateway offline"):
        AskService(store, llm, settings).ask(sample_dataset["id"], "Show revenue")


def test_empty_sql_returns_model_assumption(store, settings, sample_dataset):
    llm = FakeLLM([json.dumps({"sql": "", "assumptions": ["Dataset has no profit column."]})])
    with pytest.raises(AskError, match="no profit column"):
        AskService(store, llm, settings).ask(sample_dataset["id"], "What was profit?")


def test_explanation_falls_back_to_raw_text_when_not_json(store, settings, sample_dataset):
    llm = FakeLLM([PLAN, "The query returned Furniture as the leader."])
    result = AskService(store, llm, settings).ask(sample_dataset["id"], "Which category had the highest revenue?")
    assert result["answer"] == "The query returned Furniture as the leader."


def test_explanation_failure_still_returns_query_summary(store, settings, sample_dataset):
    llm = FakeLLM([PLAN, LLMError("temporary explanation failure")])
    result = AskService(store, llm, settings).ask(sample_dataset["id"], "Which category had the highest revenue?")
    assert result["answer"] == "The query returned 3 row(s)."
    assert result["result"]["row_count"] == 3


def test_follow_up_history_is_included_in_second_plan_prompt(store, settings, sample_dataset):
    llm = FakeLLM([PLAN, EXPLAIN, PLAN, EXPLAIN])
    svc = AskService(store, llm, settings)
    first = svc.ask(sample_dataset["id"], "Which category had the highest revenue?")
    second = svc.ask(sample_dataset["id"], "Show every category instead.", first["conversation_id"])
    assert second["conversation_id"] == first["conversation_id"]
    prompt = llm.calls[2][1]["content"]
    assert "Recent conversation" in prompt
    assert "Which category had the highest revenue?" in prompt
    assert "Furniture had the highest total revenue." in prompt


def test_conversation_store_keeps_latest_turns_only():
    conv = ConversationStore(max_turns=2)
    conv.append("c", {"question": "one"})
    conv.append("c", {"question": "two"})
    conv.append("c", {"question": "three"})
    assert [turn["question"] for turn in conv.get("c")] == ["two", "three"]


@pytest.mark.parametrize("question", ["", "   "])
def test_empty_question_rejected(service, sample_dataset, question):
    svc, _ = service
    with pytest.raises(AskError, match="enter a question"):
        svc.ask(sample_dataset["id"], question)


def test_too_long_question_rejected(service, sample_dataset):
    svc, _ = service
    with pytest.raises(AskError, match="too long"):
        svc.ask(sample_dataset["id"], "x" * 2001)


def test_missing_dataset_rejected(service):
    svc, _ = service
    with pytest.raises(DatasetError, match="not found"):
        svc.ask("b" * 32, "Show revenue")


@pytest.mark.parametrize(
    "chart,columns,rows,expected_type,expected_x",
    [
        ({"type": "bar", "x": "category", "y": "revenue"}, ["category", "revenue"], [[1, 2]], "bar", "category"),
        ({"type": "LINE", "x": "month", "y": "revenue"}, ["month", "revenue"], [[1, 2]], "line", "month"),
        ({"type": "scatter", "x": "units", "y": "revenue"}, ["units", "revenue"], [[1, 2]], "scatter", "units"),
        ({"type": "bar", "x": "missing", "y": "revenue"}, ["category", "revenue"], [[1, 2]], "table", None),
        ({"type": "pie", "x": "category", "y": "revenue"}, ["category", "revenue"], [[1, 2]], "table", None),
        ({"type": "table", "x": "category", "y": "revenue"}, ["category", "revenue"], [[1, 2]], "table", None),
        ({"type": "bar", "x": "category", "y": "revenue"}, ["category", "revenue"], [], "table", None),
        (None, ["category", "revenue"], [[1, 2]], "table", None),
    ],
)
def test_normalize_chart_validates_against_result_columns(chart, columns, rows, expected_type, expected_x):
    output = normalize_chart(chart, columns, rows)
    assert output["type"] == expected_type
    assert output["x"] == expected_x
