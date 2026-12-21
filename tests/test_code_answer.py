"""Code route tests with a fake sandbox: schema, repair, timeouts, charts."""
from __future__ import annotations

import pytest

from askdata.code_answer import CodeAnswerService, extract_python_code
from askdata.llm import LLMError
from askdata.sandbox import SandboxUnavailable
from askdata.service import AskError


class FakeLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def complete(self, messages, *, max_tokens=800, temperature=0.0):
        self.calls.append([dict(m) for m in messages])
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


class FakeSandbox:
    def __init__(self, results=None, available=True, raises=None):
        self.results = list(results or [])
        self.is_available = available
        self.raises = raises
        self.calls = []

    def available(self):
        return self.is_available

    def health(self):
        return {"available": self.is_available, "daemon": self.is_available, "image": self.is_available}

    def run(self, code, csv_data, *, timeout_s=None):
        self.calls.append((code, csv_data, timeout_s))
        if self.raises:
            raise self.raises
        return dict(self.results.pop(0))


def good_result(**overrides):
    result = {
        "ok": True, "exit_code": 0, "timed_out": False, "stdout": "", "stderr": "", "duration_ms": 25.0,
        "container": "askdata-sbx-test", "parsed": {
            "answer": "The median revenue is 2,400.",
            "table": {"columns": ["metric", "value"], "rows": [["median", 2400.0]]},
            "chart": {"type": "bar", "x": "metric", "y": "value", "title": "Median revenue"},
            "assumptions": ["Revenue column used."],
        },
    }
    result.update(overrides)
    return result


def svc(replies, results=None, **kwargs):
    llm, sandbox = FakeLLM(replies), FakeSandbox(results, **kwargs)
    return CodeAnswerService(object(), llm, settings=object(), sandbox=sandbox), llm, sandbox


# Replace object store with tests fixture based service factory.

def build_service(store, settings, replies, results=None, **kwargs):
    llm, sandbox = FakeLLM(replies), FakeSandbox(results, **kwargs)
    return CodeAnswerService(store, llm, settings, sandbox=sandbox), llm, sandbox


def test_extract_python_code_strips_fences_and_prose():
    assert extract_python_code("```python\nprint(1)\n```").strip() == "print(1)"
    assert extract_python_code("print(2)") == "print(2)"
    assert extract_python_code("  ") == ""


def test_code_answer_runs_real_csv_export_and_validates_result(settings, store, sample_dataset):
    service, llm, sandbox = build_service(store, settings, ["```python\nprint(1)\n```"], [good_result()])
    result = service.answer(sample_dataset["id"], "What is median revenue?")
    assert result["answer"] == "The median revenue is 2,400."
    assert result["code"] == "print(1)"
    assert result["result"]["columns"] == ["metric", "value"] and result["result"]["rows"] == [["median", 2400.0]]
    assert result["chart"]["type"] == "bar" and result["attempts"] == 1
    assert result["sandbox"]["ok"] is True and "parsed" not in result["sandbox"]
    assert "ASKDATA_INPUT" in llm.calls[0][0]["content"]
    assert "JSON" in llm.calls[0][0]["content"]
    code, csv_text, timeout = sandbox.calls[0]
    assert code == "print(1)" and csv_text.startswith("order_id,order_date,") and len(csv_text.splitlines()) == 193
    assert timeout == 10.0


def test_code_answer_repairs_after_sandbox_failure(settings, store, sample_dataset):
    failed = {"ok": False, "exit_code": 1, "timed_out": False, "stdout": "", "stderr": "ZeroDivisionError: division by zero", "duration_ms": 10.0}
    service, llm, sandbox = build_service(store, settings, ["print(1/0)", "print(1)"], [failed, good_result()])
    result = service.answer(sample_dataset["id"], "Compute something")
    assert result["attempts"] == 2 and result["answer"].startswith("The median")
    assert "previous program failed" in llm.calls[1][-1]["content"].lower()
    assert "ZeroDivisionError" in llm.calls[1][-1]["content"]
    assert len(sandbox.calls) == 2


def test_invalid_table_shape_then_repair(settings, store, sample_dataset):
    bad = good_result(parsed={"answer": "x", "table": {"columns": ["a", "b"], "rows": [1, 2]}})
    service, llm, sandbox = build_service(store, settings, ["print(1)", "print(2)"], [bad, good_result()])
    result = service.answer(sample_dataset["id"], "Compute something")
    assert result["attempts"] == 2 and "invalid result json" in llm.calls[1][-1]["content"].lower()


def test_code_answer_after_two_bad_results_raises(settings, store, sample_dataset):
    bad = good_result(parsed={"answer": "", "table": None})
    service, _, _ = build_service(store, settings, ["print(1)", "print(2)"], [bad, bad])
    with pytest.raises(AskError, match="could not complete this analysis"):
        service.answer(sample_dataset["id"], "Compute something")


def test_code_answer_rejects_timeout_and_repairs(settings, store, sample_dataset):
    timeout = good_result(ok=False, exit_code=None, timed_out=True, parsed=None)
    service, llm, _ = build_service(store, settings, ["while True: pass", "print(1)"], [timeout, good_result()])
    result = service.answer(sample_dataset["id"], "Compute something")
    assert result["attempts"] == 2 and "time limit" in llm.calls[1][-1]["content"].lower()


def test_invalid_chart_falls_back_to_table(settings, store, sample_dataset):
    parsed = good_result()["parsed"]
    parsed = {**parsed, "chart": {"type": "bar", "x": "nope", "y": "value"}}
    service, _, _ = build_service(store, settings, ["print(1)"], [good_result(parsed=parsed)])
    result = service.answer(sample_dataset["id"], "Give me a chart")
    assert result["chart"]["type"] == "table"


def test_code_sandbox_unavailable_becomes_clear_ask_error(settings, store, sample_dataset):
    service, _, _ = build_service(store, settings, ["print(1)"], [good_result()])
    service.sandbox = FakeSandbox([], raises=SandboxUnavailable("docker missing"))
    with pytest.raises(AskError, match="sandbox is unavailable"):
        service.answer(sample_dataset["id"], "Compute something")


def test_code_llm_failure_is_ask_error(settings, store, sample_dataset):
    service, _, _ = build_service(store, settings, [LLMError("gateway offline")])
    with pytest.raises(AskError, match="model failed"):
        service.answer(sample_dataset["id"], "Compute something")


def test_code_answer_available_delegates_and_health(settings, store, sample_dataset):
    service, _, _ = build_service(store, settings, ["print(1)"], [])
    assert service.available() is True and service.health()["available"] is True
    service.sandbox.is_available = False
    assert service.available() is False
