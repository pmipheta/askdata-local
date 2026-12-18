"""AskData Local orchestration: schema prompt, SQL planning, repair, explanation and follow-ups."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass
from typing import Any

from .config import Settings
from .llm import ChatClient, LLMError, extract_json_object
from .sql_guard import SQLExecutionError, SQLValidationError, execute_readonly
from .store import DatasetError, DatasetStore

CHART_TYPES = {"bar", "line", "scatter", "table"}


class AskError(RuntimeError):
    """A user-facing question-answering error."""


@dataclass
class ConversationStore:
    max_turns: int = 3

    def __post_init__(self) -> None:
        self._turns: dict[str, list[dict[str, Any]]] = {}

    def get(self, conversation_id: str) -> list[dict[str, Any]]:
        return list(self._turns.get(conversation_id, []))

    def append(self, conversation_id: str, turn: dict[str, Any]) -> None:
        turns = self._turns.setdefault(conversation_id, [])
        turns.append(turn)
        if len(turns) > self.max_turns:
            del turns[: len(turns) - self.max_turns]

    def clear(self, conversation_id: str) -> None:
        self._turns.pop(conversation_id, None)


def _format_value(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def schema_context(meta: dict[str, Any], samples: list[dict[str, Any]]) -> str:
    lines = ['Table name: "data"', f"Rows: {meta['row_count']:,}", "Columns:"]
    for column in meta["columns"]:
        details = [f"{column['name']} ({column['type']})", f"missing={column['missing_count']}", f"distinct={column['distinct_count']}"]
        if "min" in column:
            details.append(f"range={_format_value(column.get('min'))}..{_format_value(column.get('max'))}")
        if column.get("sample_values"):
            details.append("examples=" + ", ".join(_format_value(v) for v in column["sample_values"]))
        lines.append("- " + "; ".join(details))
    lines.append("Sample rows (first few):")
    lines.append(json.dumps(samples, ensure_ascii=False))
    return "\n".join(lines)


def _history_text(history: list[dict[str, Any]]) -> str:
    if not history:
        return ""
    lines = ["Recent conversation (use only if the new question refers back to it):"]
    for index, turn in enumerate(history, start=1):
        lines.append(f"{index}. Q: {turn.get('question', '')}")
        lines.append(f"   SQL: {turn.get('sql', '')}")
        lines.append(f"   Previous answer: {turn.get('answer', '')[:800]}")
    return "\n".join(lines)


def _plan_messages(meta: dict[str, Any], samples: list[dict[str, Any]], history: list[dict[str, Any]], question: str) -> list[dict[str, str]]:
    system = (
        "You are AskData Local, a careful data analyst. "
        "Convert the user's question into ONE read-only SQLite query over the table named data. "
        "Output ONLY a JSON object with exactly these keys: "
        "sql (string), chart (object with type, x, y, title), assumptions (array of short strings).\n"
        "Rules:\n"
        "- Use only the supplied schema. Never invent tables, columns or numbers.\n"
        "- Write exactly one SELECT or WITH ... SELECT statement. No semicolon. Never modify data.\n"
        "- Do not use ATTACH, PRAGMA, load_extension, file-reading functions, or multiple statements.\n"
        "- For time phrases like last month or recent, use the latest complete period in the data, not today's date. State that assumption.\n"
        "- For time series group by strftime('%Y-%m', date_column) or substr(date_column, 1, 7) and order chronologically.\n"
        "- Round money and rates to 2 decimals using ROUND(...).\n"
        "- Allowed chart.type values: bar, line, scatter, table. For bar/line/scatter, x and y must be exact result column names. "
        "Use table when a chart is not appropriate.\n"
        "- If the question cannot be answered from the data, return sql as an empty string and explain in assumptions.\n"
        "Return no markdown and no text outside the JSON object."
    )
    user = f"Dataset schema:\n{schema_context(meta, samples)}\n\n{_history_text(history)}\n\nQuestion: {question}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _explain_messages(question: str, sql: str, result: dict[str, Any], assumptions: list[str]) -> list[dict[str, str]]:
    preview = {"columns": result["columns"], "rows": result["rows"][:40], "row_count": result["row_count"], "truncated": result["truncated"]}
    system = (
        "You explain database query results to a non-technical user. "
        "Use ONLY the supplied result rows and column names. Never invent numbers. "
        "Answer the original question in one or two clear sentences and mention when the result is empty. "
        "Return ONLY JSON: {\"answer\": string, \"assumptions\": array of short strings}. "
        "Keep assumptions from the plan that remain relevant; add one only if needed."
    )
    user = (
        f"Question: {question}\nSQL: {sql}\n"
        f"Planning assumptions: {json.dumps(assumptions, ensure_ascii=False)}\n"
        f"Query result (first 40 rows of {result['row_count']}, truncated={result['truncated']}):\n"
        f"{json.dumps(preview, ensure_ascii=False)}"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def normalize_chart(chart: Any, columns: list[str], rows: list[list[Any]], question: str = "") -> dict[str, Any]:
    if not isinstance(chart, dict):
        return {"type": "table", "x": None, "y": None, "title": question[:80]}
    kind = str(chart.get("type", "table")).lower()
    x = chart.get("x")
    y = chart.get("y")
    title = str(chart.get("title") or question)[:100]
    if kind not in CHART_TYPES:
        kind = "table"
    if kind in {"bar", "line", "scatter"}:
        if x not in columns or y not in columns or x == y:
            kind = "table"
    if not rows or len(columns) < 2 and kind in {"bar", "line", "scatter"}:
        kind = "table"
    return {"type": kind, "x": x if kind in {"bar", "line", "scatter"} else None, "y": y if kind in {"bar", "line", "scatter"} else None, "title": title}


class AskService:
    def __init__(self, store: DatasetStore, llm: ChatClient, settings: Settings, conversations: ConversationStore | None = None):
        self.store = store
        self.llm = llm
        self.settings = settings
        self.conversations = conversations or ConversationStore(max_turns=settings.max_history_turns)

    def ask(self, dataset_id: str, question: str, conversation_id: str | None = None) -> dict[str, Any]:
        question = (question or "").strip()
        if not question:
            raise AskError("Please enter a question.")
        if len(question) > self.settings.max_question_chars:
            raise AskError(f"Question is too long (maximum {self.settings.max_question_chars} characters).")
        try:
            meta = self.store.load_metadata(dataset_id)
            samples = self.store.sample_rows(dataset_id, self.settings.sample_rows)
            db_path = self.store.db_path(dataset_id)
        except DatasetError:
            raise

        cid = conversation_id if conversation_id else uuid.uuid4().hex
        history = self.conversations.get(cid) if conversation_id else []
        started = time.perf_counter()
        feedback = ""
        plan: dict[str, Any] | None = None
        result: dict[str, Any] | None = None
        sql = ""
        attempts = 0
        last_error = ""
        for _ in range(2):
            attempts += 1
            messages = _plan_messages(meta, samples, history, question)
            if feedback:
                messages.append({"role": "user", "content": feedback})
            try:
                raw = self.llm.complete(messages, max_tokens=700, temperature=0.0)
                candidate = extract_json_object(raw)
                candidate_sql = str(candidate.get("sql", "")).strip()
                if not candidate_sql:
                    assumptions = [str(a) for a in candidate.get("assumptions", []) if str(a).strip()] if isinstance(candidate.get("assumptions"), list) else []
                    reason = "; ".join(assumptions) or "The model did not produce a query for this question."
                    raise AskError(reason)
                result = execute_readonly(db_path, candidate_sql, timeout_ms=self.settings.query_timeout_ms, max_rows=self.settings.max_result_rows)
                plan = candidate
                sql = candidate_sql
                break
            except (LLMError, SQLValidationError, SQLExecutionError) as exc:
                last_error = str(exc)
                feedback = (
                    f"The previous attempt failed: {exc}. "
                    "Return a corrected JSON object with a safe SELECT query using only the schema columns. "
                    "Do not use forbidden operations."
                )
        if plan is None or result is None:
            detail = f" Last error: {last_error}" if last_error else ""
            raise AskError(
                "The local model could not produce a safe SQL query after two attempts. "
                f"Try asking in a simpler way.{detail}"
            )

        assumptions_raw = plan.get("assumptions", [])
        assumptions = [str(item).strip() for item in assumptions_raw if str(item).strip()][:6] if isinstance(assumptions_raw, list) else []
        chart = normalize_chart(plan.get("chart"), result["columns"], result["rows"], question)

        answer = ""
        try:
            explanation_raw = self.llm.complete(_explain_messages(question, sql, result, assumptions), max_tokens=450, temperature=0.0)
            try:
                explanation = extract_json_object(explanation_raw)
                answer = str(explanation.get("answer", "")).strip()
                extra_assumptions = explanation.get("assumptions", [])
                if isinstance(extra_assumptions, list):
                    for item in extra_assumptions:
                        text = str(item).strip()
                        if text and text not in assumptions:
                            assumptions.append(text)
            except LLMError:
                answer = explanation_raw.strip()[:1500]
        except LLMError:
            answer = ""
        if not answer:
            answer = f"The query returned {result['row_count']} row(s)."
        if not result["row_count"]:
            answer = answer or "The query returned no rows. Try a different filter or date range."

        elapsed = round((time.perf_counter() - started) * 1000, 1)
        turn = {
            "question": question,
            "sql": sql,
            "answer": answer,
            "assumptions": assumptions[:8],
            "chart": chart,
            "columns": result["columns"],
        }
        self.conversations.append(cid, turn)
        return {
            "conversation_id": cid,
            "dataset_id": dataset_id,
            "question": question,
            "sql": sql,
            "answer": answer,
            "assumptions": assumptions[:8],
            "chart": chart,
            "result": result,
            "attempts": attempts,
            "latency_ms": elapsed,
        }
