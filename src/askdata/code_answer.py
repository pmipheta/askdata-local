"""Model-written Python analysis inside the Docker Code Execution Sandbox."""
from __future__ import annotations

import csv
import io
import re
import sqlite3
import time
from typing import Any

from .config import Settings
from .llm import ChatClient, LLMError
from .sandbox import DockerCodeSandbox, SandboxUnavailable
from .service import AskError, normalize_chart, schema_context
from .store import DatasetError, DatasetStore

_FENCE_RE = re.compile(r"\x60{3}(?:python|py)?\s*([\s\S]*?)\x60{3}", re.IGNORECASE)


def extract_python_code(text: str) -> str:
    if not isinstance(text, str) or not text.strip():
        return ""
    fenced = _FENCE_RE.search(text)
    code = fenced.group(1) if fenced else text
    return code.strip()


def _csv_export(store: DatasetStore, dataset_id: str) -> str:
    db_path = store.db_path(dataset_id)
    out = io.StringIO()
    with sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True) as conn:
        cursor = conn.execute('SELECT * FROM "data"')
        columns = [item[0] for item in cursor.description or []]
        writer = csv.writer(out)
        writer.writerow(columns)
        writer.writerows(cursor.fetchall())
    return out.getvalue()


class CodeAnswerService:
    def __init__(self, store: DatasetStore, llm: ChatClient, settings: Settings,
                 sandbox: DockerCodeSandbox | None = None, *, max_attempts: int = 2):
        self.store = store
        self.llm = llm
        self.settings = settings
        self.sandbox = sandbox or DockerCodeSandbox(image=getattr(settings, "sandbox_image", "askdata-sandbox:py312"),
                                                     timeout_s=getattr(settings, "sandbox_timeout_s", 10.0))
        self.max_attempts = max_attempts

    def available(self) -> bool:
        try:
            return bool(self.sandbox.available())
        except Exception:  # noqa: BLE001
            return False

    def health(self) -> dict[str, Any]:
        try:
            return self.sandbox.health()
        except Exception as exc:  # noqa: BLE001
            return {"available": False, "error": str(exc)}

    def _system(self) -> str:
        return (
            "You write one safe Python data-analysis script for an isolated sandbox. "
            "The input CSV path is available in the environment variable ASKDATA_INPUT; read it with pandas.read_csv(os.environ['ASKDATA_INPUT']). "
            "You may use only Python's standard library plus pandas and numpy; no file/network/process operations. "
            "At the end of the program, print ONE JSON object to stdout with keys: answer (short string), "
            "table (optional object with columns list and rows list), chart (optional object with type, x, y, title where type is bar/line/scatter/table), "
            "assumptions (optional list of strings). Do not print markdown fences or prose around the program. "
            "The program must be deterministic, finish within 10 seconds and must not modify the dataset."
        )

    def _messages(self, meta: dict[str, Any], samples: list[dict[str, Any]], question: str) -> list[dict[str, str]]:
        return [{"role": "system", "content": self._system()},
                {"role": "user", "content": f"Dataset schema:\n{schema_context(meta, samples)}\n\nQuestion: {question}\n\nReturn only Python code."}]

    @staticmethod
    def _normalize_table(parsed: dict[str, Any], max_rows: int) -> tuple[list[str], list[list[Any]]]:
        table = parsed.get("table")
        if table is None:
            return [], []
        if not isinstance(table, dict):
            raise ValueError("table must be an object with columns and rows")
        columns = table.get("columns", [])
        rows = table.get("rows", [])
        if not isinstance(columns, list) or not isinstance(rows, list):
            raise ValueError("table columns and rows must be lists")
        columns = [str(col) for col in columns]
        if not columns or any(not row or not isinstance(row, list) or len(row) != len(columns) for row in rows):
            raise ValueError("table rows must match columns")
        rows = rows[:max_rows]
        for row in rows:
            if any(not isinstance(cell, (str, int, float, bool, type(None))) for cell in row):
                raise ValueError("table cells must be JSON scalars")
        return columns, rows

    def answer(self, dataset_id: str, question: str) -> dict[str, Any]:
        started = time.perf_counter()
        try:
            meta = self.store.load_metadata(dataset_id)
            samples = self.store.sample_rows(dataset_id, getattr(self.settings, "sample_rows", 4))
            csv_text = _csv_export(self.store, dataset_id)
        except DatasetError as exc:
            raise AskError(str(exc)) from exc
        messages = self._messages(meta, samples, question)
        last_error = ""
        for attempt in range(1, self.max_attempts + 1):
            try:
                raw = self.llm.complete(messages, max_tokens=900, temperature=0.0)
            except LLMError as exc:
                raise AskError(f"Code analysis model failed: {exc}") from exc
            code = extract_python_code(raw)
            if not code:
                last_error = "model returned an empty Python program"
            else:
                try:
                    run = self.sandbox.run(code, csv_text, timeout_s=getattr(self.settings, "sandbox_timeout_s", 10.0))
                except SandboxUnavailable as exc:
                    raise AskError(f"Code execution sandbox is unavailable: {exc}") from exc
                if run.get("ok") and isinstance(run.get("parsed"), dict):
                    try:
                        parsed = run["parsed"]
                        answer = str(parsed.get("answer", "")).strip()
                        if not answer:
                            raise ValueError("result JSON answer is missing")
                        columns, rows = self._normalize_table(parsed, self.settings.max_result_rows)
                        chart = normalize_chart(parsed.get("chart"), columns, rows, question)
                        raw_assumptions = parsed.get("assumptions", [])
                        assumptions = [str(item).strip() for item in raw_assumptions if str(item).strip()][:6] if isinstance(raw_assumptions, list) else []
                        return {
                            "answer": answer, "code": code,
                            "sandbox": {k: v for k, v in run.items() if k != "parsed"},
                            "assumptions": assumptions, "chart": chart,
                            "result": {"columns": columns, "rows": rows, "row_count": len(rows), "truncated": False,
                                       "execution_ms": run.get("duration_ms", 0.0)},
                            "attempts": attempt, "latency_ms": round((time.perf_counter() - started) * 1000, 1),
                        }
                    except ValueError as exc:
                        last_error = f"invalid result JSON: {exc}"
                else:
                    last_error = (run.get("stderr") or run.get("stdout") or "sandbox execution failed")[:800]
                    if run.get("timed_out"):
                        last_error = "program exceeded the sandbox time limit"
            if attempt < self.max_attempts:
                messages.extend([
                    {"role": "assistant", "content": raw},
                    {"role": "user", "content": f"The previous program failed: {last_error}. "
                                                "Return a corrected Python program only, following the JSON output contract."},
                ])
        raise AskError(f"The sandbox could not complete this analysis after {self.max_attempts} attempts: {last_error}")
