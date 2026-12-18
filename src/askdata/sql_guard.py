"""SQL validation and restricted read-only execution.

The model output is treated as untrusted. We parse the query with sqlglot,
allow only a single SELECT/UNION, then execute it with a SQLite read-only
connection and an authorizer that allows reads only from the uploaded table.
"""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlglot import exp, parse
from sqlglot.errors import ParseError

DENIED_FUNCTIONS = {
    "load_extension",
    "readfile",
    "writefile",
    "edit",
    "fts3_tokenizer",
    "read_csv",
    "read_parquet",
    "read_json",
    "read_json_auto",
    "read_text",
    "glob",
    "sqlite_compileoption_get",
    "sqlite_compileoption_used",
    "ReadCSV",
    "ReadParquet",
    "ReadJSON",
    "ReadJSONAuto",
    "ReadText",
    "Glob",
}
DENIED_NODE_NAMES = {
    "Insert",
    "Update",
    "Delete",
    "Drop",
    "Create",
    "Alter",
    "Merge",
    "Command",
    "Pragma",
    "Transaction",
    "Commit",
    "Rollback",
    "Set",
    "Use",
    "Grant",
    "Revoke",
    "Truncate",
}
DENIED_SQL_WORDS = ("attach", "detach", "pragma", "vacuum", "reindex", "load_extension", "writefile", "readfile")


@dataclass(frozen=True)
class SQLValidation:
    sql: str
    error: str | None = None

    @property
    def valid(self) -> bool:
        return self.error is None


class SQLValidationError(ValueError):
    """The generated SQL is not an allowed read-only query."""


class SQLExecutionError(RuntimeError):
    """The SQL failed to execute."""


def validate_sql(sql: str) -> SQLValidation:
    statement = (sql or "").strip().rstrip(";").strip()
    if not statement:
        return SQLValidation("", "SQL is empty.")
    if "\x00" in statement:
        return SQLValidation(statement, "SQL contains a NUL byte.")
    lowered = statement.lower()
    for word in DENIED_SQL_WORDS:
        if word in lowered:
            return SQLValidation(statement, f"Forbidden SQL keyword: {word}.")
    try:
        statements = parse(statement, read="sqlite")
    except ParseError as exc:
        return SQLValidation(statement, f"Could not parse SQL: {exc}")
    if len(statements) != 1:
        return SQLValidation(statement, "Exactly one SQL statement is allowed.")
    root = statements[0]
    if not isinstance(root, (exp.Select, exp.Union)):
        return SQLValidation(statement, "Only SELECT (or WITH ... SELECT) queries are allowed.")
    for node in root.walk():
        if type(node).__name__ in DENIED_NODE_NAMES:
            return SQLValidation(statement, f"Query contains a forbidden operation: {type(node).__name__}.")
    for node in root.walk():
        if isinstance(node, (exp.Anonymous, exp.Func)) or hasattr(node, "name"):
            name = str(getattr(node, "name", "") or "").lower()
            if name in DENIED_FUNCTIONS:
                return SQLValidation(statement, f"Forbidden SQL function: {name}.")
        if isinstance(node, exp.Anonymous):
            name = str(node.name or "").lower()
            if name in DENIED_FUNCTIONS or name.startswith(("pragma_", "read_", "write_", "sqlite_")):
                return SQLValidation(statement, f"Forbidden SQL function: {name}.")
        if type(node).__name__ in {"ReadCSV", "ReadParquet", "ReadJSON", "ReadJSONAuto", "ReadText", "Glob"}:
            return SQLValidation(statement, f"Forbidden SQL table function: {type(node).__name__}.")
    return SQLValidation(statement)


def _authorizer(action: int, arg1: Any, arg2: Any, dbname: Any, source: Any) -> int:
    if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_RECURSIVE):
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_READ:
        # SQLite passes dbname=None for COUNT(*) on the single uploaded table.
        if arg1 == "data" and dbname in {None, "main", "temp"}:
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_FUNCTION:
        function_name = str(arg2 or "").lower()
        if function_name in DENIED_FUNCTIONS:
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def _json_value(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.hex()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def execute_readonly(
    db_path: str | Path,
    sql: str,
    *,
    timeout_ms: int = 2000,
    max_rows: int = 200,
    allowed_table: str = "data",
) -> dict[str, Any]:
    validation = validate_sql(sql)
    if not validation.valid:
        raise SQLValidationError(validation.error or "Invalid SQL.")
    started = time.perf_counter()
    uri = f"file:{Path(db_path).as_posix()}?mode=ro"
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
        conn.execute("PRAGMA query_only = ON")
        conn.set_authorizer(_authorizer)
        deadline = time.monotonic() + timeout_ms / 1000

        def progress() -> int:
            return 1 if time.monotonic() > deadline else 0

        conn.set_progress_handler(progress, 5000)
        cursor = conn.execute(validation.sql)
        columns = [item[0] for item in cursor.description or []]
        fetched = cursor.fetchmany(max_rows + 1)
        truncated = len(fetched) > max_rows
        rows = [[_json_value(value) for value in row] for row in fetched[:max_rows]]
        return {
            "columns": columns,
            "rows": rows,
            "row_count": len(rows),
            "truncated": truncated,
            "execution_ms": round((time.perf_counter() - started) * 1000, 1),
        }
    except sqlite3.Error as exc:
        message = str(exc)
        if "interrupted" in message.lower():
            message = f"Query exceeded the {timeout_ms} ms time limit."
        raise SQLExecutionError(message) from exc
    finally:
        if conn is not None:
            conn.close()
