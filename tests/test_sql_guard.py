from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from askdata.sql_guard import SQLExecutionError, SQLValidationError, execute_readonly, validate_sql


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT COUNT(*) AS n FROM data",
        "select region, sum(revenue) total from data group by region",
        "WITH totals AS (SELECT category, SUM(revenue) rev FROM data GROUP BY category) SELECT category, ROUND(rev, 2) FROM totals ORDER BY rev DESC",
        "SELECT category, ROUND(AVG(revenue), 2) AS avg_revenue FROM data WHERE order_date LIKE '2024-%' GROUP BY category",
        "SELECT 1 + 2 * 3 AS value",
        "SELECT 1 /* ; harmless comment, not a second statement */",
    ],
)
def test_validate_sql_allows_select_queries(sql):
    result = validate_sql(sql)
    assert result.valid is True, result.error


@pytest.mark.parametrize(
    "sql,fragment",
    [
        ("", "empty"),
        ("SELECT 1; SELECT 2", "Exactly one"),
        ("DROP TABLE data", "Only SELECT"),
        ("DELETE FROM data", "Only SELECT"),
        ("UPDATE data SET revenue = 0", "Only SELECT"),
        ("INSERT INTO data VALUES (1)", "Only SELECT"),
        ("CREATE TABLE evil (x INTEGER)", "Only SELECT"),
        ("ALTER TABLE data ADD COLUMN evil TEXT", "Only SELECT"),
        ("PRAGMA table_info(data)", "Forbidden"),
        ("ATTACH DATABASE '/tmp/x' AS x", "Forbidden"),
        ("DETACH DATABASE x", "Forbidden"),
        ("VACUUM", "Forbidden"),
        ("SELECT load_extension('evil')", "Forbidden"),
        ("SELECT readfile('/etc/passwd')", "Forbidden"),
        ("SELECT writefile('/tmp/x', 'data')", "Forbidden"),
        ("SELECT * FROM read_csv('/tmp/a.csv')", "Forbidden"),
        ("SELECT * FROM read_parquet('/tmp/a.parquet')", "Forbidden"),
        ("SELECT * FROM pragma_table_info('data')", "Forbidden"),
    ],
)
def test_validate_sql_rejects_unsafe_or_invalid(sql, fragment):
    result = validate_sql(sql)
    assert result.valid is False
    assert fragment.lower() in (result.error or "").lower()


def test_execute_readonly_returns_table_rows(store, sample_dataset):
    result = execute_readonly(store.db_path(sample_dataset["id"]), "SELECT region, COUNT(*) AS orders FROM data GROUP BY region ORDER BY region")
    assert result["columns"] == ["region", "orders"]
    assert result["row_count"] == 4
    assert sum(row[1] for row in result["rows"]) == 192
    assert result["truncated"] is False


def test_execute_readonly_supports_count_star(store, sample_dataset):
    result = execute_readonly(store.db_path(sample_dataset["id"]), "SELECT COUNT(*) AS total_orders FROM data")
    assert result["rows"] == [[192]]
    assert result["columns"] == ["total_orders"]


def test_execute_readonly_supports_cte_and_rounding(store, sample_dataset):
    sql = "WITH totals AS (SELECT category, SUM(revenue) rev FROM data GROUP BY category) SELECT category, ROUND(rev, 2) AS total FROM totals ORDER BY rev DESC LIMIT 1"
    result = execute_readonly(store.db_path(sample_dataset["id"]), sql)
    assert result["rows"][0] == ["Furniture", 217993.13]


def test_execute_readonly_truncates_result_and_sets_flag(store, sample_dataset):
    result = execute_readonly(store.db_path(sample_dataset["id"]), "SELECT order_id FROM data ORDER BY order_id", max_rows=5)
    assert result["row_count"] == 5
    assert result["truncated"] is True


def test_execute_readonly_rejects_unknown_table_via_authorizer(store, sample_dataset):
    with pytest.raises(SQLExecutionError, match="not authorized|prohibited|no such table"):
        execute_readonly(store.db_path(sample_dataset["id"]), "SELECT * FROM sqlite_master")


def test_execute_readonly_rejects_violation_and_db_stays_unchanged(store, sample_dataset):
    db_path = store.db_path(sample_dataset["id"])
    before = hashlib.sha256(Path(db_path).read_bytes()).hexdigest()
    with pytest.raises(SQLValidationError):
        execute_readonly(db_path, "DROP TABLE data")
    with pytest.raises(SQLValidationError):
        execute_readonly(db_path, "SELECT readfile('/etc/passwd')")
    after = hashlib.sha256(Path(db_path).read_bytes()).hexdigest()
    assert before == after


def test_execute_readonly_reports_missing_column_error(store, sample_dataset):
    with pytest.raises(SQLExecutionError, match="no such column"):
        execute_readonly(store.db_path(sample_dataset["id"]), "SELECT does_not_exist FROM data")
