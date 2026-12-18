"""Run the safe AskData Local pipeline against a JSONL question set and gold SQL."""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from askdata.config import Settings  # noqa: E402
from askdata.evaluation import results_equal  # noqa: E402
from askdata.llm import GatewayLLMClient  # noqa: E402
from askdata.service import AskError, AskService, ConversationStore  # noqa: E402
from askdata.sql_guard import execute_readonly  # noqa: E402
from askdata.store import SAMPLE_CSV_PATH, DatasetStore  # noqa: E402


def load_items(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", default=str(ROOT / "evals" / "questions.jsonl"))
    parser.add_argument("--output", default=str(ROOT / "reports" / "eval_results.jsonl"))
    parser.add_argument("--summary", default=str(ROOT / "reports" / "eval_summary.json"))
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    settings = Settings.from_env()
    store = DatasetStore(settings)
    dataset = store.create_sample(SAMPLE_CSV_PATH)
    db_path = store.db_path(dataset["id"])
    llm = GatewayLLMClient(settings.gateway_base_url, settings.model, settings.llm_timeout_s, bypass_cache=True)
    service = AskService(store, llm, settings, ConversationStore())
    items = load_items(Path(args.questions))
    if args.limit > 0:
        items = items[: args.limit]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("", encoding="utf-8")
    records: list[dict[str, Any]] = []
    started = time.perf_counter()
    for index, item in enumerate(items, start=1):
        expected_rows: list[Any] = []
        try:
            expected = execute_readonly(db_path, item["expected_sql"], timeout_ms=settings.query_timeout_ms, max_rows=500)
            expected_rows = expected["rows"]
            result = service.ask(dataset["id"], item["question"])
            correct = results_equal(expected, result["result"], ordered=bool(item.get("ordered", False)))
            record = {
                "id": item["id"], "question": item["question"], "correct": correct,
                "expected_rows": expected_rows, "actual_rows": result["result"]["rows"],
                "sql": result["sql"], "answer": result["answer"], "chart": result["chart"],
                "assumptions": result["assumptions"], "attempts": result["attempts"],
                "latency_ms": result["latency_ms"], "error": None,
            }
        except AskError as exc:
            record = {
                "id": item["id"], "question": item["question"], "correct": False,
                "expected_rows": expected_rows, "actual_rows": [],
                "sql": None, "answer": None, "chart": None, "assumptions": [], "attempts": 0,
                "latency_ms": 0.0, "error": str(exc),
            }
        records.append(record)
        with output.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"[askdata-eval] {index}/{len(items)} {item['id']} correct={record['correct']} attempts={record['attempts']} latency={record['latency_ms']}ms", flush=True)
    n = len(records)
    measured_latencies = [r["latency_ms"] for r in records if r["latency_ms"]]
    summary = {
        "dataset": "sample_data/retail_sales.csv", "questions": n,
        "correct": sum(1 for r in records if r["correct"]),
        "execution_accuracy": (sum(1 for r in records if r["correct"]) / n) if n else 0.0,
        "answered": sum(1 for r in records if r["error"] is None),
        "errors": sum(1 for r in records if r["error"] is not None),
        "avg_latency_ms": statistics.mean(measured_latencies) if measured_latencies else 0,
        "median_latency_ms": statistics.median(measured_latencies) if measured_latencies else 0,
        "wall_seconds": round(time.perf_counter() - started, 1),
        "model": settings.model, "gateway": settings.gateway_base_url,
        "grading": "compare executed result rows to gold SQL rows (column aliases ignored; numeric tolerance 0.02)",
    }
    Path(args.summary).parent.mkdir(parents=True, exist_ok=True)
    Path(args.summary).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
