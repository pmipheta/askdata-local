"""Generate teacher 14B JSON SQL-plan traces and verify them against gold SQL."""
from __future__ import annotations

import argparse
import json
import statistics
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

from askdata.config import Settings
from askdata.evaluation import results_equal
from askdata.llm import GatewayLLMClient, extract_json_object
from askdata.service import _plan_messages, normalize_chart
from askdata.sql_guard import execute_readonly
from askdata.store import DatasetStore

ROOT = Path(__file__).resolve().parents[2]
QS = ROOT / "evals" / "distill" / "questions.jsonl"
OUT = ROOT / "evals" / "distill" / "teacher_traces.jsonl"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    questions = [json.loads(line) for line in QS.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit:
        questions = questions[: args.limit]
    artifacts = ROOT / "artifacts"
    with tempfile.TemporaryDirectory(prefix="distill_teacher_", dir=artifacts) as tmp:
        settings = replace(Settings.from_env(), data_dir=Path(tmp) / "datasets")
        store = DatasetStore(settings)
        meta = {}
        samples = {}
        db_paths = {}
        for domain in ("retail_sales", "support_tickets", "subscriptions", "inventory"):
            csv_path = ROOT / "evals" / "distill" / "domains" / f"{domain}.csv"
            ds = store.create_from_csv_bytes(csv_path.name, csv_path.read_bytes())
            meta[domain] = store.load_metadata(ds["id"])
            samples[domain] = store.sample_rows(ds["id"], 4)
            db_paths[domain] = store.db_path(ds["id"])
        client = GatewayLLMClient(settings.gateway_base_url, settings.model, settings.llm_timeout_s)

        def one(item):
            import time as _time

            try:
                messages = _plan_messages(meta[item["domain"]], samples[item["domain"]], [], item["question"])
                started = _time.perf_counter()
                raw = client.complete(messages, max_tokens=450, temperature=0.0)
                latency = round((_time.perf_counter() - started) * 1000, 1)
                plan = extract_json_object(raw)
                sql = str(plan.get("sql", "")).strip()
                actual = execute_readonly(db_paths[item["domain"]], sql, max_rows=500)
                expected = execute_readonly(db_paths[item["domain"]], item["gold_sql"], max_rows=500)
                correct = results_equal(expected, actual, ordered=False)
                assumptions = plan.get("assumptions", [])
                assumptions = [str(x) for x in assumptions if str(x).strip()][:6] if isinstance(assumptions, list) else []
                chart = normalize_chart(plan.get("chart"), actual["columns"], actual["rows"], item["question"])
                target = {"sql": sql, "chart": chart, "assumptions": assumptions}
                return {**item, "target": target, "target_json": json.dumps(target, ensure_ascii=False),
                        "verified": bool(correct), "execution_correct": bool(correct), "error": None,
                        "teacher_latency_ms": latency}
            except Exception as exc:  # noqa: BLE001
                return {**item, "target": None, "target_json": None, "verified": False, "execution_correct": False,
                        "error": f"{type(exc).__name__}: {exc}",
                        "teacher_latency_ms": 0.0}

        rows = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for index, row in enumerate(pool.map(one, questions), start=1):
                rows.append(row)
                print(f"[trace] {index}/{len(questions)} {row['id']} verified={row['verified']} error={row['error']}", flush=True)
        OUT.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")
        for split in ("train", "dev", "test"):
            part = [r for r in rows if r["split"] == split]
            print(split, "n", len(part), "verified", sum(r["verified"] for r in part),
                  "avg_ms", round(statistics.mean(r["teacher_latency_ms"] for r in part), 1) if part else 0)
        print("saved", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
