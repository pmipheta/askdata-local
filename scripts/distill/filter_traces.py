"""Build the verified training split and report teacher trace quality."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TRACES = ROOT / "evals" / "distill" / "teacher_traces.jsonl"
OUT = ROOT / "evals" / "distill" / "train_verified.jsonl"
REPORT = ROOT / "reports" / "distill_trace_report.json"


def main() -> int:
    rows = [json.loads(line) for line in TRACES.read_text(encoding="utf-8").splitlines() if line.strip()]
    train = [r for r in rows if r["split"] == "train" and r["verified"] and r.get("target_json")]
    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train) + "\n", encoding="utf-8")
    by_split = {}
    for split in ("train", "dev", "test"):
        subset = [r for r in rows if r["split"] == split]
        by_split[split] = {"n": len(subset), "verified": sum(bool(r["verified"]) for r in subset),
                           "errors": sum(bool(r.get("error")) for r in subset)}
    train_templates = {r["template_family"] for r in rows if r["split"] == "train"}
    test_templates = {r["template_family"] for r in rows if r["split"] == "test"}
    report = {"teacher_rows": len(rows), "verified_train_rows": len(train), "by_split": by_split,
              "train_test_template_overlap": sorted(train_templates & test_templates),
              "by_domain": dict(Counter(r["domain"] for r in train))}
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if train and not report["train_test_template_overlap"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
