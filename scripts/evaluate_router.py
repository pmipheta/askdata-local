"""Evaluate Grounded Auto router on the unseen-template test split."""
from __future__ import annotations

import json
from pathlib import Path

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from askdata.router import FAMILIES, load_default_router

ROOT = Path(__file__).resolve().parents[1]


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    test = load(ROOT / "evals" / "router_test.jsonl")
    train = load(ROOT / "evals" / "router_train.jsonl")
    dev = load(ROOT / "evals" / "router_dev.jsonl")
    router = load_default_router()
    labels = [row["label"] for row in test]
    predictions = [router.predict(row["text"]).family for row in test]
    accuracy = accuracy_score(labels, predictions)
    macro = f1_score(labels, predictions, average="macro", zero_division=0)
    cm = confusion_matrix(labels, predictions, labels=list(FAMILIES))
    misroutes = [
        {"id": row["id"], "text": row["text"], "true": row["label"], "pred": pred}
        for row, pred in zip(test, predictions, strict=True)
        if row["label"] in {"docs", "code"} and pred == "sql"
    ]
    train_templates = {row["template_family"] for row in train}
    dev_templates = {row["template_family"] for row in dev}
    test_templates = {row["template_family"] for row in test}
    gates = {
        "accuracy>=0.90": accuracy >= 0.90,
        "macro_f1>=0.85": macro >= 0.85,
        "zero_high_risk_docs_code_to_sql": len(misroutes) == 0,
        "disjoint_train_dev_test_templates": not (train_templates & test_templates) and not (dev_templates & test_templates),
    }
    report = {
        "n": len(test),
        "threshold": router.threshold,
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro, 4),
        "confusion_matrix": {"labels": list(FAMILIES), "matrix": cm.tolist()},
        "classification_report": classification_report(labels, predictions, output_dict=True, zero_division=0),
        "high_risk_misroutes": misroutes,
        "template_overlap": {"train_test": sorted(train_templates & test_templates), "dev_test": sorted(dev_templates & test_templates)},
        "gates": gates,
        "passed": all(gates.values()),
        "decision": "router enabled" if all(gates.values()) else "router gate failed; do not enable automatic routing",
    }
    path = ROOT / "reports" / "router_metrics.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ["n", "threshold", "accuracy", "macro_f1", "gates", "passed", "decision"]}, indent=2))
    print("confusion labels/matrix", list(FAMILIES), cm.tolist())
    if misroutes:
        print("HIGH-RISK MISROUTES", json.dumps(misroutes, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
