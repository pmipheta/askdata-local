"""Train the English Grounded Auto router on train, choose threshold only on dev."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "configs"


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_pipeline(c: float) -> Pipeline:
    features = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=5000, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1, max_features=7000, sublinear_tf=True)),
    ])
    return Pipeline([("features", features), ("clf", LogisticRegression(C=c, max_iter=5000, random_state=42))])


def choose_threshold(classes: list[str], probabilities, labels: list[str]) -> tuple[float, float, float]:
    best = None
    for threshold in [round(0.30 + i * 0.025, 3) for i in range(27)]:
        predictions = []
        for row in probabilities:
            index = int(row.argmax())
            top = classes[index]
            predictions.append("clarify" if top != "clarify" and row[index] < threshold else top)
        accuracy = accuracy_score(labels, predictions)
        macro = f1_score(labels, predictions, average="macro", zero_division=0)
        item = (accuracy, macro, -threshold, threshold)
        if best is None or item > best:
            best = item
    return best[3], best[0], best[1]


def main() -> int:
    train = load(ROOT / "evals" / "router_train.jsonl")
    dev = load(ROOT / "evals" / "router_dev.jsonl")
    train_x = [row["text"] for row in train]
    train_y = [row["label"] for row in train]
    dev_x = [row["text"] for row in dev]
    dev_y = [row["label"] for row in dev]
    best = None
    for c in [0.5, 1.0, 2.0, 4.0, 8.0]:
        pipeline = build_pipeline(c)
        pipeline.fit(train_x, train_y)
        probs = pipeline.predict_proba(dev_x)
        classes = list(pipeline.classes_)
        threshold, accuracy, macro = choose_threshold(classes, probs, dev_y)
        print(f"C={c} threshold={threshold} dev_acc={accuracy:.4f} dev_macro_f1={macro:.4f}", flush=True)
        candidate = (accuracy, macro, -threshold, c, threshold, pipeline)
        if best is None or candidate[:4] > best[:4]:
            best = candidate
    _, _, _, c, threshold, pipeline = best
    OUT.mkdir(parents=True, exist_ok=True)
    artifact_path = OUT / "router_v1.joblib"
    sql_guard_threshold = 0.30
    joblib.dump({"pipeline": pipeline, "classes": list(pipeline.classes_), "threshold": threshold, "sql_guard_threshold": sql_guard_threshold}, artifact_path)
    metadata = {
        "version": 1,
        "train_size": len(train),
        "dev_size": len(dev),
        "C": c,
        "threshold": threshold,
        "sql_guard_threshold": sql_guard_threshold,
        "dev_accuracy": best[0],
        "dev_macro_f1": best[1],
        "train_templates": sorted({row["template_family"] for row in train}),
        "dev_templates": sorted({row["template_family"] for row in dev}),
    }
    (OUT / "router_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print("saved", artifact_path, "threshold", threshold)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
