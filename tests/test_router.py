"""Grounded Auto router artifact, abstention and leakage tests."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from askdata.router import FAMILIES, RouterArtifactError, TaskRouter, load_default_router

ROOT = Path(__file__).resolve().parents[1]


class FakePipeline:
    def __init__(self, probabilities):
        self.probabilities = probabilities

    def predict_proba(self, texts):
        return [self.probabilities]


def test_router_predicts_four_clear_examples():
    router = load_default_router()
    cases = {
        "What is the total revenue by region?": "sql",
        "According to the glossary, what does net revenue mean?": "docs",
        "Use pandas to calculate the correlation between revenue and units.": "code",
        "What do you think about this dataset?": "clarify",
    }
    for question, expected in cases.items():
        decision = router.predict(question)
        assert decision.family == expected, (question, decision)
        assert set(decision.probabilities) == set(FAMILIES)
        assert sum(decision.probabilities.values()) == pytest.approx(1.0)
        assert 0 <= decision.confidence <= 1


def test_low_confidence_abstains_to_clarify():
    router = TaskRouter(FakePipeline([0.45, 0.25, 0.20, 0.10]), ["sql", "docs", "code", "clarify"], threshold=0.60)
    decision = router.predict("Something ambiguous")
    assert decision.family == "clarify"
    assert decision.abstained is True
    assert decision.confidence == pytest.approx(0.45)


def test_confident_sql_is_not_abstained():
    router = TaskRouter(FakePipeline([0.80, 0.08, 0.07, 0.05]), ["sql", "docs", "code", "clarify"], threshold=0.60)
    decision = router.predict("What is revenue by region?")
    assert decision.family == "sql" and decision.abstained is False


def test_sql_boundary_guard_abstains_when_docs_signal_is_close():
    router = TaskRouter(FakePipeline([0.52, 0.36, 0.04, 0.08]), ["sql", "docs", "code", "clarify"], threshold=0.3, sql_guard_threshold=0.30)
    decision = router.predict("What is meant by net revenue?")
    assert decision.family == "clarify" and decision.abstained is True


def test_router_metadata_matches_artifact():
    router = load_default_router()
    metadata = json.loads((ROOT / "configs" / "router_metadata.json").read_text(encoding="utf-8"))
    assert set(router.classes) == set(FAMILIES)
    assert router.threshold == metadata["threshold"]
    assert router.sql_guard_threshold == metadata["sql_guard_threshold"]
    assert metadata["train_size"] == 128 and metadata["dev_size"] == 64


def test_split_templates_and_questions_are_disjoint():
    splits = {}
    for split in ("train", "dev", "test"):
        splits[split] = [json.loads(line) for line in (ROOT / "evals" / f"router_{split}.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [len(splits[s]) for s in ("train", "dev", "test")] == [128, 64, 64]
    templates = {s: {row["template_family"] for row in rows} for s, rows in splits.items()}
    texts = {s: {row["text"] for row in rows} for s, rows in splits.items()}
    for left, right in [("train", "dev"), ("train", "test"), ("dev", "test")]:
        assert templates[left].isdisjoint(templates[right])
        assert texts[left].isdisjoint(texts[right])


def test_heldout_router_gate_passed_and_zero_high_risk_misroutes():
    report = json.loads((ROOT / "reports" / "router_metrics.json").read_text(encoding="utf-8"))
    assert report["passed"] is True
    assert report["accuracy"] >= 0.90 and report["macro_f1"] >= 0.85
    assert report["high_risk_misroutes"] == []
    assert report["template_overlap"] == {"train_test": [], "dev_test": []}


def test_missing_artifact_raises_router_error(tmp_path):
    with pytest.raises(RouterArtifactError):
        TaskRouter.load(tmp_path / "missing.joblib")


def test_empty_question_rejected_by_router():
    with pytest.raises(ValueError):
        load_default_router().predict("   ")
