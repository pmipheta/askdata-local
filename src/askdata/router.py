"""Grounded Auto task router for AskData Local (TF-IDF + logistic regression)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROUTER_PATH = PROJECT_ROOT / "configs" / "router_v1.joblib"
FAMILIES = ("sql", "docs", "code", "clarify")


class RouterArtifactError(RuntimeError):
    """The router artifact is missing or invalid."""


@dataclass(frozen=True)
class RouteDecision:
    family: str
    confidence: float
    probabilities: dict[str, float]
    threshold: float = 0.0
    abstained: bool = False


class TaskRouter:
    """Small local classifier that chooses the least capable useful tool."""

    def __init__(self, pipeline: Any, classes: list[str], threshold: float = 0.0, sql_guard_threshold: float = 0.30):
        if not classes:
            raise RouterArtifactError("Router classes are missing.")
        self.pipeline = pipeline
        self.classes = [str(item) for item in classes]
        self.threshold = float(threshold)
        self.sql_guard_threshold = float(sql_guard_threshold)

    @classmethod
    def load(cls, path: str | Path = DEFAULT_ROUTER_PATH) -> TaskRouter:
        path = Path(path)
        if not path.exists():
            raise RouterArtifactError(f"Router artifact not found: {path}")
        try:
            artifact = joblib.load(path)
        except Exception as exc:
            raise RouterArtifactError(f"Could not load router artifact: {exc}") from exc
        return cls(artifact["pipeline"], artifact["classes"], artifact.get("threshold", 0.0), artifact.get("sql_guard_threshold", 0.30))

    def predict(self, question: str) -> RouteDecision:
        text = (question or "").strip()
        if not text:
            raise ValueError("Question is required for routing.")
        raw = self.pipeline.predict_proba([text])[0]
        probabilities = {label: float(raw[index]) for index, label in enumerate(self.classes)}
        top = max(probabilities, key=probabilities.get)
        confidence = float(probabilities[top])
        low_confidence = top != "clarify" and confidence < self.threshold
        # Safety guard tuned on dev: if SQL narrowly wins while a docs/code signal is
        # still strong, abstain instead of answering a non-SQL request with SQL.
        sql_boundary = top == "sql" and max(probabilities.get("docs", 0.0), probabilities.get("code", 0.0)) >= self.sql_guard_threshold
        abstained = low_confidence or sql_boundary
        family = "clarify" if abstained else top
        return RouteDecision(
            family=family,
            confidence=confidence,
            probabilities=probabilities,
            threshold=self.threshold,
            abstained=abstained,
        )

    def metadata(self) -> dict[str, Any]:
        return {"classes": self.classes, "threshold": self.threshold, "sql_guard_threshold": self.sql_guard_threshold}


def load_default_router(path: str | Path | None = None) -> TaskRouter:
    return TaskRouter.load(path or DEFAULT_ROUTER_PATH)
