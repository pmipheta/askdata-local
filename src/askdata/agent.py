"""Grounded Auto orchestrator for AskData Local."""
from __future__ import annotations

import time
import uuid
from typing import Any, Protocol

from .router import TaskRouter, load_default_router
from .service import AskError, AskService
from .store import DatasetError


class DocsHandler(Protocol):
    def has_documents(self, dataset_id: str) -> bool: ...
    def answer(self, dataset_id: str, question: str) -> dict[str, Any]: ...


class CodeHandler(Protocol):
    def available(self) -> bool: ...
    def answer(self, dataset_id: str, question: str) -> dict[str, Any]: ...


def _empty_result() -> dict[str, Any]:
    return {"columns": [], "rows": [], "row_count": 0, "truncated": False, "execution_ms": 0.0}


class AgentService:
    def __init__(self, sql_service: AskService, router: TaskRouter | None = None, *, docs: DocsHandler | None = None,
                 code: CodeHandler | None = None, settings: Any | None = None):
        self.sql_service = sql_service
        self.router = router or load_default_router()
        self.docs = docs
        self.code = code
        self.settings = settings or sql_service.settings

    def _base(self, dataset_id: str, question: str, conversation_id: str | None) -> dict[str, Any]:
        return {
            "conversation_id": conversation_id or uuid.uuid4().hex,
            "dataset_id": dataset_id,
            "question": question,
            "answer": "",
            "sql": None,
            "assumptions": [],
            "chart": {"type": "table", "x": None, "y": None, "title": ""},
            "result": _empty_result(),
            "sources": [],
            "code": None,
            "sandbox": None,
            "attempts": 0,
            "latency_ms": 0.0,
        }

    @staticmethod
    def _clarify_message(proposed: str, unavailable: str | None) -> tuple[str, str]:
        if unavailable == "docs":
            return (
                "This looks like a documentation question, but no supporting documents are indexed for this dataset. "
                "Upload a .md or .txt document first, or ask a question about the CSV table.",
                "Docs route unavailable: no documents indexed.",
            )
        if unavailable == "code":
            return (
                "This question needs custom Python analysis, but the code execution sandbox is unavailable. "
                "Start Docker and try again, or ask a SQL question about the uploaded table.",
                "Code route unavailable: sandbox is not healthy.",
            )
        return (
            "I need a more specific data question. Tell me the metric and how to group or filter it — "
            "for example, 'What was total revenue by region?'",
            f"Clarify: low-confidence or underspecified question (top signal: {proposed}).",
        )

    def ask(self, dataset_id: str, question: str, conversation_id: str | None = None) -> dict[str, Any]:
        question = (question or "").strip()
        if not question:
            raise AskError("Please enter a question.")
        max_chars = getattr(self.settings, "max_question_chars", 2000)
        if len(question) > max_chars:
            raise AskError(f"Question is too long (maximum {max_chars} characters).")
        try:
            self.sql_service.store.load_metadata(dataset_id)
        except DatasetError:
            raise
        started = time.perf_counter()
        active_conversation = False
        if conversation_id:
            conversations = getattr(self.sql_service, "conversations", None)
            if conversations is not None:
                try:
                    active_conversation = bool(conversations.get(conversation_id))
                except Exception:
                    active_conversation = False
        if active_conversation:
            decision = None
            family = "sql"
            proposed = "sql"
            confidence = 1.0
        else:
            decision = self.router.predict(question)
            proposed = decision.family
            confidence = round(float(decision.confidence), 4)
            family = decision.family
        base = self._base(dataset_id, question, conversation_id)

        unavailable: str | None = None
        if family == "docs":
            available = self.docs is not None and self.docs.has_documents(dataset_id)
            if not available:
                unavailable = "docs"
                family = "clarify"
        elif family == "code":
            available = self.code is not None and self.code.available()
            if not available:
                unavailable = "code"
                family = "clarify"

        if family == "clarify":
            if unavailable:
                answer, note = self._clarify_message(proposed, unavailable)
            else:
                answer, note = self._clarify_message(proposed, None)
            result = dict(base, answer=answer, route="clarify", route_confidence=confidence,
                          route_notes=note, latency_ms=round((time.perf_counter() - started) * 1000, 1))
            return result

        if family == "sql":
            result = dict(self.sql_service.ask(dataset_id, question, conversation_id))
            result.update(route="sql", route_confidence=confidence, route_notes="Grounded Auto: sql route." + (" Continuing SQL conversation." if active_conversation else ""),
                          sources=[], code=None, sandbox=None)
            return result

        if family == "docs":
            if self.docs is None or not self.docs.has_documents(dataset_id):
                answer, note = self._clarify_message(proposed, "docs")
                return dict(base, answer=answer, route="clarify", route_confidence=confidence, route_notes=note)
            payload = self.docs.answer(dataset_id, question)
            result = {**base, **payload}
            result.update(route="docs", route_confidence=confidence,
                          route_notes="Grounded Auto: docs route (hybrid retrieval + citation audit).")
            return result

        if family == "code":
            if self.code is None or not self.code.available():
                answer, note = self._clarify_message(proposed, "code")
                return dict(base, answer=answer, route="clarify", route_confidence=confidence, route_notes=note)
            payload = self.code.answer(dataset_id, question)
            result = {**base, **payload}
            result.update(route="code", route_confidence=confidence,
                          route_notes="Grounded Auto: code route (isolated Python sandbox).")
            return result

        return dict(base, route="clarify", route_confidence=confidence,
                    answer="I need a more specific question about the dataset.", route_notes="Unknown route.")
