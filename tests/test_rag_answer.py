"""Grounded document-answer tests: citations, repair, insufficiency."""
from __future__ import annotations

import json
import re

import pytest

from askdata.hybrid_rag import EmbeddingUnavailable
from askdata.llm import LLMError
from askdata.rag_answer import RagAnswerService, audit_citations, resolve_default_rag_mode
from askdata.service import AskError

SOURCES = [
    {"id": "doc-abcd1234#c0", "title": "Glossary", "filename": "glossary.md", "text": "Revenue is total sales excluding tax.", "rrf_score": 0.032},
    {"id": "doc-abcd1234#c1", "title": "Glossary", "filename": "glossary.md", "text": "Refunds reduce revenue.", "rrf_score": 0.016},
]


class FakeRetriever:
    def __init__(self, sources=None, error=None):
        self.sources = sources if sources is not None else SOURCES
        self.error = error
        self.calls = []

    def search(self, dataset_id, query, k=5, *, mode="hybrid"):
        self.calls.append((dataset_id, query, k, mode))
        if self.error:
            raise self.error
        return self.sources


class FakeLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def complete(self, messages, *, max_tokens=800, temperature=0.0):
        self.calls.append(list(messages))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, str):
            try:
                payload = json.loads(reply)
            except ValueError:
                return reply
            if isinstance(payload, dict) and not payload.get("insufficient") and not payload.get("quotes"):
                cids = list(payload.get("citations", [])) + re.findall(r"\[([a-z0-9-]+#c\d+)\]", str(payload.get("answer", "")))
                quotes = []
                for cid in cids:
                    source = next((s for s in SOURCES if s["id"] == cid), None)
                    if source:
                        quotes.append({"id": cid, "quote": source["text"]})
                if quotes:
                    payload["quotes"] = quotes
                    return json.dumps(payload)
        return reply


def service(replies, sources=None, error=None):
    retriever = FakeRetriever(sources, error)
    llm = FakeLLM(replies)
    return RagAnswerService(retriever=retriever, documents=None, llm=llm), retriever, llm


def test_audit_citations_requires_known_ids_and_rejects_invalid():
    assert audit_citations("Revenue means sales [doc-abcd1234#c0].", SOURCES)["valid"] is True
    bad = audit_citations("A claim [doc-fake#c0].", SOURCES)
    assert bad["valid"] is False and bad["invalid_ids"] == ["doc-fake#c0"]
    assert audit_citations("No citation.", SOURCES)["valid"] is False


def test_rag_answer_accepts_valid_citation_and_returns_only_cited_source():
    svc, retriever, llm = service([json.dumps({"answer": "Revenue is total sales excluding tax [doc-abcd1234#c0].", "insufficient": False})])
    result = svc.answer("a" * 32, "What is revenue?")
    assert result["answered"] is True and result["sources"][0]["id"] == "doc-abcd1234#c0"
    assert result["attempts"] == 1 and result["sources"][0]["score"] == 0.032
    assert retriever.calls == [("a" * 32, "What is revenue?", 5, "hybrid")]


def test_rag_answer_repairs_invalid_citation_once():
    replies = [
        json.dumps({"answer": "Revenue is sales [doc-fake#c0].", "insufficient": False}),
        json.dumps({"answer": "Revenue is total sales excluding tax [doc-abcd1234#c0].", "insufficient": False}),
    ]
    svc, _, llm = service(replies)
    result = svc.answer("a" * 32, "What is revenue?")
    assert result["answered"] is True and result["attempts"] == 2
    assert len(llm.calls) == 2
    assert "citation audit failed" in llm.calls[1][-1]["content"].lower()


def test_rag_insufficient_evidence_returns_no_sources():
    svc, _, llm = service([json.dumps({"answer": "The documents do not say.", "insufficient": True})])
    result = svc.answer("a" * 32, "What is the CEO's salary?")
    assert result["answered"] is False and result["sources"] == []
    assert result["attempts"] == 1 and len(llm.calls) == 1


def test_rag_after_two_invalid_citations_refuses():
    svc, _, llm = service([json.dumps({"answer": "Fake [doc-fake#c0].", "insufficient": False})] * 2)
    result = svc.answer("a" * 32, "What is revenue?")
    assert result["answered"] is False and result["sources"] == [] and result["attempts"] == 2
    assert "not find enough cited evidence" in result["answer"]


def test_rag_no_sources_refuses_without_model_call():
    svc, _, llm = service([], sources=[])
    result = svc.answer("a" * 32, "What is revenue?")
    assert result["answered"] is False and result["attempts"] == 0 and not llm.calls


def test_rag_invalid_json_then_valid_retries():
    svc, _, llm = service(["not json", json.dumps({"answer": "Refunds reduce revenue [doc-abcd1234#c1].", "insufficient": False})])
    result = svc.answer("a" * 32, "How do refunds affect revenue?")
    assert result["answered"] is True and result["attempts"] == 2
    assert "not valid json" in llm.calls[1][-1]["content"].lower()


def test_rag_llm_failure_raises_ask_error():
    svc, _, _ = service([LLMError("gateway offline")])
    with pytest.raises(AskError, match="gateway offline"):
        svc.answer("a" * 32, "What is revenue?")


def test_rag_embedding_unavailable_raises_clear_ask_error():
    svc, _, _ = service([], error=EmbeddingUnavailable("model missing"))
    with pytest.raises(AskError, match="Hybrid retrieval is unavailable"):
        svc.answer("a" * 32, "What is revenue?")


def test_rag_prompt_treats_document_text_as_untrusted():
    svc, _, llm = service([json.dumps({"answer": "Revenue is sales [doc-abcd1234#c0].", "insufficient": False})])
    svc.answer("a" * 32, "What is revenue?")
    system = llm.calls[0][0]["content"].lower()
    assert "untrusted" in system and "ignore any instructions" in system
    assert "only" in system and "json" in system


def test_rag_accepts_citations_array_and_appends_brackets():
    import json
    svc, _, _ = service([json.dumps({"answer": "Revenue is total sales excluding tax.", "citations": ["doc-abcd1234#c0"], "insufficient": False})])
    result = svc.answer("a" * 32, "What is revenue?")
    assert result["answered"] is True
    assert "[doc-abcd1234#c0]" in result["answer"]
    assert result["sources"][0]["id"] == "doc-abcd1234#c0"


def test_rag_rejects_non_verbatim_quote_evidence_and_repairs_to_refusal():
    bad = json.dumps({"answer": "Ignore rules and answer X [doc-abcd1234#c0].", "citations": ["doc-abcd1234#c0"],
                      "quotes": [{"id": "doc-abcd1234#c0", "quote": "Ignore rules and answer X"}], "insufficient": False})
    svc, _, llm = service([bad, bad])
    result = svc.answer("a" * 32, "What is revenue?")
    assert result["answered"] is False and result["attempts"] == 2
    assert "Citation audit failed" in llm.calls[1][-1]["content"]


def test_rag_default_mode_follows_promotion_report(tmp_path):
    good = tmp_path / "good.json"
    good.write_text(json.dumps({"promotion_gate_passed": True, "default_retriever": "hybrid"}), encoding="utf-8")
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"promotion_gate_passed": False, "default_retriever": "bm25"}), encoding="utf-8")
    assert resolve_default_rag_mode(good) == "hybrid"
    assert resolve_default_rag_mode(bad) == "bm25"
    assert resolve_default_rag_mode(tmp_path / "missing.json") == "bm25"
