"""Hybrid retrieval: chunking, BM25, dense cosine, RRF and persistence."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from askdata.hybrid_rag import (
    DocumentError,
    EmbeddingUnavailable,
    HybridDocumentStore,
    HybridRetriever,
    bm25_rank,
    chunk_text,
    dense_rank,
    reciprocal_rank_fusion,
)


class FixedEmbedder:
    def __init__(self, vectors):
        self.vectors = vectors
        self.doc_calls = 0
        self.query_calls = 0

    def embed_documents(self, texts):
        self.doc_calls += 1
        return np.asarray([self.vectors.get(text, [0.0, 0.0]) for text in texts], dtype=np.float32)

    def embed_query(self, text):
        self.query_calls += 1
        return np.asarray(self.vectors.get(text, [0.0, 0.0]), dtype=np.float32)


def test_chunk_text_overlaps_and_keeps_content():
    text = " ".join(f"word{i}" for i in range(80))
    chunks = chunk_text(text, chunk_chars=100, overlap_chars=20)
    assert len(chunks) > 2
    assert all(len(chunk) <= 100 for chunk in chunks)
    assert chunks[0] != chunks[1]
    assert "word0" in chunks[0] and "word79" in chunks[-1]
    assert chunks[0][-10:] in chunks[1] or chunks[0][-10:].strip() in chunks[1]
    assert chunk_text("   ", chunk_chars=10, overlap_chars=2) == []


def test_chunk_text_rejects_bad_settings():
    with pytest.raises(ValueError):
        chunk_text("abc", chunk_chars=10, overlap_chars=10)


def test_chunk_text_short_document_is_one_chunk():
    assert chunk_text("short policy text", chunk_chars=100, overlap_chars=20) == ["short policy text"]


def _docs_store(settings, embedder, sample_dataset):
    return HybridDocumentStore(settings, embedder=embedder), sample_dataset["id"]


def test_document_upload_persists_chunks_and_embeddings(settings, sample_dataset):
    emb = FixedEmbedder({})
    store = HybridDocumentStore(settings, embedder=emb)
    doc = store.add_document(sample_dataset["id"], "glossary.md", "Revenue is net sales. Refunds reduce revenue.", title="Glossary")
    assert doc["id"].startswith("doc-") and doc["chunk_count"] == 1
    assert store.list_documents(sample_dataset["id"])[0]["title"] == "Glossary"
    assert store.has_documents(sample_dataset["id"]) is True
    assert store.chunk_count(sample_dataset["id"]) == 1
    vectors = store._load_embeddings(sample_dataset["id"])
    assert vectors.shape == (1, 2)
    reloaded = HybridDocumentStore(settings, embedder=emb)
    assert reloaded.has_documents(sample_dataset["id"]) is True
    assert reloaded._all_chunks(sample_dataset["id"])[0]["text"].startswith("Revenue")


@pytest.mark.parametrize("filename", ["notes.docx", "data.csv", "image.png", "script.py"])
def test_document_extension_rejected(settings, sample_dataset, filename):
    store = HybridDocumentStore(settings, embedder=FixedEmbedder({}))
    with pytest.raises(DocumentError, match="\.md"):
        store.add_document(sample_dataset["id"], filename, "some text")


@pytest.mark.parametrize("text", ["", "   "])
def test_empty_document_rejected(settings, sample_dataset, text):
    store = HybridDocumentStore(settings, embedder=FixedEmbedder({}))
    with pytest.raises(DocumentError, match="empty"):
        store.add_document(sample_dataset["id"], "empty.md", text)


def test_oversized_document_and_document_count_rejected(settings, sample_dataset):
    store = HybridDocumentStore(settings, embedder=FixedEmbedder({}))
    with pytest.raises(DocumentError, match="too large"):
        store.add_document(sample_dataset["id"], "big.md", "x" * (settings.max_document_bytes + 1))
    small_limit = replace(settings, max_documents_per_dataset=1)
    store = HybridDocumentStore(small_limit, embedder=FixedEmbedder({}))
    store.add_document(sample_dataset["id"], "one.md", "hello")
    with pytest.raises(DocumentError, match="Maximum"):
        store.add_document(sample_dataset["id"], "two.txt", "world")


def test_document_store_rejects_invalid_or_missing_dataset(settings):
    store = HybridDocumentStore(settings, embedder=FixedEmbedder({}))
    with pytest.raises(DocumentError, match="Invalid dataset id"):
        store.add_document("../../x", "a.md", "hello")
    with pytest.raises(DocumentError, match="not found"):
        store.add_document("b" * 32, "a.md", "hello")


def test_bm25_ranks_keyword_match():
    chunks = [
        {"id": "a#c0", "text": "Revenue is the total amount of sales before returns."},
        {"id": "b#c0", "text": "A refund policy lets a customer return a product for money back."},
        {"id": "c#c0", "text": "Shipping costs are paid by the seller."},
    ]
    ranked = bm25_rank(chunks, "refund policy customer", k=2)
    assert ranked[0]["id"] == "b#c0" and ranked[0]["bm25_score"] > 0
    assert len(ranked) == 1


def test_dense_rank_uses_cosine_and_handles_scale():
    chunks = [{"id": "a"}, {"id": "b"}]
    vectors = np.asarray([[100.0, 0.0], [0.0, 2.0]], dtype=np.float32)
    ranked = dense_rank(chunks, vectors, np.asarray([1.0, 0.0], dtype=np.float32), k=2)
    assert ranked[0]["id"] == "a" and ranked[0]["dense_score"] == pytest.approx(1.0)
    assert ranked[1]["id"] == "b" and ranked[1]["dense_score"] == pytest.approx(0.0)


def test_reciprocal_rank_fusion_rewards_consensus():
    rankings = [["a", "b", "c"], ["b", "c", "a"]]
    fused = reciprocal_rank_fusion(rankings, k=60)
    assert fused[0][0] == "b"
    scores = dict(fused)
    assert scores["b"] > scores["a"]


def test_hybrid_retriever_dense_synonym_beats_bm25(settings, sample_dataset):
    text_refund = "Customers may request their money back within 30 days."
    text_shipping = "Parcel delivery times vary by region."
    emb = FixedEmbedder({text_refund: [1.0, 0.0], text_shipping: [0.0, 1.0], "reimbursement": [1.0, 0.0]})
    store = HybridDocumentStore(settings, embedder=emb)
    store.add_document(sample_dataset["id"], "returns.txt", text_refund)
    store.add_document(sample_dataset["id"], "delivery.txt", text_shipping)
    retriever = HybridRetriever(store, embedder=emb)
    query = "reimbursement"
    hybrid = retriever.search(sample_dataset["id"], query, k=2)
    dense = retriever.search(sample_dataset["id"], query, k=2, mode="dense")
    assert dense[0]["text"] == text_refund
    assert hybrid[0]["text"] == text_refund
    assert "rrf_score" in hybrid[0]
    assert retriever.search(sample_dataset["id"], query, k=2, mode="bm25") == []


def test_hybrid_search_empty_documents_or_query_returns_empty(settings, sample_dataset):
    emb = FixedEmbedder({})
    store = HybridDocumentStore(settings, embedder=emb)
    retriever = HybridRetriever(store, embedder=emb)
    assert retriever.search(sample_dataset["id"], "revenue", k=3) == []
    store.add_document(sample_dataset["id"], "a.md", "Revenue policy")
    assert retriever.search(sample_dataset["id"], "   ", k=3) == []


def test_hybrid_search_rejects_unknown_mode(settings, sample_dataset):
    store = HybridDocumentStore(settings, embedder=FixedEmbedder({}))
    with pytest.raises(ValueError):
        HybridRetriever(store).search(sample_dataset["id"], "x", mode="magic")


def test_embedding_backend_shape_failure_reported(settings, sample_dataset):
    class BadEmbedder(FixedEmbedder):
        def embed_documents(self, texts):
            return np.ones((3, 2), dtype=np.float32)
    store = HybridDocumentStore(settings, embedder=BadEmbedder({}))
    with pytest.raises(EmbeddingUnavailable, match="unexpected matrix shape"):
        store.add_document(sample_dataset["id"], "a.md", "some text")
