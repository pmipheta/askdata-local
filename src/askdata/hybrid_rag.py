"""Hybrid RAG storage, BM25, dense retrieval and reciprocal rank fusion."""

from __future__ import annotations

import io
import json
import os
import re
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from .config import Settings
from .store import DATASET_ID_RE

ALLOWED_SUFFIXES = {".md", ".markdown", ".txt", ".pdf"}
MAX_PDF_PAGES = 100
TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have", "in", "is", "it",
    "its", "of", "on", "or", "that", "the", "to", "was", "were", "which", "what", "when", "where", "who",
    "will", "with", "this", "these", "those", "do", "does", "did", "can", "could", "should", "would",
}


class DocumentError(ValueError):
    """A user-facing document ingestion/retrieval error."""


class EmbeddingUnavailable(RuntimeError):
    """Optional local embedding runtime/model is not available."""


def extract_document_text(filename: str, content: bytes) -> str:
    """Decode text documents or extract selectable text from a PDF."""
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise DocumentError("Only .md, .markdown, .txt and .pdf documents are supported.")
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise DocumentError("PDF support requires the pypdf package.") from exc
        try:
            reader = PdfReader(io.BytesIO(content))
            if reader.is_encrypted and not reader.decrypt(""):
                raise DocumentError("This PDF is password protected and cannot be read.")
            if len(reader.pages) > MAX_PDF_PAGES:
                raise DocumentError(f"PDF has too many pages (maximum {MAX_PDF_PAGES}).")
            pages = [(page.extract_text() or "").strip() for page in reader.pages]
        except DocumentError:
            raise
        except Exception as exc:
            raise DocumentError(f"Could not read PDF: {exc}") from exc
        text = "\n\n".join(page for page in pages if page)
        if not text.strip():
            raise DocumentError("No selectable text found in PDF. Scanned/image-only PDFs are not supported without OCR.")
        return text
    try:
        return content.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            return content.decode("latin-1")
        except UnicodeDecodeError as exc:
            raise DocumentError("Could not decode the document.") from exc


class EmbeddingBackend(Protocol):
    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


def tokenize(text: str) -> list[str]:
    return [token for token in TOKEN_RE.findall((text or "").lower()) if token not in STOPWORDS]


def chunk_text(text: str, *, chunk_chars: int = 700, overlap_chars: int = 100) -> list[str]:
    """Chunk overlapping text on paragraph/word boundaries without dropping content."""
    if chunk_chars <= 0 or overlap_chars < 0 or overlap_chars >= chunk_chars:
        raise ValueError("Invalid chunk settings.")
    normalized = re.sub(r"\r\n?", "\n", text).strip()
    if not normalized:
        return []
    if len(normalized) <= chunk_chars:
        return [normalized]
    chunks: list[str] = []
    start = 0
    length = len(normalized)
    while start < length:
        end = min(length, start + chunk_chars)
        if end < length:
            window = normalized[start:end]
            boundary = max(window.rfind("\n"), window.rfind(" "))
            if boundary >= chunk_chars // 2:
                end = start + boundary
        piece = normalized[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= length:
            break
        next_start = max(start + 1, end - overlap_chars)
        while next_start < length and normalized[next_start].isspace():
            next_start += 1
        start = next_start
    return chunks


class SentenceTransformerEmbedder:
    """Lazy local dense embedder. Query-time network access is not needed once cached."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model: Any | None = None
        self.cache_folder = os.getenv("ASKDATA_HF_HOME") or str(
            Path(__file__).resolve().parents[2] / "artifacts" / "hf_cache"
        )
        Path(self.cache_folder).mkdir(parents=True, exist_ok=True)

    def _get_model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise EmbeddingUnavailable(
                    "sentence-transformers is not installed. Install the optional rag extra: pip install -e '.[rag]'"
                ) from exc
            try:
                self._model = SentenceTransformer(self.model_name, device="cpu", cache_folder=self.cache_folder)
            except Exception as exc:
                raise EmbeddingUnavailable(f"Could not load local embedding model {self.model_name}: {exc}") from exc
        return self._model

    def _encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        model = self._get_model()
        vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True)
        return np.asarray(vectors, dtype=np.float32)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts)

    def embed_query(self, text: str) -> np.ndarray:
        prefix = "Represent this sentence for searching relevant passages: " if "bge" in self.model_name.lower() else ""
        return self._encode([prefix + (text or "")])[0]


class HybridDocumentStore:
    """Per-dataset uploaded documents, chunks and dense vectors on local disk."""

    def __init__(self, settings: Settings, embedder: EmbeddingBackend | None = None):
        self.settings = settings
        self.data_dir = Path(settings.data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder or SentenceTransformerEmbedder(settings.embedding_model)
        self._lock = threading.RLock()

    def _paths(self, dataset_id: str) -> tuple[Path, Path]:
        if not DATASET_ID_RE.fullmatch(dataset_id):
            raise DocumentError("Invalid dataset id.")
        meta = self.data_dir / f"{dataset_id}.json"
        if not meta.exists():
            raise DocumentError("Dataset not found.")
        return self.data_dir / f"{dataset_id}.docs.json", self.data_dir / f"{dataset_id}.embeddings.npy"

    def _load(self, dataset_id: str) -> list[dict[str, Any]]:
        docs_path, _ = self._paths(dataset_id)
        if not docs_path.exists():
            return []
        try:
            data = json.loads(docs_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise DocumentError("Could not read document store.") from exc
        return list(data.get("documents", []))

    def _save(self, dataset_id: str, docs: list[dict[str, Any]]) -> None:
        docs_path, _ = self._paths(dataset_id)
        docs_path.write_text(json.dumps({"documents": docs}, ensure_ascii=False) + "\n", encoding="utf-8")

    def _chunks(self, docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        chunks = []
        for doc in docs:
            for chunk in doc["chunks"]:
                chunks.append({
                    "id": chunk["id"], "doc_id": doc["id"], "chunk_index": chunk["chunk_index"],
                    "title": doc["title"], "filename": doc["filename"], "text": chunk["text"],
                })
        return chunks

    def _all_chunks(self, dataset_id: str) -> list[dict[str, Any]]:
        return self._chunks(self._load(dataset_id))

    def _load_embeddings(self, dataset_id: str) -> np.ndarray:
        docs_path, emb_path = self._paths(dataset_id)
        if not emb_path.exists():
            chunks = self._all_chunks(dataset_id)
            if not chunks:
                return np.zeros((0, 0), dtype=np.float32)
            vectors = np.asarray(self.embedder.embed_documents([c["text"] for c in chunks]), dtype=np.float32)
            np.save(emb_path, vectors)
            return vectors
        return np.asarray(np.load(emb_path), dtype=np.float32)

    def list_documents(self, dataset_id: str) -> list[dict[str, Any]]:
        docs = self._load(dataset_id)
        return [{"id": d["id"], "title": d["title"], "filename": d["filename"], "chunk_count": len(d["chunks"]),
                 "added_at": d["added_at"], "char_count": len(d["text"])} for d in docs]

    def has_documents(self, dataset_id: str) -> bool:
        return bool(self._load(dataset_id))

    def chunk_count(self, dataset_id: str) -> int:
        return len(self._all_chunks(dataset_id))

    def add_document(self, dataset_id: str, filename: str, text: str, title: str | None = None) -> dict[str, Any]:
        suffix = Path(filename).suffix.lower()
        if suffix not in ALLOWED_SUFFIXES:
            raise DocumentError("Only .md, .markdown, .txt and .pdf documents are supported.")
        if not isinstance(text, str) or not text.strip():
            raise DocumentError("The document is empty.")
        if len(text.encode("utf-8")) > self.settings.max_document_bytes:
            raise DocumentError(f"Document is too large (maximum {self.settings.max_document_bytes} bytes).")
        with self._lock:
            docs = self._load(dataset_id)
            if len(docs) >= self.settings.max_documents_per_dataset:
                raise DocumentError(f"Maximum {self.settings.max_documents_per_dataset} documents per dataset.")
            doc_id = "doc-" + uuid.uuid4().hex[:8]
            pieces = chunk_text(text, chunk_chars=self.settings.rag_chunk_chars, overlap_chars=self.settings.rag_chunk_overlap)
            if not pieces:
                raise DocumentError("The document has no readable text.")
            doc = {
                "id": doc_id,
                "title": (title or Path(filename).stem).strip()[:120] or doc_id,
                "filename": Path(filename).name[:160],
                "added_at": datetime.now(UTC).isoformat(),
                "text": text,
                "chunks": [{"id": f"{doc_id}#c{index}", "chunk_index": index, "text": piece} for index, piece in enumerate(pieces)],
            }
            docs.append(doc)
            # Build all vectors from chunks in stable order so matrix rows match chunk order.
            chunks = self._chunks(docs)
            vectors = np.asarray(self.embedder.embed_documents([c["text"] for c in chunks]), dtype=np.float32)
            if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
                raise EmbeddingUnavailable("Embedding backend returned an unexpected matrix shape.")
            self._save(dataset_id, docs)
            _, emb_path = self._paths(dataset_id)
            np.save(emb_path, vectors)
            return {"id": doc_id, "title": doc["title"], "filename": doc["filename"], "chunk_count": len(pieces),
                    "chunks": [c["id"] for c in doc["chunks"]]}


def bm25_rank(chunks: list[dict[str, Any]], query: str, k: int = 20) -> list[dict[str, Any]]:
    """Rank chunks by Okapi BM25 (k1=1.5, b=0.75); pure Python, deterministic."""
    terms = tokenize(query)
    if not terms or not chunks:
        return []
    tokenized = [tokenize(chunk["text"]) for chunk in chunks]
    n = len(chunks)
    avgdl = sum(len(doc) for doc in tokenized) / n or 1.0
    df = {term: sum(1 for doc in tokenized if term in doc) for term in set(terms)}
    scored = []
    for chunk, doc in zip(chunks, tokenized, strict=True):
        frequencies = {term: doc.count(term) for term in set(terms)}
        score = 0.0
        for term in terms:
            tf = frequencies[term]
            if not tf:
                continue
            idf = np.log(1.0 + (n - df[term] + 0.5) / (df[term] + 0.5))
            denom = tf + 1.5 * (1 - 0.75 + 0.75 * len(doc) / avgdl)
            score += float(idf * (tf * 2.5) / denom)
        if score > 0:
            scored.append({**chunk, "bm25_score": round(score, 6)})
    scored.sort(key=lambda item: (-item["bm25_score"], item["id"]))
    return scored[:k]


def dense_rank(chunks: list[dict[str, Any]], vectors: np.ndarray, query_vector: np.ndarray, k: int = 20) -> list[dict[str, Any]]:
    if not chunks or vectors.size == 0 or len(vectors) != len(chunks):
        return []
    q = np.asarray(query_vector, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1) * (np.linalg.norm(q) or 1.0)
    norms = np.where(norms == 0, 1.0, norms)
    scores = (vectors @ q) / norms
    order = np.argsort(-scores, kind="stable")
    return [{**chunks[int(i)], "dense_score": round(float(scores[int(i)]), 6)} for i in order[:k]]


def reciprocal_rank_fusion(rankings: list[list[str]], *, k: int = 60, top_k: int = 20) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item_id in enumerate(ranking, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + rank)
    ordered = sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))
    return ordered[:top_k]


class HybridRetriever:
    def __init__(self, store: HybridDocumentStore, embedder: EmbeddingBackend | None = None):
        self.store = store
        self.embedder = embedder or store.embedder

    def _fuse(self, bm25: list[dict[str, Any]], dense: list[dict[str, Any]], k: int, mode: str) -> list[dict[str, Any]]:
        by_id = {item["id"]: item for item in bm25 + dense}
        if mode == "bm25":
            return bm25[:k]
        if mode == "dense":
            return dense[:k]
        fused = reciprocal_rank_fusion([[item["id"] for item in bm25], [item["id"] for item in dense]], top_k=k)
        return [{**by_id[item_id], "rrf_score": round(score, 6)} for item_id, score in fused]

    def search(self, dataset_id: str, query: str, k: int = 5, *, mode: str = "hybrid") -> list[dict[str, Any]]:
        if mode not in {"hybrid", "bm25", "dense"}:
            raise ValueError("mode must be hybrid, bm25 or dense")
        chunks = self.store._all_chunks(dataset_id)
        if not chunks or not (query or "").strip():
            return []
        if mode == "bm25":
            return bm25_rank(chunks, query, k=min(k, 20))
        vectors = self.store._load_embeddings(dataset_id)
        dense = dense_rank(chunks, vectors, self.embedder.embed_query(query), k=20)
        if mode == "dense":
            return dense[:k]
        bm25 = bm25_rank(chunks, query, k=20)
        return self._fuse(bm25, dense, k, mode)
