"""API tests for document upload, sample docs, and cited RAG answers."""
from __future__ import annotations

import json
import re

import numpy as np
from fastapi.testclient import TestClient

from askdata.hybrid_rag import HybridDocumentStore, HybridRetriever
from askdata.main import create_app
from askdata.rag_answer import RagAnswerService

WORDS = ["revenue", "refund", "policy", "q1", "q2", "customer", "month", "shipping", "store", "online"]


class BagEmbedder:
    def _vector(self, text):
        lowered = (text or "").lower()
        return np.asarray([float(lowered.count(word)) for word in WORDS] + [1.0], dtype=np.float32)

    def embed_documents(self, texts):
        return np.asarray([self._vector(text) for text in texts], dtype=np.float32)

    def embed_query(self, text):
        return self._vector(text)


class EvidenceLLM:
    def __init__(self):
        self.calls = 0

    def complete(self, messages, *, max_tokens=800, temperature=0.0):
        self.calls += 1
        # Read citations from the evidence user message, not the system example ID.
        user_text = next(message["content"] for message in messages if message["role"] == "user")
        found = re.search(r"\[(doc-[a-f0-9]+#c\d+)\]", user_text)
        assert found, "RAG prompt did not contain an evidence chunk id"
        cid = found.group(1)
        return json.dumps({"answer": f"Revenue is total sales before tax [{cid}].", "citations": [cid],
                           "quotes": [{"id": cid, "quote": "Revenue is total order value before tax."}], "insufficient": False})


def build_app(settings, llm):
    embedder = BagEmbedder()
    docs = HybridDocumentStore(settings, embedder=embedder)
    rag = RagAnswerService(docs, HybridRetriever(docs, embedder=embedder), llm, settings)
    return create_app(settings, llm=llm, documents=docs, rag_service=rag)


def test_sample_with_docs_loads_glossary(settings):
    with TestClient(build_app(settings, EvidenceLLM())) as client:
        response = client.post("/api/datasets/sample?with_docs=true")
        assert response.status_code == 200
        payload = response.json()
        assert payload["documents_loaded"] is True
        assert payload["documents"][0]["title"] == "Retail Sales Data Glossary"
        docs = client.get("/api/datasets/" + payload["dataset"]["id"] + "/documents").json()
        assert docs["documents"][0]["chunk_count"] >= 1


def test_document_upload_then_cited_docs_route(settings):
    llm = EvidenceLLM()
    with TestClient(build_app(settings, llm)) as client:
        dataset = client.post("/api/datasets/sample").json()["dataset"]
        upload = client.post(
            "/api/datasets/" + dataset["id"] + "/documents",
            files={"file": ("glossary.md", b"Revenue is total order value before tax.", "text/markdown")},
            data={"title": "Finance Glossary"},
        )
        assert upload.status_code == 200
        doc = upload.json()["document"]
        assert doc["title"] == "Finance Glossary" and doc["chunk_count"] == 1
        listed = client.get("/api/datasets/" + dataset["id"] + "/documents").json()
        assert listed["documents"][0]["id"] == doc["id"]
        answer = client.post("/api/datasets/" + dataset["id"] + "/ask", json={"question": "According to the glossary, how is revenue defined?"})
        assert answer.status_code == 200
        data = answer.json()
        assert data["route"] == "docs"
        assert data["route_confidence"] > 0.8
        assert data["sources"][0]["id"] == doc["chunks"][0]
        assert "[" + doc["chunks"][0] + "]" in data["answer"]
        assert data["code"] is None and data["sql"] is None
        assert llm.calls == 1


def test_docs_route_without_documents_abstains_via_api(settings):
    llm = EvidenceLLM()
    with TestClient(build_app(settings, llm)) as client:
        dataset = client.post("/api/datasets/sample").json()["dataset"]
        data = client.post("/api/datasets/" + dataset["id"] + "/ask", json={"question": "According to the glossary, how is revenue defined?"}).json()
        assert data["route"] == "clarify"
        assert "document" in data["answer"].lower() and llm.calls == 0


def test_document_upload_rejects_unsupported_type(settings):
    with TestClient(build_app(settings, EvidenceLLM())) as client:
        dataset = client.post("/api/datasets/sample").json()["dataset"]
        response = client.post("/api/datasets/" + dataset["id"] + "/documents", files={"file": ("bad.docx", b"not a pdf", "application/octet-stream")})
        assert response.status_code == 400
        assert ".md" in response.json()["detail"]


def test_documents_for_missing_dataset_returns_404(settings):
    with TestClient(build_app(settings, EvidenceLLM())) as client:
        assert client.get("/api/datasets/" + "a" * 32 + "/documents").status_code == 404


def _text_pdf(text: str) -> bytes:
    import io

    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
    writer = PdfWriter()
    page = writer.add_blank_page(width=300, height=300)
    font = DictionaryObject({NameObject("/Type"): NameObject("/Font"), NameObject("/Subtype"): NameObject("/Type1"), NameObject("/BaseFont"): NameObject("/Helvetica")})
    page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})})
    stream = DecodedStreamObject()
    escape = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream.set_data(("BT /F1 12 Tf 20 200 Td (" + escape + ") Tj ET").encode("latin-1"))
    page[NameObject("/Contents")] = stream
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def test_document_upload_accepts_pdf_text(settings):
    llm = EvidenceLLM()
    pdf = _text_pdf("Revenue is total order value before tax.")
    with TestClient(build_app(settings, llm)) as client:
        dataset = client.post("/api/datasets/sample").json()["dataset"]
        response = client.post("/api/datasets/" + dataset["id"] + "/documents", files={"file": ("finance.pdf", pdf, "application/pdf")})
        assert response.status_code == 200, response.text
        assert response.json()["document"]["filename"] == "finance.pdf"
        answer = client.post("/api/datasets/" + dataset["id"] + "/ask", json={"question": "According to the glossary, how is revenue defined?"}).json()
        assert answer["route"] == "docs" and answer["sources"][0]["filename"] == "finance.pdf"
