"""End-to-end Hybrid RAG answer evaluation: citations, refusals, latency."""
from __future__ import annotations

import json
import statistics
import tempfile
from dataclasses import replace
from pathlib import Path

from askdata.config import Settings
from askdata.hybrid_rag import HybridDocumentStore, HybridRetriever
from askdata.llm import GatewayLLMClient
from askdata.rag_answer import CITATION_RE, RagAnswerService
from askdata.store import DatasetStore

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    docs_dir = ROOT / "evals" / "rag_docs"
    questions = [json.loads(line) for line in (ROOT / "evals" / "rag_questions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    artifacts = ROOT / "artifacts"
    with tempfile.TemporaryDirectory(prefix="rag_answer_eval_", dir=artifacts) as tmp:
        base = Settings.from_env()
        settings = replace(base, data_dir=Path(tmp) / "data")
        ds = DatasetStore(settings)
        ds.create_from_csv_bytes("rag_eval.csv", b"id,value\n1,1\n")
        dataset_id = next(p.stem for p in settings.data_dir.glob("*.json") if not p.name.endswith(".docs.json"))
        store = HybridDocumentStore(settings)
        retriever = HybridRetriever(store)
        for path in sorted(docs_dir.glob("*.md")):
            store.add_document(dataset_id, path.name, path.read_text(encoding="utf-8"), title=path.stem.replace("_", " ").title())
        llm = GatewayLLMClient(settings.gateway_base_url, settings.model, settings.llm_timeout_s)
        svc = RagAnswerService(store, retriever, llm, settings)
        rows = []
        for index, item in enumerate(questions, start=1):
            try:
                result = svc.answer(dataset_id, item["question"])
                cited_ids = CITATION_RE.findall(result.get("answer", ""))
                source_ids = {s["id"] for s in result.get("sources", [])}
                invalid = [cid for cid in cited_ids if cid not in source_ids]
                expected = item["expected_doc_id"]
                expected_cited = False
                if expected and result.get("answered"):
                    expected_cited = any(Path(s.get("filename", "")).stem == expected for s in result.get("sources", []))
                refusal = result.get("answered") is False
                row = {"id": item["id"], "question": item["question"], "expected_doc_id": expected, "answerable": item["answerable"],
                       "answered": bool(result.get("answered")), "answer": result.get("answer"), "source_filenames": [s.get("filename") for s in result.get("sources", [])],
                       "sources": result.get("sources", []), "invalid_citations": invalid, "expected_cited": expected_cited,
                       "refusal": refusal, "attempts": result.get("attempts"), "latency_ms": result.get("latency_ms"), "error": None}
            except Exception as exc:  # noqa: BLE001
                row = {"id": item["id"], "question": item["question"], "expected_doc_id": item["expected_doc_id"], "answerable": item["answerable"],
                       "answered": False, "answer": None, "source_filenames": [], "sources": [], "invalid_citations": [], "expected_cited": False,
                       "refusal": False, "attempts": 0, "latency_ms": 0.0, "error": str(exc)}
            rows.append(row)
            print(f"[rag-answer] {index}/{len(questions)} {item['id']} answered={row['answered']} expected_cited={row['expected_cited']} invalid={len(row['invalid_citations'])} error={row['error']}", flush=True)
        answerable = [r for r in rows if r["answerable"]]
        unanswerable = [r for r in rows if not r["answerable"]]
        expected_support = sum(1 for r in answerable if r["expected_cited"]) / len(answerable)
        invalid_count = sum(len(r["invalid_citations"]) for r in rows)
        refusal_rate = sum(1 for r in unanswerable if r["refusal"] or r["error"]) / len(unanswerable)
        latencies = [r["latency_ms"] for r in rows if r["latency_ms"]]
        gates = {
            "expected_citation_support>=0.95": expected_support >= 0.95,
            "invalid_citations==0": invalid_count == 0,
            "unanswerable_refusal>=0.90": refusal_rate >= 0.90,
        }
        summary = {"n": len(rows), "answerable": len(answerable), "unanswerable": len(unanswerable),
                   "answered": sum(1 for r in rows if r["answered"]), "expected_citation_support": round(expected_support, 4),
                   "invalid_citation_count": invalid_count, "unanswerable_refusal_rate": round(refusal_rate, 4),
                   "errors": sum(1 for r in rows if r["error"]), "avg_latency_ms": round(statistics.mean(latencies), 1) if latencies else 0,
                   "gates": gates, "passed": all(gates.values()), "model": settings.model, "embedding_model": settings.embedding_model}
        report = {**summary, "details": rows}
        (ROOT / "reports" / "rag_answer_metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2))
        return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
