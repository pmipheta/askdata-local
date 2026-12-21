"""Evaluate BM25, dense and hybrid retrieval with real local embeddings."""
from __future__ import annotations

import json
import statistics
import tempfile
import time
from dataclasses import replace
from pathlib import Path

from askdata.config import Settings
from askdata.hybrid_rag import HybridDocumentStore
from askdata.store import DatasetStore

ROOT = Path(__file__).resolve().parents[1]
MODES = ("bm25", "dense", "hybrid")


def main() -> int:
    docs_dir = ROOT / "evals" / "rag_docs"
    questions = [json.loads(line) for line in (ROOT / "evals" / "rag_questions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    artifacts = ROOT / "artifacts"
    artifacts.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="rag_eval_", dir=artifacts) as tmp:
        base = Settings.from_env()
        data_dir = Path(tmp) / "data"
        settings = replace(base, data_dir=data_dir)
        ds = DatasetStore(settings)
        ds.create_from_csv_bytes("rag_eval.csv", b"id,value\n1,1\n")
        dataset_ids = [p.stem for p in data_dir.glob("*.json") if not p.name.endswith(".docs.json")]
        dataset_id = dataset_ids[0]
        store = HybridDocumentStore(settings)  # real SentenceTransformerEmbedder
        from askdata.hybrid_rag import HybridRetriever as _HR

        retriever = _HR(store)
        for path in sorted(docs_dir.glob("*.md")):
            store.add_document(dataset_id, path.name, path.read_text(encoding="utf-8"), title=path.stem.replace("_", " ").title())
        warm = time.perf_counter()
        retriever.search(dataset_id, "warmup question about revenue", k=5, mode="hybrid")
        warm_ms = round((time.perf_counter() - warm) * 1000, 1)
        results = {}
        for mode in MODES:
            details = []
            for item in questions:
                started = time.perf_counter()
                hits = retriever.search(dataset_id, item["question"], k=5, mode=mode)
                elapsed = round((time.perf_counter() - started) * 1000, 2)
                docs = [Path(hit["filename"]).stem for hit in hits]
                expected = item["expected_doc_id"]
                if item["answerable"]:
                    rank = docs.index(expected) + 1 if expected in docs else None
                    details.append({"id": item["id"], "question": item["question"], "expected": expected,
                                    "returned_docs": docs[:5], "rank": rank, "hit@5": rank is not None,
                                    "rr": 1.0 / rank if rank else 0.0, "latency_ms": elapsed})
                else:
                    details.append({"id": item["id"], "question": item["question"], "expected": None,
                                    "returned_docs": docs[:5], "latency_ms": elapsed})
            answerable = [d for d in details if d["expected"] is not None]
            results[mode] = {
                "n_answerable": len(answerable),
                "recall@5": round(sum(d["hit@5"] for d in answerable) / len(answerable), 4),
                "mrr": round(sum(d["rr"] for d in answerable) / len(answerable), 4),
                "top1_accuracy": round(sum(1 for d in answerable if d["rank"] == 1) / len(answerable), 4),
                "median_latency_ms": round(statistics.median(d["latency_ms"] for d in details), 2),
                "details": details,
            }
        bm, hy = results["bm25"], results["hybrid"]
        delta_recall = round(hy["recall@5"] - bm["recall@5"], 4)
        delta_mrr = round(hy["mrr"] - bm["mrr"], 4)
        quality_gate = (hy["recall@5"] >= bm["recall@5"] and (delta_recall >= 0.03 or delta_mrr >= 0.05)) or (
            delta_recall >= 0.05 and hy["mrr"] >= bm["mrr"]
        )
        retrieval_gates = {
            "recall_not_below_bm25": hy["recall@5"] >= bm["recall@5"],
            "recall_or_mrr_improves": quality_gate,
            "median_hybrid_latency_le_500ms": hy["median_latency_ms"] <= 500,
        }
        answer_path = ROOT / "reports" / "rag_answer_metrics.json"
        answer_report = json.loads(answer_path.read_text(encoding="utf-8")) if answer_path.exists() else None
        citation_gates = answer_report.get("gates") if answer_report else None
        promotion = bool(all(retrieval_gates.values()) and answer_report and answer_report.get("passed"))
        report = {
            "embedding_model": base.embedding_model,
            "documents": len(list(docs_dir.glob("*.md"))),
            "questions_total": len(questions),
            "answerable_questions": results["bm25"]["n_answerable"],
            "unanswerable_questions": sum(1 for q in questions if not q["answerable"]),
            "warmup_hybrid_ms": warm_ms,
            "results": {mode: {k: v for k, v in results[mode].items() if k != "details"} for mode in MODES},
            "delta_hybrid_minus_bm25": {"recall@5": delta_recall, "mrr": delta_mrr},
            "retrieval_gates": retrieval_gates,
            "retrieval_gate_passed": all(retrieval_gates.values()),
            "citation_answer_gates": citation_gates or "Run scripts/evaluate_rag_answers.py",
            "promotion_gate_passed": promotion,
            "default_retriever": "hybrid" if promotion else "bm25",
            "details": results,
        }
        path = ROOT / "reports" / "retrieval_metrics.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({k: report[k] for k in ["embedding_model", "documents", "questions_total", "warmup_hybrid_ms", "results", "delta_hybrid_minus_bm25", "retrieval_gates", "retrieval_gate_passed", "citation_answer_gates", "promotion_gate_passed", "default_retriever"]}, indent=2))
        return 0 if report["retrieval_gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
