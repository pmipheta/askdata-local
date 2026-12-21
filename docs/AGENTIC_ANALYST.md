# Agentic Data Analyst Upgrade

This records the measured upgrade from the approved design in docs/superpowers/specs/2026-12-21-agentic-analyst-design.md. The safe SQL path remains the default for tabular questions; new routes are additive and can abstain.

## 1. Grounded Auto router

Local TF-IDF word+char logistic regression chooses sql, docs, code or clarify without an LLM call. A SQL-boundary guard abstains to clarify when SQL narrowly leads but docs/code still has strong probability. Missing documents or an unavailable Docker sandbox also abstain to clarify. Docs and code never silently fall back to SQL.

- Dataset: 256 English prompts, 128 train / 64 dev / 64 test, split by disjoint template families.
- Held-out accuracy: 92.19%, macro-F1 0.9201. Confusion rows=true cols=pred: SQL 12/0/3/1, docs 0/15/0/1, code 0/0/16/0, clarify 0/0/0/16.
- Gates: accuracy >= 90%, macro-F1 >= 0.85, zero docs/code -> SQL high-risk misroutes. All passed.
- Report: reports/router_metrics.json. Code: src/askdata/router.py.

## 2. Hybrid RAG

Supporting documents (.md/.markdown/.txt/.pdf) are uploaded per dataset through /api/datasets/{id}/documents. Chunking is about 700 chars with 100 overlap. Retrieval uses pure-Python BM25 plus local BAAI/bge-small-en-v1.5 dense embeddings, fused with Reciprocal Rank Fusion (k=60, top5). Model cache is in ignored artifacts/hf_cache; ASKDATA_HF_HOME can override it.

| Mode | Recall@5 | MRR | Top-1 | Median retrieval |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 0.9333 | 0.8833 | 0.8333 | 0.45 ms |
| Dense | 1.0000 | 1.0000 | 1.0000 | 13.4 ms |
| Hybrid RRF | 1.0000 | 0.95 | 0.90 | 14.02 ms |

Fixed gate passed: hybrid recall +0.0667 and MRR +0.0667 over BM25; latency under 500 ms. Dense alone had higher MRR, but the approved target was Hybrid RAG; all three numbers are reported.

Live cited answers: 34 questions through the strong 14B gateway. 30/30 answerable questions were answered with the expected cited document; 0 invalid citations; 4/4 unanswerable questions were refused; gate passed. Mean answer latency 4250 ms with mandatory evidence quotes.

Answers use JSON with an answer, citations array and verbatim evidence quotes. Every cited ID must be a retrieved chunk, and every quote must be an exact span from its cited chunk supporting the claim; missing or invalid citations/quotes get one repair, otherwise an honest refusal. The default retrieval mode follows the persisted promotion gate (hybrid only if the gate passed). Chunks are marked untrusted quoted data. Only cited source cards are returned. Evaluation docs and questions are synthetic. A sample glossary auto-loads through /api/datasets/sample?with_docs=true.

Reports: reports/retrieval_metrics.json, reports/rag_answer_metrics.json. Code: src/askdata/hybrid_rag.py, src/askdata/rag_answer.py.

## 3. Code Execution Sandbox

DockerCodeSandbox runs model-written analysis only inside Docker. Image docker/sandbox/Dockerfile uses python:3.12-slim with pandas and numpy (image askdata-sandbox:py312).

- network none; read-only rootfs; 64 MB noexec tmpfs at /tmp; CSV temp dir mounted read-only at /sandbox; ASKDATA_INPUT points to it
- uid/gid 65534:65534; cap-drop ALL; no-new-privileges; 1 CPU; 512 MB; 64 pids; 10 s timeout; stdout/stderr capped at 64 KB
- no Docker socket inside; container removed on completion or timeout
- no raw exec/subprocess fallback for model code; unavailable sandbox means code route becomes clarify

CodeAnswerService requests one Python program. It must print JSON with answer, optional table/chart and assumptions. Table/chart shapes are validated; invalid result, timeout or execution error gets one repair; then AskError. UI displays route badge, code, table/chart and sandbox metadata. /api/sandbox/health reports daemon/image.

Verification: Docker 29.10.1 started; image built. Direct Docker CLI smoke test ran pandas on the sample CSV and got 192 rows, mean 2456.4, while a network socket raised OSError. Unit tests cover policy/arguments with fakes. Seven real-Docker pytest tests are skipped only inside this DSH agent because nested Python cannot open the Docker Windows named pipe. Normal desktop Python or CI can run them after docker build.

## 4. 3B LoRA distillation experiment (offline, no live student serving)

Four deterministic domains: retail_sales, support_tickets, subscriptions, inventory. There are 128 template-held-out questions: 96 train, 16 dev, 16 test. See evals/distill/questions.jsonl and reports/distill_trace_report.json for authoritative counts.

- Teacher: Qwen2.5-14B gateway produced JSON SQL plans. Revalidation with unordered result comparison: 96/96 train, 16/16 dev, 15/16 test correct.
- Student: Qwen/Qwen2.5-3B-Instruct; LoRA r=16 alpha=32 on q/k/v/o/gate/up/down; 96 verified traces; 2 epochs; effective batch4; train loss 0.2530. Adapter lives in ignored artifacts/distill3b/adapter.

| Model | Format valid | Guard pass | Execution correct | Accuracy | Median generation |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base Qwen2.5-3B-Instruct | 16/16 | 16/16 | 13/16 | 81.25% | 6698 ms |
| LoRA-distilled 3B | 16/16 | 16/16 | 16/16 | 100.0% | 9814 ms |
| 14B teacher reference | 16/16 | 16/16 | 15/16 | 93.75% | 4412 ms |

Gate passed: LoRA execution accuracy +18.75 percentage points over base3B, format validity100%, guard pass100%, no guard regression. Caveats: only16 template-heldout synthetic questions, no unseen-domain claim, generation was slower than base in this measurement, no traffic routes to the student this cycle. See reports/distill_metrics.json and scripts/distill/.

## Reproduce

    .\.venv\Scripts\python.exe -m pip install -e ".[dev,rag]"
    docker build -t askdata-sandbox:py312 docker/sandbox
    .\.venv\Scripts\python.exe scripts\train_router.py
    .\.venv\Scripts\python.exe scripts\evaluate_router.py
    .\.venv\Scripts\python.exe scripts\evaluate_retrieval.py
    .\.venv\Scripts\python.exe scripts\evaluate_rag_answers.py
    .\.venv\Scripts\python.exe -m pytest -q

Distillation needs the gateway training venv (torch ROCm, transformers, peft, trl, datasets, sqlglot) and Qwen2.5-3B-Instruct cache. scripts/distill/ contains domain generator, teacher trace, filter, train_lora and evaluate_student.
