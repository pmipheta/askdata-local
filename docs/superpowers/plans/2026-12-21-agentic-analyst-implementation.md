# Agentic Data Analyst Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Upgrade AskData Local with Grounded Auto routing, Hybrid RAG, a Docker code sandbox and a measured Qwen2.5-3B LoRA distillation experiment, without breaking the safe SQL analyst.

**Architecture:** A new AgentService wraps the existing safe AskService and adds a local TF-IDF task router plus optional doc/code handlers. Documents get a BM25+dense RRF index and cited answers. Code runs only in a hardened Docker container and returns structured JSON. Offline scripts distill verified 14B SQL-plan traces into a 3B LoRA adapter and report held-out metrics.

**Tech Stack:** Python 3.13, FastAPI, SQLite, sqlglot, pandas, numpy, scikit-learn, sentence-transformers, Docker, PyTorch ROCm, transformers, peft, trl/datasets.

**Spec:** docs/superpowers/specs/2026-12-21-agentic-analyst-design.md

## Global Constraints

- English-first this cycle.
- Existing safe SQL answers, 12/12 evaluation and 92+ tests must stay green.
- Never send full CSV contents to the model; schema + max 4 sample rows only.
- No raw exec/subprocess fallback for the code sandbox. If Docker is unavailable, code route stays disabled.
- No train/test leakage; no training on frozen evaluation questions.
- Preserve local-first operation; model weights needed for optional features are downloaded explicitly and not committed.
- Honest gates from spec: router >=90% accuracy, macro-F1 >=0.85, zero docs/code -> SQL high-risk misroutes; RAG promotion thresholds as written; student experiment only (no live serving) with +5pt execution-accuracy gate.
- Do not commit .venv, artifacts, model weights, dataset runtime outputs or secrets.

## Review Focus

- Low-confidence router input: must abstain to clarify, not execute a wrong tool.
- Uploaded document containing prompt-injection text: must not override system instructions or become a citation source without a real chunk.
- Malicious code: network, host-file read, fork bomb, huge output, infinite loop must fail closed.
- Unsupported/unavailable Docker or embedding extra: clear hint, no broken request or unsafe fallback.
- Distillation evaluation: held-out template families must never appear in training traces; report negative outcomes.

## Tasks

### Task 1 — Router dataset, training and evaluation
- Files: src/askdata/router.py, scripts/generate_router_data.py, scripts/train_router.py, scripts/evaluate_router.py, configs/router_v1.joblib, evals/router_*.jsonl, reports/router_metrics.json, tests/test_router.py
- Interfaces: TaskRouter.predict(question) -> RouteDecision(family, confidence, probabilities); load_default_router().
- Generate ~240 English labelled questions across sql/docs/code/clarify, split by template family into train/dev/test. Train TF-IDF word+char + logistic regression. Tune confidence threshold and any class-specific guards only on dev. Report held-out accuracy, macro-F1, confusion matrix; enforce zero docs/code -> sql misroutes.
- Tests: route families, low-confidence abstention, unavailable-tool abstention, artifact metadata.
- Commit after tests pass.

### Task 2 — AgentService and API integration
- Files: src/askdata/agent.py, src/askdata/service.py (reuse, minor refactor), src/askdata/main.py, src/askdata/config.py, tests/test_agent.py, tests/test_api.py
- Interfaces: AgentService.ask(dataset_id, question, conversation_id=None) -> dict with existing SQL fields + route, route_confidence, route_notes, sources, code, sandbox.
- SQL route delegates to AskService unchanged. Clarify route gives useful deterministic message. Unavailable docs/code routes abstain.
- Modify /api/.../ask to call AgentService. Keep response backwards-compatible. Update UI later.
- Tests: injection with fake handlers; outside penalty; regression of existing API tests.

### Task 3 — Hybrid RAG storage/index/retrieval
- Files: src/askdata/hybrid_rag.py, src/askdata/store.py or new DocumentStore, pyproject.toml optional dependency, tests/test_hybrid_rag.py
- Interfaces: HybridDocumentStore.add_document(dataset_id, filename, text) -> metadata; list_documents; HybridRetriever.search(dataset_id, query, k=5) -> ranked chunk dicts. EmbeddingBackend protocol with SentenceTransformerEmbedder (BAAI/bge-small-en-v1.5) and deterministic FakeEmbedder in tests.
- Implement chunking 600-800 chars/100 overlap, pure-Python BM25, dense cosine, RRF (k=60), doc/chunk IDs, source snippets. Persist docs/indexes per dataset under data dir. No network at query time after model download.
- Tests: chunk IDs, BM25 ranking, RRF tie/merge, cosine normalization, persistence, invalid file/type rejection.

### Task 4 — Hybrid RAG answering, citations, docs API and UI
- Files: src/askdata/rag_answer.py, src/askdata/main.py, src/askdata/agent.py, src/askdata/static/index.html, tests/test_rag_answer.py, tests/test_api.py
- Interfaces: RagAnswerService.answer(dataset_id, question) -> {answer, sources, assumptions, ...}. Upload endpoints POST/GET /api/datasets/{id}/documents for .md/.txt. Sample dataset auto-loads sample glossary docs.
- Prompt uses only retrieved chunks, treats docs as untrusted, returns JSON {answer, insufficient}; require valid bracket citations for answered responses and audit citations. One retry only on invalid citation. Insufficient -> honest refusal. Update UI for document upload, source cards, route badge; preserve existing visuals.
- Add synthetic RAG corpus/questions under evals/rag_docs, evals/rag_questions.jsonl and scripts/evaluate_retrieval.py comparing BM25/dense/hybrid; run and save reports/retrieval_metrics.json. Apply fixed promotion gate; default hybrid only if gate passes, else keep BM25 and report honestly.

### Task 5 — Docker sandbox runner
- Files: src/askdata/sandbox.py, docker/sandbox/Dockerfile, src/askdata/config.py, tests/test_sandbox.py
- Interfaces: CodeSandbox.run(code, csv_text, timeout_s=10) -> {ok, stdout, stderr, parsed, duration_ms, container_id}; health() -> bool; disabled raises SandboxUnavailable.
- Preflight Docker daemon; if unavailable try Docker Desktop/WSL; never raw exec fallback. Build Python3.12 + pandas/numpy image. Run with --network none, read-only rootfs, tmpfs, memory512m, cpus1, pids64, non-root, no-new-privileges, cap-drop ALL, timeout kill, output cap. Only mount read-only dataset + fresh temp out dir. Extract final stdout JSON.
- Security tests with fake runner plus real Docker integration gated by availability; malicious tests: socket, host file read, write, fork, sleep, huge stdout, pip install. Verify daemon unavailable => SandboxUnavailable.

### Task 6 — Code route answer flow, API/UI
- Files: src/askdata/code_answer.py, src/askdata/agent.py, src/askdata/main.py, src/askdata/static/index.html, tests/test_code_answer.py
- Interfaces: CodeAnswerService.answer(dataset_id, question) -> {answer, code, sandbox, table, chart, assumptions, ...}.
- Model prompt requests Python program that reads /input/data.csv with pandas/numpy and prints one JSON object {answer, table, chart, assumptions}. Validate schema of parsed result; reuse UI table/chart. One repair after sandbox failure. Code route unavailable -> clarify.
- Tests fake sandbox results, invalid JSON, timeout failure, safety rejection, API integration. Live demo with Docker if available.

### Task 7 — Distillation data and training/evaluation scripts
- Files: scripts/distill/generate_datasets.py, scripts/distill/generate_teacher_traces.py, scripts/distill/filter_traces.py, scripts/distill/train_lora.py, scripts/distill/evaluate_student.py, evals/distill/...
- Interfaces: JSONL trace schema {id, domain, template_family, split, prompt, schema, question, target, verified, latency_ms}; LoRA adapter saved artifacts/distill3b/adapter (ignored); metrics JSON in reports/distill_metrics.json.
- Create 4 deterministic domains x question templates -> ~200-300 train/dev/test by disjoint template families. Use 14B gateway teacher to generate JSON plan targets; execute against gold/guard and keep valid/correct only; exclude existing eval questions. Train Qwen/Qwen2.5-3B-Instruct LoRA with peft/trl, no bitsandbytes required (try LoRA bf16/fp16). Evaluate base3B, LoRA3B,14B on held-out test using same prompt; report format validity, guard pass, execution accuracy, median latency, failure examples; apply +5pt gate. No live student serving this cycle. Report even if gate fails.

### Task 8 — Regression, docs, CI and final release
- Files: README.md, docs/SECURITY.md, docs/AGENTIC_ANALYST.md, docs/diagrams, reports/*, tests/test_* , .github/workflows/ci.yml
- Run full tests/ruff, re-run 12-question SQL eval (should stay12/12), router/retrieval metrics, sandbox security report, distill report. Update screenshots if UI changed. Commit/push AskData repo, verify CI. Keep gateway follow-up separate until this ships.
- Final report with before/after numbers and honest gaps.
