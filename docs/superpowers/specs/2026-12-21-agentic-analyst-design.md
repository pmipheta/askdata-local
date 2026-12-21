# AskData Local — Agentic Data Analyst Upgrade Design

- Date: 2026-12-21
- Status: proposed — revised after builder review, waiting for human approval before planning/building
- Chosen order from the conversation: **AskData Local first**, then apply proven pieces back to LLM Inference Gateway
- Scope: four upgrades — Grounded Auto routing, Hybrid RAG, a real Code Execution Sandbox and Distillation Fine-tuning of a 3B student

## 1. Intent and why

AskData Local currently answers CSV questions with one path: schema → model JSON plan → guarded SQLite SELECT → grounded explanation. It is useful, safe and measured, but it is a single-tool analyst. The next version should feel like a more capable analyst without losing the core property that every answer is traceable to a tool, a source or executable evidence.

The end state is an **Agentic Data Analyst**:

~~~text
Question
  ↓
Grounded Auto router (cheap local classifier, no model call)
  ├─ sql   → existing safe SQLite analyst
  ├─ docs  → Hybrid RAG over uploaded documents + citations
  ├─ code  → isolated Python Code Execution Sandbox
  └─ clarify → ask one useful question or explain a missing capability
~~~

Grounding is the product. The router chooses the least powerful tool that can answer, the SQL path stays the default for tabular questions, retrieved documents must be cited, code runs only in isolation and every route exposes evidence in the UI.

### Language scope
English-first for this cycle. The existing UI, schema labels, evaluation sets and prompts are English. Supporting Thai questions would change router training, tokenization and embedding choices and needs its own evaluated test set, so it is deliberately deferred to a follow-up rather than bolted on without measurement. A Thai follow-up can add multilingual embeddings and Thai labelled sets later.

## 2. Goals

1. Route questions reliably between SQL, documents, code and clarification.
2. Retrieve relevant knowledge from user-supplied docs better than BM25 alone, with citations that can be audited.
3. Run model-written Python with strong isolation, limits and a structured result protocol.
4. Distill verified 14B teacher traces into a local 3B student for SQL planning; keep it only if a held-out evaluation proves it useful.
5. Keep the current 12/12 SQL evaluation, 92 tests and local-first privacy intact through every phase.
6. Publish honest before/after metrics, including negative results.

## 3. Non-goals and anti-goals

### Not now
- Multi-user SaaS, authentication, billing, cloud deployment.
- Excel/Parquet, external databases, PDFs or OCR.
- Fully autonomous dashboards, forecasting products or predictive modeling.
- Full-weight fine-tuning of a 3B model; the plan is parameter-efficient fine-tuning (LoRA, optionally QLoRA if it works on this ROCm/Windows setup).
- Replacing the 14B model completely.
- A general-purpose code interpreter; the sandbox is only for data analysis code.
- Changing the Gateway in this cycle. Gateway upgrades are a separate follow-up after AskData proves the patterns.

### Anti-goals — failure even if it demos
- Running generated code with raw exec/subprocess without real isolation.
- Letting the model receive the entire CSV or hidden host files.
- Calling keyword search “hybrid” without real dense retrieval.
- Reporting a model as improved from training accuracy or leaked evaluation questions.
- Using the 12-question benchmark set to train the router or student.
- Treating fine-tuned model promotion as automatic.
- Breaking the current SQL answer path or turning every question into RAG.

## 4. Approaches considered and decision

### A. AskData-first staged Agentic Analyst — chosen
Build the four layers around the existing safe SQL path, each behind a measurable gate. Reuse the gateway as the model endpoint and borrow the Grounded Auto classifier pattern.

- Good: one visible product, independent shippable phases, clear attribution of any gain, safe rollback per route.
- Cost: four subsystems, embedding/training dependencies, more evaluation data to author.

### B. Gateway-first infrastructure upgrades
Upgrade the Gateway’s BM25 RAG, add a sandbox and 3B distillation there.

- Good: reusable infrastructure.
- Bad: less visible user story; AskData would remain a single SQL tool; harder to show why routing matters in a data-analysis product.

### C. One big-bang fine-tune first
Collect traces and fine-tune 3B before hybrid RAG/sandbox exist.

- Rejected: the teacher traces would not include the final tool set, there is no stable evaluation target yet, and a fine-tune cannot be judged without retrieval/sandbox baselines.

**Decision:** A, with Gateway follow-up after AskData passes its gates. The user chose AskData first.

## 5. Shared contracts and data model

### Ask response extension
The existing /api/datasets/{id}/ask response fields stay. Add:

~~~json
{
  "route": "sql | docs | code | clarify",
  "route_confidence": 0.0,
  "route_notes": "short reason or missing-tool hint",
  "sources": [],
  "code": null,
  "sandbox": null
}
~~~

SQL responses keep sql, answer, assumptions, chart, result. Docs responses add sources with document_id, chunk_id, title, snippet, score. Code responses add code, sandbox metadata and reuse result/chart. Clarify responses answer a question or say which tool/document is missing; they do not execute anything.

### Persistence
Keep the existing per-dataset SQLite and metadata files. Add optional uploaded document records and retrieval indexes beside them. Document ids and dataset ids use validated random ids. Add no external database for this cycle.

### Dependency boundary
The existing runtime dependencies stay light for non-AI use. Dense retrieval and training can be optional extras / training environment (the Gateway venv already has torch, transformers, peft, trl, datasets; AskData runtime currently does not). The app must detect unavailable optional features and report them clearly rather than crash.

### Config
Add environment settings for router threshold, doc upload size/type, embedding model, sandbox enablement/image/limits, and training output path. Defaults must keep current SQL behaviour working when extras are absent.

## 6. Phase 1 — Grounded Auto for AskData

### Behaviour
A cheap local task classifier predicts one of four families from the question plus small route availability flags:

- **sql** — aggregation, filtering, ranking, grouping, trends over the uploaded table.
- **docs** — definitions, policies, methodology, “what does this column mean?”, questions answered by uploaded notes.
- **code** — custom computations SQL cannot express cleanly (statistics, correlations, rolling calculations, cleaning, multi-step analysis).
- **clarify** — underspecified, unsupported or low-confidence question.

No model call is used just to choose the route.

### Classifier
- Start with the same proven pattern as Gateway Grounded Auto: TF-IDF word + char features + logistic regression.
- Author a new AskData-specific labelled router set of roughly 150–250 questions. Split train/dev/test by question template family, not random questions, to avoid leakage.
- Store the fitted artifact under configs/ or models/ with metadata (training size, split, accuracy).
- Use a confidence threshold selected only on a dev split. Initial proposal is 0.60; the final number is tuned and documented, not guessed on the frozen SQL eval.
- If a predicted tool is unavailable (no docs indexed, sandbox disabled, Docker unhealthy), return clarify with a specific hint. Do not silently route to SQL.
- The frozen 12-question SQL evaluation and the new router test set are separate.

### Route behaviour
- sql → existing AskService unchanged.
- docs/code → their new services.
- clarify → deterministic helpful response with one targeted question or missing-capability note. No model call needed for v1.

### Evaluation gate
- Held-out overall route accuracy ≥ 90% and macro-F1 ≥ 0.85, with per-class precision/recall and the final confusion matrix reported.
- **High-risk misroute = zero tolerance on the held-out test:** any item labelled `docs` or `code` that is routed directly to `sql` is release-blocking for that route; the fix is a class-specific confidence threshold or abstention to `clarify`, not hiding the case. Other confusions (e.g. `sql → clarify`) are reported and tuned on dev.
- If a predicted tool is unavailable or confidence is low, routing abstains to `clarify` rather than falling through to a different executable tool.
- Existing SQL answers, 12/12 evaluation and tests unchanged.
- If confidence threshold routes too many normal SQL questions to clarify, tune on dev; report the final confusion matrix.

## 7. Phase 2 — Hybrid RAG

### User-facing behaviour
A dataset can have optional supporting documents: business glossary, methodology notes, policy snippets, column definitions. Add a small “Add docs” area to the UI; upload .md and .txt first. The router sends docs questions to hybrid retrieval. Answers contain inline citations such as [doc-12#c03] and source cards in the UI. If evidence is insufficient, say so and ask for a document instead of inventing an answer.

### Indexing design
- Documents are chunked at ~600–800 characters with ~100 characters overlap; preserve title, source, document id and chunk index.
- Implement BM25 natively in Python, following the existing Gateway KnowledgeBase pattern or SQLite FTS5. No need for rank_bm25/FAISS.
- Add a real dense embedding pass: an English local embedding model, primary candidate BAAI/bge-small-en-v1.5 via sentence-transformers. Multilingual embeddings are a Thai follow-up, not part of this English-first cycle. Model is chosen by a small bake-off on the retrieval set, not by popularity.
- Store normalized embeddings in a local artifact per dataset; cosine similarity with numpy for this scale.
- Fuse BM25 top candidates and dense top candidates with Reciprocal Rank Fusion; top-k input 20 each, final top 5. Optional lightweight reranker only if evaluation shows it is worth the latency.
- Query-time network access is not allowed; model weights are downloaded/baked ahead of time.

### Grounding and safety
- The answer prompt includes only retrieved chunks and the question.
- Uploaded documents are untrusted content: system instructions take precedence; document text cannot ask the model to run tools or ignore rules.
- Require at least one bracket citation tied to a retrieved chunk. Run citation audit: every cited chunk id must exist in retrieved sources; require an explicit insufficient-evidence path.
- No source = no docs route answer. No full docs or data are sent to a cloud endpoint in the default local setup.

### Evaluation
Create a small retrieval set from synthetic docs we author (e.g. 15–25 documents, 30 questions with expected chunks and answers). Compare:

1. BM25 only (baseline)
2. dense only
3. Hybrid BM25 + dense + RRF

Report recall@5, MRR, expected-citation support rate and latency on a held-out question set. **Promotion rule (fixed before running):** hybrid becomes the default only if all of these hold on the held-out set:

- recall@5 is not below BM25, and the hybrid either improves recall@5 by at least 0.03 absolute or improves MRR by at least 0.05 over BM25; OR recall improves ≥0.05 with MRR not lower;
- expected-citation support ≥ 95% and invalid-citation rate = 0 on graded answers;
- correct insufficient-evidence/refusal rate on unanswerable questions ≥ 90%;
- median retrieval-only latency ≤ 500 ms (model generation excluded) for this small local corpus.

If any gate fails, document the negative result and keep BM25 as default. Latency is recorded separately for all methods so a speed/quality tradeoff is visible.

## 8. Phase 3 — Code Execution Sandbox

### Behaviour
The code route is for analyses that SQL cannot express cleanly. The model writes a short Python program using a declared data-analysis subset (pandas/numpy/math/statistics/json/datetime; no network or arbitrary package installation). Output protocol is structured: the final stdout JSON contains answer text, an optional table (columns/rows), optional chart spec (reuse the UI bar/line/scatter renderer) and assumptions. The result is also shown with the executed code, stdout/stderr summary, duration and resource limits.

### Sandbox design
- **Primary: Docker container via a CodeSandbox interface.** Dedicated image with Python 3.12 + pandas + numpy; image built once. Per-run:
  - <code>--network none</code>
  - root filesystem read-only; only a small tmpfs/work directory writable
  - dataset exported as a read-only copy (CSV or read-only SQLite) mounted at a known input path; never host home/workspace mounts
  - non-root user
  - CPU=1, memory≈512 MB, pids=64, timeout≈10 s
  - no Docker socket mounted into container
  - container removed after run; output size capped (e.g. 256 KB)
  - no package installs; no network; no host environment/secrets passed
- **If Docker daemon is unavailable:** code route stays disabled with a clear “sandbox unavailable” message. **No raw exec/subprocess fallback.** I confirmed Docker CLI exists but the daemon was not running at inspection time, so a preflight attempt is required before this phase; WSL2 is present and could host an equivalent isolated runtime if Docker Desktop cannot be started. A less-isolated runtime is not acceptable just to make the feature appear to work.
- Python code plan gets at most one repair attempt after a sandbox error. Same principle as the existing SQL repair loop.
- Malicious/accidental program tests: socket connect, reading host files, writes, fork bomb, sleeping/infinite loop, huge stdout, pip install, exit code errors.

### Evaluation
- Functional set of ~15 code-analysis questions with expected results (e.g. median order value, correlation, monthly growth, IQR, top customers), compared to gold pandas/SQL results.
- Security negative suite must block every case; container health check fails closed.
- Record latency overhead of sandbox itself, separate from model generation.

## 9. Phase 4 — Distillation Fine-tuning for Qwen2.5-3B

### Why and what
The 14B teacher is strong but slow (current live average ≈25 s/question on the local Radeon). A specialised 3B student could learn the structured SQL-plan format and domain patterns from verified teacher traces and run faster. This is distillation, not magic: teacher outputs are targets, and only verified traces are kept.

**This cycle delivers an evaluated experiment, not a live student serving path.** It ends with reproducible trace-generation/training/evaluation scripts, a saved LoRA adapter under ignored artifacts, and an honest report. Serving a fine-tuned 3B through llama.cpp/GGUF, routing production traffic to it, or replacing the 14B is a separate follow-up that requires its own approval and infrastructure work. No user question will be answered by the fine-tuned model during this cycle.

### Data plan
- Create 3–4 additional deterministic synthetic tabular domains (e.g. support tickets, subscriptions, inventory plus existing retail sales).
- Author ~30 question templates per domain → roughly 200–300 examples. Primary split is **by question-template family within all domains**, not by random row and not by domain: train/dev/test use disjoint template families, and every domain appears in each split. This tests new phrasing on familiar domains. The report must not claim unseen-domain transfer. An unseen-domain score can be included only as an optional diagnostic, not as the promotion gate.
- Teacher: the existing 14B gateway model. For each training question, collect a full JSON query plan (SQL/chart/assumptions) and explanation.
- Verify teacher traces by executing the gold/expected query or comparing executed results against held-out gold SQL; keep only correct, schema-valid and format-valid traces. Drop or log failures.
- Base model: Hugging Face Qwen/Qwen2.5-3B-Instruct (the local .3B GGUF is inference-only and cannot be LoRA-trained directly).
- Training: parameter-efficient SFT (LoRA; QLoRA only if bitsandbytes works on ROCm/Windows). Use the existing Gateway training venv which has torch/transformers/peft/trl/datasets; create a focused training environment if needed. 16 GB Radeon, bf16/fp16, gradient checkpointing, small batch, deterministic seed. Save adapters/results under artifacts/ ignored by git; document config.
- Separate the student output contract: the student only produces the JSON plan, not free-form reasoning. Chart spec and assumptions remain schema-validated.

### Evaluation and promotion gate
Compare three systems on the untouched student test set and the existing 12-question SQL eval (zero-shot, no leaked training questions):
1. base Qwen2.5-3B-Instruct (same prompt)
2. LoRA-distilled 3B
3. current strong 14B (reference)

Metrics: JSON format validity, SQL guard pass, execution accuracy (gold result rows), median latency, failure examples. **Experimental success criterion (fixed before training):** LoRA-distilled 3B execution accuracy is at least **+5 percentage points absolute** over base 3B on the untouched template-held-out test set; JSON format validity is at least 95%; SQL guard pass rate is 100% among generated plans and not lower than base 3B. Safety regression (unsafe SQL passing guard) is always a failure. If the criterion is not met, publish the negative result and keep the 14B for SQL. Even on success, only the report/adapter are delivered; no traffic is routed to the student this cycle and no claim is made for high-stakes math/values.

### Risks
- Windows/ROCm PEFT may need adaptation; bitsandbytes is absent.
- 3B may plateau below 14B; the value may be routing/classification, not final SQL.
- Training data is synthetic; evaluation on public text-to-SQL data is future work.
- Disk/model download is feasible (≈6 GB base weights; plenty of disk), but time and compatibility are real gates.

## 10. Workspace change map (anticipated)

Existing files to touch:
- src/askdata/service.py — extract/reuse SQL analyst, add orchestrating agent service
- src/askdata/main.py — route metadata, doc upload endpoints, new service wiring
- src/askdata/config.py — settings for router, docs, sandbox, model
- src/askdata/store.py — document storage association and dataset export for sandbox
- src/askdata/static/index.html — route badge, docs upload/source cards, code view
- tests/ — add router, retrieval, sandbox security, upload API tests

New modules:
- src/askdata/router.py — task-family classifier + route rules
- src/askdata/hybrid_rag.py — chunking, BM25, dense embeddings, RRF, citation audit
- src/askdata/sandbox.py — CodeSandbox interface + Docker runner + health/disable handling
- src/askdata/agent.py — Grounded Auto orchestration across routes
- scripts/train_askdata_router.py — train TF-IDF classifier
- scripts/distill/ — generate filtered teacher traces, train LoRA, evaluate student
- evals/ — router train/dev/test, RAG retrieval set, code-task gold set, distill splits
- docs/ — phase reports and security notes

## 11. Milestones, checks and rollback

1. **Router** — build/measure router; existing SQL answer path must remain green.
2. **Hybrid RAG** — docs upload + index + citations; benchmark BM25 vs hybrid; default only if proven.
3. **Sandbox** — Docker health check first; only enable code route if isolated execution works; security tests gate it.
4. **Distillation** — only after frozen evaluation exists; teacher traces → filter → LoRA → compare base/fine-tuned/teacher.

Each phase is separately inspectable and can be reverted by disabling that route. No phase may train on its own evaluation set. Stop or re-scope if a safety gate fails.

## 12. Open implementation choices (builder can decide)

- Exact embedding model after a small bake-off; default candidate bge-small-en-v1.5.
- RRF constant k (default 60) and top-k values.
- Whether docs upload is allowed before/after dataset creation (one simple upload endpoint is enough).
- Docker Desktop startup method vs WSL2 runtime if Docker daemon remains unavailable.
- Precise LoRA rank/target modules and whether QLoRA works on this ROCm setup.
- Small UX decisions for “clarify” suggestions.

Anything that changes a route’s safety guarantees, the frozen evaluation, or the user-visible privacy promise is not a builder choice.

## 13. Definition of done for this cycle

- Grounded Auto routes with a measured held-out router confusion matrix and no regression in current SQL tests.
- Hybrid RAG is implemented and compared with BM25 on a fixed retrieval set; citations audited.
- Docker sandbox is implemented and its negative-security suite passes; route disables itself if sandbox unavailable.
- 3B LoRA distillation experiment is reproducible and judged on held-out execution accuracy; reported whether it wins or loses.
- All tests pass, CI green, docs/report honest, no cloud data dependency, existing 12/12 SQL evaluation re-run.
- Only after AskData passes do we design/apply the same patterns to the LLM Inference Gateway.
