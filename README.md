# AskData Local

[![CI](https://github.com/pmipheta/askdata-local/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/pmipheta/askdata-local/actions/workflows/ci.yml)

**A private AI data analyst for CSV and other tabular files** (CSV, TSV, JSON, JSONL, XLSX). Upload a spreadsheet, ask a question in plain English, and get the exact SQL that was run, a result table, a chart, an explanation and follow-up answers.

Built with FastAPI, SQLite, sqlglot and a local Qwen2.5 model through the sibling LLM Inference Gateway. The browser UI is a colourful, zero-build single page with inline charts and no data leaving your machine when the gateway is local.

## Agentic Data Analyst upgrade (2026-12-21)

AskData now routes questions through **Grounded Auto** and adds two new tools beside safe SQL.

- **Grounded Auto router:** local TF-IDF + logistic regression chooses sql/docs/code/clarify; held-out 92.19% accuracy, macro-F1 0.9201, zero docs/code -> SQL high-risk misroutes; abstains on low confidence or unavailable tools.
- **Hybrid RAG:** upload .md/.txt/.pdf docs via the sidebar or /api/datasets/{id}/documents (PDFs need selectable text; image-only scans need OCR). BM25 + local BAAI/bge-small-en-v1.5 embeddings + reciprocal rank fusion. Retrieval recall@5 100% vs 93.3% BM25; live citations 30/30 with mandatory verbatim evidence quotes, invalid citations 0, unanswerable refusal 4/4. Citation audit and honest refusals included.
- **Docker Code Execution Sandbox:** model-written pandas/numpy analyses run only in an isolated container (no network, read-only rootfs, read-only CSV mount, 512MB/1CPU/64pids/10s limits, output cap). Unavailable Docker => code route abstains to clarify; no raw exec fallback. Build image: docker build -t askdata-sandbox:py312 docker/sandbox.
- **3B distillation experiment:** 4 synthetic domains, 96 verified 14B teacher traces, Qwen2.5-3B-Instruct LoRA (r=16, 2 epochs, train loss 0.2530). On 16 held-out template questions: base 3B 13/16 (81.25%) -> LoRA 3B 16/16 (100%) with 16/16 format valid and guard pass; 14B reference 15/16. Evaluation-only caveat: tiny synthetic held-out set, slower than base, no traffic routed to the student this cycle.
- **Reports:** reports/router_metrics.json, reports/retrieval_metrics.json, reports/rag_answer_metrics.json, reports/distill_metrics.json, reports/distill_trace_report.json.
- Full write-up: [docs/AGENTIC_ANALYST.md](docs/AGENTIC_ANALYST.md).

Requires optional local embeddings: install with pip install -e ".[dev,rag]". Docker Desktop must be running and the sandbox image built for the code route. If Docker/image is unavailable the code route asks for clarification; if documents are missing the docs route asks for clarification. An embedding-model outage currently returns an actionable error rather than silently inventing an answer.

![AskData Local browser UI](docs/screenshots/app.png)

## Why it is interesting

Most "chat with CSV" demos let a model write arbitrary Python and hope for the best. AskData Local treats the model as an untrusted query planner:

- the model sees **schema + a few sample rows**, not the entire dataset
- it returns structured JSON with **SQL, chart spec and assumptions**
- a **sqlglot parser** permits only one <code>SELECT</code> / <code>WITH ... SELECT</code>
- SQLite is opened with <code>mode=ro</code>, an **authorizer** limits reads to the uploaded table and a progress handler enforces a timeout
- results are capped, every answer shows the exact SQL, and invalid SQL gets **one repair attempt**
- a separate explanation call is grounded in the actual result rows
- follow-up questions reuse bounded conversation history

The UI uses bright editorial colours (lavender paper, cobalt sidebar, yellow hero, orange/pink/lime accents), large Bricolage Grotesque headings and hand-drawn-style canvas charts.

## One-command start

From askdata-local (with the sibling llm-inference-gateway and a Python 3.11+ venv installed):

```powershell
.\start.ps1
```

The script starts the 14B Gateway if needed, starts AskData on port 8010, builds the optional Docker sandbox image on first use, waits for health, prints both URLs and opens the browser. Use `-NoBrowser` in automation or headless sessions. AskData answers now include Copy answer, Save analysis (local browser history of up to 8 analyses), Export CSV and Download PNG for charts.

## Architecture

![AskData Local architecture](docs/diagrams/architecture.png)

Editable diagram source: [docs/diagrams/architecture.html](docs/diagrams/architecture.html)

The browser talks to FastAPI on port 8010. Uploaded data files (CSV, TSV, JSON, JSONL, XLSX) become a local SQLite database plus schema metadata. For each question, AskService sends a compact schema prompt to the local LLM gateway, validates the returned SQL through SQL Guard, executes it read-only, then asks the model to explain only the returned rows.

## What you can do

- Drag and drop a data file: CSV, TSV, JSON, JSONL or XLSX (max 5 MB, 250,000 rows, 200 columns)
- No file? Ask a general question in the chat box — needs no dataset; for CSV/data questions, load the sample or upload a file first.
- Load a deterministic 192-row retail sales sample with one click
- Ask questions such as *“Which region grew fastest from Q1 to Q2?”*
- Get a plain-English answer, a result table, a bar/line/scatter chart and visible assumptions
- Expand “Inspect safe SQL query” and copy the exact SQL
- Ask follow-up questions that remember the previous few turns
- Start a new conversation without re-uploading the dataset

## Quick start

Prerequisites: Python 3.11+ and a running OpenAI-compatible LLM gateway. This project was developed with the local [LLM Inference Gateway](https://github.com/pmipheta/llm-inference-gateway) on port 8000 backing Qwen2.5-14B on an AMD Radeon.

~~~powershell
cd C:\Users\computer\Documents\deepseek-harness\default-workspace\askdata-local

python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,rag]"

# Start the sibling model gateway first (strong-only 14B mode)
powershell -ExecutionPolicy Bypass -File ..\llm-inference-gateway\scripts\start_strong_only_product.ps1

# Optional code route: start Docker Desktop and build the isolated image once
docker build -t askdata-sandbox:py312 docker/sandbox

# Start AskData Local
.\.venv\Scripts\python.exe -m uvicorn askdata.main:app --host 127.0.0.1 --port 8010
~~~

Open <http://127.0.0.1:8010>. Click **Load sample sales data** and try a suggested question.

### Environment

| Variable | Default | Meaning |
|---|---|---|
| ASKDATA_GATEWAY_URL | http://127.0.0.1:8000/v1 | OpenAI-compatible chat base URL |
| ASKDATA_MODEL | auto | Model name sent to the gateway; auto routes to strong |
| ASKDATA_DATA_DIR | data/datasets | Where uploaded SQLite datasets and metadata live |
| ASKDATA_MAX_UPLOAD_MB | 5 | Upload limit |
| ASKDATA_QUERY_TIMEOUT_MS | 2000 | Read-only query timeout |
| ASKDATA_MAX_RESULT_ROWS | 200 | Maximum returned rows |
| ASKDATA_LLM_TIMEOUT_S | 180 | Gateway request timeout |

The gateway runs on your machine in the default setup. If you point <code>ASKDATA_GATEWAY_URL</code> at a cloud provider, the schema and sample rows leave your machine, so privacy then depends on that provider.

## Using the CLI

The package also installs a CLI:

~~~powershell
.\.venv\Scripts\python.exe -m askdata.cli demo "Which product category had the highest total revenue in 2024?"
.\.venv\Scripts\python.exe -m askdata.cli upload path\to\data.csv
.\.venv\Scripts\python.exe -m askdata.cli ask <dataset_id> "Show total revenue by region."
~~~

The installed console script is <code>askdata</code> inside the virtual environment.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | / | Browser UI |
| GET | /health | Service status and configured model |
| GET | /api/sandbox/health | Docker code-execution sandbox availability |
| GET | /api/demo | Sample dataset metadata and suggested questions |
| POST | /api/chat | General chat without a dataset |
| POST | /api/datasets | Upload a multipart data file (CSV, TSV, JSON, JSONL, XLSX) as <code>file</code> |
| POST | /api/datasets/sample | Load the deterministic retail sales example |
| GET | /api/datasets/{id} | Dataset metadata, preview and suggestions |
| POST | /api/datasets/{id}/documents | Upload a <code>.md</code>, <code>.txt</code> or <code>.pdf</code> document for hybrid RAG |
| GET | /api/datasets/{id}/documents | List the dataset's RAG documents |
| POST | /api/datasets/{id}/ask | Ask a question; returns answer, SQL, table, chart, assumptions, route and sources |
| POST | /api/conversations/clear | Forget bounded conversation history by conversation_id |

Ask request example:

~~~json
{"question": "Show total revenue by region.", "conversation_id": null}
~~~

Interactive OpenAPI docs are at <http://127.0.0.1:8010/docs>.

## How a question becomes an answer

1. **Upload** — pandas reads the uploaded file (CSV, TSV, JSON, JSONL or XLSX), column names are normalised, types are inferred, and the data is written to a local SQLite table named <code>data</code>.
2. **Schema context** — metadata includes columns, types, ranges, missing/distinct counts, a few example values and four sample rows.
3. **Plan** — AskService sends a system prompt and schema to the gateway and requests ONLY JSON: <code>sql</code>, <code>chart</code>, <code>assumptions</code>.
4. **Validate and execute** — sqlglot ensures a single read-only SELECT/UNION and denies dangerous nodes/functions. SQLite read-only mode + authorizer + timeout + row cap protect execution.
5. **Repair** — if parsing, validation or execution fails, the error is fed back once for a corrected query.
6. **Explain** — a second model call receives the question, SQL, column names and result rows and produces a grounded answer. If that call fails, the query result is still returned with a summary.
7. **Follow-up** — the last three turns (question, SQL, answer, columns) are included only when a conversation id is reused.

## Safety model

- Only a single <code>SELECT</code> / <code>UNION</code> statement is allowed.
- Write/DDL operations and multiple statements are rejected before touching the database.
- <code>PRAGMA</code>, <code>ATTACH</code>, <code>DETACH</code>, <code>VACUUM</code>, file-reading functions and extension loading are denied by keyword, AST inspection and SQLite authorizer.
- The database is opened with <code>mode=ro</code>, reads are limited to table <code>data</code>, and queries run with a deadline and <= 200 returned rows.
- Dataset ids are validated as 32 hex characters; uploaded filenames are reduced to a base name.
- The model never receives full tables. Only schema metadata and at most four sample rows are sent.
- The browser renders model and CSV text with <code>textContent</code> to avoid HTML injection.

More detail: [docs/SECURITY.md](docs/SECURITY.md).

## Evaluation

A fixed 12-question evaluation on the sample retail dataset compares the executed SQL result rows against gold SQL result rows (column aliases ignored, row order set per question, numeric tolerance 0.02). See [evals/questions.jsonl](evals/questions.jsonl) and [reports/README.md](reports/README.md).

**Live result: 12/12 correct (100%)**, zero errors, all first-attempt queries, average latency **24.8 s** per question on the local Qwen2.5 14B model. The set is small and synthetic, so this is a sanity benchmark for the demo dataset — not a claim of general text-to-SQL accuracy.

## Tests and CI

**182 tests** are collected: 175 pass locally without a GPU, while 7 real-Docker sandbox integration tests auto-skip unless the sandbox image and Docker access are available. Tests cover CSV/TSV/JSON/JSONL/XLSX type inference and upload failures, PDF document extraction, general chat without a dataset, path safety, SQL validation and authorizer bypass attempts, Grounded Auto routing/abstention, Hybrid RAG retrieval/citations/refusal, Docker sandbox policy, code-route repair, result grading, LLM JSON extraction, FastAPI endpoints and leakage-free distillation splits.

~~~powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check src tests scripts
~~~

GitHub Actions runs Python 3.13, installs the project, runs Ruff and pytest.

## Limitations and future work

- One uploaded dataset file per dataset; no Parquet or external database connectors yet.
- SQLite is excellent for small/medium local data but not a warehouse.
- The model can still write a semantically wrong query; it is verified for safety, not correctness. The benchmark is small and uses a deterministic synthetic dataset.
- The bundled chart renderer supports simple bar, line and scatter charts only.
- Conversation history is in-memory and resets on restart.
- No user accounts, quotas or multi-tenant isolation; this is a local-first portfolio app.
- A production version would need authentication, HTTPS, persistent conversations, per-user stores, a stronger query governor and a reviewed deployment.

Potential next steps: DuckDB/Parquet support, read-only external database connectors, richer chart specs, saved dashboards and an evaluation set on public text-to-SQL data.

## Repository layout

~~~text
src/askdata/
  config.py        environment settings
  store.py         CSV → SQLite, schema inspection
  sql_guard.py     sqlglot validation + read-only executor
  llm.py           gateway client, JSON extraction
  service.py       plan → repair → execute → explain → follow-up
  evaluation.py    result-set grader
  main.py          FastAPI app
  cli.py           command line workflow
  static/          browser UI
tests/             182 tests (175 pass, 7 Docker integration auto-skipped without image)
evals/             12 gold questions
reports/           live model evaluation results
scripts/           sample generator and evaluation runner
docs/              diagrams, security notes, screenshots
sample_data/       retail_sales.csv demo
~~~

## License

MIT © 2026 pmipheta