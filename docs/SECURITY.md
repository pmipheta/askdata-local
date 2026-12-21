# Security model

AskData Local is a local-first application. It is not a public multi-user service. The main risk is model-generated SQL, so SQL is handled in layers.

## Input boundaries

- Uploaded filename: reduced with Path(filename).name and limited to 120 characters, used only for display.
- Dataset id: generated server-side as uuid4().hex and validated with ^[a-f0-9]{32}$ before being used in a filesystem path.
- CSV size: capped by ASKDATA_MAX_UPLOAD_MB (default 5 MB).
- CSV rows and columns: capped at 250,000 and 200.
- Question: required, trimmed, max 2,000 characters.
- Request bodies: Pydantic models reject unknown extra fields.

## SQL defence in depth

1. **Prompt boundary** — the model only receives schema metadata and four sample rows, never the full dataset.
2. **Parse** — sqlglot parses exactly one statement.
3. **Allowlist query shape** — root must be SELECT or UNION.
4. **Deny AST nodes/functions** — DML/DDL, transaction/command nodes, file-reading functions and table functions such as read_csv/read_parquet are rejected.
5. **Keyword deny list** — ATTACH, DETACH, PRAGMA, VACUUM, REINDEX, load_extension, writefile, readfile are rejected before parse.
6. **Read-only database** — SQLite is opened with URI mode=ro.
7. **Authorizer** — SQLite permits only SELECT/READ/FUNCTION operations; reads are limited to table data; dangerous functions are denied; writes and temporary objects are denied.
8. **Progress handler** — a deadline interrupts long-running queries.
9. **Bounded result** — fetchmany(max_rows + 1) truncates output; default max is 200 rows.
10. **Repair bound** — at most two planning attempts. A failed validation or execution never bypasses the guard.

The sqlglot check and SQLite authorizer are deliberately redundant. One catches unsafe intent early; the other enforces it at execution time.

## Known limitations

- A permitted SELECT can still be expensive within the time limit; the app is not running arbitrary untrusted public workloads.
- An empty/oversized SQLite file is prevented by upload limits, not by disk quotas.
- Local privacy claim holds only while the gateway is local. A remote gateway receives schema metadata and sample rows.
- No login or tenant isolation exists. Do not expose this app publicly without a reverse proxy, authentication and TLS.

## Reporting security issues

Please do not open a public issue for a vulnerability. Contact the repository owner privately.


## Agentic update — router, Hybrid RAG and Docker sandbox

- Grounded Auto routing uses a local classifier and abstains to clarify for low confidence or unavailable tools. It never falls through to SQL for docs/code predictions.
- Uploaded docs are untrusted quoted evidence. Prompts explicitly ignore instructions inside document text; answers require valid retrieved chunk IDs and otherwise one repair/refusal.
- Document IDs/chunk IDs are server-generated; only .md/.markdown/.txt up to max_document_bytes are accepted; document count is capped.
- Model Python runs only in DockerCodeSandbox: --network none, --read-only, read-only temp CSV mount, tmpfs /tmp, uid/gid 65534, cap-drop ALL, no-new-privileges, CPU/memory/pids/time/output caps. If Docker/image/health is unavailable the code route disables itself; no raw exec/subprocess fallback.
- Docker socket is never mounted into the sandbox. Containers are removed after run/timeout.
- The 3B distillation evaluation is offline only; no user question is routed to the student model this cycle.
