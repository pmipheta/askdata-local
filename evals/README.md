# Evaluation

AskData Local measures **execution accuracy**: does the system's executed SQL return the same rows as a gold SQL query?

## Dataset

- File: [questions.jsonl](questions.jsonl)
- 12 questions over the deterministic 192-row retail sales sample
- Topics: aggregation, filtering, ranking, dates, averages, quarterly growth, top-N and time series
- Each item contains a question, gold SQL and whether row order matters

## Scoring

The grader in src/askdata/evaluation.py ignores column aliases, compares numbers with tolerance 0.02 and row order according to each question. SQL safety is scored separately by tests: destructive statements, file functions and extra statements must be rejected.

## Run live

Requires the local model gateway on port 8000:

~~~powershell
.\.venv\Scripts\python.exe scripts\run_eval.py
~~~

This creates output in reports/eval_results.jsonl and reports/eval_summary.json. The evaluation client sends x-gateway-no-cache: true so identical demo questions do not reuse cached answers, and records latency, attempts, SQL, expected rows and actual rows for each question.

## Run deterministic tests

~~~powershell
.\.venv\Scripts\python.exe -m pytest -q
~~~
