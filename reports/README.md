# AskData Local — Evaluation Report

## Live run on the sample retail dataset

Frozen question set: evals/questions.jsonl (12 questions) over sample_data/retail_sales.csv (192 rows, Jan–Jun 2024).

| Metric | Result |
|---|---:|
| Questions | 12 |
| Correct result sets | **12 / 12** |
| Execution accuracy | **100%** |
| Answered with no runtime error | 12 |
| Errors | 0 |
| Planning attempts | all 1 (no repair needed) |
| Average latency | 24.8 s |
| Median latency | 23.9 s |
| Total wall time | 298 s |

**Model path:** local Qwen2.5-14B through the sibling LLM Inference Gateway at http://127.0.0.1:8000/v1 (model name auto maps to always-strong in strong-only mode). Cache was bypassed for every evaluation request via x-gateway-no-cache.

**Grader:** executed SQL result rows are compared with gold SQL result rows. Column aliases are ignored, numeric values are compared with tolerance 0.02, and row order is checked only where the question explicitly asks for ordering (top N or monthly trend).

Raw files:
- reports/eval_summary.json — aggregate metrics
- reports/eval_results.jsonl — per-question SQL, answers, actual/expected rows, chart type, assumptions, latency

## What this does and does not show

It demonstrates that the full pipeline works on a small, clean, known schema: schema context → model JSON plan → guarded SQL → exact result → grounded explanation → bar/line chart.

It does **not** prove general text-to-SQL accuracy: the sample is synthetic, the set has only 12 questions, and the dataset is small. The project intentionally reports this as a sanity benchmark. Future evaluation could use public text-to-SQL benchmarks, real messy CSV datasets and multiple model baselines.

## Reproduce

~~~powershell
.\.venv\Scripts\python.exe scripts\run_eval.py
~~~

Requires the local model gateway on port 8000. Tests and SQL safety checks do not require a GPU.
