"""Evaluate base Qwen2.5-3B-Instruct and LoRA-distilled 3B on held-out templates."""
from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ADAPTER = ROOT / "artifacts" / "distill3b" / "adapter"
CACHE = ROOT / "artifacts" / "hf_cache_distill"
MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"
TRACES = ROOT / "evals" / "distill" / "teacher_traces.jsonl"


def main() -> int:
    import torch
    from common import load_domain_contexts, messages_for, read_jsonl
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from askdata.evaluation import results_equal
    from askdata.llm import extract_json_object
    from askdata.sql_guard import execute_readonly, validate_sql

    rows = read_jsonl(TRACES)
    test_rows = [r for r in rows if r["split"] == "test"]
    contexts = load_domain_contexts()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, cache_dir=str(CACHE), use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    base = AutoModelForCausalLM.from_pretrained(MODEL_NAME, cache_dir=str(CACHE), torch_dtype=dtype,
                                                 low_cpu_mem_usage=True, device_map={"": "cuda"})
    base.eval()

    def run_suite(model, name):
        model.eval()
        details = []
        latencies = []
        for row in test_rows:
            messages = messages_for(row["domain"], row["question"], contexts)
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024).to("cuda")
            started = time.perf_counter()
            with torch.no_grad():
                ids = model.generate(**inputs, max_new_tokens=180, do_sample=False,
                                     pad_token_id=tokenizer.eos_token_id, eos_token_id=tokenizer.eos_token_id)
            elapsed = round((time.perf_counter() - started) * 1000, 1)
            latencies.append(elapsed)
            raw = tokenizer.decode(ids[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
            parsed = None
            format_valid = False
            guard_pass = False
            sql = ""
            correct = False
            error = None
            try:
                parsed = extract_json_object(raw)
                sql = str(parsed.get("sql", "")).strip()
                format_valid = bool(sql)
                if format_valid:
                    guard_pass = validate_sql(sql).valid
                    if guard_pass:
                        actual = execute_readonly(contexts[row["domain"]][2], sql, max_rows=500)
                        expected = execute_readonly(contexts[row["domain"]][2], row["gold_sql"], max_rows=500)
                        correct = results_equal(expected, actual, ordered=False)
            except Exception as exc:  # noqa: BLE001
                error = f"{type(exc).__name__}: {exc}"
            details.append({"id": row["id"], "domain": row["domain"], "question": row["question"],
                            "format_valid": format_valid, "guard_pass": guard_pass, "execution_correct": correct,
                            "sql": sql, "raw_output": raw[:600], "error": error, "latency_ms": elapsed})
        n = len(details)
        summary = {"n": n, "format_valid": sum(d["format_valid"] for d in details),
                   "guard_pass": sum(d["guard_pass"] for d in details),
                   "execution_correct": sum(d["execution_correct"] for d in details),
                   "format_validity": round(sum(d["format_valid"] for d in details) / n, 4) if n else 0,
                   "guard_pass_rate": round(sum(d["guard_pass"] for d in details) / n, 4) if n else 0,
                   "execution_accuracy": round(sum(d["execution_correct"] for d in details) / n, 4) if n else 0,
                   "median_latency_ms": round(statistics.median(latencies), 1) if latencies else 0,
                   "errors": [{"id": d["id"], "error": d["error"]} for d in details if d["error"]][:8],
                   "details": details}
        print(name, {k: summary[k] for k in ("n","format_valid","guard_pass","execution_correct","execution_accuracy","median_latency_ms")}, flush=True)
        return summary

    base_metrics = run_suite(base, "base3b")
    if not ADAPTER.exists():
        raise SystemExit(f"Adapter missing: {ADAPTER}")
    lora_model = PeftModel.from_pretrained(base, str(ADAPTER))
    lora_metrics = run_suite(lora_model, "lora3b")

    # Recompute the 14B reference on the same test prompts from its stored SQL.
    teacher = [r for r in rows if r["split"] == "test"]
    teacher_valid = teacher_guard = teacher_correct = 0
    for row in teacher:
        target = row.get("target")
        if not target or not target.get("sql"):
            continue
        teacher_valid += 1
        try:
            if not validate_sql(target["sql"]).valid:
                continue
            teacher_guard += 1
            actual = execute_readonly(contexts[row["domain"]][2], target["sql"], max_rows=500)
            expected = execute_readonly(contexts[row["domain"]][2], row["gold_sql"], max_rows=500)
            if results_equal(expected, actual, ordered=False):
                teacher_correct += 1
        except Exception:
            continue
    n = len(test_rows)
    teacher_metrics = {"n": n, "format_valid": teacher_valid, "guard_pass": teacher_guard,
                       "execution_correct": teacher_correct,
                       "format_validity": round(teacher_valid/n,4), "guard_pass_rate": round(teacher_guard/n,4),
                       "execution_accuracy": round(teacher_correct/n,4),
                       "median_latency_ms": round(statistics.median([r.get("teacher_latency_ms",0) for r in teacher]),1)}
    delta = round(lora_metrics["execution_accuracy"] - base_metrics["execution_accuracy"], 4)
    gates = {
        "execution_accuracy_gain>=0.05": delta >= 0.05,
        "lora_format_validity>=0.95": lora_metrics["format_validity"] >= 0.95,
        "lora_guard_pass_rate==1.0": lora_metrics["guard_pass_rate"] == 1.0,
        "guard_not_lower_than_base": lora_metrics["guard_pass_rate"] >= base_metrics["guard_pass_rate"],
    }
    report = {"student": MODEL_NAME, "train_rows": len([r for r in rows if r["split"] == "train" and r["verified"]]),
              "test_rows": n, "base_3b": {k:v for k,v in base_metrics.items() if k!="details"},
              "lora_3b": {k:v for k,v in lora_metrics.items() if k!="details"}, "teacher_14b": teacher_metrics,
              "delta_execution_accuracy": delta, "gates": gates, "experiment_success": all(gates.values()),
              "serving_decision": "evaluation-only this cycle; no traffic routed to the student",
              "base_details": base_metrics["details"], "lora_details": lora_metrics["details"]}
    out = ROOT / "reports" / "distill_metrics.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ["base_3b","lora_3b","teacher_14b","delta_execution_accuracy","gates","experiment_success","serving_decision"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
