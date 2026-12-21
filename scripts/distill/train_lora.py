"""LoRA fine-tune Qwen2.5-3B-Instruct on verified teacher JSON-plan traces.
Run with the gateway training venv (torch ROCm, transformers, peft, trl, datasets).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ADAPTER = ROOT / "artifacts" / "distill3b" / "adapter"
CACHE = ROOT / "artifacts" / "hf_cache_distill"
MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"


def main() -> int:
    import torch
    from common import load_domain_contexts, messages_for, read_jsonl
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq, Trainer, TrainingArguments

    os.environ.setdefault("HF_HOME", str(ROOT / "artifacts" / "hf_cache_distill"))
    contexts = load_domain_contexts()
    rows = read_jsonl(ROOT / "evals" / "distill" / "train_verified.jsonl")
    if not rows:
        raise SystemExit("No verified training traces.")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, cache_dir=str(CACHE), use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    class TraceDataset(torch.utils.data.Dataset):
        def __init__(self):
            self.items = []
            for row in rows:
                messages = messages_for(row["domain"], row["question"], contexts)
                prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                target = row["target_json"] + (tokenizer.eos_token or "")
                p = tokenizer(prompt, add_special_tokens=False, truncation=True, max_length=900)
                t = tokenizer(target, add_special_tokens=False, truncation=True, max_length=350)
                input_ids = p["input_ids"] + t["input_ids"]
                labels = [-100] * len(p["input_ids"]) + t["input_ids"]
                self.items.append({"input_ids": input_ids, "attention_mask": [1] * len(input_ids), "labels": labels})
        def __len__(self): return len(self.items)
        def __getitem__(self, index): return self.items[index]

    bf16 = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    dtype = torch.bfloat16 if bf16 else torch.float16
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, cache_dir=str(CACHE), torch_dtype=dtype,
                                                  low_cpu_mem_usage=True, device_map={"": "cuda"})
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    args = TrainingArguments(output_dir=str(ADAPTER), num_train_epochs=2, per_device_train_batch_size=1,
                             gradient_accumulation_steps=4, learning_rate=2e-4, logging_steps=1,
                             save_strategy="no", report_to="none", optim="adamw_torch", max_grad_norm=0.3,
                             dataloader_pin_memory=False, bf16=bf16, fp16=not bf16, seed=42)
    trainer = Trainer(model=model, args=args, train_dataset=TraceDataset(),
                      data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100))
    result = trainer.train()
    ADAPTER.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ADAPTER))
    summary = {"model": MODEL_NAME, "base_model": MODEL_NAME, "lora": {"r": 16, "alpha": 32, "dropout": 0.05,
               "target_modules": ["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]},
               "train_rows": len(rows), "epochs": 2, "batch": 1, "grad_accum": 4, "bf16": bf16,
               "train_loss": getattr(result, "training_loss", None), "adapter": str(ADAPTER)}
    (ROOT / "artifacts" / "distill3b" / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
