"""Shared helpers for offline 3B distillation scripts."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from askdata.service import _plan_messages  # noqa: E402
from askdata.store import DatasetStore  # noqa: E402

DOMAINS = ("retail_sales", "support_tickets", "subscriptions", "inventory")


def load_domain_contexts():
    """Load deterministic schema/sample contexts from the CSV domains."""
    from dataclasses import replace

    from askdata.config import Settings

    settings = replace(Settings.from_env(), data_dir=ROOT / "artifacts" / "distill_prompt_datasets")
    store = DatasetStore(settings)
    contexts = {}
    for domain in DOMAINS:
        csv_path = ROOT / "evals" / "distill" / "domains" / f"{domain}.csv"
        dataset = store.create_from_csv_bytes(csv_path.name, csv_path.read_bytes())
        contexts[domain] = (store.load_metadata(dataset["id"]), store.sample_rows(dataset["id"], 4), store.db_path(dataset["id"]))
    return contexts


def messages_for(domain, question, contexts):
    meta, samples, _ = contexts[domain]
    return _plan_messages(meta, samples, [], question)


def read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
