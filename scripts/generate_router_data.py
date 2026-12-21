"""Generate held-out-template router data for AskData Grounded Auto."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "evals"

SLOTS = {
    "dim": ["region", "category", "customer_segment", "channel"],
    "measure": ["revenue", "units", "order_value", "discount_amount", "shipping_cost"],
    "measure2": ["units", "discount_amount", "order_value", "shipping_cost", "revenue"],
    "entity": ["orders", "customers", "products", "tickets"],
    "period": ["Q1", "Q2", "March 2024", "last month", "2024"],
    "value": ["North", "South", "Enterprise", "Online", "Store", "Furniture", "Electronics"],
    "term": ["net revenue", "active customer", "fulfilled order", "gross margin", "churn"],
    "metric": ["revenue", "average order value", "monthly growth", "gross margin", "conversion rate", "net sales"],
    "event": ["customer refund", "late delivery", "duplicate order", "subscription cancellation", "chargeback"],
    "action": ["refunding an order", "cancelling a subscription", "counting a returned item", "recording a discount", "deleting inactive customers"],
    "obj": ["this", "the data", "the numbers", "this dataset"],
}

TEMPLATES = {
    "sql": {
        "train": [
            "What is the total {measure} by {dim}?",
            "Which {dim} has the highest {measure}?",
            "Show the top {n} {entity} by {measure}.",
            "How many {entity} are there for each {dim}?",
            "What was the average {measure} in {period}?",
            "Compare {measure} across {dim}.",
            "Show monthly {measure} over time.",
            "What percentage of {measure} comes from each {dim}?",
        ],
        "dev": [
            "Break down {measure} by {dim}.",
            "Give me the count of {entity} for each {dim}.",
            "Which {dim} has the most {entity}?",
            "Rank {dim} by total {measure}.",
        ],
        "test": [
            "Could you show {measure} grouped by {dim}?",
            "Find the {dim} with the largest share of {measure}.",
            "How many rows have {dim} equal to {value}?",
            "What does {measure} look like by {dim} for {period}?",
        ],
    },
    "docs": {
        "train": [
            "According to the glossary, what does {term} mean?",
            "How is {metric} defined in the data dictionary?",
            "Which business rule applies to {event}?",
            "Where is the {term} policy documented?",
            "Does the handbook allow {action}?",
            "What counts as {metric} according to the definitions?",
            "Explain the methodology for calculating {metric}.",
            "What does the documentation say about {term}?",
        ],
        "dev": [
            "In the uploaded notes, how should I interpret {term}?",
            "What is the official definition of {metric}?",
            "Tell me what the handbook says about {event}.",
            "Is there a written rule about {action}?",
        ],
        "test": [
            "What exactly is meant by {term} here?",
            "According to our notes, how should {metric} be measured?",
            "Quote the policy that covers {event}.",
            "Where can I find the documented definition of {term}?",
        ],
    },
    "code": {
        "train": [
            "Use pandas to calculate the correlation between {measure} and {measure2}.",
            "Write Python code to compute the median {measure} after removing outliers.",
            "Calculate the interquartile range of {measure} with a custom script.",
            "Run a Python analysis of a rolling 30-day average of {measure}.",
            "Use numpy to find the standard deviation of {measure}.",
            "Write a script to flag anomalies in {measure} with the IQR method.",
            "Use pandas to calculate a weighted average of {measure}.",
            "Run code to compute the skewness of {measure}.",
        ],
        "dev": [
            "Compute the correlation matrix for all numeric columns in {obj} using Python.",
            "Fit a simple linear regression with scikit-learn on {measure} and report R-squared.",
            "Apply a custom function to every row of {obj} and return the result with pandas.",
            "Use numpy to calculate the 95th percentile of {measure}.",
        ],
        "test": [
            "Perform a t-test between {value} and {value2} groups using Python.",
            "Write a script that computes the Sharpe ratio from {measure}.",
            "Run a Monte Carlo simulation on {measure} in Python.",
            "Implement K-means clustering on {dim} with a custom script.",
        ],
    },
    "clarify": {
        "train": [
            "Analyze {obj} for me.",
            "What do you think about {obj}?",
            "Tell me something interesting about {obj}.",
            "Is {obj} good or bad?",
            "Why is {obj} like this?",
            "Show me insights about {obj}.",
            "What should I do about {obj}?",
            "Can you help me with {obj}?",
        ],
        "dev": [
            "Explain {obj} to me.",
            "Is {obj} okay?",
            "Give me recommendations about {obj}.",
            "Find the problem in {obj}.",
        ],
        "test": [
            "Make {obj} better.",
            "What is your opinion on {obj}?",
            "Any thoughts about {obj}?",
            "Should I be worried about {obj}?",
        ],
    },
}


def generate() -> dict[str, list[dict]]:
    out = {s: [] for s in ("train", "dev", "test")}
    counts = {s: 0 for s in out}
    for label, by_split in TEMPLATES.items():
        for split, templates in by_split.items():
            for t_index, template in enumerate(templates):
                family = f"{label}_{split}_{t_index + 1}"
                if label == "sql":
                    slots = dict(SLOTS, n=["3", "5", "10", "4"][t_index % 4])
                elif label == "code":
                    slots = dict(SLOTS, value2=["South", "Online", "Furniture", "Q2"][t_index % 4])
                else:
                    slots = SLOTS
                # Four deterministic variants per templated family, except no-slot dev/test code rows.
                variants = 4 if any("{" + key + "}" in template for key in SLOTS) else 1
                for v in range(variants):
                    values = {}
                    for key in set(k for k in slots if "{" + k + "}" in template):
                        options = slots[key]
                        values[key] = options[(t_index * 3 + v) % len(options)] if key not in {"n"} else options[v % len(options)]
                    text = template.format(**values)
                    if not any("{" in template for _ in [0]):
                        # ensure no-slot templates still get distinct surface forms
                        endings = ["", " Please answer briefly.", " In this dataset.", " I need a quick result."]
                        text = text.rstrip(".") + endings[v] + "."
                    counts[split] += 1
                    out[split].append({
                        "id": f"{split}-{label}-{counts[split]:03d}",
                        "text": text,
                        "label": label,
                        "template_family": family,
                        "split": split,
                    })
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    data = generate()
    for split, rows in data.items():
        path = OUT / f"router_{split}.jsonl"
        path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")
        print(split, len(rows), {label: sum(1 for row in rows if row["label"] == label) for label in TEMPLATES})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
