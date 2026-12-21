"""Generate four deterministic domains and template-held-out SQL-plan distillation data."""

from __future__ import annotations

import csv
import json
import random
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "evals" / "distill"
DOMAINS = OUT / "domains"
OUT.mkdir(parents=True, exist_ok=True)
DOMAINS.mkdir(parents=True, exist_ok=True)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_support():
    rng = random.Random(101)
    priorities = ["Low", "Normal", "High", "Urgent"]
    teams = ["Billing", "Technical", "Account", "Shipping"]
    channels = ["Email", "Chat", "Phone"]
    segments = ["Consumer", "Small Business", "Enterprise"]
    rows = []
    for i in range(120):
        priority = priorities[i % 4]
        team = teams[(i * 3) % 4]
        rows.append(
            {
                "ticket_id": f"T-{2000 + i}",
                "created_date": f"2024-{(i % 6) + 1:02d}-{(i % 27) + 1:02d}",
                "priority": priority,
                "team": team,
                "channel": channels[(i * 2) % 3],
                "customer_segment": segments[(i + 1) % 3],
                "resolution_hours": round(
                    {"Low": 12, "Normal": 8, "High": 4, "Urgent": 1}[priority] * (0.6 + rng.random() * 1.2)
                    + rng.random() * 2,
                    2,
                ),
                "satisfaction": rng.randint(1, 5),
            }
        )
    return rows


def make_subs():
    rng = random.Random(202)
    plans = ["Starter", "Growth", "Scale"]
    regions = ["North", "South", "East", "West"]
    segments = ["Consumer", "Small Business", "Enterprise"]
    rows = []
    for i in range(120):
        plan = plans[i % 3]
        rows.append(
            {
                "subscription_id": f"S-{3000 + i}",
                "signup_date": f"2024-{(i % 6) + 1:02d}-{(i % 27) + 1:02d}",
                "plan": plan,
                "region": regions[(i * 3) % 4],
                "customer_segment": segments[(i + 1) % 3],
                "monthly_fee": {"Starter": 19, "Growth": 59, "Scale": 199}[plan],
                "seats": rng.randint(1, 25),
                "churned": "Yes" if i % 9 == 0 else "No",
            }
        )
    return rows


def make_inventory():
    rng = random.Random(303)
    warehouses = ["North", "South", "East"]
    categories = ["Electronics", "Furniture", "Office Supplies"]
    rows = []
    for i in range(120):
        category = categories[i % 3]
        rows.append(
            {
                "sku": f"SKU-{4000 + i}",
                "snapshot_date": f"2024-{(i % 6) + 1:02d}-15",
                "warehouse": warehouses[(i * 2) % 3],
                "category": category,
                "units_on_hand": rng.randint(0, 300),
                "unit_cost": round(
                    {"Electronics": 45, "Furniture": 80, "Office Supplies": 7}[category] * (0.8 + rng.random() * 0.5), 2
                ),
                "reorder_point": rng.randint(10, 80),
                "units_sold": rng.randint(1, 120),
            }
        )
    return rows


DOMAIN_CONFIG = {
    "retail_sales": {
        "csv": ROOT / "sample_data" / "retail_sales.csv",
        "dims": {
            "region": ["North", "South", "East", "West"],
            "category": ["Furniture", "Electronics", "Office Supplies"],
            "channel": ["Online", "Store"],
            "customer_segment": ["Consumer", "Small Business", "Enterprise"],
        },
        "dim_labels": {
            "region": "region",
            "category": "category",
            "channel": "channel",
            "customer_segment": "customer segment",
        },
        "metrics": {"revenue": "ROUND(SUM(revenue),2)", "units": "ROUND(SUM(units),2)"},
        "metric_labels": {"revenue": "revenue", "units": "units"},
        "avg_cols": {"revenue": "revenue", "units": "units"},
        "count_label": "orders",
    },
    "support_tickets": {
        "csv": DOMAINS / "support_tickets.csv",
        "dims": {
            "priority": ["Low", "Normal", "High", "Urgent"],
            "team": ["Billing", "Technical", "Account", "Shipping"],
            "channel": ["Email", "Chat", "Phone"],
            "customer_segment": ["Consumer", "Small Business", "Enterprise"],
        },
        "dim_labels": {
            "priority": "priority",
            "team": "team",
            "channel": "channel",
            "customer_segment": "customer segment",
        },
        "metrics": {"resolution_hours": "ROUND(SUM(resolution_hours),2)", "satisfaction": "ROUND(SUM(satisfaction),2)"},
        "metric_labels": {"resolution_hours": "resolution hours", "satisfaction": "satisfaction score"},
        "avg_cols": {"resolution_hours": "resolution_hours", "satisfaction": "satisfaction"},
        "count_label": "tickets",
    },
    "subscriptions": {
        "csv": DOMAINS / "subscriptions.csv",
        "dims": {
            "plan": ["Starter", "Growth", "Scale"],
            "region": ["North", "South", "East", "West"],
            "customer_segment": ["Consumer", "Small Business", "Enterprise"],
        },
        "dim_labels": {"plan": "plan", "region": "region", "customer_segment": "customer segment"},
        "metrics": {"monthly_fee": "ROUND(SUM(monthly_fee),2)", "seats": "ROUND(SUM(seats),2)"},
        "metric_labels": {"monthly_fee": "monthly fees", "seats": "seats"},
        "avg_cols": {"monthly_fee": "monthly_fee", "seats": "seats"},
        "count_label": "subscriptions",
    },
    "inventory": {
        "csv": DOMAINS / "inventory.csv",
        "dims": {"warehouse": ["North", "South", "East"], "category": ["Electronics", "Furniture", "Office Supplies"]},
        "dim_labels": {"warehouse": "warehouse", "category": "category"},
        "metrics": {"units_on_hand": "ROUND(SUM(units_on_hand),2)", "units_sold": "ROUND(SUM(units_sold),2)"},
        "metric_labels": {"units_on_hand": "units on hand", "units_sold": "units sold"},
        "avg_cols": {"unit_cost": "unit_cost", "units_on_hand": "units_on_hand"},
        "count_label": "stock records",
    },
}

# Each template family is assigned to one split only. {d} = dimension column, {dl} = label, {m} = metric col,
# {ml} = metric label, {v} = dimension value, {n} = top-N, {a} = average column, {al} = average label.
TEMPLATES = {
    "train": [
        (
            "sum_for_value",
            "What was the total {ml} for {dl} {v}?",
            "SELECT {m} AS total_value FROM data WHERE {d} = '{v}'",
        ),
        (
            "highest_dim",
            "Which {dl} has the highest total {ml}?",
            "SELECT {d}, {m} AS total_value FROM data GROUP BY {d} ORDER BY total_value DESC LIMIT 1",
        ),
        (
            "show_by_dim",
            "Show total {ml} for each {dl}.",
            "SELECT {d}, {m} AS total_value FROM data GROUP BY {d} ORDER BY total_value DESC",
        ),
        (
            "count_by_dim",
            "How many {count} are there for each {dl}?",
            "SELECT {d}, COUNT(*) AS record_count FROM data GROUP BY {d} ORDER BY record_count DESC",
        ),
        (
            "avg_for_value",
            "What is the average {al} for {dl} {v}?",
            "SELECT ROUND(AVG({a}), 2) AS average_{a} FROM data WHERE {d} = '{v}'",
        ),
        (
            "top_n_dim",
            "Show the top {n} {dl} values by total {ml}.",
            "SELECT {d}, {m} AS total_value FROM data GROUP BY {d} ORDER BY total_value DESC LIMIT {n}",
        ),
    ],
    "dev": [
        (
            "dev_breakdown",
            "Break down total {ml} by {dl}.",
            "SELECT {d}, {m} AS total_value FROM data GROUP BY {d} ORDER BY total_value DESC",
        ),
        (
            "dev_most_records",
            "Which {dl} has the most {count}?",
            "SELECT {d}, COUNT(*) AS record_count FROM data GROUP BY {d} ORDER BY record_count DESC LIMIT 1",
        ),
    ],
    "test": [
        (
            "test_compare",
            "Compare total {ml} across {dl}.",
            "SELECT {d}, {m} AS total_value FROM data GROUP BY {d} ORDER BY total_value DESC",
        ),
        (
            "test_single_largest",
            "What is the single {dl} with the largest total {ml}?",
            "SELECT {d}, {m} AS total_value FROM data GROUP BY {d} ORDER BY total_value DESC LIMIT 1",
        ),
    ],
}


def generate_questions(configs: dict) -> list[dict]:
    rows = []
    counter = 0
    for domain, config in configs.items():
        dim_items = list(config["dims"].items())
        metric_items = list(config["metrics"].items())
        avg_items = list(config["avg_cols"].items())
        for split, families in TEMPLATES.items():
            for family, template, sql_template in families:
                variant_count = 4 if split == "train" else 2
                for v_index in range(variant_count):
                    dim, values = dim_items[v_index % len(dim_items)]
                    metric, metric_expr = metric_items[v_index % len(metric_items)]
                    avg_col = avg_items[v_index % len(avg_items)][0]
                    value = values[v_index % len(values)]
                    n_values = [2, 3, 4, 2]
                    fields = {
                        "d": dim,
                        "dl": config["dim_labels"].get(dim, dim),
                        "m": metric_expr,
                        "ml": config["metric_labels"][metric],
                        "v": value,
                        "n": n_values[v_index % 4],
                        "a": avg_col,
                        "al": avg_col.replace("_", " "),
                        "count": config["count_label"],
                    }
                    question = template.format(**fields)
                    sql = sql_template.format(**fields)
                    counter += 1
                    rows.append(
                        {
                            "id": f"distill-{domain}-{split}-{counter:03d}",
                            "domain": domain,
                            "split": split,
                            "template_family": f"{domain}:{family}",
                            "question": question,
                            "gold_sql": sql,
                        }
                    )
    return rows


def main() -> int:
    shutil.copyfile(ROOT / "sample_data" / "retail_sales.csv", DOMAINS / "retail_sales.csv")
    write_csv(DOMAINS / "support_tickets.csv", make_support())
    write_csv(DOMAINS / "subscriptions.csv", make_subs())
    write_csv(DOMAINS / "inventory.csv", make_inventory())
    rows = generate_questions(DOMAIN_CONFIG)
    (OUT / "questions.jsonl").write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    counts = {}
    for row in rows:
        counts.setdefault(row["split"], 0)
        counts[row["split"]] += 1
    print("domains", list(DOMAIN_CONFIG), "questions", counts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
