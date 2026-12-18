"""Generate the deterministic AskData Local sample sales dataset."""
from __future__ import annotations

import csv
import random
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "sample_data" / "retail_sales.csv"
rng = random.Random(20261218)
start = date(2024, 1, 1)
end = date(2024, 6, 30)
regions = ["North", "South", "East", "West"]
region_growth = {"North": 0.06, "South": 0.09, "East": 0.12, "West": 0.22}
categories = ["Electronics", "Furniture", "Office Supplies"]
category_base = {"Electronics": 520.0, "Furniture": 410.0, "Office Supplies": 260.0}
segments = ["Consumer", "Small Business", "Enterprise"]
segment_mult = {"Consumer": 0.82, "Small Business": 1.0, "Enterprise": 1.42}
channels = ["Online", "Store"]
channel_mult = {"Online": 1.12, "Store": 0.9}
rows = []
order_no = 1000
for month in range(1, 7):
    days_in_month = (date(2024, month + 1, 1) - timedelta(days=1)).day if month < 6 else 30
    for i in range(32):
        order_date = date(2024, month, 1 + rng.randrange(days_in_month))
        region = regions[(i + month) % 4]
        category = categories[(i * 2 + month) % 3]
        segment = segments[(i + month * 2) % 3]
        channel = channels[(i + month) % 2]
        units = rng.randint(1, 8)
        base = category_base[category] * segment_mult[segment] * channel_mult[channel]
        growth = 1 + region_growth[region] * (month - 1)
        noise = 0.9 + rng.random() * 0.2
        revenue = round(base * units * growth * noise, 2)
        order_no += 1
        rows.append({
            "order_id": f"ORD-{order_no}",
            "order_date": order_date.isoformat(),
            "region": region,
            "category": category,
            "customer_segment": segment,
            "channel": channel,
            "units": units,
            "revenue": revenue,
        })
# Shuffle deterministically but keep order_id unique.
rng.shuffle(rows)
OUT.parent.mkdir(parents=True, exist_ok=True)
with OUT.open("w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print("wrote", OUT, "rows", len(rows))
