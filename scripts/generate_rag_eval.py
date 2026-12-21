"""Generate synthetic company documents and retrieval questions for Hybrid RAG eval."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "evals" / "rag_docs"
DOCS.mkdir(parents=True, exist_ok=True)
Q = ROOT / "evals" / "rag_questions.jsonl"

DOC_LIST = {
    "refund_policy": ("Refund policy", "Customers may ask for their money back within 30 days of delivery. A full reimbursement is returned to the original payment method after the item is received. Opened technology products can be returned when faulty, with a receipt."),
    "shipping_policy": ("Shipping policy", "Standard delivery arrives within three to five business days. Express delivery is the next business day for orders placed before 2 pm. Parcels are left with a neighbour only when the customer selects that option."),
    "warranty": ("Product warranty", "Manufacturing defects are covered for 24 months from purchase. Accidental drops, liquid damage and normal wear are not included. Warranty claims require the order number."),
    "privacy_policy": ("Privacy policy", "We collect contact details and order history to fulfil purchases. We never sell personal data to advertisers. Customers can request deletion by contacting the privacy team."),
    "data_retention": ("Data retention schedule", "Support tickets are kept for 18 months, then deleted. Invoice records must be retained for seven years for tax rules. Marketing consent logs are archived after three years."),
    "revenue_recognition": ("Revenue recognition", "Revenue is recognised at the moment an order ships, excluding sales tax. Cancelled orders are removed from revenue. Discounts reduce the recorded order value."),
    "customer_segments": ("Customer segments", "Enterprise customers are organisations with 50 or more employees. Small Business covers firms with fewer than 50 staff. Consumer covers individual shoppers buying for personal use."),
    "subscription_billing": ("Subscription billing", "Monthly subscriptions renew on the first day of each month. Upgrading mid-cycle is prorated and the difference appears on the next invoice. Downgrades take effect at renewal."),
    "promotions": ("Promotions", "A discount code cannot be combined with clearance items or another coupon. Free-shipping promotions apply only to standard delivery. Employee discounts are handled separately."),
    "loyalty": ("Loyalty programme", "Members earn one point per dollar spent. 100 points can be redeemed for $5 off a future order. Points expire 12 months after they are earned."),
    "supplier_returns": ("Supplier returns", "Faulty stock must be returned to the supplier within 14 days of discovery. A return authorisation number is required. Refurbishment costs are charged back to the supplier."),
    "warehouse_safety": ("Warehouse safety", "Forklifts must not travel faster than five miles per hour inside the warehouse. High-visibility vests and safety shoes are mandatory in loading zones. Pedestrians use marked walkways."),
    "invoice_terms": ("Invoice terms", "Business invoices are payable within 30 days of issue. Overdue balances attract a late fee of 1.5% per month. Questions about a bill go to accounts receivable."),
    "enterprise_support": ("Enterprise support", "Enterprise plans include 24/7 phone support. Severity-one outages receive a response within one hour. A named account manager is assigned to each enterprise customer."),
    "quarter_definitions": ("Quarter definitions", "Q1 covers 1 January through 31 March. Q2 covers 1 April through 30 June. The latest complete month in the sample dataset is June 2024."),
    "sample_data_limitations": ("Sample data limitations", "The retail_sales dataset is synthetic and deterministic. It is intended for demos and tests, not real accounting or investment decisions. Revenue values are in US dollars."),
}

# (question, expected_doc_id or None)
QUESTIONS = [
    ("How long do customers have to ask for their money back?", "refund_policy"),
    ("When does an order arrive with the fastest delivery option?", "shipping_policy"),
    ("How many months are manufacturing defects covered?", "warranty"),
    ("Do you sell my personal information to advertisers?", "privacy_policy"),
    ("How long are support tickets stored?", "data_retention"),
    ("When is revenue recognised?", "revenue_recognition"),
    ("How many employees must a company have to be Enterprise?", "customer_segments"),
    ("How does billing work for a monthly subscription?", "subscription_billing"),
    ("Can I use a promo code together with clearance items?", "promotions"),
    ("How much is 500 loyalty points worth?", "loyalty"),
    ("What is the deadline for returning faulty stock to a supplier?", "supplier_returns"),
    ("What is the maximum speed for a forklift in the warehouse?", "warehouse_safety"),
    ("When are invoices due?", "invoice_terms"),
    ("What response time is promised for a critical Enterprise outage?", "enterprise_support"),
    ("What dates are included in Q2?", "quarter_definitions"),
    ("Is the retail_sales sample real data?", "sample_data_limitations"),
    ("I want my money back, how many days do I have?", "refund_policy"),
    ("What is the duration of the guarantee on defective products?", "warranty"),
    ("What happens to the personal details you collect?", "privacy_policy"),
    ("How quickly does express delivery arrive?", "shipping_policy"),
    ("When are revenues booked?", "revenue_recognition"),
    ("How many reward points do I need for a $5 discount?", "loyalty"),
    ("What safety equipment is required near forklifts?", "warehouse_safety"),
    ("What late payment charge applies to an overdue invoice?", "invoice_terms"),
    ("What support is included for top-tier business customers?", "enterprise_support"),
    ("How long is the data kept in the support system?", "data_retention"),
    ("Which months are in the first quarter?", "quarter_definitions"),
    ("How large must a business be to count as Enterprise?", "customer_segments"),
    ("Can a discount coupon stack with clearance items?", "promotions"),
    ("Are the sample sales values suitable for real accounting?", "sample_data_limitations"),
    ("What is the CEO's home address?", None),
    ("How many employees work in the London office?", None),
    ("What is the company stock ticker symbol?", None),
    ("When will the next product launch happen?", None),
]


def main() -> int:
    for name, (title, text) in DOC_LIST.items():
        (DOCS / f"{name}.md").write_text(f"# {title}\n\n{text}\n", encoding="utf-8")
    rows = []
    for index, (question, expected) in enumerate(QUESTIONS, start=1):
        rows.append({"id": f"rag-{index:02d}", "question": question, "expected_doc_id": expected, "answerable": expected is not None})
    Q.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    print("wrote", len(DOC_LIST), "docs and", len(rows), "questions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
