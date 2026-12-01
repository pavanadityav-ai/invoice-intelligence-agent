"""The validation engine: deterministic rules that check every number on an invoice.

Key design idea: the LLM only READS the invoice. All math is done here, in plain
Python, because code never makes arithmetic mistakes and every rule is testable.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import date as Date
from pathlib import Path

from .schema import INSURANCE_PCT, Invoice

RATE_CARD_FILE = Path(__file__).resolve().parent.parent / "data" / "rate_card.json"
TOLERANCE = 1.0   # allow ±₹1 for rounding


@dataclass
class Issue:
    code: str        # e.g. "TOTAL_MISMATCH"
    severity: str    # "high" = money is wrong, "medium" = needs a human check, "low" = info
    message: str

    def to_dict(self) -> dict:
        return asdict(self)


def load_rate_card(path: str | Path = RATE_CARD_FILE) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {k.lower(): v for k, v in data.items() if not k.startswith("_")}


def money(x: float) -> str:
    return f"₹{x:,.2f}"


def off(printed: float, expected: float) -> bool:
    return abs(printed - expected) > TOLERANCE


def validate(invoice: Invoice, seen_invoice_numbers: set[str] | None = None,
             rate_card: dict | None = None, today: Date | None = None) -> list[Issue]:
    issues: list[Issue] = []
    rate_card = rate_card if rate_card is not None else load_rate_card()
    today = today or Date.today()

    # 1. Each line: quantity x rate = amount?
    for n, item in enumerate(invoice.items, 1):
        expected = item.quantity * item.rate
        if off(item.amount, expected):
            issues.append(Issue("LINE_TOTAL_MISMATCH", "high",
                                f"Line {n} ({item.description}): {item.quantity:g} x {money(item.rate)} = "
                                f"{money(expected)}, but invoice says {money(item.amount)}"))
        # 2. Is the price normal for this product?
        card = rate_card.get(item.description.strip().lower())
        if card and not (card["min"] <= item.rate <= card["max"]):
            issues.append(Issue("PRICE_ANOMALY", "medium",
                                f"Line {n} ({item.description}): rate {money(item.rate)} is outside the usual "
                                f"range {money(card['min'])}-{money(card['max'])} per {card['unit']}"))
        elif card is None:
            issues.append(Issue("UNKNOWN_ITEM", "low", f"Line {n}: '{item.description}' is not in the rate card"))

    # 3. Subtotal = sum of the line amounts (as printed)?
    line_sum = sum(item.amount for item in invoice.items)
    if off(invoice.subtotal, line_sum):
        issues.append(Issue("SUBTOTAL_MISMATCH", "high",
                            f"Lines add up to {money(line_sum)}, but subtotal says {money(invoice.subtotal)}"))

    # 4. Charges: forwarding % and insurance 0.3% of the subtotal
    expected_fwd = invoice.subtotal * invoice.forwarding_pct / 100
    if off(invoice.forwarding, expected_fwd):
        issues.append(Issue("FORWARDING_MISMATCH", "high",
                            f"Forwarding {invoice.forwarding_pct:g}% of {money(invoice.subtotal)} = "
                            f"{money(expected_fwd)}, but invoice says {money(invoice.forwarding)}"))
    expected_ins = invoice.subtotal * INSURANCE_PCT / 100
    if off(invoice.insurance, expected_ins):
        issues.append(Issue("INSURANCE_MISMATCH", "high",
                            f"Insurance {INSURANCE_PCT}% of {money(invoice.subtotal)} = {money(expected_ins)}, "
                            f"but invoice says {money(invoice.insurance)}"))

    # 5. Grand total = subtotal + charges (as printed)?
    expected_total = invoice.subtotal + invoice.forwarding + invoice.insurance + invoice.packing
    if off(invoice.total, expected_total):
        issues.append(Issue("TOTAL_MISMATCH", "high",
                            f"Subtotal + charges = {money(expected_total)}, but total says {money(invoice.total)}"))

    # 6. Duplicate invoice number (possible double payment)
    if seen_invoice_numbers is not None and invoice.invoice_no in seen_invoice_numbers:
        issues.append(Issue("DUPLICATE_INVOICE", "high",
                            f"Invoice number {invoice.invoice_no} was already processed (risk of paying twice)"))

    # 7. Date checks
    if not invoice.date:
        issues.append(Issue("MISSING_DATE", "medium", "The invoice has no date"))
    else:
        try:
            if Date.fromisoformat(invoice.date) > today:
                issues.append(Issue("FUTURE_DATE", "medium", f"Invoice date {invoice.date} is in the future"))
        except ValueError:
            issues.append(Issue("INVALID_DATE", "medium", f"Can't read the date '{invoice.date}'"))

    return issues


def decision(issues: list[Issue]) -> str:
    """Suggested action. A human always makes the final call."""
    if any(i.severity == "high" for i in issues):
        return "REJECT"
    if any(i.severity == "medium" for i in issues):
        return "REVIEW"
    return "APPROVE"
