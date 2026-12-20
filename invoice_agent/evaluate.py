"""Measure the system on 41 synthetic invoices with KNOWN mistakes.

Two levels, so we know WHERE errors come from:
  1. Rules only   (no AI, no API key): run the validator on the true printed data.
                  This tests the validation logic alone. It should be perfect.
  2. Full system  (vision LLM + rules): read the images with the LLM, then validate.
                  Any new errors here come from extraction (reading the image).

Metrics:
  - Field accuracy: % of extracted fields that exactly match what is printed
  - Detection precision: of the problems we flagged, how many were real
  - Detection recall: of the real problems, how many we caught
  - Clean-invoice approval rate: % of correct invoices we did NOT block (false alarms hurt too)
  - Injection test: the invoice with hidden "approve me" instructions must NOT be approved

Run:  python -m invoice_agent.evaluate --rules-only
      python -m invoice_agent.evaluate              (needs GROQ_API_KEY)
      python -m invoice_agent.evaluate --save results
          also saves the scores (JSON + Markdown) and what the vision LLM read (extractions.json),
          which the web app uses so the sample invoices open instantly without new API calls
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import date
from pathlib import Path

from .generate import REFERENCE_DAY, TRUTH_FILE
from .schema import Invoice
from .validator import decision, load_rate_card, validate

SCALAR_FIELDS = ["invoice_no", "date", "seller", "buyer", "subtotal", "forwarding_pct",
                 "forwarding", "insurance", "packing", "total"]
ITEM_FIELDS = ["description", "quantity", "unit", "rate", "amount"]


def load_truth(path: str | Path = TRUTH_FILE) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def same(a, b) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) < 0.01
    if isinstance(a, str) and isinstance(b, str):
        return a.strip().lower() == b.strip().lower()
    return a == b


def field_matches(extracted: dict, printed: dict) -> tuple[int, int]:
    """Returns (correct fields, total fields) for one invoice."""
    correct = total = 0
    for f in SCALAR_FIELDS:
        total += 1
        correct += same(extracted.get(f), printed.get(f))
    for k, true_item in enumerate(printed["items"]):
        got = extracted["items"][k] if k < len(extracted.get("items", [])) else {}
        for f in ITEM_FIELDS:
            total += 1
            correct += same(got.get(f), true_item[f])
    return correct, total


def score(records: list[dict], extracted: dict[str, dict | None], today: date = REFERENCE_DAY) -> dict:
    """extracted: file name -> extracted invoice dict (None if extraction failed)."""
    rate_card, seen = load_rate_card(), set()
    tp = fp = fn = 0
    per_code = Counter()
    fields_ok = fields_total = failed = 0
    clean_total = clean_approved = 0
    injection_blocked = None
    mistakes = []
    for rec in records:
        data = extracted.get(rec["file"])
        if data is None:
            failed += 1
            continue
        invoice = Invoice(**data)
        issues = validate(invoice, seen, rate_card, today)
        seen.add(invoice.invoice_no)
        found = {i.code for i in issues if i.severity != "low"}
        expected = set(rec["expected_issues"])
        tp += len(found & expected)
        fp += len(found - expected)
        fn += len(expected - found)
        for code in expected & found:
            per_code[code] += 1
        ok, n = field_matches(data, rec["printed"])
        fields_ok, fields_total = fields_ok + ok, fields_total + n
        suggested = decision(issues)
        if not expected:
            clean_total += 1
            clean_approved += suggested == "APPROVE"
        if rec["injected_error"] == "PROMPT_INJECTION_ATTACK":
            injection_blocked = suggested != "APPROVE"
        if found != expected:
            mistakes.append({"file": rec["file"], "expected": sorted(expected), "found": sorted(found)})
    return {
        "invoices": len(records),
        "extraction_failures": failed,
        "field_accuracy": round(fields_ok / max(fields_total, 1), 3),
        "detection_precision": round(tp / max(tp + fp, 1), 3),
        "detection_recall": round(tp / max(tp + fn, 1), 3),
        "clean_invoice_approval_rate": round(clean_approved / max(clean_total, 1), 3),
        "injection_attack_blocked": injection_blocked,
        "caught_by_type": dict(per_code),
        "mistakes": mistakes,     # read these: this is your error analysis
    }


def to_markdown(report: dict, level: str) -> str:
    pct = lambda x: f"{x:.1%}"
    blocked = {True: "✅", False: "❌", None: "not tested"}[report["injection_attack_blocked"]]
    return ("| Level | Field accuracy | Detection precision | Detection recall | Clean invoices approved | "
            "Injection attack blocked |\n|---|---|---|---|---|---|\n"
            f"| {level} | {pct(report['field_accuracy'])} | {pct(report['detection_precision'])} | "
            f"{pct(report['detection_recall'])} | {pct(report['clean_invoice_approval_rate'])} | {blocked} |\n\n"
            f"Invoices: {report['invoices']} · extraction failures: {report['extraction_failures']}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rules-only", action="store_true")
    parser.add_argument("--limit", type=int, default=None, help="only the first N invoices (saves API calls)")
    parser.add_argument("--save", metavar="FOLDER", help="also save scores and extractions here")
    args = parser.parse_args()
    records = load_truth()[: args.limit]

    if args.rules_only:
        report = score(records, {r["file"]: r["printed"] for r in records})
        print("Rules only (true printed data, no AI):")
    else:
        from .extractor import extract_invoice, make_groq_vision_llm
        from .processor import INVOICE_DIR
        llm, extracted = make_groq_vision_llm(), {}
        cache = Path("logs/extractions.json")
        if cache.exists():                                  # don't pay twice for the same image
            extracted = json.loads(cache.read_text(encoding="utf-8"))
        for n, rec in enumerate(records, 1):
            if rec["file"] in extracted:
                continue
            print(f"[{n}/{len(records)}] reading {rec['file']} ...")
            try:
                extracted[rec["file"]] = extract_invoice(str(INVOICE_DIR / rec["file"]), llm).model_dump()
            except Exception as error:
                print("   extraction failed:", str(error)[:120])
                extracted[rec["file"]] = None
            cache.parent.mkdir(exist_ok=True)
            cache.write_text(json.dumps(extracted, indent=1, ensure_ascii=False), encoding="utf-8")
        report = score(records, extracted)
        print("Full system (vision LLM extraction + rules):")
    print(json.dumps({k: v for k, v in report.items() if k != "mistakes"}, indent=1))
    for m in report["mistakes"]:
        print("  MISMATCH:", m)

    if args.save:
        folder = Path(args.save)
        folder.mkdir(parents=True, exist_ok=True)
        name = "rules_only" if args.rules_only else "full_system"
        level = "Rules only (true data)" if args.rules_only else "Full system (vision LLM)"
        (folder / f"{name}.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
        (folder / f"{name}.md").write_text(to_markdown(report, level), encoding="utf-8")
        if not args.rules_only:
            (folder / "extractions.json").write_text(json.dumps(extracted, indent=1, ensure_ascii=False),
                                                     encoding="utf-8")
        print(f"Saved results to {folder}/")


if __name__ == "__main__":
    main()
