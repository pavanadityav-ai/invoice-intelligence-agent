"""The processing pipeline: image -> extraction (LLM) -> validation (rules) -> suggested decision.

Also holds the security rules for file access and the human approval log.
"""
from __future__ import annotations

import json
import time
from datetime import date as Date
from pathlib import Path

from .extractor import VisionLLM, extract_invoice
from .schema import Invoice
from .validator import decision, load_rate_card, validate

ROOT = Path(__file__).resolve().parent.parent
INVOICE_DIR = ROOT / "data" / "invoices"
ALLOWED_SUFFIXES = {".png", ".jpg", ".jpeg"}


class InvoiceProcessor:
    def __init__(self, llm: VisionLLM, invoice_dir: str | Path = INVOICE_DIR,
                 decisions_file: str | Path | None = ROOT / "logs" / "decisions.jsonl",
                 today: Date | None = None):
        self.llm = llm
        self.invoice_dir = Path(invoice_dir).resolve()
        self.decisions_file = Path(decisions_file) if decisions_file else None
        self.rate_card = load_rate_card()
        self.today = today
        self.results: dict[str, dict] = {}      # cache: file name -> result
        self.seen_numbers: set[str] = set()     # for duplicate detection

    # --- security: the agent may only open invoice images inside the invoice folder ---
    def safe_path(self, file_name: str) -> Path:
        path = (self.invoice_dir / file_name).resolve()
        if path.parent != self.invoice_dir or path.suffix.lower() not in ALLOWED_SUFFIXES:
            raise PermissionError(f"Access denied: '{file_name}' is not an invoice image in the invoice folder")
        if not path.exists():
            raise FileNotFoundError(f"No invoice named '{file_name}'")
        return path

    def list_invoices(self) -> list[str]:
        return sorted(p.name for p in self.invoice_dir.iterdir() if p.suffix.lower() in ALLOWED_SUFFIXES)

    def process(self, file_name: str) -> dict:
        if file_name in self.results:
            return self.results[file_name]
        start = time.perf_counter()
        invoice = extract_invoice(str(self.safe_path(file_name)), self.llm)
        result = self.check(invoice)
        result.update(file=file_name, seconds=round(time.perf_counter() - start, 2))
        self.results[file_name] = result
        return result

    def check(self, invoice: Invoice) -> dict:
        issues = validate(invoice, self.seen_numbers, self.rate_card, self.today)
        self.seen_numbers.add(invoice.invoice_no)
        return {"invoice": invoice.model_dump(), "issues": [i.to_dict() for i in issues],
                "suggested_decision": decision(issues)}

    def load_cached_extractions(self, path: str | Path) -> int:
        """Load what the vision LLM already read (saved by `evaluate --save`), so sample invoices
        open instantly and cost no API calls. Returns how many invoices were loaded."""
        path = Path(path)
        if not path.exists():
            return 0
        saved = json.loads(path.read_text(encoding="utf-8"))
        for file_name in sorted(saved):                  # same order as process_all
            if saved[file_name] is None or file_name not in self.list_invoices():
                continue
            result = self.check(Invoice(**saved[file_name]))
            result.update(file=file_name, seconds=0.0, cached=True)
            self.results[file_name] = result
        return len(self.results)

    def process_all(self) -> list[dict]:
        return [self.process(name) for name in self.list_invoices()]

    # --- human in the loop: only a person can approve or reject ---
    def record_human_decision(self, file_name: str, decision_: str, reviewer: str, note: str = "") -> dict:
        if decision_ not in {"APPROVE", "REJECT"}:
            raise ValueError("Decision must be APPROVE or REJECT")
        entry = {"file": file_name, "decision": decision_, "reviewer": reviewer, "note": note,
                 "suggested": self.results.get(file_name, {}).get("suggested_decision"),
                 "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
        if self.decisions_file:
            self.decisions_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self.decisions_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry
