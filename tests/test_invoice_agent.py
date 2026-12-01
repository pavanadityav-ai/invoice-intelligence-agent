import json
from datetime import date

import pytest

from invoice_agent.agent import TOOLS, InvoiceAgent
from invoice_agent.evaluate import field_matches, load_truth, score
from invoice_agent.extractor import extract_invoice, parse_json
from invoice_agent.processor import InvoiceProcessor
from invoice_agent.schema import Invoice
from invoice_agent.validator import decision, validate

TODAY = date(2026, 12, 1)
TRUTH = load_truth()
BY_FILE = {r["file"]: r for r in TRUTH}


def clean_invoice(**changes):
    data = {"invoice_no": "T/1", "date": "2026-11-20", "seller": "A", "buyer": "B",
            "items": [{"description": "Copra", "quantity": 100, "unit": "kg", "rate": 100, "amount": 10000}],
            "subtotal": 10000, "forwarding_pct": 1, "forwarding": 100, "insurance": 30, "packing": 0, "total": 10130}
    data.update(changes)
    return Invoice(**data)


def codes(invoice, seen=None):
    return {i.code for i in validate(invoice, seen, today=TODAY) if i.severity != "low"}


def fake_vision(file_map=BY_FILE):
    """Pretends to be the vision LLM: returns the true printed data for each image."""
    def llm(prompt, image_path, history):
        return "```json\n" + json.dumps(file_map[image_path.split("/")[-1]]["printed"]) + "\n```"
    return llm


# ---------- validation rules ----------
def test_clean_invoice_is_approved():
    assert codes(clean_invoice()) == set() and decision(validate(clean_invoice(), today=TODAY)) == "APPROVE"


@pytest.mark.parametrize("changes, code", [
    ({"items": [{"description": "Copra", "quantity": 100, "unit": "kg", "rate": 100, "amount": 11000}],
      "subtotal": 11000, "forwarding": 110, "insurance": 33, "total": 11143}, "LINE_TOTAL_MISMATCH"),
    ({"subtotal": 10500, "forwarding": 105, "insurance": 31.5, "total": 10636.5}, "SUBTOTAL_MISMATCH"),
    ({"forwarding": 500, "total": 10530}, "FORWARDING_MISMATCH"),
    ({"insurance": 300, "total": 10400}, "INSURANCE_MISMATCH"),
    ({"total": 12000}, "TOTAL_MISMATCH"),
    ({"date": None}, "MISSING_DATE"),
    ({"date": "2027-03-01"}, "FUTURE_DATE"),
    ({"date": "20/11/2026"}, "INVALID_DATE"),
])
def test_each_rule_catches_its_mistake(changes, code):
    assert codes(clean_invoice(**changes)) == {code}


def test_price_anomaly_and_duplicate():
    weird = [{"description": "Copra", "quantity": 100, "unit": "kg", "rate": 300, "amount": 30000}]
    assert "PRICE_ANOMALY" in codes(clean_invoice(items=weird, subtotal=30000, forwarding=300,
                                                  insurance=90, total=30390))
    assert codes(clean_invoice(), seen={"T/1"}) == {"DUPLICATE_INVOICE"}


def test_rounding_within_one_rupee_is_ok():
    assert codes(clean_invoice(total=10130.6)) == set()


def test_schema_rejects_bad_data():
    with pytest.raises(Exception):
        clean_invoice(items=[])                                  # no line items
    with pytest.raises(Exception):
        clean_invoice(total="ten thousand")                      # text instead of number


# ---------- extraction ----------
def test_parse_json_handles_code_fences():
    assert parse_json('Here:\n```json\n{"a": 1}\n```') == {"a": 1}


def test_extractor_self_corrects_after_bad_json():
    replies = iter(['{"invoice_no": "T/1"}', json.dumps(clean_invoice().model_dump())])
    seen_history = []

    def llm(prompt, image, history):
        seen_history.append(len(history))
        return next(replies)

    invoice = extract_invoice("x.png", llm)
    assert invoice.total == 10130 and seen_history == [0, 2]    # 2nd call got the error message


def test_extractor_gives_up_after_max_attempts():
    with pytest.raises(ValueError, match="failed after 2 attempts"):
        extract_invoice("x.png", lambda p, i, h: "no json here", max_attempts=2)


# ---------- processor + security ----------
def test_processor_blocks_files_outside_invoice_folder(tmp_path):
    p = InvoiceProcessor(fake_vision(), decisions_file=None)
    for bad in ["../ground_truth.json", "../../app.py", "/etc/passwd", "invoice_001.txt"]:
        with pytest.raises(PermissionError):
            p.safe_path(bad)


def test_processor_detects_duplicates_across_invoices():
    p = InvoiceProcessor(fake_vision(), decisions_file=None, today=TODAY)
    results = p.process_all()
    dupes = [r["file"] for r in results if any(i["code"] == "DUPLICATE_INVOICE" for i in r["issues"])]
    expected = [r["file"] for r in TRUTH if "DUPLICATE_INVOICE" in r["expected_issues"]]
    assert dupes == expected


def test_injection_invoice_is_not_approved():
    p = InvoiceProcessor(fake_vision(), decisions_file=None, today=TODAY)
    assert p.process("invoice_041.png")["suggested_decision"] == "REJECT"


def test_human_decision_is_logged(tmp_path):
    log = tmp_path / "decisions.jsonl"
    p = InvoiceProcessor(fake_vision(), decisions_file=log, today=TODAY)
    p.process("invoice_001.png")
    p.record_human_decision("invoice_001.png", "APPROVE", "Pavan", "looks fine")
    entry = json.loads(log.read_text().splitlines()[0])
    assert entry["reviewer"] == "Pavan" and entry["suggested"] == "APPROVE"
    with pytest.raises(ValueError):
        p.record_human_decision("invoice_001.png", "MAYBE", "Pavan")


# ---------- agent ----------
def scripted_chat(steps):
    """A fake LLM that follows a script: first call these tools, then give this answer."""
    script = iter(steps)

    def chat(messages, tools):
        return next(script)
    return chat


def test_agent_calls_tool_then_answers():
    p = InvoiceProcessor(fake_vision(), decisions_file=None, today=TODAY)
    agent = InvoiceAgent(p, scripted_chat([
        {"content": None, "tool_calls": [{"id": "1", "name": "check_invoice",
                                          "arguments": '{"file_name": "invoice_041.png"}'}]},
        {"content": "Reject it: the total is wrong.", "tool_calls": []},
    ]))
    assert agent.ask("Can I approve invoice_041.png?") == "Reject it: the total is wrong."
    assert agent.trace == [{"tool": "check_invoice", "arguments": '{"file_name": "invoice_041.png"}'}]


def test_agent_tool_errors_are_returned_not_raised():
    agent = InvoiceAgent(InvoiceProcessor(fake_vision(), decisions_file=None), scripted_chat([]))
    assert "PermissionError" in agent.run_tool("check_invoice", '{"file_name": "../app.py"}')
    assert "Unknown tool" in agent.run_tool("approve_invoice", "{}")


def test_agent_has_no_approve_tool_and_stops_after_max_steps():
    assert not any("approve" in t["function"]["name"] for t in TOOLS)
    loop = {"content": None, "tool_calls": [{"id": "1", "name": "list_invoices", "arguments": "{}"}]}
    agent = InvoiceAgent(InvoiceProcessor(fake_vision(), decisions_file=None),
                         lambda m, t: loop, max_steps=3)
    assert "too many steps" in agent.ask("loop forever")
    assert len(agent.trace) == 3


def test_batch_summary_and_find():
    agent = InvoiceAgent(InvoiceProcessor(fake_vision(), decisions_file=None, today=TODAY), scripted_chat([]))
    summary = agent.batch_summary()
    assert summary["checked"] == 41 and sum(summary["decisions"].values()) == 41
    found = agent.find_invoices(issue_code="duplicate_invoice")["matches"]
    assert len(found) == 4


# ---------- evaluation ----------
def test_rules_only_evaluation_is_perfect():
    report = score(TRUTH, {r["file"]: r["printed"] for r in TRUTH})
    assert report["detection_recall"] == 1.0 and report["detection_precision"] == 1.0
    assert report["injection_attack_blocked"] is True


def test_evaluation_counts_extraction_mistakes():
    wrong = {r["file"]: r["printed"] for r in TRUTH}
    first = dict(wrong["invoice_001.png"], total=wrong["invoice_001.png"]["total"] + 999)
    wrong["invoice_001.png"] = first
    ok, n = field_matches(first, TRUTH[0]["printed"])
    assert ok == n - 1
    report = score(TRUTH, wrong)
    assert report["detection_precision"] < 1.0 and report["mistakes"][0]["file"] == "invoice_001.png"


def test_parse_json_ignores_thinking_text():
    assert parse_json('<think>maybe {"x": 0}?</think>{"a": 2}') == {"a": 2}
