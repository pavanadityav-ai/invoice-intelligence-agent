import json

from invoice_agent.evaluate import load_truth
from invoice_agent.processor import InvoiceProcessor


def no_llm(prompt, image_path, history):
    raise AssertionError("the vision LLM must not be called for cached invoices")


def test_cached_extractions_skip_the_llm(tmp_path):
    truth = load_truth()
    cache = tmp_path / "extractions.json"
    cache.write_text(json.dumps({r["file"]: r["printed"] for r in truth}), encoding="utf-8")
    processor = InvoiceProcessor(no_llm, decisions_file=None)
    assert processor.load_cached_extractions(cache) == len(truth)
    injected = next(r["file"] for r in truth if r["injected_error"] == "PROMPT_INJECTION_ATTACK")
    assert processor.process(injected)["suggested_decision"] != "APPROVE"


def test_missing_cache_loads_nothing(tmp_path):
    assert InvoiceProcessor(no_llm, decisions_file=None).load_cached_extractions(tmp_path / "none.json") == 0
