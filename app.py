"""Web app (Gradio): check invoices, ask the AI agent, and approve/reject as a human reviewer.

Run:  python app.py     (needs GROQ_API_KEY for uploads and the agent)
Sample invoices use results/extractions.json (what the vision LLM read during evaluation) when it
exists, so they open instantly. Uploaded images are always read live by the vision LLM.
"""
import json
import os
import shutil
import tempfile
from pathlib import Path

import gradio as gr
from PIL import Image

from invoice_agent.agent import InvoiceAgent, make_groq_chat
from invoice_agent.extractor import extract_invoice, make_groq_vision_llm
from invoice_agent.processor import InvoiceProcessor

MAX_UPLOAD_MB = 5
CACHE_FILE = Path(__file__).resolve().parent / "results" / "extractions.json"
HAS_KEY = bool(os.environ.get("GROQ_API_KEY"))   # on Hugging Face this comes from the Space secret
NO_KEY = "The GROQ_API_KEY secret is not set, so this part cannot call the AI yet."

vision = make_groq_vision_llm() if HAS_KEY else None
processor = InvoiceProcessor(vision)
cached = processor.load_cached_extractions(CACHE_FILE)
agent = InvoiceAgent(processor, make_groq_chat()) if HAS_KEY else None


def safe_upload(path: str) -> str:
    """Security: accept only real PNG/JPEG images under 5 MB, and work on a private copy."""
    file = Path(path)
    if file.stat().st_size > MAX_UPLOAD_MB * 1024 * 1024:
        raise gr.Error(f"File is larger than {MAX_UPLOAD_MB} MB")
    try:
        with Image.open(file) as img:
            img.verify()                      # checks it is a real image, not a renamed file
            kind = img.format
    except Exception:
        raise gr.Error("That file is not a valid image")
    if kind not in {"PNG", "JPEG"}:
        raise gr.Error("Only PNG or JPEG invoices are accepted")
    copy = Path(tempfile.mkdtemp()) / f"upload.{'png' if kind == 'PNG' else 'jpg'}"
    shutil.copy(file, copy)
    return str(copy)


def show(result: dict):
    inv = result["invoice"]
    items = [[i["description"], i["quantity"], i["unit"], i["rate"], i["amount"]] for i in inv["items"]]
    summary = (f"**{inv['invoice_no']}** · {inv['seller']} → {inv['buyer']} · Date: {inv['date'] or 'missing'}\n\n"
               f"Subtotal ₹{inv['subtotal']:,.2f} · Forwarding ₹{inv['forwarding']:,.2f} · "
               f"Insurance ₹{inv['insurance']:,.2f} · Packing ₹{inv['packing']:,.2f} · "
               f"**Total ₹{inv['total']:,.2f}**")
    icon = {"APPROVE": "🟢", "REVIEW": "🟡", "REJECT": "🔴"}[result["suggested_decision"]]
    problems = "\n".join(f"- **{i['code']}** ({i['severity']}): {i['message']}" for i in result["issues"]) \
        or "- No problems found"
    verdict = f"### {icon} Suggested: {result['suggested_decision']}\n{problems}\n\n" \
              "_Final decision is yours: use the buttons below._"
    return summary, items, verdict


def check_sample(file_name):
    if not file_name:
        raise gr.Error("Choose an invoice first")
    if file_name not in processor.results and not HAS_KEY:
        raise gr.Error(NO_KEY)
    return (*show(processor.process(file_name)), file_name)


def check_upload(path):
    if not path:
        raise gr.Error("Upload an invoice image first")
    if not HAS_KEY:
        raise gr.Error(NO_KEY)
    invoice = extract_invoice(safe_upload(path), vision)
    result = processor.check(invoice)
    result["file"] = f"upload:{invoice.invoice_no}"
    processor.results[result["file"]] = result
    return (*show(result), result["file"])


def human_decision(file_name, reviewer, note, choice):
    if not file_name:
        raise gr.Error("Check an invoice first")
    if not reviewer.strip():
        raise gr.Error("Enter your name as the reviewer")
    entry = processor.record_human_decision(file_name, choice, reviewer.strip(), note)
    return f"Saved: {entry['decision']} by {entry['reviewer']} at {entry['time']}"


def chat(message, history):
    if agent is None:
        return NO_KEY
    answer = agent.ask(message)
    steps = ", ".join(f"{t['tool']}({json.loads(t['arguments'] or '{}').get('file_name', '')})" for t in agent.trace)
    return answer + (f"\n\n_Tools used: {steps}_" if steps else "")


with gr.Blocks(title="Invoice Intelligence Agent") as demo:
    gr.Markdown("# 🧾 Invoice Intelligence Agent\nReads invoice images with a vision LLM, checks every number "
                "with rule-based validation, and lets a human approve or reject. "
                "_All invoices are synthetic samples with fictional companies._"
                + (f"\n\n_The {cached} sample invoices were read by the vision LLM in advance (cached), "
                   "so they open instantly. Uploaded images are read live._" if cached else ""))
    current = gr.State("")
    with gr.Tab("Check an invoice"):
        with gr.Row():
            sample = gr.Dropdown(processor.list_invoices(), label="Sample invoice")
            upload = gr.Image(type="filepath", label="…or upload an invoice image")
        with gr.Row():
            btn_sample = gr.Button("Check sample", variant="primary")
            btn_upload = gr.Button("Check upload")
        summary = gr.Markdown()
        table = gr.Dataframe(headers=["Description", "Qty", "Unit", "Rate", "Amount"], interactive=False)
        verdict = gr.Markdown()
        with gr.Row():
            reviewer = gr.Textbox(label="Reviewer name")
            note = gr.Textbox(label="Note (optional)")
        with gr.Row():
            approve = gr.Button("✅ Approve")
            reject = gr.Button("❌ Reject")
        saved = gr.Markdown()
        btn_sample.click(check_sample, sample, [summary, table, verdict, current])
        btn_upload.click(check_upload, upload, [summary, table, verdict, current])
        approve.click(lambda f, r, n: human_decision(f, r, n, "APPROVE"), [current, reviewer, note], saved)
        reject.click(lambda f, r, n: human_decision(f, r, n, "REJECT"), [current, reviewer, note], saved)
    with gr.Tab("Ask the agent"):
        gr.ChatInterface(chat, examples=["Summarise all invoices and tell me which ones need attention",
                                         "Check invoice_041.png. Can I approve it?",
                                         "Which invoices have a duplicate invoice number?"])

if __name__ == "__main__":
    demo.launch()
