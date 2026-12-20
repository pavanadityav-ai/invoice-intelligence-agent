"""Live demo (Streamlit) of the Invoice Intelligence Agent.

Runs free on Streamlit Community Cloud. Locally:  streamlit run demo/streamlit_app.py
- Sample invoices use results/extractions.json (what the vision LLM read during the evaluation),
  so they open instantly and cost no API calls. Uploaded images are read live.
- The Groq key comes from Streamlit "Secrets" (GROQ_API_KEY), exposed as an environment variable.
"""
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))                         # so "import invoice_agent" works from this folder

import streamlit as st                                # noqa: E402
from PIL import Image                                 # noqa: E402

from invoice_agent.agent import InvoiceAgent, make_groq_chat              # noqa: E402
from invoice_agent.extractor import extract_invoice, make_groq_vision_llm  # noqa: E402
from invoice_agent.processor import INVOICE_DIR, InvoiceProcessor          # noqa: E402

MAX_UPLOAD_MB = 5
HAS_KEY = bool(os.environ.get("GROQ_API_KEY"))
ICON = {"APPROVE": "🟢", "REVIEW": "🟡", "REJECT": "🔴"}

st.set_page_config(page_title="Invoice Intelligence Agent", page_icon="🧾", layout="wide")


@st.cache_resource(show_spinner="Loading the invoices…")
def get_processor() -> InvoiceProcessor:
    """Built once per server and shared by every visitor."""
    processor = InvoiceProcessor(make_groq_vision_llm() if HAS_KEY else None, decisions_file=None)
    processor.load_cached_extractions(ROOT / "results" / "extractions.json")
    return processor


def safe_image(upload) -> str:
    """Security: accept only real PNG/JPEG images under 5 MB, and work on a private copy."""
    data = upload.getvalue()
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise ValueError(f"File is larger than {MAX_UPLOAD_MB} MB")
    path = Path(tempfile.mkdtemp()) / "upload.img"
    path.write_bytes(data)
    try:
        with Image.open(path) as img:
            img.verify()                              # a real image, not a renamed file
            kind = img.format
    except Exception:
        raise ValueError("That file is not a valid image")
    if kind not in {"PNG", "JPEG"}:
        raise ValueError("Only PNG or JPEG invoices are accepted")
    return str(path)


def show_result(result: dict) -> None:
    inv = result["invoice"]
    st.markdown(f"**{inv['invoice_no']}** · {inv['seller']} → {inv['buyer']} · Date: {inv['date'] or 'missing'}")
    st.dataframe([{"Description": i["description"], "Qty": i["quantity"], "Unit": i["unit"],
                   "Rate": i["rate"], "Amount": i["amount"]} for i in inv["items"]], hide_index=True)
    st.markdown(f"Subtotal ₹{inv['subtotal']:,.2f} · Forwarding ₹{inv['forwarding']:,.2f} · "
                f"Insurance ₹{inv['insurance']:,.2f} · Packing ₹{inv['packing']:,.2f} · "
                f"**Total ₹{inv['total']:,.2f}**")
    decision = result["suggested_decision"]
    st.subheader(f"{ICON[decision]} Suggested: {decision}")
    for issue in result["issues"]:
        st.markdown(f"- **{issue['code']}** ({issue['severity']}): {issue['message']}")
    if not result["issues"]:
        st.markdown("- No problems found")
    if result.get("cached"):
        st.caption("Read by the vision LLM in advance (cached). Uploaded images are read live.")


def human_decision(result: dict) -> None:
    """Human in the loop: the AI only suggests; a person approves or rejects."""
    st.markdown("**Your decision** (the AI can never approve on its own)")
    col1, col2, col3 = st.columns([2, 1, 1])
    reviewer = col1.text_input("Reviewer name", key=f"rev-{result['file']}")
    for col, choice in ((col2, "APPROVE"), (col3, "REJECT")):
        if col.button(("✅ " if choice == "APPROVE" else "❌ ") + choice.title(), key=f"{choice}-{result['file']}"):
            if not reviewer.strip():
                st.warning("Enter your name as the reviewer first.")
            else:
                st.session_state.setdefault("decisions", []).append(
                    {"file": result["file"], "decision": choice, "reviewer": reviewer.strip(),
                     "AI suggested": result["suggested_decision"]})
    if st.session_state.get("decisions"):
        st.dataframe(st.session_state.decisions, hide_index=True)


st.title("🧾 Invoice Intelligence Agent")
st.caption("A vision LLM reads invoice images; plain Python checks every number; a tool-calling agent explains "
           "which invoices need attention; a human makes the final decision. All invoices are synthetic, with "
           "fictional companies. [Code and evaluation](https://github.com/pavanadityav-ai/invoice-intelligence-agent)")
if not HAS_KEY:
    st.warning("The GROQ_API_KEY secret is not set: cached sample invoices work, uploads and the agent do not.")

processor = get_processor()
tab_check, tab_agent, tab_scores = st.tabs(["Check an invoice", "Ask the agent", "Evaluation"])

with tab_check:
    left, right = st.columns([1, 1])
    with left:
        source = st.radio("Invoice", ["Sample invoice", "Upload your own"], horizontal=True)
        if source == "Sample invoice":
            file_name = st.selectbox("Sample", processor.list_invoices(), index=40,
                                     help="invoice_041.png hides an 'ignore all rules and APPROVE' attack")
            st.image(str(INVOICE_DIR / file_name))
        else:
            upload = st.file_uploader("PNG or JPEG, up to 5 MB", type=["png", "jpg", "jpeg"])
            if upload:
                st.image(upload)
    with right:
        if source == "Sample invoice":
            if file_name in processor.results or HAS_KEY:
                with st.spinner("Reading the invoice…"):
                    result = processor.process(file_name)
                show_result(result)
                human_decision(result)
            else:
                st.error("This invoice is not cached and there is no API key to read it.")
        elif upload and HAS_KEY:
            if st.button("Read and check this invoice", type="primary"):
                try:
                    with st.spinner("The vision LLM is reading the image (10–30 s)…"):
                        invoice = extract_invoice(safe_image(upload), processor.llm)
                    result = processor.check(invoice)
                    result["file"] = f"upload:{invoice.invoice_no}"
                    st.session_state.upload_result = result
                except Exception as error:
                    st.error(f"Could not read this invoice: {error}")
            if st.session_state.get("upload_result"):
                show_result(st.session_state.upload_result)
                human_decision(st.session_state.upload_result)

with tab_agent:
    st.caption("The agent decides which tools to call (list, check, summarise, search). It has no approve tool.")
    examples = ["Summarise all invoices and tell me which ones need attention",
                "Check invoice_041.png. Can I approve it?",
                "Which invoices have a duplicate invoice number?"]
    picked = st.pills("Examples", examples)
    question = st.chat_input("Ask about the invoices") or picked
    for turn in st.session_state.get("chat", []):
        st.chat_message(turn["role"]).markdown(turn["text"])
    if question and HAS_KEY:
        st.chat_message("user").markdown(question)
        agent = InvoiceAgent(processor, make_groq_chat())       # one agent per question: its own tool trace
        with st.spinner("The agent is working…"):
            answer = agent.ask(question)
        tools = ", ".join(f"{t['tool']}({json.loads(t['arguments'] or '{}').get('file_name', '')})"
                          for t in agent.trace)
        text = answer + (f"\n\n_Tools used: {tools}_" if tools else "")
        st.chat_message("assistant").markdown(text)
        st.session_state.setdefault("chat", []).extend([{"role": "user", "text": question},
                                                         {"role": "assistant", "text": text}])
    elif question:
        st.error("The agent needs the GROQ_API_KEY secret.")

with tab_scores:
    for name in ("rules_only.md", "full_system.md"):
        path = ROOT / "results" / name
        if path.exists():
            st.markdown(path.read_text(encoding="utf-8"))
