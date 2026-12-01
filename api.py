"""REST API (FastAPI): other systems can send an invoice image and get the check result.

Run:  uvicorn api:app --reload     then open http://127.0.0.1:8000/docs
"""
import tempfile
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile

from invoice_agent.extractor import extract_invoice, make_groq_vision_llm
from invoice_agent.processor import InvoiceProcessor

MAX_BYTES = 5 * 1024 * 1024
app = FastAPI(title="Invoice Intelligence API", version="1.0")
vision = make_groq_vision_llm()
processor = InvoiceProcessor(vision)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/check")
async def check(file: UploadFile):
    if file.content_type not in {"image/png", "image/jpeg"}:
        raise HTTPException(415, "Only PNG or JPEG images are accepted")
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "File is larger than 5 MB")
    suffix = ".png" if file.content_type == "image/png" else ".jpg"
    with tempfile.NamedTemporaryFile(suffix=suffix) as tmp:   # private temp copy, deleted afterwards
        Path(tmp.name).write_bytes(data)
        try:
            invoice = extract_invoice(tmp.name, vision)
        except ValueError as error:
            raise HTTPException(422, f"Could not read the invoice: {error}")
    return processor.check(invoice)   # suggestion only: a human makes the final decision
