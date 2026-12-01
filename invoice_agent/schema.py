"""The invoice data model. Pydantic checks types and required fields automatically,
so a bad LLM extraction (missing field, text instead of a number) fails loudly
instead of silently entering the system."""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class LineItem(BaseModel):
    description: str
    quantity: float = Field(gt=0)
    unit: str
    rate: float = Field(ge=0)
    amount: float = Field(ge=0)


class Invoice(BaseModel):
    invoice_no: str
    date: Optional[str] = None          # YYYY-MM-DD; None if missing on the invoice
    seller: str
    buyer: str
    items: list[LineItem] = Field(min_length=1)
    subtotal: float
    forwarding_pct: float = Field(ge=0, le=100)   # % of subtotal
    forwarding: float
    insurance: float                     # policy: 0.3% of subtotal
    packing: float = 0.0                 # fixed amount, entered manually
    total: float


INSURANCE_PCT = 0.3
