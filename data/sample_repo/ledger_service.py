"""Payment Ledger API Service — Staging Reference Module."""

from dataclasses import dataclass
from decimal import Decimal
from typing import Optional


@dataclass
class TransferRequest:
    idempotency_key: str
    source_account: str
    destination_account: str
    amount_cents: int
    currency: str = "USD"


def validate_transfer(req: TransferRequest) -> Optional[str]:
    if not req.idempotency_key or len(req.idempotency_key) < 8:
        return "Idempotency-Key header must be at least 8 characters"
    if req.amount_cents <= 0:
        return "Transfer amount must be positive"
    if req.source_account == req.destination_account:
        return "Source and destination accounts cannot match"
    return None


def compute_fee_bps(amount_cents: int, bps: int = 25) -> int:
    """Compute basis-point fee using Decimal rounding to avoid float drift."""
    return int((Decimal(amount_cents) * Decimal(bps) / Decimal(10000)).quantize(Decimal("1")))
