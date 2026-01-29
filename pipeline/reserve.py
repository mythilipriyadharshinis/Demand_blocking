"""
Step 4: Execute Demand Blocking (Reserve)
Simulates/executes a block action:
- Reserve X rooms from Supplier Y for Date Range D
- Lock fixed negotiated rate OR preferred allocation
- Store confirmation for availability boost (inventory protection)
"""
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional
import json
import uuid

from pipeline.decide import DecideOutput, BlockDecision


@dataclass
class BlockConfirmation:
    """Confirmation of an executed block."""

    block_id: str
    property_id: str
    block_start: str
    block_end: str
    rooms_per_night: int
    supplier: str
    rate_type: str  # "fixed_negotiated" | "preferred_allocation"
    confirmed_at: str
    status: str  # "confirmed" | "pending" | "failed"
    message: str = ""

    def to_dict(self) -> dict:
        return {
            "block_id": self.block_id,
            "property_id": self.property_id,
            "block_start": self.block_start,
            "block_end": self.block_end,
            "rooms_per_night": self.rooms_per_night,
            "supplier": self.supplier,
            "rate_type": self.rate_type,
            "confirmed_at": self.confirmed_at,
            "status": self.status,
            "message": self.message,
        }


# In-memory store for simulated blocks (replace with DB in production)
_block_store: list[dict] = []


def get_block_store() -> list[dict]:
    """Return all stored block confirmations (for API/reporting)."""
    return list(_block_store)


def run_reserve(
    decide_output: DecideOutput,
    rate_type: str = "fixed_negotiated",
    simulate: bool = True,
) -> list[BlockConfirmation]:
    """
    Execute demand blocking: for each block decision, reserve rooms with supplier.
    simulate=True: only store confirmation locally (no external supplier API).
    simulate=False: in production would call supplier API to reserve; for now still simulates.
    """
    confirmations: list[BlockConfirmation] = []
    now = datetime.utcnow().isoformat() + "Z"

    for d in decide_output.decisions:
        block_id = f"BLK-{uuid.uuid4().hex[:8].upper()}"

        if simulate:
            status = "confirmed"
            message = (
                f"Simulated block: {d.rooms_per_night} rooms reserved from {d.supplier} "
                f"for {d.block_start} to {d.block_end} (property {d.property_id}). "
                f"Inventory protection active."
            )
        else:
            # Placeholder for real supplier API call
            status = "confirmed"
            message = f"Block {block_id} submitted to {d.supplier}; awaiting confirmation."

        conf = BlockConfirmation(
            block_id=block_id,
            property_id=d.property_id,
            block_start=d.block_start,
            block_end=d.block_end,
            rooms_per_night=d.rooms_per_night,
            supplier=d.supplier,
            rate_type=rate_type,
            confirmed_at=now,
            status=status,
            message=message,
        )
        confirmations.append(conf)
        _block_store.append(conf.to_dict())

    return confirmations


def clear_block_store() -> None:
    """Clear in-memory block store (for tests)."""
    global _block_store
    _block_store = []
