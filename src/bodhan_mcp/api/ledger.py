"""Rupee cost estimates, reservations against the budget, and actual totals per model.

Every paid call reserves its estimated cost first; if the reservation would push spend past the
budget, the call is refused before any request is sent. After the call the reservation is settled
with the actual cost (translation is billed on real output tokens).
"""
from __future__ import annotations

import itertools
import threading
from dataclasses import dataclass

from bodhan_mcp import config
from bodhan_mcp.errors import ToolError


def estimate_inr(capability: str, *, seconds: float = 0.0, chars: int = 0, out_tokens: int = 0,
                 images: int = 0) -> float:
    if capability == "transcribe":
        return seconds / 60.0 * config.PRICE_TRANSCRIBE_PER_MIN
    if capability == "translate":
        return out_tokens / 10_000 * config.PRICE_TRANSLATE_PER_10K_OUT_TOKENS
    if capability == "speak":
        return chars / 10_000 * config.PRICE_SPEAK_PER_10K_CHARS
    if capability == "ocr":
        return images * config.PRICE_OCR_PER_IMAGE
    raise ValueError(f"unknown capability {capability}")


@dataclass
class Reservation:
    id: int
    capability: str
    amount: float


class CostLedger:
    def __init__(self, max_inr: float | None = None) -> None:
        self.max_inr = max_inr
        self.spent: dict[str, float] = {c: 0.0 for c in config.CAPABILITIES}
        self.calls: dict[str, int] = {c: 0 for c in config.CAPABILITIES}
        self._reserved: dict[int, Reservation] = {}
        self._ids = itertools.count(1)
        self._lock = threading.Lock()

    @property
    def total(self) -> float:
        return sum(self.spent.values())

    def remaining(self) -> float | None:
        if self.max_inr is None:
            return None
        with self._lock:
            return self.max_inr - self.total - sum(r.amount for r in self._reserved.values())

    def reserve(self, capability: str, amount: float) -> Reservation:
        with self._lock:
            committed = self.total + sum(r.amount for r in self._reserved.values())
            if self.max_inr is not None and committed + amount > self.max_inr + 1e-9:
                raise ToolError(
                    "budget_exceeded",
                    f"This {capability} call (about Rs {amount:.4f}) would exceed the budget of "
                    f"Rs {self.max_inr:.2f}; Rs {self.max_inr - committed:.4f} remains.",
                    "Stop and report what was completed, or re-run with a larger --max-cost-inr.",
                    retryable=False,
                    details={"estimate_inr": round(amount, 4),
                             "remaining_inr": round(self.max_inr - committed, 4)},
                )
            r = Reservation(next(self._ids), capability, amount)
            self._reserved[r.id] = r
            return r

    def settle(self, reservation: Reservation, actual: float) -> None:
        with self._lock:
            self._reserved.pop(reservation.id, None)
            self.spent[reservation.capability] += actual
            self.calls[reservation.capability] += 1

    def release(self, reservation: Reservation) -> None:
        with self._lock:
            self._reserved.pop(reservation.id, None)

    def summary(self) -> dict[str, object]:
        with self._lock:
            return {
                "total_inr": round(self.total, 4),
                "by_model_inr": {k: round(v, 4) for k, v in self.spent.items()},
                "calls": dict(self.calls),
                "max_inr": self.max_inr,
            }
