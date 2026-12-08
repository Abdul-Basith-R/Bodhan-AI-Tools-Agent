"""What every tool receives: settings, the Bodhan client, the workspace, and a per-call meter.

`run_tool` is the only entry point used by the MCP server and the agent. It validates arguments,
runs the tool, and always returns the ToolResponse envelope as a dict; it never raises.
"""
from __future__ import annotations

import dataclasses
import logging
import threading
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from bodhan_mcp.api.client import BodhanClient, CallResult
from bodhan_mcp.config import Settings
from bodhan_mcp.errors import ToolError
from bodhan_mcp.lang import numbers
from bodhan_mcp.workspace import Workspace

log = logging.getLogger("bodhan_mcp.tools")
A = TypeVar("A")
B = TypeVar("B")


@dataclass
class Meter:
    cost_inr: float = 0.0
    calls: int = 0
    cached_calls: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, r: CallResult) -> None:
        with self._lock:
            self.calls += 1
            self.cost_inr += r.cost_inr
            self.cached_calls += int(r.cached)


@dataclass
class ToolContext:
    settings: Settings
    client: BodhanClient
    workspace: Workspace
    verifications: dict[str, dict[str, Any]] = field(default_factory=dict)
    meter: Meter = field(default_factory=Meter)
    warnings: list[str] = field(default_factory=list)
    digit_runs: list[int] = field(default_factory=list)  # spoken numbers sent to Indic-Translate as digits

    @property
    def limits(self):  # noqa: ANN201 - Limits
        return self.settings.limits

    def fork(self) -> ToolContext:
        """A copy sharing client, workspace and verifications, with its own meter and warnings."""
        return dataclasses.replace(self, meter=Meter(), warnings=[], digit_runs=[])

    def warn(self, message: str) -> None:
        self.warnings.append(message)

    # metered model calls
    def transcribe(self, wav: bytes, language: str | None, seconds: float) -> str:
        r = self.client.transcribe(wav, language, seconds)
        self.meter.add(r)
        return r.data["text"]

    def translate(self, text: str, target: str, script: str = "native") -> dict[str, Any]:
        # Numbers spoken in English come back from Indic-Transcribe as English words in the script
        # ("सेवन फिफ्टीन"), which Indic-Translate guessed wrong live (5:15, 15:00). Send digits.
        text, n = numbers.as_digits(text)
        if n:
            self.digit_runs.append(n)  # list.append is safe from pmap's threads
        r = self.client.translate(text, target, script)
        self.meter.add(r)
        return r.data

    def speak(self, text: str, voice: str, lang: str, style: str | None) -> bytes:
        r = self.client.speak(text, voice, lang, style)
        self.meter.add(r)
        return r.data

    def ocr(self, image: bytes, mime: str, max_tokens: int | None = None) -> dict[str, Any]:
        r = self.client.ocr(image, mime, "markdown", max_tokens)
        self.meter.add(r)
        return r.data

    def require_budget(self, estimate: float, what: str, hint: str) -> None:
        """Refuse a whole job before its first paid call if the remaining budget cannot cover it,
        so money is never spent on a job that cannot finish."""
        remaining = self.client.ledger.remaining()
        if remaining is not None and estimate > remaining + 1e-9:
            raise ToolError("budget_exceeded",
                            f"{what} costs about Rs {estimate:.2f}; only Rs {max(remaining, 0):.2f} of the "
                            "budget remains.", hint, retryable=False,
                            details={"estimate_inr": round(estimate, 4), "remaining_inr": round(max(remaining, 0), 4)})

    def pmap(self, fn: Callable[[A], B], items: Iterable[A]) -> list[B]:
        """Run fn over items in parallel (bounded), preserving order; the first error propagates."""
        items = list(items)
        if len(items) <= 1:
            return [fn(i) for i in items]
        with ThreadPoolExecutor(max_workers=min(len(items), self.settings.max_concurrency)) as pool:
            return list(pool.map(fn, items))


@dataclass
class ToolSpec:
    name: str
    description: str
    input_model: type[BaseModel]
    output_model: type[BaseModel]
    fn: Callable[[ToolContext, Any], BaseModel]
    paid: bool = True


def _validation_message(err: ValidationError) -> str:
    parts = []
    for e in err.errors():
        loc = ".".join(str(x) for x in e.get("loc", ())) or "arguments"
        parts.append(f"{loc}: {e.get('msg')}")
    return "; ".join(parts)


def envelope_error(err: ToolError, meter: Meter | None = None, warnings: list[str] | None = None) -> dict:
    return {"ok": False, "data": None, "error": err.to_dict(),
            "cost_inr": round(meter.cost_inr, 5) if meter else 0.0,
            "cached_calls": meter.cached_calls if meter else 0, "warnings": warnings or []}


def run_tool(spec: ToolSpec, ctx: ToolContext, arguments: dict[str, Any] | None) -> dict[str, Any]:
    """Validate, run and wrap one tool call. Never raises."""
    started = time.monotonic()
    try:
        inp = spec.input_model.model_validate(arguments or {})
    except ValidationError as exc:
        return envelope_error(ToolError(
            "invalid_input", f"Invalid arguments for {spec.name}: {_validation_message(exc)}",
            "Fix the arguments to match the tool's input schema."))
    call = ctx.fork()
    try:
        data = spec.fn(call, inp)
    except ToolError as err:
        log.info("%s failed: %s", spec.name, err.code)
        return envelope_error(err, call.meter, call.warnings)
    except Exception as exc:  # a bug: report it as data, never crash the caller
        log.exception("%s crashed", spec.name)
        return envelope_error(ToolError("internal_error", f"{type(exc).__name__}: {exc}",
                                        "This is a bug in the tool server; try another approach."),
                              call.meter, call.warnings)
    log.info("%s ok in %.1f s, Rs %.4f", spec.name, time.monotonic() - started, call.meter.cost_inr)
    return {"ok": True, "data": data.model_dump(mode="json"), "error": None,
            "cost_inr": round(call.meter.cost_inr, 5), "cached_calls": call.meter.cached_calls,
            "warnings": call.warnings}
