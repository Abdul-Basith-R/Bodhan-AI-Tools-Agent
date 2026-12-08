"""trace.jsonl: one JSON line per event, flushed as it happens, so a crashed run still has a trace."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any


class Trace:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.started = time.time()
        self._lock = threading.Lock()
        self._fh = path.open("w", encoding="utf-8")
        self.events: list[dict[str, Any]] = []

    def log(self, event: str, step: int | None = None, **fields: Any) -> None:
        record = {"t": round(time.time() - self.started, 3), "event": event}
        if step is not None:
            record["step"] = step
        record.update(fields)
        with self._lock:
            self.events.append(record)
            self._fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
            self._fh.flush()

    def close(self) -> None:
        with self._lock:
            if not self._fh.closed:
                self._fh.close()


class JsonlFile:
    """An append-only JSON-lines file, flushed per record (llm_calls.jsonl, bodhan_calls.jsonl)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._fh = path.open("w", encoding="utf-8")

    def write(self, record: dict[str, Any]) -> None:
        with self._lock:
            if not self._fh.closed:
                self._fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
                self._fh.flush()

    def close(self) -> None:
        with self._lock:
            if not self._fh.closed:
                self._fh.close()


def summarize_result(name: str, result: dict[str, Any]) -> dict[str, Any]:
    """A compact view of a tool result for the trace: status, key fields, paths, cost."""
    out: dict[str, Any] = {"ok": result.get("ok"), "cost_inr": result.get("cost_inr", 0.0),
                           "cached_calls": result.get("cached_calls", 0)}
    if not result.get("ok"):
        out["error"] = result.get("error")
        return out
    data = result.get("data") or {}
    keep = {}
    for k, v in data.items():
        if k.startswith("untrusted") or k in ("page_files", "voices", "checks"):
            continue
        if isinstance(v, str) and len(v) > 200 and not k.endswith(("path", "paths")):
            v = v[:200] + "..."  # paths stay whole: the eval harness follows files from step to step
        keep[k] = v
    out["data"] = keep
    if result.get("warnings"):
        out["warnings"] = result["warnings"]
    return out
