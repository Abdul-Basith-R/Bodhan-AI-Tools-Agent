"""On-disk cache of every Bodhan response, keyed by the exact input.

Key = SHA-256 of (model, route, canonical parameters, SHA-256 of the input bytes). The same input
is therefore never sent to the same model twice, within a run or across reruns. A per-key lock
also de-duplicates identical calls that are in flight at the same moment.
"""
from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from typing import Any


def content_hash(data: bytes | str) -> str:
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def cache_key(model: str, route: str, params: dict[str, Any], payload: bytes | str) -> str:
    canonical = json.dumps({"model": model, "route": route, "params": params,
                            "payload": content_hash(payload)}, sort_keys=True, ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class DiskCache:
    def __init__(self, root: Path | str, enabled: bool = True) -> None:
        self.root = Path(root)
        self.enabled = enabled
        self.hits = 0
        self.misses = 0
        self.avoided_inr = 0.0
        self._locks: dict[str, threading.Lock] = {}
        self._guard = threading.Lock()
        if enabled:
            self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.bin"

    def lock_for(self, key: str) -> threading.Lock:
        with self._guard:
            return self._locks.setdefault(key, threading.Lock())

    def get(self, key: str) -> bytes | None:
        if not self.enabled:
            return None
        p = self._path(key)
        if p.exists():
            return p.read_bytes()
        return None

    def put(self, key: str, value: bytes) -> None:
        if not self.enabled:
            return
        p = self._path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_bytes(value)
        tmp.replace(p)  # atomic on the same filesystem

    def record_hit(self, avoided_inr: float) -> None:
        with self._guard:
            self.hits += 1
            self.avoided_inr += avoided_inr

    def record_miss(self) -> None:
        with self._guard:
            self.misses += 1

    def stats(self) -> dict[str, Any]:
        return {"hits": self.hits, "misses": self.misses, "avoided_inr": round(self.avoided_inr, 4)}
