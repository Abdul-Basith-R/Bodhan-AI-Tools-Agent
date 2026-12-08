"""File sandbox and artifact registry.

Tools read only from allowed input roots (plus files they produced) and write only under the
output folder. Every file a tool writes is registered with its provenance, which is how the agent
proves that Indian-language text came from a Bodhan model and not from the LLM.
"""
from __future__ import annotations

import hashlib
import re
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from bodhan_mcp.errors import ToolError

# input: the user's file; bodhan: written by a Bodhan model; extracted: text code read out of the user's
# own .docx/.pptx (plus OCR of its pictures); llm_english: English the LLM wrote; derived: anything else.
Origin = Literal["input", "bodhan", "extracted", "llm_english", "derived"]
_DENIED_PARTS = {".env", ".git", ".ssh", ".aws", "id_rsa", ".netrc"}


@dataclass
class Artifact:
    path: str
    kind: str                 # audio | text | markdown | subtitles | json | image
    origin: Origin            # where the content came from
    tool: str = ""
    model: str = ""
    language: str = ""
    sha256: str = ""
    meta: dict[str, Any] = field(default_factory=dict)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


_KNOWN_SUFFIXES = (".md", ".markdown", ".txt", ".srt", ".json", ".mp3", ".wav", ".csv")


def _strip_known_suffix(stem: str) -> str:
    """'summary_ta.md' -> 'summary_ta', so a caller-supplied name never gets a second extension."""
    while stem.lower().endswith(_KNOWN_SUFFIXES):
        stem = stem[: stem.rfind(".")]
    return stem


def safe_stem(text: str, default: str = "output") -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("._-")
    return stem[:60] or default


class Workspace:
    """Allowed roots for reading, an output folder for writing, and a provenance registry."""

    def __init__(self, out_dir: Path | str, input_roots: list[Path | str] | None = None) -> None:
        self.out_dir = Path(out_dir).resolve()
        self.artifacts_dir = self.out_dir / "artifacts"
        self.work_dir = self.out_dir / ".work"
        for d in (self.out_dir, self.artifacts_dir, self.work_dir):
            d.mkdir(parents=True, exist_ok=True)
        roots = [Path(r).resolve() for r in (input_roots or [Path.cwd()])]
        self.input_roots = roots + [self.out_dir]
        self._lock = threading.Lock()
        self._artifacts: dict[str, Artifact] = {}
        self._counter = 0

    # ---- reading ---------------------------------------------------------------------------
    def resolve_input(self, path: str | Path) -> Path:
        """Return an existing, allowed path or raise file_not_found / path_not_allowed."""
        if not str(path).strip():
            raise ToolError("invalid_input", "An empty path was given.", "Pass the file's path.")
        raw = Path(str(path)).expanduser()
        candidates = [raw] if raw.is_absolute() else [Path.cwd() / raw] + [r / raw for r in self.input_roots]
        found = next((c.resolve() for c in candidates if c.exists()), None)
        if found is None:
            raise ToolError(
                "file_not_found",
                f"File not found: {path}",
                "Check the path. Inputs are the files given with --files; produced files are listed "
                "in earlier tool results.",
                details={"path": str(path)},
            )
        if any(part.lower() in _DENIED_PARTS for part in found.parts):
            raise ToolError("path_not_allowed", f"Access to {found.name} is not allowed.",
                            "Secrets and repository internals are never readable by tools.")
        if not any(found == r or r in found.parents for r in self.input_roots):
            raise ToolError(
                "path_not_allowed",
                f"{found} is outside the allowed folders.",
                "Allowed folders: " + ", ".join(str(r) for r in self.input_roots),
                details={"allowed_roots": [str(r) for r in self.input_roots]},
            )
        if found.is_dir():
            raise ToolError("invalid_input", f"{found} is a folder, not a file.", "Pass a single file.")
        return found

    # ---- writing ---------------------------------------------------------------------------
    def new_path(self, stem: str, suffix: str, *, work: bool = False) -> Path:
        """A unique path in artifacts/ (or .work/ for intermediates)."""
        base = self.work_dir if work else self.artifacts_dir
        with self._lock:
            self._counter += 1
            n = self._counter
        stem = _strip_known_suffix(stem)
        candidate = base / f"{safe_stem(stem)}{suffix}"
        if candidate.exists():
            candidate = base / f"{safe_stem(stem)}_{n}{suffix}"
        return candidate

    def work_subdir(self, name: str) -> Path:
        with self._lock:
            self._counter += 1
            n = self._counter
        d = self.work_dir / f"{safe_stem(name)}_{n}"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def register(self, path: Path, *, kind: str, origin: Origin, tool: str = "", model: str = "",
                 language: str = "", **meta: Any) -> Artifact:
        path = Path(path).resolve()
        art = Artifact(path=str(path), kind=kind, origin=origin, tool=tool, model=model,
                       language=language, sha256=sha256_file(path), meta=meta)
        with self._lock:
            self._artifacts[str(path)] = art
        return art

    def provenance(self, path: str | Path) -> Artifact | None:
        try:
            key = str(Path(path).resolve())
        except OSError:
            return None
        with self._lock:
            return self._artifacts.get(key)

    def is_input_file(self, path: str | Path) -> bool:
        p = Path(path).resolve()
        return not (p == self.out_dir or self.out_dir in p.parents)

    def artifacts(self) -> list[dict[str, Any]]:
        with self._lock:
            return [asdict(a) for a in self._artifacts.values()]

    def display(self, path: str | Path) -> str:
        """Path relative to the output folder when inside it, for compact LLM-facing results."""
        p = Path(path).resolve()
        try:
            return str(p.relative_to(self.out_dir)).replace("\\", "/")
        except ValueError:
            return str(p)
