"""Plain-text helpers: sentences, packing sentences into chunks, halves, previews."""
from __future__ import annotations

import re

# ---- sentences and chunking -----------------------------------------------------------------
_SENT_END = re.compile(r"(?<=[.!?।॥۔])[\"'”’)\]]*\s+")


def split_sentences(text: str) -> list[str]:
    out: list[str] = []
    for para in re.split(r"\n\s*\n", text):
        for line in para.split("\n"):
            line = line.strip()
            if line:
                out.extend(s.strip() for s in _SENT_END.split(line) if s.strip())
    return out


def _split_long(sentence: str, max_chars: int) -> list[str]:
    """Split an over-long sentence at clause marks, then at spaces; never inside a word."""
    if len(sentence) <= max_chars:
        return [sentence]
    pieces = re.split(r"(?<=[,;:،])\s+", sentence)
    if len(pieces) == 1:
        pieces = sentence.split(" ")
    out, cur = [], ""
    for p in pieces:
        if len(p) > max_chars:  # a single enormous token: hard split as a last resort
            if cur:
                out.append(cur)
                cur = ""
            out.extend(p[i:i + max_chars] for i in range(0, len(p), max_chars))
            continue
        cand = f"{cur} {p}".strip()
        if len(cand) <= max_chars:
            cur = cand
        else:
            out.append(cur)
            cur = p
    if cur:
        out.append(cur)
    return out


def _pack(sentences: list[str], max_chars: int) -> list[str]:
    out, cur = [], ""
    for s in sentences:
        for piece in _split_long(s, max_chars):
            cand = f"{cur} {piece}".strip()
            if len(cand) <= max_chars:
                cur = cand
            else:
                if cur:
                    out.append(cur)
                cur = piece
    if cur:
        out.append(cur)
    return out


def halve(text: str) -> tuple[str, str]:
    """Split text near its middle on a sentence or paragraph boundary."""
    sents = split_sentences(text)
    if len(sents) >= 2:
        total, acc = len(text), 0
        for i, s in enumerate(sents):
            acc += len(s)
            if acc >= total / 2:
                return " ".join(sents[: i + 1]), " ".join(sents[i + 1:]) or ""
    mid = len(text) // 2
    space = text.rfind(" ", 0, mid)
    cut = space if space > 0 else mid
    return text[:cut].strip(), text[cut:].strip()


def preview(text: str, limit: int = 600) -> tuple[str, bool]:
    text = text.strip()
    if len(text) <= limit:
        return text, False
    cut = text.rfind(" ", 0, limit)
    return text[: cut if cut > limit * 0.6 else limit].rstrip() + " …", True
