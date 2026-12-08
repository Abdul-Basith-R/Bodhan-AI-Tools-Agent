"""SRT building from transcription windows.

Indic-Transcribe returns text per request with no timestamps, so timing comes from the audio
windows we cut (28 s or less). Each window is split into sentence cues, and the window's time is
shared out by character count. That is approximate, and stated as a limitation.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from bodhan_mcp.text import split_sentences


@dataclass
class Cue:
    start: float
    end: float
    text: str


def fmt_ts(seconds: float) -> str:
    ms = int(round(max(0.0, seconds) * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def parse_ts(value: str) -> float:
    h, m, rest = value.strip().replace(".", ",").split(":")
    s, ms = rest.split(",")
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000


def window_to_cues(start: float, end: float, text: str, max_chars: int = 90) -> list[Cue]:
    pieces: list[str] = []
    for sent in split_sentences(text) or [text.strip()]:
        while len(sent) > max_chars:
            cut = sent.rfind(" ", 0, max_chars)
            cut = cut if cut > max_chars // 2 else max_chars
            pieces.append(sent[:cut].strip())
            sent = sent[cut:].strip()
        if sent:
            pieces.append(sent)
    merged: list[str] = []
    for piece in pieces:  # no orphan cues like "department." on screen for under a second
        if merged and len(piece) < 25 and len(merged[-1]) + len(piece) + 1 <= max_chars + 30:
            merged[-1] = f"{merged[-1]} {piece}"
        else:
            merged.append(piece)
    pieces = merged
    if not pieces:
        return []
    total = sum(len(p) for p in pieces) or 1
    cues, t = [], start
    for p in pieces:
        d = (end - start) * len(p) / total
        cues.append(Cue(round(t, 3), round(t + d, 3), p))
        t += d
    cues[-1].end = end
    return cues


def to_srt(cues: list[Cue]) -> str:
    return "\n".join(f"{i}\n{fmt_ts(c.start)} --> {fmt_ts(c.end)}\n{c.text}\n"
                     for i, c in enumerate(cues, 1))


def parse_srt(text: str) -> list[Cue]:
    cues = []
    for block in re.split(r"\n\s*\n", text.replace("\r\n", "\n").strip()):
        lines = [ln for ln in block.split("\n") if ln.strip()]
        if len(lines) >= 2 and "-->" in lines[1]:
            a, b = lines[1].split("-->")
            cues.append(Cue(parse_ts(a), parse_ts(b), "\n".join(lines[2:])))
        elif len(lines) >= 1 and "-->" in lines[0]:
            a, b = lines[0].split("-->")
            cues.append(Cue(parse_ts(a), parse_ts(b), "\n".join(lines[1:])))
    return cues
