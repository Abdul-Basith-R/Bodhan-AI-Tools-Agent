"""Markdown structure: blocks, tables, and chunks sized for Indic-Translate."""
from __future__ import annotations

import re
from dataclasses import dataclass

from bodhan_mcp.text import _pack, split_sentences


# ---- Markdown structure ---------------------------------------------------------------------
@dataclass
class Block:
    kind: str   # heading | paragraph | list | table | math | code | blank
    text: str


_TABLE_SEP = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")


def parse_markdown(text: str) -> list[Block]:
    lines = text.replace("\r\n", "\n").split("\n")
    blocks: list[Block] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        s = line.strip()
        if not s:
            i += 1
            continue
        if s.startswith("```"):
            j = i + 1
            while j < len(lines) and not lines[j].strip().startswith("```"):
                j += 1
            blocks.append(Block("code", "\n".join(lines[i:j + 1])))
            i = j + 1
            continue
        if s.startswith("$$"):
            j = i
            if not (s.endswith("$$") and len(s) > 2):
                j = i + 1
                while j < len(lines) and "$$" not in lines[j]:
                    j += 1
            blocks.append(Block("math", "\n".join(lines[i:j + 1])))
            i = j + 1
            continue
        if s.startswith("|") or (i + 1 < len(lines) and "|" in s and _TABLE_SEP.match(lines[i + 1] or "")):
            j = i
            while j < len(lines) and lines[j].strip() and "|" in lines[j]:
                j += 1
            blocks.append(Block("table", "\n".join(lines[i:j])))
            i = j
            continue
        if re.match(r"#{1,6}\s", s):
            blocks.append(Block("heading", line))
            i += 1
            continue
        if re.match(r"([-*+]|\d+[.)])\s", s):
            j = i
            while j < len(lines) and lines[j].strip() and (
                re.match(r"\s*([-*+]|\d+[.)])\s", lines[j]) or lines[j].startswith("  ")
            ):
                j += 1
            blocks.append(Block("list", "\n".join(lines[i:j])))
            i = j
            continue
        j = i
        while j < len(lines) and lines[j].strip() and not re.match(
            r"\s*(#{1,6}\s|```|\$\$|\||([-*+]|\d+[.)])\s)", lines[j]
        ):
            j += 1
        blocks.append(Block("paragraph", "\n".join(lines[i:max(j, i + 1)])))
        i = max(j, i + 1)
    return blocks


def render_markdown(blocks: list[Block]) -> str:
    return "\n\n".join(b.text.rstrip() for b in blocks if b.kind != "blank") + "\n"


def parse_table(text: str) -> list[list[str]]:
    rows = []
    for line in text.strip().split("\n"):
        s = line.strip()
        if _TABLE_SEP.match(s):
            rows.append(["---"])
            continue
        s = s[1:] if s.startswith("|") else s
        s = s[:-1] if s.endswith("|") else s
        rows.append([c.strip() for c in s.split("|")])
    return rows


def structure_counts(text: str) -> dict[str, int]:
    blocks = parse_markdown(text)
    tables = [parse_table(b.text) for b in blocks if b.kind == "table"]
    return {
        "headings": sum(b.kind == "heading" for b in blocks),
        "tables": len(tables),
        "table_rows": sum(len(t) for t in tables),
        "math_blocks": sum(b.kind == "math" for b in blocks),
        "inline_math": len(re.findall(r"(?<!\$)\$[^$\n]+\$(?!\$)", text)),
        "code_blocks": sum(b.kind == "code" for b in blocks),
    }


@dataclass
class Chunk:
    kind: str          # text | table | keep
    text: str


def chunk_for_translation(blocks: list[Block], max_chars: int = 2500) -> list[Chunk]:
    """Pack prose blocks up to max_chars; tables are their own chunk; code and display maths are
    kept untranslated. Oversized paragraphs are split at sentence boundaries."""
    chunks: list[Chunk] = []
    cur: list[str] = []

    def flush() -> None:
        if cur:
            chunks.append(Chunk("text", "\n\n".join(cur)))
            cur.clear()

    for b in blocks:
        if b.kind in ("code", "math"):
            flush()
            chunks.append(Chunk("keep", b.text))
            continue
        if b.kind == "table":
            flush()
            chunks.append(Chunk("table", b.text))
            continue
        if len(b.text) > max_chars:
            flush()
            for piece in _pack(split_sentences(b.text), max_chars):
                chunks.append(Chunk("text", piece))
            continue
        if sum(len(c) + 2 for c in cur) + len(b.text) > max_chars:
            flush()
        cur.append(b.text)
    flush()
    return chunks
