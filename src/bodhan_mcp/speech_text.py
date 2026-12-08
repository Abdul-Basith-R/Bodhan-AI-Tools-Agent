"""Text for speech and text heard back: what is sent to Indic-Speak, and how a transcript is
compared with the text that was spoken (CER, repeats, transcriber noise)."""
from __future__ import annotations

import re
import unicodedata
from collections import Counter

from bodhan_mcp.formats.markdown import parse_markdown, parse_table
from bodhan_mcp.lang.numbers import ascii_digits
from bodhan_mcp.lang.script import nfc, script_of_char
from bodhan_mcp.text import _split_long, split_sentences


def chunk_for_tts(text: str, max_chars: int = 240) -> list[str]:
    """Whole sentences packed up to max_chars; paragraphs never merged into one request."""
    chunks: list[str] = []
    for para in re.split(r"\n\s*\n", text.strip()):
        cur = ""
        for sent in split_sentences(para):
            for piece in _split_long(sent, max_chars):
                cand = f"{cur} {piece}".strip()
                if len(cand) <= max_chars:
                    cur = cand
                else:
                    if cur:
                        chunks.append(cur)
                    cur = piece
        if cur:
            chunks.append(cur)
    return [c for c in chunks if c.strip()]


# ---- comparison -----------------------------------------------------------------------------
def _comparable(text: str) -> str:
    text = ascii_digits(nfc(text)).lower()
    return "".join(c for c in text if not c.isspace() and unicodedata.category(c)[0] not in "PSZ")


def cer(reference: str, hypothesis: str) -> float:
    """Character error rate after normalisation (NFC, digits, case, no spaces or punctuation)."""
    ref, hyp = _comparable(reference), _comparable(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    prev = list(range(len(hyp) + 1))
    for i, rc in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, hc in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rc != hc))
        prev = cur
    return prev[-1] / len(ref)


_BRAHMIC_BASES = range(0x0900, 0x0D80, 0x80)


def fold_spelling(text: str) -> str:
    """Spellings that sound the same compare equal: candrabindu folds to anusvara (जाँच / जांच, seen
    live when Indic-Translate and Indic-Transcribe spelled the same word differently), nukta and
    zero-width joiners are dropped."""
    out = []
    for c in nfc(text):
        cp = ord(c)
        if c in ("\u200c", "\u200d"):
            continue
        base = next((b for b in _BRAHMIC_BASES if b <= cp < b + 0x80), None)
        if base is not None and cp - base == 0x3C:
            continue
        out.append(chr(base + 0x02) if base is not None and cp - base == 0x01 else c)
    return "".join(out)


def repeated_phrases(reference: str, hypothesis: str, n: int = 3) -> list[str]:
    """Word n-grams heard more often than they are written (a TTS loop). A phrase the text itself
    repeats is not a repetition, nor is one that only differs from a written phrase in spelling."""
    from difflib import SequenceMatcher

    def grams(t: str) -> Counter[str]:
        cleaned = "".join(c if (c.isalnum() or unicodedata.category(c) in ("Mn", "Mc")) else " "
                          for c in fold_spelling(t).lower())
        words = cleaned.split()
        return Counter(" ".join(words[i:i + n]) for i in range(len(words) - n + 1))

    ref, hyp = grams(reference), grams(hypothesis)
    out = []
    for g, count in hyp.items():
        if count < 2 or count <= ref.get(g, 0):
            continue
        if any(rc >= count and SequenceMatcher(None, g, r).ratio() >= 0.8 for r, rc in ref.items()):
            continue
        out.append(g)
    return out[:5]


# A unit of 1-3 characters (not digits: phone numbers repeat legitimately) repeated 8+ times in a row.
_NOISE_RUN = re.compile(r"([^\s\d]{1,3}?)\1{7,}")


def split_noise(text: str) -> tuple[str, int]:
    """Indic-Transcribe sometimes hears a few words correctly and then emits one character hundreds
    of times (seen live, 8 Dec: 'कल सुबह सेवेन फिफ्टीन बजेୄୄୄୄୄ…'). Indic-Translate then 'translated'
    that noise into an invented story. Returns the text with noise runs removed, and how many
    characters were removed."""
    noise = sum(len(m.group(0)) for m in _NOISE_RUN.finditer(text))
    if not noise:
        return text, 0
    return " ".join(_NOISE_RUN.sub(" ", text).split()), noise


# ---- speech helpers -------------------------------------------------------------------------
def speakable(markdown: str) -> str:
    """Markdown to text a voice can read: no table pipes, list markers, emphasis or code."""
    out: list[str] = []
    for b in parse_markdown(markdown):
        if b.kind == "code":
            continue
        if b.kind == "table":
            for row in parse_table(b.text):
                if row != ["---"] and any(c.strip() for c in row):
                    out.append(", ".join(c for c in row if c.strip()) + ".")
            continue
        t = b.text
        t = re.sub(r"<!--.*?-->", "", t, flags=re.S)
        t = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", t)
        t = re.sub(r"^\s*#{1,6}\s*", "", t, flags=re.M)
        t = re.sub(r"^\s*([-*+]|\d+[.)])\s+", "", t, flags=re.M)
        t = re.sub(r"[*_`]{1,3}", "", t)
        t = t.replace("$$", "").replace("$", "")
        lines = [ln.strip() for ln in t.split("\n") if ln.strip()]
        if b.kind == "paragraph":  # wrapped lines of one paragraph (e.g. from a scan) are one unit
            lines = [re.sub(r"(\w)- (\w)", r"\1\2", " ".join(lines))] if lines else []
        for ln in lines:
            out.append(ln if re.search(r"[.!?\u0964\u0965\u06d4:;]$", ln) else ln + ".")
    return "\n\n".join(unbracket(o) for o in out)


def unbracket(text: str) -> str:
    """Brackets as pauses. Seen live (8 Dec): Indic-Speak skipped words in brackets, in two of two
    Malayalam lines ("ഗാർഡ് ശമ്പളം (വാർഷികം)" lost "yearly"), even when re-made on their own."""
    t = re.sub(r"\s*[(\[{]\s*", ", ", text)
    t = re.sub(r"\s*[)\]}]\s*", ", ", t)
    t = re.sub(r"(,\s*)+(?=[.!?,;:\u0964\u0965]|$)", "", t)   # no comma before an end mark
    t = re.sub(r"(,\s*){2,}", ", ", t)
    t = re.sub(r"(?<=[.!?;:\u0964\u0965])\s*,\s*", " ", t)    # nor after one
    return re.sub(r"^\s*,\s*", "", t).strip()


def speech_match(reference: str, hypothesis: str, script: str) -> dict[str, float | bool | list[str]]:
    """Compare expected text with a back-transcription of generated speech.

    recall  = share of the expected letters heard back (low => omission or truncation)
    ratio   = heard letters / expected letters (high => repetition or looping)
    repeats = word 3-grams heard more often than written
    CER is reported for reference; numbers read out as words inflate it, so pass/fail uses recall.
    """
    from difflib import SequenceMatcher

    def keep(t: str) -> str:
        letters = "".join(c for c in nfc(t) if script_of_char(c) == script
                          and (c.isalpha() or unicodedata.category(c) in ("Mn", "Mc")))
        return letters if len(letters) >= 5 else _comparable(t)

    ref, hyp = keep(reference), keep(hypothesis)
    if not ref:
        return {"cer": 0.0, "recall": 1.0, "ratio": 1.0, "repeats": [], "passed": True}
    sm = SequenceMatcher(None, ref, hyp, autojunk=False)
    matched = sum(b.size for b in sm.get_matching_blocks())
    recall = matched / len(ref)
    ratio = len(hyp) / len(ref)
    # A real loop makes the audio longer than the text; a "repeat" at the same length is a spelling
    # variant. Numbers are spoken as words, so each digit in the text allows extra heard letters.
    repeats = repeated_phrases(reference, hypothesis) if ratio > 1.06 else []
    allowance = 40 + 8 * sum(ch.isdigit() for ch in reference)
    passed = recall >= 0.85 and not repeats and (ratio <= 1.5 or len(hyp) - len(ref) <= allowance)
    return {"cer": round(cer(ref, hyp), 4), "recall": round(recall, 4), "ratio": round(ratio, 3),
            "repeats": repeats, "passed": passed}
