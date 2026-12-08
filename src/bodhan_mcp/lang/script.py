"""Which script a text is in, and a first guess at its language (code only, no model)."""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass

# ---- scripts --------------------------------------------------------------------------------
SCRIPT_RANGES: dict[str, list[tuple[int, int]]] = {
    "Devanagari": [(0x0900, 0x097F), (0xA8E0, 0xA8FF)],
    "Bengali": [(0x0980, 0x09FF)],
    "Gurmukhi": [(0x0A00, 0x0A7F)],
    "Gujarati": [(0x0A80, 0x0AFF)],
    "Odia": [(0x0B00, 0x0B7F)],
    "Tamil": [(0x0B80, 0x0BFF)],
    "Telugu": [(0x0C00, 0x0C7F)],
    "Kannada": [(0x0C80, 0x0CFF)],
    "Malayalam": [(0x0D00, 0x0D7F)],
    "Arabic": [(0x0600, 0x06FF), (0x0750, 0x077F), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF)],
    "OlChiki": [(0x1C50, 0x1C7F)],
    "MeeteiMayek": [(0xABC0, 0xABFF), (0xAAE0, 0xAAFF)],
    "Latin": [(0x0041, 0x005A), (0x0061, 0x007A), (0x00C0, 0x024F)],
}


INDIC_SCRIPTS = frozenset(SCRIPT_RANGES) - {"Latin"}


# Candidate languages per script, most likely first.
SCRIPT_LANGS: dict[str, list[str]] = {
    "Devanagari": ["hi", "mr", "ne", "sa", "mai", "kok", "doi", "brx", "bho", "bhb", "sd", "ks-Deva"],
    "Bengali": ["bn", "as", "mni-Beng"],
    "Gurmukhi": ["pa"], "Gujarati": ["gu"], "Odia": ["or"], "Tamil": ["ta"], "Telugu": ["te"],
    "Kannada": ["kn"], "Malayalam": ["ml"], "Arabic": ["ur", "ks", "sd-Arab"],
    "OlChiki": ["sat"], "MeeteiMayek": ["mni"], "Latin": ["en"],
}


def script_of_char(ch: str) -> str | None:
    cp = ord(ch)
    for name, ranges in SCRIPT_RANGES.items():
        for lo, hi in ranges:
            if lo <= cp <= hi:
                return name
    return None


def script_counts(text: str) -> Counter[str]:
    counts: Counter[str] = Counter()
    for ch in text:
        if ch.isalpha() or unicodedata.category(ch) in ("Mn", "Mc"):
            s = script_of_char(ch)
            if s:
                counts[s] += 1
    return counts


def has_indic_script(text: str, min_chars: int = 1) -> bool:
    """True if `text` contains Indian-language script (incl. Perso-Arabic, Ol Chiki, Meetei)."""
    c = script_counts(text)
    return sum(v for k, v in c.items() if k in INDIC_SCRIPTS) >= min_chars


@dataclass
class LanguageGuess:
    script: str | None
    share: float
    candidates: list[str]
    best: str | None
    ambiguous: bool
    note: str


_MARATHI_WORDS = {"आहे", "आहेत", "नाही", "आणि", "काय", "मध्ये", "करा", "सांगा", "हे", "होते", "होता",
                  "माझ्या", "माझा", "माझी", "तुम्ही", "आम्ही", "पण", "किंवा", "त्या", "त्याचे", "आपण", "कसे",
                  "द्या", "ऐकवा", "वाचून", "मराठीत", "करून", "लिहिले", "येथे"}


_HINDI_WORDS = {"है", "हैं", "और", "का", "की", "के", "में", "नहीं", "क्या", "यह", "ये", "को", "से", "हो",
                "था", "थी", "मुझे", "आप", "कर", "दो", "बताओ", "इस", "इसे", "सुनाओ", "करो"}


def guess_language(text: str) -> LanguageGuess:
    """Language from script. Unique scripts (Tamil, Telugu...) are certain; shared ones are not."""
    counts = script_counts(text)
    total = sum(counts.values())
    if total == 0:
        return LanguageGuess(None, 0.0, [], None, True, "No letters found.")
    script, n = counts.most_common(1)[0]
    share = n / total
    candidates = list(SCRIPT_LANGS.get(script, []))
    note = ""
    if script == "Bengali" and re.search("[ৰৱ]", text):  # ৰ ৱ are Assamese-only
        candidates = ["as", "bn", "mni-Beng"]
        note = "Assamese-only letters found."
    if script == "Devanagari" and text.count("ळ") >= 2:  # ळ is common in Marathi, rare in Hindi
        candidates = ["mr"] + [c for c in candidates if c != "mr"]
        note = "Letter ळ suggests Marathi."
    elif script == "Devanagari":  # short texts: Marathi and Hindi function words differ
        words = re.findall(r"[\u0900-\u097f]+", text)
        mr = sum(w in _MARATHI_WORDS for w in words)
        hi = sum(w in _HINDI_WORDS for w in words)
        if mr > hi:
            candidates = ["mr"] + [c for c in candidates if c != "mr"]
            note = "Marathi words found (e.g. आहे, काय, आणि)."
    ambiguous = len(candidates) > 1 and not note
    if script == "Devanagari" and not note:
        note = "Devanagari is shared by Hindi, Marathi, Nepali and others; Hindi assumed unless told."
    if script == "Arabic":
        note = "Perso-Arabic script: Urdu assumed unless told (also Kashmiri, Sindhi)."
    best = candidates[0] if candidates else None
    if share < 0.6:
        ambiguous = True
        note = (note + " " if note else "") + f"Mixed scripts ({share:.0%} {script})."
    return LanguageGuess(script, round(share, 3), candidates, best, ambiguous, note.strip())


# ---- normalisation and numbers --------------------------------------------------------------
def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)
