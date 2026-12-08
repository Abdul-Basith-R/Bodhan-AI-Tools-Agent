"""Romanisation of Indian scripts by code, for checks only.

Used to compare names by sound (the names check) and to give the planner a romanised copy of a
task the user typed in an Indian script. It is never a deliverable: Indian-language output always
comes from a Bodhan model.

The Brahmic scripts share the ISCII layout, so one table indexed by the offset from each script's
block start covers Devanagari, Bengali, Gurmukhi, Gujarati, Odia, Tamil, Telugu, Kannada and
Malayalam. Urdu (Perso-Arabic) has its own table. The output is a simple phonetic spelling
("haidaraabaad"), not a scholarly transliteration.
"""
from __future__ import annotations

import re
import unicodedata

_BLOCKS = (0x0900, 0x0980, 0x0A00, 0x0A80, 0x0B00, 0x0B80, 0x0C00, 0x0C80, 0x0D00)

_VOWELS = {0x05: "a", 0x06: "aa", 0x07: "i", 0x08: "ii", 0x09: "u", 0x0A: "uu", 0x0B: "ri", 0x0C: "li",
           0x0D: "e", 0x0E: "e", 0x0F: "e", 0x10: "ai", 0x11: "o", 0x12: "o", 0x13: "o", 0x14: "au",
           0x60: "rii", 0x61: "lii", 0x72: "i", 0x73: "u"}
_SIGNS = {0x3E: "aa", 0x3F: "i", 0x40: "ii", 0x41: "u", 0x42: "uu", 0x43: "ri", 0x44: "rii", 0x45: "e",
          0x46: "e", 0x47: "e", 0x48: "ai", 0x49: "o", 0x4A: "o", 0x4B: "o", 0x4C: "au", 0x57: "au",
          0x62: "li", 0x63: "lii"}
_CONSONANTS = {0x15: "k", 0x16: "kh", 0x17: "g", 0x18: "gh", 0x19: "ng", 0x1A: "ch", 0x1B: "chh", 0x1C: "j",
               0x1D: "jh", 0x1E: "ny", 0x1F: "t", 0x20: "th", 0x21: "d", 0x22: "dh", 0x23: "n", 0x24: "t",
               0x25: "th", 0x26: "d", 0x27: "dh", 0x28: "n", 0x29: "n", 0x2A: "p", 0x2B: "ph", 0x2C: "b",
               0x2D: "bh", 0x2E: "m", 0x2F: "y", 0x30: "r", 0x31: "r", 0x32: "l", 0x33: "l", 0x34: "zh",
               0x35: "v", 0x36: "sh", 0x37: "sh", 0x38: "s", 0x39: "h", 0x58: "q", 0x59: "kh", 0x5A: "g",
               0x5B: "z", 0x5C: "r", 0x5D: "rh", 0x5E: "f", 0x5F: "y", 0x4E: "t"}
_FINALS = {0x01: "n", 0x02: "m", 0x03: "h", 0x70: "n", 0x7A: "n", 0x7B: "n", 0x7C: "r", 0x7D: "l", 0x7E: "l",
           0x7F: "k"}  # anusvara and friends; Gurmukhi tippi; Malayalam chillu letters
_VIRAMA, _NUKTA = 0x4D, 0x3C

_URDU = {"ا": "a", "آ": "aa", "ب": "b", "پ": "p", "ت": "t", "ٹ": "t", "ث": "s", "ج": "j", "چ": "ch", "ح": "h",
         "خ": "kh", "د": "d", "ڈ": "d", "ذ": "z", "ر": "r", "ڑ": "r", "ز": "z", "ژ": "zh", "س": "s", "ش": "sh",
         "ص": "s", "ض": "z", "ط": "t", "ظ": "z", "ع": "", "غ": "gh", "ف": "f", "ق": "q", "ک": "k", "ك": "k",
         "گ": "g", "ل": "l", "م": "m", "ن": "n", "ں": "n", "و": "o", "ہ": "h", "ھ": "h", "ء": "", "ی": "i",
         "ي": "i", "ے": "e", "ئ": "", "ۓ": "e", "ة": "h", "ۃ": "h"}


def _offset(cp: int) -> int | None:
    for base in _BLOCKS:
        if base <= cp < base + 0x80:
            return cp - base
    return None


def romanise(text: str) -> str:
    """Phonetic Latin spelling of any Indian-script text; other characters pass through."""
    out: list[str] = []
    pending = False  # a consonant whose inherent 'a' has not been written yet
    for ch in unicodedata.normalize("NFC", text):
        cp = ord(ch)
        off = _offset(cp)
        if ch in ("‌", "‍"):
            continue
        if off is None:
            if pending:
                out.append("a")
                pending = False
            if ch in ("।", "॥"):
                out.append(".")
            else:
                out.append(_URDU.get(ch, ch))
            continue
        if off in _CONSONANTS and off not in (0x4E,) or off == 0x4E and cp == 0x09CE:
            if pending:
                out.append("a")
            out.append(_CONSONANTS[off])
            pending = cp != 0x09CE  # Bengali khanda ta has no vowel
        elif off in _SIGNS:
            out.append(_SIGNS[off])
            pending = False
        elif off == _VIRAMA:
            pending = False
        elif off == _NUKTA:
            continue
        elif off in _VOWELS:
            if pending:
                out.append("a")
            out.append(_VOWELS[off])
            pending = False
        elif off in _FINALS:
            if pending:
                out.append("a")
            out.append(_FINALS[off])
            pending = False
        elif 0x66 <= off <= 0x6F:
            if pending:
                out.append("a")
            out.append(str(off - 0x66))
            pending = False
        elif off in (0x64, 0x65):
            if pending:
                out.append("a")
            out.append(".")
            pending = False
    if pending:
        out.append("a")
    return "".join(out)


_DIGRAPHS = (("chh", "c"), ("ch", "c"), ("sh", "s"), ("kh", "k"), ("gh", "k"), ("th", "t"), ("dh", "t"),
             ("ph", "p"), ("bh", "p"), ("jh", "c"), ("zh", "l"), ("ck", "k"), ("qu", "kw"))
_FOLD = str.maketrans({"b": "p", "d": "t", "g": "k", "j": "c", "z": "c", "q": "k", "f": "p", "v": "w", "x": "k"})


def skeleton(word: str) -> str:
    """Consonant skeleton for comparing a name across scripts: 'Hyderabad' and 'హైదరాబాద్' both
    become 'trpt'. Voicing and aspiration are folded (Tamil writes k and g alike), vowels dropped."""
    s = romanise(word).lower()
    for a, b in _DIGRAPHS:
        s = s.replace(a, b)
    s = re.sub(r"[^a-z]", "", s.translate(_FOLD))
    s = s.replace("ks", "x").replace("tc", "x")  # Tamil writes 'ksh' as ட்ச: Lakshmi, லட்சுமி
    s = s.replace("c", "k")  # English 'ch' is often a k (Christian: கிறிஸ்டியன்); one class for both
    s = re.sub(r"[aeiouyh]", "", s)
    return re.sub(r"(.)\1+", r"\1", s)
