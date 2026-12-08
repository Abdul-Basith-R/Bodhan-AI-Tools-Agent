"""Numbers: finding them in text in any script, checking a translation kept them, and
writing them so that speech reads them in the listener's language.

Numbers spoken as English words and written in an Indian script, found by code.

Seen live (8 Dec): Indic-Speak reads the digits in Tamil, Malayalam and Hindi text as English
words, and Indic-Transcribe writes numbers spoken in English that way: "7:15" said aloud comes
back as "सेवन फिफ्टीन" (seven fifteen). Indic-Translate then guesses: the same Hindi sentence
became "5:15" in Tamil and "15:00" in English subtitles, and the numbers check saw nothing, because
the source had no digits. This module finds such runs by sound (romanise, then a phonetic key) so
that

- the numbers check counts them ("सेवन फिफ्टीन" is 7:15), and
- the text sent to Indic-Translate carries digits instead ("सुबह 7:15 बजे"), which it copies.

Only runs of two or more number words, or one long number word ("fourteen"), are taken: single
short words collide with real words (Hindi वन "forest" sounds like "one", सेवन "intake" like
"seven"). Numbers said in the language's own words (ಹದಿನಾಲ್ಕು) are not covered.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter

from bodhan_mcp.lang.translit import romanise


def ascii_digits(text: str) -> str:
    """Map every Unicode decimal digit (०, ௧, ৩ ...) to 0-9."""
    return "".join(str(unicodedata.decimal(c)) if c.isdecimal() and not c.isascii() else c for c in text)


# Number words translations use instead of zeros: "Rs 25,000" -> "२५ हजार रुपये", "1,68,000" ->
# "1 लाख 68 हजार" (seen live, 8 Dec). Stems in each script; inflected forms (ஆயிரத்து) still match.
_MULTIPLIERS = {
    1_000: ["thousand", "हजार", "हज़ार", "ஆயிர", "వేల", "వెయ్య", "ಸಾವಿರ", "ആയിര", "হাজার", "હજાર", "ਹਜ਼ਾਰ",
            "ਹਜਾਰ", "ହଜାର", "ہزار"],
    100_000: ["lakh", "lac", "लाख", "லட்ச", "இலட்ச", "లక్ష", "ಲಕ್ಷ", "ലക്ഷ", "লাখ", "লক্ষ", "લાખ", "ਲੱਖ", "ଲକ୍ଷ",
              "لاکھ"],
    10_000_000: ["crore", "करोड़", "करोड", "கோடி", "కోట", "ಕೋಟಿ", "കോടി", "কোটি", "કરોડ", "ਕਰੋੜ", "କୋଟି", "کروڑ"],
    1_000_000: ["million", "मिलियन"],
}


_MULT_RE = "|".join(sorted((re.escape(w) for ws in _MULTIPLIERS.values() for w in ws), key=len, reverse=True))


_NUM = re.compile(r"\d+(?:[.,:/]\d+)*(?:\s*(?:" + _MULT_RE + r"))?(?:(?:st|nd|rd|th)(?![A-Za-z]))?", re.I)


def _multiplier(word: str) -> int:
    word = word.lower()
    return next((m for m, ws in _MULTIPLIERS.items() if any(word.startswith(w.lower()) for w in ws)), 1)


def extract_numbers(text: str, ordinals: bool = True, spoken: str = "indic") -> list[str]:
    """Numbers as normalised strings: Indian digits mapped, grouping commas removed, number words
    applied ("25 हजार" -> 25000, "1 लाख 68 हजार" -> 168000). ordinals=False drops "3rd", "12th".
    spoken="indic" also reads English number words written in an Indian script, as transcripts
    have them ("सेवन फिफ्टीन" -> 7:15); "all" adds English words in Latin ("seven fifteen"), for
    checking an output; "" reads digits only."""
    words = [d for _s, _e, d, _end in find(text, latin=spoken == "all")] if spoken else []
    tokens: list[tuple[int, int, str, int]] = []  # (start, end, value, multiplier)
    for m in _NUM.finditer(ascii_digits(text)):
        tok = m.group(0).strip()
        if re.search(r"\d(st|nd|rd|th)$", tok, re.I):
            if not ordinals:
                continue
            tok = tok[:-2]
        num = re.match(r"\d+(?:[.,:/]\d+)*", tok).group(0)
        if re.fullmatch(r"\d{1,3}(,\d{2,3})+(\.\d+)?", num):  # 1,00,000 or 1,000,000
            num = num.replace(",", "")
        mult = _multiplier(tok[len(num):].strip()) if len(tok) > len(num) else 1
        value = num
        if mult > 1 and re.fullmatch(r"\d+(\.\d+)?", num):
            value = str(int(round(float(num) * mult)))
        tokens.append((m.start(), m.end(), value, mult))
    out: list[str] = []
    for i, (start, _end, value, mult) in enumerate(tokens):  # "1 lakh 68 thousand" -> 168000
        if out and i and tokens[i - 1][3] > mult >= 1 and tokens[i - 1][3] > 1 \
                and start - tokens[i - 1][1] <= 6 and value.isdigit() and out[-1].isdigit():
            out[-1] = str(int(out[-1]) + int(value))
            continue
        out.append(value)
    return out + [n for d in words for n in d.split()]


def missing_numbers(source: str, target: str) -> list[str]:
    """Numbers in `source` that do not appear (as often) in `target`. Ordinals in the source ("3rd")
    are not required: translations often write them as words."""
    # English words in Latin count only in the output: in a source, "one of them" is not a number
    # the translation must keep as a digit.
    src = Counter(extract_numbers(source, ordinals=False))
    tgt = Counter(extract_numbers(target, spoken="all"))
    return sorted((src - tgt).elements())


# Phonetic keys (see _key): long ii kept as "I" so "fourteen" and "four" + a case ending differ.
_WORDS: dict[int, tuple[str, ...]] = {
    0: ("ziro", "jiro"), 1: ("wan", "won"), 2: ("tu",), 3: ("tri", "tI"), 4: ("for",), 5: ("faiw", "faib"),
    6: ("siks",), 7: ("sewan", "sewen", "saiwan", "saiwen", "seben"), 8: ("eit", "eyt"), 9: ("nain",),
    10: ("ten",), 11: ("ilewan", "ilewen", "lewan", "ileben"), 12: ("twelw", "twalw", "twelf", "tuelb"),
    13: ("tartIn", "tertIn"), 14: ("fortIn",), 15: ("fiftIn", "fiftin"), 16: ("sikstIn",),
    17: ("sewantIn", "sewentIn", "sebentIn"), 18: ("eitIn", "eytIn"), 19: ("naintIn",),
    20: ("twenti", "twanti"), 30: ("tarti", "terti"), 40: ("forti",), 50: ("fifti",), 60: ("siksti",),
    70: ("sewanti", "sewenti", "sebenti"), 80: ("eiti", "eyti"),
    90: ("nainti",), 100: ("handred", "handrad", "hantred"),
    1000: ("tausand", "tausend", "tauscand", "taujend", "tauzend", "tausan"),
    100_000: ("lak", "lakh"), 10_000_000: ("karor", "kror"), 1_000_000: ("miliyan", "milyan"),
}
_KEYS = {k: v for v, ks in _WORDS.items() for k in ks}
_MULT = {100, 1000, 100_000, 1_000_000, 10_000_000}
_LATIN = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
          "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
          "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30,
          "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100,
          "thousand": 1000, "lakh": 100_000, "lakhs": 100_000, "crore": 10_000_000, "crores": 10_000_000,
          "million": 1_000_000}

# Sounds a script writes with letters that romanise misleadingly: Malayalam റ്റ is "tt", ന്റ "nt";
# Tamil ற்ற is "tr", ன்ற "nd" (as in ஒன்று). Checks only; never shown to anyone.
_SCRIPT_SOUNDS = (("റ്റ", "ട്ട"), ("ന്റ", "ന്ട"),
                  ("ற்ற", "ட்ர"), ("ன்ற", "ண்ட"))
_INDIC = re.compile(r"[ऀ-෿؀-ۿ]")


def _key(token: str) -> str:
    for a, b in _SCRIPT_SOUNDS:
        token = token.replace(a, b)
    s = romanise(token).lower()
    s = s.replace("hp", "f").replace("ph", "f")  # Tamil writes f as ஃப
    for a, b in (("chh", "c"), ("ch", "c"), ("sh", "s"), ("kh", "k"), ("gh", "g"), ("th", "t"), ("dh", "d"),
                 ("bh", "b"), ("jh", "j"), ("ng", "n")):
        s = s.replace(a, b)
    # English number words have no ch: Tamil writes their s as ச (cha). Bengali writes v as ভ (bh),
    # so its spellings are listed as their own keys (faib) rather than folding b, which is common.
    s = s.replace("ii", "I").replace("ee", "I").replace("v", "w").replace("aI", "ai").replace("c", "s")
    s = re.sub(r"m(?=[tdkgcj])", "n", s)  # anusvara before a consonant: ट्वेंटी, హండ్రెడ్
    s = re.sub(r"[^a-zI]", "", s)
    s = re.sub(r"([a-z])\1+", r"\1", s)
    if len(s) > 2 and s.endswith("a"):  # Devanagari's unwritten final vowel
        s = s[:-1]
    return s[:-1] + "i" if s.endswith("I") else s  # only the teens' "-teen" needs the long vowel


def _close(a: str, b: str) -> bool:
    """Spelling variants of one long word: ফিফটিন (fifatin) for fifteen."""
    from difflib import SequenceMatcher
    return len(a) >= 5 and a[:2] == b[:2] and abs(len(a) - len(b)) <= 2 \
        and SequenceMatcher(None, a, b).ratio() >= 0.85


def _value(token: str) -> tuple[int, str, str] | None:
    """(value, case ending kept from the token, the number word's key) for an English number word."""
    if not _INDIC.search(token):
        return None
    k = _key(token)
    if k in _KEYS:
        return _KEYS[k], "", k
    # "ஃபோர்டீன்ல" = fourteen + ல. Prefer the longest word, but "എയ്റ്റിന്" is eight + ിന്, not
    # eighty + ന്: a one-consonant leftover gives way to a shorter word whose ending starts with a vowel.
    hits = sorted((key for key in _KEYS if len(key) >= 3 and k.startswith(key) and 0 < len(k) - len(key) <= 3),
                  key=len, reverse=True)
    if hits:
        best = hits[0]
        if len(k) - len(best) == 1 and k[-1] not in "aeiouI":
            best = next((h for h in hits[1:] if k[len(h)] in "aeiouI"), best)
        for cut in range(len(token) - 1, max(len(token) - 6, 0), -1):
            if _key(token[:cut]) == best:
                return _KEYS[best], token[cut:], best
        return _KEYS[best], "", best
    near = [key for key in _KEYS if len(k) >= 6 and _close(k, key)]
    return (_KEYS[near[0]], "", near[0]) if len({_KEYS[n] for n in near}) == 1 else None


def compose(values: list[int]) -> list[int]:
    """[7, 15] -> [7, 15]; [20, 5] -> [25]; [1, 100000, 60, 8, 1000] -> [168000]."""
    out: list[int] = []
    total, part = 0, None
    for v in values:
        if v == 100:
            part = (part or 1) * 100
        elif v in _MULT:
            total += (part if part is not None else 1) * v
            part = None
        elif part is None:
            part = v
        elif (part % 100 >= 20 and part % 10 == 0 and v < 10) or (part >= 100 and part % 100 == 0 and v < 100):
            part += v
        else:
            out.append(total + part)
            total, part = 0, v
    if total or part is not None:
        out.append(total + (part or 0))
    return out


def render(numbers: list[int]) -> str:
    """Two numbers like seven + fifteen are a clock time; three or more single digits a digit string."""
    if len(numbers) == 2 and 1 <= numbers[0] <= 12 and 10 <= numbers[1] <= 59:
        return f"{numbers[0]}:{numbers[1]:02d}"
    if len(numbers) >= 3 and all(n < 10 for n in numbers):
        return "".join(map(str, numbers))
    return " ".join(map(str, numbers))


def find(text: str, latin: bool = False) -> list[tuple[int, int, str, str]]:
    """Runs of number words: (start, end, digits, case ending). latin=True also reads English words
    in Latin script ("seven fifteen"), for checking a translation's output."""
    tokens = [(m.start(), m.end(), m.group(0)) for m in re.finditer(r"[^\s,.;:!?।()\"'“”‘’-]+", text)]
    runs: list[list[tuple[int, int, int, str, str]]] = []
    prev_end = -10
    for start, end, tok in tokens:
        hit = _value(tok)
        if hit is None and latin and tok.lower() in _LATIN:
            hit = (_LATIN[tok.lower()], "", tok.lower())
        if hit is None:
            prev_end = -10
            continue
        item = (start, end, hit[0], hit[1], hit[2])
        if runs and start - prev_end <= 2 and not runs[-1][-1][3]:  # a case ending closes a run
            runs[-1].append(item)
        else:
            runs.append([item])
        prev_end = end
    out = []
    for run in runs:
        values = [r[2] for r in run]
        # One word alone counts only if the number word itself is long: short ones are prefixes of
        # common words (वनों "forests" = one + ों), and सेवन alone is "intake".
        long_word = len(run) == 1 and values[0] != 7 and len(run[0][4]) >= 5
        if len(run) < 2 and not long_word or all(v in _MULT for v in values):
            continue
        out.append((run[0][0], run[-1][1], render(compose(values)), run[-1][3]))
    return out


def as_digits(text: str) -> tuple[str, int]:
    """Text with English number words in an Indian script written as digits, and how many runs."""
    runs = find(text)
    for start, end, digits, ending in reversed(runs):
        text = text[:start] + digits + ending + text[end:]
    return text, len(runs)


# ---- the other direction: digits read aloud ---------------------------------------------------------
# Measured live (scripts/probe_bodhan.py numbers, 8 Dec): Indic-Speak reads plain digits in Tamil,
# Malayalam, Hindi and Telugu as English words ("14" -> ஃபோர்டீன், "7:15" -> செவன் ஃபிஃப்டீன்), and
# the same text with the script's own digits in that language's words (பதினான்கு, ஏழு பதினைந்து).
# Indic-Translate already writes Kannada, Bengali, Marathi and Gujarati with their own digits, which
# are read in their own words. Only these eight are changed; other languages were not measured.
_ZERO = {"hi": 0x0966, "mr": 0x0966, "bn": 0x09E6, "gu": 0x0AE6, "ta": 0x0BE6, "te": 0x0C66, "kn": 0x0CE6,
         "ml": 0x0D66}
# Digit groups not touching Latin letters ("A4", "COVID-19", "MP3" stay), at most 6 digits unless
# grouped by separators (a 10-digit phone number or an ID stays as written).
_DIGITS = re.compile(r"(?<![A-Za-z0-9])(?<![A-Za-z]-)[0-9]+(?:[.,:/][0-9]+)*(?![A-Za-z0-9])")


def for_speech(text: str, lang: str) -> tuple[str, int]:
    """Text with ASCII digits in the language's own digits, so they are read in its own words."""
    zero = _ZERO.get(lang)
    if zero is None:
        return text, 0
    count = 0

    def swap(m: re.Match[str]) -> str:
        nonlocal count
        if sum(c.isdigit() for c in m.group(0)) > 6 and not re.search(r"[.,:/]", m.group(0)):
            return m.group(0)
        count += 1
        return "".join(chr(zero + int(c)) if c.isdigit() else c for c in m.group(0))

    return _DIGITS.sub(swap, text), count
