"""Which language each Bodhan model supports, voices, styles and code normalisation.

Support differs per model (from the API reference, checked 3 Dec 2026):
- Indic-Transcribe: 25 codes, the only model with Bhili (bhb) and Bhojpuri (bho).
- Indic-Translate: 23 languages / 26 codes incl. ks-Deva, mni-Beng, sd-Arab; rejects bhb and bho.
- Indic-Speak: 22 Indian languages plus English; any voice can read any language.
- Indic-OCR: no language field; script is inferred from the image.
"""
from __future__ import annotations

import re

from bodhan_mcp.errors import ToolError

NAMES: dict[str, str] = {
    "as": "Assamese", "bhb": "Bhili", "bho": "Bhojpuri", "bn": "Bengali", "brx": "Bodo",
    "doi": "Dogri", "en": "English", "gu": "Gujarati", "hi": "Hindi", "kn": "Kannada",
    "kok": "Konkani", "ks": "Kashmiri", "ks-Deva": "Kashmiri (Devanagari)", "mai": "Maithili",
    "ml": "Malayalam", "mni": "Manipuri", "mni-Beng": "Manipuri (Bengali script)", "mr": "Marathi",
    "ne": "Nepali", "or": "Odia", "pa": "Punjabi", "sa": "Sanskrit", "sat": "Santali",
    "sd": "Sindhi", "sd-Arab": "Sindhi (Perso-Arabic)", "ta": "Tamil", "te": "Telugu", "ur": "Urdu",
}

TRANSCRIBE: frozenset[str] = frozenset({
    "as", "bhb", "bho", "bn", "brx", "doi", "en", "gu", "hi", "kn", "kok", "ks", "ur", "mai", "ml",
    "mni", "mr", "ne", "or", "pa", "sa", "sat", "sd", "ta", "te",
})
TRANSLATE: frozenset[str] = frozenset({
    "as", "bn", "brx", "doi", "en", "gu", "hi", "kn", "kok", "ks", "ks-Deva", "mai", "ml", "mni",
    "mni-Beng", "mr", "ne", "or", "pa", "sa", "sat", "sd", "sd-Arab", "ta", "te", "ur",
})
SPEAK: frozenset[str] = frozenset({
    "as", "bn", "brx", "doi", "en", "gu", "hi", "kn", "kok", "ks", "mai", "ml", "mni", "mr", "ne",
    "or", "pa", "sa", "sat", "sd", "ta", "te", "ur",
})
SUPPORT: dict[str, frozenset[str]] = {"transcribe": TRANSCRIBE, "translate": TRANSLATE, "speak": SPEAK}

# Script each code is written in. Bare ks = Perso-Arabic, mni = Meetei Mayek, sd = Devanagari.
SCRIPT: dict[str, str] = {
    "as": "Bengali", "bhb": "Devanagari", "bho": "Devanagari", "bn": "Bengali", "brx": "Devanagari",
    "doi": "Devanagari", "en": "Latin", "gu": "Gujarati", "hi": "Devanagari", "kn": "Kannada",
    "kok": "Devanagari", "ks": "Arabic", "ks-Deva": "Devanagari", "mai": "Devanagari",
    "ml": "Malayalam", "mni": "MeeteiMayek", "mni-Beng": "Bengali", "mr": "Devanagari",
    "ne": "Devanagari", "or": "Odia", "pa": "Gurmukhi", "sa": "Devanagari", "sat": "OlChiki",
    "sd": "Devanagari", "sd-Arab": "Arabic", "ta": "Tamil", "te": "Telugu", "ur": "Arabic",
}

# Female and male voices per language, from the API reference. "en" reuses the Hindi voices.
VOICES: dict[str, dict[str, list[str]]] = {
    "as": {"female": ["Prastuti"], "male": ["Ankur"]},
    "bn": {"female": ["Ishita"], "male": ["Sourav"]},
    "brx": {"female": ["Gwrbw"], "male": ["Sansuma"]},
    "doi": {"female": ["Preeti"], "male": ["Sham"]},
    "gu": {"female": ["Dhara"], "male": ["Parth"]},
    "hi": {"female": ["Kavya", "Suhani"], "male": ["Amit"]},
    "kn": {"female": ["Deepika"], "male": ["Adarsh"]},
    "kok": {"female": ["Anjali"], "male": ["Sandeep"]},
    "ks": {"female": ["Zoon"], "male": ["Ishfaq"]},
    "mai": {"female": ["Vaidehi"], "male": ["Madhukar"]},
    "ml": {"female": ["Lakshmi"], "male": ["Kiran"]},
    "mni": {"female": ["Thoibi"], "male": ["Chaoba"]},
    "mr": {"female": ["Anagha"], "male": ["Chinmay"]},
    "ne": {"female": ["Srijana"], "male": ["Sagar"]},
    "or": {"female": ["Itishree"], "male": ["Akash"]},
    "pa": {"female": ["Kaur"], "male": ["Manpreet"]},
    "sa": {"female": ["Bharati"], "male": ["Aryaman"]},
    "sat": {"female": ["Phulmani"], "male": ["Sibu"]},
    "sd": {"female": ["Moomal"], "male": ["Rano"]},
    "ta": {"female": ["Anitha"], "male": ["Arun"]},
    "te": {"female": ["Sravani"], "male": ["Vamsi"]},
    "ur": {"female": ["Saba"], "male": ["Zaid"]},
    "en": {"female": ["Kavya"], "male": ["Amit"]},
}
ALL_VOICES: dict[str, str] = {
    v.lower(): v for genders in VOICES.values() for names in genders.values() for v in names
}

STYLES: tuple[str, ...] = (
    "AIR style news", "Customer Care", "TV style news", "advertisements", "anger",
    "children's stories", "disgust", "educational lecture", "fear", "happy", "news", "sad",
    "single person narration audiobook", "surprise",
)

# Common languages no Bodhan model supports, so a task naming one fails with a clear reason.
UNSUPPORTED_NAMES: dict[str, str] = {
    "french": "fr", "german": "de", "spanish": "es", "italian": "it", "portuguese": "pt",
    "russian": "ru", "japanese": "ja", "chinese": "zh", "mandarin": "zh", "korean": "ko",
    "arabic": "ar", "persian": "fa", "turkish": "tr", "dutch": "nl", "indonesian": "id",
    "thai": "th", "vietnamese": "vi", "sinhala": "si", "tulu": "tcy", "sindhi (arabic)": "sd-Arab",
}

_CANONICAL = {code.lower(): code for code in NAMES}
_BY_NAME = {name.lower(): code for code, name in NAMES.items()}
_BY_NAME.update({"oriya": "or", "bangla": "bn", "manipuri": "mni", "meitei": "mni", "punjabi": "pa"})


def normalise_code(value: str) -> str:
    """Return the canonical code for a code or English name; raise a typed error otherwise.

    Accepts "hi", "HI", "hi-IN", "hi_IN", "Hindi", "ks-deva". Script suffixes keep their case.
    """
    raw = (value or "").strip()
    if not raw:
        raise ToolError("invalid_input", "No language was given.", "Pass an ISO code such as 'hi' or 'ta'.")
    low = raw.lower().replace("_", "-")
    if low in _CANONICAL:
        return _CANONICAL[low]
    if low in _BY_NAME:
        return _BY_NAME[low]
    base = low.split("-")[0]
    if re.fullmatch(r"[a-z]{2,3}-[a-z]{2}", low) and base in _CANONICAL:  # region tag like hi-IN
        return _CANONICAL[base]
    foreign = UNSUPPORTED_NAMES.get(low) or (low if re.fullmatch(r"[a-z]{2,3}", low) else None)
    shown = raw if raw.lower() not in UNSUPPORTED_NAMES else raw.title()
    raise ToolError(
        "unsupported_language",
        f"'{shown}' is not supported by any Bodhan model.",
        "Bodhan supports English and 24 Indian languages. Supported codes: "
        + ", ".join(sorted(_CANONICAL.values())),
        details={"requested": raw, "code_guess": foreign},
    )


def support(code: str) -> dict[str, dict[str, object]]:
    """Per-capability support for a canonical code, with a reason when unsupported."""
    out: dict[str, dict[str, object]] = {}
    for cap, codes in SUPPORT.items():
        ok = code in codes or (cap == "speak" and code.split("-")[0] in codes)
        reason = "" if ok else f"Indic-{cap.title()} does not support {NAMES.get(code, code)} ({code})."
        out[cap] = {"supported": ok, "reason": reason}
    out["ocr"] = {"supported": True, "reason": "Indic-OCR detects the script from the image."}
    return out


def require(code: str, capability: str) -> str:
    """Normalise `code` and raise unsupported_capability if `capability` does not support it."""
    canon = normalise_code(code)
    if capability == "speak":
        speak_code = canon.split("-")[0]
        if speak_code in SPEAK:
            return speak_code
    elif canon in SUPPORT.get(capability, frozenset()):
        return canon
    alternatives = [c for c, s in support(canon).items() if s["supported"] and c != "ocr"]
    raise ToolError(
        "unsupported_capability",
        f"{NAMES.get(canon, canon)} ({canon}) is not supported for {capability}.",
        f"{NAMES.get(canon, canon)} is supported for: {', '.join(alternatives) or 'nothing else'}. "
        "Report this limitation instead of producing the output another way.",
        details={"language": canon, "capability": capability},
    )


def pick_voice(lang: str, voice: str | None = None, gender: str | None = None) -> str:
    """Choose a voice: an explicit name wins, else the language's first voice of that gender."""
    if voice:
        found = ALL_VOICES.get(voice.strip().lower())
        if not found:
            raise ToolError(
                "invalid_input",
                f"Unknown voice '{voice}'.",
                "Call list_voices, or pass gender='female' or 'male' instead of a voice name.",
                details={"valid_voices": sorted(ALL_VOICES.values())},
            )
        return found
    g = (gender or "female").strip().lower()
    if g not in ("female", "male"):
        raise ToolError("invalid_input", f"Unknown gender '{gender}'.", "Use 'female' or 'male'.")
    table = VOICES.get(lang) or VOICES["hi"]
    return table[g][0]


def support_summary() -> str:
    """Every language and what Bodhan can do in it, in a few lines (for the planner's prompt)."""
    caps = ("transcribe", "translate", "speak")
    groups: dict[tuple[str, ...], list[str]] = {}
    for code in sorted({c.split("-")[0] for cs in SUPPORT.values() for c in cs}):
        have = tuple(c for c in caps if support(code)[c]["supported"])
        groups.setdefault(have, []).append(f"{NAMES.get(code, code)} ({code})")
    lines = []
    for have, names in sorted(groups.items(), key=lambda g: -len(g[0])):
        label = "transcribe, translate and speak" if len(have) == 3 else " and ".join(have) + " only"
        lines.append(f"- {label}: " + ", ".join(names))
    return "\n".join(lines + ["- read (OCR): any script"])
