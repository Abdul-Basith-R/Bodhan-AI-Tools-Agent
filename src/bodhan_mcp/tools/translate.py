"""translate_text and verify_translation.

Limits handled here:
- Indic-Translate silently drops content on long inputs (finish_reason "stop", no flag), so text is
  sent in Markdown-aware chunks of <= 1,200 characters, and each chunk's output is checked for
  coverage (length and sentence count). A chunk that fails is re-sent as two halves, up to 3 levels.
- Markdown tables, headings and $...$ maths survive translation (checked live), so they are sent as
  they are; fenced code and display maths are never sent at all.
- SRT files: only cue text is translated; numbering and timestamps are kept exactly.

Names check (advisory): Indic-Translate can swap a proper noun for another (seen live twice:
"Hyderabad" became "New York"), and no length or script check notices. Asking the model again does
not help (it made the swap), so code compares names by sound: each name in the English side is
reduced to a consonant skeleton and must be found in the romanised Indian-language side
("Hyderabad" and "హైదరాబాద్" are both "trpt"; "New York" is "nwrk"). Misses are listed under
`review` for a person to check; they do not fail the run, because spellings of names vary.
"""
from __future__ import annotations

import os
import re
from difflib import SequenceMatcher
from pathlib import Path

from bodhan_mcp.errors import ToolError
from bodhan_mcp.formats.markdown import chunk_for_translation, parse_markdown, structure_counts
from bodhan_mcp.formats.media import kind_of
from bodhan_mcp.formats.subtitles import parse_srt, to_srt
from bodhan_mcp.lang import languages as L
from bodhan_mcp.lang.numbers import missing_numbers
from bodhan_mcp.lang.script import guess_language
from bodhan_mcp.schemas import Check, TranslateInput, TranslationResult, VerificationResult, VerifyTranslationInput
from bodhan_mcp.text import halve, preview, split_sentences
from bodhan_mcp.tools.context import ToolContext
from bodhan_mcp.tools.files import read_text


def coverage_ok(source: str, output: str) -> tuple[bool, str]:
    """Did the translation keep all of the source? Lengths and sentence counts must be close."""
    src, out = source.strip(), output.strip()
    if not out:
        return False, "empty output"
    ratio = len(out) / max(1, len(src))
    if ratio < 0.5:
        return False, f"output is {ratio:.0%} of the source length"
    n_src, n_out = len(split_sentences(src)), len(split_sentences(out))
    if n_src >= 4 and n_out < 0.6 * n_src:
        return False, f"{n_out} sentences out for {n_src} in"
    # Seen live (8 Dec): given a transcript that was mostly noise, Indic-Translate wrote a fluent story
    # that was not in the source (5.8x its length). Translations run 0.6x to 1.6x their source. Only
    # length is used: speech transcripts have no sentence marks, so sentence counts mean nothing there.
    if len(src) >= 40 and ratio > 2.5:
        return False, f"output is {ratio:.1f}x the source length: it may contain text that is not in the source"
    return True, ""


class _Translator:
    def __init__(self, ctx: ToolContext, target: str, script: str) -> None:
        self.ctx, self.target, self.script = ctx, target, script
        self.resplits = 0
        self.failures: list[str] = []

    def chunk(self, text: str, depth: int = 0) -> str:
        res = self.ctx.translate(text, self.target, self.script)
        out = res["content"].strip()
        ok, why = coverage_ok(text, out)
        if res["truncated"]:
            ok, why = False, "output marked truncated"
        if ok or self.script != "native" and not res["truncated"]:
            return out
        if depth >= self.ctx.limits.translate_max_splits or len(text) < 120:
            self.failures.append(f"{why} (chunk starting '{text[:40]}...')")
            return out
        a, b = halve(text)
        if not b:
            self.failures.append(why)
            return out
        self.resplits += 1
        sep = "\n\n" if "\n\n" in text else " "
        return self.chunk(a, depth + 1) + sep + self.chunk(b, depth + 1)


def translate_lines(ctx: ToolContext, lines: list[str], target: str, script: str = "native") -> list[str]:
    """Translate short independent lines (subtitle cues) in parallel, one request each."""
    tr = _Translator(ctx, target, script)
    out = ctx.pmap(lambda s: tr.chunk(s) if s.strip() else s, lines)
    if tr.failures:
        ctx.warn(f"{len(tr.failures)} lines may be incompletely translated.")
    return out


def translate_markdown(ctx: ToolContext, text: str, target: str, script: str) -> tuple[str, int, int, list[str]]:
    blocks = parse_markdown(text)
    chunks = chunk_for_translation(blocks, ctx.limits.translate_chunk_chars)
    tr = _Translator(ctx, target, script)
    outputs = ctx.pmap(lambda c: c.text if c.kind == "keep" else tr.chunk(c.text), chunks)
    return "\n\n".join(o.strip() for o in outputs) + "\n", len(chunks), tr.resplits, tr.failures


def verify_translation_core(source: str, output: str, target: str, script: str = "native") -> VerificationResult:
    checks: list[Check] = []
    g = guess_language(output)
    want = "Latin" if script == "roman" or target == "en" else L.SCRIPT.get(target)
    if script != "codemix" and want:
        checks.append(Check(name="target_script", passed=g.script == want and g.share >= 0.6,
                            detail=f"output is {g.share:.0%} {g.script}; expected {want}"))
    ok, why = coverage_ok(source, output)
    checks.append(Check(name="coverage", passed=ok, detail=why or "lengths and sentence counts match"))
    missing = missing_numbers(source, output)
    checks.append(Check(name="numbers_preserved", passed=not missing,
                        detail=("missing: " + ", ".join(missing[:10])) if missing else "all numbers present"))
    s_in, s_out = structure_counts(source), structure_counts(output)
    diff = {k: (s_in[k], s_out[k]) for k in s_in if s_in[k] != s_out[k]}
    checks.append(Check(name="structure_preserved", passed=not diff,
                        detail=f"differs (source, output): {diff}" if diff else "headings, tables, maths match"))
    return VerificationResult(passed=all(c.passed for c in checks), checks=checks,
                              metrics={"chars_in": len(source), "chars_out": len(output),
                                       "sentences_in": len(split_sentences(source)),
                                       "sentences_out": len(split_sentences(output))})


_NOT_NAMES = {
    "the", "a", "an", "this", "that", "these", "those", "i", "we", "you", "he", "she", "it", "they", "my", "our",
    "your", "his", "her", "their", "its", "in", "on", "at", "for", "to", "of", "and", "or", "but", "if", "when",
    "please", "note", "all", "each", "every", "no", "yes", "dear", "sir", "madam", "mr", "mrs", "ms", "dr",
    "there", "here", "what", "why", "how", "who", "where", "which", "do", "does", "did", "is", "are", "was",
    "be", "will", "can", "may", "should", "must", "also", "then", "so", "as", "with", "from", "by", "after",
    "before", "today", "tomorrow", "yesterday", "ok", "okay", "thank", "thanks", "hello", "hi",
}


_TITLES = {"dr", "mr", "mrs", "ms", "st", "sri", "smt", "shri", "prof"}


def candidate_names(text: str, limit: int = 25) -> list[str]:
    """Proper nouns in English text: capitalised words not starting a sentence (merged into phrases,
    e.g. 'Tamil Nadu') and acronyms. Title-case lines (headings) are skipped: every word is capped."""
    names: list[str] = []
    for line in text.splitlines():
        line = re.sub(r"^\s*(#+|[-*+]|\d+[.)]|\|)\s*", "", line).replace("|", ". ")
        words = re.findall(r"[A-Za-z][A-Za-z'&-]*", line)
        if len(words) >= 3 and sum(w[0].isupper() for w in words) >= 0.6 * len(words):
            continue
        line = re.sub(r"\b(Dr|Mr|Mrs|Ms|St|Sri|Smt|Shri|No|Prof)\.", r"\1", line)
        for sentence in split_sentences(line):
            tokens = re.findall(r"[A-Za-z][A-Za-z'&-]*|[^\sA-Za-z]", sentence)
            phrase: list[str] = []
            for i, tok in enumerate(tokens + [""]):
                word = tok.strip("'-")
                acronym = 2 <= len(word) <= 6 and word.isupper()
                name = word[:1].isupper() and word.lower() not in _NOT_NAMES and (i > 0 or acronym) \
                    and word.lower() not in _TITLES
                if name:
                    phrase.append(word)
                    continue
                if phrase:
                    names.append(" ".join(phrase))
                phrase = []
    return list(dict.fromkeys(n for n in names if len(n) > 1))[:limit]


# Capitalised words that are usually translated, not transliterated, so their sound is not kept.
_TRANSLATED_WORDS = {
    "government", "govt", "hospital", "office", "school", "college", "university", "district", "collector",
    "corporation", "municipal", "municipality", "panchayat", "police", "station", "railway", "platform", "road",
    "street", "cross", "main", "temple", "market", "bank", "club", "association", "committee", "department",
    "ministry", "health", "centre", "center", "camp", "board", "court", "card", "primary", "higher", "secondary",
    "public", "national", "state", "central", "union", "city", "village", "ward", "block", "taluk", "hall",
    "community", "library", "society", "residents", "welfare", "hostel", "mission", "trust", "foundation",
    "company", "limited", "ltd", "pvt", "private", "india", "indian", "monday", "tuesday", "wednesday",
    "thursday", "friday", "saturday", "sunday", "january", "february", "march", "april", "may", "june", "july",
    "august", "september", "october", "november", "december", "english", "hindi", "tamil", "telugu", "kannada",
    "malayalam", "bengali", "marathi", "gujarati", "punjabi", "odia", "urdu", "notice", "minister", "chief",
    "officer", "headmaster", "headmistress", "principal", "doctor", "nurse", "teacher", "student", "students",
}


def sounds_present(name: str, text: str) -> bool | None:
    """Is the name heard in the text, by consonant skeleton, in any script? None: nothing to judge
    (the name is only common words, or too short to compare)."""
    from bodhan_mcp.lang.translit import skeleton

    words = [w for w in re.findall(r"[A-Za-z]+", name)
             if w.lower() not in _TRANSLATED_WORDS and w.lower().rstrip("s") not in _TRANSLATED_WORDS]
    target = skeleton("".join(words))
    if len(target) < 2:
        return None
    tokens = [skeleton(t) for t in re.findall(r"[\w\u0600-\u06ff\u0900-\u0dff\u200c\u200d]+", text)]
    tokens = [t for t in tokens if t]
    windows = tokens + ["".join(tokens[i:i + 2]) for i in range(len(tokens) - 1)] + \
        ["".join(tokens[i:i + 3]) for i in range(len(tokens) - 2)]
    for w in windows:
        if target in w:
            return True
        for cand in (w, w[: len(target) + 1]):  # whole window, or its start (case endings follow)
            if cand[:1] == target[:1] and abs(len(cand) - len(target)) <= 2 \
                    and SequenceMatcher(None, target, cand).ratio() >= 0.75:
                return True
    return False


def names_review_for(names: list[str], other: str, label: str) -> tuple[list[str], int]:
    """Sound-check given names against the other side of a translation."""
    checked = [(n, sounds_present(n, other)) for n in names]
    missing = [n for n, found in checked if found is False]
    review = [f"names to double-check, {label}: {', '.join(missing[:8])}"] if missing else []
    return review, sum(1 for _, found in checked if found is not None)


def name_review(source: str, output: str, target: str, source_lang: str | None) -> tuple[list[str], int]:
    """Advisory names check; see the module docstring. Free: no model calls."""
    if os.environ.get("BODHAN_NAME_CHECK", "1") == "0":
        return [], 0
    if target != "en" and source_lang == "en":
        names, other, label = candidate_names(source), output, "missing from the translation"
    elif target == "en" and source_lang and source_lang != "en":
        names, other, label = candidate_names(output), source, "not found in the source (possible translation error)"
    else:
        return [], 0
    return names_review_for(names, other, label)


def translate_text(ctx: ToolContext, inp: TranslateInput) -> TranslationResult:
    if bool(inp.text) == bool(inp.text_path):
        raise ToolError("invalid_input", "Pass exactly one of text or text_path.",
                        "Use text_path for files and text for a short string.")
    target = L.require(inp.target_language, "translate")
    if inp.text_path:
        src_path = ctx.workspace.resolve_input(inp.text_path)
        if kind_of(src_path) != "text":
            raise ToolError("unsupported_media", f"{src_path.name} is not a text file.",
                            "Extract its text first with ocr_document or transcribe_audio.")
        source = read_text(src_path)
    else:
        source = inp.text or ""
        src_path = ctx.workspace.new_path(inp.output_name or "source_text", ".txt", work=True)
        src_path.write_text(source, encoding="utf-8")
        ctx.workspace.register(src_path, kind="text", origin="derived", tool="inline_text")
    if not source.strip():
        raise ToolError("invalid_input", "There is no text to translate.", "Pass non-empty text.")

    stem = inp.output_name or f"{Path(src_path).stem}_{target}"
    is_srt = src_path.suffix.lower() == ".srt"
    guess = guess_language(source)
    if guess.best == target and not guess.ambiguous and inp.script == "native":
        ctx.warn(f"The source already appears to be in {L.NAMES.get(target, target)}; copied unchanged.")
        output, n_chunks, resplits, failures = source, 0, 0, []
    elif is_srt:
        cues = parse_srt(source)
        if not cues:
            raise ToolError("invalid_input", f"{src_path.name} has no subtitle cues.", "Check the file.")
        texts = translate_lines(ctx, [c.text for c in cues], target, inp.script)
        for c, t in zip(cues, texts, strict=True):
            c.text = t
        output, n_chunks, resplits, failures = to_srt(cues), len(cues), 0, []
    else:
        output, n_chunks, resplits, failures = translate_markdown(ctx, source, target, inp.script)
    for f in failures:
        ctx.warn(f"Possible incomplete translation: {f}")

    suffix = ".srt" if is_srt else (".md" if src_path.suffix.lower() in (".md", ".markdown") or "|" in source
                                    or source.lstrip().startswith("#") else ".txt")
    out = ctx.workspace.new_path(stem, suffix)
    out.write_text(output, encoding="utf-8")
    ctx.workspace.register(out, kind="subtitles" if is_srt else "text", origin="bodhan",
                           tool="translate_text", model="indic-translate", language=target,
                           source_path=str(src_path))
    if is_srt:
        verification = VerificationResult(passed=not failures, checks=[
            Check(name="cues_preserved", passed=len(parse_srt(output)) == n_chunks)]).model_dump()
    else:
        verification = verify_translation_core(source, output, target, inp.script).model_dump()
        if inp.script == "native" and output is not source:
            review, checked = name_review(source, output, target, "en" if guess.script == "Latin" else guess.best)
            verification["review"] = review
            verification["metrics"]["names_checked"] = checked
        if ctx.digit_runs:
            verification["metrics"]["spoken_numbers_as_digits"] = sum(ctx.digit_runs)
    ctx.verifications[str(out.resolve())] = verification
    return TranslationResult(translation_path=str(out), source_path=str(src_path), target_language=target,
                             chunks=n_chunks, resplit_chunks=resplits, chars_in=len(source),
                             chars_out=len(output), verification=verification,
                             untrusted_preview=preview(output, ctx.limits.preview_chars)[0])


def verify_translation(ctx: ToolContext, inp: VerifyTranslationInput) -> VerificationResult:
    src = ctx.workspace.resolve_input(inp.source_path)
    out = ctx.workspace.resolve_input(inp.translation_path)
    target = L.normalise_code(inp.target_language)
    result = verify_translation_core(read_text(src), read_text(out), target)
    ctx.verifications[str(out.resolve())] = result.model_dump()
    return result
