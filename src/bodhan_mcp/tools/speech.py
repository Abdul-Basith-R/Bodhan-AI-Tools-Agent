"""Speech tools: transcribe_audio, synthesize_speech, verify_speech and make_subtitles.

Limits handled here so callers never see them:
- Indic-Transcribe takes <= 30 s per request: audio is converted to 16 kHz mono WAV and cut into
  windows of <= 28 s at the quietest point near each limit, so words are not split.
- Indic-Speak does not split its input: text is cut into whole sentences of <= 240 characters
  (~20 s), synthesised in parallel and joined with short pauses.
- Indic-Speak sometimes repeats or omits content: each chunk is back-transcribed and compared with
  its text; a failing chunk is re-synthesised once as two halves (new inputs, so not a cache hit).
"""
from __future__ import annotations

import json
from pathlib import Path

from bodhan_mcp.errors import ToolError
from bodhan_mcp.formats.media import (
    concat_wavs,
    is_mostly_silent,
    kind_of,
    pad_wav,
    read_wav,
    resample_wav,
    slice_wav,
    speech_windows,
    to_wav,
    wav_duration,
    wav_to_mp3,
)
from bodhan_mcp.formats.subtitles import Cue, to_srt, window_to_cues
from bodhan_mcp.lang import languages as L
from bodhan_mcp.lang import numbers
from bodhan_mcp.lang.numbers import missing_numbers
from bodhan_mcp.lang.script import guess_language
from bodhan_mcp.schemas import (
    Check,
    SpeechInput,
    SpeechResult,
    SubtitleResult,
    SubtitlesInput,
    TranscribeInput,
    TranscriptResult,
    VerificationResult,
    VerifySpeechInput,
)
from bodhan_mcp.speech_text import chunk_for_tts, speakable, speech_match, split_noise
from bodhan_mcp.text import halve, preview
from bodhan_mcp.tools.context import ToolContext
from bodhan_mcp.tools.files import read_text

AI_LABEL = "AI-generated speech (Bodhan Indic-Speak). Not a recording of a real person."


# ---- transcription --------------------------------------------------------------------------
def audio_windows(ctx: ToolContext, path: Path) -> tuple[list[tuple[float, float, bytes]], float]:
    """Convert to WAV and cut into <= 28 s windows. Returns [(start, end, wav_bytes)], duration."""
    kind = kind_of(path)
    if kind not in ("audio", "video"):
        raise ToolError("unsupported_media", f"{path.name} is a {kind} file, not audio or video.",
                        "Pass an audio or video file.")
    wav_path = ctx.workspace.new_path(f"{path.stem}_16k", ".wav", work=True)
    to_wav(path, wav_path, ctx.limits.stt_sample_rate)
    samples, rate = read_wav(wav_path)
    duration = len(samples) / rate
    if duration < 0.3:
        raise ToolError("invalid_input", f"{path.name} is too short to contain speech.",
                        "Pass a longer recording.")
    windows = speech_windows(samples, rate, ctx.limits.stt_window_s)
    return [(a, b, slice_wav(samples, rate, a, b)) for a, b in windows], duration


def heard_clean(ctx: ToolContext, data: bytes, language: str | None, seconds: float) -> tuple[str, int]:
    """Transcribe, guarding against Indic-Transcribe's noise failure (a few right words, then one
    character hundreds of times). Noisy audio is tried again as different bytes, cheapest first:
    the same audio with silence around it; then split in two at its quietest point (each half
    padded), or resampled if short. Returns the cleanest text and the noise left in it.

    Seen live (8 Dec): three Hindi speech chunks came back as noise; re-tried as halves, every first
    half (which starts at the audio's first sample) was noise again and every second half (which
    starts in a pause) was clean. Hence the padding."""
    text, noise = split_noise(ctx.transcribe(data, language, seconds).strip())
    if not noise:
        return text, 0
    samples, rate = read_wav(data)
    padded, padded_noise = split_noise(ctx.transcribe(pad_wav(samples, rate), language, seconds + 0.7).strip())
    if not padded_noise:
        return padded, 0
    if padded_noise < noise:
        text, noise = padded, padded_noise
    if seconds >= 4:
        cuts = speech_windows(samples, rate, max_s=seconds * 0.6, search_s=seconds * 0.3)
        tries = [split_noise(ctx.transcribe(pad_wav(read_wav(part)[0], rate), language, b - a + 0.7).strip())
                 for a, b in cuts for part in [slice_wav(samples, rate, a, b)]]
    else:
        alt = resample_wav(pad_wav(samples, rate), 16_000 if rate != 16_000 else 22_050)
        tries = [split_noise(ctx.transcribe(alt, language, seconds + 0.7).strip())]
    retried, retried_noise = " ".join(t for t, _ in tries if t), sum(n for _, n in tries)
    if retried_noise < noise or len(retried) > len(text):
        return retried, retried_noise
    return text, noise


def transcribe_windows(ctx: ToolContext, windows: list[tuple[float, float, bytes]],
                       language: str | None, noisy: list[str] | None = None) -> list[str]:
    """Transcribe windows in parallel. Windows still noisy after a retry are listed in `noisy`."""
    def one(w: tuple[float, float, bytes]) -> str:
        start, end, data = w
        samples, _ = read_wav(data)
        if is_mostly_silent(samples):
            return ""
        text, noise = heard_clean(ctx, data, language, end - start)
        if noise and noisy is not None:
            noisy.append(f"{start:.0f}-{end:.0f} s")
        return text

    return ctx.pmap(one, windows)


def transcribe_audio(ctx: ToolContext, inp: TranscribeInput) -> TranscriptResult:
    p = ctx.workspace.resolve_input(inp.path)
    lang = L.require(inp.language, "transcribe") if inp.language else None
    windows, duration = audio_windows(ctx, p)
    ctx.require_budget(sum(end - start for start, end, wav in windows if not ctx.client.is_cached(
        "transcribe", {"language": lang or "auto"}, wav)) / 60 * 0.10, f"Transcribing {duration:.0f} s of audio",
        "Stop and report what was completed, or re-run with a larger --max-cost-inr.")
    noisy: list[str] = []
    texts = transcribe_windows(ctx, windows, lang, noisy)
    transcript = " ".join(t for t in texts if t).strip()
    if noisy:
        ctx.warn(f"Indic-Transcribe returned noise instead of words for the audio at {', '.join(sorted(noisy))}, "
                 "even after a retry. That part is missing, so the transcript is incomplete: say so, and do not "
                 "present a translation of it as the whole recording.")
    if not transcript:
        ctx.warn("No speech was recognised; the file may be silent or music only.")
    guess = guess_language(transcript)
    language = lang or guess.best
    if not lang and guess.ambiguous and guess.note:
        ctx.warn(f"Language detected from script only: {guess.note}")
    stem = p.stem
    t_path = ctx.workspace.new_path(f"{stem}_transcript", ".txt")
    t_path.write_text(transcript + "\n", encoding="utf-8")
    s_path = ctx.workspace.new_path(f"{stem}_segments", ".json")
    segments = [{"start_s": a, "end_s": b, "text": t} for (a, b, _), t in zip(windows, texts, strict=True)]
    s_path.write_text(json.dumps({"source": str(p), "language": language, "duration_s": round(duration, 3),
                                  "segments": segments}, ensure_ascii=False, indent=2), encoding="utf-8")
    for path, kind in ((t_path, "text"), (s_path, "json")):
        ctx.workspace.register(path, kind=kind, origin="bodhan", tool="transcribe_audio",
                               model="indic-transcribe", language=language or "")
    return TranscriptResult(transcript_path=str(t_path), segments_path=str(s_path), language=language,
                            duration_s=round(duration, 3), windows=len(windows), chars=len(transcript),
                            incomplete_windows=sorted(noisy),
                            untrusted_preview=preview(transcript, ctx.limits.preview_chars)[0])


# ---- synthesis ------------------------------------------------------------------------------
def _source_text(ctx: ToolContext, text: str | None, text_path: str | None, stem: str) -> tuple[str, Path]:
    if bool(text) == bool(text_path):
        raise ToolError("invalid_input", "Pass exactly one of text or text_path.",
                        "Use text_path for files and text for a short string.")
    if text_path:
        p = ctx.workspace.resolve_input(text_path)
        if kind_of(p) != "text":
            raise ToolError("unsupported_media", f"{p.name} is not a text file.",
                            "Extract text first with ocr_document or transcribe_audio.")
        return read_text(p), p
    p = ctx.workspace.new_path(stem, ".txt", work=True)
    p.write_text(text or "", encoding="utf-8")
    ctx.workspace.register(p, kind="text", origin="derived", tool="inline_text")
    return text or "", p


def _check_script(text: str, lang: str) -> None:
    expected = L.SCRIPT.get(lang)
    g = guess_language(text)
    if expected and g.script and g.script != expected and g.share >= 0.6:
        raise ToolError(
            "invalid_input",
            f"The text is in {g.script} script but the language is {L.NAMES.get(lang, lang)} "
            f"({expected} script).",
            f"Translate the text to {lang} with translate_text first, or pass the language the text "
            "is actually written in.")


def _synth(ctx: ToolContext, text: str, voice: str, lang: str, style: str | None) -> bytes:
    """One chunk; implausible duration (a known Indic-Speak failure) is redone as two halves."""
    wav = ctx.speak(text, voice, lang, style)
    expected = max(0.8, len(text) / ctx.limits.tts_chars_per_s)
    dur = wav_duration(wav)
    if (dur < 0.35 * expected or dur > 2.5 * expected) and len(text) > 40:
        a, b = halve(text)
        if a and b:
            ctx.warn(f"Chunk audio length {dur:.1f} s was implausible for {len(text)} chars; re-made in halves.")
            return concat_wavs([ctx.speak(a, voice, lang, style), ctx.speak(b, voice, lang, style)])
    return wav


def synthesize_speech(ctx: ToolContext, inp: SpeechInput) -> SpeechResult:
    lang = L.require(inp.language, "speak")
    voice = L.pick_voice(lang, inp.voice, inp.gender)
    style = None
    if inp.style:
        style = next((s for s in L.STYLES if s.lower() == inp.style.strip().lower()), None)
        if not style:
            raise ToolError("invalid_input", f"Unknown style '{inp.style}'.",
                            "Valid styles: " + ", ".join(L.STYLES))
    raw, text_file = _source_text(ctx, inp.text, inp.text_path, inp.output_name or f"speech_{lang}")
    text = speakable(raw)
    if not text.strip():
        raise ToolError("invalid_input", "There is no text to speak.", "Pass non-empty text.")
    _check_script(text, lang)
    own = 0
    if inp.numbers == "own_words":
        text, own = numbers.for_speech(text, lang)
    chunks = chunk_for_tts(text, ctx.limits.tts_max_chars)
    chars = sum(len(c) for c in chunks)
    uncached = sum(len(c) for c in chunks if not ctx.client.is_cached(
        "speak", {"voice": voice, "lang": lang, "style": style}, c))
    verify_cost = (chars / ctx.limits.tts_chars_per_s) / 60 * 0.10 if inp.verify else 0.0
    ctx.require_budget(uncached / 10_000 * 6.0 + verify_cost, f"Speaking {chars} characters (with verification)",
                       "Shorten the text (fewer words in the English before translation), or stop and report "
                       "what was completed.")

    try:
        wavs = ctx.pmap(lambda c: _synth(ctx, c, voice, lang, style), chunks)
    except ToolError as err:
        if err.code not in ("rate_limited", "upstream_unavailable", "timeout"):
            raise
        done = sum(ctx.client.is_cached("speak", {"voice": voice, "lang": lang, "style": style}, c) for c in chunks)
        raise ToolError(err.code, err.message,
                        f"{done} of {len(chunks)} parts were made and are saved. Call synthesize_speech again "
                        f"with the same text, language and voice ({voice}) to reuse them and pay only for the "
                        "rest; a different voice or gender starts again from zero.",
                        retryable=True, details=err.details) from err
    verification = None
    if inp.verify:
        wavs, verification = _verify_chunks(ctx, chunks, wavs, voice, lang, style)

    joined = concat_wavs(wavs, ctx.limits.tts_gap_s)
    stem = inp.output_name or f"{text_file.stem}_{lang}_speech"
    wav_path = ctx.workspace.new_path(stem, ".wav", work=inp.audio_format == "mp3")
    wav_path.write_bytes(joined)
    out = wav_path
    if inp.audio_format == "mp3":
        try:
            out = wav_to_mp3(wav_path, ctx.workspace.new_path(stem, ".mp3"), AI_LABEL)
        except ToolError as err:
            out = ctx.workspace.new_path(stem, ".wav")
            out.write_bytes(joined)
            ctx.warn(f"MP3 encoding failed ({err.message}); delivered WAV instead.")
    duration = wav_duration(joined)
    ctx.workspace.register(out, kind="audio", origin="bodhan", tool="synthesize_speech",
                           model="indic-speak", language=lang, voice=voice, text_path=str(text_file),
                           label=AI_LABEL)
    if verification is not None:
        ctx.verifications[str(out.resolve())] = verification
    return SpeechResult(audio_path=str(out), text_path=str(text_file), language=lang, voice=voice,
                        duration_s=round(duration, 2), chunks=len(chunks),
                        chars=sum(len(c) for c in chunks), verification=verification, numbers_in_own_words=own)


def _verify_chunks(ctx: ToolContext, chunks: list[str], wavs: list[bytes], voice: str, lang: str,
                   style: str | None) -> tuple[list[bytes], dict]:
    script = L.SCRIPT.get(lang, "Latin")
    stt_lang = lang if lang in L.TRANSCRIBE else None

    def check(item: tuple[str, bytes]) -> dict:
        text, wav = item
        heard, noise = heard_clean(ctx, wav, stt_lang, wav_duration(wav))
        m = {**speech_match(text, heard, script), "heard": heard}
        # The checker's own transcriber failed: that says nothing about the audio, so it is inconclusive.
        m["inconclusive"] = bool(noise) and not m["passed"]
        return m

    try:
        results = ctx.pmap(check, list(zip(chunks, wavs, strict=True)))
    except ToolError as err:
        if err.code != "budget_exceeded":
            raise
        ctx.warn("The audio was made but could not be verified: the budget ran out.")
        return wavs, {"method": "per-chunk back-transcription with Indic-Transcribe", "passed": False,
                      "chunks": len(chunks), "skipped": "budget exhausted before verification"}
    resynth = 0
    for i, (text, res) in enumerate(zip(chunks, results, strict=True)):
        if res["passed"] or res.get("inconclusive") or len(text) < 30:
            continue
        a, b = halve(text)
        if not (a and b):
            continue
        resynth += 1
        try:
            wav_a, wav_b = ctx.speak(a, voice, lang, style), ctx.speak(b, voice, lang, style)
            heard = " ".join(ctx.transcribe(w, stt_lang, wav_duration(w)) for w in (wav_a, wav_b))
        except ToolError as err:
            if err.code != "budget_exceeded":
                raise
            ctx.warn("No budget left to re-make a failing speech chunk.")
            break
        again = {**speech_match(text, heard, script), "heard": heard}
        if again["passed"] or again["recall"] > res["recall"]:
            wavs[i], results[i] = concat_wavs([wav_a, wav_b]), again
    failed = [i + 1 for i, r in enumerate(results) if not r["passed"] and not r.get("inconclusive")]
    unchecked = [i + 1 for i, r in enumerate(results) if r.get("inconclusive")]
    if failed:
        ctx.warn(f"Speech chunks {failed} still differ from their text after one retry. Making the audio again "
                 "will not change that; deliver it with status partial and name the parts to check.")
    if unchecked:
        ctx.warn(f"Speech chunks {unchecked} could not be checked: Indic-Transcribe returned noise when listening "
                 "back, which says nothing about the audio itself. Do not re-make it; report it as unverified.")
    return wavs, {
        "method": "per-chunk back-transcription with Indic-Transcribe",
        "passed": not failed and not unchecked,
        "chunks": len(chunks),
        "resynthesized_chunks": resynth,
        "failed_chunks": failed,
        "inconclusive_chunks": unchecked,
        "mean_cer": round(sum(r["cer"] for r in results) / len(results), 4),
        "min_recall": round(min(r["recall"] for r in results), 4),
        "repeats_found": [r["repeats"] for r in results if r["repeats"]],
    }


def verify_speech(ctx: ToolContext, inp: VerifySpeechInput) -> VerificationResult:
    audio = ctx.workspace.resolve_input(inp.audio_path)
    expected_path = ctx.workspace.resolve_input(inp.expected_text_path)
    lang = L.normalise_code(inp.language)
    stt_lang = lang if lang in L.TRANSCRIBE else None
    expected = speakable(read_text(expected_path))
    windows, duration = audio_windows(ctx, audio)
    noisy: list[str] = []
    heard = " ".join(t for t in transcribe_windows(ctx, windows, stt_lang, noisy) if t)
    m = speech_match(expected, heard, L.SCRIPT.get(lang, "Latin"))
    if noisy and not m["passed"]:  # the checker failed, not necessarily the audio
        result = VerificationResult(passed=False, checks=[Check(
            name="transcription_noise", passed=False,
            detail=f"Indic-Transcribe returned noise for {', '.join(sorted(noisy))}; the audio could not be checked")],
            metrics={"inconclusive": True, "recall": m["recall"], "duration_s": round(duration, 2)})
        ctx.verifications[str(audio.resolve())] = result.model_dump()
        return result
    checks = [
        Check(name="coverage", passed=m["recall"] >= 0.85,
              detail=f"{m['recall']:.0%} of the expected text was heard back"),
        Check(name="no_repetition", passed=not m["repeats"],
              detail="repeated: " + "; ".join(m["repeats"]) if m["repeats"] else "none"),
        Check(name="length", passed=m["ratio"] <= 1.5,
              detail=f"heard/expected letters = {m['ratio']}"),
    ]
    result = VerificationResult(passed=all(c.passed for c in checks), checks=checks,
                                metrics={"cer": m["cer"], "recall": m["recall"], "ratio": m["ratio"],
                                         "duration_s": round(duration, 2)})
    ctx.verifications[str(audio.resolve())] = result.model_dump()
    return result


# ---- subtitles ------------------------------------------------------------------------------
def make_subtitles(ctx: ToolContext, inp: SubtitlesInput) -> SubtitleResult:
    from bodhan_mcp.tools.translate import translate_lines

    p = ctx.workspace.resolve_input(inp.segments_path)
    try:
        data = json.loads(read_text(p))
        segments = data["segments"]
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise ToolError("invalid_input", f"{p.name} is not a segments file from transcribe_audio.",
                        "Pass the segments_path returned by transcribe_audio.") from exc
    windows = [(float(seg["start_s"]), float(seg["end_s"]), str(seg.get("text", "")).strip())
               for seg in segments if str(seg.get("text", "")).strip()]
    if not windows:
        raise ToolError("invalid_input", "The transcript has no speech to subtitle.",
                        "Check the audio; nothing was recognised.")
    language = data.get("language")
    translated = False
    texts = [w[2] for w in windows]
    if inp.target_language:
        target = L.require(inp.target_language, "translate")
        if target != language:
            # Translate whole windows (pause to pause, <= 28 s) so each request has full context.
            # Indic-Transcribe returns no punctuation, so cutting first would translate fragments.
            texts = translate_lines(ctx, texts, target)
            language, translated = target, True
    cues: list[Cue] = []
    for (start, end_s, _), text in zip(windows, texts, strict=True):
        cues.extend(window_to_cues(start, end_s, text))
    srt = to_srt(cues)
    out = ctx.workspace.new_path(inp.output_name or f"{p.stem.replace('_segments', '')}_{language}", ".srt")
    out.write_text(srt, encoding="utf-8")
    ctx.workspace.register(out, kind="subtitles", origin="bodhan", tool="make_subtitles",
                           model="indic-translate" if translated else "indic-transcribe",
                           language=language or "")
    if translated:
        g = guess_language(" ".join(c.text for c in cues))
        expected = L.SCRIPT.get(language or "", "Latin")
        checks = [Check(name="windows_translated", passed=len(texts) == len(windows),
                        detail=f"{len(windows)} windows translated whole, {len(cues)} cues"),
                  Check(name="no_empty_cues", passed=all(c.text.strip() for c in cues)),
                  Check(name="script", passed=g.script == expected,
                        detail=f"output script {g.script}, expected {expected}")]
        missing = [n for (_s, _e, src), tr in zip(windows, texts, strict=True) for n in missing_numbers(src, tr)]
        checks.append(Check(name="numbers_preserved", passed=not missing,
                            detail=("missing: " + ", ".join(missing[:10])) if missing else "all numbers present"))
        ctx.verifications[str(out.resolve())] = VerificationResult(
            passed=all(c.passed for c in checks), checks=checks,
            metrics={"spoken_numbers_as_digits": sum(ctx.digit_runs)}).model_dump()
    return SubtitleResult(srt_path=str(out), cues=len(cues), language=language, translated=translated)


__all__ = ["transcribe_audio", "synthesize_speech", "verify_speech", "make_subtitles",
           "audio_windows", "transcribe_windows", "Path"]
