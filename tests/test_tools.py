"""Each tool's chunking and limit handling, against the fake Bodhan API (no keys, no network)."""
import json
from pathlib import Path

import numpy as np
import pytest

from bodhan_mcp.api.ledger import CostLedger
from bodhan_mcp.formats.media import wav_bytes
from bodhan_mcp.registry import BY_NAME
from bodhan_mcp.tools.context import ToolContext, run_tool
from helpers import tone_with_pauses


def call(ctx: ToolContext, name: str, **args) -> dict:
    return run_tool(BY_NAME[name], ctx, args)


def inputs(ctx: ToolContext) -> Path:
    return ctx.workspace.input_roots[0]


def test_bad_arguments_are_structured_errors(ctx) -> None:
    r = call(ctx, "inspect_media", path=123)
    assert r["ok"] is False and r["error"]["code"] == "invalid_input"
    r = call(ctx, "inspect_media", path="nope.wav", extra=1)
    assert r["error"]["code"] == "invalid_input" and "extra" in r["error"]["message"]
    r = call(ctx, "inspect_media", path="missing.wav")
    assert r["error"]["code"] == "file_not_found" and r["error"]["hint"]


def test_paths_outside_sandbox_are_refused(ctx, tmp_path) -> None:
    outside = tmp_path / "secret.txt"
    outside.write_text("x")
    r = call(ctx, "read_text_file", path=str(outside))
    assert r["error"]["code"] == "path_not_allowed"


def test_language_support_per_model(ctx) -> None:
    fr = call(ctx, "check_language_support", language="French")["data"]
    assert fr["supported_anywhere"] is False and not fr["speak"]
    bho = call(ctx, "check_language_support", language="bho")["data"]
    assert bho["transcribe"] is True and bho["translate"] is False


def test_transcribe_three_minutes_in_windows(ctx, fake_api) -> None:
    src = inputs(ctx) / "note.wav"
    noise = np.random.default_rng(1).integers(-40, 40, int(185.0 * 16_000))
    src.write_bytes(wav_bytes(tone_with_pauses(185.0, 16_000) + noise, 16_000))  # windows all differ
    fake_api.transcripts = [f"वाक्य {i} यहाँ है।" for i in range(20)]
    r = call(ctx, "transcribe_audio", path=str(src), language="hi")
    assert r["ok"], r
    d = r["data"]
    assert 7 <= d["windows"] <= 9 and d["language"] == "hi"
    segs = json.loads(Path(d["segments_path"]).read_text(encoding="utf-8"))["segments"]
    assert all(s["end_s"] - s["start_s"] <= 28.0 + 1e-6 for s in segs)
    assert fake_api.count("/v1/audio/transcriptions") == d["windows"]
    assert r["cost_inr"] == pytest.approx(185 / 60 * 0.10, rel=0.02)


def test_translate_keeps_table_and_reports_verification(ctx) -> None:
    md = inputs(ctx) / "worksheet.md"
    md.write_text("# Worksheet 3\n\nWrite each fraction simply.\n\n| Fraction | Simplest |\n| --- | --- |\n"
                  "| 4/8 | 1/2 |\n| 6/9 | 2/3 |\n\nArea is $A = \\pi r^2$ for r = 7 cm.\n", encoding="utf-8")
    r = call(ctx, "translate_text", text_path=str(md), target_language="mr")
    assert r["ok"], r
    v = r["data"]["verification"]
    assert v["passed"], v
    out = Path(r["data"]["translation_path"]).read_text(encoding="utf-8")
    assert "| 4/8 | 1/2 |" in out and "$A = \\pi r^2$" in out


def test_silently_truncated_chunks_are_resplit(ctx, fake_api) -> None:
    fake_api.truncate_over_chars = 400
    text = " ".join(f"This is sentence number {i} about plants." for i in range(30))
    r = call(ctx, "translate_text", text=text, target_language="ta")
    assert r["ok"], r
    assert r["data"]["resplit_chunks"] >= 1
    assert r["data"]["verification"]["passed"], r["data"]["verification"]


def test_unsupported_language_fails_before_any_call(ctx, fake_api) -> None:
    r = call(ctx, "translate_text", text="Hello", target_language="French")
    assert r["error"]["code"] == "unsupported_language" and fake_api.calls == []
    r = call(ctx, "translate_text", text="Hello", target_language="bho")
    assert r["error"]["code"] == "unsupported_capability"


def test_speech_is_chunked_verified_and_labelled(ctx, fake_api) -> None:
    bengali = " ".join(f"এটি বাক্য নম্বর {i} এবং এটি একটি পরীক্ষা।" for i in range(12))
    r = call(ctx, "synthesize_speech", text=bengali, language="bn", gender="female")
    assert r["ok"], r
    d = r["data"]
    assert d["voice"] == "Ishita" and d["chunks"] >= 2 and d["audio_path"].endswith(".mp3")
    assert d["verification"]["passed"] and "AI-generated" in d["label"]
    assert fake_api.count("/v1/audio/speech") == d["chunks"]
    assert fake_api.count("/v1/audio/transcriptions") == d["chunks"]


def test_repeating_tts_chunk_is_remade(ctx, fake_api) -> None:
    text = "தமிழ் ஒரு பழமையான மொழி. இது இந்தியாவில் பேசப்படுகிறது. பல கோடி மக்கள் இதை பேசுகிறார்கள்."
    fake_api.corrupt_tts = {text}
    r = call(ctx, "synthesize_speech", text=text, language="ta", audio_format="wav")
    assert r["ok"], r
    v = r["data"]["verification"]
    assert v["resynthesized_chunks"] == 1 and v["passed"], v


def test_speech_refuses_text_in_wrong_script(ctx, fake_api) -> None:
    r = call(ctx, "synthesize_speech", text="This is English text.", language="hi")
    assert r["error"]["code"] == "invalid_input" and "translate" in r["error"]["hint"].lower()
    assert fake_api.calls == []


def test_speech_budget_checked_up_front(ctx, settings, fake_api) -> None:
    ctx.client.ledger = CostLedger(max_inr=0.01)
    long_tamil = "தமிழ் ஒரு பழமையான மொழி. " * 40
    r = call(ctx, "synthesize_speech", text=long_tamil, language="ta")
    assert r["error"]["code"] == "budget_exceeded" and fake_api.calls == []


def _pdf(path: Path, pages: int) -> Path:
    from PIL import Image, ImageDraw

    imgs = [Image.new("RGB", (300, 400), "white") for _ in range(pages)]
    for i, im in enumerate(imgs):  # distinct pages, so they are not cache hits of each other
        ImageDraw.Draw(im).rectangle([10, 10 + 20 * i, 60, 30 + 20 * i], fill="black")
    imgs[0].save(path, save_all=True, append_images=imgs[1:])
    return path


def test_ocr_pdf_page_by_page_and_headers_dropped(ctx, fake_api) -> None:
    pdf = _pdf(inputs(ctx) / "chapter.pdf", 3)
    fake_api.ocr_pages = ["Page one text.", "Page two text.", "Page three text."]
    r = call(ctx, "ocr_document", path=str(pdf))
    assert r["ok"], r
    d = r["data"]
    assert d["pages_read"] == [1, 2, 3] and fake_api.count("/v1/chat/completions") == 3
    text = Path(d["markdown_path"]).read_text(encoding="utf-8")
    assert "Running header" not in text and "Page three text." in text
    assert r["cost_inr"] == pytest.approx(0.60)


def test_detect_language_then_ocr_reuses_cache(ctx, fake_api) -> None:
    pdf = _pdf(inputs(ctx) / "scan.pdf", 2)
    fake_api.ocr_pages = ["यह हिंदी पाठ है।", "दूसरा पृष्ठ।"]
    d = call(ctx, "detect_language", path=str(pdf))["data"]
    assert d["best"] == "hi" and d["method"] == "ocr"
    r = call(ctx, "ocr_document", path=str(pdf))
    assert r["cached_calls"] == 1 and fake_api.count("/v1/chat/completions") == 2


def test_subtitles_translated_with_timestamps(ctx, fake_api) -> None:
    seg = inputs(ctx) / "seg.json"
    seg.write_text(json.dumps({"language": "hi", "segments": [
        {"start_s": 0, "end_s": 10, "text": "यह पहला वाक्य है। यह दूसरा वाक्य है।"},
        {"start_s": 10, "end_s": 18.5, "text": "यह तीसरा है।"}]}, ensure_ascii=False), encoding="utf-8")
    r = call(ctx, "make_subtitles", segments_path=str(seg), target_language="en")
    assert r["ok"], r
    srt = Path(r["data"]["srt_path"]).read_text(encoding="utf-8")
    assert r["data"]["cues"] == 2 and "00:00:18,500" in srt and r["data"]["translated"]  # short cues merged
    assert fake_api.count("/v1/chat/completions") == 2  # one request per window, not per cue


def test_write_and_read_text(ctx) -> None:
    w = call(ctx, "write_text_file", filename="summary.md", content="An English summary.")
    assert w["ok"]
    r = call(ctx, "read_text_file", path=w["data"]["path"], limit=10)
    assert r["data"]["untrusted_text"] == "An English" and r["data"]["next_offset"] == 10


def test_video_audio_track_is_transcribed(ctx, fake_api, tmp_path) -> None:
    from bodhan_mcp.formats.media import run_ffmpeg

    wav = tmp_path / "a.wav"
    wav.write_bytes(wav_bytes(tone_with_pauses(6.0, 16_000), 16_000))
    mp4 = inputs(ctx) / "clip.mp4"
    run_ffmpeg(["-f", "lavfi", "-i", "color=c=black:s=64x64:d=6", "-i", str(wav), "-shortest",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(mp4)])
    info = call(ctx, "inspect_media", path=str(mp4))["data"]
    assert info["kind"] == "video" and info["has_audio"] and info["duration_s"] == pytest.approx(6.0, abs=0.2)
    fake_api.transcripts = ["Bonjour tout le monde"]
    r = call(ctx, "transcribe_audio", path=str(mp4))
    assert r["ok"] and r["data"]["windows"] == 1


def test_silent_audio_costs_nothing(ctx, fake_api) -> None:
    src = inputs(ctx) / "silence.wav"
    src.write_bytes(wav_bytes(np.zeros(16_000 * 5, dtype="<i2"), 16_000))
    r = call(ctx, "transcribe_audio", path=str(src))
    assert r["ok"] and fake_api.calls == [] and r["warnings"]


def test_ocr_refuses_whole_document_it_cannot_afford(ctx, fake_api) -> None:
    ctx.client.ledger = CostLedger(max_inr=0.45)
    pdf = _pdf(inputs(ctx) / "long.pdf", 3)
    r = call(ctx, "ocr_document", path=str(pdf))
    assert r["error"]["code"] == "budget_exceeded" and "pages='1-2'" in r["error"]["hint"]
    assert fake_api.calls == []
    r = call(ctx, "ocr_document", path=str(pdf), pages="1-2")
    assert r["ok"] and r["data"]["pages_read"] == [1, 2]


def test_speech_budget_includes_verification_and_keeps_unverified_audio(ctx, fake_api) -> None:
    text = "தமிழ் ஒரு பழமையான மொழி. இது இந்தியாவில் பேசப்படுகிறது. பல கோடி மக்கள் இதை பேசுகிறார்கள்."
    tts_cost = len(text) / 10_000 * 6.0
    ctx.client.ledger = CostLedger(max_inr=tts_cost * 1.001)  # TTS fits, verification does not
    r = call(ctx, "synthesize_speech", text=text, language="ta")
    assert r["error"]["code"] == "budget_exceeded" and fake_api.calls == []
    r = call(ctx, "synthesize_speech", text=text, language="ta", verify=False)
    assert r["ok"] and r["data"]["verification"] is None


def test_scanned_paragraphs_are_unwrapped_for_ocr_and_speech(ctx, fake_api) -> None:
    from bodhan_mcp.speech_text import chunk_for_tts, speakable

    scan = "It rises from oceans, lakes and\nrivers, travels as clouds. Plants use trans-\nport tubes."
    pdf = _pdf(inputs(ctx) / "scan.pdf", 1)
    fake_api.ocr_pages = [scan]
    r = call(ctx, "ocr_document", path=str(pdf))
    text = Path(r["data"]["markdown_path"]).read_text(encoding="utf-8")
    assert "lakes and rivers" in text and "transport" in text
    chunks = chunk_for_tts(speakable(scan), 240)
    assert chunks == ["It rises from oceans, lakes and rivers, travels as clouds. Plants use transport tubes."]


def test_output_names_never_get_a_second_extension(ctx) -> None:
    r = call(ctx, "translate_text", text="Hello there.", target_language="ta", output_name="greeting_ta.md")
    assert Path(r["data"]["translation_path"]).name == "greeting_ta.txt"
