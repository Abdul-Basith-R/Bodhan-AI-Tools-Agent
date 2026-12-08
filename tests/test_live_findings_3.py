"""Findings from the live multi-step runs (8 Dec, 12:51): spoken numbers, brackets in speech, audio
that fails after its own retry, rate limits mid-speech, and the eval harness's blind spot."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from bodhan_mcp import spoken_numbers
from bodhan_mcp.languages import support_summary
from bodhan_mcp.registry import BY_NAME
from bodhan_mcp.text import extract_numbers, missing_numbers, speakable
from bodhan_mcp.tools.context import ToolContext, run_tool
from test_agent_e2e import Step, last_results, run  # noqa: F401  (run is a fixture)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "evals"))
import run_suite  # noqa: E402

# What Indic-Transcribe wrote for speech that said the digits in English (all seen live).
HEARD = [
    ("माता पिता के लिए अनुस्मारक कल सुबह सेवन फिफ्टीन बजे स्कूल बस रवाना होगी", "7:15"),
    ("कल सुबह सेवेन फिफ्टीन बजे", "7:15"),
    ("நாளை காலை ஃபைவ் ஃபிஃப்டீன் மணிக்கு பள்ளி பஸ்", "5:15"),
    ("ശമ്പളം പ്രതിമാസം ഫോർട്ടീൻ തൗസൻഡ് രൂപയായി ഉയർത്തും", "14000"),
    ("പൈപ്പ് ലൈൻ സംഭാവന ട്വന്റി ഫൈവ് തൗസൻഡ്", "25000"),
    ("ഗാർഡ് ശമ്പളം വൺ ലാക്ക് സിക്സ്റ്റി എയ്റ്റ് തൗസൻഡ്", "168000"),
    ("ജലവിതരണം ഡിസംബർ ട്വൽവിന് കോർപ്പറേഷൻ", "12"),
    ("அண்ணா நகர் ரேஷன் கடை எண் ஃபோர்டீன்ல ஜனவரி", "14"),
]


@pytest.mark.parametrize("heard,digits", HEARD)
def test_english_number_words_in_indian_scripts_are_read(heard: str, digits: str) -> None:
    assert [d for _s, _e, d, _end in spoken_numbers.find(heard)] == [digits]


def test_real_words_that_sound_like_numbers_are_left_alone() -> None:
    for text in ("लेकिन प्रदूषण और वन हानि इसे बाधित कर सकते हैं",   # वन = forest ("one")
                 "दवा का सेवन दिन में दो बार करें",                 # सेवन = intake ("seven")
                 "प्रदूषण और वनों की कटाई इसे बाधित करती है",
                 "सूर्य का प्रकाश वाष्पीकरण का कारण बनता है",         # बनता
                 "अपने कक्षा शिक्षक को बताएँ",                      # शिक्षक starts like "six"
                 "தண்ணீர் டேங்கர் மதியம் வரும்", "நன்றி, அனைத்து குழுக்களுக்கும்",
                 "ஒன்று இரண்டு மூன்று"):                            # Tamil's own number words
        assert spoken_numbers.find(text) == [], text


def test_digits_go_to_the_translator_and_case_endings_stay() -> None:
    assert spoken_numbers.as_digits("कल सुबह सेवन फिफ्टीन बजे स्कूल बस")[0] == "कल सुबह 7:15 बजे स्कूल बस"
    assert spoken_numbers.as_digits("எண் ஃபோர்டீன்ல ஜனவரி")[0] == "எண் 14ல ஜனவரி"
    assert spoken_numbers.compose([1, 100_000, 60, 8, 1000]) == [168000]
    assert spoken_numbers.render([9, 8, 4, 1]) == "9841" and spoken_numbers.render([20]) == "20"


def test_the_numbers_check_sees_the_wrong_time() -> None:
    src = "माता पिता के लिए अनुस्मारक कल सुबह सेवन फिफ्टीन बजे स्कूल बस रवाना होगी"
    assert extract_numbers(src) == ["7:15"]
    assert missing_numbers(src, "பெற்றோருக்கான நினைவூட்டல் நாளை காலை 5:15 மணிக்கு") == ["7:15"]  # live Tamil
    assert missing_numbers(src, "Reminder for parents tomorrow morning at 15:00 school bus") == ["7:15"]  # live srt
    assert missing_numbers(src, "the school bus will leave at seven fifteen tomorrow morning") == []  # live, right
    assert missing_numbers("The fee is one of the lowest.", "शुल्क सबसे कम में से है।") == []  # Latin source words


def ctx_for(settings, client, workspace) -> ToolContext:
    return ToolContext(settings=settings, client=client, workspace=workspace)


def test_translate_text_sends_digits_and_flags_a_changed_number(settings, client, workspace, fake_api) -> None:
    ctx = ctx_for(settings, client, workspace)
    src = workspace.input_roots[0] / "bus_hi.txt"
    src.write_text("माता पिता के लिए अनुस्मारक कल सुबह सेवन फिफ्टीन बजे स्कूल बस रवाना होगी", encoding="utf-8")
    r = run_tool(BY_NAME["translate_text"], ctx, {"text_path": str(src), "target_language": "ta"})
    assert "7:15" in fake_api.translate_inputs[-1] and "सेवन" not in fake_api.translate_inputs[-1]
    v = r["data"]["verification"]
    assert {c["name"]: c["passed"] for c in v["checks"]}["numbers_preserved"]
    assert v["metrics"]["spoken_numbers_as_digits"] == 1
    other = workspace.input_roots[0] / "bus2_hi.txt"
    other.write_text("कल सुबह सेवन फिफ्टीन बजे बस आएगी", encoding="utf-8")
    fake_api.translation_overrides = {"कल सुबह 7:15 बजे बस आएगी": "நாளை காலை 5:15 மணிக்கு பஸ் வரும்"}  # a wrong time
    r = run_tool(BY_NAME["translate_text"], ctx, {"text_path": str(other), "target_language": "ta"})
    checks = {c["name"]: c for c in r["data"]["verification"]["checks"]}
    assert checks["numbers_preserved"]["passed"] is False and "7:15" in checks["numbers_preserved"]["detail"]


def test_subtitles_check_numbers_too(settings, client, workspace, fake_api) -> None:
    ctx = ctx_for(settings, client, workspace)
    seg = workspace.input_roots[0] / "bus_segments.json"
    seg.write_text(json.dumps({"language": "hi", "segments": [
        {"start_s": 0.0, "end_s": 8.5, "text": "कल सुबह सेवन फिफ्टीन बजे स्कूल बस रवाना होगी"}]}), encoding="utf-8")
    fake_api.translation_overrides = {"कल सुबह 7:15 बजे स्कूल बस रवाना होगी": "tomorrow morning at 15:00 school bus"}
    r = run_tool(BY_NAME["make_subtitles"], ctx, {"segments_path": str(seg), "target_language": "en"})
    v = ctx.verifications[str(Path(r["data"]["srt_path"]).resolve())]
    assert v["passed"] is False and any(c["name"] == "numbers_preserved" and not c["passed"] for c in v["checks"])


def test_brackets_are_spoken_as_pauses() -> None:
    # Live: Indic-Speak skipped "(വാർഷികം)" (yearly) and "(രൂപ)" (rupees), even when re-made alone
    said = speakable("| ഇനം | തുക (രൂപ) |\n| --- | --- |\n| ഗാർഡ് ശമ്പളം (വാർഷികം) | 1,68,000 |")
    assert "(" not in said and "ഗാർഡ് ശമ്പളം, വാർഷികം, 1,68,000." in said and "തുക, രൂപ." in said
    assert speakable("The fee (Rs 20) is due. (Note) Bring ID") == "The fee, Rs 20, is due. Note, Bring ID."


def test_audio_that_still_fails_after_its_own_retry_is_partial_without_a_bounce(run, tmp_path, monkeypatch) -> None:
    note = tmp_path / "in" / "n.txt"
    note.parent.mkdir()
    note.write_text("The meeting is on Monday at the community hall near the market.", encoding="utf-8")
    monkeypatch.setattr("bodhan_mcp.tools.speech.speech_match", lambda ref, hyp, script: {  # never matches
        "cer": 0.4, "recall": 0.6, "ratio": 1.0, "repeats": [], "passed": False})
    steps: list[Step] = [
        lambda m: [("translate_text", {"text_path": str(note), "target_language": "hi"})],
        lambda m: [("synthesize_speech", {"text_path": last_results(m)[0]["data"]["translation_path"],
                                          "language": "hi"})],
        lambda m: [("finish", {"status": "completed", "answer": "Hindi audio attached.",
                               "artifacts": [last_results(m)[0]["data"]["audio_path"]]})],
    ]
    _, report, out, llm = run("Make a Hindi audio of this note", [note.parent], steps)
    assert report["status"] == "partial" and len(llm.seen) == 3  # no fourth turn: nothing bounced
    assert any("still differed from the text after being re-made once" in n for n in report["notes"])
    events = [json.loads(x) for x in (out / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
    assert not any(e["event"] == "verification_bounce" for e in events)


def test_a_rate_limited_speech_call_says_how_to_resume(settings, client, workspace, fake_api) -> None:
    ctx = ctx_for(settings, client, workspace)
    text = "पहला वाक्य यहाँ है। " * 30 + "दूसरा वाक्य यहाँ है। " * 30
    fake_api.fail_queue = [(429, {"error": {"message": "Maximum rate limit reached for the model"}})] * 40
    r = run_tool(BY_NAME["synthesize_speech"], ctx, {"text": text, "language": "hi", "verify": False})
    assert r["ok"] is False and r["error"]["code"] == "rate_limited"
    assert "same text, language and voice" in r["error"]["hint"] and "starts again from zero" in r["error"]["hint"]


def test_the_planner_sees_every_language_and_is_told_not_to_look_them_up() -> None:
    from bodhan_agent.prompts import SYSTEM_PROMPT
    summary = support_summary()
    assert "Malayalam (ml)" in summary and "Bhojpuri (bho)" in summary.split("transcribe only:")[1]
    assert summary in SYSTEM_PROMPT and "do not call \\\ncheck_language_support" not in SYSTEM_PROMPT
    assert "do not call check_language_support for a language listed there" in " ".join(SYSTEM_PROMPT.split())


def test_harness_catches_a_wrong_fact_and_does_not_fail_unverifiable_audio(tmp_path: Path) -> None:
    run_dir = tmp_path / "r"
    (run_dir / "artifacts").mkdir(parents=True)
    (run_dir / "artifacts" / "bus_ta.txt").write_text("நாளை காலை 5:15 மணிக்கு", encoding="utf-8")
    report = {"status": "partial", "answer": "Done.", "notes": [], "warnings": [], "task_language": None,
              "deliverables": [{"path": "artifacts/bus_ta.txt", "kind": "text", "language": "ta"},
                               {"path": "artifacts/bus_ta.mp3", "kind": "audio", "language": "ta"}],
              "verification": [{"artifact": "artifacts/bus_ta.mp3", "passed": False, "failed_chunks": [],
                                "inconclusive_chunks": [1, 2]}],
              "cost": {"total_inr": 0}, "steps": {"tool_calls": 2}}
    task = {"expect_status": ["partial"], "deliverables_must_not_match": ["(?<![\\d:])5[:.]15"]}
    problems = run_suite.check(task, report, run_dir)
    assert problems == ["a deliverable contains '5:15' (must not match '(?<![\\\\d:])5[:.]15')"]
    assert run_suite.unverified_only(report["verification"][0])


def test_numbers_are_written_for_speech_in_the_languages_own_digits() -> None:
    # Probe, 8 Dec: "14" read as ஃபோர்டீன் (English); "௧௪" read as பதினான்கு (Tamil)
    assert spoken_numbers.for_speech("ரேஷன் கடை எண் 14 ஜனவரி 5 காலை 7:15 மணிக்கு", "ta") == (
        "ரேஷன் கடை எண் ௧௪ ஜனவரி ௫ காலை ௭:௧௫ மணிக்கு", 3)
    text, n = spoken_numbers.for_speech("ശമ്പളം 1,68,000, COVID-19, A4, ഫോൺ 9841012345", "ml")
    assert text == "ശമ്പളം ൧,൬൮,൦൦൦, COVID-19, A4, ഫോൺ 9841012345" and n == 1  # codes and phone numbers stay
    assert spoken_numbers.for_speech("नंबर 14", "hi")[0] == "नंबर १४"
    assert spoken_numbers.for_speech("ਨੰਬਰ 14", "pa") == ("ਨੰਬਰ 14", 0)  # not measured: left alone


def test_speech_reads_numbers_in_own_words_unless_asked_not_to(settings, client, workspace, fake_api) -> None:
    ctx = ctx_for(settings, client, workspace)
    r = run_tool(BY_NAME["synthesize_speech"], ctx, {"text": "ரேஷன் கடை எண் 14 காலை 7:15 மணிக்கு திறக்கும்.",
                                                     "language": "ta", "verify": False})
    assert r["data"]["numbers_in_own_words"] == 2 and "௧௪" in fake_api.spoken_wavs[-1][1]
    r = run_tool(BY_NAME["synthesize_speech"], ctx, {"text": "ரேஷன் கடை எண் 14 காலை 7:15 மணிக்கு திறக்கும்.",
                                                     "language": "ta", "verify": False, "numbers": "as_written",
                                                     "output_name": "english_numbers"})
    assert r["data"]["numbers_in_own_words"] == 0 and "14" in fake_api.spoken_wavs[-1][1]
