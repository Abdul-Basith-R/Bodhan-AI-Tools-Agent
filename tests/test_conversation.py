"""Follow-up turns (--continue): earlier tasks, answers and files carry over, provenance included."""
from __future__ import annotations

import json
from pathlib import Path

from helpers import Step, last_results


def test_follow_up_reads_out_the_earlier_translation(run, tmp_path, fake_api) -> None:
    note = tmp_path / "in" / "ration.txt"
    note.parent.mkdir()
    note.write_text("The ration shop opens at nine on Monday.", encoding="utf-8")
    task1 = "இந்த அறிவிப்பைத் தமிழில் மொழிபெயர்த்துக் கொடுங்கள்"
    fake_api.translation_overrides = {task1: "translate this notice to english"}
    turn1: list[Step] = [
        lambda m: [("translate_text", {"text_path": str(note), "target_language": "ta"})],
        lambda m: [("finish", {"status": "completed", "answer": "Translated into Tamil: ration_ta.txt.",
                               "artifacts": [last_results(m)[0]["data"]["translation_path"]]})],
    ]
    code1, report1, out1, _ = run(task1, [note.parent], turn1)
    assert code1 == 0 and report1["task_language"] == "ta" and report1["conversation"] == []
    tamil = out1 / report1["deliverables"][0]["path"]

    turn2: list[Step] = [
        lambda m: [("synthesize_speech", {"text_path": str(tamil), "language": "ta"})],
        lambda m: [("finish", {"status": "completed", "answer": "Here it is as audio.",
                               "artifacts": [last_results(m)[0]["data"]["audio_path"]]})],
    ]
    code2, report2, out2, llm2 = run("Now read it aloud", [], turn2, "--continue", str(out1))
    msg = llm2.seen[0][1]["content"]
    assert "EARLIER IN THIS CONVERSATION" in msg and "translate this notice to Tamil" in msg
    assert "Translated into Tamil: ration_ta.txt." in msg and "made in an earlier turn" in msg
    assert "USER LANGUAGE (from earlier in this conversation): Tamil (ta)" in msg
    assert code2 == 0 and {d["kind"] for d in report2["deliverables"]} == {"audio"}
    assert len(report2["conversation"]) == 1 and report2["conversation"][0]["task"] == task1
    assert "Follow-up to 1 earlier turn" in (out2 / "result.md").read_text(encoding="utf-8")

    turn3: list[Step] = [lambda m: [("finish", {"status": "impossible", "answer": "Stopping the test here."})]]
    _, report3, _, llm3 = run("And once more, slower", [], turn3, "--continue", str(out2))
    assert len(report3["conversation"]) == 2  # the conversation keeps growing
    assert llm3.seen[0][1]["content"].count("The user asked:") == 2


def test_earlier_llm_text_still_cannot_be_voiced_as_tamil(run, tmp_path) -> None:
    src = tmp_path / "in" / "c.txt"
    src.parent.mkdir()
    src.write_text("Water evaporates and falls as rain.", encoding="utf-8")
    turn1: list[Step] = [
        lambda m: [("write_english", {"instruction": "One line", "source_paths": [str(src)], "max_words": 20,
                                      "filename": "line_en.md"})],
        lambda m: [("finish", {"status": "completed", "answer": "Done.",
                               "artifacts": [last_results(m)[0]["data"]["path"]]})],
    ]
    _, report1, out1, _ = run("Summarise this in one line", [src.parent], turn1)
    english = out1 / report1["deliverables"][0]["path"]
    turn2: list[Step] = [
        lambda m: [("synthesize_speech", {"text_path": str(english), "language": "ta"})],
        lambda m: [("finish", {"status": "failed", "answer": "Stopping the test here."})],
    ]
    _, _, _, llm2 = run("Read that in Tamil", [], turn2, "--continue", str(out1))
    rejection = json.loads(llm2.seen[1][-1]["content"])
    assert rejection["ok"] is False and "Bodhan model" in rejection["error"]["message"]


def test_an_earlier_file_delivered_again_is_copied_not_reverified(run, tmp_path, fake_api) -> None:
    note = tmp_path / "in" / "tip.txt"
    note.parent.mkdir()
    note.write_text("Test your soil every two years.", encoding="utf-8")
    turn1: list[Step] = [
        lambda m: [("translate_text", {"text_path": str(note), "target_language": "hi"})],
        lambda m: [("finish", {"status": "completed", "answer": "Hindi text attached.",
                               "artifacts": [last_results(m)[0]["data"]["translation_path"]]})],
    ]
    _, report1, out1, _ = run("Translate this tip into Hindi", [note.parent], turn1)
    hindi = out1 / report1["deliverables"][0]["path"]
    calls_before = len(fake_api.calls)
    turn2: list[Step] = [
        lambda m: [("synthesize_speech", {"text_path": str(hindi), "language": "hi"})],
        lambda m: [("finish", {"status": "completed", "answer": "Text and audio attached.",
                               "artifacts": [str(hindi), last_results(m)[0]["data"]["audio_path"]]})],
    ]
    _, report2, out2, _ = run("Give me the Hindi text and the audio together", [], turn2, "--continue", str(out1))
    kinds = {d["kind"]: d for d in report2["deliverables"]}
    assert set(kinds) == {"text", "audio"}
    text = kinds["text"]
    assert not Path(text["path"]).is_absolute() and (out2 / text["path"]).exists()  # copied into this run
    assert text["origin"] == "bodhan" and text["verification"] == report1["deliverables"][0]["verification"]
    translate_calls = [c for c in fake_api.calls[calls_before:] if "translat" in str(c).lower()]
    assert not translate_calls  # the copy was not translated or verified again


def test_a_chain_cut_by_the_step_limit_gets_a_finish_only_turn(run, tmp_path) -> None:
    src = tmp_path / "in" / "tip.txt"
    src.parent.mkdir()
    src.write_text("Test your soil every two years.", encoding="utf-8")
    def wrap(m: list) -> list:
        made = [json.loads(x["content"])["data"]["translation_path"] for x in m if x["role"] == "tool"
                and "translation_path" in (json.loads(x["content"]).get("data") or {})]
        return [("finish", {"status": "partial", "answer": "Tamil and Hindi are done; Telugu and the audio "
                            "were not made because the step limit was reached.", "artifacts": made})]

    steps: list[Step] = [
        lambda m: [("translate_text", {"text_path": str(src), "target_language": "ta"})],
        lambda m: [("translate_text", {"text_path": str(src), "target_language": "hi"})],
        wrap,
    ]
    code, report, out, llm = run("Translate this into Tamil, Hindi and Telugu and read each aloud",
                                 [src.parent], steps, "--max-steps", "2")
    last = llm.seen[-1]
    assert "no more tool calls" in last[-1]["content"]
    assert report["status"] == "partial" and "Telugu" in report["answer"]
    assert report["stop_reason"].startswith("step limit")
    events = [json.loads(x) for x in (out / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(e.get("wrap_up") for e in events if e["event"] == "llm_turn")
    assert {d["language"] for d in report["deliverables"]} == {"ta", "hi"}


def test_the_step_limit_still_stops_if_the_planner_will_not_finish(run, tmp_path) -> None:
    src = tmp_path / "in" / "tip.txt"
    src.parent.mkdir()
    src.write_text("Test your soil every two years.", encoding="utf-8")
    steps: list[Step] = [lambda m: [("translate_text", {"text_path": str(src), "target_language": "ta"})]]
    _, report, _, _ = run("Translate this into Tamil and Hindi", [src.parent], steps, "--max-steps", "1")
    assert report["status"] == "partial" and report["answer"].startswith("Stopped early: step limit")
