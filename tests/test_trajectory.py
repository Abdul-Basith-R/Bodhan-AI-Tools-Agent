"""Multi-step evaluation: the path a run took (tool order, file hand-offs, wasted calls) and multi-turn tasks."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from test_agent_e2e import last_results, run  # noqa: F401  (run is a fixture)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "evals"))
import run_suite  # noqa: E402


def write_trace(folder: Path, events: list[dict]) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "trace.jsonl").write_text("\n".join(json.dumps(e) for e in events), encoding="utf-8")
    return folder


def call(step: int, tool: str, args: dict, ok: bool = True, **data: object) -> list[dict]:
    result = {"ok": ok, "data": data} if ok else {"ok": False, "error": {"code": "bad_input"}}
    return [{"event": "tool_call", "step": step, "tool": tool, "arguments": args},
            {"event": "tool_result", "step": step, "tool": tool, "result": result}]


def chain(tmp_path: Path) -> Path:
    """transcribe -> translate (uses the transcript) -> speak (uses the translation), one failed call, one repeat."""
    return write_trace(tmp_path / "run", [
        {"event": "llm_turn", "turn": 1},
        *call(1, "transcribe_audio", {"audio_path": "C:\\in\\note.wav"},
              transcript_path="C:\\out\\artifacts\\note_hi.txt"),
        {"event": "llm_turn", "turn": 2},
        *call(2, "translate_text", {"text_path": "out/artifacts/nope.txt"}, ok=False),
        *call(3, "translate_text", {"text_path": "artifacts/note_hi.txt", "target_language": "en"},
              translation_path="/x/artifacts/note_en.txt"),
        {"event": "duplicate_call", "tool": "translate_text"},
        *call(4, "synthesize_speech", {"text_path": "/x/artifacts/note_en.txt"}, audio_path="/x/artifacts/note.wav",
              text_path="/x/artifacts/note_en.txt"),
        {"event": "llm_turn", "turn": 3},
    ])


def test_trajectory_reads_order_files_and_waste(tmp_path: Path) -> None:
    t = run_suite.trajectory(chain(tmp_path))
    assert t["ok_tools"] == ["transcribe_audio", "translate_text", "synthesize_speech"]
    assert t["steps"][0]["produced"] == ["note_hi.txt"]  # Windows paths too
    assert t["steps"][-1]["produced"] == ["note.wav"]     # the echoed input is not something it made
    assert t["wasted"] == 2 and t["llm_turns"] == 3
    assert run_suite.path_text(["ocr_document"] * 3 + ["translate_text"]) == "ocr_document x3 -> translate_text"
    assert run_suite.path_text([]) == "(no tool calls)"


def test_trajectory_checks(tmp_path: Path) -> None:
    traj = run_suite.trajectory(chain(tmp_path))
    good = {"expect_tools": ["translate_text", "synthesize_speech"],
            "expect_order": ["transcribe_audio", "translate_text", "synthesize_speech"],
            "expect_flow": [["transcribe_audio", "translate_text"], ["translate_text", "synthesize_speech"]],
            "forbid_tools": ["ocr_document"], "min_tool_calls": 3, "max_wasted": 2}
    assert run_suite.check_trajectory(good, traj) == []
    bad = {"expect_tools": ["translate_text*2"], "expect_order": ["translate_text", "transcribe_audio"],
           "expect_flow": [["synthesize_speech", "translate_text"]], "forbid_tools": ["synthesize_speech"],
           "min_tool_calls": 5, "max_wasted": 0}
    problems = " | ".join(run_suite.check_trajectory(bad, traj))
    for words in ("expected translate_text*2", "out of order", "did not use the output of synthesize_speech",
                  "called synthesize_speech", "at least 5", "2 wasted calls"):
        assert words in problems


def test_a_conversation_runs_turn_by_turn_and_is_checked_per_turn(tmp_path: Path, monkeypatch) -> None:
    seen: list[tuple[str, Path, Path | None]] = []

    def fake_turn(task: dict, out: Path, env: dict, previous: Path | None = None) -> dict:
        seen.append((task["task"], out, previous))
        problems = ["no audio"] if task["task"] == "read it" else []
        return {"status": "completed", "problems": problems, "cost_inr": 0.5, "time_s": 2.0, "steps": 2,
                "out": str(out), "answer": task["task"], "path": "translate_text", "wasted": 0, "llm_turns": 2,
                "has_report": True}

    monkeypatch.setattr(run_suite, "run_turn", fake_turn)
    task = {"id": "conv", "group": "multistep", "task": "translate", "files": ["a.txt"],
            "turns": [{"task": "read it"}, {"task": "shorter"}]}
    row = run_suite.run_once(task, tmp_path / "conv_r1", {})
    assert [s[0] for s in seen] == ["translate", "read it", "shorter"]
    assert seen[0][2] is None and seen[1][2] == tmp_path / "conv_r1" and seen[2][2] == tmp_path / "conv_r1__t2"
    assert row["passed"] is False and row["problems"] == ["turn 2: no audio"]
    assert row["cost_inr"] == 1.5 and row["steps"] == 6 and row["status"] == "completed/completed/completed"
    assert row["path"].startswith("t1: translate_text | t2:") and len(row["turns"]) == 3


def test_later_turns_are_not_run_without_an_earlier_report(tmp_path: Path, monkeypatch) -> None:
    calls: list[str] = []

    def no_report(task: dict, out: Path, env: dict, previous: Path | None = None) -> dict:
        calls.append(task["task"])
        return {"status": "no report", "problems": ["no report: crash"], "cost_inr": 0.0, "time_s": 1.0,
                "steps": 0, "out": str(out), "answer": "", "path": "", "wasted": 0, "llm_turns": 0,
                "has_report": False}

    monkeypatch.setattr(run_suite, "run_turn", no_report)
    row = run_suite.run_once({"id": "c", "group": "g", "task": "first", "files": [], "turns": [{"task": "next"}]},
                             tmp_path / "c", {})
    assert calls == ["first"] and "turn 2: not run" in " ".join(row["problems"])


def test_every_multistep_task_is_well_formed() -> None:
    tasks = json.loads((Path(__file__).resolve().parent.parent / "evals" / "multistep_tasks.json")
                       .read_text(encoding="utf-8"))
    from bodhan_agent.agent import BY_NAME
    tools = {*BY_NAME, "write_english"}
    known = set(run_suite.CHECK_KEYS)
    assert len({t["id"] for t in tasks}) == len(tasks) >= 12
    for t in tasks:
        assert t["group"] == "multistep" and t["task"] and isinstance(t["files"], list)
        for step in [t, *t.get("turns", [])]:
            assert not set(step) - known, (t["id"], set(step) - known)
            named = [x.partition("*")[0] for x in step.get("expect_tools", [])] + step.get("expect_order", []) \
                + [x for pair in step.get("expect_flow", []) for x in pair]
            assert set(named) <= tools, (t["id"], set(named) - tools)


def test_a_real_run_trace_scores_the_chain(run, tmp_path: Path) -> None:
    """The harness reads what the agent really writes: summary -> translation -> speech, files handed on."""
    src = tmp_path / "in" / "tip.txt"
    src.parent.mkdir()
    src.write_text("Farmers should test their soil every two years to buy only the fertiliser they need.",
                   encoding="utf-8")
    made: dict[str, str] = {}

    def translate(m: list) -> list:
        if "summary" not in made:
            made["summary"] = last_results(m)[0]["data"]["path"]
        return [("translate_text", {"text_path": made["summary"], "target_language": "ta"})]

    steps = [
        lambda m: [("write_english", {"instruction": "One-line summary", "source_paths": [str(src)],
                                      "max_words": 30, "filename": "tip_summary.md"})],
        translate,
        translate,  # the identical call again: answered from memory, counted as wasted
        lambda m: [("synthesize_speech", {"text_path": last_results(m)[0]["data"]["translation_path"],
                                          "language": "ta"})],
        lambda m: [("finish", {"status": "completed", "answer": "Tamil summary and audio attached.",
                               "artifacts": [last_results(m)[0]["data"]["audio_path"]]})],
    ]
    _, report, out, _ = run("Summarise this tip in one line, translate it into Tamil and read it aloud",
                            [src.parent], steps)
    traj = run_suite.trajectory(out)
    task = {"expect_order": ["write_english", "translate_text", "synthesize_speech"],
            "expect_flow": [["write_english", "translate_text"], ["translate_text", "synthesize_speech"]],
            "expect_tools": ["translate_text"], "forbid_tools": ["transcribe_audio"], "max_wasted": 1}
    assert run_suite.check_trajectory(task, traj) == [], traj
    assert traj["wasted"] == 1 and traj["ok_tools"].count("translate_text") == 1  # the repeat was not re-run
    assert run_suite.path_text(traj["ok_tools"]).startswith("write_english -> translate_text")
    assert run_suite.check({**task, "expect_status": ["completed"], "expect_kinds": ["audio"],
                            "deliverable_languages": ["ta"]}, report, out) == []


def test_unused_steps_are_making_steps_whose_files_went_nowhere(tmp_path: Path) -> None:
    """Live, 8 Dec: a 101-word summary was translated, then rewritten to 100 words and translated
    again; the first translation was never used. Transcribing clips to find the Telugu ones is not waste."""
    folder = write_trace(tmp_path / "run", [
        *call(1, "transcribe_audio", {"audio_path": "in/clip_2.wav"}, transcript_path="w/clip_2_ta.txt"),
        *call(2, "write_english", {"source_paths": ["w/ocr.md"]}, path="a/summary_en.txt"),
        *call(3, "translate_text", {"text_path": "a/summary_en.txt"}, translation_path="a/summary_kn.txt"),
        *call(4, "write_english", {"source_paths": ["w/ocr.md"]}, path="a/summary_en_exact.txt"),
        *call(5, "translate_text", {"text_path": "a/summary_en_exact.txt"}, translation_path="a/summary_kn_7.txt"),
        *call(6, "synthesize_speech", {"text_path": "a/summary_kn_7.txt"}, audio_path="a/summary_kn.mp3"),
    ])
    report = {"deliverables": [{"path": "artifacts/summary_kn.mp3"}, {"path": "artifacts/summary_en_exact.txt"}]}
    traj = run_suite.trajectory(folder)
    traj["unused"] = run_suite.unused_steps(traj, report)
    assert traj["unused"] == ["translate_text"]  # the first summary fed the first translation, which fed nothing
    assert "1 steps made files nobody used (translate_text); allowed 0" in run_suite.check_trajectory(
        {"max_unused": 0}, traj)


def test_every_task_file_uses_only_known_checks() -> None:
    known = set(run_suite.CHECK_KEYS)
    for path in sorted((Path(__file__).resolve().parent.parent / "evals").glob("*tasks.json")):
        tasks = json.loads(path.read_text(encoding="utf-8"))
        assert len({t["id"] for t in tasks}) == len(tasks), path.name
        for t in tasks:
            for step in [t, *t.get("turns", [])]:
                assert not set(step) - known, (path.name, t["id"], set(step) - known)
            for spec in t.get("must_identify_or_note", []):
                assert set(spec) == {"pattern", "note"}, (path.name, t["id"])
