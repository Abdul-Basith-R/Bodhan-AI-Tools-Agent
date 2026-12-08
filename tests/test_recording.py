"""Every LLM call and every Bodhan call of a run is recorded, so a run can be audited afterwards."""
from __future__ import annotations

import json

from helpers import Step, last_results


def lines(path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


def test_llm_and_bodhan_calls_are_recorded(run, tmp_path, fake_api) -> None:
    src = tmp_path / "in" / "chapter.txt"
    src.parent.mkdir()
    src.write_text("Water evaporates, forms clouds and falls as rain. Rivers carry it back to the sea.",
                   encoding="utf-8")
    steps: list[Step] = [
        lambda m: [("write_english", {"instruction": "A two-sentence summary", "source_paths": [str(src)],
                                      "max_words": 40, "filename": "summary_en.md"})],
        lambda m: [("translate_text", {"text_path": last_results(m)[0]["data"]["path"], "target_language": "ta"})],
        lambda m: [("translate_text", {"text_path": str(src), "target_language": "ta", "output_name": "again"}),
                   ("transcribe_audio", {"path": str(tmp_path / "missing.wav")})],
        lambda m: [("finish", {"status": "completed", "answer": "Done.",
                               "artifacts": [last_results(m)[0]["data"]["translation_path"]]})],
    ]
    code, report, out, llm = run("Summarise this in Tamil", [src.parent], steps)
    assert code == 0

    calls = lines(out / "llm_calls.jsonl")
    assert calls[0]["conversation"] == "setup" and calls[0]["tools"]
    planner = [c for c in calls if c["conversation"] == "planner"]
    assert [c["turn"] for c in planner] == [1, 2, 3, 4]
    assert planner[0]["first_message_index"] == 0 and planner[0]["sent"][0]["role"] == "system"
    # later turns carry only what was added since: the previous tool results, never the whole history
    assert all(m["role"] == "tool" for c in planner[1:] for m in c["sent"])
    rebuilt = sum(len(c["sent"]) + 1 for c in planner)   # each reply is appended once
    assert rebuilt == len(llm.seen[-1]) + 1
    assert planner[-1]["reply"]["tool_calls"][0]["name"] == "finish"
    written = [c for c in calls if c["conversation"] == "write_english"]
    assert written and "Water evaporates" in written[0]["sent"][1]["content"] and written[0]["reply"]["content"]

    bodhan = lines(out / "bodhan_calls.jsonl")
    tr = [b for b in bodhan if b["capability"] == "translate"]
    assert tr and tr[0]["input"]["target_language"] == "ta" and tr[0]["input"]["text"]
    assert tr[0]["output"]["text"] and tr[0]["call_id"]
    trace = lines(out / "trace.jsonl")
    model_calls = [e for e in trace if e["event"] == "model_call"]
    assert {e["call_id"] for e in model_calls} == {b["call_id"] for b in bodhan}
    assert all("input" not in e and "output" not in e for e in model_calls)  # the trace stays compact


def test_failed_bodhan_call_is_recorded(run, tmp_path, fake_api) -> None:
    note = tmp_path / "n.txt"
    note.write_text("The ration shop opens at nine.", encoding="utf-8")
    fake_api.fail_queue = [(401, {"error": {"message": "invalid key"}})]
    steps: list[Step] = [
        lambda m: [("translate_text", {"text_path": str(note), "target_language": "hi"})],
        lambda m: [("finish", {"status": "failed", "answer": "The key was rejected."})],
    ]
    code, report, out, llm = run("Translate into Hindi", [note], steps)
    errors = [b for b in lines(out / "bodhan_calls.jsonl") if b.get("error")]
    assert errors and errors[0]["error"]["code"] == "authentication_failed"
    assert errors[0]["input"]["text"].startswith("The ration shop")
