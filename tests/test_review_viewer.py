"""The local run viewer: lists runs, serves only run files and listed inputs, and saves reviews."""
from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

import review


@pytest.fixture
def server(tmp_path):
    run_dir = tmp_path / "eval_runs" / "20261208_000000"
    run = run_dir / "te_names_check"
    (run / "artifacts").mkdir(parents=True)
    (run / "artifacts" / "out_en.txt").write_text("The train to New York.", encoding="utf-8")
    clip = tmp_path / "clip_1.wav"
    clip.write_bytes(b"RIFF....WAVE")
    (tmp_path / "secret.txt").write_text("do not serve", encoding="utf-8")
    events = [{"t": 0, "event": "run_start", "task": "Translate"},
              {"t": 0.1, "event": "preflight", "manifest": [{"path": str(clip), "kind": "audio"}]}]
    (run / "trace.jsonl").write_text("\n".join(json.dumps(e) for e in events), encoding="utf-8")
    (run / "report.json").write_text(json.dumps({"status": "completed", "task": "Translate", "cost": {"total_inr": 0},
                                                 "deliverables": [{"path": "artifacts/out_en.txt"}]}), encoding="utf-8")
    row = {"id": "te_names_check", "group": "g", "passed": False, "problems": ["x"],
           "out": "eval_runs\\20261208_000000\\te_names_check"}  # written on Windows
    (run_dir / "summary.json").write_text(json.dumps([row]), encoding="utf-8")
    store = review.RunStore(run_dir)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), review.make_handler(store))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", run_dir
    httpd.shutdown()


def get(url: str) -> tuple[int, bytes]:
    try:
        with urllib.request.urlopen(url) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, b""


def test_index_run_and_files(server) -> None:
    base, _ = server
    index = json.loads(get(base + "/api/index")[1])
    assert index["rows"][0]["id"] == "te_names_check" and index["rows"][0]["passed"] is False  # Windows path in summary
    run = json.loads(get(base + "/api/run/te_names_check")[1])
    assert run["files"][0]["text"] == "The train to New York." and run["inputs"][0]["name"] == "clip_1.wav"
    assert get(base + "/out/te_names_check/artifacts/out_en.txt")[0] == 200
    assert get(base + "/in/te_names_check/0")[0] == 200
    assert get(base + "/")[0] == 200


def test_nothing_outside_the_run_or_its_inputs_is_served(server) -> None:
    base, _ = server
    for path in ("/out/te_names_check/..%2F..%2F..%2Fsecret.txt", "/out/..%2F..%2Fsecret.txt", "/in/te_names_check/5",
                 "/api/run/..%2F..", "/in/te_names_check/-1"):
        assert get(base + path)[0] == 404, path


def test_review_is_saved_to_the_run_folder(server) -> None:
    base, run_dir = server
    body = json.dumps({"verdict": "wrong", "harness_wrong": False, "comment": "Says New York"}).encode()
    req = urllib.request.Request(base + "/api/review/te_names_check", data=body, method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        assert json.loads(r.read())["verdict"] == "wrong"
    saved = json.loads((run_dir / "review.json").read_text(encoding="utf-8"))
    assert saved["te_names_check"]["comment"] == "Says New York"
    assert json.loads(get(base + "/api/index")[1])["rows"][0]["review"]["verdict"] == "wrong"


def test_each_turn_of_a_conversation_is_its_own_row(tmp_path) -> None:
    run_dir = tmp_path / "20261208_010000"
    turns = []
    for n, (name, problems) in enumerate([("conv_r1", []), ("conv_r1__t2", ["no audio"])], 1):
        d = run_dir / name
        d.mkdir(parents=True)
        events = [{"event": "tool_call", "step": 1, "tool": "translate_text", "arguments": {}},
                  {"event": "tool_result", "step": 1, "tool": "translate_text", "result": {"ok": True, "data": {}}}]
        (d / "trace.jsonl").write_text("\n".join(json.dumps(e) for e in events), encoding="utf-8")
        report = {"status": "completed", "task": f"turn {n}", "cost": {"total_inr": 0},
                  "conversation": [{"task": "turn 1"}] if n == 2 else []}
        (d / "report.json").write_text(json.dumps(report), encoding="utf-8")
        turns.append({"out": f"eval_runs\\x\\{name}", "problems": problems, "status": "completed"})
    row = {"id": "conv", "group": "multistep", "passed": False, "problems": ["turn 2: no audio"],
           "out": turns[0]["out"], "turns": turns}
    (run_dir / "summary.json").write_text(json.dumps([row]), encoding="utf-8")
    rows = {r["key"]: r for r in review.RunStore(run_dir).index()["rows"]}
    assert rows["conv_r1"]["id"] == "conv (turn 1/2)" and rows["conv_r1"]["passed"] is True
    assert rows["conv_r1__t2"]["passed"] is False and rows["conv_r1__t2"]["problems"] == ["no audio"]
    assert rows["conv_r1__t2"]["follow_up"] == 1 and rows["conv_r1"]["path"] == "translate_text"
