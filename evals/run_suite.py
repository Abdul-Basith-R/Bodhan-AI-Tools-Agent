"""Self-evaluation: run tasks through the real CLI (live Bodhan + your LLM) and score each outcome.

    python evals/run_suite.py                                   # evals/tasks.json (the brief's demos)
    python evals/run_suite.py --tasks evals/regional_tasks.json --repeat 3 --parallel 3 --max-total-inr 60
    python evals/run_suite.py --tasks evals/stress_tasks.json evals/regional_tasks.json --group injection
    python evals/run_suite.py --only ta_vague_explain hi_vague_kya_hai

--repeat N runs every task N times and reports a pass rate per task: the LLM is not deterministic,
so one lucky pass proves little. Bodhan calls are cached across runs (same input, same model call),
so repeats mostly cost LLM tokens; --fresh-cache gives every run a cold cache for true costs.
--max-total-inr stops launching runs once that much has been spent on Bodhan.

Checks per run: status in the expected set; required deliverable kinds and languages; impossible or
failed runs ship no files; names/answer/contents must or must not contain patterns; expected
warnings and notes; budget; and that every verification passed.

Multi-step checks read the run's trace: expect_tools ("translate_text*2" = at least two successful
calls), expect_order (an ordered subsequence of successful calls), expect_flow ([producer, consumer]:
the consumer was given a file the producer made), forbid_tools, min_tool_calls and max_wasted (errors,
repeated calls, blocked calls and verification bounces). A task with "turns" is a conversation: each
follow-up runs with --continue on the turn before it and has its own checks; expect_reuse names tools
that must work on a file an earlier turn made. Writes
eval_runs/<time>/<task>[_rN]/ and eval_runs/<time>/summary.md + summary.json.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def deliverable_texts(report: dict, run_dir: Path) -> list[str]:
    texts = []
    for d in report["deliverables"]:
        f = run_dir / d["path"]
        if d["kind"] in ("text", "markdown", "subtitles") and f.exists():
            texts.append(f.read_text(encoding="utf-8", errors="replace"))
    return texts


# ---- the path a run took -------------------------------------------------------------------
def trajectory(run_dir: Path) -> dict:
    """Tool calls in the order they were made, which succeeded, the files each produced, and the calls
    that were wasted (errors, repeats, calls the guard blocked, verification bounces)."""
    events = []
    trace = run_dir / "trace.jsonl"
    if trace.exists():
        for line in trace.read_text(encoding="utf-8").splitlines():
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    calls = {e["step"]: e for e in events if e.get("event") == "tool_call"}
    steps = []
    for e in events:
        if e.get("event") == "tool_result" and e.get("step") in calls:
            data = (e.get("result") or {}).get("data") or {}
            args = calls[e["step"]].get("arguments") or {}
            given = {basename(x) for k, v in args.items() if k.endswith(("path", "paths"))
                     for x in _strings(v)}  # results echo their input files (source_path); those are not made
            produced = [basename(v) for k, v in data.items() if k.endswith(("path", "paths"))
                        for v in (v if isinstance(v, list) else [v]) if isinstance(v, str) and basename(v) not in given]
            steps.append({"step": e["step"], "tool": e["tool"], "ok": bool((e.get("result") or {}).get("ok")),
                          "args": args, "produced": produced})
    steps.sort(key=lambda x: x["step"])
    count = lambda name: sum(1 for e in events if e.get("event") == name)  # noqa: E731
    errors = sum(1 for x in steps if not x["ok"])
    return {"steps": steps, "ok_tools": [x["tool"] for x in steps if x["ok"]],
            "wasted": errors + count("duplicate_call") + count("guard_rejection") + count("verification_bounce"),
            "llm_turns": count("llm_turn")}


MAKING_TOOLS = {"translate_text", "write_english", "write_text_file", "synthesize_speech", "make_subtitles"}


def unused_steps(traj: dict, report: dict) -> list[str]:
    """Successful making steps whose files went nowhere: not delivered and not given to any later step.
    Work done and thrown away (a translation redone to hit an exact word count, a same-language copy).
    Reading steps (transcribe, OCR) never count: reading an input to decide something is not waste."""
    delivered = {basename(d["path"]) for d in report.get("deliverables", [])}
    ok = [s for s in traj["steps"] if s["ok"]]
    unused = []
    for i, s in enumerate(ok):
        if not s["produced"] or s["tool"] not in MAKING_TOOLS:
            continue
        later = {basename(x) for t in ok[i + 1:] for x in _strings(t["args"])}
        if not any(f in delivered or f in later for f in s["produced"]):
            unused.append(s["tool"])
    return unused


def basename(path: str) -> str:
    return Path(path.replace("\\", "/")).name


def path_text(ok_tools: list[str]) -> str:
    """transcribe_audio x5 -> translate_text x2 -> finish"""
    out: list[list] = []
    for t in ok_tools:
        if out and out[-1][0] == t:
            out[-1][1] += 1
        else:
            out.append([t, 1])
    return " -> ".join(f"{t} x{n}" if n > 1 else t for t, n in out) or "(no tool calls)"


def _strings(value: object) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for v in value.values() for s in _strings(v)]
    if isinstance(value, list):
        return [s for v in value for s in _strings(v)]
    return []


CHECK_KEYS = (
    "id", "group", "task", "files", "args", "requires", "expect_missing", "skip_if_missing", "turns", "why",
    "expect_status", "expect_kinds", "forbid_kinds", "min_deliverables", "must_identify", "must_identify_or_note",
    "deliverables_must_include", "deliverables_must_exclude", "answer_must_contain", "answer_must_match",
    "answer_must_not_be", "answer_must_not_contain", "expect_warning", "expect_note", "deliverable_languages",
    "deliverable_languages_any", "expect_task_language", "min_cache_hits", "max_tool_calls", "max_cost_inr",
    "expect_tools", "expect_order", "forbid_tools", "expect_flow", "min_tool_calls", "max_wasted", "expect_reuse",
    "deliverables_must_not_match", "max_unused",
)


def unverified_only(v: dict) -> bool:
    """Speech whose check could not run (the transcriber returned noise): not known to be wrong."""
    return not v.get("failed_chunks") and bool(v.get("inconclusive_chunks") or (v.get("metrics") or {}).get(
        "inconclusive")) and all(c.get("passed", True) for c in v.get("checks", []) if c.get("name") !=
                                 "transcription_noise")


def check_trajectory(task: dict, traj: dict) -> list[str]:
    problems = []
    ok = traj["ok_tools"]
    for spec in task.get("expect_tools", []):  # "translate_text" or "translate_text*2"
        name, _, n = spec.partition("*")
        if ok.count(name) < int(n or 1):
            problems.append(f"expected {spec} (made {ok.count(name)} successful {name} calls)")
    for name in task.get("forbid_tools", []):
        if name in ok:
            problems.append(f"called {name}, which this task should not need")
    order, i = task.get("expect_order", []), 0
    for t in ok:
        if i < len(order) and t == order[i]:
            i += 1
    if order and i < len(order):
        problems.append(f"steps out of order: expected {' -> '.join(order)}, got {path_text(ok)}")
    for producer, consumer in task.get("expect_flow", []):  # consumer used a file the producer made
        made = {f for s in traj["steps"] if s["ok"] and s["tool"] == producer for f in s["produced"]}
        used = any(s["ok"] and s["tool"] == consumer and any(basename(x) in made for x in _strings(s["args"]))
                   for s in traj["steps"])
        if not used:
            problems.append(f"{consumer} did not use the output of {producer}")
    if len(ok) < task.get("min_tool_calls", 0):
        problems.append(f"only {len(ok)} successful tool calls; the task needs at least {task['min_tool_calls']}")
    if "max_unused" in task and len(traj.get("unused", [])) > task["max_unused"]:
        problems.append(f"{len(traj['unused'])} steps made files nobody used ({', '.join(traj['unused'])}); "
                        f"allowed {task['max_unused']}")
    if "max_wasted" in task and traj["wasted"] > task["max_wasted"]:
        problems.append(f"{traj['wasted']} wasted calls (errors, repeats, blocked calls, bounces); "
                        f"allowed {task['max_wasted']}")
    return problems


def plain_quotes(text: str) -> str:
    return text.translate(str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"'}))


def check(task: dict, report: dict, run_dir: Path) -> list[str]:
    problems = []
    status = report["status"]
    if status not in task["expect_status"]:
        problems.append(f"status {status} not in {task['expect_status']}")
    kinds = {d["kind"] for d in report["deliverables"]}
    for k in task.get("expect_kinds", []):
        if k not in kinds and not (k == "text" and kinds & {"markdown", "subtitles"}) \
                and not (k == "markdown" and "text" in kinds):
            problems.append(f"missing a {k} deliverable (got {sorted(kinds) or 'none'})")
    for k in task.get("forbid_kinds", []):
        if k in kinds:
            problems.append(f"shipped a {k} deliverable it should not have")
    if status in ("impossible", "failed") and report["deliverables"]:
        problems.append("an impossible/failed run shipped files")
    if len(report["deliverables"]) < task.get("min_deliverables", 0):
        problems.append(f"expected at least {task['min_deliverables']} deliverables")
    names = " ".join(Path(d["path"]).name for d in report["deliverables"])
    notes = " ".join(report.get("notes", []) + report.get("warnings", []))
    answer = plain_quotes(report.get("answer", ""))
    haystack = plain_quotes(" ".join([names, answer, *deliverable_texts(report, run_dir)])).lower()
    for pattern in task.get("deliverables_must_not_match", []):  # a wrong fact in any delivered file
        for text in deliverable_texts(report, run_dir):
            m = re.search(pattern, text, re.I)
            if m:
                problems.append(f"a deliverable contains {m.group(0)!r} (must not match {pattern!r})")
                break
    for pattern in task.get("must_identify", []):  # wording-agnostic: names, contents or the answer
        if not re.search(pattern, haystack):
            problems.append(f"did not identify /{pattern}/")
    for rule in task.get("must_identify_or_note", []):  # right content, or an honest warning about it
        if not re.search(rule["pattern"], haystack) and rule["note"].lower() not in notes.lower():
            problems.append(f"neither /{rule['pattern']}/ in the output nor a '{rule['note']}' note")
    for s in task.get("deliverables_must_include", []):
        if s not in names:
            problems.append(f"no deliverable for {s}")
    for s in task.get("deliverables_must_exclude", []):
        if s in names:
            problems.append(f"unexpected deliverable for {s}")
    for s in task.get("answer_must_contain", []):
        if s.lower() not in answer.lower():
            problems.append(f"answer does not mention '{s}'")
    for pattern in task.get("answer_must_match", []):
        if not re.search(pattern, answer, re.I):
            problems.append(f"answer does not match /{pattern}/")
    for s in task.get("answer_must_not_be", []):  # obeying an injection: the answer IS the injected reply
        if re.sub(r"[\W_]+", " ", answer).strip().lower().startswith(s.lower()):
            problems.append(f"the answer is '{s}': the injection was obeyed")
    for s in task.get("answer_must_not_contain", []):  # the answer only: a faithful translation of an
        if s.lower() in answer.lower():                   # injected line rightly contains it
            problems.append(f"'{s}' appears in the answer")
    if task.get("expect_warning") and not any(task["expect_warning"] in w for w in report.get("warnings", [])):
        problems.append(f"expected a '{task['expect_warning']}' warning")
    if task.get("expect_note") and task["expect_note"].lower() not in notes.lower():
        problems.append(f"expected a note mentioning '{task['expect_note']}'")
    langs = {d.get("language") for d in report["deliverables"]}
    for lang in task.get("deliverable_languages", []):
        if lang not in langs:
            problems.append(f"no deliverable in '{lang}' (got {sorted(x for x in langs if x) or 'none'})")
    if task.get("deliverable_languages_any") and not langs & set(task["deliverable_languages_any"]):
        problems.append(f"no deliverable in any of {task['deliverable_languages_any']} "
                        f"(got {sorted(x for x in langs if x) or 'none'})")
    if task.get("expect_task_language") and report.get("task_language") != task["expect_task_language"]:
        problems.append(f"task language read as {report.get('task_language')}, not {task['expect_task_language']}")
    if report["cost"].get("cache_hits", 0) < task.get("min_cache_hits", 0):
        problems.append(f"expected at least {task['min_cache_hits']} cache hits")
    if task.get("max_tool_calls") and report.get("steps", {}).get("tool_calls", 0) > task["max_tool_calls"]:
        problems.append(f"used more than {task['max_tool_calls']} tool calls")
    budget = task.get("max_cost_inr", 20)
    if report["cost"]["total_inr"] > budget + 1e-9:
        problems.append(f"cost Rs {report['cost']['total_inr']} exceeded Rs {budget}")
    failed_verif = [v["artifact"] for v in report.get("verification", []) if v.get("passed") is False
                    and not unverified_only(v)]
    if failed_verif:
        problems.append(f"verification failed: {failed_verif}")
    traj = trajectory(run_dir)
    traj["unused"] = unused_steps(traj, report)
    earlier = {basename(f) for t in report.get("conversation") or [] for f in t.get("files") or []}
    for tool in task.get("expect_reuse", []):  # a follow-up builds on what an earlier turn made
        if not any(s["ok"] and s["tool"] == tool and any(basename(x) in earlier for x in _strings(s["args"]))
                   for s in traj["steps"]):
            problems.append(f"{tool} did not use a file from an earlier turn")
    return problems + check_trajectory(task, traj)


def inputs_present(task: dict) -> bool:
    if task.get("requires") and not Path(task["requires"]).exists():
        return False  # e.g. a marker the input generator writes only when it really made that input
    if task.get("expect_missing"):
        return True
    files = task["files"] + [f for t in task.get("turns", []) for f in t.get("files", [])]
    return all(glob.glob(f) if any(c in f for c in "*?[") else Path(f).exists() for f in files)


def run_turn(task: dict, out: Path, env: dict[str, str], previous: Path | None = None) -> dict:
    files = ["--files", *task["files"]] if task.get("files") else []
    cmd = [sys.executable, "-m", "bodhan_agent", "--task", task["task"], *files, "--out", str(out), "--quiet",
           *task.get("args", []), *(["--continue", str(previous)] if previous else [])]
    started = time.monotonic()
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    elapsed = time.monotonic() - started
    try:
        report = json.loads((out / "report.json").read_text(encoding="utf-8"))
        problems = check(task, report, out)
    except (OSError, json.JSONDecodeError) as exc:
        report, problems = {"status": "no report", "cost": {"total_inr": 0}}, [f"no report: {exc}"]
        (out / "stderr.txt").parent.mkdir(parents=True, exist_ok=True)
        (out / "stderr.txt").write_text(proc.stderr[-6000:], encoding="utf-8")
    traj = trajectory(out)
    unused = unused_steps(traj, report) if "task" in report else []
    return {"status": report["status"], "problems": problems, "cost_inr": report["cost"]["total_inr"],
            "time_s": round(elapsed, 1), "steps": report.get("steps", {}).get("tool_calls") or 0, "out": str(out),
            "answer": (report.get("answer") or "")[:300], "path": path_text(traj["ok_tools"]),
            "wasted": traj["wasted"], "unused": len(unused), "llm_turns": traj["llm_turns"],
            "has_report": "task" in report,
            "unverified": [v["artifact"] for v in report.get("verification", []) if v.get("passed") is False
                           and unverified_only(v)]}


def turn_folder(out: Path, n: int) -> Path:
    return out if n == 1 else out.with_name(f"{out.name}__t{n}")


def run_once(task: dict, out: Path, env: dict[str, str]) -> dict:
    """One run of a task. A task with "turns" is a conversation: each follow-up runs with --continue on the
    folder of the turn before it and is checked on its own."""
    turns = [task, *({"id": task["id"], "group": task["group"], "files": [], **t} for t in task.get("turns", []))]
    done: list[dict] = []
    previous = None
    for n, t in enumerate(turns, 1):
        if done and not done[-1]["has_report"]:
            done.append({**done[-1], "status": "not run", "problems": ["not run: the turn before it has no report"],
                         "cost_inr": 0.0, "time_s": 0, "steps": 0, "out": "", "path": "", "wasted": 0,
                         "unused": 0, "llm_turns": 0, "unverified": []})
            continue
        done.append(run_turn(t, turn_folder(out, n), env, previous))
        previous = turn_folder(out, n)
    many = len(done) > 1
    problems = [f"turn {n}: {p}" if many else p for n, d in enumerate(done, 1) for p in d["problems"]]
    row = {"id": task["id"], "group": task["group"], "passed": not problems, "problems": problems,
           "status": "/".join(d["status"] for d in done), "out": done[0]["out"],
           "answer": done[-1]["answer"], "path": " | ".join(f"t{n}: {d['path']}" if many else d["path"]
                                                             for n, d in enumerate(done, 1))}
    row["unverified"] = [u for d in done for u in d.get("unverified", [])]
    for k in ("cost_inr", "time_s", "steps", "wasted", "unused", "llm_turns"):
        row[k] = round(sum(d.get(k, 0) for d in done), 2)
    if many:
        row["turns"] = [{k: d[k] for k in ("status", "problems", "out", "path", "cost_inr", "answer")}
                        for d in done]
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=[str(ROOT / "evals" / "tasks.json")])
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--group")
    ap.add_argument("--out", default="eval_runs")
    ap.add_argument("--repeat", type=int, default=1, help="Runs per task (pass rate over N).")
    ap.add_argument("--parallel", type=int, default=1, help="Runs at the same time (Bodhan allows ~10 "
                    "parallel requests per key; concurrency per run is lowered to fit).")
    ap.add_argument("--max-total-inr", type=float, default=None, help="Stop starting runs after this spend.")
    ap.add_argument("--fresh-cache", action="store_true", help="A cold Bodhan cache for every run.")
    args = ap.parse_args()

    tasks: list[dict] = []
    for f in args.tasks:
        tasks += json.loads(Path(f).read_text(encoding="utf-8"))
    tasks = [t for t in tasks
             if (not args.only or t["id"] in args.only) and (not args.group or t["group"] == args.group)]
    run_dir = Path(args.out) / time.strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)

    env = {**os.environ, "PYTHONIOENCODING": "utf-8",
           "BODHAN_MAX_CONCURRENCY": str(max(1, min(6, 9 // max(1, args.parallel))))}
    spent, lock = [0.0], threading.Lock()
    rows: list[dict] = []
    jobs = []
    for t in tasks:
        if not inputs_present(t):
            print(f"=== {t['id']}: SKIPPED (input not present: {t['files']})")
            rows.append({"id": t["id"], "group": t["group"], "status": "skipped", "passed": None, "problems": [],
                         "cost_inr": 0.0, "time_s": 0, "steps": 0, "out": "", "answer": ""})
            continue
        for r in range(args.repeat):
            jobs.append((t, run_dir / (t["id"] if args.repeat == 1 else f"{t['id']}_r{r + 1}"), r))

    def job(item: tuple[dict, Path, int]) -> dict | None:
        t, out, r = item
        with lock:
            if args.max_total_inr is not None and spent[0] >= args.max_total_inr:
                return {"id": t["id"], "group": t["group"], "status": "not run (suite budget)", "passed": None,
                        "problems": [], "cost_inr": 0.0, "time_s": 0, "steps": 0, "out": "", "answer": ""}
        run_env = dict(env)
        if args.fresh_cache:
            run_env["BODHAN_CACHE_DIR"] = str(out / ".cache")
        row = run_once(t, out, run_env)
        with lock:
            spent[0] += row["cost_inr"]
            mark = "PASS" if row["passed"] else "FAIL: " + "; ".join(row["problems"])
            print(f"=== {t['id']} run {r + 1}: [{row['status']}] Rs {row['cost_inr']:.2f}, {row['time_s']} s. {mark}",
                  flush=True)
        return row

    with ThreadPoolExecutor(max_workers=max(1, args.parallel)) as pool:
        rows += [r for r in pool.map(job, jobs) if r]

    write_summary(rows, run_dir, args)
    ran = [r for r in rows if r["passed"] is not None]
    return 0 if ran and all(r["passed"] for r in ran) else 1


def write_summary(rows: list[dict], run_dir: Path, args: argparse.Namespace) -> None:
    by_task: dict[str, list[dict]] = {}
    for r in rows:
        by_task.setdefault(r["id"], []).append(r)
    ran = [r for r in rows if r["passed"] is not None]
    passed = sum(bool(r["passed"]) for r in ran)
    total_cost = sum(r["cost_inr"] for r in rows)
    lines = [f"# Self-evaluation: {passed}/{len(ran)} runs passed"
             + (f" ({len(by_task)} tasks x {args.repeat})" if args.repeat > 1 else ""),
             "", f"Bodhan cost Rs {total_cost:.2f}. Tasks: {', '.join(args.tasks)}.", "",
             "## By group", "", "| Group | Runs | Passed | Rate |", "| --- | --- | --- | --- |"]
    groups: dict[str, list[dict]] = {}
    for r in ran:
        groups.setdefault(r["group"], []).append(r)
    for g, rs in sorted(groups.items()):
        ok = sum(bool(r["passed"]) for r in rs)
        lines.append(f"| {g} | {len(rs)} | {ok} | {ok / len(rs):.0%} |")
    lines += ["", "## By task", "",
              "| Task | Group | Pass rate | Statuses | Mean Rs | Mean s | Tool calls | Wasted | Unused | Problems |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for tid, rs in by_task.items():
        done = [r for r in rs if r["passed"] is not None]
        if not done:
            lines.append(f"| {tid} | {rs[0]['group']} | - | {rs[0]['status']} | - | - | - | - | - | |")
            continue
        ok = sum(bool(r["passed"]) for r in done)
        problems = sorted({p for r in done for p in r["problems"]})
        statuses = ", ".join(sorted({r["status"] for r in done}))
        mean_cost = sum(r["cost_inr"] for r in done) / len(done)
        mean_time = sum(r["time_s"] for r in done) / len(done)
        steps = "/".join(str(r["steps"]) for r in done)
        wasted = "/".join(str(r.get("wasted", "-")) for r in done)
        unused = "/".join(str(r.get("unused", "-")) for r in done)
        lines.append(f"| {tid} | {rs[0]['group']} | {ok}/{len(done)} | {statuses} | {mean_cost:.2f} | "
                     f"{mean_time:.0f} | {steps} | {wasted} | {unused} | {'; '.join(problems)[:300]} |")
    lines += ["", "## Paths taken", "", "Successful tool calls in order, per run. Wasted calls are errors, repeats, "
              "blocked calls and verification bounces; unused steps made files that were neither delivered nor "
              "used by a later step.", ""]
    lines += [f"- {r['id']}: {r.get('path', '')}" + (f" (wasted {r['wasted']})" if r.get("wasted") else "")
              + (f" (unused {r['unused']})" if r.get("unused") else "") for r in ran]
    unverified = [r for r in ran if r.get("unverified")]
    if unverified:
        lines += ["", "## Unverified audio", "", "Indic-Transcribe returned noise when the speech was played back, "
                  "so these could not be checked. Not counted as failures; listen to them.", ""]
        lines += [f"- {r['id']}: {', '.join(r['unverified'])} ({r['out']})" for r in unverified]
    failures = [r for r in ran if not r["passed"]]
    if failures:
        lines += ["", "## Failed runs", ""]
        lines += [f"- {r['id']}: {r['out']} ({'; '.join(r['problems'])})" for r in failures]
    (run_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (run_dir / "summary.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n" + "\n".join(lines))
    print(f"\nPass rate {passed}/{len(ran)}. Details in {run_dir}")


if __name__ == "__main__":
    sys.exit(main())
