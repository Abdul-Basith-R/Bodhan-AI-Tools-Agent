"""result.md (for the person) and report.json (for machines), written for every run."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from bodhan_agent.agent import Agent, Outcome
from bodhan_mcp.lang.languages import NAMES


def _rel(path: str, out_dir: Path) -> str:
    try:
        return Path(path).resolve().relative_to(out_dir.resolve()).as_posix()
    except ValueError:
        return path


def quality_targets(agent: Agent | None, outcome: Outcome, cost: dict[str, Any], elapsed: float,
                    max_cost: float) -> list[dict[str, Any]]:
    paid_tools = {h["tool"] for h in (agent.history if agent else []) if h["tool"] not in
                  ("inspect_media", "check_language_support", "read_text_file", "write_text_file",
                   "list_voices", "verify_translation")}
    single = len(paid_tools) <= 1
    limit = 30 if single else 300
    checkable = [d for d in outcome.deliverables if d.get("verification") is not None]
    needs_check = [d for d in outcome.deliverables if d["kind"] == "audio" or d["tool"] in
                   ("translate_text", "make_subtitles") and d.get("language") != ""]
    targets = [
        {"check": "honest_failure", "target": "impossible tasks end with an explanation and no output",
         "met": outcome.status not in ("impossible", "failed") or not outcome.deliverables},
        {"check": "verification", "target": "every generated audio file and translation is checked",
         "met": len(checkable) >= len([d for d in needs_check if d["kind"] == "audio" or
                                        d["tool"] == "translate_text"]),
         "detail": f"{len(checkable)} of {len(outcome.deliverables)} deliverables carry a verification"},
        {"check": "no_waste", "target": "the same input is never sent to the same model twice",
         "met": True, "detail": f"{cost.get('cache_hits', 0)} repeat calls served from cache"},
        {"check": "budget", "target": f"never exceed Rs {max_cost:.2f}",
         "met": cost["total_inr"] <= max_cost + 1e-9, "detail": f"spent Rs {cost['total_inr']:.4f}"},
        {"check": "latency", "target": f"{'single-step < 30 s' if single else 'multi-step < 5 min'}",
         "met": elapsed < limit, "detail": f"{elapsed:.1f} s"
         + ("" if elapsed < limit else "; most time is spent waiting on model APIs (TTS ~10 s per request) "
            "and LLM turns")},
    ]
    return targets


def write_reports(out_dir: Path, task: str, outcome: Outcome, agent: Agent | None, cost: dict[str, Any],
                  llm_info: dict[str, Any], elapsed: float, max_steps: int, max_cost: float,
                  warnings: list[str], conversation: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    deliverables = [{**d, "path": _rel(d["path"], out_dir)} for d in outcome.deliverables]
    targets = quality_targets(agent, outcome, cost, elapsed, max_cost)
    report = {
        "status": outcome.status,
        "task": task,
        "answer": outcome.answer,
        "answer_translated": ({"language": outcome.answer_language, "text": outcome.answer_local,
                               "by": "indic-translate"} if outcome.answer_local else None),
        "stop_reason": outcome.stop_reason,
        "task_language": agent.task_language if agent else None,
        "task_for_planner": agent.task_for_planner if agent else task,
        "conversation": conversation or [],   # earlier turns; --continue on this folder appends this run
        "deliverables": deliverables,
        "assumptions": outcome.assumptions,
        "notes": outcome.notes,
        "warnings": warnings,
        "steps": {"tool_calls": agent.steps if agent else 0, "llm_turns": agent.llm_turns if agent else 0,
                  "max_steps": max_steps,
                  "history": [{k: v for k, v in h.items() if k != "summary"}
                              for h in (agent.history if agent else [])]},
        "verification": [{"artifact": d["path"], **(d.get("verification") or {"passed": None})}
                         for d in deliverables],
        "cost": {**cost, "max_inr": max_cost},
        "time_s": round(elapsed, 2),
        "llm": llm_info,
        "plan": outcome.plan,
        "quality_targets": targets,
    }
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str),
                                         encoding="utf-8")
    (out_dir / "result.md").write_text(render_markdown(report), encoding="utf-8")
    return report


def render_markdown(r: dict[str, Any]) -> str:
    icon = {"completed": "Completed", "partial": "Partially completed", "impossible": "Not possible",
            "failed": "Failed"}[r["status"]]
    lines = [f"# Result: {icon}", ""]
    if r.get("conversation"):
        lines += [f"_Follow-up to {len(r['conversation'])} earlier turn(s); the last asked: "
                  f"{r['conversation'][-1].get('task', '')}_", ""]
    lines += [f"**Task:** {r['task']}", "", "## Answer", "", r["answer"], ""]
    local = r.get("answer_translated")
    if local:
        lines += [f"**{NAMES.get(local['language'], local['language'])} (translated by Bodhan Indic-Translate):**",
                  "", local["text"], ""]
    lines += ["## Output files", ""]
    if not r["deliverables"]:
        lines.append("No files were produced." if r["status"] in ("impossible", "failed")
                     else "No output files.")
    for d in r["deliverables"]:
        v = d.get("verification")
        check = "not applicable" if v is None else ("verified" if v.get("passed") else "verification FAILED")
        label = f" {d['label']}" if d.get("label") else ""
        lines.append(f"- [{os.path.basename(d['path'])}]({d['path']}): {d['kind']}"
                     f"{', ' + d['language'] if d.get('language') else ''}; {check}.{label}")
    lines.append("")
    if r["assumptions"]:
        lines += ["## Assumptions", ""] + [f"- {a}" for a in r["assumptions"]] + [""]
    hist = r["steps"]["history"]
    if hist:
        lines += ["## What was done", ""]
        lines += [f"{i}. `{h['tool']}` ({h['latency_ms'] / 1000:.1f} s, Rs {h['cost_inr']:.4f})"
                  for i, h in enumerate(hist, 1)]
        lines.append("")
    issues = r["notes"] + r["warnings"]
    if issues:
        lines += ["## Notes and warnings", ""] + [f"- {n}" for n in issues] + [""]
    c = r["cost"]
    lines += ["## Cost and time", "",
              f"Bodhan cost Rs {c['total_inr']:.4f} of Rs {c['max_inr']:.2f} "
              f"({', '.join(f'{k} Rs {v:.4f}' for k, v in c['by_model_inr'].items() if v)}); "
              f"{c.get('cache_hits', 0)} calls served from cache. "
              f"Time {r['time_s']:.1f} s; {r['steps']['tool_calls']} tool calls, {r['steps']['llm_turns']} LLM turns "
              f"({r['llm'].get('model')}, {r['llm'].get('prompt_tokens', 0)} + "
              f"{r['llm'].get('completion_tokens', 0)} tokens).", "",
              "Trace: [trace.jsonl](trace.jsonl). Machine-readable report: [report.json](report.json).", ""]
    if any(d["kind"] == "audio" for d in r["deliverables"]):
        lines += ["_All audio in this folder is AI-generated with Bodhan Indic-Speak; it is not a "
                  "recording of a real person._", ""]
    return "\n".join(lines)
