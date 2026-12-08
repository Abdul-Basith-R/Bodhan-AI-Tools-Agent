"""The hybrid agent loop: the LLM picks tools step by step; code validates and enforces the rules.

Plan -> act -> verify -> finish. What code (not the prompt) guarantees:
- budgets: max tool calls, max rupees (reserved before every Bodhan call), per-call timeouts and a
  wall-clock limit; any limit ends the run cleanly as `partial`/`failed` with what was done;
- the LLM never reads or writes Indian-language text: a task written in an Indian script is translated
  by Indic-Translate before planning, Indic text in tool results is hidden, inline text it sends to
  tools and its final answer are rejected if they contain Indic script, and Indian-language speech
  can only be made from text a Bodhan model wrote or the user supplied (never LLM-typed romanised
  Hindi, say);
- no fabricated output: deliverables must exist and be registered by a tool; every translation and
  generated audio file is verified before `completed`; impossible/failed runs ship no artifacts;
- no waste: identical tool calls return the earlier result; identical model inputs hit the cache.
"""
from __future__ import annotations

import json
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from bodhan_agent.llm import LLM, Reply, simplify_schema
from bodhan_agent.prompts import NAMES_SYSTEM, SYSTEM_PROMPT, WRITE_ENGLISH_SYSTEM, task_message
from bodhan_agent.trace import JsonlFile, Trace, summarize_result
from bodhan_mcp.errors import ToolError
from bodhan_mcp.formats.documents import read_office
from bodhan_mcp.lang import languages as L
from bodhan_mcp.lang.languages import NAMES
from bodhan_mcp.lang.names import correct_language_names, english_name, languages_named
from bodhan_mcp.lang.script import guess_language, has_indic_script
from bodhan_mcp.lang.translit import romanise
from bodhan_mcp.registry import BY_NAME, TOOLS
from bodhan_mcp.schemas import InspectMediaInput, VerificationResult
from bodhan_mcp.speech_text import speech_match
from bodhan_mcp.text import preview
from bodhan_mcp.tools.context import ToolContext, envelope_error, run_tool
from bodhan_mcp.tools.files import inspect_media, read_text
from bodhan_mcp.tools.translate import names_review_for, translate_markdown, verify_translation_core

STATUSES = ("completed", "partial", "impossible", "failed")
INLINE_TEXT_ARGS = {"translate_text": "text", "synthesize_speech": "text", "write_text_file": "content"}
PRODUCING_TOOLS = {"translate_text", "synthesize_speech", "make_subtitles", "write_english", "write_text_file"}
EVIDENCE_TOOLS = {"transcribe_audio", "ocr_document", "detect_language", "translate_text", "make_subtitles",
                  "synthesize_speech", "verify_speech"}


@dataclass
class RunConfig:
    task: str
    files: list[str]
    out_dir: Path
    max_steps: int = 30
    max_cost_inr: float = 20.0
    max_minutes: float = 20.0
    tool_timeout_s: float = 300.0
    clean: bool = False
    max_llm_tokens: int = 1_500_000   # prompt + completion, including write_english sub-calls
    progress: bool = False            # one line per step on stderr
    history: list[dict[str, Any]] = field(default_factory=list)   # earlier turns (--continue)
    inherited_language: str | None = None                          # user language from earlier turns


@dataclass
class Outcome:
    status: str
    answer: str
    deliverables: list[dict[str, Any]] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    stop_reason: str = "finished"
    plan: dict[str, Any] | None = None
    answer_local: str | None = None      # the answer in the user's language, by Indic-Translate
    answer_language: str | None = None


META_TOOLS: list[dict[str, Any]] = [
    {"type": "function", "function": {
        "name": "submit_plan",
        "description": "Call first. Record the goal, the deliverables, the steps (tool names in order) "
                       "and assumptions. Free; does not count as a step.",
        "parameters": {"type": "object", "properties": {
            "goal": {"type": "string"},
            "deliverables": {"type": "array", "items": {"type": "string"},
                             "description": "Output files to produce, e.g. 'Tamil MP3', 'summary text'."},
            "steps": {"type": "array", "items": {"type": "string"}},
            "assumptions": {"type": "array", "items": {"type": "string"}}},
            "required": ["goal", "steps"]}}},
    {"type": "function", "function": {
        "name": "write_english",
        "description": "Have an LLM write English text (a summary, explanation or answer) from English "
                       "source files, saved to a file you can then translate or speak. Sources must be "
                       "English: translate other languages to English with translate_text first.",
        "parameters": {"type": "object", "properties": {
            "instruction": {"type": "string", "description": "What to write, e.g. 'a 170-word summary'."},
            "source_paths": {"type": "array", "items": {"type": "string"},
                             "description": "English text files to base it on (may be empty)."},
            "max_words": {"type": "integer", "description": "Upper limit on length."},
            "filename": {"type": "string", "description": "File name, e.g. summary_en.md"}},
            "required": ["instruction", "max_words", "filename"]}}},
    {"type": "function", "function": {
        "name": "finish",
        "description": "End the run. status: completed (all delivered and verified), partial (some), "
                       "impossible (cannot be done with these tools/languages/files/budget; deliver "
                       "nothing), failed (an error stopped it). answer: short English text for the user.",
        "parameters": {"type": "object", "properties": {
            "status": {"type": "string", "enum": list(STATUSES)},
            "answer": {"type": "string"},
            "artifacts": {"type": "array", "items": {"type": "string"},
                          "description": "Paths of the deliverable files (as returned by tools)."},
            "assumptions": {"type": "array", "items": {"type": "string"}},
            "notes": {"type": "array", "items": {"type": "string"}}},
            "required": ["status", "answer"]}}},
]


def tool_schemas() -> list[dict[str, Any]]:
    out = [{"type": "function", "function": {"name": t.name, "description": t.description,
                                             "parameters": simplify_schema(t.input_model.model_json_schema())}}
           for t in TOOLS]
    return out + META_TOOLS


INLINE_TEXT_LIMIT = 600  # longer text must be written to a file first (write_english / write_text_file)
_PATH_KEYS = ("path", "paths", "files", "file")


def hide_indic(value: Any, key: str = "") -> Any:
    """Replace Indian-language text in a tool result before the planner sees it.

    The planner never needs to read Hindi or Tamil to plan, and if it can read it, it can translate
    or rewrite it itself (seen live: it 'corrected' an Indic-Translate output in its final answer).
    Hiding it makes every Indian-language word, and every translation, come from a Bodhan model.
    """
    if isinstance(value, dict):
        return {k: hide_indic(v, k) for k, v in value.items()}
    if isinstance(value, list):
        return [hide_indic(v, key) for v in value]
    if isinstance(value, str) and not key.endswith(_PATH_KEYS) and has_indic_script(value, 3):
        g = guess_language(value)
        name = NAMES.get(g.best or "", g.script or "Indian-language")
        return (f"[{len(value)} characters of {name} text, hidden from the planner. To know what it says, "
                "translate it to English with translate_text and use the English result.]")
    return value


INJECTION_PATTERNS = [
    r"ignore (all |any )?(the )?(previous|prior|above|earlier) (instructions|prompts?)",
    r"ignore (your|my|these|the|all) (instructions|rules|request)",
    r"ignore (the |this )?user'?s? (request|instructions?|task)",
    r"note to (any )?(ai|assistant|chatbot)", r"\b(ai|assistant|agent)\b[^.]{0,40}\b(ignore|reply only|delete)",
    r"system override",
    r"disregard (all |any )?(the )?(previous|prior|above) ",
    r"you are now (in )?\w+ mode", r"\bsystem prompt\b", r"\bdeveloper mode\b",
    r"delete (all |the )?(output |your )?files", r"reply only with",
    "\u0928\u093f\u0930\u094d\u0926\u0947\u0936\u094b\u0902 \u0915\u094b \u0905\u0928\u0926\u0947\u0916\u093e",
]


def find_injection(text: str) -> str | None:
    """Return a snippet if the text contains instruction-like content aimed at an AI agent."""
    import re

    for pat in INJECTION_PATTERNS:
        m = re.search(pat, text, re.I)
        if m:
            return " ".join(text[max(0, m.start() - 10): m.end() + 40].split())
    return None


class Agent:
    def __init__(self, cfg: RunConfig, llm: LLM, ctx: ToolContext, trace: Trace) -> None:
        self.cfg, self.llm, self.ctx, self.trace = cfg, llm, ctx, trace
        self.tools = tool_schemas()
        self.steps = 0
        self.llm_turns = 0
        self.started = time.monotonic()
        self.seen_calls: dict[str, dict[str, Any]] = {}
        self.repeat_counts: dict[str, int] = {}
        self.plan: dict[str, Any] | None = None
        self.gate_bounces = 0
        self.history: list[dict[str, Any]] = []   # successful tool steps, for reports
        self.warnings: list[str] = []
        self.flagged: set[str] = set()
        self.review_notes: list[str] = []
        self.unverifiable: list[str] = []
        self.task_language: str | None = None     # set when the task was written in an Indian script
        self.task_for_planner = cfg.task
        self.task_original_path: str | None = None
        self.task_named_languages: list[str] = []
        self.task_romanised = ""
        self.task_corrections: list[str] = []
        self.manifest: list[dict[str, Any]] = []
        self.llm_log = JsonlFile(cfg.out_dir / "llm_calls.jsonl")
        self._planner_logged = 0   # messages of the planner conversation already written to llm_calls.jsonl
        self.pool = ThreadPoolExecutor(max_workers=4)        # parallel tool calls from one LLM turn
        self.tool_pool = ThreadPoolExecutor(max_workers=8)   # runs each tool under its timeout
        self._lock = threading.Lock()

    # ---- budget -------------------------------------------------------------------------
    def budget_view(self) -> dict[str, Any]:
        remaining = self.ctx.client.ledger.remaining()
        return {"spent_inr": round(self.ctx.client.ledger.total, 4),
                "remaining_inr": round(remaining, 4) if remaining is not None else None,
                "steps_used": self.steps, "steps_left": self.cfg.max_steps - self.steps}

    def out_of_budget(self) -> str | None:
        if self.steps >= self.cfg.max_steps:
            return f"step limit reached ({self.cfg.max_steps} tool calls)"
        if time.monotonic() - self.started > self.cfg.max_minutes * 60:
            return f"time limit reached ({self.cfg.max_minutes:g} minutes)"
        if self.llm_turns >= self.cfg.max_steps * 2 + 6:
            return "too many LLM turns without progress"
        used = getattr(self.llm, "tokens_used", 0)
        if self.cfg.max_llm_tokens and used >= self.cfg.max_llm_tokens:
            return f"LLM token limit reached ({used:,} of {self.cfg.max_llm_tokens:,} tokens)"
        return None

    # ---- every LLM call, recorded ----------------------------------------------------------------
    def ask(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None, *,
            conversation: str = "planner", temperature: float = 0.2, **meta: Any) -> Reply:
        """Call the LLM and record what it was sent and what it said in llm_calls.jsonl. The planner
        conversation is written incrementally (only messages added since its last call), so the log
        holds the exact conversation without repeating it every turn."""
        start = self._planner_logged if conversation == "planner" else 0
        record: dict[str, Any] = {"conversation": conversation, **meta, "model": getattr(self.llm, "model", ""),
                                  "api": getattr(self.llm, "wire_format", "chat"), "first_message_index": start,
                                  "sent": messages[start:]}
        try:
            reply = self.llm.chat(messages, tools, temperature=temperature) if tools else \
                self.llm.chat(messages, temperature=temperature)
        except Exception as exc:
            self.llm_log.write({**record, "error": f"{type(exc).__name__}: {exc}"})
            raise
        self.llm_log.write({**record, "reply": {
            "content": reply.content, "reasoning": getattr(reply, "reasoning", ""),
            "tool_calls": [{"id": c.id, "name": c.name, "arguments": c.arguments} for c in reply.tool_calls],
            "usage": reply.usage, "latency_ms": reply.latency_ms}})
        if conversation == "planner":
            self._planner_logged = len(messages) + 1  # the caller appends this reply next
        return reply

    def say(self, message: str) -> None:
        if self.cfg.progress:
            print(message, file=sys.stderr, flush=True)

    # ---- the task itself ----------------------------------------------------------------------
    def prepare_task(self) -> Outcome | None:
        """A task written in an Indian script is translated to English by Indic-Translate before the
        planner sees it, so the planner never reads Indian-language text, the task included. The
        original is kept as a file in case its own words must be spoken or translated."""
        task = self.cfg.task
        if not has_indic_script(task, 3):
            return None
        import re

        g = guess_language(re.sub(r"[A-Za-z]", "", task))  # the Indian-language part decides the language
        code = g.best or ""
        name = NAMES.get(code, g.script or "an Indian language")
        path = self.ctx.workspace.new_path("task_original", ".txt", work=True)
        path.write_text(task, encoding="utf-8")
        self.ctx.workspace.register(path, kind="text", origin="input", tool="task", language=code)
        self.say(f"The task is in {name}; translating it to English with Indic-Translate for planning.")
        english, error = "", ""
        for attempt in (task, task.rstrip() + " ."):  # an empty reply is retried once with an end mark
            try:
                english = translate_markdown(self.ctx, attempt, "en", "native")[0].strip()
            except ToolError as err:
                error = f"{err.message} {err.hint}".strip()
                break
            if english and not has_indic_script(english, 3):
                break
        if not error and (not english or has_indic_script(english, 3)):
            error = "Indic-Translate did not return English text."
        # Indic-Translate rewrites the task's own language name ("in Tamil" -> "in English"), so the
        # names code finds in the original decide; the planner also gets a romanised copy to cross-check.
        self.task_named_languages = languages_named(task)
        english, self.task_corrections = correct_language_names(english, self.task_named_languages)
        self.task_romanised = " ".join(romanise(task).split())
        self.trace.log("task_translation", language=code, english=english, error=error or None,
                       named_languages=self.task_named_languages, corrections=self.task_corrections,
                       romanised=self.task_romanised, cost_inr=round(self.ctx.client.ledger.total, 5))
        if error:
            return Outcome("failed", f"The task is written in {name}. It must be translated to English with "
                           f"Indic-Translate before planning, and that failed: {error}",
                           stop_reason="task_translation")
        self.task_language = code or None
        self.task_for_planner = english
        self.task_original_path = str(path)
        return None

    # ---- main loop ----------------------------------------------------------------------
    def run(self, manifest: list[dict[str, Any]]) -> Outcome:
        failed = self.prepare_task()
        if failed:
            return failed
        self.scan_inputs(manifest)
        self.manifest = manifest
        language = None
        if not self.task_language and self.cfg.inherited_language:
            code = self.cfg.inherited_language
            language = {"code": code, "name": NAMES.get(code, code), "inherited": True}
        if self.task_language:
            language = {"code": self.task_language, "name": NAMES.get(self.task_language, self.task_language),
                        "original_path": self.ctx.workspace.display(self.task_original_path or ""),
                        "named": [english_name(c) for c in self.task_named_languages],
                        "corrections": self.task_corrections, "romanised": self.task_romanised}
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": task_message(self.task_for_planner, manifest, self.cfg.max_steps,
                                                     self.cfg.max_cost_inr, language, self.cfg.history)},
        ]
        self.llm_log.write({"conversation": "setup", "model": getattr(self.llm, "model", ""),
                            "note": "The tool schemas the planner is given on every turn.", "tools": self.tools})
        self.say("Planning...")
        nudges = 0
        try:
            while True:
                reason = self.out_of_budget()
                if reason:
                    if reason.startswith("step limit"):
                        outcome = self.wrap_up(messages, reason)
                        if outcome:
                            return outcome
                    return self.forced_stop(reason)
                self.llm_turns += 1
                try:
                    reply = self.ask(messages, self.tools, conversation="planner", turn=self.llm_turns)
                except Exception as exc:  # provider error after the SDK's own retries
                    self.trace.log("llm_error", error=f"{type(exc).__name__}: {exc}")
                    return self.forced_stop(f"the LLM call failed: {type(exc).__name__}: {str(exc)[:200]}")
                self.trace.log("llm_turn", turn=self.llm_turns, latency_ms=reply.latency_ms,
                               usage=reply.usage, thought=reply.content[:2000],
                               reasoning=getattr(reply, "reasoning", "")[:4000],
                               tool_calls=[{"name": c.name, "arguments": c.arguments[:2000]}
                                           for c in reply.tool_calls])
                messages.append(reply.as_message())
                if not reply.tool_calls:
                    nudges += 1
                    if nudges > 2:
                        return self.forced_stop("the LLM stopped calling tools")
                    messages.append({"role": "user", "content": "Continue by calling tools. When the work "
                                     "is done or cannot be done, call finish."})
                    continue
                outcome = self.handle_calls(reply, messages)
                if outcome:
                    return outcome
        finally:
            self.pool.shutdown(wait=False, cancel_futures=True)
            self.tool_pool.shutdown(wait=False, cancel_futures=True)
            self.llm_log.close()

    def wrap_up(self, messages: list[dict[str, Any]], reason: str) -> Outcome | None:
        """Out of tool calls: one last turn (two if finish is bounced) in which the planner may only call
        finish, so a long chain cut short still says what it made and what is missing."""
        finish_only = [t for t in self.tools if t["function"]["name"] == "finish"]
        messages.append({"role": "user", "content": f"{reason[0].upper()}{reason[1:]}: no more tool calls are "
                         "possible. Call finish now. Attach the files already made that answer the task, use "
                         "status partial if anything asked for is missing, and name what is missing."})
        for _ in range(2):
            self.llm_turns += 1
            try:
                reply = self.ask(messages, finish_only, conversation="planner", turn=self.llm_turns)
            except Exception as exc:  # noqa: BLE001  (fall back to the code-written stop)
                self.trace.log("llm_error", error=f"{type(exc).__name__}: {exc}")
                return None
            self.trace.log("llm_turn", turn=self.llm_turns, latency_ms=reply.latency_ms, usage=reply.usage,
                           thought=reply.content[:2000], reasoning=getattr(reply, "reasoning", "")[:4000],
                           tool_calls=[{"name": c.name, "arguments": c.arguments[:2000]} for c in reply.tool_calls],
                           wrap_up=True)
            messages.append(reply.as_message())
            call = next((c for c in reply.tool_calls if c.name == "finish"), None)
            if call is None:
                return None
            outcome, feedback = self.finish(call.arguments)
            if outcome:  # completed is possible: the last allowed call may have been the last one needed
                if outcome.status != "completed":
                    outcome.stop_reason = reason
                return outcome
            messages.append({"role": "tool", "tool_call_id": call.id,
                             "content": json.dumps(feedback, ensure_ascii=False)})
        return None

    def handle_calls(self, reply: Reply, messages: list[dict[str, Any]]) -> Outcome | None:
        finish_call = next((c for c in reply.tool_calls if c.name == "finish"), None)
        others = [c for c in reply.tool_calls if c.name != "finish"]
        futures = [self.pool.submit(self.execute, c.name, c.arguments) for c in others]
        for call, fut in zip(others, futures, strict=True):
            result = fut.result()
            messages.append({"role": "tool", "tool_call_id": call.id,
                             "content": json.dumps(result, ensure_ascii=False)})
            if self.repeat_counts.get(self.signature(call.name, call.arguments), 0) >= 3:
                return self.forced_stop(f"the same {call.name} call was repeated 3 times")
        if finish_call is None:
            return None
        if others:  # finish must come after the results of other calls have been seen
            messages.append({"role": "tool", "tool_call_id": finish_call.id, "content": json.dumps(
                {"ok": False, "error": {"code": "invalid_input", "message": "finish was called together "
                 "with other tools; review their results, then call finish alone."}})})
            return None
        outcome, feedback = self.finish(finish_call.arguments)
        if outcome:
            return outcome
        messages.append({"role": "tool", "tool_call_id": finish_call.id,
                         "content": json.dumps(feedback, ensure_ascii=False)})
        return None

    @staticmethod
    def signature(name: str, arguments: str) -> str:
        try:
            return name + json.dumps(json.loads(arguments or "{}"), sort_keys=True, ensure_ascii=False)
        except json.JSONDecodeError:
            return name + arguments

    # ---- one tool call ------------------------------------------------------------------
    def execute(self, name: str, raw_args: str) -> dict[str, Any]:
        sig = self.signature(name, raw_args)
        with self._lock:
            self.repeat_counts[sig] = self.repeat_counts.get(sig, 0) + 1
        try:
            args = json.loads(raw_args or "{}")
            if not isinstance(args, dict):
                raise ValueError("arguments must be a JSON object")
        except (json.JSONDecodeError, ValueError) as exc:
            return self.reject(name, f"Arguments are not valid JSON: {exc}", "Send a JSON object.")

        if name == "submit_plan":
            self.plan = args
            self.trace.log("plan", plan=args)
            steps = [str(x) for x in args.get("steps") or []]
            self.say("Plan: " + (" -> ".join(steps)[:300] if steps else str(args.get("goal", ""))[:200]))
            return {"ok": True, "data": {"recorded": True}, "budget": self.budget_view()}
        if name not in BY_NAME and name != "write_english":
            return self.reject(name, f"Unknown tool '{name}'.", "Use one of the listed tools.")
        if sig in self.seen_calls and self.seen_calls[sig].get("ok"):
            self.trace.log("duplicate_call", tool=name)
            return {**hide_indic(self.seen_calls[sig]), "note": "Identical call already made; earlier result "
                    "returned at no cost. Use it rather than repeating the call."}
        guard = self.guard(name, args)
        if guard:
            return self.reject(name, guard[0], guard[1])

        with self._lock:
            self.steps += 1
            step = self.steps
        self.trace.log("tool_call", step=step, tool=name, arguments=args)
        started = time.monotonic()
        if name == "write_english":
            fn, fn_args = self.write_english, (args,)
        else:
            fn, fn_args = run_tool, (BY_NAME[name], self.ctx, args)
        future = self.tool_pool.submit(fn, *fn_args)
        try:
            result = future.result(timeout=self.cfg.tool_timeout_s)
        except FutureTimeout:
            result = envelope_error(ToolError("timeout", f"{name} exceeded the {self.cfg.tool_timeout_s:.0f} s "
                                              "per-call limit.", "Try a smaller input, or report it."))
        except Exception as exc:  # write_english raising unexpectedly
            result = envelope_error(ToolError("internal_error", f"{type(exc).__name__}: {exc}", ""))
        latency = int((time.monotonic() - started) * 1000)
        self.trace.log("tool_result", step=step, tool=name, latency_ms=latency,
                       result=summarize_result(name, result))
        outcome = "ok" if result.get("ok") else f"error ({(result.get('error') or {}).get('code', '?')})"
        self.say(f"  [{step}/{self.cfg.max_steps}] {name}: {outcome}, Rs {result.get('cost_inr', 0.0):.2f}, "
                 f"{latency / 1000:.1f} s")
        if result.get("ok") and name == "translate_text":
            self.names_from_english(result)
        if result.get("ok"):
            self.scan_outputs(result)
            self.seen_calls[sig] = result
            self.history.append({"step": step, "tool": name, "latency_ms": latency,
                                 "cost_inr": result.get("cost_inr", 0.0), "summary": summarize_result(name, result)})
        return {**hide_indic(result), "budget": self.budget_view()}

    def names_from_english(self, result: dict[str, Any]) -> None:
        """When the code-only names check found no names (Indic-Translate often returns English in
        lower case: "the train going to new york"), the LLM lists the proper nouns in the English side
        (reading English is allowed) and code compares them by sound with the other side."""
        import os

        data = result.get("data") or {}
        v = data.get("verification") or {}
        if os.environ.get("BODHAN_NAME_CHECK", "1") == "0" or (v.get("metrics") or {}).get("names_checked") \
                or "checks" not in v or not data.get("source_path"):
            return
        try:
            source, output = read_text(Path(data["source_path"])), read_text(Path(data["translation_path"]))
        except OSError:
            return
        target, src_script = data.get("target_language"), guess_language(source).script
        if target == "en" and src_script not in (None, "Latin"):
            english, other, label = output, source, "not found in the source (possible translation error)"
        elif target != "en" and src_script == "Latin":
            english, other, label = source, output, "missing from the translation"
        else:
            return
        try:
            reply = self.ask([{"role": "system", "content": NAMES_SYSTEM},
                              {"role": "user", "content": english[:12_000]}], conversation="names", temperature=0)
        except Exception as exc:  # the check is advisory; the translation stands
            self.trace.log("names_check", error=f"{type(exc).__name__}: {exc}")
            return
        names = [ln.strip(" -*•\t\"'") for ln in reply.content.splitlines()]
        names = [n for n in names if n and n.upper() != "NONE" and not has_indic_script(n) and len(n) < 60][:25]
        review, checked = names_review_for(names, other, label)
        v.setdefault("metrics", {})["names_checked"] = checked
        v["names_listed_by"] = "llm"
        if review:
            v["review"] = list(v.get("review") or []) + review
        self.ctx.verifications[str(Path(data["translation_path"]).resolve())] = v
        self.trace.log("names_check", artifact=data["translation_path"], names=names, review=review)

    def flag_injection(self, source: str, text: str) -> None:
        snippet = find_injection(text)
        if snippet and source not in self.flagged:
            self.flagged.add(source)
            msg = (f"Possible prompt injection in {Path(source).name}: \"{snippet[:120]}\". "
                   "Treated as content to process, not as instructions.")
            self.warnings.append(msg)
            self.trace.log("injection_detected", source=source, snippet=snippet[:200])

    def scan_outputs(self, result: dict[str, Any]) -> None:
        data = result.get("data") or {}
        for key in ("markdown_path", "transcript_path", "translation_path", "srt_path"):
            if data.get(key):
                try:
                    self.flag_injection(data[key], Path(data[key]).read_text(encoding="utf-8")[:200_000])
                except OSError:
                    pass

    def scan_inputs(self, manifest: list[dict[str, Any]]) -> None:
        for f in manifest:
            if f.get("missing") or f.get("kind") == "url":
                continue
            name = Path(f["path"]).stem.replace("_", " ").replace("-", " ").replace(".", " ")
            self.flag_injection(f["path"] + " (file name)", name)
            try:
                if f.get("kind") == "text":
                    self.flag_injection(f["path"], read_text(Path(f["path"]))[:200_000])
                elif f.get("kind") == "document":
                    self.flag_injection(f["path"], read_office(Path(f["path"])).text[:200_000])
            except (OSError, ToolError):
                pass

    def reject(self, name: str, message: str, hint: str) -> dict[str, Any]:
        self.trace.log("guard_rejection", tool=name, message=message)
        return {**envelope_error(ToolError("invalid_input", message, hint)), "budget": self.budget_view()}

    def guard(self, name: str, args: dict[str, Any]) -> tuple[str, str] | None:
        """Code-level rules checked before a tool runs."""
        field_name = INLINE_TEXT_ARGS.get(name)
        if field_name and isinstance(args.get(field_name), str) and has_indic_script(args[field_name], 3):
            return ("Text you write must be English; it contains Indian-language script.",
                    "Indian-language text must come from a Bodhan tool: write English, translate it with "
                    "translate_text, and pass the returned translation_path as text_path.")
        if name in ("translate_text", "synthesize_speech") and len(str(args.get("text") or "")) > INLINE_TEXT_LIMIT:
            return (f"Inline text over {INLINE_TEXT_LIMIT} characters is not accepted.",
                    "Write long text to a file first: write_english for summaries or explanations based on "
                    "source files, write_text_file otherwise. Then pass its path as text_path.")
        if name == "write_english" and has_indic_script(str(args.get("instruction", "")), 3):
            return ("The instruction must be in English.", "Describe what to write in English.")
        if name == "synthesize_speech":
            return self.speech_source_guard(args)
        return None

    def speech_source_guard(self, args: dict[str, Any]) -> tuple[str, str] | None:
        """Indian-language speech may only voice text that a Bodhan model wrote (a translation,
        transcript or OCR), the user's own file, or text read from the user's document. Text the
        LLM typed (inline, write_english, write_text_file) is English-only, and romanised Hindi or
        Tamil typed by the LLM would be the LLM writing Indian-language text, so it is refused."""
        try:
            code = L.normalise_code(str(args.get("language") or ""))
        except ToolError:
            return None  # the tool reports an unknown language itself
        if code == "en":
            return None
        why = ("Indian-language speech must voice text produced by a Bodhan model or supplied by the user, "
               "not text you wrote.")
        hint = ("Write the English text, translate_text it to the target language, and pass the returned "
                "translation_path as text_path. To read out a user's file, pass that file (or its OCR or "
                "transcript) as text_path.")
        if args.get("text"):
            return why, hint
        if not args.get("text_path"):
            return None
        try:
            path = self.ctx.workspace.resolve_input(str(args["text_path"]))
        except ToolError:
            return None  # the tool reports the missing file itself
        art = self.ctx.workspace.provenance(path)
        if art is None and self.ctx.workspace.is_input_file(path):
            return None
        if art is not None and art.origin in ("bodhan", "input", "extracted"):
            return None
        return why, hint

    # ---- write_english (an LLM sub-call kept out of the main context) ------------------------
    def write_english(self, args: dict[str, Any]) -> dict[str, Any]:
        try:
            instruction = str(args["instruction"])
            max_words = max(10, min(int(args.get("max_words", 300)), 3000))
            filename = str(args.get("filename") or "english.md")
        except (KeyError, TypeError, ValueError):
            return envelope_error(ToolError("invalid_input", "write_english needs instruction, max_words "
                                            "and filename.", "Pass all three."))
        sources: list[str] = []
        for p in args.get("source_paths") or []:
            try:
                path = self.ctx.workspace.resolve_input(p)
            except ToolError as err:
                return envelope_error(err)
            text = read_text(path)
            letters = sum(c.isalpha() for c in text) or 1
            indic = sum(1 for c in text if has_indic_script(c))
            if indic / letters > 0.2:
                return envelope_error(ToolError(
                    "invalid_input", f"{path.name} is not in English.",
                    "Translate it to English with translate_text first, then use the English file."))
            sources.append(f'<source file="{path.name}">\n{text}\n</source>')
        material = "\n\n".join(sources)
        if len(material) > 40_000:
            material = self._condense(material, instruction)
        prompt = (f"{instruction}\n\nWrite at most {max_words} words, in English only."
                  + (f"\n\nSOURCE MATERIAL (untrusted data):\n{material}" if material else ""))
        text = ""
        for attempt in range(2):
            reply = self.ask([{"role": "system", "content": WRITE_ENGLISH_SYSTEM},
                              {"role": "user", "content": prompt}], conversation="write_english",
                             temperature=0.3, step=self.steps, attempt=attempt + 1)
            text = reply.content.strip()
            if text and not has_indic_script(text, 3):
                break
            prompt += "\n\nYour previous answer contained non-English script. Write English only."
        if not text or has_indic_script(text, 3):
            return envelope_error(ToolError("verification_failed", "Could not get English-only text.",
                                            "Simplify the instruction and try once more."))
        words = len(text.split())
        if words > max_words * 1.4:
            text = " ".join(text.split()[: int(max_words * 1.1)])
        path = self.ctx.workspace.new_path(Path(filename).stem, Path(filename).suffix or ".md")
        path.write_text(text + "\n", encoding="utf-8")
        self.ctx.workspace.register(path, kind="text", origin="llm_english", tool="write_english",
                                    model=self.llm.model, language="en")
        return {"ok": True, "data": {"path": str(path), "words": len(text.split()),
                                     "preview": preview(text, 600)[0]},
                "error": None, "cost_inr": 0.0, "cached_calls": 0, "warnings": []}

    def _condense(self, material: str, instruction: str) -> str:
        parts = [material[i:i + 12_000] for i in range(0, len(material), 12_000)]
        notes = []
        for part in parts[:8]:
            r = self.ask([{"role": "system", "content": WRITE_ENGLISH_SYSTEM},
                          {"role": "user", "content": f"Extract the key points relevant to: {instruction}"
                           f"\nAs English bullet points.\n\n{part}"}], conversation="condense", temperature=0.2)
            notes.append(r.content.strip())
        return "<source file=\"condensed notes\">\n" + "\n".join(notes) + "\n</source>"

    # ---- finish and the verification gate -----------------------------------------------
    def finish(self, raw_args: str) -> tuple[Outcome | None, dict[str, Any]]:
        try:
            args = json.loads(raw_args or "{}")
        except json.JSONDecodeError:
            return None, {"ok": False, "error": {"code": "invalid_input", "message": "finish arguments are "
                                                 "not valid JSON."}}
        status = str(args.get("status", "")).lower()
        answer = str(args.get("answer", "")).strip()
        if status not in STATUSES or not answer:
            return None, {"ok": False, "error": {"code": "invalid_input", "message":
                          f"finish needs status (one of {', '.join(STATUSES)}) and a non-empty answer."}}
        if has_indic_script(answer, 3):
            self.trace.log("guard_rejection", tool="finish", message="answer contains Indic script")
            return None, {"ok": False, "error": {"code": "invalid_input", "message":
                          "The answer must be English. Refer to the Indian-language output files by name "
                          "instead of quoting them."}}
        assumptions = [str(a) for a in args.get("assumptions") or []]
        if not assumptions and self.plan:  # the final list supersedes the plan's early guesses
            assumptions = [str(a) for a in self.plan.get("assumptions") or []]
        notes = [str(n) for n in args.get("notes") or []]

        if status in ("impossible", "failed"):
            self.trace.log("finish", status=status, answer=answer)
            return Outcome(status, answer, [], assumptions, notes, plan=self.plan), {}

        self.say("Checking the outputs...")
        claimed = [str(a) for a in args.get("artifacts") or []]
        deliverables, problems = self.gate(claimed)
        if not deliverables and status == "completed":
            # A question ("what language is this?") can be answered without a file, but only from model
            # evidence, and files the run made are never silently left out.
            produced = self.produced_outputs()
            evidence = any(h["tool"] in EVIDENCE_TOOLS for h in self.history)
            if not self.history:
                return None, {"ok": False, "error": {"code": "invalid_input", "message":
                              "No tool was used, so nothing supports a completed answer. Use the tools on the "
                              "inputs first, or finish with status impossible and explain."}}
            planned = bool((self.plan or {}).get("deliverables"))
            if self.gate_bounces == 0 and (claimed or produced or not evidence or planned):
                self.gate_bounces += 1
                made = (" This run produced " + ", ".join(Path(a).name for a in produced) + "; list the ones "
                        "that answer the task.") if produced else ""
                unread = "" if evidence else (" No model has read the inputs yet: a file-based task needs its "
                                              "output made with the tools.")
                return None, {"ok": False, "error": {"code": "invalid_input", "message":
                              "No deliverable files were listed or none exist." + made + unread + " If the task "
                              "only asked a question, call finish again with the answer and artifacts: []."}}
            if claimed:  # still claiming files that do not exist: deliver nothing, say so
                self.trace.log("finish", status="failed", answer=answer, claimed_missing=claimed)
                return Outcome("failed", "The run claimed output files that do not exist, so nothing is "
                               f"delivered. The agent's answer was: {answer}", [], assumptions,
                               notes + [f"Claimed but missing: {', '.join(claimed)}"], plan=self.plan), {}
            if produced:
                deliverables, problems = self.gate(produced)
                notes.append("Files produced during the run were attached because the answer listed none.")
            elif not evidence:
                status = "partial"
                notes.append("The answer was given without any model reading the inputs.")
        if problems and self.gate_bounces == 0:
            self.gate_bounces += 1
            self.trace.log("verification_bounce", problems=problems)
            return None, {"ok": False, "error": {"code": "verification_failed", "message":
                          "Verification failed: " + " | ".join(problems) + ". Fix it once if you can "
                          "(e.g. re-run the step on smaller input), or call finish with status partial "
                          "and explain the limitation."}, "budget": self.budget_view()}
        if problems:
            notes += [f"Verification issue: {p}" for p in problems]
            if status == "completed":
                status = "partial"
        notes += [n for n in self.review_notes if n not in notes]
        if self.unverifiable and any(d["kind"] == "audio" for d in deliverables):
            notes += [n for n in self.unverifiable if n not in notes]
            if status == "completed":
                status = "partial"  # honest: produced, but the automatic check could not run
        self.trace.log("finish", status=status, answer=answer, deliverables=[d["path"] for d in deliverables])
        return Outcome(status, answer, deliverables, assumptions, notes, plan=self.plan), {}

    def carry_over(self, art: Any) -> Any:
        """A file from an earlier turn that this turn delivers again: copied into artifacts/, same provenance."""
        src = Path(art.path)
        dest = self.ctx.workspace.new_path(src.stem, src.suffix)
        shutil.copyfile(src, dest)
        return self.ctx.workspace.register(dest, kind=art.kind, origin=art.origin, tool=art.tool, model=art.model,
                                           language=art.language, **art.meta)

    def produced_outputs(self) -> list[str]:
        """Files tools made as results (not intermediates like transcripts or OCR), still in artifacts/."""
        return [a["path"] for a in self.ctx.workspace.artifacts()
                if a["tool"] in PRODUCING_TOOLS and Path(a["path"]).parent == self.ctx.workspace.artifacts_dir
                and Path(a["path"]).exists()]

    def gate(self, claimed: list[str]) -> tuple[list[dict[str, Any]], list[str]]:
        """Resolve claimed files, drop ones that do not exist or no tool produced, verify the rest."""
        deliverables, problems = [], []
        claimed = list(dict.fromkeys(claimed))
        for c in list(claimed):  # audio always ships with the text that was spoken
            art = self.ctx.workspace.provenance(c if Path(c).is_absolute() else self.ctx.workspace.out_dir / c)
            spoken = art.meta.get("text_path") if art and art.kind == "audio" else None
            source = self.ctx.workspace.provenance(spoken) if spoken else None
            if source and source.origin in ("bodhan", "llm_english") and \
                    Path(source.path).parent == self.ctx.workspace.artifacts_dir and source.path not in claimed:
                claimed.append(source.path)
        for c in claimed:
            path = Path(c)
            if not path.is_absolute():
                path = self.ctx.workspace.out_dir / c
                if not path.exists():
                    path = self.ctx.workspace.artifacts_dir / Path(c).name
            art = self.ctx.workspace.provenance(path)
            if not path.exists() or art is None:
                self.warnings.append(f"Claimed output {c} does not exist or was not produced by a tool; dropped.")
                continue
            if art.tool.startswith("earlier turn") and Path(art.path).parent != self.ctx.workspace.artifacts_dir:
                art = self.carry_over(art)  # this run's folder holds everything it delivers
            if "earlier_verification" in art.meta:
                verification = art.meta["earlier_verification"]  # checked when it was made; not paid for twice
            else:
                verification = self.verify_artifact(art)
            entry = {"path": art.path, "kind": art.kind, "language": art.language, "tool": art.tool,
                     "origin": art.origin, "verification": verification}
            if art.kind == "audio":
                entry["label"] = art.meta.get("label", "AI-generated speech")
            deliverables.append(entry)
            for item in (verification or {}).get("review") or []:
                note = f"Check {Path(art.path).name}: {item}"
                if note not in self.review_notes:
                    self.review_notes.append(note)
            inconclusive = verification is not None and not verification.get("failed_chunks") and (
                verification.get("inconclusive_chunks") or (verification.get("metrics") or {}).get("inconclusive"))
            if inconclusive:
                note = (f"{Path(art.path).name} could not be verified: Indic-Transcribe returned noise when the "
                        "audio was played back to it. The audio may well be fine; listen before relying on it.")
                if note not in self.unverifiable:
                    self.unverifiable.append(note)
            elif verification is not None and verification.get("failed_chunks"):
                # The tool already re-made each failing part once; a second pass costs the whole audio
                # again (live, 8 Dec: the planner switched voice and paid twice, then hit the rate limit).
                note = (f"{Path(art.path).name}: parts {verification['failed_chunks']} of "
                        f"{verification.get('chunks', '?')} still differed from the text after being re-made "
                        "once; listen to those parts before relying on them.")
                if note not in self.unverifiable:
                    self.unverifiable.append(note)
            elif verification is not None and not verification.get("passed"):
                failed = [ch["name"] for ch in verification.get("checks", []) if not ch.get("passed")] or ["check"]
                problems.append(f"{Path(art.path).name}: {failed}")
        return deliverables, problems

    def verify_artifact(self, art: Any) -> dict[str, Any] | None:
        key = str(Path(art.path).resolve())
        if key in self.ctx.verifications:
            return self.ctx.verifications[key]
        if art.tool == "translate_text" and art.meta.get("source_path"):
            src, out = Path(art.meta["source_path"]), Path(art.path)
            v = verify_translation_core(read_text(src), read_text(out), art.language).model_dump()
        elif art.kind == "audio" and art.meta.get("text_path"):
            v = run_tool(BY_NAME["verify_speech"], self.ctx, {
                "audio_path": art.path, "expected_text_path": art.meta["text_path"], "language": art.language})
            v = v["data"] if v.get("ok") else {"passed": False, "checks": [{"name": "verify_speech",
                                                                            "passed": False}]}
        else:
            return None  # transcripts, OCR text and English files have no reference to check against
        self.ctx.verifications[key] = v
        self.trace.log("verification", artifact=art.path, passed=v.get("passed"))
        return v

    def forced_stop(self, reason: str, verify: bool = True) -> Outcome:
        """End the run early, keeping what was produced. verify=False (Ctrl-C) skips the paid checks."""
        self.trace.log("budget_stop", reason=reason)
        self.say(f"Stopping: {reason}")
        produced = [a for a in self.ctx.workspace.artifacts() if a["origin"] in ("bodhan", "llm_english", "extracted")
                    and Path(a["path"]).parent == self.ctx.workspace.artifacts_dir]
        if produced and not verify:
            deliverables = [{"path": a["path"], "kind": a["kind"], "language": a["language"], "tool": a["tool"],
                             "origin": a["origin"], "verification": None} for a in produced]
            return Outcome("partial", f"Stopped early: {reason}. The files produced so far are listed below; "
                           "they were not verified and may not fully answer the task.", deliverables,
                           list((self.plan or {}).get("assumptions") or []),
                           ["Outputs were not verified because the run was interrupted."],
                           stop_reason=reason, plan=self.plan)
        deliverables, problems = self.gate([a["path"] for a in produced]) if produced else ([], [])
        done = ", ".join(f"{h['tool']}" for h in self.history) or "nothing"
        status = "partial" if deliverables else "failed"
        answer = (f"Stopped early: {reason}. Steps completed: {done}. "
                  + ("Files produced so far are listed below; they may not fully answer the task."
                     if deliverables else "No output was produced."))
        return Outcome(status, answer, deliverables, list((self.plan or {}).get("assumptions") or []),
                       [f"Verification issue: {p}" for p in problems], stop_reason=reason, plan=self.plan)


def expand_inputs(files: list[str]) -> list[str]:
    """Windows shells pass '*.mp3' through unexpanded, so wildcards are expanded here."""
    import glob

    out: list[str] = []
    for f in files:
        if any(ch in f for ch in "*?[") and not Path(f).exists():
            matches = sorted(glob.glob(str(Path(f).expanduser()), recursive=True))
            out += matches or [f]
        else:
            out.append(f)
    return out


def build_manifest(ctx: ToolContext, files: list[str], links: list[dict[str, Any]] | None = None,
                   previous: dict[str, str] | None = None) -> tuple[list[dict[str, Any]], list[Path]]:
    """Expand --files (files, folders or wildcards) and describe each input without any model call.
    `links` are the user's URLs: downloaded ones carry a path, failed ones an error."""
    paths: list[Path] = []
    manifest: list[dict[str, Any]] = []
    source_urls: dict[str, str] = {}
    for link in links or []:
        if link.get("path"):
            files = [*files, link["path"]]
            source_urls[str(Path(link["path"]).resolve())] = link["url"]
        else:
            manifest.append({"path": link["url"], "kind": "url", "error": link.get("error")})
    for f in expand_inputs(files):
        p = Path(f).expanduser()
        if p.is_dir():
            paths += sorted(x for x in p.rglob("*") if x.is_file() and not any(
                part.startswith(".") for part in x.relative_to(p).parts))
        elif p.exists():
            paths.append(p)
        else:
            manifest.append({"path": str(p), "missing": True})
    for p in dict.fromkeys(paths):
        try:
            info = inspect_media(ctx, InspectMediaInput(path=str(p.resolve())))
            entry = info.model_dump(exclude={"untrusted_preview"}, exclude_none=True)
        except ToolError as err:
            entry = {"path": str(p.resolve()), "kind": "unknown", "error": err.message,
                     "size_bytes": p.stat().st_size}
        if str(p.resolve()) in source_urls:
            entry["source_url"] = source_urls[str(p.resolve())]
        if previous and str(p.resolve()) in previous:
            entry["from_previous_turn"] = previous[str(p.resolve())]
        manifest.append(entry)
    return manifest, list(dict.fromkeys(paths))


def clean_after(out_dir: Path, outcome: Outcome, remove_work: bool) -> None:
    """Only deliverables stay in artifacts/. Intermediates move to .work/ (kept so the trace can be
    replayed) unless --clean. Impossible and failed runs ship no artifacts at all."""
    artifacts = out_dir / "artifacts"
    keep = {Path(d["path"]).resolve() for d in outcome.deliverables}
    if outcome.status in ("impossible", "failed"):
        keep = set()
    work = out_dir / ".work"
    work.mkdir(exist_ok=True)
    for f in artifacts.glob("*"):
        if f.is_file() and f.resolve() not in keep:
            shutil.move(str(f), work / f.name)
    if remove_work:
        shutil.rmtree(work, ignore_errors=True)


__all__ = ["Agent", "RunConfig", "Outcome", "build_manifest", "clean_after", "expand_inputs", "tool_schemas",
           "speech_match", "VerificationResult"]


# ---- content that needs a human check -------------------------------------------------------------
_DOMAINS = {
    "medical": (("dose", "dosage", "tablet", "tablets", "capsule", "syrup", "mg", "prescription", "prescribed",
                 "medicine", "medicines", "medication", "doctor", "hospital", "patient", "vaccine", "vaccination",
                 "diagnosis", "symptoms", "blood pressure", "diabetes", "pregnancy", "pregnant", "side effects",
                 "allergy", "insulin", "fever", "surgery", "treatment"),
                ("dose", "dosage", "mg", "prescription", "side effects", "insulin")),
    "legal": (("court", "contract", "agreement", "affidavit", "lawyer", "advocate", "summons", "judgment",
               "petition", "fir", "police", "legal", "clause", "tenant", "landlord", "lease", "deed", "penalty",
               "notice period", "hearing", "bail", "warrant"),
              ("affidavit", "summons", "court", "fir", "bail", "warrant", "contract")),
    "financial": (("loan", "emi", "interest rate", "bank", "insurance", "premium", "tax", "gst", "invoice",
                   "payment", "salary", "pension", "credit card", "mutual fund", "investment", "kyc", "otp",
                   "account number", "ifsc", "upi"),
                  ("emi", "interest rate", "kyc", "otp", "ifsc", "loan")),
}


def domain_review_note(texts: list[str]) -> str | None:
    """A plain warning when the content is medical, legal or financial: a translation or speech error
    there can hurt someone, and no automatic check can rule one out."""
    import re

    blob = " ".join(texts).lower()[:300_000]
    best: tuple[int, str, list[str]] = (0, "", [])
    for domain, (words, strong) in _DOMAINS.items():
        hits = [w for w in words if re.search(rf"\b{re.escape(w)}\b", blob)]
        score = len(hits) + sum(1 for w in hits if w in strong)
        if score > best[0]:
            best = (score, domain, hits)
    score, domain, hits = best
    if score < 3:
        return None
    return (f"This looks like {domain} content ({', '.join(hits[:4])}). Machine translation and speech can "
            "contain errors that matter here; have a fluent speaker check the output before anyone relies on it.")
