"""python -m bodhan_agent --task "..." --files inputs/ --out ./out [--max-steps 30] [--max-cost-inr 20]

Run with no arguments in a terminal to be asked for the task and files interactively.
Exit codes: 0 completed, 2 partial, 3 impossible, 1 failed or crashed. The four outputs (result.md,
artifacts/, trace.jsonl, report.json) are written in every case, including a crash or Ctrl-C.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import shlex
import sys
import time
import traceback
from pathlib import Path

from bodhan_agent.agent import Agent, Outcome, RunConfig, build_manifest, clean_after, domain_review_note, expand_inputs
from bodhan_agent.fetch import fetch_url, find_urls, is_url
from bodhan_agent.llm import LLM, LLMConfigError
from bodhan_agent.report import write_reports
from bodhan_agent.trace import JsonlFile, Trace
from bodhan_mcp.api.client import BodhanClient
from bodhan_mcp.api.ledger import CostLedger
from bodhan_mcp.config import Settings
from bodhan_mcp.errors import ToolError
from bodhan_mcp.formats.documents import read_office
from bodhan_mcp.formats.media import kind_of
from bodhan_mcp.lang.languages import NAMES, TRANSLATE
from bodhan_mcp.lang.script import has_indic_script
from bodhan_mcp.tools.context import ToolContext
from bodhan_mcp.tools.files import read_text
from bodhan_mcp.tools.translate import translate_markdown
from bodhan_mcp.workspace import Workspace

EXIT = {"completed": 0, "partial": 2, "impossible": 3, "failed": 1}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="python -m bodhan_agent", description=__doc__.splitlines()[0])
    ap.add_argument("--task", help="The task in plain language (any language). Asked for if omitted.")
    ap.add_argument("--files", nargs="*", default=None,
                    help="Input files, folders, wildcards (*.mp3) or http(s) links.")
    ap.add_argument("--out", default=None, help="Output folder for this run (default ./out, or "
                    "./out/<time> in interactive mode).")
    ap.add_argument("--max-steps", type=int, default=30, help="Maximum tool calls.")
    ap.add_argument("--max-cost-inr", type=float, default=20.0, help="Maximum rupees on Bodhan calls.")
    ap.add_argument("--max-minutes", type=float, default=20.0, help="Wall-clock limit for the run.")
    ap.add_argument("--max-llm-tokens", type=int, default=1_500_000, help="Limit on LLM tokens (0: none).")
    ap.add_argument("--tool-timeout", type=float, default=300.0, help="Per-tool-call timeout (s).")
    ap.add_argument("--request-timeout", type=float, default=90.0, help="Per-Bodhan-request timeout (s).")
    ap.add_argument("--no-fetch", action="store_true", help="Do not download links in the task.")
    ap.add_argument("--continue", dest="previous", metavar="PREVIOUS_OUT",
                    help="Continue a conversation: the output folder of the previous run. Its task, answer and "
                         "files are carried into this run, so a follow-up such as 'now read it aloud' works.")
    ap.add_argument("--clean", action="store_true", help="Delete intermediate files after the run.")
    ap.add_argument("-q", "--quiet", action="store_true", help="No progress lines on stderr.")
    ap.add_argument("-v", "--verbose", action="store_true", help="Debug logging on stderr.")
    return ap.parse_args(argv)


def ask_interactively(args: argparse.Namespace) -> None:
    if not sys.stdin.isatty():
        raise SystemExit("--task is required when not running in a terminal.")
    print("Bodhan task agent. Describe the task in any language; files and links are optional.")
    while not args.task:
        args.task = input("What should I do? > ").strip()
    if args.files is None:
        raw = input("Files, folders or links (space-separated, quote paths with spaces; blank for none) > ")
        args.files = [f.strip("\"'") for f in shlex.split(raw, posix=False)] if raw.strip() else []
    if args.out is None:
        args.out = str(Path("out") / time.strftime("%Y%m%d_%H%M%S"))


MAX_TURNS = 3  # earlier turns carried into a follow-up


def load_previous(folder: str) -> dict:
    """The conversation so far: earlier turns (task, answer, files) from a previous run's report."""
    prev = Path(folder).expanduser().resolve()
    report_file = prev / "report.json"
    if not report_file.exists():
        raise SystemExit(f"--continue: {prev} has no report.json (pass the output folder of a finished run).")
    r = json.loads(report_file.read_text(encoding="utf-8"))
    files = []
    for d in r.get("deliverables", []):
        f = Path(d["path"]) if Path(d["path"]).is_absolute() else prev / d["path"]
        if f.exists():
            files.append({"path": str(f.resolve()), "origin": d.get("origin") or "input", "kind": d.get("kind", ""),
                          "language": d.get("language") or "", "tool": d.get("tool") or "",
                          "verification": d.get("verification")})
    turn = {"task": r.get("task", ""), "task_for_planner": r.get("task_for_planner") or r.get("task", ""),
            "answer": r.get("answer", ""), "status": r.get("status", ""), "task_language": r.get("task_language"),
            "files": [f["path"] for f in files], "file_records": files}
    turns = [*(r.get("conversation") or []), turn][-MAX_TURNS:]
    language = next((t.get("task_language") for t in reversed(turns) if t.get("task_language")), None)
    return {"turns": turns, "language": language,
            "files": [f for t in turns for f in t.get("file_records") or [] if Path(f["path"]).exists()]}


def download_links(task: str, files: list[str], out: Path, trace: Trace, quiet: bool) -> list[dict]:
    urls = list(dict.fromkeys(find_urls(task) + [f for f in files if is_url(f)]))
    links = []
    dest = out / "downloads"
    if urls:
        dest.mkdir(parents=True, exist_ok=True)
    allow_private = os.environ.get("BODHAN_ALLOW_PRIVATE_URLS", "") == "1"
    for url in urls:
        if not quiet:
            print(f"Downloading {url} ...", file=sys.stderr, flush=True)
        got = fetch_url(url, dest, allow_private=allow_private)
        trace.log("url_fetch", url=url, path=str(got.path) if got.path else None, bytes=got.bytes,
                  error=got.error, note=got.note or None)
        links.append({"url": url, "path": str(got.path) if got.path else None, "error": got.error})
    return links


def translate_answer(ctx: ToolContext, agent: Agent | None, outcome: Outcome, trace: Trace) -> None:
    """Users who wrote in an Indian language also get the answer in it, translated by Indic-Translate."""
    lang = agent.task_language if agent else None
    if not lang or lang not in TRANSLATE or not outcome.answer:
        return
    try:
        text = translate_markdown(ctx, outcome.answer, lang, "native")[0].strip()
    except ToolError as err:
        trace.log("answer_translation", language=lang, error=err.message)
        return
    if text and has_indic_script(text, 3):
        outcome.answer_local, outcome.answer_language = text, lang
        trace.log("answer_translation", language=lang, chars=len(text))


def review_texts(ctx: ToolContext, agent: Agent | None, outcome: Outcome) -> list[str]:
    """English text to judge whether the content is medical, legal or financial: the task, the answer,
    English input files and documents, and every English file the run produced or translated from."""
    texts = [agent.task_for_planner if agent else "", outcome.answer]
    paths = [Path(a["path"]) for a in ctx.workspace.artifacts()
             if a["language"] == "en" and a["kind"] in ("text", "markdown", "subtitles")]
    paths += [Path(a["meta"]["source_path"]) for a in ctx.workspace.artifacts() if a["meta"].get("source_path")]
    for f in (agent.manifest if agent else []):
        if f.get("kind") in ("text", "document") and f.get("language_guess") in ("en", None) and not f.get("error"):
            paths.append(Path(f["path"]))
    for path in dict.fromkeys(paths):
        try:
            if path.suffix.lower() in (".docx", ".pptx"):
                texts.append(read_office(path).text[:100_000])
            elif kind_of(path) == "text":
                texts.append(read_text(path)[:100_000])
        except (OSError, ToolError):
            pass
    return texts


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    interactive = not args.task
    if interactive:
        ask_interactively(args)
    code = run(args)
    while interactive:  # a conversation: each follow-up continues from the run before it
        try:
            follow = input("\nFollow-up (blank to stop) > ").strip()
        except EOFError:
            break
        if not follow:
            break
        raw = input("More files or links (blank for none) > ")
        args.task, args.previous = follow, args.out
        args.files = [f.strip("\"'") for f in shlex.split(raw, posix=False)] if raw.strip() else []
        args.out = str(Path("out") / time.strftime("%Y%m%d_%H%M%S"))
        if Path(args.out).exists():
            args.out += f"_{int(time.monotonic() * 1000) % 1000:03d}"
        code = run(args)
    return code


def run(args: argparse.Namespace) -> int:
    args.files = expand_inputs(args.files or [])
    args.out = args.out or "./out"
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, stream=sys.stderr,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    trace = Trace(out / "trace.jsonl")
    trace.log("run_start", task=args.task, files=args.files, max_steps=args.max_steps,
              max_cost_inr=args.max_cost_inr)

    links = [] if args.no_fetch else download_links(args.task, args.files, out, trace, args.quiet)
    local_files = [f for f in args.files if not is_url(f)]
    previous = load_previous(args.previous) if args.previous else {"turns": [], "files": [], "language": None}
    earlier = {f["path"]: f"{f['kind']}, {f['language'] or 'no language'}" for f in previous["files"]}
    local_files += [f for f in earlier if f not in local_files]
    if previous["turns"]:
        trace.log("conversation", earlier_turns=len(previous["turns"]), files=list(earlier))
    settings = Settings.from_env()
    settings.timeout_s = args.request_timeout
    ledger = CostLedger(max_inr=args.max_cost_inr)
    client = BodhanClient(settings, ledger=ledger)
    bodhan_log = JsonlFile(out / "bodhan_calls.jsonl")   # what went into and came out of every Bodhan call
    client.listeners.append(bodhan_log.write)
    client.listeners.append(lambda rec: trace.log("model_call", **{k: v for k, v in rec.items()
                                                                   if k not in ("input", "output")}))
    roots = {Path(f).expanduser().resolve() if Path(f).is_dir() else Path(f).expanduser().resolve().parent
             for f in local_files if Path(f).expanduser().exists()}
    ctx = ToolContext(settings=settings, client=client, workspace=Workspace(out, sorted(roots) or [Path.cwd()]))
    for link in links:
        if link["path"]:
            ctx.workspace.register(Path(link["path"]), kind=kind_of(Path(link["path"])), origin="input",
                                   tool="download", source_url=link["url"])
    for f in previous["files"]:  # earlier outputs keep their provenance (the speech guard relies on it)
        ctx.workspace.register(Path(f["path"]), kind=f["kind"] or kind_of(Path(f["path"])), origin=f["origin"],
                               tool=f"earlier turn: {f['tool']}", language=f["language"],
                               earlier_verification=f.get("verification"))
    cfg = RunConfig(task=args.task, files=local_files, out_dir=out, max_steps=args.max_steps,
                    max_cost_inr=args.max_cost_inr, max_minutes=args.max_minutes,
                    tool_timeout_s=args.tool_timeout, clean=args.clean, max_llm_tokens=args.max_llm_tokens,
                    progress=not args.quiet, history=[{k: v for k, v in t.items() if k != "file_records"}
                                                      for t in previous["turns"]],
                    inherited_language=previous["language"])
    agent: Agent | None = None
    llm_info: dict = {}
    warnings: list[str] = []
    try:
        manifest, _ = build_manifest(ctx, local_files, links, earlier)
        trace.log("preflight", manifest=manifest)
        llm = LLM.from_env()
        llm_info = {"model": llm.model}
        agent = Agent(cfg, llm, ctx, trace)
        outcome = agent.run(manifest)
    except LLMConfigError as exc:
        outcome = Outcome("failed", f"The agent could not start: {exc}", stop_reason="configuration")
    except KeyboardInterrupt:
        trace.log("interrupted")
        outcome = (agent.forced_stop("stopped by the user (Ctrl-C)", verify=False) if agent else
                   Outcome("failed", "Stopped by the user before the run began.", stop_reason="interrupted"))
    except Exception as exc:  # last line of defence: still write every output
        trace.log("crash", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc()[-4000:])
        outcome = Outcome("failed", f"The run stopped on an internal error ({type(exc).__name__}: {exc}). "
                          "No results are claimed.", stop_reason="crash")
    if agent:
        warnings = agent.warnings
        llm_info.update(agent.llm.usage)
        llm_info["model"] = agent.llm.model
        llm_info["api"] = getattr(agent.llm, "wire_format", "chat")
        if getattr(agent.llm, "fallback_used", None):
            warnings = [*warnings, f"LLM fallback: {agent.llm.fallback_used}"]
    try:
        translate_answer(ctx, agent, outcome, trace)
        note = domain_review_note(review_texts(ctx, agent, outcome)) if outcome.deliverables else None
        if note:
            outcome.notes.append(note)
    except KeyboardInterrupt:
        pass
    clean_after(out, outcome, cfg.clean)
    cost = {**ledger.summary(), "cache_hits": client.cache.hits,
            "avoided_inr": round(client.cache.avoided_inr, 4)}
    elapsed = time.monotonic() - started
    report = write_reports(out, args.task, outcome, agent, cost, llm_info, elapsed, args.max_steps,
                           args.max_cost_inr, warnings, conversation=previous["turns"])
    trace.log("run_end", status=outcome.status, cost_inr=cost["total_inr"], time_s=round(elapsed, 2))
    trace.close()
    bodhan_log.close()
    client.close()
    print(f"[{report['status']}] {outcome.answer}")
    if outcome.answer_local:
        print(f"(The answer in {NAMES.get(outcome.answer_language or '', outcome.answer_language)} is in result.md.)")
    for d in report["deliverables"]:
        print(f"  - {d['path']} ({d['kind']}{', ' + d['language'] if d.get('language') else ''})")
    print(f"Outputs: {out}  (result.md, report.json, trace.jsonl, artifacts/)  Cost Rs {cost['total_inr']:.2f}")
    return EXIT[outcome.status]


if __name__ == "__main__":
    sys.exit(main())
