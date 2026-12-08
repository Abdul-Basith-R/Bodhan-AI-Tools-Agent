"""Look through an eval run in your browser, step by step, and record your own verdict on each run.

    python evals/review.py                                  # the newest folder in eval_runs/
    python evals/review.py eval_runs/20261208_003304 [--port 8765] [--no-browser]

A local page (127.0.0.1 only; nothing leaves your machine, no internet needed) lists every run with
the harness verdict. Each run shows the task and how it was translated, the plan, every LLM turn and
tool call with cost and time, the outputs (text inline, audio playable), the inputs (so you can
listen to the original recording), verification results, notes and warnings.

Your verdict and comment for each run are saved to review.json in the run folder as you go. Send
that file back to have your judgement taken into account; it is plain JSON.
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import re
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_suite import path_text, trajectory  # noqa: E402

TEXT_SUFFIXES = {".txt", ".md", ".srt", ".json", ".csv", ".jsonl", ".vtt"}
MAX_TEXT = 150_000


class RunStore:
    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir.resolve()
        self.review_path = self.run_dir / "review.json"
        self.lock = threading.Lock()

    # ---- runs ---------------------------------------------------------------------------------
    def keys(self) -> list[str]:
        return sorted(p.name for p in self.run_dir.iterdir() if p.is_dir() and (p / "trace.jsonl").exists())

    def folder(self, key: str) -> Path:
        path = (self.run_dir / key).resolve()
        if path.parent != self.run_dir or not path.is_dir():
            raise FileNotFoundError(key)
        return path

    def index(self) -> dict:
        summary = {}
        summary_file = self.run_dir / "summary.json"
        if summary_file.exists():
            for row in json.loads(summary_file.read_text(encoding="utf-8")):
                turns = row.get("turns") or [row]
                for n, t in enumerate(turns, 1):
                    if t.get("out"):  # written on Windows or not: take the last path part either way
                        label = f"{row['id']} (turn {n}/{len(turns)})" if len(turns) > 1 else row["id"]
                        summary[re.split(r"[\\/]", t["out"].rstrip("\\/"))[-1]] = {
                            **row, "id": label, "problems": t.get("problems", []),
                            "passed": not t.get("problems") if len(turns) > 1 else row.get("passed")}
        reviews = self.reviews()
        rows = []
        for key in self.keys():
            report = self.report(key)
            s = summary.get(key, {})
            rows.append({
                "key": key, "id": s.get("id", key), "group": s.get("group", ""),
                "passed": s.get("passed"), "problems": s.get("problems", []),
                "status": report.get("status", s.get("status", "?")),
                "task": report.get("task", ""), "cost": (report.get("cost") or {}).get("total_inr", 0),
                "time": report.get("time_s", s.get("time_s")), "review": reviews.get(key),
                "path": path_text(trajectory(self.folder(key))["ok_tools"]),
                "follow_up": len(report.get("conversation") or []),
            })
        return {"run_dir": self.run_dir.name, "rows": rows, "review_file": str(self.review_path)}

    def report(self, key: str) -> dict:
        f = self.folder(key) / "report.json"
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}

    def run(self, key: str) -> dict:
        folder = self.folder(key)
        events = []
        for line in (folder / "trace.jsonl").read_text(encoding="utf-8").splitlines():
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        report = self.report(key)
        llm_calls = self._jsonl(folder / "llm_calls.jsonl")
        bodhan_calls = self._jsonl(folder / "bodhan_calls.jsonl")
        deliverable_paths = {d["path"] for d in report.get("deliverables", [])}
        files = []
        for sub in ("artifacts", ".work"):
            base = folder / sub
            if not base.exists():
                continue
            for f in sorted(base.rglob("*")):
                if f.is_file() and len(files) < 300:
                    rel = f.relative_to(folder).as_posix()
                    files.append({"path": rel, "size": f.stat().st_size, "deliverable": rel in deliverable_paths,
                                  "text": self._text(f)})
        manifest = next((e.get("manifest") for e in events if e.get("event") == "preflight"), []) or []
        inputs = [{"index": i, "name": re.split(r"[\\/]", m.get("path", ""))[-1], "kind": m.get("kind"),
                   "duration_s": m.get("duration_s"), "pages": m.get("pages"), "error": m.get("error"),
                   "missing": m.get("missing", False), "text": self._text(Path(m["path"]))
                   if m.get("kind") == "text" and Path(m.get("path", "")).is_file() else None}
                  for i, m in enumerate(manifest)]
        return {"key": key, "report": report, "events": events, "files": files, "inputs": inputs,
                "llm_calls": [c for c in llm_calls if c.get("conversation") != "setup"],
                "bodhan_calls": bodhan_calls, "review": self.reviews().get(key)}

    @staticmethod
    def _jsonl(path: Path, max_field: int = 20_000) -> list[dict]:
        """Records of a call log (absent for runs made before it existed); long text fields trimmed."""
        def trim(v: object) -> object:
            if isinstance(v, str) and len(v) > max_field:
                return v[:max_field] + f" ... [{len(v) - max_field} more characters]"
            if isinstance(v, dict):
                return {k: trim(x) for k, x in v.items()}
            if isinstance(v, list):
                return [trim(x) for x in v]
            return v
        if not path.exists():
            return []
        out = []
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                out.append(trim(json.loads(line)))
            except json.JSONDecodeError:
                continue
        return out

    @staticmethod
    def _text(path: Path) -> str | None:
        if path.suffix.lower() not in TEXT_SUFFIXES:
            return None
        try:
            data = path.read_bytes()[:MAX_TEXT]
        except OSError:
            return None
        return data.decode("utf-8", errors="replace")

    def output_file(self, key: str, rel: str) -> Path:
        folder = self.folder(key)
        path = (folder / rel).resolve()
        if folder not in path.parents or not path.is_file():
            raise FileNotFoundError(rel)
        return path

    def input_file(self, key: str, index: int) -> Path:
        """Only files that this run's preflight listed as inputs can be opened."""
        for e in self.run(key)["events"]:
            if e.get("event") == "preflight":
                manifest = e.get("manifest") or []
                if 0 <= index < len(manifest) and Path(manifest[index].get("path", "")).is_file():
                    return Path(manifest[index]["path"])
        raise FileNotFoundError(str(index))

    # ---- your reviews -------------------------------------------------------------------------
    def reviews(self) -> dict:
        if not self.review_path.exists():
            return {}
        try:
            return json.loads(self.review_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}

    def save_review(self, key: str, data: dict) -> dict:
        self.folder(key)
        entry = {"verdict": str(data.get("verdict") or ""), "harness_wrong": bool(data.get("harness_wrong")),
                 "comment": str(data.get("comment") or "")[:5000], "updated": time.strftime("%Y-%m-%d %H:%M:%S")}
        with self.lock:
            reviews = self.reviews()
            reviews[key] = entry
            tmp = self.review_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(reviews, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self.review_path)
        return entry


def make_handler(store: RunStore) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args) -> None:  # quiet console
            pass

        def _send(self, status: int, body: bytes, ctype: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, data: object, status: int = 200) -> None:
            self._send(status, json.dumps(data, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def _file(self, path: Path) -> None:
            ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            if path.suffix.lower() in TEXT_SUFFIXES:
                ctype = "text/plain; charset=utf-8"
            self._send(200, path.read_bytes(), ctype)

        def do_GET(self) -> None:  # noqa: N802
            parts = [unquote(p) for p in urlsplit(self.path).path.split("/") if p]
            try:
                if not parts:
                    page = Path(__file__).with_name("review_page.html").read_bytes()
                    self._send(200, page, "text/html; charset=utf-8")
                elif parts == ["favicon.ico"]:
                    self._send(204, b"", "image/x-icon")
                elif parts == ["api", "index"]:
                    self._json(store.index())
                elif parts[:2] == ["api", "run"] and len(parts) == 3:
                    self._json(store.run(parts[2]))
                elif parts[0] == "out" and len(parts) >= 3:
                    self._file(store.output_file(parts[1], "/".join(parts[2:])))
                elif parts[0] == "in" and len(parts) == 3:
                    self._file(store.input_file(parts[1], int(parts[2])))
                else:
                    self._json({"error": "not found"}, 404)
            except (FileNotFoundError, ValueError):
                self._json({"error": "not found"}, 404)

        def do_POST(self) -> None:  # noqa: N802
            parts = [unquote(p) for p in urlsplit(self.path).path.split("/") if p]
            if parts[:2] != ["api", "review"] or len(parts) != 3:
                self._json({"error": "not found"}, 404)
                return
            length = min(int(self.headers.get("Content-Length") or 0), 100_000)
            try:
                data = json.loads(self.rfile.read(length) or b"{}")
                self._json(store.save_review(parts[2], data))
            except (FileNotFoundError, json.JSONDecodeError):
                self._json({"error": "bad request"}, 400)

    return Handler


def newest_run(root: Path) -> Path:
    runs = sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: p.name) if root.exists() else []
    if not runs:
        raise SystemExit(f"No runs in {root}. Run evals/run_suite.py first, or pass a run folder.")
    return runs[-1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir", nargs="?", help="A folder written by run_suite.py (default: the newest).")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    run_dir = Path(args.run_dir) if args.run_dir else newest_run(Path("eval_runs"))
    store = RunStore(run_dir)
    if not store.keys():
        raise SystemExit(f"{run_dir} has no runs (no trace.jsonl in its subfolders).")
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(store))
    url = f"http://127.0.0.1:{args.port}/"
    print(f"Reviewing {run_dir} ({len(store.keys())} runs) at {url}\nYour verdicts are saved to "
          f"{store.review_path}. Press Ctrl+C to stop.")
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
