"""Copy the text outputs of an eval run into docs/demo_runs/ for the repository, minus media.

    python scripts/export_demo_runs.py eval_runs/20261207_175731
    python scripts/export_demo_runs.py eval_runs/20261208_214709 --dest docs/demo_runs/multistep

Copies result.md, report.json, trace.jsonl, the LLM and Bodhan call logs (llm_calls.jsonl,
bodhan_calls.jsonl) and text artifacts (.md, .txt, .srt) for each task, plus
the run's summary.md. Audio is left out (media stays out of git; link it from the README). Absolute
local paths are replaced with <repo> so no machine or user names are published.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

TEXT_ARTIFACTS = {".md", ".txt", ".srt", ".json"}


def redact(text: str, repo: Path) -> str:
    variants = {str(repo), str(repo).replace("\\", "\\\\"), repo.as_posix(), json.dumps(str(repo))[1:-1]}
    for v in sorted(variants, key=len, reverse=True):
        text = text.replace(v, "<repo>")
    # any other user home folder left in a path
    text = re.sub(r"[A-Za-z]:[\\/]+Users[\\/]+[^\\/\"']+", "<home>", text)  # any escaping depth
    return re.sub(r"/(home|Users)/[^/\"']+", "/<home>", text)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path, help="an eval run folder (it holds summary.md)")
    ap.add_argument("--dest", type=Path, default=Path("docs") / "demo_runs", help="where to copy (replaced)")
    args = ap.parse_args()
    run = args.run.resolve()
    if not (run / "summary.md").exists():  # check before deleting anything
        ap.error(f"{run} is not an eval run folder (no summary.md)")
    repo = Path.cwd().resolve()
    dest = (repo / args.dest).resolve()
    if repo not in dest.parents:
        ap.error("--dest must be inside the repository")
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    for task in sorted(p for p in run.iterdir() if p.is_dir()):
        out = dest / task.name
        (out / "artifacts").mkdir(parents=True)
        for name in ("result.md", "report.json", "trace.jsonl", "llm_calls.jsonl", "bodhan_calls.jsonl", "review.json"):
            src = task / name
            if src.exists():
                (out / name).write_text(redact(src.read_text(encoding="utf-8"), repo), encoding="utf-8")
        for f in (task / "artifacts").glob("*"):
            if f.suffix.lower() in TEXT_ARTIFACTS:
                (out / "artifacts" / f.name).write_text(redact(f.read_text(encoding="utf-8"), repo), encoding="utf-8")
            else:
                (out / "artifacts" / f"{f.name}.LINK.txt").write_text(
                    "Media is not stored in git. See the README's demo media link.\n", encoding="utf-8")
    for name in ("summary.md", "summary.json"):
        if (run / name).exists():
            (dest / name).write_text(redact((run / name).read_text(encoding="utf-8"), repo), encoding="utf-8")
    print(f"Exported {sum(1 for _ in dest.iterdir())} items to {dest}")


if __name__ == "__main__":
    main()
