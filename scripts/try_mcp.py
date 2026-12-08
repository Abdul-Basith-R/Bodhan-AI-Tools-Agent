"""Try the MCP server the way a client does: start `python -m bodhan_mcp`, list its tools and
resources, and call a few. No Node.js needed (MCP Inspector needs it).

    python scripts/try_mcp.py                         # free calls only, no keys needed
    python scripts/try_mcp.py --translate "Hello" ta  # one paid call (Indic-Translate, a few paise)

The server reads .env from the current folder, so run this from the repository root.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import anyio
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).resolve().parent.parent


def show(title: str, result) -> None:
    body = result.structuredContent or json.loads(result.content[0].text)
    print(f"\n== {title}\n" + json.dumps(body, ensure_ascii=False, indent=2)[:1500])


async def main(args: argparse.Namespace) -> None:
    params = StdioServerParameters(command=sys.executable, args=["-m", "bodhan_mcp"], cwd=str(ROOT))
    async with stdio_client(params) as (read, write), ClientSession(read, write) as s:
        info = await s.initialize()
        print(f"Connected to {info.serverInfo.name} {info.serverInfo.version}")
        tools = (await s.list_tools()).tools
        print(f"\n{len(tools)} tools:")
        for t in tools:
            print(f"  {t.name:24} {(t.description or '').split('. ')[0][:90]}")
        resources = (await s.list_resources()).resources
        print("\nResources: " + ", ".join(str(r.uri) for r in resources))
        show("check_language_support Bhojpuri (free)",
             await s.call_tool("check_language_support", {"language": "Bhojpuri"}))
        show("list_voices ta (free)", await s.call_tool("list_voices", {"language": "ta"}))
        show("translate_text to French (refused before any paid call)",
             await s.call_tool("translate_text", {"text": "Hello", "target_language": "fr"}))
        if args.translate:
            text, lang = args.translate
            show(f"translate_text to {lang} (paid)",
                 await s.call_tool("translate_text", {"text": text, "target_language": lang}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--translate", nargs=2, metavar=("TEXT", "LANG"), help="also make one paid translation")
    anyio.run(main, ap.parse_args())
