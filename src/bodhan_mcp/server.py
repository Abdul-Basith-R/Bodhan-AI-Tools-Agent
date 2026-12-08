"""MCP server over stdio. Any MCP client can use the tools without the agent.

stdout carries the protocol, so all logging goes to stderr. Every tool result, including errors
and bad input, is a structured envelope; the server never raises to the client.

Sandbox: tools read files under the working directory (plus BODHAN_MCP_ROOTS, a path list
separated by os.pathsep) and write under BODHAN_MCP_OUT (default ./outputs/mcp).
"""
from __future__ import annotations

import json
import logging
import os
import signal
import sys
from pathlib import Path
from typing import Any

import anyio
import mcp.types as types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

from bodhan_mcp import __version__
from bodhan_mcp.api.client import BodhanClient
from bodhan_mcp.config import Settings
from bodhan_mcp.errors import ToolError
from bodhan_mcp.lang import languages as L
from bodhan_mcp.registry import BY_NAME, TOOLS
from bodhan_mcp.schemas import ToolResponse
from bodhan_mcp.tools.context import ToolContext, envelope_error, run_tool
from bodhan_mcp.workspace import Workspace

log = logging.getLogger("bodhan_mcp.server")


REPO = Path(__file__).resolve().parents[2]  # the checkout, when installed with `pip install -e .`


def env_file() -> Path | None:
    """.env in the working folder, else in the checkout: some MCP clients start servers in their
    own folder and ignore a configured cwd."""
    for candidate in (os.environ.get("BODHAN_ENV_FILE"), Path.cwd() / ".env", REPO / ".env"):
        if candidate and Path(candidate).is_file():
            return Path(candidate)
    return None


def output_dir() -> Path:
    """BODHAN_MCP_OUT, else outputs/mcp in the working folder, else in the home folder when the
    working folder cannot be written (a client may start the server in a system folder)."""
    if os.environ.get("BODHAN_MCP_OUT"):
        return Path(os.environ["BODHAN_MCP_OUT"])
    for base in (Path.cwd(), Path.home()):
        out = base / "outputs" / "mcp" if base == Path.cwd() else base / "bodhan_mcp_outputs"
        try:
            out.mkdir(parents=True, exist_ok=True)
            return out
        except OSError:
            log.warning("cannot write %s; trying the next place", out)
    raise ToolError("path_not_allowed", "No writable output folder.", "Set BODHAN_MCP_OUT to a folder you own.")


def build_context() -> ToolContext:
    found = env_file()
    settings = Settings.from_env(found)
    roots = [Path.cwd()] + [Path(p) for p in os.environ.get("BODHAN_MCP_ROOTS", "").split(os.pathsep) if p]
    out = output_dir()
    log.info("started in %s; .env: %s; outputs: %s; readable roots: %s", Path.cwd(), found, out, roots)
    if not any(settings.keys.values()):
        log.warning("no Bodhan keys found (looked for .env in %s and %s); paid tools will fail",
                    Path.cwd(), REPO)
    return ToolContext(settings=settings, client=BodhanClient(settings), workspace=Workspace(out, roots))


def tool_definitions() -> list[types.Tool]:
    defs = []
    for spec in TOOLS:
        output_schema = ToolResponse[spec.output_model].model_json_schema()  # type: ignore[name-defined]
        defs.append(types.Tool(
            name=spec.name,
            description=spec.description,
            inputSchema=spec.input_model.model_json_schema(),
            outputSchema=output_schema,
            annotations=types.ToolAnnotations(readOnlyHint=not spec.paid and spec.name != "write_text_file",
                                              openWorldHint=spec.paid),
        ))
    return defs


def create_server(ctx: ToolContext | None = None) -> Server:
    server: Server = Server("bodhan-mcp", version=__version__,
                            instructions="Tools for Bodhan's Indic speech, translation, TTS and OCR "
                                         "models. Pass media as file paths. Call check_language_support "
                                         "before promising output in a language.")
    state: dict[str, ToolContext] = {}

    def context() -> ToolContext:
        if "ctx" not in state:
            state["ctx"] = ctx or build_context()
        return state["ctx"]

    @server.list_tools()
    async def _list_tools() -> list[types.Tool]:
        return tool_definitions()

    @server.call_tool(validate_input=False)
    async def _call_tool(name: str, arguments: dict[str, Any]) -> types.CallToolResult:
        spec = BY_NAME.get(name)
        if spec is None:
            result = envelope_error(ToolError("invalid_input", f"Unknown tool '{name}'.",
                                              "Call list_tools to see the available tools."))
        else:
            try:
                c = context()
            except Exception as exc:  # e.g. an unreadable .env; still answer with data
                result = envelope_error(ToolError("missing_configuration", f"Server setup failed: {exc}",
                                                  "Check the environment variables."))
            else:
                result = await anyio.to_thread.run_sync(run_tool, spec, c, arguments)
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=json.dumps(result, ensure_ascii=False))],
            structuredContent=result,
            isError=not result["ok"],
        )

    @server.list_resources()
    async def _list_resources() -> list[types.Resource]:
        return [
            types.Resource(uri="bodhan://voices", name="voices", mimeType="application/json",
                           description="Indic-Speak voices per language and speaking styles."),
            types.Resource(uri="bodhan://languages", name="languages", mimeType="application/json",
                           description="Language codes supported by each Bodhan model."),
        ]

    @server.read_resource()
    async def _read_resource(uri: Any) -> str:
        if str(uri) == "bodhan://voices":
            return json.dumps({"voices": L.VOICES, "styles": L.STYLES}, ensure_ascii=False, indent=2)
        if str(uri) == "bodhan://languages":
            return json.dumps({"names": L.NAMES, **{k: sorted(v) for k, v in L.SUPPORT.items()},
                               "ocr": "any script (detected from the image)"}, indent=2)
        raise ValueError(f"Unknown resource {uri}")

    return server


async def serve() -> None:
    server = create_server()
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


def main() -> None:
    logging.basicConfig(level=os.environ.get("BODHAN_LOG_LEVEL", "WARNING"), stream=sys.stderr,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if sys.stdin.isatty():  # started by hand in a terminal, not by an MCP client (stdout is the protocol)
        print("bodhan_mcp: MCP server on stdio, waiting for an MCP client. Nothing to type here: start it "
              "from a client instead (MCP Inspector, Claude Desktop, or python scripts/try_mcp.py). "
              "Ctrl+C to stop.", file=sys.stderr)

        def stop(*_: object) -> None:
            # stdin is read in a worker thread that a terminal never ends, so a normal shutdown would
            # wait for a line that never comes. Nothing is in flight without a client: leave now.
            print("bodhan_mcp: stopped.", file=sys.stderr)
            os._exit(0)

        signal.signal(signal.SIGINT, stop)
    try:
        anyio.run(serve)
    except Exception:  # an MCP client shows stderr: say why the server stopped, not just "closed"
        log.exception("bodhan_mcp stopped with an error")
        raise


if __name__ == "__main__":
    main()
