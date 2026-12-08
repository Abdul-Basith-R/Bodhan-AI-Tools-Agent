"""Drive `python -m bodhan_mcp` over stdio with the official MCP client, as a third party would.

Only free tools and early-failing calls are used, so no keys or network are needed. The client
SDK validates each successful result against the tool's declared outputSchema.
"""
import json
import os
import sys
from pathlib import Path

import anyio
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


def test_stdio_server_lists_tools_and_returns_structured_errors(tmp_path: Path) -> None:
    sample = tmp_path / "note.txt"
    sample.write_text("வணக்கம்! இது ஒரு சோதனை.", encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("BODHAN_", "LLM_"))}
    env.update({"BODHAN_MCP_ROOTS": str(tmp_path), "BODHAN_MCP_OUT": str(tmp_path / "out"),
                "BODHAN_CACHE_DIR": str(tmp_path / "cache"), "PYTHONIOENCODING": "utf-8"})
    params = StdioServerParameters(command=sys.executable, args=["-m", "bodhan_mcp"], env=env,
                                   cwd=str(tmp_path))
    results: dict = {}

    async def scenario() -> None:
        with anyio.fail_after(60):
            await steps()

    async def steps() -> None:
        async with stdio_client(params) as (read, write), ClientSession(read, write) as s:
            await s.initialize()
            tools = await s.list_tools()
            results["names"] = {t.name for t in tools.tools}
            results["described"] = all(len(t.description or "") > 60 for t in tools.tools)
            ok = await s.call_tool("inspect_media", {"path": str(sample)})
            results["ok"] = ok.structuredContent
            calls = {
                "missing": ("inspect_media", {"path": str(tmp_path / "nope.wav")}),
                "wrong_type": ("transcribe_audio", {"path": 42}),
                "unknown_arg": ("list_voices", {"lang": "ta"}),
                "outside": ("read_text_file", {"path": str(Path(sys.executable))}),
                "french": ("translate_text", {"text": "Hello", "target_language": "fr"}),
                "unknown_tool": ("do_magic", {}),
                "no_key": ("translate_text", {"text": "Hello", "target_language": "hi"}),
            }
            for label, (name, args) in calls.items():
                r = await s.call_tool(name, args)
                results[label] = (r.isError, json.loads(r.content[0].text))
            alive = await s.call_tool("check_language_support", {"language": "Bhojpuri"})
            results["alive"] = alive.structuredContent
            voices = await s.read_resource("bodhan://voices")
            results["voices"] = json.loads(voices.contents[0].text)

    anyio.run(scenario)

    assert len(results["names"]) == 13 and results["described"]
    assert results["ok"]["ok"] is True and results["ok"]["data"]["script"] == "Tamil"
    expected = {"missing": "file_not_found", "wrong_type": "invalid_input", "unknown_arg": "invalid_input",
                "outside": "path_not_allowed", "french": "unsupported_language",
                "unknown_tool": "invalid_input", "no_key": "missing_configuration"}
    for label, code in expected.items():
        is_error, body = results[label]
        assert is_error and body["ok"] is False and body["error"]["code"] == code, (label, body)
        assert body["error"]["hint"], label
    assert results["alive"]["data"]["transcribe"] is True and results["alive"]["data"]["translate"] is False
    assert "ta" in results["voices"]["voices"]


def test_server_finds_env_and_a_writable_output_folder_from_any_folder(tmp_path: Path, monkeypatch) -> None:
    """Some MCP clients start servers in their own folder and ignore the configured cwd."""
    from bodhan_mcp import server

    monkeypatch.delenv("BODHAN_ENV_FILE", raising=False)
    monkeypatch.delenv("BODHAN_MCP_OUT", raising=False)
    elsewhere = tmp_path / "client_folder"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    checkout = tmp_path / "repo"
    checkout.mkdir()
    (checkout / ".env").write_text("BODHAN_TRANSLATE_KEY=x\n", encoding="utf-8")
    monkeypatch.setattr(server, "REPO", checkout)
    assert server.env_file() == checkout / ".env"           # not in the client's folder: the checkout's
    (elsewhere / ".env").write_text("BODHAN_TRANSLATE_KEY=y\n", encoding="utf-8")
    assert server.env_file() == elsewhere / ".env"          # the working folder wins when it has one
    assert server.output_dir() == elsewhere / "outputs" / "mcp" and server.output_dir().is_dir()
    monkeypatch.setenv("BODHAN_MCP_OUT", str(tmp_path / "chosen"))
    assert server.output_dir() == tmp_path / "chosen"
