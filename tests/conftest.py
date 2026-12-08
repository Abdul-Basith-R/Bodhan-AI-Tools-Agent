"""Shared fixtures: the fake Bodhan API, a client and workspace on it, a tool context, and `run`,
which runs the real agent CLI with a scripted LLM."""
from __future__ import annotations

import json
import uuid
from pathlib import Path

import httpx
import pytest

import bodhan_agent.__main__ as cli
from bodhan_mcp.api.cache import DiskCache
from bodhan_mcp.api.client import BodhanClient
from bodhan_mcp.api.ledger import CostLedger
from bodhan_mcp.config import Settings
from bodhan_mcp.tools.context import ToolContext
from bodhan_mcp.workspace import Workspace
from fake_bodhan import FakeBodhan
from helpers import ScriptedLLM, Step


@pytest.fixture
def fake_api() -> FakeBodhan:
    return FakeBodhan()


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(keys={"transcribe": "k1", "translate": "k2", "speak": "k3", "ocr": "k4"},
                    cache_dir=tmp_path / "cache", max_retries=2, timeout_s=5)


@pytest.fixture
def client(settings: Settings, fake_api: FakeBodhan, monkeypatch: pytest.MonkeyPatch) -> BodhanClient:
    monkeypatch.setattr("bodhan_mcp.api.client.time.sleep", lambda _s: None)
    c = BodhanClient(settings, DiskCache(settings.cache_dir), CostLedger(None),
                     transport=httpx.MockTransport(fake_api.handler))
    yield c
    c.close()


@pytest.fixture
def workspace(tmp_path: Path) -> Workspace:
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    return Workspace(tmp_path / "out", [inputs])


@pytest.fixture
def ctx(settings: Settings, client: BodhanClient, workspace: Workspace) -> ToolContext:
    return ToolContext(settings=settings, client=client, workspace=workspace)


@pytest.fixture
def run(monkeypatch, tmp_path, fake_api):
    monkeypatch.setenv("BODHAN_CACHE_DIR", str(tmp_path / "cache"))
    for k in ("TRANSCRIBE", "TRANSLATE", "SPEAK", "OCR"):
        monkeypatch.setenv(f"BODHAN_{k}_KEY", "test-key")
    monkeypatch.setattr("bodhan_mcp.api.client.time.sleep", lambda _s: None)

    def client_factory(settings, ledger=None, **_kw):
        return BodhanClient(settings, ledger=ledger, transport=httpx.MockTransport(fake_api.handler))

    monkeypatch.setattr(cli, "BodhanClient", client_factory)

    def _run(task: str, files: list[Path], steps: list[Step], *extra: str) -> tuple[int, dict, Path, ScriptedLLM]:
        llm = ScriptedLLM(steps)
        monkeypatch.setattr(cli.LLM, "from_env", classmethod(lambda cls: llm))
        out = tmp_path / f"out_{uuid.uuid4().hex[:6]}"
        code = cli.main(["--task", task, "--files", *map(str, files), "--out", str(out), *extra])
        report = json.loads((out / "report.json").read_text(encoding="utf-8"))
        return code, report, out, llm

    return _run
