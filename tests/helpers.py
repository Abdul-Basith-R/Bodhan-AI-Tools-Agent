"""Test helpers: a scripted LLM that plays a fixed list of steps, and synthetic audio."""
from __future__ import annotations

import json
import uuid
from collections.abc import Callable
from typing import Any

import numpy as np

from bodhan_agent.llm import Reply, ToolCall

Step = Callable[[list[dict[str, Any]]], list[tuple[str, dict[str, Any]]]]


def last_results(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for m in reversed(messages):
        if m["role"] != "tool":
            break
        out.insert(0, json.loads(m["content"]))
    return out


class ScriptedLLM:
    def __init__(self, steps: list[Step]) -> None:
        self.steps = steps
        self.model = "scripted-test-llm"
        self.wire_format = "chat"
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0}
        self.seen: list[list[dict[str, Any]]] = []
        self.names_reply = "NONE"

    def chat(self, messages, tools=None, temperature=0.2) -> Reply:
        self.usage["calls"] += 1
        if not tools and messages[0]["content"].startswith("You list proper nouns"):
            return Reply(self.names_reply, [], 1)
        if not tools:  # write_english sub-call
            return Reply("Plants make food from light, water and air.", [], 1)
        self.seen.append(list(messages))
        step = self.steps.pop(0)
        calls = [ToolCall(f"c{uuid.uuid4().hex[:6]}", n, json.dumps(a, ensure_ascii=False)) for n, a in step(messages)]
        return Reply("", calls, 1)


def tone_with_pauses(
    seconds: float, rate: int = 16_000, speak_s: float = 4.0, pause_s: float = 0.6
) -> np.ndarray:
    """Synthetic 'speech': bursts of tone separated by silences."""
    t = np.arange(int(seconds * rate)) / rate
    signal = 4000 * np.sin(2 * np.pi * 220 * t)
    period = speak_s + pause_s
    signal[(t % period) > speak_s] = 0
    return signal.astype("<i2")
