"""LLM client with tool calling for whatever provider LLM_BASE_URL / LLM_MODEL / LLM_API_KEY name.

Two wire formats, one interface (`chat` returns a Reply with text and tool calls):
- Chat Completions (`/v1/chat/completions`): what every OpenAI-compatible provider speaks. Default.
- Responses (`/v1/responses`): newer OpenAI reasoning models (e.g. gpt-6-luna, gpt-6.2-*) refuse
  function tools on Chat Completions and ask for Responses instead. In LLM_API_MODE=auto (default)
  the client switches to Responses for the rest of the run when the provider says so.
  LLM_API_MODE=chat or =responses forces one format.

Other portability fallbacks, each triggered only by the provider's own error:
- `temperature` rejected -> retried without it (reasoning models do not accept it);
- tool schemas are simplified (no titles, defaults, additionalProperties or nullable anyOf);
- a JSON tool call written as plain text instead of `tool_calls` is parsed.

Reasoning: OpenAI does not expose a model's raw reasoning. On the Responses API the client asks for a
reasoning summary (LLM_REASONING_SUMMARY=auto, the default; "off" to skip) and drops the request if
the model or account refuses it; on Chat Completions it keeps `reasoning_content` when a provider
returns one. Reasoning-token counts are kept either way. All of it goes into llm_calls.jsonl.

Resilience: the SDK retries connection errors, 429 and 5xx (max_retries=3). If those retries fail
and LLM_FALLBACK_MODEL is set (same provider and key), the run switches to that model for good.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APITimeoutError,
    BadRequestError,
    InternalServerError,
    NotFoundError,
    OpenAI,
    RateLimitError,
)

log = logging.getLogger("bodhan_agent.llm")


class LLMConfigError(RuntimeError):
    pass


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str


@dataclass
class Reply:
    content: str
    tool_calls: list[ToolCall]
    latency_ms: int
    usage: dict[str, int] = field(default_factory=dict)
    reasoning: str = ""   # a summary or reasoning_content, when the provider gives one

    def as_message(self) -> dict[str, Any]:
        msg: dict[str, Any] = {"role": "assistant", "content": self.content or ""}
        if self.tool_calls:
            msg["tool_calls"] = [{"id": c.id, "type": "function",
                                  "function": {"name": c.name, "arguments": c.arguments}}
                                 for c in self.tool_calls]
        return msg


def simplify_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Pydantic JSON schema -> the plain subset every OpenAI-compatible provider accepts."""
    defs = schema.get("$defs", {})

    def walk(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                return walk(defs[node["$ref"].split("/")[-1]])
            if "anyOf" in node:
                options = [o for o in node["anyOf"] if o.get("type") != "null"]
                base = walk(options[0]) if len(options) == 1 else {"type": "string"}
                extra = {k: v for k, v in node.items() if k in ("description",)}
                return {**base, **extra}
            out: dict[str, Any] = {}
            for k, v in node.items():
                if k in ("title", "$defs", "additionalProperties", "default"):
                    continue
                out[k] = walk(v)
            if "default" in node and node["default"] is not None and "description" in out:
                out["description"] = f"{out['description']} Default: {node['default']}."
            return out
        if isinstance(node, list):
            return [walk(x) for x in node]
        return node

    result = walk(schema)
    result.setdefault("type", "object")
    result.setdefault("properties", {})
    return result


_JSON_CALL = re.compile(r"\{.*\}", re.S)


def _parse_text_call(content: str, tool_names: set[str]) -> ToolCall | None:
    m = _JSON_CALL.search(content or "")
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    name = obj.get("name") or obj.get("tool")
    args = obj.get("arguments") or obj.get("args") or obj.get("parameters") or {}
    if name in tool_names and isinstance(args, dict):
        return ToolCall(f"call_{uuid.uuid4().hex[:10]}", name, json.dumps(args, ensure_ascii=False))
    return None


def to_responses_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Chat Completions tool specs -> Responses function tools (flat, strict off)."""
    return [{"type": "function", "name": t["function"]["name"],
             "description": t["function"].get("description", ""),
             "parameters": t["function"].get("parameters") or {"type": "object", "properties": {}},
             "strict": False} for t in tools]


def to_responses_input(messages: list[dict[str, Any]]) -> tuple[str | None, list[dict[str, Any]]]:
    """Chat messages -> (instructions, Responses input items). Stateless: the whole conversation is
    sent each turn, with function calls and their outputs paired by call_id."""
    instructions: list[str] = []
    items: list[dict[str, Any]] = []
    for m in messages:
        role = m["role"]
        if role == "system":
            instructions.append(m["content"])
        elif role == "user":
            items.append({"role": "user", "content": m["content"]})
        elif role == "assistant":
            if m.get("content"):
                items.append({"role": "assistant", "content": m["content"]})
            for c in m.get("tool_calls") or []:
                items.append({"type": "function_call", "call_id": c["id"], "name": c["function"]["name"],
                              "arguments": c["function"]["arguments"] or "{}"})
        elif role == "tool":
            items.append({"type": "function_call_output", "call_id": m["tool_call_id"], "output": m["content"]})
    return ("\n\n".join(instructions) or None), items


def parse_responses_output(resp: Any) -> tuple[str, list[ToolCall], dict[str, int], str]:
    text_parts: list[str] = []
    reasoning: list[str] = []
    calls: list[ToolCall] = []
    for item in getattr(resp, "output", None) or []:
        kind = getattr(item, "type", "")
        if kind == "function_call":
            calls.append(ToolCall(getattr(item, "call_id", None) or f"call_{uuid.uuid4().hex[:10]}",
                                  item.name, getattr(item, "arguments", None) or "{}"))
        elif kind == "message":
            for part in getattr(item, "content", None) or []:
                if getattr(part, "type", "") == "output_text":
                    text_parts.append(part.text)
        elif kind == "reasoning":
            for part in getattr(item, "summary", None) or []:
                text = getattr(part, "text", None) or (part.get("text") if isinstance(part, dict) else None)
                if text:
                    reasoning.append(text)
    usage = {}
    u = getattr(resp, "usage", None)
    if u is not None:
        details = getattr(u, "output_tokens_details", None)
        usage = {"prompt_tokens": getattr(u, "input_tokens", 0) or 0,
                 "completion_tokens": getattr(u, "output_tokens", 0) or 0,
                 "reasoning_tokens": getattr(details, "reasoning_tokens", 0) or 0}
    return "".join(text_parts), calls, usage, "\n\n".join(reasoning)


class LLM:
    def __init__(self, base_url: str | None, model: str, api_key: str, timeout_s: float = 180.0,
                 api_mode: str = "auto", reasoning_effort: str | None = None,
                 fallback_model: str | None = None) -> None:
        self.model = model
        self.fallback_model = fallback_model if fallback_model and fallback_model != model else None
        self.fallback_used: str | None = None   # the reason, once switched
        self.client = OpenAI(base_url=base_url or None, api_key=api_key, timeout=timeout_s, max_retries=3)
        self.api_mode = api_mode if api_mode in ("auto", "chat", "responses") else "auto"
        self.reasoning_effort = reasoning_effort
        self.use_temperature = True
        self.reasoning_summary: str | None = "auto"   # asked for on the Responses API until refused
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0, "calls": 0}

    @classmethod
    def from_env(cls) -> LLM:
        load_dotenv(".env", override=False)
        model, key = os.environ.get("LLM_MODEL", "").strip(), os.environ.get("LLM_API_KEY", "").strip()
        missing = [n for n, v in (("LLM_MODEL", model), ("LLM_API_KEY", key)) if not v]
        if missing:
            raise LLMConfigError(f"Set {' and '.join(missing)} (and LLM_BASE_URL for non-OpenAI providers).")
        llm = cls(os.environ.get("LLM_BASE_URL", "").strip() or None, model, key,
                  api_mode=os.environ.get("LLM_API_MODE", "auto").strip().lower(),
                  reasoning_effort=os.environ.get("LLM_REASONING_EFFORT", "").strip() or None,
                  fallback_model=os.environ.get("LLM_FALLBACK_MODEL", "").strip() or None)
        if os.environ.get("LLM_REASONING_SUMMARY", "auto").strip().lower() in ("off", "none", "0", ""):
            llm.reasoning_summary = None
        return llm

    @property
    def tokens_used(self) -> int:
        return self.usage["prompt_tokens"] + self.usage["completion_tokens"]

    @property
    def wire_format(self) -> str:
        return "responses" if self.api_mode == "responses" else "chat"

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None,
             temperature: float = 0.2) -> Reply:
        try:
            return self._chat_once(messages, tools, temperature)
        except (APIConnectionError, APITimeoutError, InternalServerError, RateLimitError, NotFoundError) as exc:
            if not self.fallback_model:
                raise
            log.warning("LLM %s failed (%s); switching to fallback %s", self.model, type(exc).__name__,
                        self.fallback_model)
            self.fallback_used = f"{self.model} failed ({type(exc).__name__}); switched to {self.fallback_model}"
            self.model, self.fallback_model = self.fallback_model, None
            self.api_mode = "auto" if self.api_mode == "responses" else self.api_mode
            self.use_temperature = True
            return self._chat_once(messages, tools, temperature)

    def _chat_once(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None,
                   temperature: float) -> Reply:
        started = time.monotonic()
        if self.api_mode == "responses":
            content, calls, usage, reasoning = self._responses(messages, tools)
        else:
            try:
                content, calls, usage, reasoning = self._chat(messages, tools, temperature)
            except BadRequestError as exc:
                msg = str(exc).lower()
                if self.api_mode == "auto" and "responses" in msg:
                    log.warning("Provider requires the Responses API for this model; switching to it.")
                    self.api_mode = "responses"
                    content, calls, usage, reasoning = self._responses(messages, tools)
                else:
                    raise
        if not calls and tools and content:
            parsed = _parse_text_call(content, {t["function"]["name"] for t in tools})
            if parsed:
                calls = [parsed]
        self.usage["calls"] += 1
        self.usage["prompt_tokens"] += usage.get("prompt_tokens", 0)
        self.usage["completion_tokens"] += usage.get("completion_tokens", 0)
        self.usage["reasoning_tokens"] += usage.get("reasoning_tokens", 0)
        return Reply(content, calls, int((time.monotonic() - started) * 1000), usage, reasoning)

    def _chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None,
              temperature: float) -> tuple[str, list[ToolCall], dict[str, int], str]:
        kwargs: dict[str, Any] = {"model": self.model, "messages": messages}
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        if self.reasoning_effort:
            kwargs["reasoning_effort"] = self.reasoning_effort
        if self.use_temperature:
            kwargs["temperature"] = temperature
        try:
            resp = self.client.chat.completions.create(**kwargs)
        except BadRequestError as exc:
            if "temperature" in str(exc).lower() and self.use_temperature:
                self.use_temperature = False
                kwargs.pop("temperature", None)
                resp = self.client.chat.completions.create(**kwargs)
            else:
                raise
        if not resp.choices:
            raise RuntimeError("The LLM returned no choices.")
        msg = resp.choices[0].message
        calls = [ToolCall(c.id or f"call_{uuid.uuid4().hex[:10]}", c.function.name, c.function.arguments or "{}")
                 for c in (msg.tool_calls or []) if getattr(c, "function", None)]
        usage = {}
        if resp.usage:
            details = getattr(resp.usage, "completion_tokens_details", None)
            usage = {"prompt_tokens": resp.usage.prompt_tokens or 0,
                     "completion_tokens": resp.usage.completion_tokens or 0,
                     "reasoning_tokens": getattr(details, "reasoning_tokens", 0) or 0}
        extra = getattr(msg, "model_extra", None) or {}
        reasoning = getattr(msg, "reasoning_content", None) or extra.get("reasoning_content") or extra.get("reasoning")
        return msg.content or "", calls, usage, reasoning if isinstance(reasoning, str) else ""

    def _responses(self, messages: list[dict[str, Any]],
                   tools: list[dict[str, Any]] | None) -> tuple[str, list[ToolCall], dict[str, int], str]:
        instructions, items = to_responses_input(messages)
        kwargs: dict[str, Any] = {"model": self.model, "input": items, "store": False}
        if instructions:
            kwargs["instructions"] = instructions
        if tools:
            kwargs["tools"] = to_responses_tools(tools)
            kwargs["tool_choice"] = "auto"
        reasoning = {**({"effort": self.reasoning_effort} if self.reasoning_effort else {}),
                     **({"summary": self.reasoning_summary} if self.reasoning_summary else {})}
        if reasoning:
            kwargs["reasoning"] = reasoning
        try:
            resp = self.client.responses.create(**kwargs)
        except BadRequestError as exc:
            msg = str(exc).lower()
            if not self.reasoning_summary or not any(w in msg for w in ("reasoning", "summary", "verif")):
                raise
            log.warning("Reasoning summaries refused (%s); continuing without them.", str(exc)[:160])
            self.reasoning_summary = None  # not a reasoning model, or the account is not verified
            if self.reasoning_effort:
                kwargs["reasoning"] = {"effort": self.reasoning_effort}
            else:
                kwargs.pop("reasoning", None)
            resp = self.client.responses.create(**kwargs)
        return parse_responses_output(resp)
