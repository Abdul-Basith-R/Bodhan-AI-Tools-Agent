"""The LLM client's provider fallbacks, with the OpenAI SDK calls replaced by fakes."""
from types import SimpleNamespace as NS

import pytest

import bodhan_agent.llm as llm_mod
from bodhan_agent.llm import LLM, simplify_schema, to_responses_input


class FakeBadRequest(Exception):
    pass


TOOLS = [{"type": "function", "function": {"name": "list_voices", "description": "d",
                                           "parameters": {"type": "object", "properties": {}}}}]
MESSAGES = [
    {"role": "system", "content": "rules"},
    {"role": "user", "content": "task"},
    {"role": "assistant", "content": "", "tool_calls": [
        {"id": "call_1", "type": "function", "function": {"name": "list_voices", "arguments": "{}"}}]},
    {"role": "tool", "tool_call_id": "call_1", "content": "{\"ok\": true}"},
]


@pytest.fixture
def llm(monkeypatch) -> LLM:
    monkeypatch.setattr(llm_mod, "BadRequestError", FakeBadRequest)
    return LLM(None, "gpt-6-luna", "key")


def test_switches_to_responses_when_chat_refuses_tools(llm, monkeypatch) -> None:
    sent = {}

    def chat_create(**kw):
        raise FakeBadRequest("Error code: 400 - Function tools with reasoning_effort are not supported for "
                             "gpt-6-luna in /v1/chat/completions. To use function tools, use /v1/responses.")

    def responses_create(**kw):
        sent.update(kw)
        call = NS(type="function_call", call_id="call_2", name="list_voices", arguments='{"language":"ta"}')
        return NS(output=[NS(type="reasoning"), call],
                  usage=NS(input_tokens=50, output_tokens=7))

    monkeypatch.setattr(llm.client.chat.completions, "create", chat_create)
    monkeypatch.setattr(llm.client.responses, "create", responses_create)
    reply = llm.chat(MESSAGES, TOOLS)
    assert llm.wire_format == "responses"
    assert reply.tool_calls[0].name == "list_voices" and reply.tool_calls[0].id == "call_2"
    assert sent["instructions"] == "rules" and sent["tools"][0]["strict"] is False
    assert "temperature" not in sent
    kinds = [i.get("type", i.get("role")) for i in sent["input"]]
    assert kinds == ["user", "function_call", "function_call_output"]
    assert reply.usage == {"prompt_tokens": 50, "completion_tokens": 7, "reasoning_tokens": 0}
    assert sent["reasoning"] == {"summary": "auto"}


def test_reasoning_summary_is_recorded_and_dropped_if_refused(llm, monkeypatch) -> None:
    llm.api_mode = "responses"
    sent = []

    def responses_create(**kw):
        sent.append(kw)
        if "summary" in kw.get("reasoning", {}):
            if len(sent) == 1:
                summary = [NS(type="summary_text", text="The chapter is English; summarise, then translate.")]
                return NS(output=[NS(type="reasoning", summary=summary), NS(type="message", content=[
                    NS(type="output_text", text="ok")])],
                    usage=NS(input_tokens=10, output_tokens=40, output_tokens_details=NS(reasoning_tokens=32)))
            raise FakeBadRequest("Your organization must be verified to generate reasoning summaries.")
        return NS(output=[NS(type="message", content=[NS(type="output_text", text="plain")])],
                  usage=NS(input_tokens=10, output_tokens=2))

    monkeypatch.setattr(llm.client.responses, "create", responses_create)
    first = llm.chat(MESSAGES)
    assert first.reasoning.startswith("The chapter is English") and first.usage["reasoning_tokens"] == 32
    second = llm.chat(MESSAGES)  # the provider now refuses summaries: retried without, then never asked again
    assert second.content == "plain" and llm.reasoning_summary is None and "reasoning" not in sent[-1]
    assert llm.usage["reasoning_tokens"] == 32


def test_chat_completions_reasoning_content_is_kept(llm, monkeypatch) -> None:
    def chat_create(**kw):
        msg = NS(content="done", tool_calls=None, reasoning_content="Think about the steps first.")
        return NS(choices=[NS(message=msg)], usage=NS(prompt_tokens=5, completion_tokens=3,
                                                      completion_tokens_details=NS(reasoning_tokens=2)))

    monkeypatch.setattr(llm.client.chat.completions, "create", chat_create)
    reply = llm.chat(MESSAGES)
    assert reply.reasoning == "Think about the steps first." and reply.usage["reasoning_tokens"] == 2


def test_temperature_rejection_is_retried_without_it(llm, monkeypatch) -> None:
    calls = []

    def chat_create(**kw):
        calls.append(kw)
        if "temperature" in kw:
            raise FakeBadRequest("Unsupported parameter: 'temperature'")
        return NS(choices=[NS(message=NS(content="hi", tool_calls=None))], usage=None)

    monkeypatch.setattr(llm.client.chat.completions, "create", chat_create)
    assert llm.chat([{"role": "user", "content": "x"}]).content == "hi"
    assert len(calls) == 2 and llm.wire_format == "chat"


def test_other_bad_requests_are_not_swallowed(llm, monkeypatch) -> None:
    def chat_create(**kw):
        raise FakeBadRequest("Invalid API key format")

    monkeypatch.setattr(llm.client.chat.completions, "create", chat_create)
    with pytest.raises(FakeBadRequest):
        llm.chat(MESSAGES, TOOLS)


def test_text_tool_call_is_parsed(llm, monkeypatch) -> None:
    monkeypatch.setattr(llm.client.chat.completions, "create", lambda **kw: NS(
        choices=[NS(message=NS(content='```json\n{"name": "list_voices", "arguments": {}}\n```', tool_calls=None))],
        usage=None))
    assert llm.chat(MESSAGES, TOOLS).tool_calls[0].name == "list_voices"


def test_schema_simplified_for_strict_providers() -> None:
    from bodhan_mcp.schemas import SpeechInput

    s = simplify_schema(SpeechInput.model_json_schema())
    text = str(s)
    assert "anyOf" not in text and "title" not in text and "additionalProperties" not in text
    assert s["properties"]["gender"]["enum"] == ["female", "male"]
    assert s["required"] == ["language"]


def test_responses_input_keeps_call_pairs() -> None:
    instructions, items = to_responses_input(MESSAGES)
    assert instructions == "rules"
    assert items[1]["call_id"] == items[2]["call_id"] == "call_1"
