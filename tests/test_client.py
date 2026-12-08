import httpx
import pytest

from bodhan_mcp.api.cache import DiskCache
from bodhan_mcp.api.client import BodhanClient
from bodhan_mcp.api.ledger import CostLedger
from bodhan_mcp.config import Settings
from bodhan_mcp.errors import ToolError


def test_cache_hit_makes_no_request_and_costs_nothing(client, fake_api) -> None:
    first = client.translate("Hello world", "hi")
    second = client.translate("Hello world", "hi")
    assert fake_api.count("/v1/chat/completions") == 1
    assert first.cached is False and second.cached is True
    assert second.cost_inr == 0.0 and second.data == first.data
    assert client.cache.stats()["hits"] == 1


def test_each_model_uses_its_own_key(client, fake_api) -> None:
    client.translate("Hi", "ta")
    client.speak("வணக்கம்", "Anitha", "ta")
    keys = [c["headers"]["authorization"] for c in fake_api.calls]
    assert keys == ["Bearer k2", "Bearer k3"]


def test_429_is_retried_then_succeeds(client, fake_api) -> None:
    fake_api.fail_queue = [(429, {"error": {"code": "rate_limit_exceeded_error", "message": "slow"}})]
    result = client.translate("Retry me", "hi")
    assert result.data["content"]
    assert fake_api.count("/v1/chat/completions") == 2


def test_400_is_not_retried_and_maps_vendor_code(client, fake_api) -> None:
    with pytest.raises(ToolError) as err:
        client.translate("Bonjour", "fr")
    assert err.value.code == "unsupported_language"
    assert fake_api.count("/v1/chat/completions") == 1


def test_persistent_5xx_gives_upstream_error(client, fake_api) -> None:
    fake_api.fail_queue = [(500, {"error": {"code": "internal_error", "message": "boom"}})] * 5
    with pytest.raises(ToolError) as err:
        client.translate("x", "hi")
    assert err.value.code == "upstream_error"
    assert fake_api.count("/v1/chat/completions") == 3  # first try + max_retries (2)


def test_budget_refuses_before_any_request(settings, fake_api) -> None:
    c = BodhanClient(settings, DiskCache(settings.cache_dir), CostLedger(max_inr=0.001),
                     transport=httpx.MockTransport(fake_api.handler))
    with pytest.raises(ToolError) as err:
        c.speak("This sentence costs more than a tenth of a paisa to speak.", "Kavya", "hi")
    assert err.value.code == "budget_exceeded"
    assert fake_api.calls == []


def test_missing_key_names_the_variable(tmp_path, fake_api) -> None:
    s = Settings(keys={"transcribe": "", "translate": "", "speak": "", "ocr": ""}, cache_dir=tmp_path)
    c = BodhanClient(s, transport=httpx.MockTransport(fake_api.handler))
    with pytest.raises(ToolError) as err:
        c.translate("x", "hi")
    assert err.value.code == "missing_configuration"
    assert "BODHAN_TRANSLATE_KEY" in err.value.message


def test_auth_error_names_key(client, fake_api) -> None:
    fake_api.fail_queue = [(401, {"error": {"code": "invalid_api_key_error", "message": "bad key"}})]
    with pytest.raises(ToolError) as err:
        client.ocr(b"\x89PNG fake")
    assert err.value.code == "authentication_failed" and "BODHAN_OCR_KEY" in err.value.hint


def test_ocr_token_limit_502_is_typed(client, fake_api) -> None:
    fake_api.fail_queue = [(502, {"detail": "block 3 exceeded max_tokens"})]
    with pytest.raises(ToolError) as err:
        client.ocr(b"\x89PNG fake")
    assert err.value.code == "truncated_output"
    assert err.value.details["ocr_reason"] == "max_tokens"


def test_ledger_settles_actual_translation_cost(client) -> None:
    client.translate("A sentence to translate.", "ta")
    summary = client.ledger.summary()
    assert summary["calls"]["translate"] == 1
    assert 0 < summary["by_model_inr"]["translate"] < 0.001


def test_finish_reason_length_marks_truncated(client, fake_api) -> None:
    fake_api.truncate_over_chars = 10
    assert client.translate("This text is long enough to be cut.", "hi").data["truncated"] is True
