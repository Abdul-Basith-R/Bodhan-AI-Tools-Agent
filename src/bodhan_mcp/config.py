"""Settings, model ids, routes, prices and limits, all in one place.

Secrets come only from the four BODHAN_*_KEY variables. Everything else here is a constant or a
non-secret tuning knob with a safe default.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

from bodhan_mcp.errors import ToolError

Capability = Literal["transcribe", "translate", "speak", "ocr"]
CAPABILITIES: tuple[Capability, ...] = ("transcribe", "translate", "speak", "ocr")

BASE_URL = "https://api.bodhan.ai"

# Model ids exactly as the Cookbook's bodhan_api_rules.json lists them.
MODEL_IDS: dict[Capability, str] = {
    "transcribe": "indic-transcribe",
    "translate": "indic-translate",
    "speak": "indic-speak",
    "ocr": "indic-ocr",
}

KEY_VARS: dict[Capability, str] = {
    "transcribe": "BODHAN_TRANSCRIBE_KEY",
    "translate": "BODHAN_TRANSLATE_KEY",
    "speak": "BODHAN_SPEAK_KEY",
    "ocr": "BODHAN_OCR_KEY",
}

# POST /translate is documented but returns 404 on the live API (checked 6 Dec 2026), so translation
# uses the OpenAI-compatible chat route with a top-level target_language.
ROUTES: dict[Capability, str] = {
    "transcribe": "/v1/audio/transcriptions",
    "translate": "/v1/chat/completions",
    "speak": "/v1/audio/speech",
    "ocr": "/v1/chat/completions",
}

# Hosted prices in rupees, from the assignment brief.
PRICE_TRANSCRIBE_PER_MIN = 0.10
PRICE_TRANSLATE_PER_10K_OUT_TOKENS = 0.20
PRICE_SPEAK_PER_10K_CHARS = 6.0
PRICE_OCR_PER_IMAGE = 0.20


@dataclass(frozen=True)
class Limits:
    """Model limits the tools absorb so callers never see them."""

    stt_window_s: float = 28.0          # Indic-Transcribe accepts up to 30 s; keep a margin
    stt_sample_rate: int = 16_000
    tts_max_chars: int = 240            # ~20 s of speech at the measured ~12 chars/s
    tts_chars_per_s: float = 12.0       # measured for ta, hi, bn on 6 Dec
    tts_gap_s: float = 0.18             # pause inserted between joined TTS chunks
    # Indic-Translate silently drops content on long inputs (5,144 chars in -> 1,885 out with
    # finish_reason "stop" in the 6 Dec smoke test), so chunks stay small and each is checked.
    translate_chunk_chars: int = 1_200
    translate_max_splits: int = 3       # halve a truncated chunk at most this many times
    ocr_dpi: int = 200
    ocr_max_tokens_retry: int = 6_144
    ocr_max_side_px: int = 3_000
    preview_chars: int = 600


def _float_env(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


@dataclass
class Settings:
    keys: dict[Capability, str]
    base_url: str = BASE_URL
    timeout_s: float = 120.0
    max_concurrency: int = 6            # Bodhan allows 10 parallel requests per key
    max_retries: int = 3
    breaker_failures: int = 3           # consecutive failed calls before a model is treated as down
    breaker_cooldown_s: float = 120.0   # then one trial call is let through (matters for the MCP server)
    cache_dir: Path = field(default_factory=lambda: Path(".cache") / "bodhan")
    limits: Limits = field(default_factory=Limits)

    @classmethod
    def from_env(cls, env_file: str | os.PathLike[str] | None = None) -> Settings:
        load_dotenv(env_file or ".env", override=False)
        return cls(
            keys={cap: os.environ.get(var, "").strip() for cap, var in KEY_VARS.items()},
            base_url=os.environ.get("BODHAN_BASE_URL", BASE_URL).rstrip("/"),
            timeout_s=_float_env("BODHAN_TIMEOUT_S", 120.0),
            max_concurrency=max(1, int(_float_env("BODHAN_MAX_CONCURRENCY", 6))),
            cache_dir=Path(os.environ.get("BODHAN_CACHE_DIR", str(Path(".cache") / "bodhan"))),
        )

    def key_for(self, capability: Capability) -> str:
        key = self.keys.get(capability, "")
        if not key:
            var = KEY_VARS[capability]
            raise ToolError(
                "missing_configuration",
                f"{var} is not set, so the {MODEL_IDS[capability]} model cannot be called.",
                f"Add {var}=<your key> to .env or the environment. Keys are issued per model at "
                "https://console.bodhan.ai.",
            )
        return key
