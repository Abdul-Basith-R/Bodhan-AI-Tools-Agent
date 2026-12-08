"""A fake Bodhan API for tests: no keys, no network, the same response shapes as the live API.

- translation: chat.completion with choices[0].message.content and usage.completion_tokens
- speech: raw WAV (24 kHz mono PCM16) whose length grows with the text
- transcription: {"text": ...}; audio produced by the fake TTS transcribes back to its text
- OCR: chat.completion plus top-level blocks[]
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any

import httpx
import numpy as np

from bodhan_mcp.formats.media import wav_bytes

FAKE_SCRIPT_LETTER = {"hi": "क", "mr": "क", "ne": "क", "ta": "த", "bn": "ব", "te": "త", "kn": "ಕ",
                      "ml": "ക", "gu": "ક", "pa": "ਕ", "or": "କ", "ur": "ک", "as": "ব"}


# Ten real consonants per script, so fake output looks like text (one letter repeated 8 times in a
# row would rightly be treated as transcriber noise).
FAKE_SCRIPT_LETTERS = {
    "hi": "कखगघचछजझटठ", "mr": "कखगघचछजझटठ", "ne": "कखगघचछजझटठ", "ta": "கஙசஞடணதநபம",
    "bn": "কখগঘচছজঝটঠ", "as": "কখগঘচছজঝটঠ", "te": "కఖగఘచఛజఝటఠ", "kn": "ಕಖಗಘಚಛಜಝಟಠ",
    "ml": "കഖഗഘചഛജഝടഠ", "gu": "કખગઘચછજઝટઠ", "pa": "ਕਖਗਘਚਛਜਝਟਠ", "or": "କଖଗଘଚଛଜଝଟଠ", "ur": "بتثجحخدذرز",
}


def fake_translate(text: str, target: str) -> str:
    """Deterministic stand-in: Latin letters become target-script letters; digits, pipes,
    Markdown and $...$ maths are kept, so structure checks behave like the real model."""
    if target == "en":
        return re.sub(r"[^\x00-\x7f.]+", "word", text.replace("\u0964", "."))
    letters = FAKE_SCRIPT_LETTERS.get(target, FAKE_SCRIPT_LETTERS["hi"])
    parts = re.split(r"(\$[^$]+\$)", text)
    return "".join(p if p.startswith("$") else
                   re.sub(r"[A-Za-z]", lambda m: letters[ord(m.group(0).lower()) % 10], p) for p in parts)


class FakeBodhan:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.fail_queue: list[tuple[int, dict[str, Any]]] = []
        self.spoken_wavs: list[tuple[bytes, str]] = []  # audio the fake TTS made, and its text
        self.transcripts: list[str] = []         # canned answers for audio the fake did not make
        self.ocr_pages: list[str] = []
        self.corrupt_tts: set[str] = set()       # texts whose audio "repeats" when transcribed
        self.truncate_over_chars: int | None = None
        self.translation_overrides: dict[str, str] = {}  # exact source text -> what the fake returns
        self.noise_for_unknown_audio = False   # Indic-Transcribe's live failure: one character, repeated
        self.translate_inputs: list[str] = []  # exactly what was sent to Indic-Translate

    # -- helpers --
    def count(self, route: str) -> int:
        return sum(1 for c in self.calls if c["route"] == route)

    def _wav_for(self, text: str) -> bytes:
        seconds = max(0.4, len(text) / 14.0)  # ~14 chars/s, like real Indic speech
        n = int(24_000 * seconds)
        t = np.arange(n) / 24_000
        seed = int(hashlib.sha256(text.encode()).hexdigest()[:6], 16)
        samples = (3000 * np.sin(2 * np.pi * (200 + seed % 300) * t)).astype("<i2")
        return wav_bytes(samples, 24_000)

    # -- transport --
    def handler(self, request: httpx.Request) -> httpx.Response:
        route = request.url.path
        self.calls.append({"route": route, "headers": dict(request.headers)})
        if self.fail_queue:
            status, body = self.fail_queue.pop(0)
            return httpx.Response(status, json=body)
        if route == "/v1/audio/speech":
            body = json.loads(request.content)
            wav = self._wav_for(body["input"])
            self.spoken_wavs.append((wav, body["input"]))
            return httpx.Response(200, content=wav, headers={"content-type": "audio/wav"})
        if route == "/v1/audio/transcriptions":
            raw = request.content
            text = next((spoken for wav, spoken in self.spoken_wavs if wav in raw), None)
            if text is not None and text in self.corrupt_tts:
                words = text.split()
                text = " ".join(words + words[-4:])  # a repeated tail
            if text is None:
                if self.transcripts:
                    text = self.transcripts.pop(0)
                elif self.noise_for_unknown_audio:
                    text = "\u0b44" * 300
                else:
                    text = "fake transcript"
            return httpx.Response(200, json={"text": text})
        if route == "/v1/chat/completions":
            body = json.loads(request.content)
            if body["model"] == "indic-translate":
                target = body["target_language"]
                if target not in FAKE_SCRIPT_LETTER and target != "en":
                    return httpx.Response(400, json={"error": {
                        "message": f"Unsupported target_language: {target}",
                        "code": "unsupported_language", "request_id": "req-x"}})
                text = body["messages"][0]["content"]
                self.translate_inputs.append(text)
                out = self.translation_overrides.get(text.strip(), None)
                out = fake_translate(text, target) if out is None else out
                finish = "stop"
                if self.truncate_over_chars and len(text) > self.truncate_over_chars:
                    out, finish = out[: len(out) // 2], "length"
                return httpx.Response(200, json={
                    "id": "x", "object": "chat.completion", "model": "indic-translate",
                    "choices": [{"index": 0, "finish_reason": finish,
                                 "message": {"role": "assistant", "content": out}}],
                    "usage": {"prompt_tokens": len(text) // 3, "completion_tokens": len(out) // 3,
                              "total_tokens": len(text) // 3 + len(out) // 3}})
            if body["model"] == "indic-ocr":
                page = self.ocr_pages.pop(0) if self.ocr_pages else "Fake page text 42."
                blocks = [{"order": 0, "label": "Header", "type": "text", "conf": 0.9,
                           "bbox_xyxy": [0, 0, 10, 10], "text": "Running header"},
                          {"order": 1, "label": "Paragraph", "type": "text", "conf": 0.95,
                           "bbox_xyxy": [0, 20, 10, 30], "text": page}]
                return httpx.Response(200, json={
                    "id": "o", "object": "chat.completion", "model": "indic-ocr",
                    "choices": [{"index": 0, "finish_reason": "stop",
                                 "message": {"role": "assistant", "content": f"Running header\n\n{page}"}}],
                    "usage": {"completion_tokens": 20}, "blocks": blocks})
        return httpx.Response(404, json={"detail": "Not Found"})
