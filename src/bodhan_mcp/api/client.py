"""The single door to the Bodhan API.

Every model call goes through `BodhanClient._call`, which in order:
1. returns a cached response if this exact input was sent before (cost 0);
2. reserves the estimated cost against the budget, refusing before any request if it won't fit;
3. sends the request under a concurrency limit, retrying 429 / 5xx / network errors with
   exponential backoff and jitter (honouring Retry-After), never retrying other 4xx;
4. maps Bodhan errors to typed ToolErrors, settles the actual cost and stores the response.

Every call, cached or not, failed or not, is reported to listeners with what went in and what came
back (text in full; audio and images as size, duration and hash), which is how the agent writes
bodhan_calls.jsonl.

A circuit breaker sits in front of step 2: after `breaker_failures` consecutive calls to one model
fail (outage, timeouts, rate limit that retries did not clear) or a key is rejected, that model
fails fast for `breaker_cooldown_s` instead of each later call burning retries, time and steps.
"""
from __future__ import annotations

import base64
import hashlib
import json
import logging
import random
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import httpx

from bodhan_mcp import config
from bodhan_mcp.api.cache import DiskCache, cache_key
from bodhan_mcp.api.ledger import CostLedger, estimate_inr
from bodhan_mcp.config import Capability, Settings
from bodhan_mcp.errors import ToolError

log = logging.getLogger("bodhan_mcp.api.client")

Listener = Callable[[dict[str, Any]], None]


@dataclass
class CallResult:
    data: Any               # parsed dict, or WAV bytes for speech
    cost_inr: float
    cached: bool
    latency_ms: int
    request_id: str | None = None


def _json_from(blob: bytes, what: str) -> dict[str, Any]:
    try:
        data = json.loads(blob.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ToolError("invalid_response", f"{what} returned a body that is not JSON.",
                        "Retry later; if it persists the API may have changed.") from exc
    if not isinstance(data, dict):
        raise ToolError("invalid_response", f"{what} returned unexpected JSON.", "Retry later.")
    return data


def _parse_transcription(blob: bytes) -> dict[str, Any]:
    data = _json_from(blob, "Indic-Transcribe")
    if not isinstance(data.get("text"), str):
        raise ToolError("invalid_response", "Indic-Transcribe response has no 'text' field.",
                        "Retry later.")
    return {"text": data["text"]}


def _parse_chat(blob: bytes, what: str) -> dict[str, Any]:
    data = _json_from(blob, what)
    try:
        choice = data["choices"][0]
        content = choice["message"]["content"] or ""
    except (KeyError, IndexError, TypeError) as exc:
        raise ToolError("invalid_response", f"{what} response has no choices[0].message.content.",
                        "Retry later.") from exc
    return {
        "content": content,
        "finish_reason": choice.get("finish_reason"),
        "truncated": bool(data.get("truncated")) or choice.get("finish_reason") == "length",
        "usage": data.get("usage") or {},
        "blocks": data.get("blocks") or [],
    }


def _blob_info(data: bytes, **extra: Any) -> dict[str, Any]:
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()[:16], **extra}


def _wav_seconds(blob: bytes) -> float | None:
    try:
        from bodhan_mcp.formats.media import wav_duration

        return round(wav_duration(blob), 2)
    except Exception:
        return None


def _parse_wav(blob: bytes) -> bytes:
    if not blob.startswith(b"RIFF"):
        raise ToolError("invalid_response", "Indic-Speak did not return WAV audio.", "Retry later.")
    return blob


class BodhanClient:
    def __init__(
        self,
        settings: Settings,
        cache: DiskCache | None = None,
        ledger: CostLedger | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.settings = settings
        self.cache = cache or DiskCache(settings.cache_dir)
        self.ledger = ledger or CostLedger(None)
        self._http = httpx.Client(base_url=settings.base_url, timeout=settings.timeout_s,
                                  transport=transport)
        self._sem = threading.BoundedSemaphore(settings.max_concurrency)
        self.listeners: list[Listener] = []
        self._breaker_lock = threading.Lock()
        self._failures: dict[str, int] = {}
        self._open_until: dict[str, tuple[float, str]] = {}

    def close(self) -> None:
        self._http.close()

    # ---- public model calls ---------------------------------------------------------------
    def transcribe(self, wav: bytes, language: str | None, seconds: float) -> CallResult:
        params = {"language": language or "auto"}
        form = {"model": config.MODEL_IDS["transcribe"], **({"language": language} if language else {})}
        return self._call(
            "transcribe", params, wav,
            estimate=estimate_inr("transcribe", seconds=seconds),
            send=lambda: self._http.post(config.ROUTES["transcribe"], headers=self._auth("transcribe"),
                                         data=form, files={"file": ("audio.wav", wav, "audio/wav")}),
            parse=_parse_transcription,
            actual=lambda _d: estimate_inr("transcribe", seconds=seconds),
            sent={"language": language or "auto", "audio": _blob_info(wav, seconds=round(seconds, 2))},
            got=lambda d: {"text": d["text"]},
        )

    def translate(self, text: str, target: str, script: str = "native",
                  max_output_tokens: int | None = None) -> CallResult:
        params = {"target_language": target, "script": script, "max_output_tokens": max_output_tokens}
        body: dict[str, Any] = {
            "model": config.MODEL_IDS["translate"],
            "target_language": target,
            "messages": [{"role": "user", "content": text}],
        }
        if script != "native":
            body["script"] = script
        if max_output_tokens:
            body["max_output_tokens"] = max_output_tokens
        est_tokens = int(len(text) * 1.5) + 32
        return self._call(
            "translate", params, text,
            estimate=estimate_inr("translate", out_tokens=est_tokens),
            send=lambda: self._http.post(config.ROUTES["translate"], headers=self._auth("translate"),
                                         json=body),
            parse=lambda b: _parse_chat(b, "Indic-Translate"),
            actual=lambda d: estimate_inr(
                "translate", out_tokens=int(d["usage"].get("completion_tokens") or est_tokens)),
            sent={"target_language": target, "script": script, "text": text},
            got=lambda d: {"text": d["content"], "finish_reason": d["finish_reason"], "truncated": d["truncated"],
                           "usage": d["usage"]},
        )

    def speak(self, text: str, voice: str, lang: str, style: str | None = None) -> CallResult:
        instructions = json.dumps({"lang": lang, **({"style": style} if style else {})},
                                  ensure_ascii=False)
        body = {"model": config.MODEL_IDS["speak"], "input": text, "voice": voice,
                "instructions": instructions}
        cost = estimate_inr("speak", chars=len(text))
        return self._call(
            "speak", {"voice": voice, "lang": lang, "style": style}, text,
            estimate=cost,
            send=lambda: self._http.post(config.ROUTES["speak"], headers=self._auth("speak"), json=body),
            parse=_parse_wav,
            actual=lambda _d: cost,
            sent={"voice": voice, "lang": lang, "style": style, "text": text},
            got=lambda d: {"audio": _blob_info(d, seconds=_wav_seconds(d))},
        )

    def ocr(self, image: bytes, mime: str = "image/png", table_format: str = "markdown",
            max_tokens: int | None = None) -> CallResult:
        uri = f"data:{mime};base64,{base64.b64encode(image).decode('ascii')}"
        body: dict[str, Any] = {
            "model": config.MODEL_IDS["ocr"],
            "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": uri}}]}],
            "table_format": table_format,
        }
        if max_tokens:
            body["max_tokens"] = max_tokens
        cost = estimate_inr("ocr", images=1)
        return self._call(
            "ocr", {"table_format": table_format, "max_tokens": max_tokens}, image,
            estimate=cost,
            send=lambda: self._http.post(config.ROUTES["ocr"], headers=self._auth("ocr"), json=body),
            parse=lambda b: _parse_chat(b, "Indic-OCR"),
            actual=lambda _d: cost,
            sent={"image": _blob_info(image, mime=mime), "table_format": table_format, "max_tokens": max_tokens},
            got=lambda d: {"text": d["content"], "blocks": len(d["blocks"]), "finish_reason": d["finish_reason"]},
        )

    def is_cached(self, capability: Capability, params: dict[str, Any], payload: bytes | str) -> bool:
        """True if this exact call is already cached (and so free). Used for up-front cost checks."""
        key = cache_key(config.MODEL_IDS[capability], config.ROUTES[capability], params, payload)
        return self.cache.get(key) is not None

    # ---- internals -----------------------------------------------------------------------
    def _auth(self, capability: Capability) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.settings.key_for(capability)}"}

    def _notify(self, record: dict[str, Any]) -> None:
        for fn in list(self.listeners):
            try:
                fn(record)
            except Exception:  # a listener must never break a model call
                log.exception("call listener failed")

    def _call(self, capability: Capability, params: dict[str, Any], payload: bytes | str, *,
              estimate: float, send: Callable[[], httpx.Response], parse: Callable[[bytes], Any],
              actual: Callable[[Any], float], sent: dict[str, Any] | None = None,
              got: Callable[[Any], dict[str, Any]] | None = None) -> CallResult:
        model = config.MODEL_IDS[capability]
        key = cache_key(model, config.ROUTES[capability], params, payload)
        started = time.monotonic()
        call_id = uuid.uuid4().hex[:12]
        io = {"call_id": call_id, "model": model, "input": sent or {}}

        def output(data: Any) -> dict[str, Any]:
            try:
                return got(data) if got else {}
            except Exception:  # describing a response must never break the call
                return {}

        def from_cache() -> CallResult | None:
            blob = self.cache.get(key)
            if blob is None:
                return None
            self.cache.record_hit(estimate)
            result = CallResult(parse(blob), 0.0, True, int((time.monotonic() - started) * 1000))
            self._notify({"capability": capability, "cached": True, "cost_inr": 0.0,
                          "avoided_inr": round(estimate, 5), "latency_ms": result.latency_ms,
                          **io, "output": output(result.data)})
            return result

        hit = from_cache()
        if hit:
            return hit
        with self.cache.lock_for(key):
            hit = from_cache()  # another thread may have just fetched it
            if hit:
                return hit
            self.settings.key_for(capability)  # fail fast on a missing key, before reserving
            self._check_breaker(capability)
            reservation = self.ledger.reserve(capability, estimate)
            try:
                resp = self._send(capability, send)
                data = parse(resp.content)
            except ToolError as err:
                # A timeout may still have been billed: count the estimate rather than nothing.
                if err.code == "timeout":
                    self.ledger.settle(reservation, estimate)
                else:
                    self.ledger.release(reservation)
                self._record_outcome(capability, err)
                self._notify({"capability": capability, "cached": False, "cost_inr": 0.0,
                              "latency_ms": int((time.monotonic() - started) * 1000), **io,
                              "error": {"code": err.code, "message": err.message[:500]}})
                raise
            except Exception:
                self.ledger.release(reservation)
                raise
            self._record_outcome(capability, None)
            cost = actual(data)
            self.ledger.settle(reservation, cost)
            self.cache.record_miss()
            if not (capability == "translate" and not str(data.get("content", "")).strip()):
                self.cache.put(key, resp.content)  # an empty translation is a glitch: never replay it
            latency = int((time.monotonic() - started) * 1000)
            request_id = resp.headers.get("x-request-id")
            self._notify({"capability": capability, "cached": False, "cost_inr": round(cost, 5),
                          "latency_ms": latency, "request_id": request_id, **io, "output": output(data)})
            return CallResult(data, cost, False, latency, request_id)

    def _check_breaker(self, capability: Capability) -> None:
        with self._breaker_lock:
            until, reason = self._open_until.get(capability, (0.0, ""))
            if time.monotonic() < until:
                raise ToolError(
                    "upstream_error",
                    f"{config.MODEL_IDS[capability]} is treated as unavailable for now: {reason}",
                    "Do not call it again in this run. Finish with what was completed and report the outage.",
                    retryable=False, details={"circuit_open": True},
                )
            if until:  # cool-down over: let one trial call through
                self._open_until.pop(capability, None)
                self._failures[capability] = self.settings.breaker_failures - 1

    def _record_outcome(self, capability: Capability, err: ToolError | None) -> None:
        with self._breaker_lock:
            if err is None:
                self._failures[capability] = 0
                return
            if err.code == "authentication_failed":
                self._open_until[capability] = (time.monotonic() + self.settings.breaker_cooldown_s,
                                                "its API key was rejected")
                return
            if err.code not in ("upstream_error", "timeout", "rate_limited", "invalid_response"):
                return  # a bad input says nothing about the service's health
            self._failures[capability] = self._failures.get(capability, 0) + 1
            if self._failures[capability] >= self.settings.breaker_failures:
                self._open_until[capability] = (time.monotonic() + self.settings.breaker_cooldown_s,
                                                f"{self._failures[capability]} calls in a row failed "
                                                f"(last: {err.code})")
                log.warning("%s marked unavailable: %s", capability, err.message)

    def _send(self, capability: Capability, send: Callable[[], httpx.Response]) -> httpx.Response:
        # Bodhan's limit is per minute (about 120 requests per key), so a 429 needs a longer wait than
        # a 5xx blip: up to 6 attempts, 3 s doubling to 30 s, unless the server says how long.
        max_retries = self.settings.max_retries
        timeouts = 0
        attempt = 0
        while True:
            retry_after: float | None = None
            try:
                with self._sem:
                    resp = send()
            except httpx.TimeoutException:
                timeouts += 1
                err = ToolError(
                    "timeout",
                    f"{config.MODEL_IDS[capability]} did not answer within {self.settings.timeout_s:.0f} s.",
                    "The call may still have been billed. Retry with a smaller input or later.",
                    retryable=timeouts < 2,  # retry a timeout once at most
                )
            except httpx.TransportError as exc:
                err = ToolError("upstream_error", f"Could not reach the Bodhan API: {exc}",
                                "Check the network connection and retry.", retryable=True)
            else:
                if resp.status_code < 400:
                    return resp
                err = self._map_error(capability, resp)
                ra = resp.headers.get("retry-after")
                if ra:
                    try:
                        retry_after = min(30.0, float(ra))
                    except ValueError:
                        retry_after = None
            limit = max(max_retries, 5) if err.code == "rate_limited" else max_retries
            if not err.retryable or attempt >= limit:
                raise err
            if retry_after is not None:
                delay = retry_after
            elif err.code == "rate_limited":
                delay = min(30.0, 3.0 * 2 ** attempt)
            else:
                delay = min(8.0, 0.6 * 2 ** attempt)
            delay += random.uniform(0, 0.4)
            log.warning("%s attempt %d failed (%s); retrying in %.1f s", capability, attempt + 1,
                        err.code, delay)
            time.sleep(delay)
            attempt += 1

    def _map_error(self, capability: Capability, resp: httpx.Response) -> ToolError:
        status = resp.status_code
        try:
            body = resp.json()
        except ValueError:
            body = {}
        err = body.get("error") if isinstance(body, dict) else None
        err = err if isinstance(err, dict) else {}
        vendor_code = str(err.get("code") or "")
        detail = body.get("detail") if isinstance(body, dict) else None
        message = str(err.get("message") or detail or resp.text[:300] or f"HTTP {status}")
        details = {"http_status": status, "vendor_code": vendor_code or None,
                   "request_id": err.get("request_id") or resp.headers.get("x-request-id")}
        model = config.MODEL_IDS[capability]

        if status in (401, 403):
            var = config.KEY_VARS[capability]
            return ToolError("authentication_failed", f"Bodhan rejected the key for {model}: {message}",
                             f"Check {var}. Each model has its own key; a key for another model "
                             "will not work here.", retryable=False, details=details)
        if status == 429:
            return ToolError("rate_limited", f"{model} is rate limited: {message}",
                             "Bodhan allows about 10 parallel requests per key. If this persists, the "
                             "account credit may be exhausted.", retryable=True, details=details)
        # Live API (6 Dec): unsupported targets come back as HTTP 400 with code "400" and the reason
        # only in the message, e.g. "unsupported language 'fr'; supported: as, bn, ...".
        if vendor_code == "unsupported_language" or "unsupported language" in message.lower():
            return ToolError("unsupported_language", f"{model}: {message}",
                             "Call check_language_support to see what each model supports.",
                             retryable=False, details=details)
        if vendor_code in ("invalid_script", "unsupported_script_for_language"):
            return ToolError("invalid_input", f"{model}: {message}",
                             "Use script='native' for this language.", retryable=False, details=details)
        if status == 413 or vendor_code == "payload_too_large":
            return ToolError("invalid_input", f"{model}: input too large ({message})",
                             "Split the input into smaller pieces.", retryable=False, details=details)
        if status == 415:
            return ToolError("unsupported_media", f"{model} could not read the audio: {message}",
                             "Convert the file to WAV, FLAC, OGG or MP3.", retryable=False, details=details)
        if capability == "ocr" and status == 502:
            text = f"{message} {detail or ''}".lower()
            if "token" in text:
                return ToolError("truncated_output", "An OCR block exceeded max_tokens.",
                                 "Retry the page with a higher max_tokens.", retryable=False,
                                 details={**details, "ocr_reason": "max_tokens"})
            if "decod" in text:
                return ToolError("unsupported_media", "Indic-OCR could not decode the image.",
                                 "Send a valid PNG or JPEG of the whole page.", retryable=False,
                                 details=details)
        if status in (400, 422):
            return ToolError("invalid_input", f"{model} rejected the request: {message}",
                             "Fix the argument named in the message.", retryable=False, details=details)
        if status == 404:
            return ToolError("upstream_error", f"{model} route not found (404): {message}",
                             "The Bodhan API route may have changed.", retryable=False, details=details)
        if status >= 500:
            return ToolError("upstream_error", f"{model} failed upstream (HTTP {status}): {message}",
                             "Temporary server error; retry later.", retryable=True, details=details)
        return ToolError("upstream_error", f"{model} returned HTTP {status}: {message}",
                         "Unexpected response.", retryable=False, details=details)
