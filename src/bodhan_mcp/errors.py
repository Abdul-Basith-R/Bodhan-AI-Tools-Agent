"""Typed, actionable errors shared by every tool.

Every failure a caller can see is a ToolError with a stable `code`, a plain message, and a `hint`
that says what to do next. Tools never let other exceptions escape to an MCP client.
"""
from __future__ import annotations

from typing import Any, Literal

ErrorCode = Literal[
    "invalid_input",          # an argument is missing, malformed or out of range
    "file_not_found",         # a path does not exist
    "path_not_allowed",       # a path is outside the allowed folders
    "unsupported_media",      # file type or container the tools cannot read
    "unsupported_language",   # no Bodhan model supports this language at all
    "unsupported_capability", # the language exists, but not for this operation (e.g. translate Bhojpuri)
    "missing_configuration",  # an API key or binary is not configured
    "authentication_failed",  # Bodhan rejected the key
    "rate_limited",           # 429 after retries: request rate, parallelism or account budget
    "budget_exceeded",        # the run's --max-cost-inr would be exceeded
    "timeout",                # a call took longer than its limit (it may still have been billed)
    "upstream_error",         # Bodhan returned 5xx or an unexpected status
    "invalid_response",       # Bodhan returned something we could not parse
    "truncated_output",       # output was cut off even after splitting the input
    "media_error",            # ffmpeg, PDF rendering or image decoding failed
    "verification_failed",    # an output failed its quality check
    "internal_error",         # a bug in this server; message carries the detail
]

RETRYABLE: frozenset[str] = frozenset({"rate_limited", "timeout", "upstream_error"})


class ToolError(Exception):
    """An expected failure with a stable code and an actionable hint."""

    def __init__(
        self,
        code: ErrorCode,
        message: str,
        hint: str = "",
        *,
        retryable: bool | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.hint = hint
        self.retryable = code in RETRYABLE if retryable is None else retryable
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "code": self.code,
            "message": self.message,
            "hint": self.hint,
            "retryable": self.retryable,
        }
        if self.details:
            out["details"] = self.details
        return out

    def __repr__(self) -> str:
        return f"ToolError({self.code!r}, {self.message!r})"
