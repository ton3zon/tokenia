"""OpenAI-style errors: {"error": {"message", "type", "param", "code"}}."""

from __future__ import annotations

import traceback
from typing import Any


class ApiError(Exception):
    def __init__(
        self,
        status: int,
        message: str,
        type: str = "invalid_request_error",
        param: str | None = None,
        code: str | None = None,
        extra: dict[str, Any] | None = None,
    ):
        super().__init__(message)
        self.extra = extra or {}
        self.status = status
        self.message = message
        self.type = type
        self.param = param
        self.code = code

    def body(self) -> dict[str, Any]:
        return {"error": {"message": self.message, "type": self.type, "param": self.param, "code": self.code,
                          **self.extra}}


def bad_request(message: str, param: str | None = None) -> ApiError:
    return ApiError(400, message, "invalid_request_error", param)


def not_found(message: str) -> ApiError:
    return ApiError(404, message, "not_found_error")


def conflict(message: str, code: str | None = None) -> ApiError:
    return ApiError(409, message, "conflict_error", code=code)


def crash_report(exc: BaseException) -> str:
    """An exception for the log: its type and where it happened, not its message (which may quote
    a prompt or an answer: those never go in the log)."""
    frames = traceback.extract_tb(exc.__traceback__)
    return type(exc).__name__ + "".join(f"\n  {f.filename}:{f.lineno} in {f.name}" for f in frames)

