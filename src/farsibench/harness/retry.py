"""Shared retry helper with exponential backoff."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")

_NON_RETRYABLE = ("invalid_request_error", "authentication_error", "invalid_api_key")


def retry(fn: Callable[[], T], attempts: int = 3) -> T:
    """Call fn with exponential backoff. Skips retry for non-transient errors.

    Args:
        fn: Zero-argument callable to execute.
        attempts: Maximum number of attempts.

    Returns:
        The return value of fn.

    Raises:
        RuntimeError: If all attempts fail.
    """
    last_error: Exception | None = None

    for attempt in range(attempts):
        try:
            return fn()
        except Exception as exc:
            last_error = exc
            err_str = str(exc).lower()
            if any(code in err_str for code in _NON_RETRYABLE):
                break
            if attempt == attempts - 1:
                break
            time.sleep(0.5 * (2**attempt))

    raise RuntimeError(f"Failed after {attempts} attempts: {last_error}") from last_error
