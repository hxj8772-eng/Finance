"""Bounded retry with exponential backoff for transient LLM failures.

Background: long-running benchmark workloads (FinanceBench: ~1200 grader calls
per pipeline run) reliably surface transient OpenAI hiccups — connection
resets, rate-limit bursts, momentary 5xx — that without retry get silently
swallowed by `try/except` blocks in our nodes and turn into false-refusals.

This module provides a tiny `retry_llm_call(fn, ...)` wrapper that:
  - retries only on a curated allowlist of transient exception types/messages
  - uses bounded exponential backoff (default: 3 attempts at 2s/4s/8s)
  - re-raises (not swallows) on permanent failure so the caller can choose
    its own degradation behavior
  - logs each retry at WARNING so observability stays intact

Usage:
    from src.services.llm_retry import retry_llm_call

    def _grader_call() -> GradeResult:
        return structured_llm.invoke([HumanMessage(content=prompt)])

    result = retry_llm_call(_grader_call, label="grader chunk 3")
"""

from __future__ import annotations

import logging
import time
from typing import Callable, TypeVar

T = TypeVar("T")

logger = logging.getLogger(__name__)

# 默认重试策略，根据 OpenAI Tier 1 的突发请求表现调整（大多数暂时性故障会在前 2–4 秒内恢复）。
DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_BACKOFF_SECONDS = (2.0, 4.0, 8.0)

# 标记暂时性异常的字符串片段（不区分大小写）。这里匹配 str(exc)，而不是异常类型，
# 因此无论错误由哪个客户端库包装都能识别（httpx、openai、langchain 暴露错误的方式略有不同）。
_TRANSIENT_MARKERS = (
    "connection error",
    "connection reset",
    "connection aborted",
    "connection refused",
    "connectionerror",
    "remote disconnected",
    "remoteprotocolerror",
    "read timeout",
    "readtimeout",
    "request timed out",
    "timed out",
    "timeout",
    "rate limit",
    "ratelimit",
    "rate_limit",
    "429",
    "500 server error",
    "502 bad gateway",
    "503 service unavailable",
    "504 gateway timeout",
    "internal server error",
    "service unavailable",
    "gateway timeout",
    "ssl",
    "eof occurred",
    "broken pipe",
    "apiconnectionerror",
    "apitimeouterror",
)


def is_transient_error(exc: BaseException) -> bool:
    """Return True if the exception looks like a retryable transient failure."""
    msg = (str(exc) or "").lower()
    type_name = type(exc).__name__.lower()
    if any(m in msg for m in _TRANSIENT_MARKERS):
        return True
    if any(m in type_name for m in ("timeout", "connection", "ratelimit", "apierror")):
        return True
    return False


def retry_llm_call(
    fn: Callable[[], T],
    *,
    label: str = "llm call",
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    backoff_seconds: tuple[float, ...] = DEFAULT_BACKOFF_SECONDS,
) -> T:
    """Call `fn()` with bounded retry-on-transient-failure.

    Args:
        fn: Zero-arg callable that performs the LLM invocation. Must be safe
            to call repeatedly (no externally-visible side-effects between
            attempts).
        label: Short human-readable identifier used in retry log lines, so
            ops can distinguish "grader chunk 3" retries from "query rewriter"
            retries.
        max_attempts: Total attempts including the first call.
        backoff_seconds: Per-retry sleep durations. If shorter than
            `max_attempts - 1`, the last value repeats.

    Returns:
        Whatever `fn()` returns on success.

    Raises:
        The original exception if all attempts fail, OR a non-transient
        exception immediately on first occurrence.
    """
    last_exc: BaseException | None = None
    for attempt in range(max_attempts):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if not is_transient_error(exc):
                # 永久性故障，不要浪费时间重试。
                raise
            if attempt >= max_attempts - 1:
                # 重试次数已用尽。
                logger.warning(
                    f"{label}: transient failure on attempt {attempt + 1}/{max_attempts}, "
                    f"giving up: {type(exc).__name__}: {str(exc)[:200]}"
                )
                raise
            delay = backoff_seconds[min(attempt, len(backoff_seconds) - 1)]
            logger.warning(
                f"{label}: transient failure on attempt {attempt + 1}/{max_attempts}, "
                f"retrying in {delay:.1f}s: {type(exc).__name__}: {str(exc)[:200]}"
            )
            time.sleep(delay)
    # 防御性兜底：循环理论上应始终 return 或 raise。
    if last_exc:
        raise last_exc
    raise RuntimeError(f"{label}: retry loop exited without returning or raising")
