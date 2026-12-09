"""Gemini adapter for one serving request.

The notebook batch loop retried 5 times, slept 20 seconds on HTTP 429, and
slept 5 seconds on every other error. This module does not do that.

Serving policy in use:
- timeout 30 seconds, the notebook ``HttpOptions(timeout=30000)``
- one try plus at most 3 retries on a timeout or HTTP 429, 500, or 503
- each attempt acquires the shared rate limit immediately before the SDK call
- between retries, wait an exponential backoff with jitter, and at least as
  long as a numeric or HTTP-date ``Retry-After`` (capped at 60 seconds)
- ``generate_content(model=..., contents=prompt)`` with no temperature and no
  other generation config
- when the retries are exhausted, raise ``GeminiRequestError`` with the status
  code and the attempt count; do not invent a label
- that failure is logged with the HTTP status, the exception class, the retry
  count, and ``Retry-After`` when the header was present; the prompt and the
  API key are not logged
- a failed attempt still consumes its limiter slot and its daily-gate slot

The process shares one limiter for this quota: at most 15 starts in any 60
seconds, and at least 4.1 seconds between starts. Fourteen gaps of 4.1 seconds
place the fifteenth start 57.4 seconds after the first, inside the window.
This only paces one process. It does not see another notebook or app on the
same key, does not enforce token quotas, and does not prevent every HTTP 429.
The model and API key are never swapped to avoid a limit.

``RAG_DAILY_LIMIT`` is a separate gate in front of this limiter. It counts
Gemini calls in this process and, when the count reaches the limit, rejects
the call until 00:00 UTC without taking a limiter slot. A blank or missing
value leaves the gate open. A live answer that never calls Gemini does not
count. The gate resets when the UTC date changes and when the process
restarts. A retry that cannot reserve the daily gate stops and raises the
upstream request error instead of hiding it.

``RAG_DAILY_LLM_CAP`` is the demo cost backstop. It counts one call per
``generate()`` for the Asia/Ho_Chi_Minh day, so retries of that call do not
count again. A missing or blank value means 200. ``off`` leaves the gate
open. The count is in memory and a process restart clears it. A retrieval
floor that returns before ``generate()`` does not count. Over the cap the
call raises ``LlmDailyCapError`` and the SDK is not called.
"""

from __future__ import annotations

import logging
import math
import os
import random
import re
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, time as datetime_time, timedelta, timezone
from zoneinfo import ZoneInfo
from typing import Literal

SERVING_TIMEOUT_MS = 30_000
SERVING_MAX_ATTEMPTS = 4
RETRY_BASE_SECONDS = 0.5
RETRY_AFTER_CAP_SECONDS = 60.0
_RETRY_STATUSES = frozenset({429, 500, 503})
DEFAULT_GENERATION_MODEL = "gemini-3.5-flash-lite"
QUOTA_MAX_REQUESTS = 15
QUOTA_WINDOW_SECONDS = 60.0
MIN_START_INTERVAL_SECONDS = 4.1


ErrorKind = Literal["timeout", "rate_limit", "other"]
_TIMEOUT_TYPES: tuple[type[BaseException], ...] | None = None
logger = logging.getLogger("rag.gemini")


class GeminiRequestError(RuntimeError):
    """The Gemini request failed. This is not a parsed label.

    ``kind`` is ``timeout``, ``rate_limit``, or ``other``. The message names
    the HTTP status when the SDK stored one. It does not contain a label, a
    URL, or the API key. The original SDK exception remains on ``__cause__``.
    """

    def __init__(
        self,
        message: str,
        *,
        kind: ErrorKind,
        status_code: int | None = None,
        attempts: int = 1,
        exception_type: str | None = None,
        retry_after: str | None = None,
    ) -> None:
        if kind not in ("timeout", "rate_limit", "other"):
            raise ValueError("kind must be timeout, rate_limit, or other")
        if isinstance(attempts, bool) or not isinstance(attempts, int) or attempts < 1:
            raise ValueError("attempts must be a positive integer")
        super().__init__(message)
        self.kind: ErrorKind = kind
        self.status_code = status_code
        self.attempts = attempts
        self.exception_type = exception_type
        self.retry_after = retry_after


def _timeout_types() -> tuple[type[BaseException], ...]:
    """Timeout classes that can be imported. A missing SDK module is skipped."""
    global _TIMEOUT_TYPES
    if _TIMEOUT_TYPES is not None:
        return _TIMEOUT_TYPES
    found: list[type[BaseException]] = [TimeoutError]
    for module_name, attr in (
        ("httpx", "TimeoutException"),
        ("httpx2", "TimeoutException"),
        ("google.genai._gaos.lib.compat_errors", "APITimeoutError"),
    ):
        try:
            module = __import__(module_name, fromlist=[attr])
        except Exception:
            continue
        candidate = getattr(module, attr, None)
        if isinstance(candidate, type) and issubclass(candidate, BaseException):
            found.append(candidate)
    _TIMEOUT_TYPES = tuple(found)
    return _TIMEOUT_TYPES


def _structured_status(exc: BaseException) -> int | None:
    """HTTP status on the exception, if the SDK stored one as an int.

    The installed ``google.genai.errors.APIError`` stores that number on
    ``code``. ``status`` is a string such as ``RESOURCE_EXHAUSTED`` and is
    not a status code. ``status_code`` is checked for other client shapes.
    """
    for name in ("code", "status_code"):
        if not hasattr(exc, name):
            continue
        value = getattr(exc, name)
        if isinstance(value, bool) or not isinstance(value, int):
            continue
        return value
    return None


def request_kind(exc: BaseException) -> ErrorKind:
    """Classify the original SDK exception. Timeout wins over a status code."""
    if isinstance(exc, _timeout_types()):
        return "timeout"
    status = _structured_status(exc)
    if status is not None:
        return "rate_limit" if status == 429 else "other"
    text = str(exc)
    if re.search(r"\b429\b", text) or "RESOURCE_EXHAUSTED" in text:
        return "rate_limit"
    return "other"


def _retryable(exc: BaseException) -> bool:
    """True for a timeout or HTTP 429, 500, or 503. Other 4xx stay put."""
    if request_kind(exc) in ("timeout", "rate_limit"):
        return True
    return _structured_status(exc) in _RETRY_STATUSES


def _exception_type_name(exc: BaseException) -> str:
    return f"{type(exc).__module__}.{type(exc).__qualname__}"


def _retry_after_for_log(exc: BaseException) -> str | None:
    """Retry-After when it is a number or an HTTP date. Anything else is ``present``."""
    raw = _header(exc, "Retry-After")
    if raw is None:
        return None
    text = " ".join(str(raw).split())
    if not text or len(text) > 80:
        return "present"
    try:
        value = float(text)
    except ValueError:
        value = None
    else:
        if math.isfinite(value) and value >= 0:
            return text
        return "present"
    try:
        from email.utils import parsedate_to_datetime

        when = parsedate_to_datetime(text)
    except (TypeError, ValueError, IndexError, OverflowError):
        when = None
    if when is not None:
        return text
    return "present"


def _log_gemini_failure(exc: BaseException, status: int | None, attempts: int) -> None:
    """Record the failure. The prompt and the API key stay out of this line."""
    retry_after = _retry_after_for_log(exc)
    logger.error(
        "Gemini request failed status=%s exception=%s retries=%s retry_after=%s",
        "-" if status is None else status,
        _exception_type_name(exc),
        attempts - 1,
        "-" if retry_after is None else retry_after,
    )


def _request_error(exc: BaseException, status: int | None, attempts: int) -> GeminiRequestError:
    if status is None:
        message = "Gemini request failed"
    else:
        message = f"Gemini request failed with status {status}"
    _log_gemini_failure(exc, status, attempts)
    return GeminiRequestError(
        message,
        kind=request_kind(exc),
        status_code=status,
        attempts=attempts,
        exception_type=_exception_type_name(exc),
        retry_after=_retry_after_for_log(exc),
    )


def _retry_after_seconds(exc: BaseException) -> float | None:
    """Seconds from a Retry-After header. Missing or unreadable means none."""
    raw = _header(exc, "Retry-After")
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        value = float(text)
    except ValueError:
        value = None
    else:
        if math.isfinite(value) and value >= 0:
            return min(value, RETRY_AFTER_CAP_SECONDS)
        return None
    try:
        from email.utils import parsedate_to_datetime

        when = parsedate_to_datetime(text)
    except (TypeError, ValueError, IndexError, OverflowError):
        return None
    if when is None:
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    delay = (when - datetime.now(timezone.utc)).total_seconds()
    if not math.isfinite(delay):
        return None
    if delay < 0:
        return 0.0
    return min(delay, RETRY_AFTER_CAP_SECONDS)


def _header(exc: BaseException, name: str) -> object | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) if response is not None else None
    if headers is None:
        headers = getattr(exc, "headers", None)
    if headers is None:
        return None
    getter = getattr(headers, "get", None)
    if not callable(getter):
        return None
    try:
        return getter(name)
    except Exception:
        return None


@dataclass(frozen=True)
class GenerationResult:
    """One completed Gemini call, including any retries that preceded it."""

    text: str
    rate_limit_wait_seconds: float
    generation_seconds: float
    attempts: int = 1


class GeminiRateLimiter:
    """Pace start times. Sleep happens outside the scheduling lock."""

    def __init__(
        self,
        *,
        min_interval: float = MIN_START_INTERVAL_SECONDS,
        max_requests: int = QUOTA_MAX_REQUESTS,
        window_seconds: float = QUOTA_WINDOW_SECONDS,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if min_interval < 0 or window_seconds <= 0:
            raise ValueError("rate limit intervals must be non-negative")
        if isinstance(max_requests, bool) or not isinstance(max_requests, int) or max_requests < 1:
            raise ValueError("max_requests must be a positive integer")
        self._min_interval = float(min_interval)
        self._max_requests = max_requests
        self._window_seconds = float(window_seconds)
        self._clock = clock
        self._sleep = sleep
        self._lock = threading.Lock()
        self._starts: deque[float] = deque()

    def bind_clock(
        self,
        clock: Callable[[], float],
        sleep: Callable[[float], None],
    ) -> None:
        with self._lock:
            self._clock = clock
            self._sleep = sleep

    def reset(self) -> None:
        with self._lock:
            self._starts.clear()

    def clock(self) -> float:
        return self._clock()

    def granted_times(self) -> list[float]:
        with self._lock:
            return list(self._starts)

    def scheduling_lock_is_held(self) -> bool:
        if self._lock.acquire(blocking=False):
            self._lock.release()
            return False
        return True

    def acquire(self) -> float:
        """Consume the next start slot. Return how long this caller waited."""
        waited = 0.0
        while True:
            with self._lock:
                now = self._clock()
                delay = self._earliest(now) - now
                if delay <= 1e-12:
                    self._starts.append(now)
                    return waited
            self._sleep(delay)
            waited += delay

    def _earliest(self, now: float) -> float:
        while self._starts and now - self._starts[0] >= self._window_seconds:
            self._starts.popleft()
        earliest = now
        if self._starts:
            earliest = max(earliest, self._starts[-1] + self._min_interval)
        if len(self._starts) >= self._max_requests:
            earliest = max(earliest, self._starts[0] + self._window_seconds)
        return earliest


_SHARED_LIMITER = GeminiRateLimiter()


def shared_gemini_limiter() -> GeminiRateLimiter:
    """The one limiter for this process. Adapters must not build another."""
    return _SHARED_LIMITER


class DailyLimitError(Exception):
    """The process daily cap rejected this Gemini call.

    ``retry_after_seconds`` is the whole seconds until 00:00 UTC. This is not
    a Gemini HTTP 429 and it does not consume a rate-limiter slot.
    """

    def __init__(self, retry_after_seconds: int) -> None:
        if (
            isinstance(retry_after_seconds, bool)
            or not isinstance(retry_after_seconds, int)
            or retry_after_seconds < 1
        ):
            raise ValueError("retry_after_seconds must be a positive integer")
        self.retry_after_seconds = retry_after_seconds
        super().__init__("daily limit reached")


class DailyLimitConfigError(RuntimeError):
    """``RAG_DAILY_LIMIT`` is set but is not a positive integer."""


def _as_utc(now: datetime) -> datetime:
    if now.tzinfo is None or now.tzinfo.utcoffset(now) is None:
        return now.replace(tzinfo=timezone.utc)
    return now.astimezone(timezone.utc)


def seconds_until_utc_midnight(now: datetime) -> int:
    """Whole seconds from ``now`` until the next 00:00 UTC. At least 1."""
    current = _as_utc(now)
    next_midnight = datetime.combine(
        current.date() + timedelta(days=1),
        datetime_time.min,
        tzinfo=timezone.utc,
    )
    remaining = (next_midnight - current).total_seconds()
    return max(1, math.ceil(remaining))


def configured_daily_limit(env: Mapping[str, str] | None = None) -> int | None:
    """Return the process cap, or ``None`` when the gate is off.

    Missing and blank values are off. Any other value must be a positive
    integer. The raw value is never included in the error.
    """
    source = os.environ if env is None else env
    raw = source.get("RAG_DAILY_LIMIT")
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise DailyLimitConfigError("RAG_DAILY_LIMIT must be a positive integer")
    text = raw.strip()
    if not text:
        return None
    if not text.isdigit() or int(text) < 1:
        raise DailyLimitConfigError("RAG_DAILY_LIMIT must be a positive integer")
    return int(text)


class DailyCallLimit:
    """Count Gemini calls for the UTC day. One instance per process."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._count = 0
        self._day = None
        self._now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)

    def bind_clock(self, now: Callable[[], datetime]) -> None:
        with self._lock:
            self._now = now

    def reset(self) -> None:
        with self._lock:
            self._count = 0
            self._day = None

    def reserve(self, limit: int | None) -> None:
        """Take one call, or raise :class:`DailyLimitError` before any slot.

        ``limit is None`` leaves the counter unchanged. The check and the
        increment share one lock. Callers must not hold the rate-limiter lock.
        """
        if limit is None:
            return
        with self._lock:
            now = _as_utc(self._now())
            day = now.date()
            if self._day != day:
                self._day = day
                self._count = 0
            if self._count >= limit:
                raise DailyLimitError(seconds_until_utc_midnight(now))
            self._count += 1


_SHARED_DAILY = DailyCallLimit()


def shared_daily_limit() -> DailyCallLimit:
    """The one daily gate for this process."""
    return _SHARED_DAILY


SAIGON = ZoneInfo("Asia/Ho_Chi_Minh")
DEFAULT_LLM_CAP = 200
LLM_CAP_DETAIL = "demo đã hết lượt hôm nay"


class LlmDailyCapError(Exception):
    """The demo's Saigon-day Gemini cap is full. The SDK was not called."""

    def __init__(self) -> None:
        super().__init__(LLM_CAP_DETAIL)


def _as_saigon(now: datetime) -> datetime:
    if now.tzinfo is None or now.tzinfo.utcoffset(now) is None:
        return now.replace(tzinfo=SAIGON)
    return now.astimezone(SAIGON)


def configured_llm_cap(env: Mapping[str, str] | None = None) -> int | None:
    """Return the demo cap. Missing and blank mean 200. ``off`` disables it.

    The raw value is never included in the error. This cap is the cost
    backstop for a public demo. The per-address hourly limit is only a
    throttle.
    """
    source = os.environ if env is None else env
    if "RAG_DAILY_LLM_CAP" not in source:
        return DEFAULT_LLM_CAP
    raw = source.get("RAG_DAILY_LLM_CAP")
    if not isinstance(raw, str):
        raise DailyLimitConfigError("RAG_DAILY_LLM_CAP must be a positive integer or off")
    text = raw.strip()
    if not text:
        return DEFAULT_LLM_CAP
    if text.lower() == "off":
        return None
    if not text.isdigit() or int(text) < 1:
        raise DailyLimitConfigError("RAG_DAILY_LLM_CAP must be a positive integer or off")
    return int(text)


class LlmDailyCap:
    """Count one Gemini call per question for the Asia/Ho_Chi_Minh day.

    The counter lives in this process. A restart clears it. ``reserve`` runs
    once per ``generate()``, before the SDK, so a retry does not take another
    slot and a rejected call does not reach Gemini.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._count = 0
        self._day = None
        self._now: Callable[[], datetime] = lambda: datetime.now(SAIGON)

    def bind_clock(self, now: Callable[[], datetime]) -> None:
        with self._lock:
            self._now = now

    def reset(self) -> None:
        with self._lock:
            self._count = 0
            self._day = None

    def count(self) -> int:
        with self._lock:
            return self._count

    def reserve(self, limit: int | None) -> None:
        """Take one call, or raise :class:`LlmDailyCapError` before the SDK."""
        if limit is None:
            return
        with self._lock:
            now = _as_saigon(self._now())
            day = now.date()
            if self._day != day:
                self._day = day
                self._count = 0
            if self._count >= limit:
                raise LlmDailyCapError()
            self._count += 1


_SHARED_LLM_CAP = LlmDailyCap()


def shared_llm_cap() -> LlmDailyCap:
    """The one demo cap for this process. This is the cost backstop."""
    return _SHARED_LLM_CAP


def require_api_key(env: Mapping[str, str]) -> str:
    """Read ``GEMINI_API_KEY`` from the supplied mapping. Do not log the value."""
    value = env.get("GEMINI_API_KEY", "")
    if not isinstance(value, str) or not value.strip():
        raise RuntimeError("GEMINI_API_KEY is not set")
    return value


class GeminiClient:
    """Call the Google GenAI SDK. Pass ``sdk_client`` in tests."""

    def __init__(
        self,
        api_key: str,
        timeout_ms: int = SERVING_TIMEOUT_MS,
        sdk_client=None,
        *,
        sleep: Callable[[float], None] | None = None,
        rng: random.Random | None = None,
    ) -> None:
        if not isinstance(api_key, str) or not api_key.strip():
            raise RuntimeError("GEMINI_API_KEY is not set")
        if isinstance(timeout_ms, bool) or not isinstance(timeout_ms, int) or timeout_ms < 1:
            raise ValueError("timeout_ms must be a positive integer")
        self._api_key = api_key
        self._timeout_ms = timeout_ms
        self._sdk_client = sdk_client
        self._sleep = time.sleep if sleep is None else sleep
        self._rng = random.Random() if rng is None else rng

    def generate(
        self,
        prompt: str,
        model: str,
        *,
        max_attempts: int | None = None,
    ) -> GenerationResult:
        """Send the prompt. Retry a timeout or HTTP 429, 500, or 503.

        The Saigon-day cap is reserved once, before any retry and before the
        SDK. It is the demo cost backstop. The UTC daily gate then runs on
        every attempt. A rejection on the first attempt does not take a
        limiter slot. A rejection on a later attempt stops the retry and
        raises the upstream error. The shared limiter is acquired immediately
        before each SDK call. The scheduling lock is not held while the SDK
        runs. No generation config is sent.
        """
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string")
        allowed = SERVING_MAX_ATTEMPTS if max_attempts is None else max_attempts
        if isinstance(allowed, bool) or not isinstance(allowed, int) or allowed < 1:
            raise ValueError("max_attempts must be a positive integer")
        # One slot for this question. Retries stay inside the call. A floor
        # that never reaches generate() does not get here. This cap, not the
        # per-address hourly limit, is the cost backstop.
        shared_llm_cap().reserve(configured_llm_cap())
        limiter = shared_gemini_limiter()
        rate_wait = 0.0
        started: float | None = None
        last_exc: BaseException | None = None
        last_status: int | None = None
        completed = 0
        for index in range(allowed):
            try:
                shared_daily_limit().reserve(configured_daily_limit())
            except DailyLimitError:
                if last_exc is None:
                    raise
                break
            rate_wait += limiter.acquire()
            if started is None:
                started = limiter.clock()
            try:
                response = self._sdk().models.generate_content(model=model, contents=prompt)
            except GeminiRequestError:
                raise
            except Exception as exc:
                completed = index + 1
                last_exc = exc
                last_status = _structured_status(exc)
                if index + 1 == allowed or not _retryable(exc):
                    raise _request_error(exc, last_status, completed) from exc
                self._sleep(self._retry_delay(index, exc))
                continue
            text = getattr(response, "text", None)
            if not isinstance(text, str):
                text = ""
            finished = limiter.clock()
            origin = started if started is not None else finished
            return GenerationResult(
                text=text,
                rate_limit_wait_seconds=rate_wait,
                generation_seconds=finished - origin,
                attempts=index + 1,
            )
        if last_exc is None:
            raise GeminiRequestError("Gemini request failed", kind="other", attempts=1)
        raise _request_error(last_exc, last_status, completed) from last_exc

    def _retry_delay(self, failed_index: int, exc: BaseException) -> float:
        base = RETRY_BASE_SECONDS * (2**failed_index)
        delay = base * self._rng.uniform(0.5, 1.0)
        retry_after = _retry_after_seconds(exc)
        if retry_after is not None and retry_after > delay:
            delay = retry_after
        return delay

    def _sdk(self):
        if self._sdk_client is not None:
            return self._sdk_client
        from google import genai
        from google.genai import types

        self._sdk_client = genai.Client(
            api_key=self._api_key,
            http_options=types.HttpOptions(timeout=self._timeout_ms),
        )
        return self._sdk_client


def gemini_client_from_environment() -> GeminiClient:
    """Build the real client. Called only when no client was injected."""
    return GeminiClient(api_key=require_api_key(os.environ), timeout_ms=SERVING_TIMEOUT_MS)
