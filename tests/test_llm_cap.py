"""Demo Gemini cap. The SDK is a fake. No key is sent anywhere."""

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from rag.gemini import (
    DEFAULT_LLM_CAP,
    DailyLimitConfigError,
    GeminiClient,
    LlmDailyCapError,
    configured_llm_cap,
    shared_llm_cap,
)

SAIGON = ZoneInfo("Asia/Ho_Chi_Minh")


class _Models:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0

    def generate_content(self, **kwargs):
        self.calls += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class _SDK:
    def __init__(self, outcomes):
        self.models = _Models(outcomes)


def _ok():
    return type("Response", (), {"text": "Answer: yes"})()


def _client(outcomes):
    sdk = _SDK(outcomes)
    client = GeminiClient(
        api_key="local-test-value",
        sdk_client=sdk,
        sleep=lambda _seconds: None,
    )
    return client, sdk


def test_cap_defaults_to_200_and_off_disables_it():
    assert configured_llm_cap({}) == DEFAULT_LLM_CAP == 200
    assert configured_llm_cap({"RAG_DAILY_LLM_CAP": "   "}) == 200
    assert configured_llm_cap({"RAG_DAILY_LLM_CAP": "off"}) is None
    assert configured_llm_cap({"RAG_DAILY_LLM_CAP": " 15 "}) == 15
    with pytest.raises(DailyLimitConfigError, match="^RAG_DAILY_LLM_CAP must be a positive integer or off$"):
        configured_llm_cap({"RAG_DAILY_LLM_CAP": "0"})


def test_second_call_is_refused_before_the_sdk(monkeypatch):
    monkeypatch.setenv("RAG_DAILY_LLM_CAP", "1")
    client, sdk = _client([_ok(), _ok()])
    assert client.generate("prompt-body", "gemini-3.5-flash-lite").text == "Answer: yes"
    with pytest.raises(LlmDailyCapError, match="^demo đã hết lượt hôm nay$"):
        client.generate("prompt-body", "gemini-3.5-flash-lite")
    assert sdk.models.calls == 1
    assert "prompt-body" not in str(LlmDailyCapError())
    assert shared_llm_cap().count() == 1


def test_retries_of_one_call_take_one_slot(monkeypatch):
    from google.genai.errors import APIError

    monkeypatch.setenv("RAG_DAILY_LLM_CAP", "1")
    client, sdk = _client([APIError(503, {"message": "unavailable"}), _ok(), _ok()])
    assert client.generate("prompt-body", "gemini-3.5-flash-lite").attempts == 2
    assert sdk.models.calls == 2
    assert shared_llm_cap().count() == 1
    with pytest.raises(LlmDailyCapError):
        client.generate("prompt-body", "gemini-3.5-flash-lite")
    assert sdk.models.calls == 2


def test_cap_resets_at_saigon_midnight(monkeypatch):
    monkeypatch.setenv("RAG_DAILY_LLM_CAP", "1")

    class Clock:
        def __init__(self):
            self.now = datetime(2026, 12, 9, 23, 30, tzinfo=SAIGON)

        def __call__(self):
            return self.now

    clock = Clock()
    shared_llm_cap().bind_clock(clock)
    client, sdk = _client([_ok(), _ok()])
    client.generate("prompt-body", "gemini-3.5-flash-lite")
    with pytest.raises(LlmDailyCapError):
        client.generate("prompt-body", "gemini-3.5-flash-lite")
    clock.now += timedelta(hours=1)
    client.generate("prompt-body", "gemini-3.5-flash-lite")
    assert sdk.models.calls == 2
    assert shared_llm_cap().count() == 1


def test_off_does_not_count(monkeypatch):
    monkeypatch.setenv("RAG_DAILY_LLM_CAP", "off")
    client, sdk = _client([_ok()])
    client.generate("prompt-body", "gemini-3.5-flash-lite")
    assert sdk.models.calls == 1
    assert shared_llm_cap().count() == 0
