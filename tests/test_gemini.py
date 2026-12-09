import pytest

from rag.gemini import (
    SERVING_MAX_ATTEMPTS,
    SERVING_TIMEOUT_MS,
    GeminiClient,
    GeminiRequestError,
    require_api_key,
)


def test_missing_api_key_names_the_variable_only():
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY is not set"):
        require_api_key({})
    with pytest.raises(RuntimeError, match="^GEMINI_API_KEY is not set$"):
        require_api_key({"OTHER_KEY": "present"})


def test_generate_sends_model_and_prompt_without_generation_config():
    class Models:
        def __init__(self):
            self.kwargs = None
            self.calls = 0

        def generate_content(self, **kwargs):
            self.calls += 1
            self.kwargs = kwargs
            return type("Response", (), {"text": "Answer: yes"})()

    class SDK:
        def __init__(self):
            self.models = Models()

    sdk = SDK()
    client = GeminiClient(api_key="local-test-value", sdk_client=sdk)
    result = client.generate("Passages:\nalpha", "gemini-3.5-flash-lite")
    assert result.text == "Answer: yes"
    assert result.attempts == 1
    assert sdk.models.calls == 1
    assert SERVING_MAX_ATTEMPTS == 4
    assert sdk.models.kwargs == {
        "model": "gemini-3.5-flash-lite",
        "contents": "Passages:\nalpha",
    }
    assert SERVING_TIMEOUT_MS == 30_000


def test_empty_sdk_text_is_an_empty_string():
    class Models:
        def generate_content(self, **kwargs):
            return type("Response", (), {"text": None})()

    class SDK:
        def __init__(self):
            self.models = Models()

    text = GeminiClient(api_key="local-test-value", sdk_client=SDK()).generate("p", "m").text
    assert text == ""


def test_sdk_timeout_is_retried_then_stays_an_error_without_a_label():
    class Models:
        def __init__(self):
            self.calls = 0

        def generate_content(self, **kwargs):
            self.calls += 1
            raise TimeoutError("deadline exceeded")

    class SDK:
        def __init__(self):
            self.models = Models()

    sdk = SDK()
    client = GeminiClient(
        api_key="local-test-value",
        sdk_client=sdk,
        sleep=lambda _seconds: None,
    )
    with pytest.raises(GeminiRequestError, match="^Gemini request failed$") as caught:
        client.generate("prompt", "gemini-3.5-flash-lite")
    assert isinstance(caught.value.__cause__, TimeoutError)
    assert caught.value.kind == "timeout"
    assert caught.value.status_code is None
    assert caught.value.attempts == SERVING_MAX_ATTEMPTS
    assert sdk.models.calls == SERVING_MAX_ATTEMPTS
    assert "maybe" not in str(caught.value)
    assert "yes" not in str(caught.value)


def _failed_request(exc):
    class Models:
        def __init__(self):
            self.calls = 0

        def generate_content(self, **kwargs):
            self.calls += 1
            raise exc

    class SDK:
        def __init__(self):
            self.models = Models()

    sdk = SDK()
    client = GeminiClient(
        api_key="local-test-value",
        sdk_client=sdk,
        sleep=lambda _seconds: None,
    )
    with pytest.raises(GeminiRequestError, match="^Gemini request failed") as caught:
        client.generate("prompt", "gemini-3.5-flash-lite")
    assert caught.value.__cause__ is exc
    assert "yes" not in str(caught.value)
    assert "maybe" not in str(caught.value)
    return caught.value


def test_timeout_kind_wins_over_a_429_in_the_message():
    import httpx
    from google.genai._gaos.lib.compat_errors import APITimeoutError

    assert _failed_request(TimeoutError("429 RESOURCE_EXHAUSTED")).kind == "timeout"
    assert _failed_request(httpx.TimeoutException("timed out")).kind == "timeout"
    request = httpx.Request("POST", "https://example.test/generate")
    assert _failed_request(APITimeoutError(request)).kind == "timeout"


def test_structured_429_is_rate_limit_and_other_codes_are_not():
    from google.genai.errors import APIError

    quota = APIError(429, {"status": "RESOURCE_EXHAUSTED", "message": "quota"})
    assert quota.code == 429
    assert "status_code" not in quota.__dict__
    assert _failed_request(quota).kind == "rate_limit"

    class StatusCode(Exception):
        def __init__(self):
            super().__init__("slow down")
            self.status_code = 429

    assert _failed_request(StatusCode()).kind == "rate_limit"

    other = APIError(500, {"message": "429 RESOURCE_EXHAUSTED"})
    assert other.code == 500
    assert _failed_request(other).kind == "other"


def test_message_fallback_runs_only_without_a_structured_code():
    assert _failed_request(RuntimeError("429 RESOURCE_EXHAUSTED")).kind == "rate_limit"
    assert _failed_request(RuntimeError("RESOURCE_EXHAUSTED")).kind == "rate_limit"

    class EmptyCode(Exception):
        code = None
        status_code = None

        def __str__(self):
            return "429"

    assert _failed_request(EmptyCode()).kind == "rate_limit"
    assert _failed_request(RuntimeError("14290")).kind == "other"
    assert _failed_request(RuntimeError("HTTP 429")).kind == "rate_limit"


def test_other_errors_stay_other():
    assert _failed_request(RuntimeError("backend unavailable")).kind == "other"


def _scripted(outcomes):
    class Models:
        def __init__(self):
            self.calls = 0

        def generate_content(self, **kwargs):
            outcome = outcomes[self.calls]
            self.calls += 1
            if isinstance(outcome, Exception):
                raise outcome
            return type("Response", (), {"text": outcome})()

    class SDK:
        def __init__(self):
            self.models = Models()

    return SDK()


def test_retries_503_then_returns_the_successful_text():
    from google.genai.errors import APIError

    sleeps = []
    sdk = _scripted(
        [
            APIError(503, {"message": "unavailable"}),
            APIError(503, {"message": "unavailable"}),
            "Answer: yes",
        ]
    )
    client = GeminiClient(
        api_key="local-test-value",
        sdk_client=sdk,
        sleep=lambda seconds: sleeps.append(seconds),
        rng=__import__("random").Random(0),
    )
    result = client.generate("prompt", "gemini-3.5-flash-lite")
    assert result.text == "Answer: yes"
    assert result.attempts == 3
    assert sdk.models.calls == 3
    assert len(sleeps) == 2
    assert 0.25 <= sleeps[0] <= 0.5
    assert 0.5 <= sleeps[1] <= 1.0


def test_retry_after_is_a_lower_bound_and_is_capped():
    from google.genai.errors import APIError

    class _Response:
        def __init__(self, value):
            self.headers = {"Retry-After": value}

    sleeps = []

    def once(status, header):
        return APIError(status, {"message": "busy"}, response=_Response(header))

    sdk = _scripted([once(429, "7.5"), "Answer: no"])
    client = GeminiClient(
        api_key="local-test-value",
        sdk_client=sdk,
        sleep=lambda seconds: sleeps.append(seconds),
        rng=__import__("random").Random(0),
    )
    result = client.generate("prompt", "gemini-3.5-flash-lite")
    assert result.text == "Answer: no"
    assert result.attempts == 2
    assert sleeps == [7.5]

    capped = _scripted([once(503, "9999"), "Answer: no"])
    capped_sleeps = []
    capped_client = GeminiClient(
        api_key="local-test-value",
        sdk_client=capped,
        sleep=lambda seconds: capped_sleeps.append(seconds),
    )
    assert capped_client.generate("prompt", "m").attempts == 2
    assert capped_sleeps == [60.0]


def test_other_4xx_is_not_retried_and_names_the_status():
    from google.genai.errors import APIError

    sleeps = []
    sdk = _scripted([APIError(400, {"message": "bad request"})])
    client = GeminiClient(
        api_key="local-test-value",
        sdk_client=sdk,
        sleep=lambda seconds: sleeps.append(seconds),
    )
    with pytest.raises(GeminiRequestError, match="^Gemini request failed with status 400$") as caught:
        client.generate("prompt", "gemini-3.5-flash-lite")
    assert sdk.models.calls == 1
    assert sleeps == []
    assert caught.value.kind == "other"
    assert caught.value.status_code == 400
    assert caught.value.attempts == 1
    assert "yes" not in str(caught.value)
    assert "no" not in str(caught.value).split()
    assert "maybe" not in str(caught.value)


def test_failure_log_records_status_class_retries_and_retry_after(caplog):
    import logging

    from google.genai.errors import APIError

    class _Response:
        def __init__(self, value):
            self.headers = {"Retry-After": value}

    prompt = "do-not-log-this-prompt-body"
    exc = APIError(503, {"message": "unavailable"}, response=_Response("7.5"))
    sdk = _scripted([exc, exc, exc, exc])
    client = GeminiClient(
        api_key="local-test-value",
        sdk_client=sdk,
        sleep=lambda _seconds: None,
    )
    with caplog.at_level(logging.ERROR, logger="rag.gemini"):
        with pytest.raises(GeminiRequestError) as caught:
            client.generate(prompt, "gemini-3.5-flash-lite")
    text = caplog.text
    assert "status=503" in text
    assert "exception=google.genai.errors.APIError" in text
    assert "retries=3" in text
    assert "retry_after=7.5" in text
    assert "local-test-value" not in text
    assert prompt not in text
    assert caught.value.exception_type == "google.genai.errors.APIError"
    assert caught.value.retry_after == "7.5"
    assert caught.value.attempts == 4

    caplog.clear()
    odd = APIError(400, {"message": "down"}, response=_Response("token secret-value"))
    odd_sdk = _scripted([odd])
    odd_client = GeminiClient(
        api_key="local-test-value",
        sdk_client=odd_sdk,
        sleep=lambda _seconds: None,
    )
    with caplog.at_level(logging.ERROR, logger="rag.gemini"):
        with pytest.raises(GeminiRequestError):
            odd_client.generate(prompt, "gemini-3.5-flash-lite")
    assert "status=400" in caplog.text
    assert "retries=0" in caplog.text
    assert "retry_after=present" in caplog.text
    assert "secret-value" not in caplog.text
    assert prompt not in caplog.text
