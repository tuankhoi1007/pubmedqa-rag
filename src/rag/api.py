"""Local HTTP API in front of :class:`rag.engine.RAGEngine`.

Not medical advice. The default path is still the local FAISS index, the
exp10 prompt, and Gemini. ``RAG_RETRIEVER=live`` searches PubMed instead.
``RAG_RERANKER=medcpt`` loads MedCPT during startup. The Gemini rate limiter
is unchanged.

Run one worker from the repository root::

    .\\.venv\\Scripts\\python.exe -m uvicorn rag.api:app --host 127.0.0.1 --port 8000 --workers 1

``GeminiRateLimiter`` is shared only inside one process. A second worker would
keep its own 15 requests per 60 seconds and the two together would pass the
quota. The command binds ``127.0.0.1`` and does not auto-reload.

``RAG_DEVICE`` selects the embedding device. When it is unset or blank, the
engine stays on ``cuda`` for the local GPU. ``RAG_RETRIEVER`` is ``faiss``
or ``live`` (default ``faiss``). ``RAG_RERANKER`` is ``none`` or ``medcpt``
(default ``none``). ``NCBI_EMAIL`` is required only for a live search.
``RAG_DAILY_LIMIT``, when set to a positive integer, caps Gemini calls in this
process until 00:00 UTC. That gate
sits in front of the 15-request limiter and does not take one of its slots.
An ``out_of_scope`` answer does not use it. Unset or blank disables the cap.

``RAG_DAILY_LLM_CAP`` is the demo cost backstop. Missing or blank means 200
Gemini calls per Asia/Ho_Chi_Minh day, counted once per ``generate()``.
``off`` disables it. The count is in memory and a restart clears it. A
question the score floor stops does not count. ``RAG_IP_HOURLY_CAP`` defaults
to 10 questions an hour for the rightmost ``X-Forwarded-For`` hop and is also
in memory. ``GET /`` redirects to ``/ui`` so a Space that opens at the root
shows the page. ``/ask`` and ``/health`` stay on this app.

``GET /health`` does not call Gemini and does not report quota. ``POST /ask``
is a sync endpoint so FastAPI runs ``answer()`` in its threadpool. At most
``RAG_MAX_PENDING`` calls (default 4) may be waiting or running; the next one
gets 503 and ``Retry-After`` immediately. ``GET /`` redirects to the Gradio UI
at ``/ui``. If Gradio is not installed, that route is skipped, a warning is
logged, and ``GET /`` redirects to ``/docs``. The UI calls the same
``ask_service`` and the same admission limit.
"""

from __future__ import annotations

import inspect
import logging
import math
import os
import re
import threading
import time
import traceback
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from starlette.routing import Mount
from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

from rag.engine import RAGConfig, RAGEngine
from rag.gemini import (
    DailyLimitError,
    GeminiRequestError,
    LlmDailyCapError,
    configured_daily_limit,
    configured_llm_cap,
    gemini_client_from_environment,
)

DEFAULT_ARTIFACT_DIR = Path("artifacts/pubmedqa-bge-small-v1")
DEFAULT_DEVICE = "cuda"
LOOPBACK_HOST = "127.0.0.1"
MAX_QUESTION_CHARS = 1000
DEFAULT_MAX_PENDING = 4
SOURCE_TEXT_LIMIT = 300
RETRY_AFTER_SECONDS = "5"
DAILY_LIMIT_DETAIL = (
    "The daily question limit has been reached. "
    "Please try again after 00:00 UTC (07:00 Vietnam time)."
)
LLM_CAP_DETAIL = "demo đã hết lượt hôm nay"
IP_LIMIT_DETAIL = (
    "This address has used its questions for this hour. Please try again later."
)
DEFAULT_IP_HOURLY_CAP = 10
IP_WINDOW_SECONDS = 3600.0
logger = logging.getLogger("rag.api")
_dotenv_loaded = False

_QUERY_SECRET = re.compile(
    r"(?i)\b((?:api_key|x-goog-api-key|key)\s*=\s*)([^\s&\"']+)"
)


class _RedactSecrets(logging.Filter):
    """Drop the API key and key-like query values from log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        key = os.environ.get("GEMINI_API_KEY", "")
        if not isinstance(key, str):
            key = ""
        record.msg = _redact(record.getMessage(), key.strip())
        record.args = ()
        if record.exc_info:
            if not record.exc_text:
                record.exc_text = "".join(traceback.format_exception(*record.exc_info))
            record.exc_text = _redact(record.exc_text, key.strip())
            record.exc_info = None
        return True


def _redact(text: str, key: str) -> str:
    if key:
        text = text.replace(key, "[REDACTED]")
    return _QUERY_SECRET.sub(r"\1[REDACTED]", text)


def _load_local_dotenv() -> None:
    """Read a local ``.env`` once. Existing environment variables stay put."""
    global _dotenv_loaded
    if _dotenv_loaded:
        return
    load_dotenv(override=False)
    _dotenv_loaded = True


def _install_log_filter() -> None:
    if any(isinstance(item, _RedactSecrets) for item in logger.filters):
        return
    logger.addFilter(_RedactSecrets())
    if logger.level == logging.NOTSET:
        logger.setLevel(logging.INFO)


class IpLimitError(Exception):
    """This address is over its hourly demo throttle."""


def configured_ip_hourly_cap(env: dict | None = None) -> int | None:
    """Questions per hour for one address. Blank means 10. ``off`` disables it."""
    source = os.environ if env is None else env
    raw = source.get("RAG_IP_HOURLY_CAP")
    if raw is None:
        return DEFAULT_IP_HOURLY_CAP
    if not isinstance(raw, str):
        raise ValueError("RAG_IP_HOURLY_CAP must be a positive integer or off")
    text = raw.strip()
    if not text:
        return DEFAULT_IP_HOURLY_CAP
    if text.lower() == "off":
        return None
    if not text.isdigit() or int(text) < 1:
        raise ValueError("RAG_IP_HOURLY_CAP must be a positive integer or off")
    return int(text)


def _header(headers, name: str) -> str | None:
    """Read one header. A plain dict is matched without case sensitivity."""
    if headers is None:
        return None
    getter = getattr(headers, "get", None)
    if not callable(getter):
        return None
    value = getter(name)
    if value is None:
        value = getter(name.lower())
    if not isinstance(value, str) and hasattr(headers, "items"):
        for key, item in headers.items():
            if str(key).lower() == name.lower() and isinstance(item, str):
                return item
        return None
    return value if isinstance(value, str) else None


def client_ip(headers, peer: str | None) -> str:
    """Identity for the hourly throttle: the rightmost X-Forwarded-For hop.

    Hugging Face's proxy appends the address it actually saw. The leftmost
    entry is chosen by the client, so it is not an identity. This throttle
    is not the cost control. ``RAG_DAILY_LLM_CAP`` is the cost backstop: it
    counts Gemini calls and does not count a question the score floor stops.
    """
    raw = _header(headers, "x-forwarded-for")
    if isinstance(raw, str):
        parts = [part.strip() for part in raw.split(",") if part.strip()]
        if parts:
            return parts[-1]
    if isinstance(peer, str) and peer.strip():
        return peer.strip()
    return "unknown"


class IpHourlyLimit:
    """In-memory sliding window of questions per address.

    A process restart clears the window. A question stopped by the score
    floor still counts, because it used PubMed and MedCPT. It does not count
    toward ``RAG_DAILY_LLM_CAP``. That daily cap is the cost backstop.
    """

    def __init__(self, limit: int | None) -> None:
        self.limit = limit
        self._now = time.monotonic
        self._lock = threading.Lock()
        self._hits: dict[str, deque[float]] = {}

    def bind_clock(self, now) -> None:
        with self._lock:
            self._now = now

    def reserve(self, ip: str) -> None:
        if self.limit is None:
            return
        if not isinstance(ip, str) or not ip.strip():
            ip = "unknown"
        now = float(self._now())
        with self._lock:
            hits = self._hits.setdefault(ip, deque())
            cutoff = now - IP_WINDOW_SECONDS
            while hits and hits[0] <= cutoff:
                hits.popleft()
            if len(hits) >= self.limit:
                raise IpLimitError(IP_LIMIT_DETAIL)
            hits.append(now)


class Admission:
    """Count of /ask calls that have been accepted and have not finished."""

    def __init__(self, limit: int) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("max_pending must be a positive integer")
        self._limit = limit
        self._lock = threading.Lock()
        self._pending = 0

    def try_enter(self) -> bool:
        with self._lock:
            if self._pending >= self._limit:
                return False
            self._pending += 1
            return True

    def leave(self) -> None:
        with self._lock:
            if self._pending > 0:
                self._pending -= 1


class AskServiceError(Exception):
    """A failed ask call. ``detail`` is safe to show to a caller."""

    def __init__(
        self,
        status_code: int,
        code: str,
        detail: str,
        *,
        retry_after: str | None = None,
    ) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.code = code
        self.detail = detail
        self.retry_after = retry_after


class AskRequest(BaseModel):
    """One question. Generation settings stay on the engine."""

    model_config = ConfigDict(extra="forbid")

    question: str

    @field_validator("question")
    @classmethod
    def normalize_question(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("question must be a non-empty string")
        if len(stripped) > MAX_QUESTION_CHARS:
            raise ValueError("question exceeds the length limit")
        return stripped


class PassageModel(BaseModel):
    """One retrieved chunk. ``text`` may already be shortened.

    ``score`` is a dense inner product for the FAISS index. For live PubMed
    it is a MedCPT logit or a 1-based PubMed rank; see ``score_kind``.
    """

    model_config = ConfigDict(extra="ignore")

    rank: int
    chunk_id: int
    pubid: int | str
    score: float
    text: str
    year: str | None = None
    journal: str | None = None
    url: str | None = None
    score_kind: str | None = None

    @field_validator("pubid", mode="before")
    @classmethod
    def keep_pubid(cls, value: object) -> object:
        if isinstance(value, bool) or not isinstance(value, (int, str)):
            raise ValueError("pubid must be an int or a string")
        return value


class SourceModel(BaseModel):
    """A cited passage. ``pubid`` is text so JSON does not emit a number.

    ``score`` is not assumed to be an inner product. Live answers set
    ``score_kind`` to ``medcpt_logit`` or ``pubmed_rank``.
    """

    model_config = ConfigDict(extra="ignore")

    rank: int
    chunk_id: int
    pubid: str
    score: float
    text: str
    year: str | None = None
    journal: str | None = None
    url: str | None = None
    score_kind: str | None = None
    title: str | None = None

    @field_validator("pubid", mode="before")
    @classmethod
    def pubid_as_text(cls, value: object) -> str:
        if isinstance(value, bool) or not isinstance(value, (int, str)):
            raise ValueError("pubid must be an int or a string")
        return str(value)


class AskResponse(BaseModel):
    """Public answer. Full evidence and the raw model text require debug=true."""

    model_config = ConfigDict(extra="ignore")

    label: Literal[
        "yes",
        "no",
        "maybe",
        "parse_fail",
        "out_of_scope",
        "insufficient_evidence",
    ]
    sources: list[SourceModel]
    prompt_id: str
    latency_seconds: float
    rate_limit_wait_seconds: float
    generation_seconds: float
    esearch_seconds: float | None = None
    efetch_seconds: float | None = None
    rerank_seconds: float | None = None
    top1_score: float | None = None
    raw_response: str | None = None
    evidence: list[PassageModel] | None = None
    retrieval_query: str | None = None


class HealthResponse(BaseModel):
    """Local engine status. This request does not call Gemini."""

    status: Literal["ok", "not_ready"]
    index_loaded: bool
    num_vectors: int | None
    embedding_model: str | None
    generation_model: str | None
    top_k: int | None
    device: str | None
    retriever: str | None = None
    reranker: str | None = None


class _EnvironmentGemini:
    """Build the real Gemini client on the first generate call, not at import."""

    def __init__(self) -> None:
        self._client = None

    def generate(self, prompt: str, model: str):
        if self._client is None:
            self._client = gemini_client_from_environment()
        return self._client.generate(prompt, model)

    async def aclose(self) -> None:
        client = self._client
        if client is None:
            return
        await _invoke_close(client)
        await _invoke_close(getattr(client, "_sdk_client", None))


def create_app(
    engine: RAGEngine | object | None = None,
    *,
    config: RAGConfig | None = None,
    max_pending: int | None = None,
) -> FastAPI:
    """Build the app. Pass ``engine`` in tests so startup does not load a model.

    ``app.state.ready`` is the only "engine is loaded" signal used by ``/ask``.
    A later ``RuntimeError`` from ``answer()`` is an internal error, not 503.
    """
    _load_local_dotenv()
    _install_log_filter()
    limit = _pending_limit(max_pending)
    if engine is None:
        if config is None:
            config = RAGConfig(
                artifact_dir=DEFAULT_ARTIFACT_DIR,
                device=_device_from_environment(),
                retriever=_choice_from_environment("RAG_RETRIEVER", ("faiss", "live"), "faiss"),
                reranker=_choice_from_environment("RAG_RERANKER", ("none", "medcpt"), "none"),
                live_retmax=_live_retmax_from_environment(),
                live_min_rerank_score=_live_min_score_from_environment(),
            )
        if not isinstance(config, RAGConfig):
            raise TypeError("config must be a RAGConfig")
        engine = RAGEngine(config, client=_EnvironmentGemini())
    elif config is not None:
        raise ValueError("pass either an engine or a config, not both")

    app = FastAPI(
        title="PubMedQA RAG",
        summary="Research demo. Not medical advice.",
        debug=False,
        lifespan=_lifespan,
    )
    app.state.engine = engine
    app.state.ready = False
    app.state.admission = Admission(limit)
    app.state.ip_limit = IpHourlyLimit(configured_ip_hourly_cap())

    @app.get(
        "/health",
        response_model=HealthResponse,
        summary="Application status",
        description=(
            "Reports whether this process loaded the index. "
            "It does not call Gemini and does not check quota."
        ),
    )
    def health():
        body = _health(app.state.engine, app.state.ready)
        if body.status != "ok":
            return JSONResponse(status_code=503, content=body.model_dump())
        return body

    @app.post(
        "/ask",
        response_model=AskResponse,
        response_model_exclude_none=True,
        summary="Answer one question",
    )
    def ask(body: AskRequest, request: Request, debug: bool = False):
        peer = request.client.host if request.client is not None else None
        try:
            return ask_service(
                app.state,
                body.question,
                debug,
                client_ip=client_ip(request.headers, peer),
            )
        except AskServiceError as exc:
            return _error(
                exc.status_code,
                exc.code,
                exc.detail,
                retry_after=exc.retry_after,
            )

    try:
        import gradio as gr
        from rag.ui import build_ui
    except ImportError:
        logger.warning("gradio is not installed; /ui is disabled")
        gr = None
        build_ui = None

    @app.get("/", include_in_schema=False)
    def home():
        # A Space opens at /. The UI is the next page. /ask and /health stay on this app.
        return RedirectResponse(url="/ui" if gr is not None else "/docs", status_code=307)

    if gr is not None and build_ui is not None:
        blocks = build_ui(app)
        gr.mount_gradio_app(
            app,
            blocks,
            path="/ui",
            theme=blocks.pubmed_theme,
            css=blocks.pubmed_css,
            server_name=LOOPBACK_HOST,
            show_error=False,
            footer_links=[],
            ssr_mode=False,
            pwa=False,
        )
        # Starlette only matches the mount at /ui/. Serve the same page at /ui
        # with a base URL so relative Gradio assets still resolve.
        mounted_ui = _mounted_ui_app(app)

        @app.get("/ui", include_in_schema=False)
        async def ui_page(request: Request):
            status, body = await _read_mounted_page(mounted_ui, request)
            if status == 200:
                body = body.replace(b'<base href="./" />', b'<base href="/ui/" />', 1)
            media = "text/html; charset=utf-8" if status == 200 else "text/plain"
            return HTMLResponse(content=body, status_code=status, media_type=media)

    return app


@asynccontextmanager
async def _lifespan(app: FastAPI):
    # A bad cap must stop startup. Swallowing it would leave /health at
    # not_ready with no explanation.
    configured_daily_limit()
    configured_llm_cap()
    engine = app.state.engine
    try:
        try:
            engine.load_resources()
        except Exception:
            app.state.ready = False
            logger.exception("RAG engine failed to start")
        else:
            app.state.ready = _warmup_reranker(engine)
        yield
    finally:
        app.state.ready = False
        await _invoke_close(getattr(engine, "_client", None))


def _choice_from_environment(name: str, allowed: tuple[str, ...], default: str) -> str:
    """Read one enum-like environment variable. Blank keeps the default."""
    raw = os.environ.get(name, "")
    if not isinstance(raw, str):
        return default
    value = raw.strip().lower()
    if not value:
        return default
    if value not in allowed:
        choices = " or ".join(allowed)
        raise ValueError(f"{name} must be {choices}")
    return value


def _live_min_score_from_environment() -> float:
    """Blank keeps 0. A negative top-1 MedCPT logit then skips Gemini."""
    raw = os.environ.get("RAG_LIVE_MIN_SCORE", "").strip()
    if not raw:
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("RAG_LIVE_MIN_SCORE must be a finite number") from None
    if not math.isfinite(value):
        raise ValueError("RAG_LIVE_MIN_SCORE must be a finite number")
    return value


def _live_retmax_from_environment() -> int:
    """Blank keeps 20. A live search never asks PubMed for more than 50 ids."""
    raw = os.environ.get("RAG_LIVE_RETMAX", "").strip()
    if not raw:
        return 20
    if not raw.isdigit() or not 1 <= int(raw) <= 50:
        raise ValueError("RAG_LIVE_RETMAX must be an integer from 1 to 50")
    return int(raw)


def _warmup_reranker(engine: object) -> bool:
    """Score one pair when MedCPT is selected. Other rerankers stay idle."""
    if getattr(getattr(engine, "config", None), "reranker", None) != "medcpt":
        return True
    warmup = getattr(engine, "warmup_reranker", None)
    if not callable(warmup):
        logger.error("MedCPT warmup is not available")
        return False
    try:
        warmup()
    except Exception:
        logger.exception("MedCPT warmup failed")
        return False
    return True


def _device_from_environment() -> str:
    """Use ``RAG_DEVICE`` when it has text. A blank value keeps CUDA."""
    raw = os.environ.get("RAG_DEVICE", "")
    if not isinstance(raw, str):
        return DEFAULT_DEVICE
    device = raw.strip()
    return device or DEFAULT_DEVICE


def _pending_limit(explicit: int | None) -> int:
    if explicit is not None:
        if isinstance(explicit, bool) or not isinstance(explicit, int) or explicit < 1:
            raise ValueError("max_pending must be a positive integer")
        return explicit
    raw = os.environ.get("RAG_MAX_PENDING", "").strip()
    if not raw:
        return DEFAULT_MAX_PENDING
    if not raw.isdigit() or int(raw) < 1:
        raise ValueError("RAG_MAX_PENDING must be a positive integer")
    return int(raw)


def _health(engine: object, ready: bool) -> HealthResponse:
    loaded = bool(ready and getattr(engine, "loaded", False))
    num_vectors = None
    embedding_model = None
    if loaded:
        total = getattr(getattr(engine, "_index", None), "ntotal", None)
        if isinstance(total, int) and not isinstance(total, bool):
            num_vectors = total
        manifest = getattr(engine, "_manifest", None)
        model = manifest.get("model") if isinstance(manifest, dict) else None
        model_id = model.get("id") if isinstance(model, dict) else None
        if isinstance(model_id, str):
            embedding_model = model_id
    config = getattr(engine, "config", None)
    generation_model = getattr(config, "generation_model", None)
    top_k = getattr(config, "top_k", None)
    device = getattr(config, "device", None)
    if not isinstance(generation_model, str):
        generation_model = None
    if isinstance(top_k, bool) or not isinstance(top_k, int):
        top_k = None
    if not isinstance(device, str):
        device = None
    retriever = getattr(config, "retriever", None)
    reranker = getattr(config, "reranker", None)
    if not isinstance(retriever, str):
        retriever = None
    if not isinstance(reranker, str):
        reranker = None
    return HealthResponse(
        status="ok" if loaded else "not_ready",
        index_loaded=loaded,
        num_vectors=num_vectors,
        embedding_model=embedding_model,
        generation_model=generation_model,
        top_k=top_k,
        device=device,
        retriever=retriever,
        reranker=reranker,
    )


def _response_from_payload(payload: dict, debug: bool) -> AskResponse:
    evidence = payload["evidence"]
    if not isinstance(evidence, list):
        raise TypeError("evidence must be a list")
    sources = []
    for number in payload["sources"]:
        if isinstance(number, bool) or not isinstance(number, int):
            continue
        if number < 1 or number > len(evidence):
            continue
        sources.append(_passage(evidence[number - 1], shorten=True, pubid_as_str=True))
    body: dict[str, object] = {
        "label": payload["label"],
        "sources": sources,
        "prompt_id": payload["prompt_id"],
        "latency_seconds": payload["latency_seconds"],
        "rate_limit_wait_seconds": payload["rate_limit_wait_seconds"],
        "generation_seconds": payload["generation_seconds"],
    }
    if payload.get("top1_score") is not None:
        body["top1_score"] = payload["top1_score"]
    retrieval = payload.get("retrieval")
    if isinstance(retrieval, dict):
        query = retrieval.get("query")
        if isinstance(query, str) and query:
            body["retrieval_query"] = query
        for key in ("esearch_seconds", "efetch_seconds"):
            value = retrieval.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                body[key] = float(value)
    rerank = payload.get("rerank")
    if isinstance(rerank, dict):
        elapsed_ms = rerank.get("ms")
        if isinstance(elapsed_ms, (int, float)) and not isinstance(elapsed_ms, bool):
            body["rerank_seconds"] = float(elapsed_ms) / 1000.0
    if debug:
        body["raw_response"] = payload["raw_response"]
        body["evidence"] = [_passage(row, shorten=False) for row in evidence]
    return AskResponse.model_validate(body)


def _passage(row: dict, *, shorten: bool, pubid_as_str: bool = False) -> dict[str, object]:
    text = row["text"]
    if not isinstance(text, str):
        raise TypeError("evidence text must be a string")
    if shorten and len(text) > SOURCE_TEXT_LIMIT:
        text = text[:SOURCE_TEXT_LIMIT]
    pubid = row["pubid"]
    if pubid_as_str:
        pubid = str(pubid)
    body: dict[str, object] = {
        "rank": row["rank"],
        "chunk_id": row["chunk_id"],
        "pubid": pubid,
        "score": row["score"],
        "text": text,
    }
    for key in ("year", "journal", "url", "score_kind", "title"):
        value = row.get(key)
        if isinstance(value, str) and value:
            body[key] = value
    return body


def _gemini_status(kind: str) -> tuple[int, str, str]:
    if kind == "rate_limit":
        return 429, "rate_limit", "upstream rate limit exceeded"
    if kind == "timeout":
        return 504, "timeout", "upstream request timed out"
    return 502, "upstream", "upstream request failed"


def _error(
    status: int,
    code: str,
    detail: str,
    *,
    retry_after: str | None = None,
) -> JSONResponse:
    headers = {}
    if retry_after is not None:
        headers["Retry-After"] = retry_after
    return JSONResponse(
        status_code=status,
        content={"error": code, "detail": detail},
        headers=headers,
    )


def _mounted_ui_app(app: FastAPI):
    for route in app.router.routes:
        if isinstance(route, Mount) and route.path == "/ui":
            return route.app
    raise RuntimeError("Gradio UI was not mounted")


async def _read_mounted_page(mounted, request: Request) -> tuple[int, bytes]:
    """Read the Gradio page as if the browser opened /ui/."""
    scope = dict(request.scope)
    scope["method"] = "GET"
    scope["path"] = "/"
    scope["raw_path"] = b"/"
    scope["query_string"] = b""
    scope["root_path"] = request.scope.get("root_path", "").rstrip("/") + "/ui"
    scope.pop("router", None)
    scope.pop("endpoint", None)
    scope.pop("route", None)
    status_code = 500
    chunks: list[bytes] = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        nonlocal status_code
        if message["type"] == "http.response.start":
            status_code = message["status"]
        elif message["type"] == "http.response.body":
            chunks.append(message.get("body", b""))

    await mounted(scope, receive, send)
    return status_code, b"".join(chunks)


def ask_service(
    app_state: object,
    question: str,
    debug: bool,
    client_ip: str | None = None,
) -> AskResponse:
    """Run one question through the shared admission limit and the engine.

    ``POST /ask`` and the Gradio handler both use this function. Success returns
    an ``AskResponse``. Failure raises ``AskServiceError`` and does not include
    a traceback in that exception's message.
    """
    started = time.perf_counter()
    if not getattr(app_state, "ready", False):
        _log_error(503, "not_ready", started)
        raise AskServiceError(503, "not_ready", "engine is not ready")
    admission = getattr(app_state, "admission", None)
    if admission is None or not admission.try_enter():
        _log_error(503, "queue_full", started)
        raise AskServiceError(
            503,
            "queue_full",
            "server is busy",
            retry_after=RETRY_AFTER_SECONDS,
        )
    try:
        # Address throttle for a question this process will run. The Gemini
        # cap inside generate() is the cost backstop and does not count a
        # floor rejection. This hourly counter does, because PubMed and
        # MedCPT still ran.
        if client_ip is not None:
            ip_limit = getattr(app_state, "ip_limit", None)
            if ip_limit is not None:
                try:
                    ip_limit.reserve(client_ip)
                except IpLimitError:
                    _log_error(429, "ip_limit", started)
                    raise AskServiceError(429, "ip_limit", IP_LIMIT_DETAIL)
        try:
            payload = app_state.engine.answer(question)
        except ValueError:
            _log_error(422, "invalid_question", started)
            raise AskServiceError(422, "invalid_question", "question is invalid")
        except DailyLimitError as exc:
            _log_error(429, "daily_limit", started)
            raise AskServiceError(
                429,
                "daily_limit",
                DAILY_LIMIT_DETAIL,
                retry_after=str(exc.retry_after_seconds),
            )
        except LlmDailyCapError:
            _log_error(429, "daily_llm_cap", started)
            raise AskServiceError(429, "daily_llm_cap", LLM_CAP_DETAIL)
        except GeminiRequestError as exc:
            status, code, detail = _gemini_status(getattr(exc, "kind", "other"))
            _log_error(status, code, started)
            raise AskServiceError(status, code, detail)
        except Exception:
            logger.exception("ask status=500 error=internal")
            raise AskServiceError(500, "internal", "request failed")
        try:
            response = _response_from_payload(payload, debug)
        except (ValidationError, KeyError, TypeError, IndexError, AttributeError):
            logger.error("ask status=500 error=internal reason=response_schema")
            raise AskServiceError(500, "internal", "request failed")
        logger.info(
            "ask status=200 label=%s latency_seconds=%s rate_limit_wait_seconds=%s",
            response.label,
            response.latency_seconds,
            response.rate_limit_wait_seconds,
        )
        return response
    finally:
        admission.leave()


def _log_error(status: int, code: str, started: float) -> None:
    logger.info(
        "ask status=%s error=%s latency_seconds=%s",
        status,
        code,
        round(time.perf_counter() - started, 6),
    )


async def _invoke_close(client: object) -> None:
    if client is None:
        return
    method = getattr(client, "aclose", None)
    if not callable(method):
        method = getattr(client, "close", None)
    if not callable(method):
        return
    result = method()
    if inspect.isawaitable(result):
        await result


app = create_app()


def main() -> None:
    """Serve on loopback with one worker and without auto-reload."""
    import uvicorn

    uvicorn.run(
        "rag.api:app",
        host=LOOPBACK_HOST,
        port=8000,
        workers=1,
        reload=False,
    )


if __name__ == "__main__":
    main()
