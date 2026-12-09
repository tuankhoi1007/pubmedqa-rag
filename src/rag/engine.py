"""Dense retrieval and exp10 generation for the PubMedQA index.

``retriever="faiss"`` is the default. ``retrieve`` encodes with
:func:`rag.embedding.embed_texts` and reads the on-disk ``IndexFlatIP``
artifact. Scores on that path are inner products of L2-normalized vectors,
not confidence probabilities. ``answer`` fills the exp10 prompt for the
question it was given and calls an injected Gemini client.

``reranker`` defaults to ``none`` and does not import a cross-encoder.
``medcpt`` fetches ``rerank_candidates``, reorders them, and keeps
``top_k`` for the prompt. On the FAISS path, evidence scores stay dense
inner products. The out-of-scope gate uses the dense rank-1 score from
before that reorder.

``retriever="live"`` searches PubMed instead of the local index. It does
not read the artifact and does not apply the dense score gate. Its
evidence score is a MedCPT logit, or the 1-based PubMed rank when the
reranker is ``none``. The live prompt is ``live_v2``. With MedCPT, no
abstract or a top-1 logit below ``live_min_rerank_score`` (default 0)
returns ``insufficient_evidence`` and does not call Gemini.
``out_of_scope`` is only the model's label for a question that is not
biomedical or clinical. ``reranker="none"`` has no logit, so that score
floor stays off and a warning is logged.
Not medical advice.
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path

from rag.core import build_context, parse_label
from rag.embedding import (
    DTYPE,
    INDEX_TYPE,
    METRIC,
    MODEL_ID,
    NORMALIZATION,
    POOLING,
    QUERY_BATCH_SIZE,
    TextEmbedder,
)
from rag.gemini import (
    DEFAULT_GENERATION_MODEL,
    GeminiRequestError,
    GenerationResult,
    gemini_client_from_environment,
)
from rag.prompts import LIVE_PROMPT_ID, PROMPT_ID, accepted_sources, render_prompt


DEFAULT_MIN_SCORE = 0.68
logger = logging.getLogger("rag.engine")


def _resolve_min_score(value: float | None) -> float:
    """Use an explicit score, otherwise ``RAG_MIN_SCORE``, otherwise 0.68."""
    if value is None:
        raw = os.environ.get("RAG_MIN_SCORE", "").strip()
        value = DEFAULT_MIN_SCORE if not raw else raw
    if isinstance(value, str):
        try:
            value = float(value)
        except ValueError:
            raise ValueError("RAG_MIN_SCORE must be a finite number") from None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("min_score must be a finite number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("min_score must be a finite number")
    return value


def _resolve_live_min_score(value: float) -> float:
    """Accept the live logit floor. The default 0 blocks a negative top logit."""
    if isinstance(value, str):
        try:
            value = float(value)
        except ValueError:
            raise ValueError("live_min_rerank_score must be a finite number") from None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("live_min_rerank_score must be a finite number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("live_min_rerank_score must be a finite number")
    return value


@dataclass(frozen=True)
class RAGConfig:
    """Where the index lives and how many chunks to return."""

    artifact_dir: Path
    device: str
    top_k: int = 10
    generation_model: str = DEFAULT_GENERATION_MODEL
    prompt_id: str = PROMPT_ID
    min_score: float | None = None
    reranker: str = "none"
    rerank_candidates: int = 50
    retriever: str = "faiss"
    live_retmax: int = 20
    live_cache_dir: Path | None = None
    live_min_rerank_score: float = 0.0

    def __post_init__(self) -> None:
        artifact_dir = Path(self.artifact_dir)
        if not isinstance(self.device, str) or not self.device.strip():
            raise ValueError("device must be a non-empty string")
        if isinstance(self.top_k, bool) or not isinstance(self.top_k, int) or self.top_k < 1:
            raise ValueError("top_k must be a positive integer")
        if not isinstance(self.generation_model, str) or not self.generation_model.strip():
            raise ValueError("generation_model must be a non-empty string")
        if not isinstance(self.prompt_id, str) or not self.prompt_id.strip():
            raise ValueError("prompt_id must be a non-empty string")
        object.__setattr__(self, "artifact_dir", artifact_dir)
        object.__setattr__(self, "device", self.device.strip())
        object.__setattr__(self, "generation_model", self.generation_model.strip())
        object.__setattr__(self, "prompt_id", self.prompt_id.strip())
        object.__setattr__(self, "min_score", _resolve_min_score(self.min_score))
        if self.reranker not in ("none", "medcpt"):
            raise ValueError("reranker must be 'none' or 'medcpt'")
        if (
            isinstance(self.rerank_candidates, bool)
            or not isinstance(self.rerank_candidates, int)
            or self.rerank_candidates < 1
        ):
            raise ValueError("rerank_candidates must be a positive integer")
        if self.reranker != "none" and self.rerank_candidates < self.top_k:
            raise ValueError("rerank_candidates must be >= top_k")
        if self.retriever not in ("faiss", "live"):
            raise ValueError("retriever must be 'faiss' or 'live'")
        if (
            isinstance(self.live_retmax, bool)
            or not isinstance(self.live_retmax, int)
            or not 1 <= self.live_retmax <= 50
        ):
            raise ValueError("live_retmax must be an integer from 1 to 50")
        if self.live_cache_dir is not None:
            object.__setattr__(self, "live_cache_dir", Path(self.live_cache_dir))
        object.__setattr__(self, "live_min_rerank_score", _resolve_live_min_score(self.live_min_rerank_score))


@dataclass(frozen=True)
class Evidence:
    """One retrieved chunk.

    On the FAISS path, ``score`` is the index inner product. It is not a
    probability. On the live path, ``score`` is the MedCPT logit when
    ``score_kind`` is ``medcpt_logit`` (higher is better), or the 1-based
    PubMed rank when ``score_kind`` is ``pubmed_rank`` (1 is the first hit).
    ``year``, ``journal``, ``url``, and ``title`` are set for live PubMed
    records and stay empty for FAISS chunks. ``text`` is still
    ``Title. Abstract``; ``title`` is the heading shown to a reader.
    """

    rank: int
    chunk_id: int
    pubid: int | str
    text: str
    score: float
    year: str = ""
    journal: str = ""
    url: str = ""
    score_kind: str = ""
    title: str = ""


class RAGEngine:
    """Retrieve PubMed passages and ask the configured generator."""

    def __init__(self, config: RAGConfig, client=None, *, reranker=None, retriever=None) -> None:
        if not isinstance(config, RAGConfig):
            raise TypeError("config must be a RAGConfig")
        if client is not None and not callable(getattr(client, "generate", None)):
            raise TypeError("client must provide generate(prompt, model)")
        self.config = config
        self._client = client
        self._injected_reranker = reranker
        self._injected_retriever = retriever
        self._live_retriever = None
        self._reranker_impl = None
        self._loaded = False
        self._index = None
        self._rows: list[dict] | None = None
        self._manifest: dict | None = None
        self._embedder = None

    @property
    def loaded(self) -> bool:
        return self._loaded

    def load_resources(self, embedder=None) -> None:
        """Read the artifact and prepare the embedder.

        The default embedder is ``BAAI/bge-small-en-v1.5`` at the manifest
        revision, on ``config.device``. Pass ``embedder`` only to substitute
        that load; artifact checks still run. A second call keeps the first
        resources.
        """
        if self.config.retriever == "live":
            self._load_live(embedder)
            return
        if self._loaded:
            return
        index, rows, manifest = self._read_artifact()
        if embedder is None:
            embedder = self._load_manifest_embedder(manifest)
        elif not callable(getattr(embedder, "embed", None)):
            raise TypeError("embedder must provide embed(texts)")
        self._index = index
        self._rows = rows
        self._manifest = manifest
        self._embedder = embedder
        self._loaded = True

    def retrieve(self, question: str) -> list[Evidence]:
        """Return the chunks that would enter the prompt, in prompt order.

        With ``retriever="faiss"`` and ``reranker="none"`` this is the dense
        top-k in index order. With ``medcpt`` it is the reranked top-k.
        ``score`` on that path is the dense inner product of that chunk,
        never a cross-encoder logit. The live path returns PubMed abstracts
        and puts a MedCPT logit, or a PubMed rank, in ``score``.

        Raises:
            RuntimeError: ``load_resources`` has not completed.
            ValueError: ``question`` is empty or only whitespace.
        """
        if self.config.retriever == "live":
            return self._retrieve_live(question)
        hits = self._dense_hits(question)
        if self.config.reranker == "none":
            return hits
        evidence, _meta = self._rerank_hits(question, hits)
        return evidence

    def reranker_info(self) -> dict[str, object] | None:
        """Load the configured reranker and describe it. ``none`` loads nothing."""
        if self.config.reranker == "none":
            return None
        impl = self._ensure_reranker()
        return {
            "name": self.config.reranker,
            "revision": impl.revision,
            "dtype": impl.dtype,
            "batch_size": impl.batch_size,
            "device": impl.device_name,
        }

    def answer(self, question: str) -> dict[str, object]:
        """Retrieve evidence and generate a label for this ``question``.

        The payload contains ``label``, ``raw_response``, ``evidence``,
        ``latency_seconds``, ``rate_limit_wait_seconds``, ``generation_seconds``,
        ``generation_attempts``, ``sources``, and ``prompt_id``. ``latency_seconds`` is the wall time of
        this call, including any rate-limit wait. ``sources`` lists 1-based
        passage numbers accepted from the response. A generator exception
        propagates; it is not turned into ``maybe`` or ``parse_fail``.

        When the dense rank-1 score is below ``config.min_score``, the label
        is ``out_of_scope``. That score is the inner product from before any
        rerank. The return includes that ``top1_score`` and ``latency_seconds``,
        with empty ``sources``. It does not build a prompt, call Gemini, call
        the reranker, or acquire the rate limiter. A score equal to
        ``min_score`` is in scope. An in-scope reranked answer still reports
        that same dense rank-1 value as ``top1_score``.

        ``retriever="live"`` does not use that gate. An empty abstract list
        is ``out_of_scope`` and does not call Gemini. A live score is not a
        dense inner product.

        Raises:
            RuntimeError: ``load_resources`` has not completed.
            ValueError: ``question`` is empty or only whitespace.
        """
        if self.config.retriever == "live":
            return self._answer_live(question)
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string")
        started = time.perf_counter()
        hits = self._dense_hits(question)
        if not hits:
            raise RuntimeError("retrieve returned no passages")
        top1_score = float(hits[0].score)
        shown = hits[: self.config.top_k]
        if top1_score < self.config.min_score:
            return {
                "label": "out_of_scope",
                "raw_response": "",
                "evidence": _evidence_dicts(shown),
                "latency_seconds": time.perf_counter() - started,
                "rate_limit_wait_seconds": 0.0,
                "generation_seconds": 0.0,
                "sources": [],
                "prompt_id": self.config.prompt_id,
                "top1_score": top1_score,
                "generation_attempts": 0,
            }
        if self.config.reranker == "none":
            evidence = shown
            rerank_meta = None
        else:
            evidence, rerank_meta = self._rerank_hits(question, hits)
        context = build_context([(item.pubid, item.text) for item in evidence])
        prompt = render_prompt(question, context, self.config.prompt_id)
        client = self._client
        if client is None:
            client = gemini_client_from_environment()
        call_started = time.perf_counter()
        try:
            generated = client.generate(prompt, self.config.generation_model)
        except GeminiRequestError as exc:
            exc.evidence = _evidence_dicts(evidence)
            exc.rerank = rerank_meta
            exc.top1_score = top1_score
            raise
        call_elapsed = time.perf_counter() - call_started
        raw, rate_limit_wait_seconds, generation_seconds, generation_attempts = _unpack_generation(
            generated, call_elapsed
        )
        payload: dict[str, object] = {
            "label": parse_label(raw),
            "raw_response": raw,
            "evidence": _evidence_dicts(evidence),
            "latency_seconds": time.perf_counter() - started,
            "rate_limit_wait_seconds": rate_limit_wait_seconds,
            "generation_seconds": generation_seconds,
            "generation_attempts": generation_attempts,
            "sources": accepted_sources(raw, len(evidence)),
            "prompt_id": self.config.prompt_id,
        }
        if rerank_meta is not None:
            payload["top1_score"] = top1_score
            payload["rerank"] = rerank_meta
        return payload

    def _dense_hits(self, question: str) -> list[Evidence]:
        if not self._loaded:
            raise RuntimeError("RAGEngine.load_resources() has not been called")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string")
        rows = self._rows
        index = self._index
        embedder = self._embedder
        if rows is None or index is None or embedder is None:
            raise RuntimeError("RAGEngine.load_resources() has not been called")

        import numpy as np

        fetch_k = self.config.top_k if self.config.reranker == "none" else self.config.rerank_candidates
        vectors = np.asarray(embedder.embed([question]))
        if vectors.ndim != 2 or vectors.shape != (1, index.d):
            raise RuntimeError(
                f"query embedding shape {getattr(vectors, 'shape', None)} "
                f"does not match index dimension {index.d}"
            )
        matrix = np.ascontiguousarray(vectors, dtype=np.float32)
        scores, ids = index.search(matrix, fetch_k)
        evidence: list[Evidence] = []
        for offset, chunk_id in enumerate(ids[0].tolist()):
            chunk_id = int(chunk_id)
            if chunk_id < 0 or chunk_id >= len(rows):
                raise RuntimeError(f"search returned invalid chunk id {chunk_id}")
            row = rows[chunk_id]
            evidence.append(
                Evidence(
                    rank=offset + 1,
                    chunk_id=chunk_id,
                    pubid=row["pubid"],
                    text=row["text"],
                    score=float(scores[0, offset]),
                )
            )
        return evidence

    def _ensure_reranker(self):
        if self._reranker_impl is not None:
            return self._reranker_impl
        if self._injected_reranker is not None:
            impl = self._injected_reranker
        else:
            from rag.rerank import MedCPTReranker

            impl = MedCPTReranker(device=self.config.device)
        if not callable(getattr(impl, "load", None)) or not callable(getattr(impl, "rerank", None)):
            raise TypeError("reranker must provide load() and rerank(query, texts)")
        impl.load()
        self._reranker_impl = impl
        return impl

    def _rerank_hits(self, question: str, hits: list[Evidence]) -> tuple[list[Evidence], dict[str, object]]:
        impl = self._ensure_reranker()
        result = impl.rerank(question, [item.text for item in hits])
        order = [int(index) for index in result["order"]]
        if sorted(order) != list(range(len(hits))):
            raise RuntimeError("reranker returned an invalid order")
        evidence: list[Evidence] = []
        dense_ranks: list[int] = []
        for rank, index in enumerate(order[: self.config.top_k], start=1):
            item = hits[index]
            dense_ranks.append(item.rank)
            evidence.append(
                Evidence(
                    rank=rank,
                    chunk_id=item.chunk_id,
                    pubid=item.pubid,
                    text=item.text,
                    score=item.score,
                )
            )
        meta = {
            "ms": float(result["ms"]),
            "dense_ranks": dense_ranks,
            "ranks": [item.rank for item in evidence],
        }
        raw_scores = result.get("scores")
        if raw_scores is not None:
            scores = [float(score) for score in raw_scores]
            if len(scores) != len(hits):
                raise RuntimeError("reranker returned the wrong number of scores")
            # Log the logit of the passage placed first. Evidence scores stay dense.
            meta["top1_logit"] = scores[order[0]]
        return evidence, meta

    def warmup_reranker(self) -> None:
        """Load MedCPT and score one pair so the first question skips model load.

        ``reranker="none"`` does nothing. A CUDA request still fails when CUDA
        is absent; this does not fall back to CPU.
        """
        if self.config.reranker != "medcpt":
            return
        impl = self._ensure_reranker()
        impl.rerank("warmup", ["warmup"])

    def _load_live(self, embedder) -> None:
        if self._loaded:
            return
        if embedder is not None:
            raise TypeError("live retrieval does not use an embedder")
        retriever = self._injected_retriever
        if retriever is None:
            from rag.pubmed_live import LivePubMedRetriever

            retriever = LivePubMedRetriever(
                retmax=self.config.live_retmax,
                cache_dir=self.config.live_cache_dir,
            )
        if not callable(getattr(retriever, "retrieve", None)):
            raise TypeError("retriever must provide retrieve(question)")
        self._live_retriever = retriever
        self._loaded = True

    def _retrieve_live(self, question: str) -> list[Evidence]:
        evidence, _found = self._live_search(question)
        if self.config.reranker == "none" or not evidence:
            return evidence[: self.config.top_k]
        reranked, _meta, _truncated = self._rerank_live(question, evidence)
        return reranked

    def _live_search(self, question: str):
        if not self._loaded or self._live_retriever is None:
            raise RuntimeError("RAGEngine.load_resources() has not been called")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string")
        found = self._live_retriever.retrieve(question)
        evidence = [
            Evidence(
                rank=offset + 1,
                chunk_id=offset,
                pubid=article.pmid,
                text=article.text,
                score=float(offset + 1),
                year=article.year,
                journal=article.journal,
                url=article.url,
                score_kind="pubmed_rank",
                title=article.title,
            )
            for offset, article in enumerate(found.articles)
        ]
        return evidence, found

    def _rerank_live(self, question: str, hits: list[Evidence]):
        """Reorder live abstracts. ``score`` becomes the MedCPT logit."""
        from rag.rerank import MAX_LENGTH

        impl = self._ensure_reranker()
        texts = [item.text for item in hits]
        counter = getattr(impl, "count_truncated", None)
        truncated = int(counter(question, texts)) if callable(counter) else 0
        logger.info(
            "live MedCPT truncated %s of %s passages at %s tokens",
            truncated,
            len(hits),
            MAX_LENGTH,
        )
        result = impl.rerank(question, texts)
        order = [int(index) for index in result["order"]]
        if sorted(order) != list(range(len(hits))):
            raise RuntimeError("reranker returned an invalid order")
        scores = [float(score) for score in result["scores"]]
        if len(scores) != len(hits):
            raise RuntimeError("reranker returned the wrong number of scores")
        evidence: list[Evidence] = []
        pubmed_ranks: list[int] = []
        for rank, index in enumerate(order[: self.config.top_k], start=1):
            item = hits[index]
            pubmed_ranks.append(item.rank)
            evidence.append(
                Evidence(
                    rank=rank,
                    chunk_id=item.chunk_id,
                    pubid=item.pubid,
                    text=item.text,
                    score=scores[index],
                    year=item.year,
                    journal=item.journal,
                    url=item.url,
                    score_kind="medcpt_logit",
                    title=item.title,
                )
            )
        meta = {
            "ms": float(result["ms"]),
            "pubmed_ranks": pubmed_ranks,
            "ranks": [item.rank for item in evidence],
            "truncated_at_512": truncated,
        }
        return evidence, meta, truncated

    def _answer_live(self, question: str) -> dict[str, object]:
        """Answer from PubMed. An empty abstract list does not call Gemini."""
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string")
        started = time.perf_counter()
        hits, found = self._live_search(question)
        retrieval = found.meta()
        rerank_meta = None
        if self.config.reranker == "none" or not hits:
            evidence = hits[: self.config.top_k]
            retrieval["truncated_at_512"] = 0
        else:
            evidence, rerank_meta, truncated = self._rerank_live(question, hits)
            retrieval["truncated_at_512"] = truncated
        if not evidence or self._live_logit_below_floor(evidence):
            payload = {
                "label": "insufficient_evidence",
                "raw_response": "",
                "evidence": _evidence_dicts(evidence),
                "latency_seconds": time.perf_counter() - started,
                "rate_limit_wait_seconds": 0.0,
                "generation_seconds": 0.0,
                "sources": [],
                "prompt_id": LIVE_PROMPT_ID,
                "retrieval": retrieval,
                "generation_attempts": 0,
            }
            if rerank_meta is not None:
                payload["rerank"] = rerank_meta
            return payload
        context = build_context([(item.pubid, item.text) for item in evidence])
        prompt = render_prompt(question, context, LIVE_PROMPT_ID)
        client = self._client
        if client is None:
            client = gemini_client_from_environment()
        call_started = time.perf_counter()
        try:
            generated = client.generate(prompt, self.config.generation_model)
        except GeminiRequestError as exc:
            exc.retrieval = retrieval
            exc.evidence = _evidence_dicts(evidence)
            exc.rerank = rerank_meta
            raise
        call_elapsed = time.perf_counter() - call_started
        raw, rate_limit_wait_seconds, generation_seconds, generation_attempts = _unpack_generation(
            generated, call_elapsed
        )
        label = parse_label(raw)
        if label in ("out_of_scope", "insufficient_evidence"):
            sources: list[int] = []
        else:
            sources = accepted_sources(raw, len(evidence))
        payload: dict[str, object] = {
            "label": label,
            "raw_response": raw,
            "evidence": _evidence_dicts(evidence),
            "latency_seconds": time.perf_counter() - started,
            "rate_limit_wait_seconds": rate_limit_wait_seconds,
            "generation_seconds": generation_seconds,
            "sources": sources,
            "prompt_id": LIVE_PROMPT_ID,
            "retrieval": retrieval,
            "generation_attempts": generation_attempts,
        }
        if rerank_meta is not None:
            payload["rerank"] = rerank_meta
        return payload

    def _live_logit_below_floor(self, evidence: list[Evidence]) -> bool:
        """True when MedCPT's top logit is below the live floor.

        ``reranker="none"`` stores a PubMed rank, not a logit, so the floor
        stays off and a warning is logged.
        """
        if self.config.reranker != "medcpt":
            logger.warning(
                "live score floor is off because reranker=%s has no MedCPT logit",
                self.config.reranker,
            )
            return False
        top = evidence[0]
        if top.score_kind != "medcpt_logit":
            logger.warning("live score floor is off because the top score is not a MedCPT logit")
            return False
        return float(top.score) < self.config.live_min_rerank_score

    def _read_artifact(self):
        import faiss

        directory = self.config.artifact_dir
        manifest_path = directory / "manifest.json"
        index_path = directory / "index.faiss"
        metadata_path = directory / "metadata.jsonl"
        for path in (manifest_path, index_path, metadata_path):
            if not path.is_file():
                raise FileNotFoundError(path)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        _check_manifest(manifest)
        index = faiss.read_index(str(index_path))
        rows = _read_metadata(metadata_path)
        if self.config.reranker == "none":
            _check_alignment(index, rows, manifest, self.config.top_k)
        else:
            _check_alignment(
                index,
                rows,
                manifest,
                self.config.rerank_candidates,
                "rerank_candidates",
            )
        return index, rows, manifest

    def _load_manifest_embedder(self, manifest: dict) -> TextEmbedder:
        import torch
        from transformers import AutoModel, AutoTokenizer

        device_name = self.config.device
        if device_name.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(
                f"device {device_name!r} was requested but CUDA is not available"
            )
        device = torch.device(device_name)
        model_id = manifest["model"]["id"]
        revision = manifest["model"]["requested_revision"]
        tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
        model = AutoModel.from_pretrained(model_id, revision=revision)
        model.to(device)
        parameter = next(model.parameters())
        if parameter.dtype != torch.float32:
            raise RuntimeError(f"model dtype is {parameter.dtype}, expected float32")
        if parameter.device.type != device.type:
            raise RuntimeError(f"model parameter is on {parameter.device}, expected {device}")
        if device.index is not None and parameter.device.index != device.index:
            raise RuntimeError(f"model parameter is on {parameter.device}, expected {device}")
        return TextEmbedder(tokenizer, model, device, batch_size=QUERY_BATCH_SIZE)


def _unpack_generation(generated, call_elapsed: float) -> tuple[str, float, float, int]:
    """Text, rate-limit wait, generation time, and attempt count for one call.

    A client that returns a plain string counts as one attempt. The attempt
    count includes retries that happened inside that call.
    """
    if isinstance(generated, GenerationResult):
        raw = generated.text if generated.text is not None else ""
        if not isinstance(raw, str):
            raise TypeError("generation client must return a string")
        return (
            raw,
            generated.rate_limit_wait_seconds,
            generated.generation_seconds,
            generated.attempts,
        )
    if generated is None:
        generated = ""
    if not isinstance(generated, str):
        raise TypeError("generation client must return a string")
    return generated, 0.0, call_elapsed, 1


def _evidence_dicts(evidence: list[Evidence]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for item in evidence:
        row: dict[str, object] = {
            "rank": item.rank,
            "chunk_id": item.chunk_id,
            "pubid": item.pubid,
            "text": item.text,
            "score": item.score,
        }
        for key in ("year", "journal", "url", "score_kind", "title"):
            value = getattr(item, key, "")
            if value:
                row[key] = value
        rows.append(row)
    return rows


def _require_text(value, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise RuntimeError(f"manifest {label} is missing")
    return value


def _check_manifest(manifest: dict) -> None:
    if not isinstance(manifest, dict):
        raise RuntimeError("manifest is not an object")
    model = manifest.get("model")
    if not isinstance(model, dict):
        raise RuntimeError("manifest is missing model")
    model_id = model.get("id")
    if model_id != MODEL_ID:
        raise RuntimeError(f"manifest model.id={model_id!r}, expected {MODEL_ID!r}")
    requested = _require_text(model.get("requested_revision"), "model.requested_revision")
    observed = model.get("observed_commit_hash")
    if observed is not None and observed != requested:
        raise RuntimeError(
            f"manifest model observed commit {observed} != requested revision {requested}"
        )
    expected = {
        "pooling": POOLING,
        "normalization": NORMALIZATION,
        "metric": METRIC,
        "index": INDEX_TYPE,
        "dtype": DTYPE,
    }
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise RuntimeError(f"manifest {key}={manifest.get(key)!r}, expected {value!r}")
    _positive_int(manifest.get("dimension"), "dimension")
    _positive_int(manifest.get("num_chunks"), "num_chunks")


def _positive_int(value, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise RuntimeError(f"manifest {label} must be a positive integer")
    return value


def _read_metadata(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise RuntimeError(f"metadata line {line_number} is not an object")
            rows.append(row)
    return rows


def _check_alignment(index, rows: list[dict], manifest: dict, top_k: int, limit_name: str = "top_k") -> None:
    import faiss

    if not isinstance(index, faiss.IndexFlatIP):
        raise RuntimeError(f"index type is {type(index).__name__}, expected IndexFlatIP")
    if index.metric_type != faiss.METRIC_INNER_PRODUCT:
        raise RuntimeError(f"index metric_type={index.metric_type}, expected inner product")
    dimension = manifest["dimension"]
    num_chunks = manifest["num_chunks"]
    if index.d != dimension:
        raise RuntimeError(f"index dimension {index.d} != manifest dimension {dimension}")
    if index.ntotal != len(rows) or index.ntotal != num_chunks:
        raise RuntimeError(
            f"index ntotal={index.ntotal}, metadata lines={len(rows)}, "
            f"manifest num_chunks={num_chunks}"
        )
    if top_k > index.ntotal:
        raise RuntimeError(f"{limit_name} {top_k} exceeds index size {index.ntotal}")
    for position, row in enumerate(rows):
        chunk_id = row.get("chunk_id")
        if isinstance(chunk_id, bool) or not isinstance(chunk_id, int) or chunk_id != position:
            raise RuntimeError(f"chunk_id breaks at row {position}")
        pubid = row.get("pubid")
        if isinstance(pubid, bool) or not isinstance(pubid, (int, str)):
            raise RuntimeError(f"metadata pubid is invalid at row {position}")
        if not isinstance(row.get("text"), str):
            raise RuntimeError(f"metadata text is invalid at row {position}")
