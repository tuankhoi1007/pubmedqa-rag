"""Ask one question with live PubMed retrieval.

This calls NCBI E-utilities and, when an abstract is found, Gemini.
``NCBI_EMAIL`` and ``GEMINI_API_KEY`` come from the environment. ``NCBI_API_KEY``
is optional. The script does not print those values.

Usage::

    python scripts/try_live.py "Does aspirin reduce myocardial infarction?"
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

from rag.engine import RAGConfig, RAGEngine


def _load_local_env() -> None:
    """Read a gitignored ``.env`` without overriding variables already set."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(override=False)


def main(argv: list[str] | None = None) -> int:
    """Run one live question and print timings, the label, and cited PMIDs."""
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1 or not args[0].strip():
        print('Usage: python scripts/try_live.py "question"', file=sys.stderr)
        return 2
    question = args[0].strip()
    _load_local_env()
    device = os.environ.get("RAG_DEVICE", "").strip() or "cpu"
    engine = RAGEngine(
        RAGConfig(
            artifact_dir=Path("artifacts/pubmedqa-bge-small-v1"),
            device=device,
            retriever="live",
            reranker="medcpt",
            top_k=10,
        )
    )
    engine.load_resources()
    try:
        warm_started = time.perf_counter()
        engine.warmup_reranker()
        warmup_seconds = time.perf_counter() - warm_started
        result = engine.answer(question)
    finally:
        retriever = getattr(engine, "_live_retriever", None)
        close = getattr(retriever, "close", None)
        if callable(close):
            close()
    _print_result(question, device, result, warmup_seconds)
    return 0


def _print_result(question: str, device: str, result: dict, warmup_seconds: float) -> None:
    retrieval = result.get("retrieval") if isinstance(result.get("retrieval"), dict) else {}
    rerank = result.get("rerank") if isinstance(result.get("rerank"), dict) else {}
    print(f"question: {question}")
    print(f"device: {device}")
    print(f"query_mode: {retrieval.get('query_mode', '')}")
    print(f"query_kind: {retrieval.get('query_kind', '')}")
    print(f"query: {retrieval.get('query', '')}")
    print(f"fallback_query: {retrieval.get('fallback_query', '')}")
    print(f"esearch_count: {retrieval.get('esearch_count', '')}")
    print(f"articles_kept: {retrieval.get('articles_kept', '')}")
    print(f"dropped_no_abstract: {retrieval.get('dropped_no_abstract', '')}")
    print(f"truncated_at_512: {retrieval.get('truncated_at_512', '')}")
    print(f"warmup_seconds: {_seconds(warmup_seconds)}")
    print(f"esearch_seconds: {_seconds(retrieval.get('esearch_seconds'))}")
    print(f"efetch_seconds: {_seconds(retrieval.get('efetch_seconds'))}")
    print(f"rerank_ms: {_seconds(rerank.get('ms'))}")
    print(f"generation_seconds: {_seconds(result.get('generation_seconds'))}")
    print(f"latency_seconds: {_seconds(result.get('latency_seconds'))}")
    print(f"label: {result.get('label', '')}")
    evidence = result.get("evidence") if isinstance(result.get("evidence"), list) else []
    sources = result.get("sources") if isinstance(result.get("sources"), list) else []
    print("cited:")
    cited = False
    for number in sources:
        if isinstance(number, bool) or not isinstance(number, int):
            continue
        if number < 1 or number > len(evidence):
            continue
        item = evidence[number - 1]
        pmid = item.get("pubid", "")
        url = item.get("url") or f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
        print(f"  {pmid} {url}")
        cited = True
    if not cited:
        print("  (none)")


def _seconds(value: object) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return ""
    return f"{float(value):.3f}"


if __name__ == "__main__":
    raise SystemExit(main())
