"""Score live_v2 on the same 70 questions. At most 90 Gemini attempts.

Retries inside one question count toward the cap. A question blocked by the
logit floor does not call Gemini. Results are stored under artifacts/ and can
be resumed. The script does not print secrets.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rag.engine import RAGConfig, RAGEngine
from rag.gemini import (
    DEFAULT_GENERATION_MODEL,
    SERVING_MAX_ATTEMPTS,
    GeminiRequestError,
    gemini_client_from_environment,
)

OOS_PATH = ROOT / "scripts" / "data" / "live_out_of_scope_holdout.jsonl"
USER_PATH = ROOT / "scripts" / "data" / "live_user_medical.jsonl"
DEV_PATH = ROOT / "artifacts" / "live-gate-holdout.jsonl"
PROGRESS_PATH = ROOT / "artifacts" / "live-v2-eval.jsonl"
CALL_CAP = 90
DEV_COUNT = 10


class CallCapReached(RuntimeError):
    """The run has already used its Gemini budget."""


class LimitedClient:
    """Count every SDK attempt and stop at the cap before another one starts."""

    def __init__(self, inner, limit: int, already: int) -> None:
        self._inner = inner
        self.limit = limit
        self.calls = already

    def generate(self, prompt, model):
        if self.calls >= self.limit:
            raise CallCapReached(f"stopped at {self.limit} Gemini attempts")
        remaining = self.limit - self.calls
        try:
            result = self._inner.generate(
                prompt,
                model,
                max_attempts=min(SERVING_MAX_ATTEMPTS, remaining),
            )
        except GeminiRequestError as exc:
            self.calls += exc.attempts
            raise
        attempts = getattr(result, "attempts", 1)
        self.calls += attempts
        return result


def main() -> int:
    """Run the check set and print the split refusal table."""
    started = time.perf_counter()
    _load_local_env()
    if not os.environ.get("GEMINI_API_KEY", "").strip():
        print("GEMINI_API_KEY is not set", file=sys.stderr)
        return 2
    if not os.environ.get("NCBI_EMAIL", "").strip():
        print("NCBI_EMAIL is not set", file=sys.stderr)
        return 2
    questions = _questions()
    done = {_key(row): row for row in _read(PROGRESS_PATH)}
    already = sum(int(row.get("attempts") or 0) for row in done.values())
    client = LimitedClient(gemini_client_from_environment(), CALL_CAP, already)
    device = os.environ.get("RAG_DEVICE", "").strip() or "cpu"
    engine = RAGEngine(
        RAGConfig(
            artifact_dir=ROOT / "artifacts" / "pubmedqa-bge-small-v1",
            device=device,
            retriever="live",
            reranker="medcpt",
            top_k=10,
            live_min_rerank_score=0.0,
            generation_model=DEFAULT_GENERATION_MODEL,
        ),
        client=client,
    )
    if engine.config.generation_model != "gemini-3.5-flash-lite":
        raise RuntimeError(f"unexpected model {engine.config.generation_model}")
    engine.load_resources()
    pending = [item for item in questions if _key(item) not in done]
    print(
        f"model={engine.config.generation_model} device={device} prompt=live_v2 "
        f"cached={len(done)} pending={len(pending)} gemini_already={already}",
        flush=True,
    )
    try:
        engine.warmup_reranker()
        for offset, item in enumerate(pending, start=1):
            if client.calls >= CALL_CAP:
                print(f"stopped before {item['id']}: Gemini cap {CALL_CAP}", flush=True)
                break
            print(f"[{offset}/{len(pending)}] start {item['group']} {item['id']}", flush=True)
            before = client.calls
            try:
                result = engine.answer(item["question"])
            except GeminiRequestError as exc:
                row = _error_row(item, exc, client.calls - before)
            except CallCapReached:
                print(f"stopped at {item['id']}: Gemini cap {CALL_CAP}", flush=True)
                break
            else:
                row = _result_row(item, result, client.calls - before)
            _append(row)
            done[_key(item)] = row
            print(
                f"[{offset}/{len(pending)}] {item['group']} {item['id']} "
                f"status={row['status']} label={row['label']} "
                f"attempts={row['attempts']} top1={_fmt(row['top1_logit'])}",
                flush=True,
            )
    finally:
        retriever = getattr(engine, "_live_retriever", None)
        close = getattr(retriever, "close", None)
        if callable(close):
            close()
    ordered = [done[_key(item)] for item in questions if _key(item) in done]
    _report(ordered, client.calls, time.perf_counter() - started)
    return 0


def _questions() -> list[dict]:
    oos = _load_jsonl(OOS_PATH, "oos_holdout", 30)
    user = _load_jsonl(USER_PATH, "user_medical", 30)
    dev_rows = [row for row in _read(DEV_PATH) if row.get("group") == "dev_holdout"]
    dev_rows.sort(key=lambda row: int(row["index"]))
    if len(dev_rows) < DEV_COUNT:
        raise RuntimeError(f"expected at least {DEV_COUNT} dev holdout questions")
    dev = [
        {
            "id": row["id"],
            "group": "dev10",
            "index": int(row["index"]),
            "question": row["question"],
        }
        for row in dev_rows[:DEV_COUNT]
    ]
    return oos + user + dev


def _load_jsonl(path: Path, group: str, expected: int) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        item["group"] = group
        rows.append(item)
    if len(rows) != expected:
        raise RuntimeError(f"{path.name} expected {expected} questions, got {len(rows)}")
    return rows


def _result_row(item: dict, result: dict, attempts: int) -> dict:
    evidence = result.get("evidence") if isinstance(result.get("evidence"), list) else []
    retrieval = result.get("retrieval") if isinstance(result.get("retrieval"), dict) else {}
    return _base_row(
        item,
        status="ok",
        label=result.get("label"),
        attempts=attempts,
        evidence=evidence,
        retrieval=retrieval,
        prompt_id=result.get("prompt_id"),
        sources=result.get("sources") if isinstance(result.get("sources"), list) else [],
        latency_seconds=result.get("latency_seconds"),
        generation_seconds=result.get("generation_seconds"),
        raw_response=result.get("raw_response", ""),
        error_kind=None,
        http_status=None,
    )


def _error_row(item: dict, exc: GeminiRequestError, attempts: int) -> dict:
    retrieval = getattr(exc, "retrieval", None)
    evidence = getattr(exc, "evidence", None)
    return _base_row(
        item,
        status="error",
        label=None,
        attempts=attempts,
        evidence=evidence if isinstance(evidence, list) else [],
        retrieval=retrieval if isinstance(retrieval, dict) else {},
        prompt_id="live_v2",
        sources=[],
        latency_seconds=None,
        generation_seconds=None,
        raw_response="",
        error_kind=exc.kind,
        http_status=exc.status_code,
        exception_type=exc.exception_type,
        retry_after=exc.retry_after,
    )


def _base_row(
    item: dict,
    *,
    status: str,
    label: str | None,
    attempts: int,
    evidence: list,
    retrieval: dict,
    prompt_id: object,
    sources: list,
    latency_seconds: object,
    generation_seconds: object,
    raw_response: object,
    error_kind: str | None,
    http_status: int | None,
    exception_type: str | None = None,
    retry_after: str | None = None,
) -> dict:
    top1 = None
    if evidence and evidence[0].get("score_kind") == "medcpt_logit":
        top1 = float(evidence[0]["score"])
    return {
        "id": item["id"],
        "group": item["group"],
        "index": item.get("index"),
        "question": item["question"],
        "status": status,
        "label": label,
        "error_kind": error_kind,
        "http_status": http_status,
        "exception_type": exception_type,
        "retry_after": retry_after,
        "attempts": attempts,
        "gemini_called": attempts > 0,
        "top1_logit": top1,
        "query_mode": retrieval.get("query_mode"),
        "query": retrieval.get("query"),
        "articles_kept": retrieval.get("articles_kept"),
        "prompt_id": prompt_id,
        "sources": sources,
        "latency_seconds": latency_seconds,
        "generation_seconds": generation_seconds,
        "raw_response": raw_response,
    }


def _report(rows: list[dict], gemini_calls: int, elapsed: float) -> None:
    print("\nLabels by group", flush=True)
    print(
        "group\tn\tout_of_scope\tinsufficient_evidence\tfloor\t"
        "yes_no_maybe\tparse_fail\terror",
        flush=True,
    )
    for group in ("oos_holdout", "user_medical", "dev10"):
        members = [row for row in rows if row["group"] == group]
        if not members:
            continue
        oos = sum(row["label"] == "out_of_scope" for row in members)
        insufficient = [row for row in members if row["label"] == "insufficient_evidence"]
        floor = sum(not row["gemini_called"] for row in insufficient)
        answered = sum(row["label"] in ("yes", "no", "maybe") for row in members)
        failed = sum(row["label"] == "parse_fail" for row in members)
        errors = sum(row["status"] == "error" for row in members)
        print(
            f"{group}\t{len(members)}\t{oos}\t{len(insufficient)}\t{floor}\t"
            f"{answered}\t{failed}\t{errors}",
            flush=True,
        )
    print("\nMisclassified", flush=True)
    any_wrong = False
    for row in rows:
        if _wrong(row):
            any_wrong = True
            print(f"{row['group']}\t{row['id']}\t{row['label']}\t{row['question']}", flush=True)
    if not any_wrong:
        print("(none)", flush=True)
    errors = [row for row in rows if row["status"] == "error"]
    print(f"\nerrors={len(errors)}", flush=True)
    for row in errors:
        print(
            f"{row['group']}\t{row['id']}\tkind={row['error_kind']}\t"
            f"http={row['http_status']}\texception={row.get('exception_type')}\t"
            f"retries={max(0, int(row['attempts']) - 1)}\t"
            f"retry_after={row.get('retry_after')}",
            flush=True,
        )
    retries = sum(max(0, int(row["attempts"]) - 1) for row in rows if int(row["attempts"]) > 0)
    print(f"\nretries={retries}", flush=True)
    print(f"gemini_attempts={gemini_calls}", flush=True)
    print(f"elapsed_seconds={elapsed:.1f}", flush=True)
    print(
        f"dev_indexes={','.join(str(row['index']) for row in rows if row['group'] == 'dev10')}",
        flush=True,
    )


def _wrong(row: dict) -> bool:
    """OOS answered yes/no/maybe, or a medical question labeled out_of_scope.

    insufficient_evidence is a retrieval miss, not a misclassification.
    """
    if row["status"] == "error" or row["label"] == "parse_fail":
        return False
    if row["group"] == "oos_holdout":
        return row["label"] in ("yes", "no", "maybe")
    return row["label"] == "out_of_scope"


def _key(item: dict) -> str:
    return f"{item['group']}\n{item['question']}"


def _fmt(value: object) -> str:
    if value is None:
        return ""
    return f"{float(value):.4f}"


def _read(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _append(row: dict) -> None:
    PROGRESS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with PROGRESS_PATH.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _load_local_env() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(override=False)


if __name__ == "__main__":
    raise SystemExit(main())
