"""Calibrate a live PubMed MedCPT gate. This script does not call Gemini.

It reuses the on-disk E-utilities cache, searches PubMed for any missing
questions, and scores the kept abstracts with MedCPT. PubMedQA dev questions
are an optimistic group: the source abstract is already in PubMed.
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from rag.pubmed_live import DEFAULT_CACHE_DIR, LivePubMedRetriever, PubmedLiveError
from rag.rerank import MedCPTReranker

SEED = 20261208
DEV_START = 0
DEV_END = 200
SAMPLE_SIZE = 30
ARTIFACT_DIR = ROOT / "artifacts" / "pubmedqa-bge-small-v1"
OUT_OF_SCOPE_PATH = ROOT / "scripts" / "data" / "live_out_of_scope.jsonl"
PROGRESS_PATH = ROOT / "artifacts" / "live-gate-calibration.jsonl"
ANCHORS = (
    {
        "id": "anchor-aspirin",
        "group": "anchor",
        "question": "Does aspirin reduce the risk of myocardial infarction?",
    },
    {
        "id": "anchor-sglt2",
        "group": "anchor",
        "question": (
            "In adults with type 2 diabetes and chronic kidney disease, does treatment "
            "with an SGLT2 inhibitor compared with placebo reduce the risk of kidney "
            "failure, cardiovascular death, or hospitalization for heart failure?"
        ),
    },
    {
        "id": "anchor-france",
        "group": "anchor",
        "question": "what is the capital of France",
    },
)


def main() -> int:
    """Score the fixed dev sample, the saved out-of-scope list, and three anchors."""
    _load_local_env()
    questions = _dev_sample() + _out_of_scope() + [dict(item) for item in ANCHORS]
    done = _load_progress()
    pending = [item for item in questions if _key(item) not in done]
    device = os.environ.get("RAG_DEVICE", "").strip() or "cpu"
    retriever = LivePubMedRetriever(cache_dir=DEFAULT_CACHE_DIR)
    reranker = MedCPTReranker(device=device)
    print(
        f"device={device} cached={len(done)} pending={len(pending)} seed={SEED}",
        flush=True,
    )
    try:
        if pending:
            reranker.load()
        for offset, item in enumerate(pending, start=1):
            print(f"[{offset}/{len(pending)}] start {item['group']} {item['id']}", flush=True)
            row = _score_with_retry(retriever, reranker, item)
            _append_progress(row)
            done[_key(item)] = row
            print(
                f"[{offset}/{len(pending)}] {item['group']} {item['id']} "
                f"kept={row['articles_kept']} mode={row['query_kind']} "
                f"top1={_fmt(row['top1_logit'])}",
                flush=True,
            )
    finally:
        retriever.close()
    ordered = [done[_key(item)] for item in questions]
    _report(ordered)
    return 0


def _score_with_retry(
    retriever: LivePubMedRetriever, reranker: MedCPTReranker, item: dict
) -> dict:
    """Retry one NCBI failure. A 400 is not retried inside the client."""
    delay = 2.0
    for attempt in range(3):
        try:
            return _score_one(retriever, reranker, item)
        except PubmedLiveError as exc:
            if attempt == 2:
                raise
            print(f"retry {item['id']} after {exc}", flush=True)
            time.sleep(delay)
            delay *= 2
    raise RuntimeError(f"unreachable retry for {item['id']}")


def _score_one(retriever: LivePubMedRetriever, reranker: MedCPTReranker, item: dict) -> dict:
    started = time.perf_counter()
    found = retriever.retrieve(item["question"])
    texts = [article.text for article in found.articles]
    top1 = None
    top3_mean = None
    rerank_ms = 0.0
    if texts:
        scored = reranker.rerank(item["question"], texts)
        ordered = [float(scored["scores"][index]) for index in scored["order"]]
        top1 = ordered[0]
        top3_mean = sum(ordered[:3]) / len(ordered[:3])
        rerank_ms = float(scored["ms"])
    return {
        "id": item["id"],
        "group": item["group"],
        "topic": item.get("topic", ""),
        "index": item.get("index"),
        "question": item["question"],
        "query": found.query,
        "query_kind": found.query_kind,
        "query_mode": found.query_mode,
        "fallback_query": found.fallback_query,
        "esearch_count": found.esearch_count,
        "articles_kept": len(found.articles),
        "dropped_no_abstract": found.dropped_no_abstract,
        "top1_logit": top1,
        "top3_mean_logit": top3_mean,
        "rerank_ms": rerank_ms,
        "seconds": time.perf_counter() - started,
    }


def _dev_sample() -> list[dict]:
    examples = _load_dev_examples()
    if len(examples) != DEV_END - DEV_START:
        raise RuntimeError(f"expected {DEV_END - DEV_START} dev questions, got {len(examples)}")
    chosen = sorted(random.Random(SEED).sample(range(DEV_START, DEV_END), SAMPLE_SIZE))
    by_index = {int(row["index"]): row for row in examples}
    return [
        {
            "id": f"dev-{index}",
            "group": "in_scope",
            "index": index,
            "question": by_index[index]["question"],
        }
        for index in chosen
    ]


def _load_dev_examples() -> list[dict]:
    """Train rows ``[0, 200)`` at the revision pinned in the local manifest."""
    from datasets import load_dataset

    manifest = json.loads((ARTIFACT_DIR / "manifest.json").read_text(encoding="utf-8"))
    dataset_block = manifest.get("dataset")
    if not isinstance(dataset_block, dict):
        raise RuntimeError("v1 manifest is missing dataset")
    dataset = load_dataset(
        dataset_block["id"],
        dataset_block["config"],
        revision=dataset_block["requested_revision"],
    )
    train = dataset[dataset_block["split"]]
    selected = train.select(range(DEV_START, DEV_END))
    rows = []
    for offset, row in enumerate(selected):
        question = row["question"]
        if not isinstance(question, str) or not question.strip():
            raise RuntimeError(f"train index {DEV_START + offset} has an empty question")
        rows.append({"index": DEV_START + offset, "question": question.strip()})
    return rows


def _out_of_scope() -> list[dict]:
    rows = []
    for line in OUT_OF_SCOPE_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        item["group"] = "out_of_scope"
        rows.append(item)
    if len(rows) != SAMPLE_SIZE:
        raise RuntimeError(f"expected {SAMPLE_SIZE} out-of-scope questions, got {len(rows)}")
    return rows


def _report(rows: list[dict]) -> None:
    print("\nPer question", flush=True)
    print("group\tid\tmode\tkept\ttop1\ttop3_mean\tquery", flush=True)
    for row in rows:
        print(
            f"{row['group']}\t{row['id']}\t{row['query_kind']}\t{row['articles_kept']}\t"
            f"{_fmt(row['top1_logit'])}\t{_fmt(row['top3_mean_logit'])}\t{row['query']}",
            flush=True,
        )
    print("\nTop-1 logit distribution (questions with at least one abstract)", flush=True)
    print("group\tn\tempty\tmin\tp10\tmedian\tp90\tmax", flush=True)
    for group in ("in_scope", "out_of_scope"):
        members = [row for row in rows if row["group"] == group]
        scored = [float(row["top1_logit"]) for row in members if row["top1_logit"] is not None]
        empty = sum(row["top1_logit"] is None for row in members)
        stats = _distribution(scored)
        print(
            f"{group}\t{len(members)}\t{empty}\t{_fmt(stats['min'])}\t{_fmt(stats['p10'])}\t"
            f"{_fmt(stats['median'])}\t{_fmt(stats['p90'])}\t{_fmt(stats['max'])}",
            flush=True,
        )
    proposal = _propose_threshold(rows)
    print("\nProposed top-1 threshold", flush=True)
    print(
        "rule: out_of_scope when there is no abstract or top-1 logit < threshold; "
        "the threshold is the 2-decimal midpoint of the gap between the highest "
        "out-of-scope top-1 and the lowest in-scope top-1 above it",
        flush=True,
    )
    print(
        f"oos_max={_fmt(proposal['oos_max'])} in_scope_above={_fmt(proposal['in_scope_above'])} "
        f"threshold={_fmt(proposal['threshold'])} "
        f"in_scope_wrong={proposal['in_scope_wrong']} "
        f"out_of_scope_wrong={proposal['out_of_scope_wrong']}",
        flush=True,
    )
    print("\nAnchors", flush=True)
    for row in rows:
        if row["group"] != "anchor":
            continue
        print(
            f"{row['id']}\tmode={row['query_kind']}\tkept={row['articles_kept']}\t"
            f"top1={_fmt(row['top1_logit'])}\ttop3_mean={_fmt(row['top3_mean_logit'])}",
            flush=True,
        )
    print(
        "\nPubMedQA dev questions leak: the gold abstract is in PubMed, so these "
        "top-1 logits are an optimistic picture of live retrieval.",
        flush=True,
    )


def _propose_threshold(rows: list[dict]) -> dict[str, float | int | None]:
    """Pick a 2-decimal threshold inside the gap above every out-of-scope top-1."""
    in_scores = _scores(rows, "in_scope")
    out_scores = _scores(rows, "out_of_scope")
    if not out_scores or not in_scores:
        return {
            "threshold": 0.0,
            "oos_max": None,
            "in_scope_above": None,
            "in_scope_wrong": 0,
            "out_of_scope_wrong": 0,
        }
    oos_max = max(out_scores)
    above = [score for score in in_scores if score > oos_max]
    if not above:
        return {
            "threshold": oos_max,
            "oos_max": oos_max,
            "in_scope_above": None,
            "in_scope_wrong": _errors(rows, oos_max)[0],
            "out_of_scope_wrong": _errors(rows, oos_max)[1],
        }
    ceiling = min(above)
    midpoint = (oos_max + ceiling) / 2.0
    threshold = round(midpoint, 2)
    if not oos_max < threshold < ceiling:
        threshold = midpoint
    in_wrong, out_wrong = _errors(rows, threshold)
    return {
        "threshold": threshold,
        "oos_max": oos_max,
        "in_scope_above": ceiling,
        "in_scope_wrong": in_wrong,
        "out_of_scope_wrong": out_wrong,
    }


def _scores(rows: list[dict], group: str) -> list[float]:
    return [
        float(row["top1_logit"])
        for row in rows
        if row["group"] == group and row["top1_logit"] is not None
    ]


def _errors(rows: list[dict], threshold: float) -> tuple[int, int]:
    in_wrong = 0
    out_wrong = 0
    for row in rows:
        if row["group"] not in ("in_scope", "out_of_scope"):
            continue
        top1 = row["top1_logit"]
        below = top1 is None or float(top1) < threshold
        if row["group"] == "in_scope":
            in_wrong += int(below)
        else:
            out_wrong += int(not below)
    return in_wrong, out_wrong


def _distribution(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"min": None, "p10": None, "median": None, "p90": None, "max": None}
    ordered = sorted(values)
    return {
        "min": ordered[0],
        "p10": _percentile(ordered, 0.10),
        "median": _percentile(ordered, 0.50),
        "p90": _percentile(ordered, 0.90),
        "max": ordered[-1],
    }


def _percentile(ordered: list[float], fraction: float) -> float:
    """Linear percentile. One observation returns that observation."""
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * fraction
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return ordered[low]
    weight = position - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def _load_progress() -> dict[str, dict]:
    if not PROGRESS_PATH.is_file():
        return {}
    found = {}
    for line in PROGRESS_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        found[_key(row)] = row
    return found


def _append_progress(row: dict) -> None:
    PROGRESS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with PROGRESS_PATH.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _key(item: dict) -> str:
    return f"{item['group']}\n{item['question']}"


def _fmt(value: object) -> str:
    if value is None:
        return ""
    return f"{float(value):.4f}"


def _load_local_env() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(override=False)


if __name__ == "__main__":
    raise SystemExit(main())
