"""Score dense and BM25 retrieval on a distractor artifact.

Dense search is the v1 hit rule: chunk rank, first matching pubid, duplicates
kept. BM25 uses ``BM25Okapi`` defaults and ``rag.core.clean_and_tokenize``
with the frozen NLTK English stopword list, which is the notebook tokenizer.

``--check-v1-dense`` is only valid for N=0. It compares dense Recall@5,
Recall@10, MRR@5, and MRR@10 with the v1 result. BM25 numbers are printed
next to the earlier log and do not pass or fail the run.

This script does not call Gemini and does not write into the v1 directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from numbers import Integral
from pathlib import Path

import numpy as np

import build_index
import eval_retrieval
from build_distractor_index import (
    ARTIFICIAL_CONFIG,
    BUILD_STATS_NAME,
    DATASET_ID,
    EXPECTED_BASE_CHUNKS,
    EXPECTED_DATASET_REVISION,
    EXPECTED_MODEL_REVISION,
    LABELED_CONFIG,
    SPLIT,
    bm25_tokenizer_record,
)
from rag.core import clean_and_tokenize
from rag.embedding import (
    DTYPE,
    INDEX_TYPE,
    METRIC,
    MODEL_ID,
    NORMALIZATION,
    POOLING,
    embed_texts,
)

KS = (1, 5, 10)
V1_DENSE_HITS = {5: 197, 10: 198}
V1_DENSE_N = 200
V1_DENSE_RECALL = {5: 0.985, 10: 0.99}
V1_DENSE_MRR = {5: 0.968, 10: 0.969}
BM25_LOG_RECALL_AT_5 = 0.945
BM25_LOG_MRR_AT_5 = 0.920
STOPWORD_COUNT = 198


def english_stopwords() -> set[str]:
    """Load the frozen NLTK English list shipped next to this script."""
    path = Path(__file__).with_name("nltk_english_stopwords.txt")
    words = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(words) != STOPWORD_COUNT or len(set(words)) != STOPWORD_COUNT:
        raise RuntimeError(f"expected {STOPWORD_COUNT} distinct NLTK english stopwords")
    return set(words)


_STOPWORDS: set[str] | None = None


def stopwords() -> set[str]:
    global _STOPWORDS
    if _STOPWORDS is None:
        _STOPWORDS = english_stopwords()
    return _STOPWORDS


def tokenize(text: str) -> list[str]:
    """Notebook BM25 tokens: lowercase, strip punctuation, drop NLTK stopwords."""
    return clean_and_tokenize(text, stopwords())


def manifest_sha256(artifact_dir: Path) -> str:
    """SHA-256 hex digest of the raw ``manifest.json`` bytes."""
    path = Path(artifact_dir) / "manifest.json"
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dense_mismatch(summary: dict) -> list[str]:
    """Return reasons the dense block differs from the recorded v1 result."""
    dense = summary.get("metrics", {}).get("dense") if isinstance(summary, dict) else None
    if not isinstance(dense, dict):
        return ["summary has no dense metrics"]
    problems = []
    for k, hits in V1_DENSE_HITS.items():
        block = dense.get(str(k))
        if not isinstance(block, dict):
            problems.append(f"dense metrics missing k={k}")
            continue
        if block.get("hits") != hits or block.get("n") != V1_DENSE_N:
            problems.append(
                f"Recall@{k} hits {block.get('hits')}/{block.get('n')}, expected {hits}/{V1_DENSE_N}"
            )
        recall = block.get("recall")
        if not isinstance(recall, (int, float)) or isinstance(recall, bool):
            problems.append(f"Recall@{k} is missing")
        elif round(float(recall), 3) != V1_DENSE_RECALL[k]:
            problems.append(f"Recall@{k} {recall} rounds to {round(float(recall), 3)}, expected {V1_DENSE_RECALL[k]}")
        mrr = block.get("mrr")
        if not isinstance(mrr, (int, float)) or isinstance(mrr, bool):
            problems.append(f"MRR@{k} is missing")
        elif round(float(mrr), 3) != V1_DENSE_MRR[k]:
            problems.append(f"MRR@{k} {mrr} rounds to {round(float(mrr), 3)}, expected {V1_DENSE_MRR[k]}")
    return problems


def guard_v1_check(summary: dict, enabled: bool) -> list[str]:
    """Validate N=0 dense metrics. Disabled checks return an empty list."""
    if not enabled:
        return []
    n_abstracts = summary.get("n_abstracts")
    if n_abstracts != 0:
        raise ValueError("--check-v1-dense is only valid when N=0")
    return dense_mismatch(summary)


def bm25_rankings(texts: list[str], queries: list[str], k: int) -> list[list[int]]:
    """Return top-k chunk indexes for each query. Ties follow ``numpy.argsort``."""
    from rank_bm25 import BM25Okapi

    if k < 1:
        raise ValueError("k must be positive")
    if not texts or not queries:
        raise ValueError("BM25 needs texts and queries")
    corpus = [tokenize(text) for text in texts]
    model = BM25Okapi(corpus)
    rankings = []
    for query in queries:
        scores = model.get_scores(tokenize(query))
        order = np.argsort(scores)[::-1][:k]
        rankings.append([int(index) for index in order])
    return rankings


def _side(rank: int | None, pubids: list) -> dict:
    return {
        "first_hit_rank": rank,
        "hit_at_1": rank is not None and rank <= 1,
        "hit_at_5": rank is not None and rank <= 5,
        "hit_at_10": rank is not None and rank <= 10,
        "reciprocal_rank_at_1": eval_retrieval.reciprocal_rank(rank, 1),
        "reciprocal_rank_at_5": eval_retrieval.reciprocal_rank(rank, 5),
        "reciprocal_rank_at_10": eval_retrieval.reciprocal_rank(rank, 10),
        "retrieved_pubids": pubids,
    }


def score_retrieved(gold_pubids, retrieved_lists) -> tuple[dict, list[int | None]]:
    """Score one ranked-pubid list per question at k=1, 5, and 10."""
    if len(gold_pubids) != len(retrieved_lists):
        raise ValueError("gold and retrieved lists differ in length")
    ranks = [
        eval_retrieval.first_hit_rank(retrieved, gold)
        for gold, retrieved in zip(gold_pubids, retrieved_lists)
    ]
    metrics = {str(k): eval_retrieval.summarize_ranks(ranks, k) for k in KS}
    return metrics, ranks


def _require_count(value, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or int(value) < 0:
        raise RuntimeError(f"manifest {label} must be a non-negative integer")
    return int(value)


def _check_manifest(manifest: dict) -> None:
    base = manifest.get("base")
    distractor = manifest.get("distractor")
    model = manifest.get("model")
    if not isinstance(base, dict) or not isinstance(distractor, dict) or not isinstance(model, dict):
        raise RuntimeError("manifest is missing base, distractor, or model")
    if (
        base.get("dataset_id") != DATASET_ID
        or base.get("config") != LABELED_CONFIG
        or base.get("split") != SPLIT
        or base.get("requested_revision") != EXPECTED_DATASET_REVISION
    ):
        raise RuntimeError("manifest base dataset does not describe the v1 pqa_labeled train split")
    if (
        distractor.get("dataset_id") != DATASET_ID
        or distractor.get("config") != ARTIFICIAL_CONFIG
        or distractor.get("split") != SPLIT
        or distractor.get("requested_revision") != EXPECTED_DATASET_REVISION
    ):
        raise RuntimeError("manifest distractor dataset does not describe pqa_artificial train")
    if model.get("id") != MODEL_ID or model.get("requested_revision") != EXPECTED_MODEL_REVISION:
        raise RuntimeError(
            f"manifest model {model.get('id')!r} {model.get('requested_revision')!r} "
            f"!= {MODEL_ID} {EXPECTED_MODEL_REVISION}"
        )
    for key, expected in (
        ("pooling", POOLING),
        ("normalization", NORMALIZATION),
        ("metric", METRIC),
        ("index", INDEX_TYPE),
        ("dtype", DTYPE),
    ):
        if manifest.get(key) != expected:
            raise RuntimeError(f"manifest {key}={manifest.get(key)!r}, expected {expected!r}")
    base_chunks = _require_count(base.get("num_chunks"), "base.num_chunks")
    if base_chunks != EXPECTED_BASE_CHUNKS:
        raise RuntimeError(
            f"manifest base.num_chunks={base_chunks}, expected {EXPECTED_BASE_CHUNKS}"
        )
    extra_chunks = _require_count(distractor.get("num_chunks"), "distractor.num_chunks")
    total = _require_count(manifest.get("num_chunks"), "num_chunks")
    if total != base_chunks + extra_chunks:
        raise RuntimeError(
            f"manifest num_chunks={total} != base {base_chunks} + distractor {extra_chunks}"
        )
    _require_count(distractor.get("n_abstracts"), "distractor.n_abstracts")
    _require_count(
        distractor.get("labeled_pubids_found_in_artificial"),
        "distractor.labeled_pubids_found_in_artificial",
    )
    _require_count(
        distractor.get("artificial_duplicate_rows_dropped"),
        "distractor.artificial_duplicate_rows_dropped",
    )
    digest = base.get("manifest_sha256")
    if not isinstance(digest, str) or len(digest) != 64:
        raise RuntimeError("manifest base.manifest_sha256 is missing")


def load_artifact(artifact_dir: Path):
    """Load a distractor index. This is not the v1 manifest checker."""
    import faiss

    artifact_dir = Path(artifact_dir)
    manifest = json.loads((artifact_dir / "manifest.json").read_text(encoding="utf-8"))
    _check_manifest(manifest)
    index = build_index.load_index(artifact_dir / "index.faiss")
    rows = build_index.read_metadata(artifact_dir / "metadata.jsonl")
    if not isinstance(index, faiss.IndexFlatIP):
        raise RuntimeError(f"index type is {type(index).__name__}, expected IndexFlatIP")
    if index.metric_type != faiss.METRIC_INNER_PRODUCT:
        raise RuntimeError(f"index metric_type={index.metric_type}, expected inner product")
    if index.d != manifest["dimension"]:
        raise RuntimeError(f"index dimension {index.d} != manifest {manifest['dimension']}")
    if index.ntotal != len(rows) or index.ntotal != manifest["num_chunks"]:
        raise RuntimeError(
            f"index ntotal={index.ntotal}, metadata={len(rows)}, manifest={manifest['num_chunks']}"
        )
    for row_index, row in enumerate(rows):
        if row.get("chunk_id") != row_index:
            raise RuntimeError(f"chunk_id breaks at row {row_index}")
    return index, rows, manifest


def read_build_stats(artifact_dir: Path) -> dict:
    payload = json.loads((Path(artifact_dir) / BUILD_STATS_NAME).read_text(encoding="utf-8"))
    value = payload.get("embed_seconds")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        raise RuntimeError("embed_seconds is invalid")
    payload["embed_seconds"] = float(value)
    resources = payload.get("resources")
    if resources is not None and not isinstance(resources, dict):
        raise RuntimeError("build_stats resources is not an object")
    return payload


def read_embed_seconds(artifact_dir: Path) -> float:
    return read_build_stats(artifact_dir)["embed_seconds"]


def assert_prefix_matches_base(index, rows, base_dir: Path, manifest: dict) -> None:
    """The leading chunks and vectors must be the untouched v1 artifact."""
    base_dir = Path(base_dir)
    base_manifest = json.loads((base_dir / "manifest.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256((base_dir / "manifest.json").read_bytes()).hexdigest()
    if digest != manifest["base"]["manifest_sha256"]:
        raise RuntimeError("v1 manifest hash does not match the distractor manifest")
    if base_manifest["dataset"]["requested_revision"] != manifest["base"]["requested_revision"]:
        raise RuntimeError("v1 dataset revision does not match the distractor manifest")
    base_rows = build_index.read_metadata(base_dir / "metadata.jsonl")
    n = manifest["base"]["num_chunks"]
    if n != len(base_rows) or n > len(rows):
        raise RuntimeError(f"base prefix length {n} does not match metadata {len(base_rows)}")
    for position, (got, expected) in enumerate(zip(rows[:n], base_rows)):
        if got["pubid"] != expected["pubid"] or got["text"] != expected["text"]:
            raise RuntimeError(f"metadata prefix differs at row {position}")
        if got["chunk_id"] != position:
            raise RuntimeError(f"chunk_id breaks at row {position}")
    base_index = build_index.load_index(base_dir / "index.faiss")
    expected_vectors = np.ascontiguousarray(base_index.reconstruct_n(0, n), dtype=np.float32)
    got_vectors = np.ascontiguousarray(index.reconstruct_n(0, n), dtype=np.float32)
    if not np.array_equal(got_vectors, expected_vectors):
        raise RuntimeError("vector prefix does not match the v1 index")


def make_summary(
    *,
    artifact_dir: Path,
    base_dir: Path,
    manifest: dict,
    embed_seconds: float,
    manifest_hash: str,
    n: int,
    batch_size: int,
    dense_metrics: dict,
    bm25_metrics: dict,
    device: dict,
    resources: dict | None = None,
) -> dict:
    distractor = manifest["distractor"]
    summary = {
        "artifact_dir": str(Path(artifact_dir)),
        "base_dir": str(Path(base_dir)),
        "n_abstracts": distractor["n_abstracts"],
        "num_chunks": manifest["num_chunks"],
        "embed_seconds": embed_seconds,
        "artifact_manifest_hash": manifest_hash,
        "artifact_manifest_hash_algorithm": "sha256",
        "labeled_pubids_found_in_artificial": distractor["labeled_pubids_found_in_artificial"],
        "artificial_duplicate_rows_dropped": distractor["artificial_duplicate_rows_dropped"],
        "n": n,
        "order": "first train rows, dataset order, no shuffle",
        "seed": distractor["seed"],
        "batch_size": batch_size,
        "ranking": "chunk",
        "deduplicate_pubid": False,
        "model": {
            "id": manifest["model"]["id"],
            "requested_revision": manifest["model"]["requested_revision"],
        },
        "bm25": bm25_tokenizer_record(),
        "metrics": {"dense": dense_metrics, "bm25": bm25_metrics},
        "device": device,
    }
    if resources:
        summary["resources"] = resources
    if distractor["n_abstracts"] == 0:
        summary["bm25_log_reference"] = {
            "recall_at_5": BM25_LOG_RECALL_AT_5,
            "mrr_at_5": BM25_LOG_MRR_AT_5,
            "note": "Comparison target for N=0. A mismatch does not fail the run.",
        }
    return summary


def _print_report(summary: dict, written: dict[str, Path]) -> None:
    dense = summary["metrics"]["dense"]
    bm25 = summary["metrics"]["bm25"]
    print(
        f"N={summary['n_abstracts']} chunks={summary['num_chunks']} "
        f"embed_seconds={summary['embed_seconds']:.3f}"
    )
    for name, block in (("dense", dense), ("bm25", bm25)):
        recalls = " ".join(f"R@{k}={block[str(k)]['recall']:.6f}" for k in KS)
        mrrs = " ".join(f"MRR@{k}={block[str(k)]['mrr']:.6f}" for k in KS)
        print(f"{name} {recalls} {mrrs}")
    if "bm25_log_reference" in summary:
        reference = summary["bm25_log_reference"]
        got = bm25["5"]
        print(
            f"BM25 N=0 Recall@5={got['recall']:.3f} log {reference['recall_at_5']:.3f} "
            f"MRR@5={got['mrr']:.3f} log {reference['mrr_at_5']:.3f}"
        )
    print(
        "labeled_pubids_found_in_artificial "
        f"{summary['labeled_pubids_found_in_artificial']} "
        "artificial_duplicate_rows_dropped "
        f"{summary['artificial_duplicate_rows_dropped']}"
    )
    print(f"manifest_sha256 {summary['artifact_manifest_hash']}")
    for path in written.values():
        print(path)


def evaluate(
    artifact_dir: Path,
    base_dir: Path,
    out_dir: Path,
    *,
    n: int = 200,
    batch_size: int = 8,
    check_v1_dense: bool = False,
) -> dict[str, Path]:
    """Encode the first n labeled train questions and score dense and BM25."""
    import torch
    from datasets import load_dataset
    from transformers import AutoModel, AutoTokenizer

    if n < 1 or batch_size < 1:
        raise ValueError("n and batch_size must be positive")
    eval_retrieval._refuse_existing(Path(out_dir))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; refusing to evaluate on CPU")

    index, rows, manifest = load_artifact(artifact_dir)
    assert_prefix_matches_base(index, rows, base_dir, manifest)
    if index.ntotal < max(KS):
        raise RuntimeError(f"index has {index.ntotal} vectors, need at least {max(KS)}")
    build_stats = read_build_stats(artifact_dir)
    embed_seconds = build_stats["embed_seconds"]
    digest = manifest_sha256(artifact_dir)

    dataset_revision = manifest["base"]["requested_revision"]
    model_revision = manifest["model"]["requested_revision"]
    dataset = load_dataset(manifest["base"]["dataset_id"], manifest["base"]["config"], revision=dataset_revision)
    train = dataset[manifest["base"]["split"]]
    if len(train) < n:
        raise RuntimeError(f"train split has {len(train)} rows, requested {n}")
    questions = train.select(range(n))
    eval_retrieval._pubids_comparable(questions[0]["pubid"], rows[0]["pubid"])

    device = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=model_revision)
    model = AutoModel.from_pretrained(MODEL_ID, revision=model_revision)
    model.to(device)
    parameter = next(model.parameters())
    if parameter.device.type != "cuda" or parameter.dtype != torch.float32:
        raise RuntimeError(
            f"model parameter is {parameter.device} {parameter.dtype}, expected cuda float32"
        )
    vectors = embed_texts(list(questions["question"]), tokenizer, model, device, batch_size)
    if vectors.shape != (n, index.d) or vectors.dtype != np.float32:
        raise RuntimeError(f"query matrix is {vectors.shape} {vectors.dtype}")

    _scores, ids = build_index.search_index(index, vectors, max(KS))
    dense_pubids = []
    for question_index in range(n):
        neighbor_ids = [int(chunk_id) for chunk_id in ids[question_index].tolist()]
        if any(chunk_id < 0 or chunk_id >= len(rows) for chunk_id in neighbor_ids):
            raise RuntimeError(f"search returned an invalid chunk id for question {question_index}")
        dense_pubids.append(
            [eval_retrieval._json_pubid(rows[chunk_id]["pubid"]) for chunk_id in neighbor_ids]
        )
    gold = [questions[question_index]["pubid"] for question_index in range(n)]
    dense_metrics, dense_ranks = score_retrieved(gold, dense_pubids)

    print(f"scoring BM25 over {len(rows)} chunks", flush=True)
    orders = bm25_rankings([row["text"] for row in rows], list(questions["question"]), max(KS))
    bm25_pubids = [
        [eval_retrieval._json_pubid(rows[chunk_id]["pubid"]) for chunk_id in order]
        for order in orders
    ]
    bm25_metrics, bm25_ranks = score_retrieved(gold, bm25_pubids)

    per_question = []
    for question_index in range(n):
        per_question.append(
            {
                "question_index": question_index,
                "pubid": eval_retrieval._json_pubid(gold[question_index]),
                "question": questions[question_index]["question"],
                "dense": _side(dense_ranks[question_index], dense_pubids[question_index]),
                "bm25": _side(bm25_ranks[question_index], bm25_pubids[question_index]),
            }
        )
    summary = make_summary(
        artifact_dir=artifact_dir,
        base_dir=base_dir,
        manifest=manifest,
        embed_seconds=embed_seconds,
        manifest_hash=digest,
        n=n,
        batch_size=batch_size,
        dense_metrics=dense_metrics,
        bm25_metrics=bm25_metrics,
        device={
            "type": "cuda",
            "name": torch.cuda.get_device_name(device),
            "parameter_device": str(parameter.device),
            "parameter_dtype": str(parameter.dtype),
        },
        resources=build_stats.get("resources"),
    )
    written = eval_retrieval.write_results(out_dir, per_question, summary)
    _print_report(summary, written)
    problems = guard_v1_check(summary, check_v1_dense)
    if problems:
        for problem in problems:
            print(problem, flush=True)
        print("N=0 dense metrics do not match v1. Stopping.", flush=True)
        raise RuntimeError("v1 dense mismatch")
    return written


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate dense and BM25 on a distractor artifact. Does not call Gemini."
    )
    parser.add_argument("--artifact-dir", required=True, type=Path)
    parser.add_argument("--base-dir", required=True, type=Path, help="Read-only v1 artifact directory")
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--n", type=int, default=200, help="First n labeled train questions (default 200)")
    parser.add_argument("--batch-size", type=int, default=8, help="Query encoder batch size (default 8)")
    parser.add_argument(
        "--check-v1-dense",
        action="store_true",
        help="Require N=0 dense Recall@5/10 and MRR@5/10 to match v1",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        evaluate(
            args.artifact_dir,
            args.base_dir,
            args.out_dir,
            n=args.n,
            batch_size=args.batch_size,
            check_v1_dense=args.check_v1_dense,
        )
    except FileExistsError as exc:
        print(exc, flush=True)
        return 2
    except RuntimeError as exc:
        if str(exc) != "v1 dense mismatch":
            raise
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
