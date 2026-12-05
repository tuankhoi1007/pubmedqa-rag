"""Rerank the dense top-50 of a distractor index with two cross-encoders.

Dense retrieval matches ``eval_distractor``: the same labeled questions, the
same dataset revision, and ``embed_texts`` on CUDA in float32. The index is
only read. Scoring keeps duplicate pubids and takes the first gold chunk.

N=10000 and N=50000 are separate seed-42 draws. The summary says they are
not nested. This script does not call Gemini and does not write artifacts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import threading
import time
from pathlib import Path

import eval_distractor
import eval_retrieval
from rag.embedding import embed_texts

CANDIDATES = 50
TOP_STORED = 10
MAX_LENGTH = 512
QUERY_BATCH_SIZE = 8
RERANK_BATCH_SIZE = 8
V1_MANIFEST_SHA256 = "a065df66c45a3e2152fa54b6afd68115c6ac4db20794c701c5307d88a5a99342"
N50000_HITS = {1: 173, 5: 190, 10: 193}
N50000_RECALL = {1: 0.865, 5: 0.95, 10: 0.965}
N50000_MRR_AT_10 = 0.899
N50000_N = 200
RANK_BINS = ("1", "2-5", "6-10", "11-50", ">50")
SAMPLE_NESTING_NOTE = (
    "The N=10000 and N=50000 corpora are not nested. Both use "
    "numpy.random.Generator(seed=42) and then sort the sampled positions, "
    "but Generator.choice(size=10000) is not a subset of "
    "Generator.choice(size=50000). A curve across N is not a curve over nested corpora."
)
N0_REGRESSION_NOTE = (
    "N=0 has no distractor chunks. These R@1 drops versus bge are a weakness "
    "of the reranker itself, not an effect of distractors."
)
RERANKERS = (
    {"key": "medcpt", "id": "ncbi/MedCPT-Cross-Encoder"},
    {"key": "bge_reranker_base", "id": "BAAI/bge-reranker-base"},
)


def pubids_from_chunk_ids(rows: list[dict], chunk_ids) -> list:
    """Map chunk row ids to pubids. Duplicate pubids stay in this order."""
    pubids = []
    limit = len(rows)
    for raw in chunk_ids:
        chunk_id = int(raw)
        if chunk_id < 0 or chunk_id >= limit:
            raise RuntimeError(f"invalid chunk id {chunk_id}")
        pubids.append(eval_retrieval._json_pubid(rows[chunk_id]["pubid"]))
    return pubids


def rerank_indices(scores) -> list[int]:
    """Higher score first. Equal scores keep the dense order."""
    return sorted(range(len(scores)), key=lambda index: (-float(scores[index]), index))


def rank_bin(rank: int | None) -> str:
    """Bucket a 1-based gold rank. Missing and anything past 50 are ``>50``."""
    if rank is None:
        return ">50"
    if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
        raise ValueError(f"rank must be a positive integer or None, got {rank!r}")
    if rank == 1:
        return "1"
    if rank <= 5:
        return "2-5"
    if rank <= 10:
        return "6-10"
    if rank <= 50:
        return "11-50"
    return ">50"


def rank_histogram(ranks: list[int | None]) -> dict[str, int]:
    counts = {name: 0 for name in RANK_BINS}
    for rank in ranks:
        counts[rank_bin(rank)] += 1
    return counts


def gold_in_top_50(rank: int | None) -> bool:
    return rank is not None and rank <= CANDIDATES


def n50000_baseline_mismatch(metrics: dict) -> list[str]:
    """Return reasons the dense top-50 scores differ from the saved N=50000 run."""
    if not isinstance(metrics, dict):
        return ["baseline metrics are missing"]
    problems = []
    for k, hits in N50000_HITS.items():
        block = metrics.get(str(k))
        if not isinstance(block, dict):
            problems.append(f"baseline metrics missing k={k}")
            continue
        if block.get("hits") != hits or block.get("n") != N50000_N:
            problems.append(
                f"Recall@{k} hits {block.get('hits')}/{block.get('n')}, expected {hits}/{N50000_N}"
            )
        recall = block.get("recall")
        if not isinstance(recall, (int, float)) or isinstance(recall, bool):
            problems.append(f"Recall@{k} is missing")
        elif round(float(recall), 3) != N50000_RECALL[k]:
            problems.append(
                f"Recall@{k} {recall} rounds to {round(float(recall), 3)}, expected {N50000_RECALL[k]}"
            )
    block_10 = metrics.get("10")
    mrr = block_10.get("mrr") if isinstance(block_10, dict) else None
    if not isinstance(mrr, (int, float)) or isinstance(mrr, bool):
        problems.append("MRR@10 is missing")
    elif round(float(mrr), 3) != N50000_MRR_AT_10:
        problems.append(f"MRR@10 {mrr} rounds to {round(float(mrr), 3)}, expected {N50000_MRR_AT_10}")
    return problems


def r_at_1_changes(
    questions: list[dict],
    gold_pubids: list,
    before_ranks: list[int | None],
    after_ranks: list[int | None],
    promoted_pubids: list,
    promoted_texts: list[str],
    *,
    limit: int = 3,
) -> dict:
    """Count R@1 gains and losses. Examples are the worst losses, at most ``limit``."""
    if not (
        len(questions)
        == len(gold_pubids)
        == len(before_ranks)
        == len(after_ranks)
        == len(promoted_pubids)
        == len(promoted_texts)
    ):
        raise ValueError("R@1 inputs differ in length")
    improved = 0
    regressed: list[int] = []
    for index, (before, after) in enumerate(zip(before_ranks, after_ranks)):
        if before != 1 and after == 1:
            improved += 1
        elif before == 1 and after != 1:
            regressed.append(index)

    def worst(index: int) -> tuple[int, int]:
        after = after_ranks[index]
        severity = 51 if after is None else after
        return (-severity, index)

    examples = []
    for index in sorted(regressed, key=worst)[:limit]:
        text = promoted_texts[index]
        examples.append(
            {
                "question_index": index,
                "pubid": eval_retrieval._json_pubid(gold_pubids[index]),
                "question": questions[index],
                "gold_rank_before": before_ranks[index],
                "gold_rank_after": after_ranks[index],
                "promoted_pubid": eval_retrieval._json_pubid(promoted_pubids[index]),
                "promoted_chunk_prefix": text[:150],
            }
        )
    return {"improved": improved, "regressed": len(regressed), "examples_regressed": examples}


def configuration_block(rank: int | None, pubids_in_order: list) -> dict:
    return {
        "first_hit_rank": rank,
        "retrieved_pubids": list(pubids_in_order[:TOP_STORED]),
    }


def build_per_question(
    questions: list[str],
    gold_pubids: list,
    baseline_ranks: list[int | None],
    baseline_pubids: list[list],
    reranked: dict[str, tuple[list[int | None], list[list]]],
) -> list[dict]:
    rows = []
    for index, question in enumerate(questions):
        row = {
            "question_index": index,
            "pubid": eval_retrieval._json_pubid(gold_pubids[index]),
            "question": question,
            "gold_in_top_50": gold_in_top_50(baseline_ranks[index]),
            "baseline": configuration_block(baseline_ranks[index], baseline_pubids[index]),
        }
        for key, (ranks, pubids) in reranked.items():
            row[key] = configuration_block(ranks[index], pubids[index])
        rows.append(row)
    return rows


def sample_nesting_record() -> dict:
    return {
        "nested": False,
        "seed": 42,
        "n_values": [10000, 50000],
        "note": SAMPLE_NESTING_NOTE,
    }


def make_summary(
    *,
    artifact_dir: Path,
    base_dir: Path,
    n_abstracts: int,
    num_chunks: int,
    manifest_hash: str,
    v1_manifest_sha256: str,
    n: int,
    query_batch_size: int,
    baseline_metrics: dict,
    reranker_metrics: dict[str, dict],
    histograms: dict[str, dict[str, int]],
    gold_in_top_50_count: int,
    comparisons: dict[str, dict],
    reranker_records: list[dict],
    device: dict,
    baseline_checked: bool,
) -> dict:
    summary = {
        "experiment": "H1",
        "artifact_dir": str(Path(artifact_dir)),
        "base_dir": str(Path(base_dir)),
        "n_abstracts": n_abstracts,
        "num_chunks": num_chunks,
        "n": n,
        "candidates": CANDIDATES,
        "order": "first train rows, dataset order, no shuffle",
        "ranking": "chunk",
        "deduplicate_pubid": False,
        "query_batch_size": query_batch_size,
        "query_dtype": "float32",
        "rerank_max_length": MAX_LENGTH,
        "artifact_manifest_hash": manifest_hash,
        "artifact_manifest_hash_algorithm": "sha256",
        "v1_manifest_sha256": v1_manifest_sha256,
        "sample_nesting": sample_nesting_record(),
        "baseline_check": {
            "applied": baseline_checked,
            "passed": True if baseline_checked else None,
            "expected_recall": {"1": 0.865, "5": 0.950, "10": 0.965},
            "expected_mrr_at_10": N50000_MRR_AT_10,
        },
        "metrics": {"baseline": baseline_metrics, **reranker_metrics},
        "gold_in_top_50": {
            "count": gold_in_top_50_count,
            "n": n,
            "rate": gold_in_top_50_count / n,
        },
        "rank_histogram": {
            "bins": list(RANK_BINS),
            "baseline": histograms["baseline"],
        },
        "r_at_1_vs_baseline": {},
        "rerankers": reranker_records,
        "device": device,
    }
    for record in reranker_records:
        key = record["key"]
        summary["rank_histogram"][key] = {
            "before": histograms["baseline"],
            "after": histograms[key],
        }
        summary["r_at_1_vs_baseline"][key] = comparisons[key]
    if n_abstracts == 0:
        summary["n0_r_at_1_regressed"] = {
            "note": N0_REGRESSION_NOTE,
            "medcpt": comparisons["medcpt"]["regressed"],
            "bge_reranker_base": comparisons["bge_reranker_base"]["regressed"],
        }
    return summary


def batch_schedule(start: int) -> list[int]:
    """Batch sizes to try after an OOM. ``max_length`` stays 512."""
    if isinstance(start, bool) or not isinstance(start, int) or start < 1:
        raise ValueError("batch size must be a positive integer")
    sizes = [start]
    current = start
    while current > 1:
        current //= 2
        if current not in sizes:
            sizes.append(current)
    return sizes


def logits_to_scores(logits, num_labels: int):
    """One score per pair. Two labels use the positive-class logit."""
    if num_labels == 1:
        return logits.reshape(-1)
    if num_labels == 2:
        if logits.shape[-1] != 2:
            raise RuntimeError(f"expected 2 logits, got shape {tuple(logits.shape)}")
        return logits[:, 1]
    raise RuntimeError(f"reranker num_labels={num_labels}, expected 1 or 2")


def _oom(exc: BaseException) -> bool:
    return type(exc).__name__ == "OutOfMemoryError" or "out of memory" in str(exc).lower()


def _gpu_used_bytes() -> int | None:
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
        )
        return int(output.strip().splitlines()[0]) * 1024 * 1024
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def score_pairs(tokenizer, model, questions: list[str], texts: list[str], num_labels: int, batch_size: int) -> list[float]:
    """Score ``(question, chunk)`` pairs at ``MAX_LENGTH``."""
    import torch

    if len(questions) != len(texts):
        raise ValueError("questions and texts differ in length")
    if batch_size < 1:
        raise ValueError("batch size must be positive")
    scores: list[float] = []
    total = len(questions)
    for start in range(0, total, batch_size):
        stop = min(start + batch_size, total)
        encoded = tokenizer(
            questions[start:stop],
            texts[start:stop],
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )
        encoded = {key: value.to(model.device) for key, value in encoded.items()}
        with torch.inference_mode():
            logits = model(**encoded).logits
        scores.extend(float(value) for value in logits_to_scores(logits, num_labels).float().cpu().tolist())
        if stop == total or (start // batch_size) % 50 == 0:
            print(f"scored {stop}/{total}", flush=True)
    if len(scores) != total:
        raise RuntimeError(f"scored {len(scores)} pairs, expected {total}")
    return scores


def timed_rerank(tokenizer, model, questions: list[str], texts: list[str], num_labels: int, batch_size: int, n_queries: int) -> dict:
    """Warm up one batch, then time every pair. OOM retries a smaller batch."""
    import torch

    if n_queries < 1:
        raise ValueError("n_queries must be positive")
    last_error: BaseException | None = None
    for size in batch_schedule(batch_size):
        try:
            warmup = min(size, len(questions))
            score_pairs(tokenizer, model, questions[:warmup], texts[:warmup], num_labels, size)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            samples: list[int] = []
            stop = threading.Event()

            def sample() -> None:
                while not stop.wait(0.5):
                    used = _gpu_used_bytes()
                    if used is not None:
                        samples.append(used)

            thread = threading.Thread(target=sample, daemon=True)
            thread.start()
            started = time.perf_counter()
            try:
                scores = score_pairs(tokenizer, model, questions, texts, num_labels, size)
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - started
            finally:
                stop.set()
                thread.join(timeout=2)
            used = _gpu_used_bytes()
            if used is not None:
                samples.append(used)
            if size != batch_size:
                print(f"OOM recovery kept max_length {MAX_LENGTH} and used batch {size}", flush=True)
            return {
                "scores": scores,
                "batch_size": size,
                "elapsed_seconds": elapsed,
                "ms_per_query": elapsed / n_queries * 1000.0,
                "scoring_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
                "scoring_peak_gpu_used_bytes": max(samples) if samples else None,
            }
        except RuntimeError as exc:
            if not _oom(exc):
                raise
            last_error = exc
            print(f"CUDA OOM at batch {size}. Keeping max_length {MAX_LENGTH}.", flush=True)
            torch.cuda.empty_cache()
    raise RuntimeError(f"rerank OOM even at batch 1, max_length {MAX_LENGTH}") from last_error


def resolve_revision(model_id: str) -> str:
    from huggingface_hub import HfApi

    info = HfApi().repo_info(repo_id=model_id, repo_type="model")
    sha = getattr(info, "sha", None)
    if not isinstance(sha, str) or not sha.strip():
        raise RuntimeError(f"model {model_id} did not return a commit SHA")
    return sha.strip()


def load_cross_encoder(model_id: str):
    """Load one cross-encoder in fp16 on CUDA at a single resolved revision."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    revision = resolve_revision(model_id)
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id,
        revision=revision,
        dtype=torch.float16,
    )
    model.eval()
    model.to(torch.device("cuda"))
    observed = getattr(model.config, "_commit_hash", None)
    if isinstance(observed, str) and observed.strip() and observed.strip() != revision:
        raise RuntimeError(f"{model_id} observed commit {observed} != requested {revision}")
    num_labels = int(model.config.num_labels)
    if num_labels not in (1, 2):
        raise RuntimeError(f"{model_id} num_labels={num_labels}, expected 1 or 2")
    parameter = next(model.parameters())
    if parameter.device.type != "cuda" or parameter.dtype != torch.float16:
        raise RuntimeError(
            f"{model_id} parameter is {parameter.device} {parameter.dtype}, expected cuda float16"
        )
    score_name = "logit" if num_labels == 1 else "positive_class_logit"
    return tokenizer, model, revision, num_labels, score_name


def assert_v1_manifest_unchanged(base_dir: Path) -> str:
    digest = hashlib.sha256((Path(base_dir) / "manifest.json").read_bytes()).hexdigest()
    if digest != V1_MANIFEST_SHA256:
        raise RuntimeError(f"v1 manifest hash is {digest}, expected {V1_MANIFEST_SHA256}")
    return digest


def _apply_order(chunk_ids: list[int], pubids: list, texts: list[str], scores) -> tuple[list, list[str], int]:
    order = rerank_indices(scores)
    ordered_ids = [chunk_ids[index] for index in order]
    ordered_pubids = [pubids[index] for index in order]
    promoted = texts[order[0]]
    return ordered_pubids, [promoted], ordered_ids[0]


def _print_report(summary: dict) -> None:
    print(summary["sample_nesting"]["note"])
    ceiling = summary["gold_in_top_50"]
    print(f"gold_in_top_50 {ceiling['count']}/{ceiling['n']} = {ceiling['rate']:.6f}")
    names = ["baseline", *[record["key"] for record in summary["rerankers"]]]
    for name in names:
        metrics = summary["metrics"][name]
        recalls = " ".join(f"R@{k}={metrics[str(k)]['recall']:.6f}" for k in (1, 5, 10))
        print(f"{name} {recalls} MRR@10={metrics['10']['mrr']:.6f}")
        after = summary["rank_histogram"][name]
        if "after" in after:
            print(f"{name} histogram before {after['before']}")
            print(f"{name} histogram after {after['after']}")
        else:
            print(f"{name} histogram {after}")
        if name != "baseline":
            change = summary["r_at_1_vs_baseline"][name]
            print(f"{name} R@1 improved {change['improved']} regressed {change['regressed']}")
    if "n0_r_at_1_regressed" in summary:
        block = summary["n0_r_at_1_regressed"]
        print(block["note"])
        print(f"N=0 R@1 regressed medcpt {block['medcpt']} bge_reranker_base {block['bge_reranker_base']}")
    for record in summary["rerankers"]:
        print(
            f"{record['key']} revision {record['requested_revision']} "
            f"batch {record['batch_size']} ms_per_query {record['ms_per_query']:.1f} "
            f"peak_allocated {record['scoring_peak_allocated_bytes']}"
        )


def evaluate(
    artifact_dir: Path,
    base_dir: Path,
    out_dir: Path,
    *,
    n: int = N50000_N,
    query_batch_size: int = QUERY_BATCH_SIZE,
    rerank_batch_size: int = RERANK_BATCH_SIZE,
) -> dict[str, Path]:
    """Score dense top-50, then MedCPT and bge-reranker-base. Baseline gate runs first."""
    import torch
    from datasets import load_dataset
    from transformers import AutoModel, AutoTokenizer

    if n < 1 or query_batch_size < 1 or rerank_batch_size < 1:
        raise ValueError("n and batch sizes must be positive")
    eval_retrieval._refuse_existing(Path(out_dir))
    print("checking v1 manifest", flush=True)
    v1_hash = assert_v1_manifest_unchanged(base_dir)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; refusing to evaluate on CPU")

    print(f"loading {artifact_dir}", flush=True)
    index, rows, manifest = eval_distractor.load_artifact(artifact_dir)
    eval_distractor.assert_prefix_matches_base(index, rows, base_dir, manifest)
    if index.ntotal < CANDIDATES:
        raise RuntimeError(f"index has {index.ntotal} vectors, need at least {CANDIDATES}")
    digest = eval_distractor.manifest_sha256(artifact_dir)
    n_abstracts = int(manifest["distractor"]["n_abstracts"])

    dataset_revision = manifest["base"]["requested_revision"]
    model_revision = manifest["model"]["requested_revision"]
    dataset = load_dataset(
        manifest["base"]["dataset_id"],
        manifest["base"]["config"],
        revision=dataset_revision,
    )
    train = dataset[manifest["base"]["split"]]
    if len(train) < n:
        raise RuntimeError(f"train split has {len(train)} rows, requested {n}")
    questions_ds = train.select(range(n))
    eval_retrieval._pubids_comparable(questions_ds[0]["pubid"], rows[0]["pubid"])
    question_texts = list(questions_ds["question"])
    gold_pubids = [questions_ds[index]["pubid"] for index in range(n)]

    device = torch.device("cuda")
    query_tokenizer = AutoTokenizer.from_pretrained(manifest["model"]["id"], revision=model_revision)
    query_model = AutoModel.from_pretrained(manifest["model"]["id"], revision=model_revision)
    query_model.to(device)
    parameter = next(query_model.parameters())
    if parameter.device.type != "cuda" or parameter.dtype != torch.float32:
        raise RuntimeError(
            f"query model parameter is {parameter.device} {parameter.dtype}, expected cuda float32"
        )
    print(f"encoding {n} questions", flush=True)
    vectors = embed_texts(question_texts, query_tokenizer, query_model, device, query_batch_size)
    _dense_scores, ids = eval_retrieval.build_index.search_index(index, vectors, CANDIDATES)
    del query_model, query_tokenizer, parameter, vectors
    torch.cuda.empty_cache()

    baseline_pubids: list[list] = []
    candidate_ids: list[list[int]] = []
    candidate_texts: list[list[str]] = []
    for question_index in range(n):
        chunk_ids = [int(chunk_id) for chunk_id in ids[question_index].tolist()]
        pubids = pubids_from_chunk_ids(rows, chunk_ids)
        texts = [rows[chunk_id]["text"] for chunk_id in chunk_ids]
        candidate_ids.append(chunk_ids)
        baseline_pubids.append(pubids)
        candidate_texts.append(texts)
    baseline_metrics, baseline_ranks = eval_distractor.score_retrieved(gold_pubids, baseline_pubids)
    checked = n_abstracts == 50000
    if checked:
        problems = n50000_baseline_mismatch(baseline_metrics)
        if problems:
            for problem in problems:
                print(problem, flush=True)
            print("Baseline does not match retrieval-distractor-N50000. Stopping.", flush=True)
            raise RuntimeError("baseline mismatch")
        print("baseline matches retrieval-distractor-N50000", flush=True)

    flat_questions: list[str] = []
    flat_texts: list[str] = []
    for question, texts in zip(question_texts, candidate_texts):
        flat_questions.extend([question] * len(texts))
        flat_texts.extend(texts)

    reranker_metrics: dict[str, dict] = {}
    reranker_ranks: dict[str, list[int | None]] = {}
    reranker_pubids: dict[str, list[list]] = {}
    promoted_pubids: dict[str, list] = {}
    promoted_texts: dict[str, list[str]] = {}
    records = []
    for spec in RERANKERS:
        print(f"loading {spec['id']}", flush=True)
        tokenizer, model, revision, num_labels, score_name = load_cross_encoder(spec["id"])
        timed = timed_rerank(
            tokenizer,
            model,
            flat_questions,
            flat_texts,
            num_labels,
            rerank_batch_size,
            n,
        )
        del model, tokenizer
        torch.cuda.empty_cache()
        scores = timed["scores"]
        if len(scores) != n * CANDIDATES:
            raise RuntimeError(f"{spec['key']} scored {len(scores)} pairs, expected {n * CANDIDATES}")
        ordered_pubids: list[list] = []
        ranks_for_model: list[int | None] = []
        promoted_ids: list = []
        promoted_for_model: list[str] = []
        for question_index in range(n):
            start = question_index * CANDIDATES
            group = scores[start : start + CANDIDATES]
            pubids, promoted, top_chunk = _apply_order(
                candidate_ids[question_index],
                baseline_pubids[question_index],
                candidate_texts[question_index],
                group,
            )
            ordered_pubids.append(pubids)
            ranks_for_model.append(eval_retrieval.first_hit_rank(pubids, gold_pubids[question_index]))
            promoted_ids.append(eval_retrieval._json_pubid(rows[top_chunk]["pubid"]))
            promoted_for_model.append(promoted[0])
        metrics, ranks = eval_distractor.score_retrieved(gold_pubids, ordered_pubids)
        if ranks != ranks_for_model:
            raise RuntimeError(f"{spec['key']} rank lists diverged")
        reranker_metrics[spec["key"]] = metrics
        reranker_ranks[spec["key"]] = ranks
        reranker_pubids[spec["key"]] = ordered_pubids
        promoted_pubids[spec["key"]] = promoted_ids
        promoted_texts[spec["key"]] = promoted_for_model
        records.append(
            {
                "key": spec["key"],
                "id": spec["id"],
                "requested_revision": revision,
                "max_length": MAX_LENGTH,
                "dtype": "float16",
                "num_labels": num_labels,
                "score": score_name,
                "batch_size": timed["batch_size"],
                "warmup_pairs": timed["batch_size"],
                "ms_per_query": timed["ms_per_query"],
                "elapsed_seconds": timed["elapsed_seconds"],
                "scoring_peak_allocated_bytes": timed["scoring_peak_allocated_bytes"],
                "scoring_peak_gpu_used_bytes": timed["scoring_peak_gpu_used_bytes"],
            }
        )

    histograms = {"baseline": rank_histogram(list(baseline_ranks))}
    comparisons = {}
    for spec in RERANKERS:
        key = spec["key"]
        histograms[key] = rank_histogram(reranker_ranks[key])
        comparisons[key] = r_at_1_changes(
            question_texts,
            gold_pubids,
            list(baseline_ranks),
            reranker_ranks[key],
            promoted_pubids[key],
            promoted_texts[key],
        )
    reranked = {
        spec["key"]: (reranker_ranks[spec["key"]], reranker_pubids[spec["key"]])
        for spec in RERANKERS
    }
    per_question = build_per_question(
        question_texts,
        gold_pubids,
        list(baseline_ranks),
        baseline_pubids,
        reranked,
    )
    summary = make_summary(
        artifact_dir=artifact_dir,
        base_dir=base_dir,
        n_abstracts=n_abstracts,
        num_chunks=int(manifest["num_chunks"]),
        manifest_hash=digest,
        v1_manifest_sha256=v1_hash,
        n=n,
        query_batch_size=query_batch_size,
        baseline_metrics=baseline_metrics,
        reranker_metrics=reranker_metrics,
        histograms=histograms,
        gold_in_top_50_count=sum(gold_in_top_50(rank) for rank in baseline_ranks),
        comparisons=comparisons,
        reranker_records=records,
        device={
            "type": "cuda",
            "name": torch.cuda.get_device_name(device),
        },
        baseline_checked=checked,
    )
    written = eval_retrieval.write_results(out_dir, per_question, summary)
    _print_report(summary)
    for path in written.values():
        print(path)
    return written


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rerank dense top-50 with two cross-encoders. Does not call Gemini."
    )
    parser.add_argument("--artifact-dir", required=True, type=Path)
    parser.add_argument("--base-dir", required=True, type=Path, help="Read-only v1 artifact directory")
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--n", type=int, default=N50000_N, help="First n labeled train questions (default 200)")
    parser.add_argument("--query-batch-size", type=int, default=QUERY_BATCH_SIZE)
    parser.add_argument("--rerank-batch-size", type=int, default=RERANK_BATCH_SIZE)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    print(f"eval_rerank {args.artifact_dir} -> {args.out_dir}", flush=True)
    try:
        evaluate(
            args.artifact_dir,
            args.base_dir,
            args.out_dir,
            n=args.n,
            query_batch_size=args.query_batch_size,
            rerank_batch_size=args.rerank_batch_size,
        )
    except FileExistsError as exc:
        print(exc, flush=True)
        return 2
    except RuntimeError as exc:
        if str(exc) == "baseline mismatch":
            return 1
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
