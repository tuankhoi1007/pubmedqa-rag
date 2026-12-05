"""Diagnose H1 rerank scores and timing. Does not call Gemini.

Reads distractor indexes and existing H1 rows. Writes only
``results/rerank-H1-diagnose/``. Does not modify eval_rerank.py, artifacts,
or older result directories.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import threading
import time
from pathlib import Path

import numpy as np

import eval_distractor
import eval_rerank
import eval_retrieval
from rag.embedding import embed_texts

CANDIDATES = eval_rerank.CANDIDATES
MAX_LENGTH = eval_rerank.MAX_LENGTH
BATCH_SIZE = eval_rerank.RERANK_BATCH_SIZE
QUERY_BATCH_SIZE = eval_rerank.QUERY_BATCH_SIZE
N_QUESTIONS = 200
TIMING_QUERIES = 10
BGE_ID = "BAAI/bge-reranker-base"
BGE_REVISION = "2cfc18c9415c912f9d8155881c133215df768a70"
MEDCPT_ID = "ncbi/MedCPT-Cross-Encoder"
MEDCPT_REVISION = "71caf65d4927987813984f54c284405a13fcca49"
WORST_PUBIDS = (28127977, 27448572, 22186742)
CARD_SOURCE = (
    "https://huggingface.co/BAAI/bge-reranker-base "
    "section 'Using Huggingface transformers' and the ONNX sample on the same page. "
    "The transformers sample instantiates bge-reranker-large; the ONNX sample loads "
    "bge-reranker-base. Both use these two strings. This script scores bge-reranker-base "
    f"at revision {BGE_REVISION}."
)
CARD_QUERY = "what is panda?"
CARD_UNRELATED = "hi"
CARD_RELATED = (
    "The giant panda (Ailuropoda melanoleuca), sometimes called a panda bear or simply panda, "
    "is a bear species endemic to China."
)
RESCUE_RULE = (
    "A question is rescued when fp16 (query, passage) gold rank is not 1 and "
    "fp32 (query, passage) gold rank is 1. The full N=0 fp32 run happens only "
    "when at least 2 of the 3 questions are rescued."
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Diagnose H1 rerankers. Does not call Gemini.")
    parser.add_argument("--n0-dir", type=Path, default=root / "artifacts" / "pubmedqa-bge-small-distractor-0")
    parser.add_argument("--n50000-dir", type=Path, default=root / "artifacts" / "pubmedqa-bge-small-distractor-50000")
    parser.add_argument("--base-dir", type=Path, default=root / "artifacts" / "pubmedqa-bge-small-v1")
    parser.add_argument("--h1-n0", type=Path, default=root / "results" / "rerank-H1-N0" / "per_question.jsonl")
    parser.add_argument("--out-dir", type=Path, default=root / "results" / "rerank-H1-diagnose")
    return parser.parse_args(argv)


def refuse_output(out_dir: Path) -> None:
    summary = Path(out_dir) / "summary.json"
    if summary.exists():
        raise FileExistsError(f"refusing to overwrite {summary}")


def json_number(value) -> float | None:
    number = float(value)
    if math.isnan(number) or math.isinf(number):
        return None
    return number


def nonfinite_counts(scores) -> dict[str, int]:
    nan = 0
    inf = 0
    for value in scores:
        number = float(value)
        if math.isnan(number):
            nan += 1
        elif math.isinf(number):
            inf += 1
    return {"nan": nan, "inf": inf, "finite": len(scores) - nan - inf, "n": len(scores)}


def max_abs_diff(left, right) -> dict:
    if len(left) != len(right):
        raise RuntimeError(f"score lengths differ: {len(left)} vs {len(right)}")
    gaps = []
    skipped = 0
    for first, second in zip(left, right):
        a = float(first)
        b = float(second)
        if math.isnan(a) or math.isnan(b) or math.isinf(a) or math.isinf(b):
            skipped += 1
            continue
        gaps.append(abs(a - b))
    return {
        "max_abs": max(gaps) if gaps else None,
        "pairs_compared": len(gaps),
        "pairs_skipped_nonfinite": skipped,
    }


def percentile(values: list[int], pct: float) -> float:
    if not values:
        raise ValueError("no lengths")
    return float(np.percentile(np.asarray(values, dtype=np.float64), pct, method="linear"))


def length_report(lengths: list[int]) -> dict:
    truncated = sum(length > MAX_LENGTH for length in lengths)
    return {
        "n_pairs": len(lengths),
        "p50": percentile(lengths, 50),
        "p95": percentile(lengths, 95),
        "max": max(lengths),
        "truncated_at_512": truncated,
        "truncated_fraction": truncated / len(lengths),
        "percentile_method": "numpy.percentile linear",
        "length_includes_special_tokens": True,
        "truncated_means_untruncated_length_gt_512": True,
    }


def pair_lengths(tokenizer, left: list[str], right: list[str], batch_size: int = 32) -> list[int]:
    if len(left) != len(right):
        raise ValueError("pair sides differ in length")
    lengths: list[int] = []
    for start in range(0, len(left), batch_size):
        stop = min(start + batch_size, len(left))
        encoded = tokenizer(
            left[start:stop],
            right[start:stop],
            padding=False,
            truncation=False,
            add_special_tokens=True,
            return_attention_mask=False,
            return_token_type_ids=False,
        )
        lengths.extend(len(ids) for ids in encoded["input_ids"])
        if stop == len(left) or (start // batch_size) % 50 == 0:
            print(f"tokenized {stop}/{len(left)}", flush=True)
    return lengths


def load_reranker(model_id: str, revision: str, dtype):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    print(f"loading {model_id} {dtype} {revision}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForSequenceClassification.from_pretrained(model_id, revision=revision, dtype=dtype)
    model.eval()
    model.to(torch.device("cuda"))
    observed = getattr(model.config, "_commit_hash", None)
    if isinstance(observed, str) and observed.strip() and observed.strip() != revision:
        raise RuntimeError(f"{model_id} observed commit {observed} != requested {revision}")
    num_labels = int(model.config.num_labels)
    if num_labels not in (1, 2):
        raise RuntimeError(f"{model_id} num_labels={num_labels}, expected 1 or 2")
    parameter = next(model.parameters())
    if parameter.dtype != dtype or parameter.device.type != "cuda":
        raise RuntimeError(f"{model_id} parameter is {parameter.device} {parameter.dtype}, expected cuda {dtype}")
    return tokenizer, model, num_labels


def unload(model, tokenizer) -> None:
    import torch

    del model, tokenizer
    torch.cuda.empty_cache()


def _forward_batch(tokenizer, model, left, right, num_labels: int):
    import torch

    encoded = tokenizer(
        left,
        right,
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt",
    )
    encoded = {key: value.to(model.device) for key, value in encoded.items()}
    with torch.inference_mode():
        logits = model(**encoded).logits
    torch.cuda.synchronize()
    return [float(value) for value in eval_rerank.logits_to_scores(logits, num_labels).float().cpu().tolist()]


def score_pairs(tokenizer, model, left: list[str], right: list[str], num_labels: int, batch_size: int) -> list[float]:
    if len(left) != len(right):
        raise ValueError("pair sides differ in length")
    scores: list[float] = []
    for start in range(0, len(left), batch_size):
        stop = min(start + batch_size, len(left))
        scores.extend(_forward_batch(tokenizer, model, left[start:stop], right[start:stop], num_labels))
        if stop == len(left) or (start // batch_size) % 25 == 0:
            print(f"scored {stop}/{len(left)}", flush=True)
    if len(scores) != len(left):
        raise RuntimeError(f"scored {len(scores)} pairs, expected {len(left)}")
    return scores


def _smi_sampler(stop: threading.Event, samples: list[int]) -> None:
    while not stop.wait(0.5):
        used = eval_rerank._gpu_used_bytes()
        if used is not None:
            samples.append(used)


def time_scoring(tokenizer, model, left: list[str], right: list[str], num_labels: int, batch_size: int, poll_smi: bool) -> dict:
    """Warm up one batch, then time tokenize and forward separately."""
    import torch

    if not left:
        raise ValueError("no pairs to time")
    warmup = min(batch_size, len(left))
    _forward_batch(tokenizer, model, left[:warmup], right[:warmup], num_labels)
    torch.cuda.synchronize()
    samples: list[int] = []
    stop = threading.Event()
    thread = None
    if poll_smi:
        thread = threading.Thread(target=_smi_sampler, args=(stop, samples), daemon=True)
        thread.start()
    tokenize_seconds = 0.0
    forward_seconds = 0.0
    scores: list[float] = []
    torch.cuda.synchronize()
    wall_started = time.perf_counter()
    try:
        for start in range(0, len(left), batch_size):
            stop_at = min(start + batch_size, len(left))
            batch_left = left[start:stop_at]
            batch_right = right[start:stop_at]
            token_started = time.perf_counter()
            encoded = tokenizer(
                batch_left,
                batch_right,
                padding=True,
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors="pt",
            )
            tokenize_seconds += time.perf_counter() - token_started
            forward_started = time.perf_counter()
            encoded = {key: value.to(model.device) for key, value in encoded.items()}
            with torch.inference_mode():
                logits = model(**encoded).logits
            torch.cuda.synchronize()
            forward_seconds += time.perf_counter() - forward_started
            scores.extend(
                float(value) for value in eval_rerank.logits_to_scores(logits, num_labels).float().cpu().tolist()
            )
    finally:
        if thread is not None:
            stop.set()
            thread.join(timeout=2)
    wall_seconds = time.perf_counter() - wall_started
    if len(scores) != len(left):
        raise RuntimeError(f"timed scoring returned {len(scores)} scores, expected {len(left)}")
    return {
        "scores": scores,
        "tokenize_seconds": tokenize_seconds,
        "forward_seconds": forward_seconds,
        "wall_seconds": wall_seconds,
        "nvidia_smi_samples": len(samples),
        "nvidia_smi_peak_bytes": max(samples) if samples else None,
    }


def gold_rank(pubids: list, texts: list[str], gold, scores) -> dict:
    if not (len(pubids) == len(texts) == len(scores) == CANDIDATES):
        raise RuntimeError("a question must have 50 candidates")
    order = eval_rerank.rerank_indices(scores)
    ordered = [pubids[index] for index in order]
    return {
        "gold_rank": eval_retrieval.first_hit_rank(ordered, gold),
        "promoted_pubid": eval_retrieval._json_pubid(ordered[0]),
        "promoted_chunk_prefix": texts[order[0]][:150],
    }


def flatten(groups: list[list[str]]) -> list[str]:
    flat: list[str] = []
    for group in groups:
        if len(group) != CANDIDATES:
            raise RuntimeError(f"expected {CANDIDATES} candidates, got {len(group)}")
        flat.extend(group)
    return flat


def questions_slice(bundle: dict, indexes: list[int]) -> dict:
    return {
        "questions": [bundle["questions"][index] for index in indexes],
        "gold": [bundle["gold"][index] for index in indexes],
        "pubids": [bundle["pubids"][index] for index in indexes],
        "texts": [bundle["texts"][index] for index in indexes],
        "baseline_ranks": [bundle["baseline_ranks"][index] for index in indexes],
    }


def load_questions(manifest: dict, n: int) -> tuple[list[str], list]:
    from datasets import load_dataset

    dataset = load_dataset(
        manifest["base"]["dataset_id"],
        manifest["base"]["config"],
        revision=manifest["base"]["requested_revision"],
    )
    train = dataset[manifest["base"]["split"]]
    if len(train) < n:
        raise RuntimeError(f"train split has {len(train)} rows, requested {n}")
    selected = train.select(range(n))
    return list(selected["question"]), [selected[index]["pubid"] for index in range(n)]


def retrieve_top50(artifact_dir: Path, base_dir: Path, n: int) -> dict:
    import torch

    print(f"retrieving top-{CANDIDATES} from {artifact_dir}", flush=True)
    index, rows, manifest = eval_distractor.load_artifact(artifact_dir)
    eval_distractor.assert_prefix_matches_base(index, rows, base_dir, manifest)
    questions, gold = load_questions(manifest, n)
    eval_retrieval._pubids_comparable(gold[0], rows[0]["pubid"])
    device = torch.device("cuda")
    model_revision = manifest["model"]["requested_revision"]
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(manifest["model"]["id"], revision=model_revision)
    model = AutoModel.from_pretrained(manifest["model"]["id"], revision=model_revision)
    model.to(device)
    parameter = next(model.parameters())
    if parameter.dtype != torch.float32 or parameter.device.type != "cuda":
        raise RuntimeError(f"dense encoder is {parameter.device} {parameter.dtype}")
    vectors = embed_texts(questions, tokenizer, model, device, QUERY_BATCH_SIZE)
    _scores, ids = eval_retrieval.build_index.search_index(index, vectors, CANDIDATES)
    del model, tokenizer, parameter, vectors
    torch.cuda.empty_cache()
    pubids: list[list] = []
    texts: list[list[str]] = []
    for question_index in range(n):
        chunk_ids = [int(chunk_id) for chunk_id in ids[question_index].tolist()]
        pubids.append(eval_rerank.pubids_from_chunk_ids(rows, chunk_ids))
        texts.append([rows[chunk_id]["text"] for chunk_id in chunk_ids])
    metrics, ranks = eval_distractor.score_retrieved(gold, pubids)
    print(
        f"baseline {artifact_dir.name} "
        f"R@1={metrics['1']['recall']:.3f} R@5={metrics['5']['recall']:.3f} "
        f"R@10={metrics['10']['recall']:.3f}",
        flush=True,
    )
    del index, rows, ids
    return {
        "questions": questions,
        "gold": gold,
        "pubids": pubids,
        "texts": texts,
        "baseline_metrics": metrics,
        "baseline_ranks": ranks,
        "n_abstracts": int(manifest["distractor"]["n_abstracts"]),
        "num_chunks": int(manifest["num_chunks"]),
    }


def stored_h1_ranks(path: Path) -> dict[int, int | None]:
    found: dict[int, int | None] = {}
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            pubid = int(row["pubid"])
            if pubid in WORST_PUBIDS:
                found[pubid] = row["bge_reranker_base"]["first_hit_rank"]
    missing = [pubid for pubid in WORST_PUBIDS if pubid not in found]
    if missing:
        raise RuntimeError(f"H1 N=0 file is missing pubids {missing}")
    return found


def indexes_for_pubids(gold: list) -> list[int]:
    wanted = {int(pubid) for pubid in WORST_PUBIDS}
    found: dict[int, int] = {}
    for index, value in enumerate(gold):
        pubid = int(eval_retrieval._json_pubid(value))
        if pubid in wanted:
            if pubid in found:
                raise RuntimeError(f"pubid {pubid} appears twice in the first {len(gold)} questions")
            found[pubid] = index
    missing = [pubid for pubid in WORST_PUBIDS if pubid not in found]
    if missing:
        raise RuntimeError(f"worst pubids missing from the question list: {missing}")
    return [found[pubid] for pubid in WORST_PUBIDS]


def score_question_groups(tokenizer, model, num_labels: int, bundle: dict, swap: bool) -> list[float]:
    questions = flatten([[question] * CANDIDATES for question in bundle["questions"]])
    passages = flatten(bundle["texts"])
    left, right = (passages, questions) if swap else (questions, passages)
    return score_pairs(tokenizer, model, left, right, num_labels, BATCH_SIZE)


def card_scores(tokenizer, model, num_labels: int, swap: bool) -> dict:
    query = [CARD_QUERY, CARD_QUERY]
    passage = [CARD_UNRELATED, CARD_RELATED]
    left, right = (passage, query) if swap else (query, passage)
    unrelated, related = score_pairs(tokenizer, model, left, right, num_labels, batch_size=2)
    return {
        "order": "passage_query" if swap else "query_passage",
        "unrelated_hi": json_number(unrelated),
        "related_panda": json_number(related),
        "related_scores_higher": float(related) > float(unrelated),
        "nonfinite": nonfinite_counts([unrelated, related]),
    }


def ranks_from_flat(bundle: dict, scores) -> list[int | None]:
    if len(scores) != len(bundle["questions"]) * CANDIDATES:
        raise RuntimeError("flat scores do not match the questions")
    ranks = []
    for question_index in range(len(bundle["questions"])):
        start = question_index * CANDIDATES
        detail = gold_rank(
            bundle["pubids"][question_index],
            bundle["texts"][question_index],
            bundle["gold"][question_index],
            scores[start : start + CANDIDATES],
        )
        ranks.append(detail["gold_rank"])
    return ranks


def timing_block(tokenizer, model, num_labels: int, bundle: dict, label: str) -> dict:
    indexes = list(range(TIMING_QUERIES))
    subset = questions_slice(bundle, indexes)
    left = flatten([[question] * CANDIDATES for question in subset["questions"]])
    right = flatten(subset["texts"])
    print(f"timing {label} without nvidia-smi", flush=True)
    clean = time_scoring(tokenizer, model, left, right, num_labels, BATCH_SIZE, poll_smi=False)
    print(f"timing {label} with nvidia-smi", flush=True)
    polled = time_scoring(tokenizer, model, left, right, num_labels, BATCH_SIZE, poll_smi=True)
    queries = len(subset["questions"])
    return {
        "queries": queries,
        "pairs": len(left),
        "padding": "longest",
        "tokenize_seconds": clean["tokenize_seconds"],
        "forward_seconds": clean["forward_seconds"],
        "total_without_nvidia_smi_seconds": clean["wall_seconds"],
        "total_with_nvidia_smi_seconds": polled["wall_seconds"],
        "ms_per_query_without_nvidia_smi": clean["wall_seconds"] / queries * 1000.0,
        "ms_per_query_with_nvidia_smi": polled["wall_seconds"] / queries * 1000.0,
        "nvidia_smi_samples": polled["nvidia_smi_samples"],
        "nvidia_smi_peak_bytes": polled["nvidia_smi_peak_bytes"],
        "warmup_pairs_excluded": min(BATCH_SIZE, len(left)),
        "forward_includes_host_to_device": True,
        "gold_ranks": ranks_from_flat(subset, clean["scores"]),
    }


def full_fp32_metrics(tokenizer, model, num_labels: int, bundle: dict) -> dict:
    print("scoring all 200 N=0 questions with bge-reranker-base fp32", flush=True)
    left = flatten([[question] * CANDIDATES for question in bundle["questions"]])
    right = flatten(bundle["texts"])
    scores = score_pairs(tokenizer, model, left, right, num_labels, BATCH_SIZE)
    ordered_pubids = []
    promoted_pubids = []
    promoted_texts = []
    for question_index in range(len(bundle["questions"])):
        start = question_index * CANDIDATES
        group = scores[start : start + CANDIDATES]
        order = eval_rerank.rerank_indices(group)
        ordered = [bundle["pubids"][question_index][index] for index in order]
        ordered_pubids.append(ordered)
        promoted_pubids.append(ordered[0])
        promoted_texts.append(bundle["texts"][question_index][order[0]])
    metrics, ranks = eval_distractor.score_retrieved(bundle["gold"], ordered_pubids)
    changes = eval_rerank.r_at_1_changes(
        bundle["questions"],
        bundle["gold"],
        bundle["baseline_ranks"],
        ranks,
        promoted_pubids,
        promoted_texts,
    )
    return {"metrics": metrics, "r_at_1_vs_bge_small": changes, "nonfinite": nonfinite_counts(scores)}


def write_summary(out_dir: Path, summary: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "summary.json"
    if target.exists():
        raise FileExistsError(f"refusing to overwrite {target}")
    temporary = out_dir / "summary.json.tmp"
    temporary.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, target)


def main(argv: list[str] | None = None) -> int:
    import torch

    args = parse_args(argv)
    refuse_output(args.out_dir)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    eval_rerank.assert_v1_manifest_unchanged(args.base_dir)
    n0 = retrieve_top50(args.n0_dir, args.base_dir, N_QUESTIONS)
    n50000 = retrieve_top50(args.n50000_dir, args.base_dir, N_QUESTIONS)
    stored = stored_h1_ranks(args.h1_n0)
    worst_indexes = indexes_for_pubids(n0["gold"])
    worst = questions_slice(n0, worst_indexes)
    for local_index, question_index in enumerate(worst_indexes):
        worst_pubid = int(eval_retrieval._json_pubid(n0["gold"][question_index]))
        print(f"worst pubid {worst_pubid} question_index {question_index} stored_h1_rank {stored[worst_pubid]}", flush=True)
        worst["questions"][local_index] = n0["questions"][question_index]

    print("counting tokens", flush=True)
    from transformers import AutoTokenizer

    length_summary = {}
    for model_id, revision, key in (
        (BGE_ID, BGE_REVISION, "bge_reranker_base"),
        (MEDCPT_ID, MEDCPT_REVISION, "medcpt"),
    ):
        tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
        length_summary[key] = {}
        for name, bundle in (("N0", n0), ("N50000", n50000)):
            print(f"lengths {key} {name}", flush=True)
            lengths = pair_lengths(
                tokenizer,
                flatten([[question] * CANDIDATES for question in bundle["questions"]]),
                flatten(bundle["texts"]),
            )
            length_summary[key][name] = length_report(lengths)
        del tokenizer

    fp16_worst: dict[str, list[float]] = {}
    fp32_worst: dict[str, list[float]] = {}
    worst_rows = []
    timing = {"bge_reranker_base": {}, "medcpt": {}}
    card = {}
    full_run = None

    for dtype_name, dtype in (("fp16", torch.float16), ("fp32", torch.float32)):
        tokenizer, model, num_labels = load_reranker(BGE_ID, BGE_REVISION, dtype)
        card[dtype_name] = {
            "num_labels": num_labels,
            "query_passage": card_scores(tokenizer, model, num_labels, swap=False),
            "passage_query": card_scores(tokenizer, model, num_labels, swap=True),
        }
        for order_name, swap in (("query_passage", False), ("passage_query", True)):
            print(f"worst3 bge {dtype_name} {order_name}", flush=True)
            scores = score_question_groups(tokenizer, model, num_labels, worst, swap)
            if order_name == "query_passage":
                if dtype_name == "fp16":
                    fp16_worst[order_name] = scores
                else:
                    fp32_worst[order_name] = scores
            else:
                key = order_name
                if dtype_name == "fp16":
                    fp16_worst[key] = scores
                else:
                    fp32_worst[key] = scores
        for corpus_name, bundle in (("N0", n0), ("N50000", n50000)):
            block = timing_block(tokenizer, model, num_labels, bundle, f"bge {dtype_name} {corpus_name}")
            timing["bge_reranker_base"].setdefault(dtype_name, {})[corpus_name] = {
                key: value for key, value in block.items() if key != "gold_ranks"
            }
            timing["bge_reranker_base"][dtype_name][corpus_name]["gold_ranks"] = block["gold_ranks"]
        if dtype_name == "fp32":
            rescued_now = _rescue_count(worst, worst_indexes, fp16_worst["query_passage"], scores_for_order(fp32_worst, "query_passage"))
            print(f"rescued {rescued_now}/3", flush=True)
            if rescued_now >= 2:
                full_run = full_fp32_metrics(tokenizer, model, num_labels, n0)
            else:
                full_run = {"ran": False, "reason": RESCUE_RULE, "rescued": rescued_now}
        unload(model, tokenizer)

    for dtype_name, dtype in (("fp16", torch.float16), ("fp32", torch.float32)):
        tokenizer, model, num_labels = load_reranker(MEDCPT_ID, MEDCPT_REVISION, dtype)
        for corpus_name, bundle in (("N0", n0), ("N50000", n50000)):
            block = timing_block(tokenizer, model, num_labels, bundle, f"medcpt {dtype_name} {corpus_name}")
            timing["medcpt"].setdefault(dtype_name, {})[corpus_name] = block
        unload(model, tokenizer)

    for local_index, question_index in enumerate(worst_indexes):
        pubid = int(eval_retrieval._json_pubid(n0["gold"][question_index]))
        row = {
            "pubid": pubid,
            "question_index": question_index,
            "question": n0["questions"][question_index],
            "bge_small_rank": n0["baseline_ranks"][question_index],
            "h1_fp16_query_passage_rank": stored[pubid],
        }
        for order_name in ("query_passage", "passage_query"):
            fp16_group = fp16_worst[order_name][local_index * CANDIDATES : (local_index + 1) * CANDIDATES]
            fp32_group = fp32_worst[order_name][local_index * CANDIDATES : (local_index + 1) * CANDIDATES]
            fp16_detail = gold_rank(worst["pubids"][local_index], worst["texts"][local_index], worst["gold"][local_index], fp16_group)
            fp32_detail = gold_rank(worst["pubids"][local_index], worst["texts"][local_index], worst["gold"][local_index], fp32_group)
            row[order_name] = {
                "fp16_gold_rank": fp16_detail["gold_rank"],
                "fp32_gold_rank": fp32_detail["gold_rank"],
                "fp16_nonfinite": nonfinite_counts(fp16_group),
                "fp32_nonfinite": nonfinite_counts(fp32_group),
                "fp16_minus_fp32": max_abs_diff(fp16_group, fp32_group),
                "rescued": fp16_detail["gold_rank"] != 1 and fp32_detail["gold_rank"] == 1,
            }
        worst_rows.append(row)

    rescued = sum(1 for row in worst_rows if row["query_passage"]["rescued"])
    rank_compare = {}
    for model_key, by_dtype in timing.items():
        rank_compare[model_key] = {}
        for corpus_name in ("N0", "N50000"):
            fp16_ranks = by_dtype["fp16"][corpus_name]["gold_ranks"]
            fp32_ranks = by_dtype["fp32"][corpus_name]["gold_ranks"]
            mismatches = []
            for index, (before, after) in enumerate(zip(fp16_ranks, fp32_ranks)):
                if before != after:
                    mismatches.append({"question_index": index, "fp16_rank": before, "fp32_rank": after})
            rank_compare[model_key][corpus_name] = {
                "questions": TIMING_QUERIES,
                "ranks_differ": len(mismatches),
                "mismatches": mismatches,
            }
            by_dtype["fp16"][corpus_name].pop("gold_ranks", None)
            by_dtype["fp32"][corpus_name].pop("gold_ranks", None)

    if full_run is None:
        full_run = {"ran": False, "reason": "fp32 full run was not reached"}
    elif "metrics" in full_run:
        full_run = {"ran": True, "rescued": rescued, **full_run}

    summary = {
        "experiment": "H1-diagnose",
        "device": torch.cuda.get_device_name(0),
        "card_source": CARD_SOURCE,
        "rescue_rule": RESCUE_RULE,
        "sanity_bge_reranker_base": card,
        "worst3_n0": {
            "rescued_query_passage": rescued,
            "rescued_of": 3,
            "full_n0_fp32_triggered": rescued >= 2,
            "questions": worst_rows,
        },
        "token_lengths": length_summary,
        "timing": timing,
        "gold_rank_fp16_vs_fp32": rank_compare,
        "n0_bge_reranker_base_fp32_full": full_run,
        "reproduced_dense_baseline": {
            "N0": n0["baseline_metrics"],
            "N50000": n50000["baseline_metrics"],
        },
    }
    write_summary(args.out_dir, summary)
    print(f"wrote {args.out_dir / 'summary.json'}", flush=True)
    print(f"rescued {rescued}/3 full_fp32={rescued >= 2}", flush=True)
    return 0


def scores_for_order(store: dict, order_name: str):
    return store[order_name]


def _rescue_count(worst: dict, worst_indexes: list[int], fp16_scores, fp32_scores) -> int:
    rescued = 0
    for local_index, _question_index in enumerate(worst_indexes):
        fp16_group = fp16_scores[local_index * CANDIDATES : (local_index + 1) * CANDIDATES]
        fp32_group = fp32_scores[local_index * CANDIDATES : (local_index + 1) * CANDIDATES]
        fp16_rank = gold_rank(worst["pubids"][local_index], worst["texts"][local_index], worst["gold"][local_index], fp16_group)["gold_rank"]
        fp32_rank = gold_rank(worst["pubids"][local_index], worst["texts"][local_index], worst["gold"][local_index], fp32_group)["gold_rank"]
        if fp16_rank != 1 and fp32_rank == 1:
            rescued += 1
    return rescued


if __name__ == "__main__":
    raise SystemExit(main())
