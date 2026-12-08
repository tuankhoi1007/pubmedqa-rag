"""Coverage, paired accuracy, and the offline H3 tables.

Chunk membership uses the full metadata catalog. A gold chunk that is absent
from the dense top-50 still counts toward the abstract and toward repair.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from scripts.analysis.io import ensure_script_path
from scripts.analysis.reconstruct import (
    RUNS,
    ChunkCatalog,
    ReconstructionError,
    chunks_for_pubid,
    fed_record,
    missing_gold_chunks,
    ordered_chunk_ids,
)
from scripts.analysis.stats import (
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    LABELS,
    PAIRS,
    bootstrap_paired,
    holm_three,
    label_prf,
    macro_f1,
    mcnemar_exact,
    newcombe_method10,
    paired_counts,
    wilson_interval,
)

BUCKETS = ("0", "partial", "full")
RANK_BUCKETS = ("rank1", "rank 2-3", "rank 4-10", "not in top-10")


def coverage_bucket(n_gold: int, gold_total: int) -> str:
    """Full means every gold chunk is present, not merely the pubid."""
    if gold_total < 1:
        raise ReconstructionError("gold abstract has no chunks in this index")
    if n_gold <= 0:
        return "0"
    if n_gold >= gold_total:
        return "full"
    return "partial"


def rank_bucket(rank: int | None) -> str:
    if rank == 1:
        return "rank1"
    if rank in (2, 3):
        return "rank 2-3"
    if rank is not None and 4 <= rank <= 10:
        return "rank 4-10"
    return "not in top-10"


def assemble(
    indexes: list[int],
    e2e: dict[str, dict[int, dict]],
    raw: dict[int, dict],
    v1_logits: dict[int, dict],
    v1_catalog: ChunkCatalog,
    dist_catalog: ChunkCatalog,
    *,
    top_k: int = 10,
) -> list[dict]:
    """Join the three stored answers with the rebuilt chunk lists."""
    labeled = set(v1_catalog.by_pubid)
    questions = []
    for index in indexes:
        raw_row = raw[index]
        gold_pub = str(raw_row["pubid"])
        gold = str(e2e["v1"][index]["gold"])
        for run in RUNS:
            row = e2e[run][index]
            if str(row["pubid"]) != gold_pub or str(row["gold"]) != gold:
                raise ReconstructionError(f"index {index} {run} gold or pubid does not match the cache")
        runs = {}
        for run in RUNS:
            catalog = v1_catalog if run == "v1" else dist_catalog
            fed = fed_record(raw_row, v1_logits.get(index), v1_catalog, dist_catalog, run, top_k)
            ordered = ordered_chunk_ids(raw_row, run)
            ordered_pubids = [_lookup_pubid(catalog, chunk_id, index) for chunk_id in ordered]
            ordered_texts = [_lookup_text(catalog, chunk_id, index) for chunk_id in ordered]
            gold_ids = chunks_for_pubid(catalog, gold_pub)
            n_gold = sum(pubid == gold_pub for pubid in fed["pubids"])
            rank = _first_hit(ordered_pubids, gold_pub)
            origins = [_origin(pubid, gold_pub, labeled) for pubid in fed["pubids"]]
            pred = str(e2e[run][index]["pred"])
            runs[run] = {
                "pred": pred,
                "correct": pred == gold,
                "sources": list(e2e[run][index]["sources"]),
                "chunk_ids": fed["chunk_ids"],
                "dense_scores": fed["dense_scores"],
                "medcpt_logits": fed["medcpt_logits"],
                "pubids": fed["pubids"],
                "texts": fed["texts"],
                "origin": origins,
                "ordered_ids": ordered,
                "ordered_pubids": ordered_pubids,
                "ordered_texts": ordered_texts,
                "gold_total": len(gold_ids),
                "gold_ids": list(gold_ids),
                "cov_k": n_gold,
                "cov": coverage_bucket(n_gold, len(gold_ids)),
                "gold_rank": rank,
                "rank_bucket": rank_bucket(rank),
            }
        questions.append(
            {
                "index": index,
                "gold": gold,
                "gold_pubid": gold_pub,
                "candidate_ids": [int(chunk_id) for chunk_id in raw_row["d50_chunk_ids"]],
                "raw": raw_row,
                "runs": runs,
            }
        )
    return questions


def analyze_slice(
    questions: list[dict],
    dist_catalog: ChunkCatalog,
    *,
    dev_rows: list[dict] | None = None,
    ks: tuple[int, ...] = (1, 3, 5, 10),
    h3_ms: tuple[int, ...] = (1, 2, 3),
    hybrid_target: int = 10,
    bootstrap_seed: int = BOOTSTRAP_SEED,
    bootstrap_resamples: int = BOOTSTRAP_RESAMPLES,
) -> dict:
    """Every table for one question slice. ``questions`` must already be sorted."""
    if not questions:
        raise ReconstructionError("the slice has no questions")
    n = len(questions)
    accuracy = {}
    correct = {}
    labels = _label_list(questions)
    for run in RUNS:
        golds = [q["gold"] for q in questions]
        preds = [q["runs"][run]["pred"] for q in questions]
        n_correct = sum(q["runs"][run]["correct"] for q in questions)
        low, high = wilson_interval(n_correct, n)
        per_label = {label: label_prf(golds, preds, label) for label in LABELS}
        accuracy[run] = {
            "correct": n_correct,
            "n": n,
            "accuracy": n_correct / n,
            "wilson95": [low, high],
            "macro_f1": macro_f1(golds, preds),
            "per_label": per_label,
            "pred_counts": dict(Counter(preds)),
        }
        correct[run] = np.asarray([q["runs"][run]["correct"] for q in questions], dtype=float)
    paired = {}
    pvalues = {}
    for left, right in PAIRS:
        block = _pair(questions, left, right, questions)
        key = f"{left}-{right}"
        paired[key] = block
        pvalues[key] = block["mcnemar_p"]
    holm = holm_three(pvalues)
    for key, value in holm.items():
        paired[key]["holm_p"] = value
    boot = bootstrap_paired(correct, seed=bootstrap_seed, resamples=bootstrap_resamples)
    for key, block in boot["pairs"].items():
        paired[key]["bootstrap_ci95"] = block["bootstrap_ci95"]
    coverage = {run: _coverage_summary(questions, run) for run in RUNS}
    intersections = {
        f"{left}|{right}": _intersection(questions, left, right) for left, right in PAIRS
    }
    decomposition = {
        f"{left}|{right}": _decomposition(questions, left, right) for left, right in PAIRS
    }
    nesting = _nesting(questions)
    scores = {run: _score_summary(questions, run) for run in RUNS}
    score_cells = {
        f"{left}|{right}": _score_cells(questions, left, right) for left, right in PAIRS
    }
    retrieval = {
        "heldout": _retrieval_from_questions(questions),
    }
    if dev_rows is not None:
        retrieval["dev"] = retrieval_from_rows(dev_rows, dist_catalog)
    h3 = {"heldout": _h3_block(questions, dist_catalog, h3_ms)}
    hybrid = {"heldout": _hybrid_block(questions, dist_catalog, hybrid_target)}
    if dev_rows is not None:
        h3["dev"] = {
            mode: h3_from_rows(dev_rows, dist_catalog, mode, h3_ms) for mode in ("dense", "medcpt")
        }
        hybrid["dev"] = {
            mode: hybrid_from_rows(dev_rows, dist_catalog, mode, hybrid_target)
            for mode in ("dense", "medcpt")
        }
    report = {
        "n": n,
        "indexes": [q["index"] for q in questions],
        "gold_counts": dict(Counter(q["gold"] for q in questions)),
        "accuracy": accuracy,
        "halves": _halves(questions),
        "paired": paired,
        "ratio": boot["ratio"],
        "bootstrap": {"seed": boot["seed"], "resamples": boot["resamples"], "ci": boot["ci"]},
        "transitions": _transitions(questions, labels),
        "coverage": coverage,
        "intersections": intersections,
        "decomposition": decomposition,
        "nesting": nesting,
        "rank_buckets": {run: _rank_table(questions, run) for run in RUNS},
        "rank1_restricted": _rank1_restricted(questions),
        "composition": {run: _composition(questions, run) for run in RUNS},
        "scores": scores,
        "score_cells": score_cells,
        "citations": {run: _citations(questions, run) for run in RUNS},
        "k_cuts": {run: {str(k): k_cut(questions, run, k) for k in ks} for run in RUNS},
        "retrieval": retrieval,
        "h3": h3,
        "hybrid": hybrid,
        "repair": repair_summary(questions, dist_catalog),
    }
    report["headline"] = _headline(report)
    return jsonable(report)


def k_cut(questions: list[dict], run: str, k: int) -> dict:
    """Prefix of length ``k`` on the run's ordered chunk list."""
    zero = full = 0
    fractions = []
    gold_chunks = []
    nongold = []
    pubs = []
    chars = []
    for question in questions:
        block = question["runs"][run]
        if len(block["ordered_pubids"]) < k:
            raise ReconstructionError(f"index {question['index']} {run} has fewer than {k} chunks")
        pubids = block["ordered_pubids"][:k]
        texts = block["ordered_texts"][:k]
        n_gold = sum(pubid == question["gold_pubid"] for pubid in pubids)
        total = block["gold_total"]
        bucket = coverage_bucket(n_gold, total)
        zero += bucket == "0"
        full += bucket == "full"
        fractions.append(n_gold / total)
        gold_chunks.append(n_gold)
        nongold.append(k - n_gold)
        pubs.append(len(set(pubids)))
        chars.append(sum(len(text) for text in texts))
    n = len(questions)
    return {
        "k": k,
        "n": n,
        "mean_coverage_fraction": float(np.mean(fractions)),
        "full": full,
        "partial": n - full - zero,
        "zero": zero,
        "mean_gold_chunks": float(np.mean(gold_chunks)),
        "mean_nongold_chunks": float(np.mean(nongold)),
        "mean_distinct_pubids": float(np.mean(pubs)),
        "mean_chars": float(np.mean(chars)),
    }


def h3_from_rows(rows: list[dict], catalog: ChunkCatalog, mode: str, ms: tuple[int, ...]) -> dict:
    return {str(m): _h3_one([_ranked_ids(row, mode) for row in rows], [str(row["pubid"]) for row in rows], catalog, m) for m in ms}


def h3_from_questions(questions: list[dict], catalog: ChunkCatalog, mode: str, m: int) -> dict:
    return _h3_one(
        [q["runs"][mode]["ordered_ids"] for q in questions],
        [q["gold_pubid"] for q in questions],
        catalog,
        m,
    )


def hybrid_from_rows(rows: list[dict], catalog: ChunkCatalog, mode: str, target: int) -> dict:
    return _hybrid_one(
        [_ranked_ids(row, mode) for row in rows],
        [str(row["pubid"]) for row in rows],
        catalog,
        target,
    )


def repair_summary(questions: list[dict], catalog: ChunkCatalog) -> dict:
    """Add every missing gold chunk to the MedCPT top-k list. Length is the union."""
    not_full = [q for q in questions if q["runs"]["medcpt"]["cov"] != "full"]
    lengths_not_full = []
    lengths_all = []
    inside = outside = 0
    for question in questions:
        fed = question["runs"]["medcpt"]["chunk_ids"]
        gold_ids = chunks_for_pubid(catalog, question["gold_pubid"])
        placed = missing_gold_chunks(fed, gold_ids, question["candidate_ids"])
        repaired = len(set(fed) | set(gold_ids))
        lengths_all.append(repaired)
        if question["runs"]["medcpt"]["cov"] != "full":
            lengths_not_full.append(repaired)
            inside += len(placed["inside_candidates"])
            outside += len(placed["outside_candidates"])
    return {
        "n_not_full": len(not_full),
        "n_partial": sum(q["runs"]["medcpt"]["cov"] == "partial" for q in questions),
        "n_zero": sum(q["runs"]["medcpt"]["cov"] == "0" for q in questions),
        "mean_repaired_length_not_full": float(np.mean(lengths_not_full)) if lengths_not_full else None,
        "mean_repaired_length_all": float(np.mean(lengths_all)),
        "missing_inside_candidates": inside,
        "missing_outside_candidates": outside,
    }


def retrieval_from_rows(rows: list[dict], catalog: ChunkCatalog) -> dict:
    """Dense and MedCPT gold-chunk ranks on one recon file."""
    dense_ranks = []
    medcpt_ranks = []
    for row in rows:
        gold = str(row["pubid"])
        dense_ids = [int(chunk_id) for chunk_id in row["d50_chunk_ids"]]
        medcpt_ids = _ranked_ids(row, "medcpt")
        dense_ranks.append(_first_hit([catalog.pubids[chunk_id] for chunk_id in dense_ids], gold))
        medcpt_ranks.append(_first_hit([catalog.pubids[chunk_id] for chunk_id in medcpt_ids], gold))
    return _retrieval_summary(dense_ranks, medcpt_ranks)


def jsonable(value):
    """Plain JSON values, including keys that were tuples."""
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _headline(report: dict) -> dict:
    vm = report["decomposition"]["v1|medcpt"]
    cells = vm["cells"]
    reverse = report["decomposition"]["medcpt|dense"]["cells"].get("partial|full")
    medcpt_cov = report["coverage"]["medcpt"]
    both_vm = report["score_cells"]["v1|medcpt"].get("full|full", {})
    both_vd = report["score_cells"]["v1|dense"].get("full|full", {})
    return {
        "n": report["n"],
        "correct": {run: report["accuracy"][run]["correct"] for run in RUNS},
        "only": {
            key: {"only_a": report["paired"][key]["only_a"], "only_b": report["paired"][key]["only_b"]}
            for key in ("v1-dense", "medcpt-dense", "v1-medcpt")
        },
        "net_v1_medcpt": {
            "full|full": cells.get("full|full", {}).get("net"),
            "partial|partial": cells.get("partial|partial", {}).get("net"),
            "0|0": cells.get("0|0", {}).get("net"),
            "full|partial": {
                "n": cells.get("full|partial", {}).get("n", 0),
                "net": cells.get("full|partial", {}).get("net"),
            },
            "total": vm["total_net"],
        },
        "nesting_by_pubid": f"{report['nesting']['prefix_by_pubid']}/{report['n']}",
        "nesting_by_pubid_and_text": f"{report['nesting']['prefix_by_pubid_and_text']}/{report['n']}",
        "v1_partial_dense_full": report["nesting"]["v1_partial_dense_full"],
        "reverse_medcpt_partial_dense_full": reverse,
        "medcpt_coverage": {
            "full": medcpt_cov["full"],
            "partial": medcpt_cov["partial"],
            "zero": medcpt_cov["zero"],
        },
        "h3_m1": {
            "heldout": _rate(report["h3"]["heldout"]["medcpt"]["1"]),
            "dev": _rate(report["h3"]["dev"]["medcpt"]["1"]) if "dev" in report["h3"] else None,
        },
        "hybrid_medcpt": {
            "heldout": _hybrid_rate(report["hybrid"]["heldout"]["medcpt"]),
            "dev": _hybrid_rate(report["hybrid"]["dev"]["medcpt"]) if "dev" in report["hybrid"] else None,
        },
        "repair": report["repair"],
        "nongold_dense_mean_both_full": {
            "v1_vs_medcpt": _non_gold_dense(both_vm),
            "v1_vs_dense": _non_gold_dense(both_vd),
        },
    }


def _pair(questions, left, right, selected) -> dict:
    counts = paired_counts(
        [q["runs"][left]["correct"] for q in selected],
        [q["runs"][right]["correct"] for q in selected],
    )
    interval = newcombe_method10(counts["both"], counts["only_a"], counts["only_b"], counts["neither"])
    n = len(selected)
    return {
        "n": n,
        **counts,
        "correct_a": counts["both"] + counts["only_a"],
        "correct_b": counts["both"] + counts["only_b"],
        "diff": interval["diff"],
        "newcombe95": [interval["low"], interval["high"]],
        "mcnemar_p": mcnemar_exact(counts["only_a"], counts["only_b"]) if n else None,
        "maybe_a": sum(q["runs"][left]["pred"] == "maybe" for q in selected),
        "maybe_b": sum(q["runs"][right]["pred"] == "maybe" for q in selected),
    }


def _coverage_summary(questions, run) -> dict:
    counts = Counter(q["runs"][run]["cov"] for q in questions)
    buckets = {}
    for name in BUCKETS:
        selected = [q for q in questions if q["runs"][run]["cov"] == name]
        n = len(selected)
        correct = sum(q["runs"][run]["correct"] for q in selected)
        maybe = sum(q["runs"][run]["pred"] == "maybe" for q in selected)
        low, high = wilson_interval(correct, n) if n else (None, None)
        buckets[name] = {
            "n": n,
            "correct": correct,
            "accuracy": None if n == 0 else correct / n,
            "wilson95": [low, high],
            "maybe": maybe,
        }
    return {
        "full": counts["full"],
        "partial": counts["partial"],
        "zero": counts["0"],
        "mean_fraction": float(np.mean([q["runs"][run]["cov_k"] / q["runs"][run]["gold_total"] for q in questions])),
        "buckets": buckets,
    }


def _intersection(questions, left, right) -> dict:
    cells = {}
    named = {
        "both_full": lambda q: q["runs"][left]["cov"] == "full" and q["runs"][right]["cov"] == "full",
        "both_partial": lambda q: q["runs"][left]["cov"] == "partial" and q["runs"][right]["cov"] == "partial",
        "left_full_right_partial": lambda q: q["runs"][left]["cov"] == "full" and q["runs"][right]["cov"] == "partial",
        "left_partial_right_full": lambda q: q["runs"][left]["cov"] == "partial" and q["runs"][right]["cov"] == "full",
        "either_zero": lambda q: q["runs"][left]["cov"] == "0" or q["runs"][right]["cov"] == "0",
    }
    for name, predicate in named.items():
        selected = [q for q in questions if predicate(q)]
        if not selected:
            continue
        block = _pair(questions, left, right, selected)
        if name == "both_partial":
            block["mean_coverage_fraction_a"] = float(
                np.mean([q["runs"][left]["cov_k"] / q["runs"][left]["gold_total"] for q in selected])
            )
            block["mean_coverage_fraction_b"] = float(
                np.mean([q["runs"][right]["cov_k"] / q["runs"][right]["gold_total"] for q in selected])
            )
        cells[name] = block
    only_left = [q for q in questions if q["runs"][left]["correct"] and not q["runs"][right]["correct"]]
    only_right = [q for q in questions if q["runs"][right]["correct"] and not q["runs"][left]["correct"]]
    return {
        "cells": cells,
        "only_a_coverage": _cov_counter(only_left, left, right),
        "only_b_coverage": _cov_counter(only_right, left, right),
    }


def _decomposition(questions, left, right) -> dict:
    cells = {}
    for left_bucket in BUCKETS:
        for right_bucket in BUCKETS:
            selected = [
                q
                for q in questions
                if q["runs"][left]["cov"] == left_bucket and q["runs"][right]["cov"] == right_bucket
            ]
            if not selected:
                continue
            block = _pair(questions, left, right, selected)
            block["net"] = block["only_a"] - block["only_b"]
            cells[f"{left_bucket}|{right_bucket}"] = block
    total = sum(block["net"] for block in cells.values())
    return {"cells": cells, "total_net": total}


def _nesting(questions) -> dict:
    prefix_pub = 0
    prefix_sig = 0
    failures = []
    j_values = []
    both_full = []
    for question in questions:
        v1 = question["runs"]["v1"]
        dense = question["runs"]["dense"]
        kept_pub = [pubid for pubid, origin in zip(dense["pubids"], dense["origin"]) if origin != "artificial"]
        kept_sig = [
            (pubid, text)
            for pubid, text, origin in zip(dense["pubids"], dense["texts"], dense["origin"])
            if origin != "artificial"
        ]
        v1_sig = list(zip(v1["pubids"], v1["texts"]))
        ok_pub = kept_pub == v1["pubids"][: len(kept_pub)]
        ok_sig = kept_sig == v1_sig[: len(kept_sig)]
        prefix_pub += ok_pub
        prefix_sig += ok_sig
        j = sum(origin == "artificial" for origin in dense["origin"])
        j_values.append(j)
        if not ok_pub and len(failures) < 15:
            failures.append({"index": question["index"], "kept": kept_pub, "v1_prefix": v1["pubids"][: len(kept_pub)]})
        if v1["cov"] == "full" and dense["cov"] == "full":
            both_full.append({"j": j, "v1_correct": v1["correct"], "dense_correct": dense["correct"]})
    by_j = {}
    for row in both_full:
        by_j.setdefault(row["j"], []).append(row)
    j_table = []
    for j in sorted(by_j):
        rows = by_j[j]
        m = len(rows)
        v1_correct = sum(row["v1_correct"] for row in rows)
        dense_correct = sum(row["dense_correct"] for row in rows)
        low_1, high_1 = wilson_interval(v1_correct, m)
        low_2, high_2 = wilson_interval(dense_correct, m)
        j_table.append(
            {
                "j": j,
                "n": m,
                "v1_correct": v1_correct,
                "dense_correct": dense_correct,
                "v1_wilson95": [low_1, high_1],
                "dense_wilson95": [low_2, high_2],
            }
        )
    return {
        "n": len(questions),
        "prefix_by_pubid": prefix_pub,
        "prefix_by_pubid_and_text": prefix_sig,
        "failure_examples": failures,
        "j_histogram": dict(sorted(Counter(j_values).items())),
        "v1_partial_dense_full": sum(
            q["runs"]["v1"]["cov"] == "partial" and q["runs"]["dense"]["cov"] == "full" for q in questions
        ),
        "both_full_by_j": j_table,
    }


def _score_summary(questions, run) -> dict:
    pooled = {metric: {"gold": [], "non": []} for metric in ("dense", "medcpt")}
    relative = {metric: {"gold": [], "non": []} for metric in ("dense", "medcpt")}
    per_question = {metric: {"gold": [], "non": [], "diff": []} for metric in ("dense", "medcpt")}
    by_origin = {"labeled": {"dense": [], "medcpt": []}, "artificial": {"dense": [], "medcpt": []}}
    origin_counts = Counter()
    for question in questions:
        block = question["runs"][run]
        scores = {"dense": block["dense_scores"], "medcpt": block["medcpt_logits"]}
        flags = [pubid == question["gold_pubid"] for pubid in block["pubids"]]
        for metric, values in scores.items():
            top = max(values)
            gold_values = [score for score, flag in zip(values, flags) if flag]
            non_values = [score for score, flag in zip(values, flags) if not flag]
            pooled[metric]["gold"].extend(gold_values)
            pooled[metric]["non"].extend(non_values)
            relative[metric]["gold"].extend(score - top for score in gold_values)
            relative[metric]["non"].extend(score - top for score in non_values)
            if gold_values and non_values:
                per_question[metric]["gold"].append(float(np.mean(gold_values)))
                per_question[metric]["non"].append(float(np.mean(non_values)))
                per_question[metric]["diff"].append(float(np.mean(gold_values) - np.mean(non_values)))
        for flag, origin, dense_score, logit in zip(
            flags, block["origin"], block["dense_scores"], block["medcpt_logits"]
        ):
            if flag or origin not in by_origin:
                continue
            origin_counts[origin] += 1
            by_origin[origin]["dense"].append(dense_score)
            by_origin[origin]["medcpt"].append(logit)
    out = {}
    for metric in ("dense", "medcpt"):
        out[metric] = {
            "gold": _stats(pooled[metric]["gold"]),
            "non": _stats(pooled[metric]["non"]),
            "gold_minus_top1": _stats(relative[metric]["gold"]),
            "non_minus_top1": _stats(relative[metric]["non"]),
            "per_question_gold_mean": _stats(per_question[metric]["gold"]),
            "per_question_non_mean": _stats(per_question[metric]["non"]),
            "per_question_diff": _stats(per_question[metric]["diff"]),
        }
    out["non_gold_origin_counts"] = dict(origin_counts)
    out["non_gold_by_origin"] = {
        origin: {metric: _stats(values) for metric, values in metrics.items()}
        for origin, metrics in by_origin.items()
    }
    return out


def _score_cells(questions, left, right) -> dict:
    groups = {
        "full|full": lambda q: q["runs"][left]["cov"] == "full" and q["runs"][right]["cov"] == "full",
        "partial|partial": lambda q: q["runs"][left]["cov"] == "partial" and q["runs"][right]["cov"] == "partial",
        "full|partial": lambda q: q["runs"][left]["cov"] == "full" and q["runs"][right]["cov"] == "partial",
        "partial|full": lambda q: q["runs"][left]["cov"] == "partial" and q["runs"][right]["cov"] == "full",
        "any_zero": lambda q: q["runs"][left]["cov"] == "0" or q["runs"][right]["cov"] == "0",
    }
    out = {}
    for name, predicate in groups.items():
        selected = [q for q in questions if predicate(q)]
        if not selected:
            continue
        out[name] = {"n": len(selected)}
        for run in (left, right):
            out[name][run] = _score_summary(selected, run)
    return out


def _citations(questions, run) -> dict:
    out = {}
    for label, flag in (("correct", True), ("incorrect", False)):
        selected = [q for q in questions if q["runs"][run]["correct"] is flag]
        empty = 0
        any_nongold = any_gold = no_gold = 0
        with_sources = 0
        for question in selected:
            sources = question["runs"][run]["sources"]
            if not sources:
                empty += 1
                continue
            with_sources += 1
            pubids = question["runs"][run]["pubids"]
            cited = [pubids[number - 1] == question["gold_pubid"] for number in sources]
            any_nongold += not all(cited)
            any_gold += any(cited)
            no_gold += not any(cited)
        low, high = wilson_interval(any_nongold, with_sources) if with_sources else (None, None)
        out[label] = {
            "n": len(selected),
            "empty_sources": empty,
            "with_sources": with_sources,
            "cites_any_nongold": any_nongold,
            "cites_any_gold": any_gold,
            "cites_no_gold": no_gold,
            "any_nongold_wilson95": [low, high],
        }
    return out


def _composition(questions, run) -> dict:
    blocks = [q["runs"][run] for q in questions]
    return {
        "mean_distinct_pubids": float(np.mean([len(set(block["pubids"])) for block in blocks])),
        "mean_gold_chunks": float(np.mean([block["cov_k"] for block in blocks])),
        "mean_nongold_chunks": float(np.mean([len(block["chunk_ids"]) - block["cov_k"] for block in blocks])),
    }


def _rank_table(questions, run) -> dict:
    out = {}
    groups = {name: [] for name in RANK_BUCKETS}
    for question in questions:
        groups[question["runs"][run]["rank_bucket"]].append(question)
    groups["all"] = list(questions)
    for name, selected in groups.items():
        n = len(selected)
        correct = sum(q["runs"][run]["correct"] for q in selected)
        low, high = wilson_interval(correct, n) if n else (None, None)
        out[name] = {
            "n": n,
            "correct": correct,
            "accuracy": None if n == 0 else correct / n,
            "wilson95": [low, high],
        }
    return out


def _rank1_restricted(questions) -> dict:
    out = {}
    for left, right, rank_run in (
        ("v1", "medcpt", "medcpt"),
        ("v1", "dense", "dense"),
        ("medcpt", "dense", "dense"),
        ("medcpt", "dense", "medcpt"),
    ):
        selected = [q for q in questions if q["runs"][rank_run]["rank_bucket"] == "rank1"]
        if not selected:
            continue
        out[f"{left}-vs-{right}|{rank_run}-rank1"] = _pair(questions, left, right, selected)
    return out


def _halves(questions) -> dict:
    out = {}
    for name, predicate in (
        ("[200,450)", lambda index: index < 450),
        ("[450,700)", lambda index: index >= 450),
    ):
        selected = [q for q in questions if predicate(q["index"])]
        n = len(selected)
        out[name] = {"n": n}
        for run in RUNS:
            correct = sum(q["runs"][run]["correct"] for q in selected)
            low, high = wilson_interval(correct, n) if n else (None, None)
            out[name][run] = {
                "correct": correct,
                "accuracy": None if n == 0 else correct / n,
                "wilson95": [low, high],
            }
    return out


def _transitions(questions, labels) -> dict:
    out = {}
    for left, right in (("v1", "dense"), ("dense", "medcpt"), ("v1", "medcpt")):
        block = {"all": _matrix(questions, left, right, labels)}
        for gold in LABELS:
            selected = [q for q in questions if q["gold"] == gold]
            block[f"gold={gold}"] = _matrix(selected, left, right, labels)
        only_left = [q for q in questions if q["runs"][left]["correct"] and not q["runs"][right]["correct"]]
        block["only_a_by_gold"] = _only_by_gold(only_left, right, labels)
        out[f"{left}->{right}"] = block
    return out


def _matrix(questions, left, right, labels) -> dict:
    counts = Counter((q["runs"][left]["pred"], q["runs"][right]["pred"]) for q in questions)
    return {
        "row_labels": list(labels),
        "column_labels": list(labels),
        "matrix": [[counts[(row, column)] for column in labels] for row in labels],
    }


def _only_by_gold(questions, other, labels) -> dict:
    rows = []
    for gold in LABELS:
        selected = [q for q in questions if q["gold"] == gold]
        counts = Counter(q["runs"][other]["pred"] for q in selected)
        rows.append({"gold": gold, "n": len(selected), "pred": {label: counts[label] for label in labels}})
    return {"n": len(questions), "rows": rows}


def _retrieval_from_questions(questions) -> dict:
    return _retrieval_summary(
        [q["runs"]["dense"]["gold_rank"] for q in questions],
        [q["runs"]["medcpt"]["gold_rank"] for q in questions],
    )


def _retrieval_summary(dense_ranks, medcpt_ranks) -> dict:
    ensure_script_path()
    from eval_retrieval import summarize_ranks

    def block(ranks):
        out = {}
        for k in (1, 3, 5, 10, 50):
            summary = summarize_ranks(ranks, k)
            out[f"R@{k}"] = summary["recall"]
            out[f"hits@{k}"] = summary["hits"]
            if k == 10:
                out["MRR@10"] = summary["mrr"]
        out["n"] = len(ranks)
        return out

    pulled = pushed = medcpt_only_rank1 = dense_only_rank1 = both_missing = 0
    for dense, medcpt in zip(dense_ranks, medcpt_ranks):
        medcpt_only_rank1 += medcpt == 1 and dense != 1
        dense_only_rank1 += dense == 1 and medcpt != 1
        pulled += dense is not None and dense > 10 and medcpt is not None and medcpt <= 10
        pushed += dense is not None and dense <= 10 and (medcpt is None or medcpt > 10)
        both_missing += dense is None and medcpt is None
    return {
        "dense": block(dense_ranks),
        "medcpt": block(medcpt_ranks),
        "medcpt_rank1_dense_not": medcpt_only_rank1,
        "dense_rank1_medcpt_not": dense_only_rank1,
        "pulled_into_top10": pulled,
        "pushed_out_of_top10": pushed,
        "neither_in_top50": both_missing,
    }


def _h3_block(questions, catalog, ms) -> dict:
    return {
        mode: {str(m): h3_from_questions(questions, catalog, mode, m) for m in ms}
        for mode in ("dense", "medcpt")
    }


def _hybrid_block(questions, catalog, target) -> dict:
    return {
        mode: _hybrid_one(
            [q["runs"][mode]["ordered_ids"] for q in questions],
            [q["gold_pubid"] for q in questions],
            catalog,
            target,
        )
        for mode in ("dense", "medcpt")
    }


def _h3_one(ranked_lists, golds, catalog, m) -> dict:
    included = []
    n_chunks = []
    nongold = []
    chars = []
    for ranked, gold in zip(ranked_lists, golds):
        seen: list[str] = []
        for chunk_id in ranked:
            pubid = catalog.pubids[int(chunk_id)]
            if pubid not in seen:
                seen.append(pubid)
            if len(seen) == m:
                break
        fed = [chunk_id for pubid in seen for chunk_id in catalog.by_pubid[pubid]]
        has_gold = gold in seen
        included.append(has_gold)
        n_chunks.append(len(fed))
        nongold.append(len(fed) - (len(catalog.by_pubid[gold]) if has_gold else 0))
        chars.append(sum(len(catalog.texts[chunk_id]) for chunk_id in fed))
    n = len(ranked_lists)
    return {
        "m": m,
        "n": n,
        "gold_abstract_included": sum(included),
        "mean_chunks": float(np.mean(n_chunks)),
        "mean_nongold_chunks": float(np.mean(nongold)),
        "mean_chars": float(np.mean(chars)),
    }


def _hybrid_one(ranked_lists, golds, catalog, target) -> dict:
    records = []
    for ranked, gold in zip(ranked_lists, golds):
        if not ranked:
            raise ReconstructionError("hybrid ranking is empty")
        top_pub = catalog.pubids[int(ranked[0])]
        fed = list(catalog.by_pubid[top_pub])
        seen = set(fed)
        for chunk_id in ranked:
            chunk_id = int(chunk_id)
            if chunk_id not in seen:
                fed.append(chunk_id)
                seen.add(chunk_id)
            if len(fed) >= target:
                break
        gold_ids = set(catalog.by_pubid[gold])
        n_gold = sum(chunk_id in gold_ids for chunk_id in fed)
        records.append(
            {
                "full": n_gold >= len(gold_ids),
                "n_chunks": len(fed),
                "nongold": len(fed) - n_gold,
                "chars": sum(len(catalog.texts[chunk_id]) for chunk_id in fed),
            }
        )
    n = len(records)
    return {
        "n": n,
        "full": sum(row["full"] for row in records),
        "mean_chunks": float(np.mean([row["n_chunks"] for row in records])),
        "mean_nongold_chunks": float(np.mean([row["nongold"] for row in records])),
        "mean_chars": float(np.mean([row["chars"] for row in records])),
    }


def _ranked_ids(row, mode) -> list[int]:
    if mode == "dense":
        return [int(chunk_id) for chunk_id in row["d50_chunk_ids"]]
    return [int(row["d50_chunk_ids"][int(position)]) for position in row["medcpt_order"]]


def _origin(pubid: str, gold: str, labeled: set[str]) -> str:
    if pubid == gold:
        return "gold"
    if pubid in labeled:
        return "labeled"
    return "artificial"


def _lookup_pubid(catalog, chunk_id, index) -> str:
    if chunk_id < 0 or chunk_id >= len(catalog.pubids):
        raise ReconstructionError(f"index {index} chunk id {chunk_id} is outside metadata")
    return catalog.pubids[chunk_id]


def _lookup_text(catalog, chunk_id, index) -> str:
    if chunk_id < 0 or chunk_id >= len(catalog.texts):
        raise ReconstructionError(f"index {index} chunk id {chunk_id} is outside metadata")
    return catalog.texts[chunk_id]


def _first_hit(pubids, gold):
    ensure_script_path()
    from eval_retrieval import first_hit_rank

    return first_hit_rank(pubids, gold)


def _stats(values) -> dict:
    if not values:
        return {"n": 0, "mean": None, "median": None}
    array = np.asarray(values, dtype=float)
    return {"n": int(array.size), "mean": float(array.mean()), "median": float(np.median(array))}


def _label_list(questions) -> list[str]:
    extra = sorted({q["runs"][run]["pred"] for q in questions for run in RUNS}.difference(LABELS))
    return list(LABELS) + extra


def _cov_counter(questions, left, right) -> dict:
    counts = Counter((q["runs"][left]["cov"], q["runs"][right]["cov"]) for q in questions)
    return {f"{a}|{b}": count for (a, b), count in sorted(counts.items())}


def _rate(block) -> dict:
    return {"included": block["gold_abstract_included"], "n": block["n"], "mean_chunks": block["mean_chunks"]}


def _hybrid_rate(block) -> dict:
    return {"full": block["full"], "n": block["n"], "mean_chunks": block["mean_chunks"]}


def _non_gold_dense(cell) -> dict:
    out = {}
    for run, block in cell.items():
        if run == "n" or not isinstance(block, dict):
            continue
        out[run] = block.get("dense", {}).get("non", {}).get("mean")
    return out
