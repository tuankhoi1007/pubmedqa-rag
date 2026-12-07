"""Rebuild the chunk lists that each end-to-end run put in the prompt.

Gold chunks are read from the full ``metadata.jsonl`` of the index that
produced the list. A chunk that never entered the dense top-50 is still
returned when its pubid is requested.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

TOP_K = 10
CANDIDATES = 50
SCORE_TOLERANCE = 1e-5
SPOTLIGHT_INDEXES = (600, 609, 697)
RUNS = ("v1", "dense", "medcpt")


class ReconstructionError(RuntimeError):
    """A rebuilt list does not match the stored end-to-end row."""


@dataclass(frozen=True)
class ChunkCatalog:
    """Chunk ids are positions in ``metadata.jsonl``."""

    pubids: tuple[str, ...]
    texts: tuple[str, ...]
    by_pubid: dict[str, tuple[int, ...]]

    @classmethod
    def from_rows(cls, rows: list[dict]) -> "ChunkCatalog":
        pubids: list[str] = []
        texts: list[str] = []
        by_pubid: dict[str, list[int]] = defaultdict(list)
        for position, row in enumerate(rows):
            if "chunk_id" in row and int(row["chunk_id"]) != position:
                raise ReconstructionError(
                    f"metadata row {position} has chunk_id {row.get('chunk_id')}"
                )
            if "pubid" not in row or "text" not in row or not isinstance(row["text"], str):
                raise ReconstructionError(f"metadata row {position} is missing pubid or text")
            pubid = str(row["pubid"])
            pubids.append(pubid)
            texts.append(row["text"])
            by_pubid[pubid].append(position)
        return cls(
            tuple(pubids),
            tuple(texts),
            {pubid: tuple(chunk_ids) for pubid, chunk_ids in by_pubid.items()},
        )


def chunks_for_pubid(catalog: ChunkCatalog, pubid) -> tuple[int, ...]:
    """Every chunk of this abstract, in metadata order, including those outside top-50."""
    found = catalog.by_pubid.get(str(pubid))
    if found is None:
        raise ReconstructionError(f"pubid {pubid} is not in this metadata")
    return found


def index_rows(rows: list[dict], label: str) -> dict[int, dict]:
    """Map ``index`` to one row. A repeated index is an error."""
    indexed: dict[int, dict] = {}
    for row in rows:
        if "index" not in row or isinstance(row["index"], bool) or not isinstance(row["index"], int):
            raise ReconstructionError(f"{label} row has no integer index")
        index = row["index"]
        if index in indexed:
            raise ReconstructionError(f"{label} repeats index {index}")
        indexed[index] = row
    return indexed


def ordered_chunk_ids(raw: dict, run: str, limit: int | None = None) -> list[int]:
    """Chunk ids in the order that run presented them. ``limit`` keeps a prefix."""
    if run == "v1":
        ordered = [int(chunk_id) for chunk_id in raw["v1_chunk_ids"]]
    elif run == "dense":
        ordered = [int(chunk_id) for chunk_id in raw["d50_chunk_ids"]]
    elif run == "medcpt":
        _require_permutation(raw)
        ordered = [int(raw["d50_chunk_ids"][int(position)]) for position in raw["medcpt_order"]]
    else:
        raise ReconstructionError(f"unknown run {run}")
    if limit is None:
        return ordered
    if len(ordered) < limit:
        raise ReconstructionError(
            f"index {raw.get('index')} {run} has {len(ordered)} chunks, need {limit}"
        )
    return ordered[:limit]


def fed_record(
    raw: dict,
    v1_logits: dict | None,
    v1_catalog: ChunkCatalog,
    dist_catalog: ChunkCatalog,
    run: str,
    top_k: int = TOP_K,
) -> dict:
    """Top-k chunk ids, dense scores, and MedCPT logits aligned to that order."""
    ids = ordered_chunk_ids(raw, run, top_k)
    if run == "v1":
        if v1_logits is None:
            raise ReconstructionError(f"index {raw.get('index')} is missing v1 MedCPT logits")
        if [int(chunk_id) for chunk_id in v1_logits["v1_chunk_ids"][:top_k]] != ids:
            raise ReconstructionError(f"index {raw.get('index')} v1 logit ids do not match the fed list")
        dense_scores = [float(score) for score in raw["v1_scores"][:top_k]]
        logits = [float(score) for score in v1_logits["v1_medcpt_logits"][:top_k]]
        catalog = v1_catalog
    elif run == "dense":
        dense_scores = [float(score) for score in raw["d50_scores"][:top_k]]
        logits = [float(score) for score in raw["medcpt_logits"][:top_k]]
        catalog = dist_catalog
    else:
        positions = [int(position) for position in raw["medcpt_order"][:top_k]]
        dense_scores = [float(raw["d50_scores"][position]) for position in positions]
        logits = [float(raw["medcpt_logits"][position]) for position in positions]
        catalog = dist_catalog
    if not (len(ids) == len(dense_scores) == len(logits) == top_k):
        raise ReconstructionError(f"index {raw.get('index')} {run} fed list is not length {top_k}")
    pubids: list[str] = []
    texts: list[str] = []
    for chunk_id in ids:
        pubid, text = _lookup(catalog, chunk_id, raw.get("index"))
        pubids.append(pubid)
        texts.append(text)
    return {
        "chunk_ids": ids,
        "dense_scores": dense_scores,
        "medcpt_logits": logits,
        "pubids": pubids,
        "texts": texts,
    }


def missing_gold_chunks(fed_ids, gold_ids, candidate_ids) -> dict[str, list[int]]:
    """Gold chunks absent from the fed list, split by membership in the dense candidates."""
    fed = {int(chunk_id) for chunk_id in fed_ids}
    candidates = {int(chunk_id) for chunk_id in candidate_ids}
    missing = [int(chunk_id) for chunk_id in gold_ids if int(chunk_id) not in fed]
    return {
        "missing": missing,
        "inside_candidates": [chunk_id for chunk_id in missing if chunk_id in candidates],
        "outside_candidates": [chunk_id for chunk_id in missing if chunk_id not in candidates],
    }


def check_against_e2e(
    e2e_by_run: dict[str, dict[int, dict]],
    raw_by_index: dict[int, dict],
    *,
    top_k: int = TOP_K,
    tolerance: float = SCORE_TOLERANCE,
    spotlight: tuple[int, ...] = SPOTLIGHT_INDEXES,
) -> dict:
    """Fail when rebuilt top-1 scores, dense ranks, rerank ranks, or sources disagree.

    MedCPT ``top1_score`` is the dense inner product of dense rank 1, before
    the reranker runs. ``dense_ranks`` are 1-based positions in that candidate
    list. ``rerank_ranks`` are 1..``top_k`` in prompt order.
    """
    for run in RUNS:
        if run not in e2e_by_run:
            raise ReconstructionError(f"missing e2e run {run}")
    common = sorted(
        set(e2e_by_run["v1"]) & set(e2e_by_run["dense"]) & set(e2e_by_run["medcpt"]) & set(raw_by_index)
    )
    if not common:
        raise ReconstructionError("no question is present in all three runs and the cache")
    problems: list[str] = []
    max_diff = {run: 0.0 for run in RUNS}
    ranks_ok = 0
    rerank_ok = 0
    sources_ok = {run: 0 for run in RUNS}
    spotlight_report: dict[str, dict] = {}
    for index in common:
        raw = raw_by_index[index]
        _require_permutation(raw)
        detail: dict = {"in_intersection": True}
        for run, score_key in (("v1", "v1_scores"), ("dense", "d50_scores"), ("medcpt", "d50_scores")):
            stored = float(e2e_by_run[run][index]["top1_score"])
            rebuilt = float(raw[score_key][0])
            diff = abs(stored - rebuilt)
            max_diff[run] = max(max_diff[run], diff)
            detail[f"{run}_top1_abs_diff"] = diff
            if diff > tolerance:
                problems.append(
                    f"index {index} {run} top1_score stored={stored} rebuilt={rebuilt} abs_diff={diff}"
                )
        expected_ranks = [int(position) + 1 for position in raw["medcpt_order"][:top_k]]
        stored_ranks = [int(rank) for rank in e2e_by_run["medcpt"][index]["dense_ranks"]]
        detail["dense_ranks_match"] = stored_ranks == expected_ranks
        detail["dense_ranks_stored"] = stored_ranks
        detail["dense_ranks_rebuilt"] = expected_ranks
        if stored_ranks == expected_ranks:
            ranks_ok += 1
        else:
            problems.append(
                f"index {index} medcpt dense_ranks stored={stored_ranks} rebuilt={expected_ranks}"
            )
        expected_rerank = list(range(1, top_k + 1))
        stored_rerank = [int(rank) for rank in e2e_by_run["medcpt"][index]["rerank_ranks"]]
        detail["rerank_ranks_match"] = stored_rerank == expected_rerank
        if stored_rerank == expected_rerank:
            rerank_ok += 1
        else:
            problems.append(
                f"index {index} rerank_ranks stored={stored_rerank} expected={expected_rerank}"
            )
        for run in RUNS:
            sources = e2e_by_run[run][index].get("sources")
            in_range = (
                isinstance(sources, list)
                and all(isinstance(number, int) and not isinstance(number, bool) and 1 <= number <= top_k for number in sources)
            )
            detail[f"{run}_sources_in_range"] = in_range
            if in_range:
                sources_ok[run] += 1
            else:
                problems.append(f"index {index} {run} sources {sources!r} are not all in 1..{top_k}")
        if index in spotlight:
            spotlight_report[str(index)] = detail
    for index in spotlight:
        spotlight_report.setdefault(str(index), {"in_intersection": False})
    if problems:
        preview = "\n".join(problems[:20])
        extra = "" if len(problems) <= 20 else f"\n... {len(problems) - 20} more"
        raise ReconstructionError(
            f"reconstruction does not match stored e2e rows ({len(problems)} mismatches):\n{preview}{extra}"
        )
    return {
        "n_checked": len(common),
        "top1_max_abs_diff": max_diff,
        "tolerance": tolerance,
        "medcpt_dense_ranks_exact": ranks_ok,
        "medcpt_rerank_ranks_exact": rerank_ok,
        "sources_in_range": sources_ok,
        "spotlight": spotlight_report,
    }


def _lookup(catalog: ChunkCatalog, chunk_id: int, index) -> tuple[str, str]:
    if chunk_id < 0 or chunk_id >= len(catalog.pubids):
        raise ReconstructionError(f"index {index} chunk id {chunk_id} is outside metadata")
    return catalog.pubids[chunk_id], catalog.texts[chunk_id]


def _require_permutation(raw: dict) -> None:
    order = [int(position) for position in raw["medcpt_order"]]
    n = len(raw["d50_chunk_ids"])
    if sorted(order) != list(range(n)):
        raise ReconstructionError(
            f"index {raw.get('index')} medcpt_order is not a permutation of the dense candidates"
        )
