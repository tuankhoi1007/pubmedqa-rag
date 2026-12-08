"""Reconstruction tests on a fake catalog. No real artifact and no GPU."""

import json
from pathlib import Path

import pytest

from scripts.analysis.reconstruct import (
    ChunkCatalog,
    ReconstructionError,
    check_against_e2e,
    chunks_for_pubid,
    missing_gold_chunks,
)

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "analysis" / "outside_top50.json"


def _load():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def test_gold_chunks_outside_the_dense_candidates_are_returned():
    payload = _load()
    catalog = ChunkCatalog.from_rows(payload["metadata"])
    gold = chunks_for_pubid(catalog, payload["cache"]["pubid"])
    assert gold == (0, 1)
    assert 1 not in payload["top50_chunk_ids"]
    placed = missing_gold_chunks([0], gold, payload["top50_chunk_ids"])
    assert placed["inside_candidates"] == []
    assert placed["outside_candidates"] == [1]


def test_matching_rows_pass_and_a_score_mismatch_is_named():
    payload = _load()
    raw = {payload["cache"]["index"]: payload["cache"]}
    e2e = {
        run: {payload["cache"]["index"]: dict(row)}
        for run, row in payload["e2e"].items()
    }
    report = check_against_e2e(e2e, raw, top_k=1, spotlight=(7,))
    assert report["n_checked"] == 1
    assert report["medcpt_dense_ranks_exact"] == 1
    assert report["medcpt_rerank_ranks_exact"] == 1
    assert report["spotlight"]["7"]["dense_ranks_match"] is True
    assert report["spotlight"]["7"]["rerank_ranks_match"] is True

    e2e["medcpt"][7]["top1_score"] = 0.70
    with pytest.raises(ReconstructionError, match="index 7 medcpt top1_score"):
        check_against_e2e(e2e, raw, top_k=1, spotlight=(7,))


def test_chunk_id_must_follow_metadata_order():
    rows = [
        {"chunk_id": 1, "pubid": "G", "text": "shifted"},
        {"chunk_id": 0, "pubid": "G", "text": "other"},
    ]
    with pytest.raises(ReconstructionError, match="chunk_id"):
        ChunkCatalog.from_rows(rows)
