"""Coverage, nesting, and a small Newcombe difference. No GPU and no real artifact."""

import json
from pathlib import Path

import pytest

from scripts.analysis.coverage import analyze_slice, assemble
from scripts.analysis.reconstruct import ChunkCatalog

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "analysis" / "slice_case.json"


def _report():
    payload = json.loads(FIXTURE.read_text(encoding="utf-8"))
    v1 = ChunkCatalog.from_rows(payload["v1"])
    dist = ChunkCatalog.from_rows(payload["dist"])
    raw = {}
    e2e = {run: {} for run in ("v1", "dense", "medcpt")}
    logits = {}
    for question in payload["questions"]:
        index = question["index"]
        raw[index] = {
            "index": index,
            "pubid": question["pubid"],
            "v1_chunk_ids": question["v1"],
            "v1_scores": question["v1_scores"],
            "d50_chunk_ids": question["d50"],
            "d50_scores": [0.5] * len(question["d50"]),
            "medcpt_order": question["order"],
            "medcpt_logits": [0.1] * len(question["d50"]),
        }
        logits[index] = {
            "index": index,
            "v1_chunk_ids": question["v1"],
            "v1_medcpt_logits": [0.1, 0.2, 0.3],
        }
        for run in ("v1", "dense", "medcpt"):
            e2e[run][index] = {
                "index": index,
                "pubid": question["pubid"],
                "gold": question["gold"],
                "pred": question["pred"][run],
                "sources": question["sources"][run],
            }
    questions = assemble(
        [question["index"] for question in payload["questions"]],
        e2e,
        raw,
        logits,
        v1,
        dist,
        top_k=payload["top_k"],
    )
    return analyze_slice(
        questions,
        dist,
        ks=(1, 3),
        h3_ms=(1, 2),
        hybrid_target=payload["top_k"],
        bootstrap_resamples=200,
    )


def test_fixture_reproduces_net_nesting_coverage_and_newcombe():
    report = _report()
    headline = report["headline"]
    assert headline["n"] == 5
    assert headline["nesting_by_pubid"] == "5/5"
    assert headline["nesting_by_pubid_and_text"] == "5/5"
    assert headline["v1_partial_dense_full"] == 0
    assert headline["medcpt_coverage"] == {"full": 1, "partial": 3, "zero": 1}
    net = headline["net_v1_medcpt"]
    assert net["full|full"] == 1
    assert net["partial|partial"] == -1
    assert net["0|0"] == 0
    assert net["full|partial"] == {"n": 2, "net": 1}
    assert net["total"] == 1
    reverse = headline["reverse_medcpt_partial_dense_full"]
    assert reverse["n"] == 1
    assert reverse["correct_b"] == 1
    assert reverse["correct_a"] == 1
    assert report["paired"]["v1-medcpt"]["only_a"] == 2
    assert report["paired"]["v1-medcpt"]["only_b"] == 1
    assert report["paired"]["v1-medcpt"]["diff"] == pytest.approx(0.2)
    assert report["repair"]["mean_repaired_length_not_full"] == 4.25
    assert report["repair"]["missing_inside_candidates"] == 3
    assert report["repair"]["missing_outside_candidates"] == 2
    assert headline["h3_m1"]["heldout"]["included"] == 4
    both_full = headline["nongold_dense_mean_both_full"]["v1_vs_medcpt"]
    assert both_full["v1"] == 0.5
    assert report["coverage"]["medcpt"]["buckets"]["0"]["maybe"] == 1
