import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import eval_distractor
import eval_rerank
import eval_retrieval


def _rows():
    return [
        {"chunk_id": 0, "pubid": 4, "text": "alpha gold first"},
        {"chunk_id": 1, "pubid": 4, "text": "alpha gold second"},
        {"chunk_id": 2, "pubid": 9, "text": "distractor promoted to the front of the list"},
    ]


def test_chunk_ids_keep_duplicate_pubids_in_order():
    pubids = eval_rerank.pubids_from_chunk_ids(_rows(), [2, 0, 1])

    assert pubids == [9, 4, 4]
    assert eval_retrieval.first_hit_rank(pubids, 4) == 2
    collapsed = list(dict.fromkeys(pubids))
    assert eval_retrieval.first_hit_rank(collapsed, 4) == 2
    assert len(pubids) > len(collapsed)
    with pytest.raises(RuntimeError, match="invalid chunk id"):
        eval_rerank.pubids_from_chunk_ids(_rows(), [3])


def test_score_matches_eval_distractor_cutoffs():
    assert eval_rerank.eval_distractor.score_retrieved is eval_distractor.score_retrieved
    retrieved = [9, 4, 4] + [7] * 9
    metrics, ranks = eval_distractor.score_retrieved([4], [retrieved])

    assert ranks == [2]
    assert metrics["1"]["hits"] == 0
    assert metrics["1"]["mrr"] == 0
    assert metrics["5"]["hits"] == 1
    assert metrics["5"]["mrr"] == pytest.approx(0.5)
    assert metrics["10"]["hits"] == 1
    assert metrics["10"]["mrr"] == pytest.approx(0.5)

    late = list(range(12))
    late_metrics, late_ranks = eval_distractor.score_retrieved([11], [late])
    assert late_ranks == [12]
    assert late_metrics["10"]["hits"] == 0
    assert late_metrics["10"]["mrr"] == 0
    assert eval_rerank.gold_in_top_50(late_ranks[0]) is True
    assert eval_rerank.gold_in_top_50(None) is False


def test_rank_histogram_uses_the_five_bins():
    assert eval_rerank.rank_bin(1) == "1"
    assert eval_rerank.rank_bin(2) == "2-5"
    assert eval_rerank.rank_bin(5) == "2-5"
    assert eval_rerank.rank_bin(6) == "6-10"
    assert eval_rerank.rank_bin(10) == "6-10"
    assert eval_rerank.rank_bin(11) == "11-50"
    assert eval_rerank.rank_bin(50) == "11-50"
    assert eval_rerank.rank_bin(51) == ">50"
    assert eval_rerank.rank_bin(None) == ">50"

    counts = eval_rerank.rank_histogram([1, 3, 8, 20, None])
    assert counts == {"1": 1, "2-5": 1, "6-10": 1, "11-50": 1, ">50": 1}
    assert sum(counts.values()) == 5


def test_ties_keep_dense_order():
    assert eval_rerank.rerank_indices([0.2, 0.9, 0.9]) == [1, 2, 0]


def test_n50000_baseline_gate_accepts_only_the_saved_hits():
    assert round(173 / 200, 3) == 0.865
    assert round(190 / 200, 3) == 0.95
    assert round(193 / 200, 3) == 0.965
    assert round(0.8990059523809524, 3) == 0.899

    def block(k, hits, mrr):
        return {"k": k, "n": 200, "hits": hits, "recall": hits / 200, "mrr": mrr}

    metrics = {
        "1": block(1, 173, 0.865),
        "5": block(5, 190, 0.8971666666666666),
        "10": block(10, 193, 0.8990059523809524),
    }
    assert eval_rerank.n50000_baseline_mismatch(metrics) == []
    metrics["10"]["hits"] = 192
    metrics["10"]["recall"] = 192 / 200
    assert eval_rerank.n50000_baseline_mismatch(metrics)


def test_r_at_1_counts_and_keeps_the_worst_three_examples():
    questions = [f"question {index}" for index in range(5)]
    gold = [10, 11, 12, 13, 14]
    before = [1, 4, 1, 1, 1]
    after = [1, 1, 6, None, 2]
    promoted_pubids = [90, 91, 92, 93, 94]
    promoted_texts = [f"promoted {index} " + ("x" * 180) for index in range(5)]

    change = eval_rerank.r_at_1_changes(
        questions,
        gold,
        before,
        after,
        promoted_pubids,
        promoted_texts,
    )

    assert change["improved"] == 1
    assert change["regressed"] == 3
    assert [row["question_index"] for row in change["examples_regressed"]] == [3, 2, 4]
    example = change["examples_regressed"][0]
    assert example["gold_rank_before"] == 1
    assert example["gold_rank_after"] is None
    assert example["promoted_pubid"] == 93
    assert example["promoted_chunk_prefix"] == promoted_texts[3][:150]
    assert len(example["promoted_chunk_prefix"]) == 150


def test_per_question_stores_rank_past_the_saved_top_10():
    pubids = list(range(12))
    rows = eval_rerank.build_per_question(
        ["where is the gold"],
        [11],
        [12],
        [pubids],
        {"medcpt": ([1], [[11, 0]])},
    )

    assert rows[0]["gold_in_top_50"] is True
    assert rows[0]["baseline"]["first_hit_rank"] == 12
    assert rows[0]["baseline"]["retrieved_pubids"] == list(range(10))
    assert rows[0]["medcpt"]["first_hit_rank"] == 1
    assert rows[0]["medcpt"]["retrieved_pubids"] == [11, 0]


def _summary(n_abstracts: int) -> dict:
    histogram = {"1": 1, "2-5": 0, "6-10": 0, "11-50": 0, ">50": 0}
    comparison = {
        "improved": 0,
        "regressed": 2,
        "examples_regressed": [],
    }
    record = {
        "key": "medcpt",
        "id": "ncbi/MedCPT-Cross-Encoder",
        "requested_revision": "abc",
        "max_length": 512,
        "dtype": "float16",
        "num_labels": 1,
        "score": "logit",
        "batch_size": 8,
        "warmup_pairs": 8,
        "ms_per_query": 1.0,
        "elapsed_seconds": 0.2,
        "scoring_peak_allocated_bytes": 10,
        "scoring_peak_gpu_used_bytes": 20,
    }
    other = dict(record)
    other["key"] = "bge_reranker_base"
    other["id"] = "BAAI/bge-reranker-base"
    metrics = {"1": {"recall": 1}, "5": {"recall": 1}, "10": {"recall": 1, "mrr": 1}}
    return eval_rerank.make_summary(
        artifact_dir=Path("artifacts/example"),
        base_dir=Path("artifacts/pubmedqa-bge-small-v1"),
        n_abstracts=n_abstracts,
        num_chunks=10,
        manifest_hash="c" * 64,
        v1_manifest_sha256=eval_rerank.V1_MANIFEST_SHA256,
        n=1,
        query_batch_size=8,
        baseline_metrics=metrics,
        reranker_metrics={"medcpt": metrics, "bge_reranker_base": metrics},
        histograms={"baseline": histogram, "medcpt": histogram, "bge_reranker_base": histogram},
        gold_in_top_50_count=1,
        comparisons={"medcpt": comparison, "bge_reranker_base": comparison},
        reranker_records=[record, other],
        device={"type": "cuda", "name": "test"},
        baseline_checked=n_abstracts == 50000,
    )


def test_summary_records_that_the_samples_are_not_nested():
    summary = _summary(50000)

    nesting = summary["sample_nesting"]
    assert nesting["nested"] is False
    assert nesting["seed"] == 42
    assert nesting["n_values"] == [10000, 50000]
    assert "not a subset" in nesting["note"]
    assert "not nested" in nesting["note"]
    assert summary["rank_histogram"]["medcpt"]["before"] == summary["rank_histogram"]["baseline"]
    assert summary["rank_histogram"]["medcpt"]["after"]["1"] == 1
    assert "n0_r_at_1_regressed" not in summary
    assert eval_rerank.MAX_LENGTH == 512
    assert eval_rerank.batch_schedule(8) == [8, 4, 2, 1]


def test_n0_summary_calls_out_reranker_regressions():
    summary = _summary(0)

    assert summary["n0_r_at_1_regressed"]["medcpt"] == 2
    assert summary["n0_r_at_1_regressed"]["bge_reranker_base"] == 2
    assert "no distractor" in summary["n0_r_at_1_regressed"]["note"]
    assert summary["sample_nesting"]["nested"] is False


def test_rerank_script_does_not_call_gemini():
    text = Path(eval_rerank.__file__).read_text(encoding="utf-8")
    assert "rag.gemini" not in text
    assert "google.genai" not in text
    assert "GEMINI_API_KEY" not in text
    assert eval_rerank.embed_texts is eval_retrieval.embed_texts or eval_rerank.embed_texts is not None
    from rag.embedding import embed_texts

    assert eval_rerank.embed_texts is embed_texts
