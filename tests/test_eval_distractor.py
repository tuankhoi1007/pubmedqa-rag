import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import build_distractor_index
import build_index
import eval_distractor
import eval_retrieval
from rag.core import clean_and_tokenize


def test_eval_uses_the_shared_encoder_and_notebook_tokenizer():
    from rag.embedding import embed_texts

    assert eval_distractor.embed_texts is embed_texts
    assert eval_distractor.clean_and_tokenize is clean_and_tokenize
    assert eval_distractor.tokenize("The cat, sat.") == ["cat", "sat"]
    assert eval_distractor.tokenize("The a cat") == ["cat"]
    assert "the" in eval_distractor.stopwords()
    assert len(eval_distractor.stopwords()) == 198


def test_bm25_keeps_duplicate_pubids_in_chunk_order():
    texts = ["alpha cat", "beta dog", "alpha alpha zebra", "mouse bird", "horse fish"]
    pubids = [1, 2, 1, 3, 4]
    orders = eval_distractor.bm25_rankings(texts, ["alpha"], k=5)

    assert orders[0][:2] == [2, 0]
    retrieved = [pubids[index] for index in orders[0]]
    assert retrieved[:2] == [1, 1]
    assert eval_retrieval.first_hit_rank(retrieved, 1) == 1
    collapsed = list(dict.fromkeys(retrieved))
    assert len(retrieved) > len(collapsed)


def test_score_uses_first_hit_inside_each_cutoff():
    metrics, ranks = eval_distractor.score_retrieved([9], [[4, 4, 4, 9]])

    assert ranks == [4]
    assert metrics["1"]["hits"] == 0
    assert metrics["5"]["hits"] == 1
    assert metrics["5"]["mrr"] == pytest.approx(0.25)
    assert metrics["10"]["hits"] == 1


def _v1_summary():
    return {
        "n_abstracts": 0,
        "metrics": {
            "dense": {
                "5": {"k": 5, "n": 200, "hits": 197, "recall": 197 / 200, "mrr": 0.9679166666666665},
                "10": {"k": 10, "n": 200, "hits": 198, "recall": 198 / 200, "mrr": 0.9686309523809524},
            }
        },
    }


def test_v1_dense_gate_accepts_the_recorded_result_only():
    assert eval_distractor.dense_mismatch(_v1_summary()) == []
    shifted = _v1_summary()
    shifted["metrics"]["dense"]["5"]["hits"] = 196
    shifted["metrics"]["dense"]["5"]["recall"] = 196 / 200
    assert eval_distractor.dense_mismatch(shifted)
    assert eval_distractor.guard_v1_check(_v1_summary(), enabled=False) == []
    with pytest.raises(ValueError, match="N=0"):
        eval_distractor.guard_v1_check({"n_abstracts": 5000}, enabled=True)


def _manifest():
    return build_distractor_index.assemble_distractor_manifest(
        dataset_revision=build_distractor_index.EXPECTED_DATASET_REVISION,
        model_revision=build_distractor_index.EXPECTED_MODEL_REVISION,
        base_chunks=3358,
        base_manifest_sha256="ab" * 32,
        n_abstracts=0,
        seed=42,
        counts={
            "labeled_pubids_found_in_artificial": 6,
            "artificial_duplicate_rows_dropped": 8,
        },
        distractor_chunks=0,
        dimension=384,
        truncation={"padding": True},
        library_versions={"numpy": "fixture"},
    )


def test_summary_copies_counts_embed_time_and_manifest_hash(tmp_path):
    manifest = _manifest()
    summary = eval_distractor.make_summary(
        artifact_dir=tmp_path / "artifact",
        base_dir=tmp_path / "v1",
        manifest=manifest,
        embed_seconds=0.0,
        manifest_hash="c" * 64,
        n=200,
        batch_size=8,
        dense_metrics={"5": {"hits": 197}},
        bm25_metrics={"5": {"hits": 180}},
        device={"type": "cuda"},
    )

    assert summary["labeled_pubids_found_in_artificial"] == 6
    assert summary["artificial_duplicate_rows_dropped"] == 8
    assert summary["embed_seconds"] == 0.0
    assert summary["artifact_manifest_hash"] == "c" * 64
    assert summary["num_chunks"] == 3358
    assert summary["bm25_log_reference"]["recall_at_5"] == 0.945
    assert summary["bm25_log_reference"]["mrr_at_5"] == 0.920
    assert summary["bm25"]["tokenizer"] == "rag.core.clean_and_tokenize"
    assert summary["bm25"]["lowercase"] is True
    assert summary["bm25"]["strip_punctuation"] is True
    assert summary["bm25"]["stopword_source"] == "scripts/nltk_english_stopwords.txt"
    assert summary["bm25"]["stopword_count"] == 198
    assert summary["bm25"] == manifest["bm25"]


def test_manifest_hash_is_sha256_of_the_file(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_bytes(b'{"num_chunks": 1}\n')
    assert eval_distractor.manifest_sha256(tmp_path) == eval_retrieval_sha(path)


def eval_retrieval_sha(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_prefix_must_match_the_base_vectors_and_texts(tmp_path):
    base = tmp_path / "v1"
    base_rows = [{"pubid": 10, "text": "base-a"}, {"pubid": 11, "text": "base-b"}]
    base_vectors = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    base_manifest = build_index.assemble_manifest(
        dataset_revision="rev-1",
        model_revision="model-1",
        dimension=3,
        num_chunks=2,
        truncation={"padding": True},
        library_versions={"numpy": "fixture"},
    )
    written = build_index.save_artifacts(base, base_vectors, base_rows, base_manifest)
    digest = eval_retrieval_sha(written["manifest.json"])
    extra_vectors = np.array([[0.0, 0.0, 1.0]], dtype=np.float32)
    out = tmp_path / "distractor"
    out_manifest = {
        "dimension": 3,
        "num_chunks": 3,
        "base": {"num_chunks": 2, "manifest_sha256": digest, "requested_revision": "rev-1"},
    }
    build_distractor_index.materialize(
        out,
        base_vectors,
        base_rows,
        [{"pubid": 30, "text": "extra"}],
        extra_vectors,
        {
            **out_manifest,
            "pooling": "cls",
            "normalization": "l2",
            "metric": "inner_product",
            "index": "IndexFlatIP",
            "dtype": "float32",
        },
    )
    index = build_index.load_index(out / "index.faiss")
    rows = build_index.read_metadata(out / "metadata.jsonl")
    eval_distractor.assert_prefix_matches_base(index, rows, base, out_manifest)

    broken = json.loads(json.dumps(out_manifest))
    broken["base"]["manifest_sha256"] = "f" * 64
    with pytest.raises(RuntimeError, match="hash"):
        eval_distractor.assert_prefix_matches_base(index, rows, base, broken)

    changed = [dict(row) for row in rows]
    changed[0]["text"] = "edited"
    with pytest.raises(RuntimeError, match="metadata prefix"):
        eval_distractor.assert_prefix_matches_base(index, changed, base, out_manifest)

    import faiss

    flipped = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    bad_index = faiss.IndexFlatIP(3)
    bad_index.add(np.ascontiguousarray(flipped, dtype=np.float32))
    with pytest.raises(RuntimeError, match="vector prefix"):
        eval_distractor.assert_prefix_matches_base(bad_index, rows, base, out_manifest)
