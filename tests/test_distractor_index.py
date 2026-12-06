import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import build_distractor_index
import build_index
import eval_retrieval


def test_embed_texts_is_the_shared_encoder():
    from rag.embedding import embed_texts

    assert build_distractor_index.embed_texts is embed_texts


def test_collapse_drops_labeled_pubids_and_keeps_one_row():
    pubids = [5, 5, 7, 7, 8, 9, 8, 4]
    eligible, counts = build_distractor_index.collapse_artificial(pubids, {5, 4})

    assert eligible == [2, 4, 5]
    assert counts == {
        "labeled_pubids_found_in_artificial": 2,
        "artificial_duplicate_rows_dropped": 2,
    }
    assert [pubids[index] for index in eligible] == [7, 8, 9]


def test_sample_is_seeded_sorted_and_stable():
    assert build_distractor_index.sample_positions(20, 5, 42) == [1, 8, 11, 13, 19]
    assert build_distractor_index.sample_positions(20, 5, 42) == [1, 8, 11, 13, 19]
    assert build_distractor_index.sample_positions(4, 0, 42) == []
    with pytest.raises(ValueError):
        build_distractor_index.sample_positions(3, 4, 42)


def test_chosen_rows_follow_eligible_order_and_skip_labeled_pubids():
    pubids = [5, 5, 7, 7, 8, 9, 8, 4]
    eligible, _counts = build_distractor_index.collapse_artificial(pubids, {5, 4})
    chosen = build_distractor_index.chosen_row_indices(eligible, 2, 42)

    assert chosen == sorted(chosen)
    assert len(chosen) == 2
    assert set(chosen).issubset(eligible)
    assert {pubids[index] for index in chosen}.isdisjoint({5, 4})


def test_empty_distractor_does_not_call_the_embedder():
    def boom(_texts):
        raise AssertionError("N=0 must not embed")

    vectors, seconds = build_distractor_index.embed_new_chunks([], dimension=4, embedder=boom)

    assert vectors.shape == (0, 4)
    assert vectors.dtype == np.float32
    assert seconds == 0.0


def test_output_inside_the_base_directory_is_refused(tmp_path):
    base = tmp_path / "v1"
    base.mkdir()
    with pytest.raises(RuntimeError, match="v1"):
        build_distractor_index.refuse_output_dir(base, base)
    with pytest.raises(RuntimeError, match="v1"):
        build_distractor_index.refuse_output_dir(base, base / "nested")


def _counts():
    return {
        "labeled_pubids_found_in_artificial": 3,
        "artificial_duplicate_rows_dropped": 4,
    }


def _manifest(base_chunks: int = 3358, distractor_chunks: int = 0) -> dict:
    return build_distractor_index.assemble_distractor_manifest(
        dataset_revision=build_distractor_index.EXPECTED_DATASET_REVISION,
        model_revision=build_distractor_index.EXPECTED_MODEL_REVISION,
        base_chunks=base_chunks,
        base_manifest_sha256="a" * 64,
        n_abstracts=0,
        seed=42,
        counts=_counts(),
        distractor_chunks=distractor_chunks,
        dimension=384 if base_chunks == 3358 else 3,
        truncation={
            "padding": True,
            "truncation": True,
            "max_length_argument": None,
            "model_max_length": 512,
            "effective_max_length": 512,
        },
        library_versions={"numpy": "fixture"},
    )


def test_manifest_records_exclusion_counts_and_not_embed_time():
    manifest = _manifest()

    assert manifest["distractor"]["labeled_pubids_found_in_artificial"] == 3
    assert manifest["distractor"]["artificial_duplicate_rows_dropped"] == 4
    assert manifest["num_chunks"] == 3358
    assert manifest["bm25"]["lowercase"] is True
    assert manifest["bm25"]["strip_punctuation"] is True
    assert manifest["bm25"]["split"] == "whitespace"
    assert manifest["bm25"]["stopword_source"] == "scripts/nltk_english_stopwords.txt"
    assert manifest["bm25"]["stopword_count"] == 198
    assert "embed_seconds" not in manifest
    assert "dataset" not in manifest


def test_v1_eval_refuses_a_distractor_manifest():
    with pytest.raises(RuntimeError, match="dataset"):
        eval_retrieval._check_manifest(_manifest())


def test_saved_prefix_keeps_base_order_and_bytes(tmp_path):
    base = tmp_path / "v1"
    base_rows = [
        {"pubid": 10, "text": "base-a"},
        {"pubid": 11, "text": "base-b"},
    ]
    base_vectors = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    base_manifest = build_index.assemble_manifest(
        dataset_revision="rev-1",
        model_revision="model-1",
        dimension=3,
        num_chunks=2,
        truncation={"padding": True},
        library_versions={"numpy": "fixture"},
    )
    build_index.save_artifacts(base, base_vectors, base_rows, base_manifest)
    before = {
        path.name: path.read_bytes()
        for path in base.iterdir()
    }
    extra = build_distractor_index.chunk_examples(
        [{"pubid": 30, "context": {"contexts": ["d1", "d2"]}}]
    )
    extra_vectors = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]], dtype=np.float32)
    manifest = _manifest(base_chunks=2, distractor_chunks=2)
    manifest["num_chunks"] = 4
    manifest["base"]["num_chunks"] = 2
    out = tmp_path / "distractor"
    build_distractor_index.materialize(out, base_vectors, base_rows, extra, extra_vectors, manifest)

    rows = build_index.read_metadata(out / "metadata.jsonl")
    assert [(row["pubid"], row["text"]) for row in rows] == [
        (10, "base-a"),
        (11, "base-b"),
        (30, "d1"),
        (30, "d2"),
    ]
    index = build_index.load_index(out / "index.faiss")
    prefix = np.ascontiguousarray(index.reconstruct_n(0, 2), dtype=np.float32)
    assert np.array_equal(prefix, base_vectors)
    after = {path.name: path.read_bytes() for path in base.iterdir()}
    assert after == before


def _v1_dense_summary() -> dict:
    return {
        "n_abstracts": 0,
        "metrics": {
            "dense": {
                "5": {"k": 5, "n": 200, "hits": 197, "recall": 197 / 200, "mrr": 0.9679166666666665},
                "10": {"k": 10, "n": 200, "hits": 198, "recall": 198 / 200, "mrr": 0.9686309523809524},
            }
        },
    }


def test_n0_sanity_file_gates_a_later_build(tmp_path):
    missing = tmp_path / "missing.json"
    with pytest.raises(RuntimeError, match="missing"):
        build_distractor_index.require_n0_sanity(missing)

    bad = tmp_path / "bad.json"
    payload = _v1_dense_summary()
    payload["metrics"]["dense"]["5"]["hits"] = 190
    bad.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(RuntimeError, match="do not match"):
        build_distractor_index.require_n0_sanity(bad)

    later = tmp_path / "later.json"
    later_payload = _v1_dense_summary()
    later_payload["n_abstracts"] = 5000
    later.write_text(json.dumps(later_payload), encoding="utf-8")
    with pytest.raises(RuntimeError, match="N=0"):
        build_distractor_index.require_n0_sanity(later)

    good = tmp_path / "summary.json"
    good.write_text(json.dumps(_v1_dense_summary()), encoding="utf-8")
    build_distractor_index.require_n0_sanity(good)


def test_build_stats_record_embed_seconds_once(tmp_path):
    path = build_distractor_index.write_build_stats(tmp_path, 1.5)
    assert json.loads(path.read_text(encoding="utf-8")) == {"embed_seconds": 1.5}
    with pytest.raises(FileExistsError):
        build_distractor_index.write_build_stats(tmp_path, 2.0)


def test_scripts_do_not_reference_gemini():
    root = Path(__file__).resolve().parents[1] / "scripts"
    for name in ("build_distractor_index.py", "eval_distractor.py"):
        text = (root / name).read_text(encoding="utf-8")
        assert "rag.gemini" not in text
        assert "google.genai" not in text
        assert "GEMINI_API_KEY" not in text
