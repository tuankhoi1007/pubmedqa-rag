import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import eval_e2e
from rag.engine import RAGConfig, RAGEngine
from rag.rerank import MEDCPT_REVISION, rerank_indices

ROOT = Path(__file__).resolve().parents[1]
QUESTION = "Is metformin associated with lower mortality?"


class FixedEmbedder:
    def __init__(self, vector):
        self.vector = np.asarray(vector, dtype=np.float32)
        self.calls = []

    def embed(self, texts):
        self.calls.append(list(texts))
        row = self.vector.reshape(1, -1)
        return np.repeat(row, len(texts), axis=0)


class ScriptedClient:
    def __init__(self, raw="Answer: yes\nSources: 1"):
        self.raw = raw
        self.prompts = []

    def generate(self, prompt, model):
        self.prompts.append(prompt)
        return self.raw


class FakeReranker:
    """Scores supplied by the test. ``load`` does not import torch."""

    def __init__(self, scores):
        self.scores = [float(score) for score in scores]
        self.calls = []
        self.loads = 0
        self.revision = "fake-revision"
        self.dtype = "float32"
        self.batch_size = 8
        self.device_name = "cpu"

    def load(self):
        self.loads += 1

    def rerank(self, query, texts):
        self.calls.append({"query": query, "texts": list(texts)})
        if len(self.scores) != len(texts):
            raise AssertionError(f"{len(self.scores)} scores for {len(texts)} texts")
        return {"order": rerank_indices(self.scores), "scores": list(self.scores), "ms": 12.5}


class BoomReranker:
    def load(self):
        raise AssertionError("reranker loaded")

    def rerank(self, query, texts):
        raise AssertionError("reranker called")


def _write_artifact(directory):
    import faiss

    rows = [
        {"chunk_id": 0, "pubid": 111, "text": "alpha"},
        {"chunk_id": 1, "pubid": 222, "text": "beta"},
        {"chunk_id": 2, "pubid": 111, "text": "gamma"},
    ]
    matrix = np.eye(3, dtype=np.float32)
    index = faiss.IndexFlatIP(3)
    index.add(matrix)
    directory.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(directory / "index.faiss"))
    with (directory / "metadata.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    manifest = {
        "model": {"id": "BAAI/bge-small-en-v1.5", "requested_revision": "model-sha"},
        "pooling": "cls",
        "normalization": "l2",
        "metric": "inner_product",
        "index": "IndexFlatIP",
        "dtype": "float32",
        "dimension": 3,
        "num_chunks": 3,
    }
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def _engine(directory, client, reranker="medcpt", candidates=3, top_k=2, scorer=None, min_score=0.0):
    engine = RAGEngine(
        RAGConfig(
            artifact_dir=directory,
            device="cpu",
            top_k=top_k,
            min_score=min_score,
            reranker=reranker,
            rerank_candidates=candidates,
        ),
        client=client,
        reranker=scorer,
    )
    engine.load_resources(embedder=FixedEmbedder([0.68, 0.2, 0.1]))
    return engine


def _identity(**overrides):
    identity = {
        "model": "fake-model",
        "prompt_id": "exp10",
        "top_k": 10,
        "min_score": 0.68,
        "artifact_manifest_hash": "abc",
        "reranker": "none",
        "start": eval_e2e.DEFAULT_START,
        "end": eval_e2e.DEFAULT_END,
        "artifacts": str(eval_e2e.DEFAULT_ARTIFACT.resolve()),
    }
    identity.update(overrides)
    return identity


def _without_timings(payload):
    body = dict(payload)
    body.pop("latency_seconds", None)
    body.pop("generation_seconds", None)
    return body


def test_rerank_indices_puts_higher_scores_first_and_keeps_ties():
    assert rerank_indices([1.0, 0.0, 3.0]) == [2, 0, 1]
    assert rerank_indices([0.1, 0.5, 0.5, 0.2]) == [1, 2, 3, 0]


def test_importing_rerank_does_not_import_torch():
    env = os.environ.copy()
    src = str(ROOT / "src")
    env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
    completed = subprocess.run(
        [sys.executable, "-c", "import rag.rerank, sys; raise SystemExit('torch' in sys.modules)"],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    assert completed.returncode == 0, completed.stderr


def test_medcpt_keeps_dense_scores_duplicate_pubids_and_the_pre_rerank_gate(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("RAG_MIN_SCORE", raising=False)
    _write_artifact(tmp_path)
    scorer = FakeReranker([0.0, 0.0, 4.0])
    client = ScriptedClient()
    engine = _engine(tmp_path, client, scorer=scorer, min_score=0.68)
    assert scorer.loads == 0

    result = engine.answer(QUESTION)

    assert scorer.loads == 1
    assert scorer.calls[0]["texts"] == ["alpha", "beta", "gamma"]
    assert [item["pubid"] for item in result["evidence"]] == [111, 111]
    assert [item["text"] for item in result["evidence"]] == ["gamma", "alpha"]
    assert [item["rank"] for item in result["evidence"]] == [1, 2]
    assert result["evidence"][0]["score"] == pytest.approx(0.1)
    assert result["evidence"][1]["score"] == pytest.approx(0.68)
    assert result["top1_score"] == pytest.approx(0.68)
    assert result["rerank"]["dense_ranks"] == [3, 1]
    assert result["rerank"]["ranks"] == [1, 2]
    assert result["rerank"]["ms"] == pytest.approx(12.5)
    assert "[1] (pubid 111) gamma" in client.prompts[0]
    assert "[2] (pubid 111) alpha" in client.prompts[0]
    assert "beta" not in client.prompts[0]
    row = eval_e2e.result_row(
        {"index": 1, "pubid": 1, "question": QUESTION, "gold": "yes"},
        result,
    )
    assert row["top1_score"] == pytest.approx(0.68)
    assert row["dense_ranks"] == [3, 1]
    assert row["rerank_ranks"] == [1, 2]
    assert row["rerank_ms"] == pytest.approx(12.5)


def test_out_of_scope_uses_dense_top1_and_does_not_load_the_reranker(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    _write_artifact(tmp_path)
    scorer = FakeReranker([5.0, 0.0, 0.0])
    client = ScriptedClient()
    engine = RAGEngine(
        RAGConfig(
            artifact_dir=tmp_path,
            device="cpu",
            top_k=2,
            min_score=0.5,
            reranker="medcpt",
            rerank_candidates=3,
        ),
        client=client,
        reranker=scorer,
    )
    engine.load_resources(embedder=FixedEmbedder([0.4, 0.3, 0.2]))

    result = engine.answer(QUESTION)

    assert result["label"] == "out_of_scope"
    assert result["top1_score"] == pytest.approx(0.4)
    assert [item["text"] for item in result["evidence"]] == ["alpha", "beta"]
    assert "rerank" not in result
    assert scorer.loads == 0
    assert scorer.calls == []
    assert client.prompts == []


def test_none_matches_the_default_engine_and_does_not_call_a_reranker(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("RAG_MIN_SCORE", raising=False)
    _write_artifact(tmp_path)

    def answer_with(reranker_name, scorer):
        client = ScriptedClient("Answer: yes\nSources: 1")
        kwargs = {"reranker": scorer} if scorer is not None else {}
        config_kwargs = {}
        if reranker_name is not None:
            config_kwargs["reranker"] = reranker_name
        engine = RAGEngine(
            RAGConfig(artifact_dir=tmp_path, device="cpu", top_k=2, min_score=0.0, **config_kwargs),
            client=client,
            **kwargs,
        )
        engine.load_resources(embedder=FixedEmbedder([0.2, 0.9, 0.4]))
        payload = engine.answer(QUESTION)
        return _without_timings(payload), client.prompts

    default_payload, default_prompts = answer_with(None, None)
    none_payload, none_prompts = answer_with("none", BoomReranker())

    assert default_payload == none_payload
    assert default_prompts == none_prompts
    assert "rerank" not in default_payload
    assert "top1_score" not in default_payload
    assert [item["text"] for item in default_payload["evidence"]] == ["beta", "gamma"]
    assert default_payload["evidence"][0]["score"] == pytest.approx(0.9)
    plain = eval_e2e.result_row(
        {"index": 1, "pubid": 1, "question": QUESTION, "gold": "yes"},
        {**default_payload, "latency_seconds": 0.2, "generation_seconds": 0.1},
    )
    assert set(plain) == {
        "index",
        "pubid",
        "question",
        "gold",
        "pred",
        "raw_response",
        "top1_score",
        "sources",
        "latency",
        "generation_seconds",
    }


def test_config_rejects_a_short_candidate_list_and_load_checks_the_index(tmp_path):
    _write_artifact(tmp_path)
    with pytest.raises(ValueError, match="reranker"):
        RAGConfig(artifact_dir=tmp_path, device="cpu", reranker="bge")
    with pytest.raises(ValueError, match="rerank_candidates"):
        RAGConfig(artifact_dir=tmp_path, device="cpu", reranker="medcpt", top_k=10, rerank_candidates=9)
    boom = BoomReranker()
    engine = RAGEngine(
        RAGConfig(artifact_dir=tmp_path, device="cpu", top_k=2, reranker="medcpt", rerank_candidates=50),
        reranker=boom,
    )
    with pytest.raises(RuntimeError, match="rerank_candidates 50"):
        engine.load_resources(embedder=FixedEmbedder([1.0, 0.0, 0.0]))


def test_cli_defaults_and_output_directory_names(tmp_path):
    args = eval_e2e.parse_args([])
    assert args.reranker == "none"
    assert args.rerank_candidates == 50
    assert args.start == 200
    assert args.end == 700
    assert args.artifacts is None
    assert eval_e2e.resolve_artifact(args) == eval_e2e.DEFAULT_ARTIFACT
    assert (
        eval_e2e.resolve_out_dir(eval_e2e.DEFAULT_ARTIFACT, "none", eval_e2e.DEFAULT_OUT, explicit=False)
        == eval_e2e.DEFAULT_OUT
    )
    n50 = tmp_path / "pubmedqa-bge-small-distractor-50000"
    medcpt_out = eval_e2e.resolve_out_dir(n50, "medcpt", eval_e2e.DEFAULT_OUT, explicit=False)
    assert medcpt_out == eval_e2e.ROOT / "results" / "e2e-heldout-exp10-k10-medcpt-N50000"
    none_out = eval_e2e.resolve_out_dir(n50, "none", eval_e2e.DEFAULT_OUT, explicit=False)
    assert none_out == eval_e2e.ROOT / "results" / "e2e-heldout-exp10-k10-N50000"
    custom = tmp_path / "custom-out"
    assert eval_e2e.resolve_out_dir(n50, "medcpt", custom, explicit=True) == custom
    short = eval_e2e.parse_args(["--reranker", "medcpt", "--rerank-candidates", "9"])
    with pytest.raises(ValueError, match="rerank-candidates"):
        eval_e2e.check_args(short)


def test_main_picks_the_named_directory_without_calling_the_model(monkeypatch, tmp_path):
    seen = {}

    def fake_evaluate(artifact, out, **kwargs):
        seen["artifact"] = Path(artifact)
        seen["out"] = Path(out)
        seen.update(kwargs)
        return {"stopped": False}

    monkeypatch.setattr(eval_e2e, "evaluate", fake_evaluate)
    n50 = tmp_path / "pubmedqa-bge-small-distractor-50000"
    assert eval_e2e.main(["--artifacts", str(n50), "--reranker", "medcpt", "--start", "0", "--end", "5"]) == 0
    assert seen["artifact"] == n50
    assert seen["out"] == eval_e2e.ROOT / "results" / "e2e-heldout-exp10-k10-medcpt-N50000"
    assert seen["reranker"] == "medcpt"
    assert seen["start"] == 0
    assert seen["end"] == 5

    seen.clear()
    assert eval_e2e.main(["--limit", "1"]) == 0
    assert seen["out"] == eval_e2e.DEFAULT_OUT
    assert seen["artifact"] == eval_e2e.DEFAULT_ARTIFACT
    assert seen["reranker"] == "none"
    assert seen["start"] == 200
    assert seen["end"] == 700

    seen.clear()
    custom = tmp_path / "kept"
    assert eval_e2e.main(["--reranker", "medcpt", "--artifacts", str(n50), "--out-dir", str(custom)]) == 0
    assert seen["out"] == custom


def test_summary_records_artifacts_and_slice_only_when_they_differ(tmp_path):
    base_keys = {
        "model",
        "prompt_id",
        "top_k",
        "min_score",
        "artifact_manifest_hash",
        "artifact_manifest_hash_algorithm",
    }
    default_summary = eval_e2e.build_summary([], _identity())
    assert set(default_summary["config"]) == base_keys
    assert default_summary["config"]["artifact_manifest_hash"] == "abc"

    shifted = eval_e2e.build_summary([], _identity(start=0, end=5))
    assert shifted["config"]["start"] == 0
    assert shifted["config"]["end"] == 5
    assert "artifacts" not in shifted["config"]
    assert "reranker" not in shifted["config"]

    other = tmp_path / "pubmedqa-bge-small-distractor-50000"
    recorded = eval_e2e.build_summary([], _identity(artifacts=str(other)))
    assert recorded["config"]["artifacts"] == str(other.resolve())
    assert "start" not in recorded["config"]

    medcpt = eval_e2e.build_summary(
        [],
        _identity(
            reranker="medcpt",
            reranker_revision=MEDCPT_REVISION,
            reranker_dtype="float32",
            rerank_candidates=50,
            rerank_batch_size=8,
            rerank_device="cpu",
        ),
    )
    assert medcpt["config"]["reranker"] == "medcpt"
    assert medcpt["config"]["reranker_revision"] == MEDCPT_REVISION
    assert medcpt["config"]["reranker_dtype"] == "float32"
    assert medcpt["config"]["rerank_candidates"] == 50
    assert medcpt["config"]["rerank_batch_size"] == 8
    assert medcpt["config"]["rerank_device"] == "cpu"
    assert "start" not in medcpt["config"]
    assert "artifacts" not in medcpt["config"]


def test_existing_output_with_a_different_config_is_refused(tmp_path):
    identity = _identity()
    empty = tmp_path / "empty"
    eval_e2e.guard_output_dir(empty, identity)

    out = tmp_path / "run"
    out.mkdir()
    summary = eval_e2e.build_summary([], identity)
    (out / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    eval_e2e.guard_output_dir(out, identity)

    shifted = _identity(start=0, end=5)
    with pytest.raises(eval_e2e.OutputConfigError, match="different config"):
        eval_e2e.guard_output_dir(out, shifted)

    medcpt = _identity(
        reranker="medcpt",
        reranker_revision=MEDCPT_REVISION,
        reranker_dtype="float32",
        rerank_candidates=50,
        rerank_batch_size=8,
        rerank_device="cuda",
        artifacts=str((tmp_path / "pubmedqa-bge-small-distractor-50000").resolve()),
    )
    with pytest.raises(eval_e2e.OutputConfigError, match="different config"):
        eval_e2e.guard_output_dir(out, medcpt)

    medcpt_dir = tmp_path / "medcpt"
    medcpt_dir.mkdir()
    (medcpt_dir / "summary.json").write_text(
        json.dumps(eval_e2e.build_summary([], medcpt)),
        encoding="utf-8",
    )
    eval_e2e.guard_output_dir(medcpt_dir, medcpt)
    changed = dict(medcpt)
    changed["reranker_revision"] = "other"
    with pytest.raises(eval_e2e.OutputConfigError, match="different config"):
        eval_e2e.guard_output_dir(medcpt_dir, changed)

    missing = tmp_path / "rows-only"
    missing.mkdir()
    (missing / "per_question.jsonl").write_text("{}\n", encoding="utf-8")
    with pytest.raises(eval_e2e.OutputConfigError, match="no summary.json"):
        eval_e2e.guard_output_dir(missing, identity)


def test_evaluate_refuses_a_different_config_before_gemini(tmp_path, monkeypatch):
    artifact = tmp_path / "artifact"
    artifact.mkdir()
    (artifact / "manifest.json").write_bytes(b"{}\n")
    out = tmp_path / "out"
    out.mkdir()
    (out / "summary.json").write_text(
        json.dumps({"config": {"model": "other", "artifact_manifest_hash": "0" * 64}}),
        encoding="utf-8",
    )

    def forbidden():
        raise AssertionError("gemini key was requested")

    monkeypatch.setattr(eval_e2e, "_ensure_api_key", forbidden)
    with pytest.raises(eval_e2e.OutputConfigError, match="different config"):
        eval_e2e.evaluate(artifact, out, start=200, end=700, limit=1)


def test_fake_answer_writes_rerank_fields_and_a_nondefault_slice(tmp_path):
    class AnswerEngine:
        def answer(self, question):
            return {
                "label": "yes",
                "evidence": [{"rank": 1, "chunk_id": 0, "pubid": 111, "text": "alpha", "score": 0.2}],
                "latency_seconds": 0.3,
                "generation_seconds": 0.1,
                "sources": [1],
                "prompt_id": "exp10",
                "top1_score": 0.91,
                "raw_response": "Answer: yes",
                "rerank": {"ms": 4.0, "dense_ranks": [4, 1], "ranks": [1, 2]},
            }

    identity = _identity(start=0, end=2, reranker="medcpt", reranker_revision=MEDCPT_REVISION, reranker_dtype="float32", rerank_candidates=50, rerank_batch_size=8, rerank_device="cpu")
    eval_e2e.run_questions(
        [{"index": 0, "pubid": 10, "question": "q", "gold": "yes"}],
        AnswerEngine(),
        tmp_path,
        limit=None,
        config=identity,
    )
    stored = json.loads((tmp_path / "per_question.jsonl").read_text(encoding="utf-8"))
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert stored["top1_score"] == pytest.approx(0.91)
    assert stored["dense_ranks"] == [4, 1]
    assert stored["rerank_ranks"] == [1, 2]
    assert stored["rerank_ms"] == pytest.approx(4.0)
    assert stored["raw_response"] == "Answer: yes"
    assert summary["config"]["start"] == 0
    assert summary["config"]["end"] == 2
    assert summary["config"]["reranker"] == "medcpt"
    assert "artifacts" not in summary["config"]


def _pubid(value):
    if isinstance(value, bool):
        raise AssertionError(value)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return value


def _gold_rank(pubids, gold):
    for index, pubid in enumerate(pubids, start=1):
        if pubid == gold:
            return index
    return None


def _within_fp32_tolerance(got, expected, gold, h1_rank):
    """Exact top-10, or the approved fp16-versus-fp32 slack."""
    if got == expected:
        return True
    if not got or not expected or got[0] != expected[0]:
        return False
    if len(got) != len(expected):
        return False
    diffs = sum(left != right for left, right in zip(got, expected))
    if diffs > 2:
        return False
    got_rank = _gold_rank(got, gold)
    h1_inside = isinstance(h1_rank, int) and not isinstance(h1_rank, bool) and h1_rank <= 10
    got_inside = got_rank is not None and got_rank <= 10
    if h1_inside != got_inside:
        return False
    if h1_inside and got_rank != h1_rank:
        return False
    return True


@pytest.mark.skipif(os.environ.get("RUN_SLOW_RERANK") != "1", reason="set RUN_SLOW_RERANK=1")
def test_medcpt_fp32_top10_matches_h1_on_five_n50000_questions():
    artifact = ROOT / "artifacts" / "pubmedqa-bge-small-distractor-50000"
    h1_path = ROOT / "results" / "rerank-H1-N50000" / "per_question.jsonl"
    if not (artifact / "index.faiss").is_file() or not h1_path.is_file():
        pytest.skip("N=50000 artifact or H1 jsonl is missing")
    import torch

    rows = []
    with h1_path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if int(row["question_index"]) <= 4:
                rows.append(row)
            if len(rows) == 5:
                break
    rows.sort(key=lambda row: int(row["question_index"]))
    assert [int(row["question_index"]) for row in rows] == [0, 1, 2, 3, 4]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    engine = RAGEngine(
        RAGConfig(
            artifact_dir=artifact,
            device=device,
            top_k=10,
            min_score=0.0,
            reranker="medcpt",
            rerank_candidates=50,
        )
    )
    engine.load_resources()
    mismatches = []
    for row in rows:
        evidence = engine.retrieve(row["question"])
        got = [_pubid(item.pubid) for item in evidence]
        expected = [_pubid(pubid) for pubid in row["medcpt"]["retrieved_pubids"]]
        gold = _pubid(row["pubid"])
        h1_rank = row["medcpt"]["first_hit_rank"]
        if not _within_fp32_tolerance(got, expected, gold, h1_rank):
            mismatches.append(
                {
                    "question_index": row["question_index"],
                    "gold": gold,
                    "h1_rank": h1_rank,
                    "fp32_rank": _gold_rank(got, gold),
                    "h1": expected,
                    "fp32": got,
                }
            )
    assert mismatches == []


def test_rerank_records_top1_logit_without_changing_dense_scores(tmp_path, monkeypatch):
    from rag.gemini import GenerationResult

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("RAG_MIN_SCORE", raising=False)
    _write_artifact(tmp_path)

    class AttemptClient:
        def generate(self, prompt, model):
            return GenerationResult(
                text="Answer: yes\nSources: 1",
                rate_limit_wait_seconds=0.0,
                generation_seconds=0.1,
                attempts=3,
            )

    engine = _engine(tmp_path, AttemptClient(), scorer=FakeReranker([0.0, 0.0, 4.0]), min_score=0.68)
    result = engine.answer(QUESTION)

    assert result["rerank"]["top1_logit"] == pytest.approx(4.0)
    assert result["evidence"][0]["score"] == pytest.approx(0.1)
    assert result["evidence"][1]["score"] == pytest.approx(0.68)
    assert result["top1_score"] == pytest.approx(0.68)
    assert result["generation_attempts"] == 3

    blocked = _engine(
        tmp_path,
        ScriptedClient(),
        scorer=FakeReranker([5.0, 0.0, 0.0]),
        min_score=0.9,
    )
    missed = blocked.answer(QUESTION)
    assert missed["label"] == "out_of_scope"
    assert missed["generation_attempts"] == 0
    assert missed["sources"] == []
