"""Live engine tests. NCBI is mocked and Gemini is a scripted client."""

import logging

import httpx
import pytest

from rag.engine import RAGConfig, RAGEngine, Evidence
from rag.gemini import shared_llm_cap
from rag.pubmed_live import EutilsRateLimiter, LivePubMedRetriever
from rag.rerank import MAX_LENGTH, MedCPTReranker, rerank_indices

EMAIL = "tester@example.com"


class ScriptedClient:
    def __init__(self, raw="Answer: yes\nSources: 1"):
        self.raw = raw
        self.prompts = []

    def generate(self, prompt, model):
        self.prompts.append(prompt)
        return self.raw


class FakeReranker:
    def __init__(self, scores, truncated=0):
        self.scores = [float(score) for score in scores]
        self.truncated = truncated
        self.loads = 0
        self.calls = []
        self.revision = "fake-revision"
        self.dtype = "float32"
        self.batch_size = 8
        self.device_name = "cpu"

    def load(self):
        self.loads += 1

    def count_truncated(self, query, texts):
        return self.truncated

    def rerank(self, query, texts):
        self.calls.append({"query": query, "texts": list(texts)})
        if len(self.scores) != len(texts):
            raise AssertionError(f"{len(self.scores)} scores for {len(texts)} texts")
        return {"order": rerank_indices(self.scores), "scores": list(self.scores), "ms": 9.0}


def _article(pmid: str, title: str, abstract: str) -> str:
    return (
        "<PubmedArticle><MedlineCitation>"
        f"<PMID>{pmid}</PMID><Article>"
        "<Journal><Title>Heart</Title><JournalIssue><PubDate><Year>2020</Year></PubDate></JournalIssue></Journal>"
        f"<ArticleTitle>{title}</ArticleTitle>"
        f"<Abstract><AbstractText Label=\"RESULTS\">{abstract}</AbstractText></Abstract>"
        "</Article></MedlineCitation></PubmedArticle>"
    )


def _live(tmp_path, handler) -> LivePubMedRetriever:
    return LivePubMedRetriever(
        cache_dir=tmp_path,
        transport=httpx.MockTransport(handler),
        limiter=EutilsRateLimiter(1000, sleep=lambda _seconds: None),
        backoff_sleep=lambda _seconds: None,
    )


def _engine(tmp_path, retriever, client, **config):
    reranker = config.pop("reranker_impl", None)
    engine = RAGEngine(
        RAGConfig(artifact_dir=tmp_path / "missing-index", device="cpu", retriever="live", **config),
        client=client,
        reranker=reranker,
        retriever=retriever,
    )
    engine.load_resources()
    return engine


def test_faiss_answer_does_not_require_ncbi_email(tmp_path, monkeypatch):
    monkeypatch.delenv("NCBI_EMAIL", raising=False)
    monkeypatch.delenv("NCBI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    engine = RAGEngine(RAGConfig(artifact_dir=tmp_path, device="cpu"), client=ScriptedClient())
    monkeypatch.setattr(
        engine,
        "_dense_hits",
        lambda _question: [Evidence(rank=1, chunk_id=0, pubid=5, text="alpha passage", score=0.9)],
    )
    result = engine.answer("Is aspirin useful here?")
    assert result["label"] == "yes"
    assert "retrieval" not in result
    assert result["evidence"][0]["score"] == pytest.approx(0.9)
    assert "score_kind" not in result["evidence"][0]
    assert "url" not in result["evidence"][0]


def test_live_load_does_not_need_the_faiss_artifact_or_email(tmp_path, monkeypatch):
    monkeypatch.delenv("NCBI_EMAIL", raising=False)
    engine = RAGEngine(
        RAGConfig(
            artifact_dir=tmp_path / "missing",
            device="cpu",
            retriever="live",
            live_retmax=7,
            live_cache_dir=tmp_path / "cache",
        )
    )
    engine.load_resources()
    engine.load_resources()
    assert engine.loaded is True
    assert engine._index is None
    assert engine._live_retriever.retmax == 7


def test_live_medcpt_score_is_the_logit(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("NCBI_EMAIL", EMAIL)
    monkeypatch.delenv("NCBI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    xml = "<PubmedArticleSet>" + _article("10", "Aspirin", "Lower.") + _article("11", "Second", "Same.") + "</PubmedArticleSet>"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("esearch.fcgi"):
            return httpx.Response(200, json={"esearchresult": {"count": "4", "idlist": ["10", "11"]}})
        return httpx.Response(200, text=xml)

    client = ScriptedClient()
    scorer = FakeReranker([0.2, 3.5], truncated=1)
    engine = _engine(
        tmp_path,
        _live(tmp_path, handler),
        client,
        reranker="medcpt",
        reranker_impl=scorer,
        top_k=2,
    )
    with caplog.at_level("INFO", logger="rag.engine"):
        result = engine.answer("aspirin trial outcomes")
    engine._live_retriever.close()

    assert result["label"] == "yes"
    assert result["evidence"][0]["pubid"] == "11"
    assert result["evidence"][0]["score"] == pytest.approx(3.5)
    assert result["evidence"][0]["score_kind"] == "medcpt_logit"
    assert result["evidence"][0]["text"] == "Second. RESULTS: Same."
    assert result["evidence"][0]["year"] == "2020"
    assert result["evidence"][0]["journal"] == "Heart"
    assert result["evidence"][0]["url"] == "https://pubmed.ncbi.nlm.nih.gov/11/"
    assert result["evidence"][1]["score"] == pytest.approx(0.2)
    assert "top1_score" not in result
    assert result["retrieval"]["query"] == "aspirin AND trial AND outcomes"
    assert result["retrieval"]["query_mode"] == "keywords_and"
    assert result["retrieval"]["query_kind"] == "keywords_and"
    assert result["retrieval"]["truncated_at_512"] == 1
    assert result["rerank"]["truncated_at_512"] == 1
    assert "[1] (pubid 11) Second. RESULTS: Same." in client.prompts[0]
    assert "live MedCPT truncated 1 of 2 passages at 512 tokens" in caplog.text
    assert MAX_LENGTH == 512


def test_live_without_reranker_uses_pubmed_rank(tmp_path, monkeypatch):
    monkeypatch.setenv("NCBI_EMAIL", EMAIL)
    monkeypatch.delenv("NCBI_API_KEY", raising=False)
    xml = "<PubmedArticleSet>" + _article("10", "Aspirin", "Lower.") + "</PubmedArticleSet>"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("esearch.fcgi"):
            return httpx.Response(200, json={"esearchresult": {"count": "1", "idlist": ["10"]}})
        return httpx.Response(200, text=xml)

    client = ScriptedClient()
    engine = _engine(tmp_path, _live(tmp_path, handler), client, reranker="none")
    result = engine.answer("aspirin")
    engine._live_retriever.close()
    assert result["evidence"][0]["score"] == pytest.approx(1.0)
    assert result["evidence"][0]["score_kind"] == "pubmed_rank"
    assert "rerank" not in result
    assert result["retrieval"]["fallback_query"] == ""
    assert client.prompts


def test_live_with_no_abstracts_is_insufficient_evidence_and_skips_gemini(tmp_path, monkeypatch):
    monkeypatch.setenv("NCBI_EMAIL", EMAIL)
    monkeypatch.delenv("NCBI_API_KEY", raising=False)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("esearch.fcgi"):
            assert request.url.params["sort"] == "relevance"
            term = request.url.params["term"]
            if " OR " in term:
                return httpx.Response(200, json={"esearchresult": {"count": "0", "idlist": []}})
            return httpx.Response(200, json={"esearchresult": {"count": "0", "idlist": []}})
        raise AssertionError("efetch should not run")

    client = ScriptedClient()
    scorer = FakeReranker([])
    engine = _engine(
        tmp_path,
        _live(tmp_path, handler),
        client,
        reranker="medcpt",
        reranker_impl=scorer,
    )
    result = engine.answer("what is the capital of France")
    engine._live_retriever.close()
    assert result["label"] == "insufficient_evidence"
    assert result["sources"] == []
    assert result["evidence"] == []
    assert client.prompts == []
    assert scorer.calls == []
    assert result["retrieval"]["query_mode"] == "keywords_and"
    assert result["retrieval"]["query_kind"] == "keywords_and"
    assert result["retrieval"]["query"] == "capital AND france"
    assert result["retrieval"]["fallback_query"] == "capital OR france"
    assert "top1_score" not in result
    assert shared_llm_cap().count() == 0


def _abstract_handler():
    xml = "<PubmedArticleSet>" + _article("10", "Aspirin", "Infarction was lower.") + "</PubmedArticleSet>"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("esearch.fcgi"):
            return httpx.Response(200, json={"esearchresult": {"count": "4", "idlist": ["10"]}})
        return httpx.Response(200, text=xml)

    return handler


def test_negative_logit_is_insufficient_evidence_and_skips_gemini(tmp_path, monkeypatch):
    monkeypatch.setenv("NCBI_EMAIL", EMAIL)
    monkeypatch.delenv("NCBI_API_KEY", raising=False)
    client = ScriptedClient()
    scorer = FakeReranker([-0.4])
    engine = _engine(
        tmp_path,
        _live(tmp_path, _abstract_handler()),
        client,
        reranker="medcpt",
        reranker_impl=scorer,
    )
    result = engine.answer("Does aspirin reduce infarction in adults?")
    engine._live_retriever.close()
    assert result["label"] == "insufficient_evidence"
    assert result["sources"] == []
    assert result["prompt_id"] == "live_v2"
    assert result["evidence"][0]["score"] == pytest.approx(-0.4)
    assert client.prompts == []


def test_zero_logit_still_calls_gemini(tmp_path, monkeypatch):
    monkeypatch.setenv("NCBI_EMAIL", EMAIL)
    monkeypatch.delenv("NCBI_API_KEY", raising=False)
    client = ScriptedClient()
    engine = _engine(
        tmp_path,
        _live(tmp_path, _abstract_handler()),
        client,
        reranker="medcpt",
        reranker_impl=FakeReranker([0.0]),
    )
    result = engine.answer("Does aspirin reduce infarction in adults?")
    engine._live_retriever.close()
    assert len(client.prompts) == 1
    assert "out_of_scope" in client.prompts[0]
    assert "insufficient_evidence" in client.prompts[0]
    assert result["prompt_id"] == "live_v2"
    assert result["label"] == "yes"


def test_model_out_of_scope_cites_no_pmids(tmp_path, monkeypatch):
    monkeypatch.setenv("NCBI_EMAIL", EMAIL)
    monkeypatch.delenv("NCBI_API_KEY", raising=False)
    client = ScriptedClient("Conclusion: Not clinical.\nAnswer: out_of_scope\nSources: 1")
    engine = _engine(
        tmp_path,
        _live(tmp_path, _abstract_handler()),
        client,
        reranker="medcpt",
        reranker_impl=FakeReranker([2.0]),
    )
    result = engine.answer("Does aspirin reduce infarction in adults?")
    engine._live_retriever.close()
    assert result["label"] == "out_of_scope"
    assert result["sources"] == []
    assert len(client.prompts) == 1


def test_model_insufficient_evidence_cites_no_pmids(tmp_path, monkeypatch):
    monkeypatch.setenv("NCBI_EMAIL", EMAIL)
    monkeypatch.delenv("NCBI_API_KEY", raising=False)
    client = ScriptedClient(
        "Conclusion: The passages miss the comparison.\n"
        "Answer: insufficient_evidence\n"
        "Sources: 1"
    )
    engine = _engine(
        tmp_path,
        _live(tmp_path, _abstract_handler()),
        client,
        reranker="medcpt",
        reranker_impl=FakeReranker([2.0]),
    )
    result = engine.answer("Does aspirin reduce infarction in adults?")
    engine._live_retriever.close()
    assert result["label"] == "insufficient_evidence"
    assert result["sources"] == []


def test_rank_scores_leave_the_logit_floor_off(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("NCBI_EMAIL", EMAIL)
    monkeypatch.delenv("NCBI_API_KEY", raising=False)
    client = ScriptedClient()
    engine = _engine(tmp_path, _live(tmp_path, _abstract_handler()), client, reranker="none")
    with caplog.at_level(logging.WARNING, logger="rag.engine"):
        result = engine.answer("Does aspirin reduce infarction in adults?")
    engine._live_retriever.close()
    assert "live score floor is off" in caplog.text
    assert result["label"] == "yes"
    assert client.prompts


def test_warmup_scores_one_pair_only_for_medcpt():
    idle = RAGEngine(RAGConfig(artifact_dir=".", device="cpu", retriever="faiss"))
    scorer = FakeReranker([0.0])
    idle._injected_reranker = scorer
    idle.warmup_reranker()
    assert scorer.loads == 0

    active = RAGEngine(
        RAGConfig(artifact_dir=".", device="cpu", retriever="faiss", reranker="medcpt"),
        reranker=scorer,
    )
    active.warmup_reranker()
    assert scorer.loads == 1
    assert scorer.calls[0]["texts"] == ["warmup"]


def test_count_truncated_does_not_download_the_model():
    reranker = MedCPTReranker("cpu")
    reranker._model = object()

    class Tokenizer:
        def __call__(self, queries, texts, **kwargs):
            assert kwargs["truncation"] is False
            return {"input_ids": [[1] * 10, [1] * (MAX_LENGTH + 1)]}

    reranker._tokenizer = Tokenizer()
    assert reranker.count_truncated("question", ["short", "long"]) == 1
