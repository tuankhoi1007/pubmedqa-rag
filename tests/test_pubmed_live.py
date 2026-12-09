"""Live PubMed client tests. HTTP is mocked. They do not call NCBI."""

import threading

import httpx
import pytest

from rag.pubmed_live import (
    TOOL_NAME,
    Article,
    EutilsRateLimiter,
    LivePubMedRetriever,
    PubmedCache,
    PubmedLiveError,
    keywords_and_query,
    or_fallback_query,
    parse_pubmed_xml,
    passage_text,
    pubmed_url,
    requests_per_second_from_environment,
)

EMAIL = "tester@example.com"
SECRET_KEY = "super-secret-ncbi"


def _xml(*articles: str) -> str:
    return "<PubmedArticleSet>" + "".join(articles) + "</PubmedArticleSet>"


def _article_xml(pmid: str, title: str, abstract: str, year: str = "2020", journal: str = "Heart") -> str:
    abstract_xml = ""
    if abstract:
        abstract_xml = f"<Abstract><AbstractText Label=\"RESULTS\">{abstract}</AbstractText></Abstract>"
    return (
        "<PubmedArticle><MedlineCitation>"
        f"<PMID>{pmid}</PMID><Article>"
        f"<Journal><Title>{journal}</Title><JournalIssue><PubDate><Year>{year}</Year></PubDate></JournalIssue></Journal>"
        f"<ArticleTitle>{title}</ArticleTitle>"
        f"{abstract_xml}"
        "</Article></MedlineCitation></PubmedArticle>"
    )


def _esearch(count: int, pmids: list[str]) -> dict:
    return {"esearchresult": {"count": str(count), "idlist": pmids}}


class Transport:
    def __init__(self, handler):
        self.handler = handler
        self.requests: list[httpx.Request] = []
        self.transport = httpx.MockTransport(self)

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.handler(request)


def _retriever(tmp_path, handler, **kwargs) -> LivePubMedRetriever:
    transport = Transport(handler)
    return LivePubMedRetriever(
        cache_dir=tmp_path,
        transport=transport.transport,
        limiter=EutilsRateLimiter(1000, sleep=lambda _seconds: None),
        backoff_sleep=lambda _seconds: None,
        **kwargs,
    ), transport


def test_keywords_and_drops_question_words_and_generic_clinical_words():
    assert (
        keywords_and_query("Does aspirin reduce the risk of myocardial infarction?")
        == "aspirin AND myocardial AND infarction"
    )
    assert (
        keywords_and_query(
            "In adults who have had an ischemic stroke, does starting a statin "
            "compared with no statin reduce the risk of another stroke?"
        )
        == "adults AND ischemic AND stroke AND statin"
    )


def test_or_fallback_uses_the_same_keywords():
    query = or_fallback_query("Does aspirin reduce infarction in adults?")
    assert query == "aspirin OR infarction OR adults"


def test_or_fallback_skips_a_query_that_would_not_change():
    assert or_fallback_query("aspirin") is None
    assert or_fallback_query("the of a") is None
    assert keywords_and_query("what is the") == ""


def test_passage_text_is_title_dot_abstract():
    assert passage_text("Statins.", "The rate was unchanged.") == "Statins. The rate was unchanged."
    assert passage_text("Statins", "The rate was unchanged.") == "Statins. The rate was unchanged."


def test_parse_xml_drops_a_missing_abstract_and_keeps_metadata():
    articles = parse_pubmed_xml(
        _xml(
            _article_xml("111", "Statins and surgery", "Atrial fibrillation was unchanged."),
            _article_xml("222", "No abstract here", ""),
        )
    )
    assert [article.pmid for article in articles] == ["111", "222"]
    assert articles[0].text == "Statins and surgery. RESULTS: Atrial fibrillation was unchanged."
    assert articles[0].year == "2020"
    assert articles[0].journal == "Heart"
    assert articles[0].url == "https://pubmed.ncbi.nlm.nih.gov/111/"
    assert articles[1].abstract == ""
    assert pubmed_url("111").endswith("/111/")


def test_short_esearch_retries_once_with_or_and_records_the_query(tmp_path, monkeypatch):
    monkeypatch.setenv("NCBI_EMAIL", EMAIL)
    monkeypatch.delenv("NCBI_API_KEY", raising=False)
    xml = _xml(
        _article_xml("10", "Aspirin", "Infarction was lower."),
        _article_xml("11", "Second", "Also lower."),
        _article_xml("12", "Third", "Unchanged."),
        _article_xml("13", "Empty", ""),
    )

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["tool"] == TOOL_NAME
        assert request.url.params["email"] == EMAIL
        assert "api_key" not in request.url.params
        if request.url.path.endswith("esearch.fcgi"):
            assert request.url.params["sort"] == "relevance"
            assert request.url.params["db"] == "pubmed"
            term = request.url.params["term"]
            if " OR " in term:
                return httpx.Response(200, json=_esearch(4, ["10", "11", "12", "13"]))
            return httpx.Response(200, json=_esearch(1, ["10"]))
        assert request.url.params["retmode"] == "xml"
        return httpx.Response(200, text=xml)

    retriever, transport = _retriever(tmp_path, handler)
    try:
        result = retriever.retrieve("Does aspirin reduce infarction in adults?")
    finally:
        retriever.close()

    assert result.query_mode == "fallback_or"
    assert result.query_kind == "fallback_or"
    assert result.query == "aspirin OR infarction OR adults"
    assert result.fallback_query == result.query
    assert result.esearch_count == 4
    assert [article.pmid for article in result.articles] == ["10", "11", "12"]
    assert result.dropped_no_abstract == 1
    assert result.meta()["query"] == result.query
    esearch_calls = [item for item in transport.requests if item.url.path.endswith("esearch.fcgi")]
    assert len(esearch_calls) == 2
    assert esearch_calls[0].url.params["term"] == "aspirin AND infarction AND adults"
    assert esearch_calls[1].url.params["term"] == "aspirin OR infarction OR adults"
    assert len([item for item in transport.requests if item.url.path.endswith("efetch.fcgi")]) == 1


def test_stopwords_only_do_not_call_ncbi(tmp_path, monkeypatch):
    monkeypatch.setenv("NCBI_EMAIL", EMAIL)
    monkeypatch.delenv("NCBI_API_KEY", raising=False)

    def handler(_request: httpx.Request) -> httpx.Response:
        raise AssertionError("NCBI should not be called")

    retriever, transport = _retriever(tmp_path, handler)
    try:
        result = retriever.retrieve("what is the")
    finally:
        retriever.close()

    assert result.query_mode == "keywords_and"
    assert result.query == ""
    assert result.articles == ()
    assert result.esearch_count == 0
    assert transport.requests == []


def test_three_or_more_hits_do_not_send_the_or_query(tmp_path, monkeypatch):
    monkeypatch.setenv("NCBI_EMAIL", EMAIL)
    monkeypatch.delenv("NCBI_API_KEY", raising=False)
    xml = _xml(*(_article_xml(str(pmid), f"Title {pmid}", "Abstract text.") for pmid in (1, 2, 3)))

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("esearch.fcgi"):
            assert " OR " not in request.url.params["term"]
            return httpx.Response(200, json=_esearch(3, ["1", "2", "3"]))
        return httpx.Response(200, text=xml)

    retriever, transport = _retriever(tmp_path, handler)
    try:
        result = retriever.retrieve("Does aspirin reduce infarction in adults?")
    finally:
        retriever.close()

    assert result.query_mode == "keywords_and"
    assert result.query_kind == "keywords_and"
    assert result.fallback_query == ""
    assert result.query == "aspirin AND infarction AND adults"
    assert len([item for item in transport.requests if item.url.path.endswith("esearch.fcgi")]) == 1


def test_cache_answers_the_second_call_without_http(tmp_path, monkeypatch):
    monkeypatch.setenv("NCBI_EMAIL", EMAIL)
    monkeypatch.delenv("NCBI_API_KEY", raising=False)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("esearch.fcgi"):
            return httpx.Response(200, json=_esearch(1, ["10"]))
        return httpx.Response(200, text=_xml(_article_xml("10", "Aspirin", "Lower.")))

    retriever, transport = _retriever(tmp_path, handler)
    try:
        first = retriever.retrieve("aspirin")
        second = retriever.retrieve("aspirin")
    finally:
        retriever.close()

    assert [article.pmid for article in first.articles] == ["10"]
    assert [article.pmid for article in second.articles] == ["10"]
    assert len(transport.requests) == 2


def test_missing_email_raises_before_any_request(tmp_path, monkeypatch):
    monkeypatch.delenv("NCBI_EMAIL", raising=False)
    monkeypatch.delenv("NCBI_API_KEY", raising=False)
    called = {"count": 0}

    def handler(_request: httpx.Request) -> httpx.Response:
        called["count"] += 1
        return httpx.Response(500)

    retriever, _transport = _retriever(tmp_path, handler)
    try:
        with pytest.raises(PubmedLiveError, match="^NCBI_EMAIL is not set$"):
            retriever.retrieve("aspirin")
    finally:
        retriever.close()
    assert called["count"] == 0


def test_retry_backoff_hides_the_api_key(tmp_path, monkeypatch):
    monkeypatch.setenv("NCBI_EMAIL", EMAIL)
    monkeypatch.setenv("NCBI_API_KEY", SECRET_KEY)
    statuses = iter((503, 200))

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["api_key"] == SECRET_KEY
        if request.url.path.endswith("esearch.fcgi"):
            status = next(statuses)
            if status != 200:
                return httpx.Response(status)
            return httpx.Response(200, json=_esearch(1, ["10"]))
        return httpx.Response(200, text=_xml(_article_xml("10", "Aspirin", "Lower.")))

    retriever, transport = _retriever(tmp_path, handler)
    try:
        result = retriever.retrieve("aspirin")
    finally:
        retriever.close()

    assert result.articles[0].pmid == "10"
    assert len(transport.requests) == 3
    monkeypatch.setenv("NCBI_API_KEY", SECRET_KEY)

    def failing(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(400)

    failing_retriever, _transport = _retriever(tmp_path / "fail", failing)
    try:
        with pytest.raises(PubmedLiveError, match="status 400") as raised:
            failing_retriever.retrieve("warfarin")
    finally:
        failing_retriever.close()
    assert SECRET_KEY not in str(raised.value)


def test_requests_per_second_follows_the_key():
    assert requests_per_second_from_environment({}) == 3
    assert requests_per_second_from_environment({"NCBI_API_KEY": "abc"}) == 10


def test_rate_limiter_spaces_calls_from_several_threads():
    clock = {"now": 0.0}

    def monotonic() -> float:
        return clock["now"]

    def sleep(seconds: float) -> None:
        clock["now"] += seconds

    limiter = EutilsRateLimiter(3, monotonic=monotonic, sleep=sleep)
    barrier = threading.Barrier(4)
    errors: list[BaseException] = []

    def run() -> None:
        try:
            barrier.wait()
            limiter.wait()
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=run) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    assert clock["now"] == pytest.approx(1.0)


def test_cache_writes_from_several_threads(tmp_path):
    cache = PubmedCache(tmp_path / "eutils.sqlite")
    errors: list[BaseException] = []

    def write(number: int) -> None:
        try:
            cache.put_article(
                Article(pmid=str(number), title=f"T{number}", abstract="A", year="2021", journal="J")
            )
            loaded = cache.get_article(str(number))
            if loaded is None or loaded.title != f"T{number}":
                raise AssertionError(loaded)
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=write, args=(number,)) for number in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    assert [cache.get_article(str(number)).title for number in range(8)] == [f"T{number}" for number in range(8)]


def test_retmax_above_50_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="retmax"):
        LivePubMedRetriever(retmax=51, cache_dir=tmp_path)


def test_esearch_json_round_trip_uses_the_count_not_only_the_page(tmp_path, monkeypatch):
    monkeypatch.setenv("NCBI_EMAIL", EMAIL)
    monkeypatch.delenv("NCBI_API_KEY", raising=False)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("esearch.fcgi"):
            assert request.url.params["retmax"] == "20"
            return httpx.Response(200, json=_esearch(80, ["5"]))
        return httpx.Response(200, text=_xml(_article_xml("5", "Kept", "Text.")))

    retriever, transport = _retriever(tmp_path, handler, retmax=20)
    try:
        result = retriever.retrieve("aspirin trial outcome")
    finally:
        retriever.close()

    assert result.query_mode == "keywords_and"
    assert result.query == "aspirin AND trial AND outcome"
    assert result.esearch_count == 80
    assert transport.requests[0].url.params["retmax"] == "20"


def test_fetch_articles_reads_cached_titles_without_http(tmp_path):
    cache = PubmedCache(tmp_path / "eutils.sqlite")
    cache.put_article(Article(pmid="123", title="Cached title", abstract="A", year="2020", journal="J"))

    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError(request.url.path)

    retriever = LivePubMedRetriever(cache=cache, transport=httpx.MockTransport(handler))
    try:
        found = retriever.fetch_articles(["123", "123", "nope", ""])
    finally:
        retriever.close()

    assert list(found) == ["123"]
    assert found["123"].title == "Cached title"
