"""Live PubMed retrieval through NCBI E-utilities.

This module does not read the FAISS index and does not call Gemini.
``NCBI_EMAIL`` is read only when a live search runs. ``NCBI_API_KEY`` is
optional and is read from the environment at request time. Neither value is
written into logs or error messages.

The first esearch drops stopwords and joins the remaining keywords with AND.
Question words and the generic words ``effect``, ``reduce``, and ``risk`` are
stopwords. ``no``, ``not``, ``nor``, and ``without`` are also omitted: PubMed
does not index them, and an AND query that still contained ``no`` returned
zero hits. When that search reports fewer than three hits, one follow-up
search joins the same keywords with OR. ``sort`` stays ``relevance``.
Articles without an abstract are dropped. Passage text is ``Title. Abstract``;
year and journal stay on the article record.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
import time
import xml.etree.ElementTree as ElementTree
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from rag.core import clean_and_tokenize

logger = logging.getLogger("rag.pubmed_live")

TOOL_NAME = "pubmedqa-rag"
ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
DEFAULT_CACHE_DIR = Path("artifacts/pubmed-live-cache")
DEFAULT_RETMAX = 20
MAX_RETMAX = 50
MIN_HITS_BEFORE_FALLBACK = 3
REQUESTS_PER_SECOND_NO_KEY = 3.0
REQUESTS_PER_SECOND_WITH_KEY = 10.0
REQUEST_TIMEOUT_SECONDS = 10.0
RETRY_ATTEMPTS = 3
RETRY_BACKOFF_SECONDS = 0.5

_STOPWORDS = frozenset(
    """
    a an the of and or to for in on with from by at as is are was were be been being
    this that these those it its into over under than then so if but about during
    before after between among per via do does did doing what which who whom whose
    how when where why can could should would may might must have has had having
    there any effect effects reduce reduces reduced reducing reduction risk risks
    compared comparison versus vs starting start started another
    no not nor without
    """.split()
)


class PubmedLiveError(RuntimeError):
    """A live PubMed search could not be completed."""


@dataclass(frozen=True)
class Article:
    """One PubMed record. ``text`` is what MedCPT and the prompt see."""

    pmid: str
    title: str
    abstract: str
    year: str
    journal: str

    @property
    def text(self) -> str:
        """``Title. Abstract``, with metadata left off the passage."""
        return passage_text(self.title, self.abstract)

    @property
    def url(self) -> str:
        return pubmed_url(self.pmid)


@dataclass(frozen=True)
class EsearchHit:
    """Ids from one esearch call, in PubMed's returned order."""

    term: str
    count: int
    pmids: tuple[str, ...]


@dataclass(frozen=True)
class LiveResult:
    """Abstracts kept for one question, plus the query that selected them."""

    articles: tuple[Article, ...]
    query: str
    query_kind: str
    query_mode: str
    fallback_query: str
    esearch_count: int
    dropped_no_abstract: int
    esearch_seconds: float
    efetch_seconds: float
    retmax: int

    def meta(self) -> dict[str, object]:
        """JSON-ready description of the search. It contains no secrets."""
        return {
            "retriever": "live",
            "query": self.query,
            "query_kind": self.query_kind,
            "query_mode": self.query_mode,
            "fallback_query": self.fallback_query,
            "esearch_count": self.esearch_count,
            "dropped_no_abstract": self.dropped_no_abstract,
            "articles_kept": len(self.articles),
            "esearch_seconds": self.esearch_seconds,
            "efetch_seconds": self.efetch_seconds,
            "retmax": self.retmax,
        }


def pubmed_url(pmid: str) -> str:
    """Public PubMed page for a PMID."""
    return f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"


def passage_text(title: str, abstract: str) -> str:
    """Join a title and an abstract as ``Title. Abstract``."""
    title = " ".join(title.split())
    abstract = " ".join(abstract.split())
    if title and abstract:
        return f"{title.rstrip('.')}. {abstract}"
    return title or abstract


def keyword_tokens(question: str) -> list[str]:
    """Lowercase content words, in order, with duplicates removed."""
    tokens = clean_and_tokenize(" ".join(question.split()), _STOPWORDS)
    unique: list[str] = []
    seen: set[str] = set()
    for token in tokens:
        if token in seen:
            continue
        seen.add(token)
        unique.append(token)
    return unique


def keywords_and_query(question: str) -> str:
    """Content words joined with AND. Empty when every word is a stopword."""
    return " AND ".join(keyword_tokens(question))


def or_fallback_query(question: str) -> str | None:
    """Join the same keywords with OR.

    Returns ``None`` when there are fewer than two keywords, so the caller
    does not send an esearch identical to the AND query.
    """
    tokens = keyword_tokens(question)
    if len(tokens) < 2:
        return None
    return " OR ".join(tokens)


def requests_per_second_from_environment(environ: os._Environ[str] | dict[str, str] | None = None) -> float:
    """10 requests per second when an API key is set, otherwise 3."""
    source = os.environ if environ is None else environ
    if str(source.get("NCBI_API_KEY", "")).strip():
        return REQUESTS_PER_SECOND_WITH_KEY
    return REQUESTS_PER_SECOND_NO_KEY


class EutilsRateLimiter:
    """Process-wide gap between E-utilities calls. One lock covers every thread."""

    def __init__(
        self,
        requests_per_second: float,
        *,
        monotonic: Callable[[], float] | None = None,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        if isinstance(requests_per_second, bool) or not isinstance(requests_per_second, (int, float)):
            raise ValueError("requests_per_second must be a positive number")
        if requests_per_second <= 0:
            raise ValueError("requests_per_second must be a positive number")
        self.requests_per_second = float(requests_per_second)
        self._min_interval = 1.0 / self.requests_per_second
        self._monotonic = time.monotonic if monotonic is None else monotonic
        self._sleep = time.sleep if sleep is None else sleep
        self._lock = threading.Lock()
        self._next_at = 0.0

    def wait(self) -> None:
        """Block until this call is allowed to leave for NCBI."""
        with self._lock:
            now = self._monotonic()
            delay = self._next_at - now
            if delay > 0:
                self._sleep(delay)
                now = self._monotonic()
            self._next_at = now + self._min_interval


class PubmedCache:
    """SQLite cache of esearch id lists and efetch records.

    Each thread opens its own connection. A lock serializes use of those
    connections so concurrent FastAPI workers cannot interleave writes.
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._lock = threading.Lock()
        starter = sqlite3.connect(self.path, timeout=30.0)
        try:
            starter.executescript(
                """
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS esearch (
                    cache_key TEXT PRIMARY KEY,
                    term TEXT NOT NULL,
                    retmax INTEGER NOT NULL,
                    hit_count INTEGER NOT NULL,
                    pmids_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS articles (
                    pmid TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    abstract TEXT NOT NULL,
                    year TEXT NOT NULL,
                    journal TEXT NOT NULL
                );
                """
            )
            starter.commit()
        finally:
            starter.close()

    def _connection(self) -> sqlite3.Connection:
        connection = getattr(self._local, "connection", None)
        if connection is None:
            connection = sqlite3.connect(self.path, timeout=30.0, check_same_thread=True)
            connection.row_factory = sqlite3.Row
            self._local.connection = connection
        return connection

    def get_esearch(self, term: str, retmax: int) -> EsearchHit | None:
        with self._lock:
            row = self._connection().execute(
                "SELECT hit_count, pmids_json FROM esearch WHERE cache_key = ?",
                (_esearch_key(term, retmax),),
            ).fetchone()
        if row is None:
            return None
        pmids = tuple(str(pmid) for pmid in json.loads(row["pmids_json"]))
        return EsearchHit(term=term, count=int(row["hit_count"]), pmids=pmids)

    def put_esearch(self, hit: EsearchHit, retmax: int) -> None:
        payload = json.dumps(list(hit.pmids), separators=(",", ":"))
        with self._lock:
            connection = self._connection()
            connection.execute(
                """
                INSERT INTO esearch (cache_key, term, retmax, hit_count, pmids_json)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    term = excluded.term,
                    retmax = excluded.retmax,
                    hit_count = excluded.hit_count,
                    pmids_json = excluded.pmids_json
                """,
                (_esearch_key(hit.term, retmax), hit.term, retmax, hit.count, payload),
            )
            connection.commit()

    def get_article(self, pmid: str) -> Article | None:
        with self._lock:
            row = self._connection().execute(
                "SELECT pmid, title, abstract, year, journal FROM articles WHERE pmid = ?",
                (pmid,),
            ).fetchone()
        if row is None:
            return None
        return Article(
            pmid=str(row["pmid"]),
            title=str(row["title"]),
            abstract=str(row["abstract"]),
            year=str(row["year"]),
            journal=str(row["journal"]),
        )

    def put_article(self, article: Article) -> None:
        with self._lock:
            connection = self._connection()
            connection.execute(
                """
                INSERT INTO articles (pmid, title, abstract, year, journal)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(pmid) DO UPDATE SET
                    title = excluded.title,
                    abstract = excluded.abstract,
                    year = excluded.year,
                    journal = excluded.journal
                """,
                (article.pmid, article.title, article.abstract, article.year, article.journal),
            )
            connection.commit()


class LivePubMedRetriever:
    """Search PubMed and return abstracts. This does not score them."""

    def __init__(
        self,
        *,
        retmax: int = DEFAULT_RETMAX,
        cache_dir: Path | None = None,
        cache: PubmedCache | None = None,
        transport=None,
        limiter: EutilsRateLimiter | None = None,
        backoff_sleep: Callable[[float], None] | None = None,
        timeout: float = REQUEST_TIMEOUT_SECONDS,
    ) -> None:
        if isinstance(retmax, bool) or not isinstance(retmax, int) or not 1 <= retmax <= MAX_RETMAX:
            raise ValueError(f"retmax must be an integer from 1 to {MAX_RETMAX}")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
            raise ValueError("timeout must be a positive number")
        self.retmax = retmax
        self._cache = cache if cache is not None else PubmedCache(
            (DEFAULT_CACHE_DIR if cache_dir is None else Path(cache_dir)) / "eutils.sqlite"
        )
        self._transport = transport
        self._limiter = limiter
        self._limiter_lock = threading.Lock()
        self._backoff_sleep = time.sleep if backoff_sleep is None else backoff_sleep
        self._timeout = float(timeout)
        self._http = None
        self._http_lock = threading.Lock()

    def fetch_articles(self, pmids) -> dict[str, Article]:
        """Load records for these PMIDs. Cached rows do not call NCBI.

        Non-numeric ids are skipped. Fresh ids are requested in batches of
        100. The caller uses this for titles after an answer is already fixed.
        """
        unique: list[str] = []
        seen: set[str] = set()
        for pmid in pmids:
            text = str(pmid).strip()
            if not text.isdigit() or text in seen:
                continue
            seen.add(text)
            unique.append(text)
        found: dict[str, Article] = {}
        for start in range(0, len(unique), 100):
            found.update(self._load_articles(tuple(unique[start : start + 100])))
        return found

    def close(self) -> None:
        """Close the shared HTTP client. Safe to call more than once."""
        with self._http_lock:
            client = self._http
            self._http = None
        if client is not None:
            client.close()

    def retrieve(self, question: str) -> LiveResult:
        """Search PubMed. Raises ``PubmedLiveError`` when ``NCBI_EMAIL`` is unset."""
        self._email()
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string")
        term = " ".join(question.split())
        and_query = keywords_and_query(term)
        if not and_query:
            return LiveResult(
                articles=(),
                query="",
                query_kind="keywords_and",
                query_mode="keywords_and",
                fallback_query="",
                esearch_count=0,
                dropped_no_abstract=0,
                esearch_seconds=0.0,
                efetch_seconds=0.0,
                retmax=self.retmax,
            )
        esearch_started = time.perf_counter()
        first = self._esearch(and_query)
        fallback = or_fallback_query(term)
        chosen = first
        kind = "keywords_and"
        fallback_query = ""
        if first.count < MIN_HITS_BEFORE_FALLBACK and fallback:
            second = self._esearch(fallback)
            fallback_query = fallback
            if second.count > first.count:
                chosen = second
                kind = "fallback_or"
        esearch_seconds = time.perf_counter() - esearch_started
        fetch_started = time.perf_counter()
        by_pmid = self._load_articles(chosen.pmids)
        efetch_seconds = time.perf_counter() - fetch_started
        kept: list[Article] = []
        dropped = 0
        for pmid in chosen.pmids:
            article = by_pmid.get(pmid)
            if article is None or not article.abstract.strip():
                dropped += 1
                continue
            kept.append(article)
        logger.info(
            "pubmed live query_mode=%s esearch_count=%s kept=%s dropped_no_abstract=%s",
            kind,
            chosen.count,
            len(kept),
            dropped,
        )
        return LiveResult(
            articles=tuple(kept),
            query=chosen.term,
            query_kind=kind,
            query_mode=kind,
            fallback_query=fallback_query,
            esearch_count=chosen.count,
            dropped_no_abstract=dropped,
            esearch_seconds=esearch_seconds,
            efetch_seconds=efetch_seconds,
            retmax=self.retmax,
        )

    def _esearch(self, term: str) -> EsearchHit:
        cached = self._cache.get_esearch(term, self.retmax)
        if cached is not None:
            return cached
        params = self._identity_params()
        params.update(
            {
                "db": "pubmed",
                "term": term,
                "sort": "relevance",
                "retmax": str(self.retmax),
                "retmode": "json",
            }
        )
        payload = self._get_json(ESEARCH_URL, params)
        hit = _parse_esearch(term, payload, self.retmax)
        self._cache.put_esearch(hit, self.retmax)
        return hit

    def _load_articles(self, pmids: tuple[str, ...]) -> dict[str, Article]:
        found: dict[str, Article] = {}
        missing: list[str] = []
        for pmid in pmids:
            cached = self._cache.get_article(pmid)
            if cached is None:
                missing.append(pmid)
            else:
                found[pmid] = cached
        if not missing:
            return found
        params = self._identity_params()
        params.update(
            {
                "db": "pubmed",
                "id": ",".join(missing),
                "retmode": "xml",
            }
        )
        xml_text = self._get_text(EFETCH_URL, params)
        for article in parse_pubmed_xml(xml_text):
            if article.pmid in missing:
                self._cache.put_article(article)
                found[article.pmid] = article
        return found

    def _identity_params(self) -> dict[str, str]:
        """``tool`` and ``email`` on every call. The key is added only when set."""
        params = {"tool": TOOL_NAME, "email": self._email()}
        api_key = os.environ.get("NCBI_API_KEY", "").strip()
        if api_key:
            params["api_key"] = api_key
        return params

    def _email(self) -> str:
        email = os.environ.get("NCBI_EMAIL", "").strip()
        if not email:
            raise PubmedLiveError("NCBI_EMAIL is not set")
        return email

    def _limiter_for_request(self) -> EutilsRateLimiter:
        with self._limiter_lock:
            if self._limiter is None:
                self._limiter = EutilsRateLimiter(requests_per_second_from_environment())
            return self._limiter

    def _http_client(self):
        with self._http_lock:
            if self._http is None:
                import httpx

                kwargs = {"timeout": self._timeout}
                if self._transport is not None:
                    kwargs["transport"] = self._transport
                self._http = httpx.Client(**kwargs)
            return self._http

    def _get_json(self, url: str, params: dict[str, str]) -> dict:
        response = self._request(url, params)
        try:
            payload = response.json()
        except ValueError as exc:
            raise PubmedLiveError("NCBI esearch did not return JSON") from exc
        if not isinstance(payload, dict):
            raise PubmedLiveError("NCBI esearch did not return JSON")
        return payload

    def _get_text(self, url: str, params: dict[str, str]) -> str:
        return self._request(url, params).text

    def _request(self, url: str, params: dict[str, str]):
        """GET with timeout and backoff on 429, 5xx, and timeout. No secret in the error."""
        import httpx

        delay = RETRY_BACKOFF_SECONDS
        last_status = "failed"
        for attempt in range(RETRY_ATTEMPTS):
            self._limiter_for_request().wait()
            try:
                response = self._http_client().get(url, params=params)
            except httpx.TimeoutException:
                last_status = "timeout"
                if attempt + 1 == RETRY_ATTEMPTS:
                    raise PubmedLiveError("NCBI request timed out") from None
                self._backoff_sleep(delay)
                delay *= 2
                continue
            except httpx.HTTPError:
                last_status = "failed"
                if attempt + 1 == RETRY_ATTEMPTS:
                    raise PubmedLiveError("NCBI request failed") from None
                self._backoff_sleep(delay)
                delay *= 2
                continue
            status = response.status_code
            if status == 429 or status >= 500:
                last_status = str(status)
                if attempt + 1 == RETRY_ATTEMPTS:
                    raise PubmedLiveError(f"NCBI request failed with status {status}")
                self._backoff_sleep(delay)
                delay *= 2
                continue
            if status >= 400:
                raise PubmedLiveError(f"NCBI request failed with status {status}")
            return response
        raise PubmedLiveError(f"NCBI request failed with status {last_status}")


def parse_pubmed_xml(xml_text: str) -> list[Article]:
    """Read PubMed efetch XML. Records without a numeric PMID are skipped."""
    try:
        root = ElementTree.fromstring(xml_text)
    except ElementTree.ParseError as exc:
        raise PubmedLiveError("NCBI efetch did not return XML") from exc
    articles: list[Article] = []
    for node in root.iter():
        if _local(node.tag) != "PubmedArticle":
            continue
        article = _article_from_node(node)
        if article is not None:
            articles.append(article)
    return articles


def _parse_esearch(term: str, payload: dict, retmax: int) -> EsearchHit:
    result = payload.get("esearchresult")
    if not isinstance(result, dict):
        raise PubmedLiveError("NCBI esearch did not return esearchresult")
    raw_ids = result.get("idlist")
    if not isinstance(raw_ids, list):
        raise PubmedLiveError("NCBI esearch did not return idlist")
    pmids: list[str] = []
    for item in raw_ids:
        pmid = str(item).strip()
        if pmid.isdigit():
            pmids.append(pmid)
    count_raw = result.get("count", len(pmids))
    try:
        count = int(count_raw)
    except (TypeError, ValueError) as exc:
        raise PubmedLiveError("NCBI esearch returned a bad count") from exc
    if count < 0:
        raise PubmedLiveError("NCBI esearch returned a bad count")
    if len(pmids) > retmax:
        pmids = pmids[:retmax]
    return EsearchHit(term=term, count=count, pmids=tuple(pmids))


def _article_from_node(article: ElementTree.Element) -> Article | None:
    medline = _child(article, "MedlineCitation")
    if medline is None:
        return None
    pmid = _text(_child(medline, "PMID"))
    if not pmid.isdigit():
        return None
    body = _child(medline, "Article")
    if body is None:
        return None
    journal_node = _child(body, "Journal")
    title = _text(_child(body, "ArticleTitle"))
    abstract = _abstract_text(_child(body, "Abstract"))
    year = _year(journal_node)
    journal = _text(_child(journal_node, "Title")) if journal_node is not None else ""
    return Article(pmid=pmid, title=title, abstract=abstract, year=year, journal=journal)


def _abstract_text(abstract: ElementTree.Element | None) -> str:
    if abstract is None:
        return ""
    parts: list[str] = []
    labeled = False
    for node in abstract.iter():
        if _local(node.tag) != "AbstractText":
            continue
        labeled = True
        body = _text(node)
        if not body:
            continue
        label = str(node.attrib.get("Label", "")).strip()
        parts.append(f"{label}: {body}" if label else body)
    if labeled:
        return " ".join(parts)
    return _text(abstract)


def _year(journal: ElementTree.Element | None) -> str:
    if journal is None:
        return ""
    issue = _child(journal, "JournalIssue")
    pub_date = _child(issue, "PubDate") if issue is not None else None
    if pub_date is None:
        return ""
    year = _text(_child(pub_date, "Year"))
    if year:
        return year
    medline_date = _text(_child(pub_date, "MedlineDate"))
    return medline_date[:4] if medline_date[:4].isdigit() else ""


def _child(node: ElementTree.Element | None, name: str) -> ElementTree.Element | None:
    if node is None:
        return None
    for child in list(node):
        if _local(child.tag) == name:
            return child
    return None


def _text(node: ElementTree.Element | None) -> str:
    if node is None:
        return ""
    return " ".join("".join(node.itertext()).split())


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _esearch_key(term: str, retmax: int) -> str:
    return f"relevance\n{retmax}\n{term}"
