"""Compare v1, 50k, live, and closed-book on BioASQ and BoolQ.

Running ``main`` calls Gemini. ``--prepare-only`` writes the frozen question
ids and does not call Gemini. Tests import the scoring helpers.

The BioASQ draw is 100 yes/no questions, seed 20261210, after dropping one
conflicting duplicate and any exact or near-exact overlap with the pinned
PubMedQA labeled split. BoolQ is 50 validation questions from an independent
``Random(20261210)``; indexes 677, 1016, 1481, and 2276 are removed, leaving
46. Nothing in this file is tuned on those questions.

Closed-book uses ``closed_book_v1`` and does not retrieve. PMID hit rate is
not computed for it. ``always_yes`` on this sample is 0.70 and is stored
beside every accuracy.
"""

from __future__ import annotations

import argparse
import bisect
import difflib
import hashlib
import json
import math
import os
import random
import re
import string
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "scripts" / "data"
OUT_DIR = ROOT / "results" / "compare-bioasq-boolq"
BIOASQ_PATH = DATA_DIR / "bioasq_yesno_100.jsonl"
BOOLQ_PATH = DATA_DIR / "boolq_validation.jsonl"
MANIFEST_PATH = DATA_DIR / "compare_bioasq_boolq_manifest.json"
PREDICTIONS_PATH = OUT_DIR / "predictions.jsonl"
SUMMARY_PATH = OUT_DIR / "summary.json"

SEED = 20261210
PQA_REVISION = "9001f2853fb87cab8d220904e0de81ac6973b318"
BIOASQ_N = 100
BOOLQ_N = 50
BOOLQ_VALIDATION_N = 3270
EXCLUDED_BOOLQ = (677, 1016, 1481, 2276)
NEAR_RATIO = 0.90
NEAR_JACCARD = 0.80
MIN_TOKENS = 6
N_BOOT = 10000
ALWAYS_YES = 0.70
RATE_LIMIT_STREAK_LIMIT = 3
V1_ARTIFACT = ROOT / "artifacts" / "pubmedqa-bge-small-v1"
DISTRACTOR_ARTIFACT = ROOT / "artifacts" / "pubmedqa-bge-small-distractor-50000"
LIVE_CACHE = ROOT / "artifacts" / "pubmed-live-cache"

SYSTEM_ORDER = ("v1", "50k", "live_v2", "closed_book")
YES_NO = ("yes", "no")
ANSWERED_WITH_CITATION = ("yes", "no", "maybe")


def norm(text: str) -> str:
    text = (
        text.lower()
        .replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
    )
    text = text.translate(str.maketrans({ch: " " for ch in string.punctuation}))
    return " ".join(text.split())


def label_of(answer: object) -> str:
    return " ".join(str(answer).lower().split()).strip(" .")


def _tokens(text: str) -> set[str]:
    return set(text.split())


def _jaccard(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def near_duplicate(left: str, right: str) -> bool:
    """True when two normalized questions are exact-near copies."""
    if abs(len(left) - len(right)) > max(12, int(0.35 * max(len(left), len(right)))):
        return False
    left_tokens = _tokens(left)
    right_tokens = _tokens(right)
    if min(len(left_tokens), len(right_tokens)) < MIN_TOKENS:
        return False
    if _jaccard(left_tokens, right_tokens) >= NEAR_JACCARD:
        return True
    return difflib.SequenceMatcher(None, left, right).ratio() >= NEAR_RATIO


class _QuestionIndex:
    def __init__(self, questions: list[str]) -> None:
        self.questions = questions
        self.token_sets = [_tokens(question) for question in questions]
        order = sorted(range(len(questions)), key=lambda index: len(questions[index]))
        self.order = order
        self.lengths = [len(questions[index]) for index in order]

    def is_hit(self, key: str) -> bool:
        toks = _tokens(key)
        if len(toks) < MIN_TOKENS:
            return False
        low = len(key) - max(12, int(0.35 * len(key)))
        high = max(len(key) + 12, int(len(key) / 0.65) + 1)
        left = bisect.bisect_left(self.lengths, max(0, low))
        right = bisect.bisect_right(self.lengths, high)
        for pos in range(left, right):
            index = self.order[pos]
            other_toks = self.token_sets[index]
            if min(len(toks), len(other_toks)) < MIN_TOKENS:
                continue
            overlap = _jaccard(toks, other_toks)
            if overlap < 0.45:
                continue
            if overlap >= NEAR_JACCARD or difflib.SequenceMatcher(None, key, self.questions[index]).ratio() >= NEAR_RATIO:
                return True
        return False


def gold_pmids_from_documents(documents) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for item in documents or []:
        numbers = re.findall(r"\d+", str(item))
        if not numbers:
            continue
        pmid = numbers[-1]
        if pmid not in seen:
            seen.add(pmid)
            found.append(pmid)
    return found


def dedupe_yesno(rows: list[dict]) -> list[dict]:
    """Keep the first row of each normalized question. Drop mixed yes/no groups."""
    groups: dict[str, list[dict]] = {}
    for row in rows:
        if row.get("type") != "yesno":
            continue
        groups.setdefault(norm(str(row["question"])), []).append(row)
    kept: list[dict] = []
    for grouped in groups.values():
        labels = {label_of(row["answer"]) for row in grouped}
        if labels not in ({"yes"}, {"no"}):
            continue
        kept.append(grouped[0])
    return kept


def drop_pubmedqa_overlaps(rows: list[dict], pubmedqa_questions: list[str]) -> tuple[list[dict], int, int]:
    exact = {norm(question) for question in pubmedqa_questions}
    index = _QuestionIndex([norm(question) for question in pubmedqa_questions])
    clean: list[dict] = []
    n_exact = 0
    n_near = 0
    for row in rows:
        key = norm(str(row["question"]))
        if key in exact:
            n_exact += 1
            continue
        if index.is_hit(key):
            n_near += 1
            continue
        clean.append(row)
    return clean, n_exact, n_near


def sample_rows(rows: list, size: int, seed: int) -> list:
    if size < 0 or len(rows) < size:
        raise RuntimeError(f"cannot sample {size} from {len(rows)}")
    return random.Random(seed).sample(list(rows), size)


def boolq_draw(validation_size: int = BOOLQ_VALIDATION_N, seed: int = SEED) -> list[dict]:
    """50 indexes, then the four approved removals. The draw is not refilled."""
    if validation_size != BOOLQ_VALIDATION_N:
        raise RuntimeError(f"BoolQ validation has {validation_size} rows, expected {BOOLQ_VALIDATION_N}")
    picked = sample_rows(list(range(validation_size)), BOOLQ_N, seed)
    missing = [index for index in EXCLUDED_BOOLQ if index not in picked]
    if missing:
        raise RuntimeError(f"approved BoolQ removals are not in the draw: {missing}")
    rows = []
    for index in picked:
        excluded = index in EXCLUDED_BOOLQ
        rows.append(
            {
                "index": index,
                "kept": not excluded,
                "exclude_reason": "biomedical or health-safety" if excluded else "",
            }
        )
    return rows


def percentile(sorted_values: list[float], p: float) -> float:
    if not sorted_values:
        raise ValueError("percentile of an empty sample")
    if not 0 <= p <= 1:
        raise ValueError("percentile must be between 0 and 1")
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    position = (len(sorted_values) - 1) * p
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return float(sorted_values[low])
    weight = position - low
    return float(sorted_values[low] * (1 - weight) + sorted_values[high] * weight)


def class_f1(rows: list[dict], label: str) -> float:
    tp = sum(row["gold"] == label and row["label"] == label for row in rows)
    fp = sum(row["gold"] != label and row["label"] == label for row in rows)
    fn = sum(row["gold"] == label and row["label"] != label for row in rows)
    denom = (2 * tp) + fp + fn
    if denom == 0:
        return 0.0
    return (2 * tp) / denom


def macro_f1(rows: list[dict]) -> float:
    """Unweighted F1 of yes and no. Any other prediction is a false negative."""
    return (class_f1(rows, "yes") + class_f1(rows, "no")) / 2


def bootstrap_accuracy(rows: list[dict], *, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    flags = [row["label"] == row["gold"] for row in rows]
    if not flags:
        raise ValueError("bootstrap needs at least one row")
    point = sum(flags) / len(flags)
    rng = random.Random(seed)
    size = len(flags)
    samples = []
    for _ in range(n_boot):
        correct = 0
        for _draw in range(size):
            correct += flags[rng.randrange(size)]
        samples.append(correct / size)
    samples.sort()
    return {
        "low": percentile(samples, 0.025),
        "high": percentile(samples, 0.975),
        "method": "bootstrap_percentile",
        "n_boot": n_boot,
        "seed": seed,
        "point": point,
    }


def pmid_hit(cited_pmids: list[str], gold_pmids: list[str]) -> bool:
    gold = set(gold_pmids)
    return any(pmid in gold for pmid in cited_pmids)


def boolq_citation_count(rows: list[dict]) -> int:
    """Yes, no, or maybe answers that also cite at least one passage."""
    return sum(
        1
        for row in rows
        if row["label"] in ANSWERED_WITH_CITATION and int(row.get("source_count") or 0) > 0
    )


def summarize_system(system: str, bio_rows: list[dict], bool_rows: list[dict], *, always_yes: float) -> dict:
    if len(bio_rows) != BIOASQ_N:
        raise RuntimeError(f"{system} has {len(bio_rows)} BioASQ rows, expected {BIOASQ_N}")
    accuracy = sum(row["label"] == row["gold"] for row in bio_rows) / len(bio_rows)
    answered = [row for row in bio_rows if row["label"] in YES_NO]
    calls, retries, errors = _call_stats(bio_rows + bool_rows)
    body = {
        "n": len(bio_rows),
        "accuracy": accuracy,
        "always_yes": always_yes,
        "accuracy_ci95": bootstrap_accuracy(bio_rows),
        "macro_f1": macro_f1(bio_rows),
        "answer_rate": len(answered) / len(bio_rows),
        "accuracy_on_answered": (
            sum(row["label"] == row["gold"] for row in answered) / len(answered) if answered else None
        ),
        "gold_pmid_hit_rate": None
        if system == "closed_book"
        else sum(bool(row["pmid_hit"]) for row in bio_rows) / len(bio_rows),
        "boolq_n": len(bool_rows),
        "boolq_yes_no_maybe_with_citation": None if system == "closed_book" else boolq_citation_count(bool_rows),
        "gemini_calls": calls,
        "gemini_retries": retries,
        "gemini_errors": errors,
        "query_mode": None,
    }
    if system == "live_v2":
        counts: dict[str, int] = {}
        for row in bio_rows + bool_rows:
            mode = row.get("query_mode") or "missing"
            counts[mode] = counts.get(mode, 0) + 1
        body["query_mode"] = counts
    return body


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def _digest(values: list[str]) -> str:
    return hashlib.sha256("\n".join(values).encode("utf-8")).hexdigest()


def prepare_selection() -> dict:
    """Download the public datasets, freeze the approved ids, and return the manifest."""
    from datasets import load_dataset

    bio = load_dataset("jmhb/BioASQ-taskb", split="train")
    raw_rows = []
    for row_index, row in enumerate(bio):
        if row["type"] != "yesno":
            continue
        raw_rows.append(
            {
                "type": "yesno",
                "row_index": row_index,
                "id": str(row["id"]),
                "question": str(row["question"]),
                "answer": row["answer"],
                "documents": list(row["documents"] or []),
            }
        )
    deduped = dedupe_yesno(raw_rows)
    pubmed = load_dataset(
        "qiaojin/PubMedQA",
        "pqa_labeled",
        split="train",
        revision=PQA_REVISION,
    )
    clean, n_exact, n_near = drop_pubmedqa_overlaps(deduped, [str(row["question"]) for row in pubmed])
    if n_exact or n_near:
        raise SystemExit(f"PubMedQA overlap changed: exact={n_exact} near={n_near}")
    chosen = sample_rows(clean, BIOASQ_N, SEED)
    bio_rows = []
    for row in chosen:
        gold = label_of(row["answer"])
        if gold not in YES_NO:
            raise SystemExit(f"BioASQ id {row['id']} has label {gold!r}")
        bio_rows.append(
            {
                "id": row["id"],
                "row_index": row["row_index"],
                "question": row["question"],
                "gold": gold,
                "gold_pmids": gold_pmids_from_documents(row["documents"]),
            }
        )
    yes_count = sum(row["gold"] == "yes" for row in bio_rows)
    no_count = sum(row["gold"] == "no" for row in bio_rows)
    if yes_count != 70 or no_count != 30:
        raise SystemExit(f"BioASQ sample is {yes_count} yes / {no_count} no, expected 70/30")
    if len({row["id"] for row in bio_rows}) != BIOASQ_N:
        raise SystemExit("BioASQ sample has a repeated id")

    boolq = load_dataset("google/boolq", split="validation")
    draw = boolq_draw(len(boolq), SEED)
    bool_rows = []
    for item in draw:
        source = boolq[item["index"]]
        bool_rows.append(
            {
                "index": item["index"],
                "question": str(source["question"]),
                "answer": "yes" if bool(source["answer"]) else "no",
                "kept": item["kept"],
                "exclude_reason": item["exclude_reason"],
            }
        )
    kept = [row for row in bool_rows if row["kept"]]
    if len(kept) != BOOLQ_N - len(EXCLUDED_BOOLQ):
        raise SystemExit(f"BoolQ kept {len(kept)} rows")

    manifest = {
        "seed": SEED,
        "pubmedqa_revision": PQA_REVISION,
        "near_ratio": NEAR_RATIO,
        "near_jaccard": NEAR_JACCARD,
        "min_tokens": MIN_TOKENS,
        "bioasq_n": BIOASQ_N,
        "bioasq_yes": yes_count,
        "bioasq_no": no_count,
        "always_yes": ALWAYS_YES,
        "exact_overlap_removed": n_exact,
        "near_overlap_removed": n_near,
        "boolq_validation_n": len(boolq),
        "boolq_drawn": BOOLQ_N,
        "boolq_excluded": list(EXCLUDED_BOOLQ),
        "boolq_kept": len(kept),
        "bioasq_id_sha256": _digest([row["id"] for row in bio_rows]),
        "boolq_index_sha256": _digest([str(row["index"]) for row in bool_rows]),
    }
    _write_jsonl(BIOASQ_PATH, bio_rows)
    _write_jsonl(BOOLQ_PATH, bool_rows)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def load_selection() -> tuple[list[dict], list[dict], dict]:
    if not BIOASQ_PATH.is_file() or not BOOLQ_PATH.is_file() or not MANIFEST_PATH.is_file():
        prepare_selection()
    bio_rows = _read_jsonl(BIOASQ_PATH)
    bool_rows = _read_jsonl(BOOLQ_PATH)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if manifest.get("seed") != SEED or manifest.get("always_yes") != ALWAYS_YES:
        raise SystemExit("selection manifest does not match this script")
    if len(bio_rows) != BIOASQ_N or _digest([row["id"] for row in bio_rows]) != manifest["bioasq_id_sha256"]:
        raise SystemExit("BioASQ id file does not match the manifest")
    yes_count = sum(row["gold"] == "yes" for row in bio_rows)
    if yes_count != 70:
        raise SystemExit(f"frozen BioASQ sample has {yes_count} yes labels, expected 70")
    if _digest([str(row["index"]) for row in bool_rows]) != manifest["boolq_index_sha256"]:
        raise SystemExit("BoolQ id file does not match the manifest")
    kept = [row for row in bool_rows if row["kept"]]
    excluded = [row["index"] for row in bool_rows if not row["kept"]]
    expected = [item["index"] for item in boolq_draw() if not item["kept"]]
    if len(kept) != 46 or excluded != expected:
        raise SystemExit("BoolQ file is not the approved 46-question set")
    return bio_rows, kept, manifest


def _call_stats(rows: list[dict]) -> tuple[int, int, int]:
    calls = 0
    retries = 0
    errors = 0
    for row in rows:
        attempts = int(row.get("generation_attempts") or 0)
        if attempts > 0:
            calls += 1
            retries += max(0, attempts - 1)
        if row.get("label") == "gemini_error":
            errors += 1
    return calls, retries, errors


def _citations(payload: dict) -> tuple[list[str], list[str], int]:
    evidence = payload.get("evidence") or []
    sources = payload.get("sources") or []
    pmids: list[str] = []
    titles: list[str] = []
    counted = 0
    for number in sources:
        if isinstance(number, bool) or not isinstance(number, int):
            continue
        if number < 1 or number > len(evidence):
            continue
        counted += 1
        item = evidence[number - 1]
        pmid = str(item.get("pubid", "")).strip()
        title = str(item.get("title") or "")
        if pmid.isdigit():
            pmids.append(pmid)
            titles.append(title)
    return pmids, titles, counted


def _top1_logit(payload: dict):
    rerank = payload.get("rerank") or {}
    if isinstance(rerank, dict) and "top1_logit" in rerank:
        return float(rerank["top1_logit"])
    evidence = payload.get("evidence") or []
    if evidence and evidence[0].get("score_kind") == "medcpt_logit":
        return float(evidence[0]["score"])
    return None


def _query_mode(payload: dict):
    retrieval = payload.get("retrieval") or {}
    if isinstance(retrieval, dict):
        return retrieval.get("query_mode")
    return None


def _base_row(system: str, split: str, item: dict, *, latency: float) -> dict:
    gold_pmids = list(item.get("gold_pmids") or [])
    return {
        "system": system,
        "split": split,
        "id": item.get("id", item.get("index")),
        "gold": item.get("gold"),
        "gold_pmids": gold_pmids,
        "label": "",
        "cited_pmids": [],
        "cited_titles": [],
        "source_count": 0,
        "pmid_hit": False,
        "top1_medcpt_logit": None,
        "query_mode": None,
        "latency_seconds": latency,
        "generation_attempts": 0,
        "gemini_error": None,
    }


def _row_from_payload(system: str, split: str, item: dict, payload: dict, latency: float) -> dict:
    row = _base_row(system, split, item, latency=latency)
    pmids, titles, counted = _citations(payload) if system != "closed_book" else ([], [], 0)
    row["label"] = str(payload.get("label") or "parse_fail")
    row["cited_pmids"] = pmids
    row["cited_titles"] = titles
    row["source_count"] = counted
    row["pmid_hit"] = False if system == "closed_book" else pmid_hit(pmids, row["gold_pmids"])
    row["top1_medcpt_logit"] = None if system == "closed_book" else _top1_logit(payload)
    row["query_mode"] = _query_mode(payload) if system == "live_v2" else None
    row["generation_attempts"] = int(payload.get("generation_attempts") or 0)
    return row


def _row_from_gemini_error(system: str, split: str, item: dict, exc, latency: float) -> dict:
    attached = {
        "evidence": getattr(exc, "evidence", None),
        "rerank": getattr(exc, "rerank", None),
        "retrieval": getattr(exc, "retrieval", None),
    }
    row = _base_row(system, split, item, latency=latency)
    row["label"] = "gemini_error"
    row["top1_medcpt_logit"] = None if system == "closed_book" else _top1_logit(attached)
    row["query_mode"] = _query_mode(attached) if system == "live_v2" else None
    row["generation_attempts"] = int(getattr(exc, "attempts", 1) or 1)
    row["gemini_error"] = {
        "kind": getattr(exc, "kind", None),
        "status_code": getattr(exc, "status_code", None),
        "exception_type": getattr(exc, "exception_type", None) or type(exc).__name__,
        "attempts": row["generation_attempts"],
        "retry_after": getattr(exc, "retry_after", None),
    }
    return row


def _append_row(handle, row: dict) -> None:
    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    handle.flush()
    os.fsync(handle.fileno())


def _done_keys(path: Path) -> set[tuple]:
    if not path.is_file():
        return set()
    done = set()
    for row in _read_jsonl(path):
        done.add((row["system"], row["split"], str(row["id"])))
    return done


def _tasks(system: str, bio_rows: list[dict], bool_rows: list[dict]) -> list[tuple[str, dict]]:
    tasks = [("bioasq", row) for row in bio_rows]
    if system != "closed_book":
        tasks.extend(("boolq", row) for row in bool_rows)
    return tasks


def _make_engine(system: str, client):
    from rag.engine import DEFAULT_MIN_SCORE, RAGConfig, RAGEngine
    from rag.gemini import DEFAULT_GENERATION_MODEL

    if system == "v1":
        config = RAGConfig(
            artifact_dir=V1_ARTIFACT,
            device="cuda",
            top_k=10,
            min_score=DEFAULT_MIN_SCORE,
            reranker="none",
            rerank_candidates=50,
            prompt_id="exp10",
            generation_model=DEFAULT_GENERATION_MODEL,
        )
    elif system == "50k":
        config = RAGConfig(
            artifact_dir=DISTRACTOR_ARTIFACT,
            device="cuda",
            top_k=10,
            min_score=DEFAULT_MIN_SCORE,
            reranker="medcpt",
            rerank_candidates=50,
            prompt_id="exp10",
            generation_model=DEFAULT_GENERATION_MODEL,
        )
    elif system == "live_v2":
        config = RAGConfig(
            artifact_dir=V1_ARTIFACT,
            device="cuda",
            top_k=10,
            min_score=DEFAULT_MIN_SCORE,
            reranker="medcpt",
            rerank_candidates=50,
            retriever="live",
            live_retmax=20,
            live_min_rerank_score=0.0,
            live_cache_dir=LIVE_CACHE,
            generation_model=DEFAULT_GENERATION_MODEL,
        )
    else:
        raise RuntimeError(f"unknown system {system}")
    engine = RAGEngine(config, client=client)
    engine.load_resources()
    if config.reranker == "medcpt":
        engine.warmup_reranker()
    return engine


def _release(engine) -> None:
    del engine
    import gc

    gc.collect()
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _fill_titles(rows: list[dict]) -> int:
    missing = []
    for row in rows:
        for pmid, title in zip(row.get("cited_pmids") or [], row.get("cited_titles") or []):
            if pmid and not title:
                missing.append(pmid)
    if not missing:
        return 0
    from rag.pubmed_live import LivePubMedRetriever, PubmedLiveError

    retriever = LivePubMedRetriever(cache_dir=LIVE_CACHE)
    unresolved = 0
    try:
        try:
            found = retriever.fetch_articles(missing)
        except PubmedLiveError:
            return len(set(missing))
    finally:
        retriever.close()
    titles = {pmid: article.title for pmid, article in found.items() if article.title}
    for row in rows:
        filled = []
        for pmid, title in zip(row.get("cited_pmids") or [], row.get("cited_titles") or []):
            if not title:
                title = titles.get(pmid, "")
            if pmid and not title:
                unresolved += 1
            filled.append(title)
        row["cited_titles"] = filled
    return unresolved


def _load_environment() -> None:
    os.environ["RAG_DAILY_LLM_CAP"] = "off"
    try:
        from dotenv import load_dotenv
    except ImportError:
        pass
    else:
        load_dotenv(ROOT / ".env", override=False)
    from rag.gemini import require_api_key

    require_api_key(os.environ)
    if not os.environ.get("NCBI_EMAIL", "").strip():
        raise SystemExit("NCBI_EMAIL is not set")


def _require_cuda() -> None:
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available")


def run_experiment(bio_rows: list[dict], bool_rows: list[dict]) -> dict:
    from rag.gemini import DEFAULT_GENERATION_MODEL, GeminiRequestError, gemini_client_from_environment
    from rag.prompts import render_closed_book
    from rag.pubmed_live import PubmedLiveError

    _load_environment()
    _require_cuda()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    client = gemini_client_from_environment()
    done = _done_keys(PREDICTIONS_PATH)
    started = time.perf_counter()
    streak = 0
    stopped = ""
    with PREDICTIONS_PATH.open("a", encoding="utf-8", newline="\n") as handle:
        for system in SYSTEM_ORDER:
            tasks = _tasks(system, bio_rows, bool_rows)
            pending = [task for task in tasks if (system, task[0], str(task[1].get("id", task[1].get("index")))) not in done]
            print(f"{system} pending {len(pending)} of {len(tasks)}", flush=True)
            if not pending:
                continue
            engine = None
            if system != "closed_book":
                print(f"{system} loading", flush=True)
                engine = _make_engine(system, client)
                print(f"{system} loaded", flush=True)
            try:
                for offset, (split, item) in enumerate(pending, start=1):
                    question = str(item["question"])
                    tick = time.perf_counter()
                    try:
                        if system == "closed_book":
                            generated = client.generate(render_closed_book(question), DEFAULT_GENERATION_MODEL)
                            from rag.core import parse_label

                            payload = {
                                "label": parse_label(generated.text),
                                "generation_attempts": generated.attempts,
                            }
                            row = _row_from_payload(system, split, item, payload, time.perf_counter() - tick)
                        else:
                            payload = engine.answer(question)
                            row = _row_from_payload(system, split, item, payload, time.perf_counter() - tick)
                        streak = 0
                    except GeminiRequestError as exc:
                        row = _row_from_gemini_error(system, split, item, exc, time.perf_counter() - tick)
                        if exc.kind == "rate_limit":
                            streak += 1
                        else:
                            streak = 0
                    except PubmedLiveError:
                        row = _base_row(system, split, item, latency=time.perf_counter() - tick)
                        row["label"] = "retrieval_error"
                        streak = 0
                    _append_row(handle, row)
                    done.add((system, split, str(row["id"])))
                    print(
                        f"{system} {split} {offset}/{len(pending)} id={row['id']} "
                        f"label={row['label']} attempts={row['generation_attempts']} "
                        f"latency={row['latency_seconds']:.2f}",
                        flush=True,
                    )
                    if streak >= RATE_LIMIT_STREAK_LIMIT:
                        stopped = "stopped after 3 consecutive Gemini rate-limit errors"
                        break
            finally:
                if engine is not None:
                    _release(engine)
            if stopped:
                break
    rows = _read_jsonl(PREDICTIONS_PATH)
    unresolved = _fill_titles(rows)
    _write_jsonl(PREDICTIONS_PATH, rows)
    summary = _summary(rows, time.perf_counter() - started, unresolved, stopped)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(_report(summary), flush=True)
    if stopped:
        raise SystemExit(stopped)
    return summary


def _summary(rows: list[dict], wall_seconds: float, unresolved_titles: int, stopped: str) -> dict:
    systems = {}
    for system in SYSTEM_ORDER:
        bio_rows = [row for row in rows if row["system"] == system and row["split"] == "bioasq"]
        bool_rows = [row for row in rows if row["system"] == system and row["split"] == "boolq"]
        if len(bio_rows) != BIOASQ_N:
            systems[system] = {"n": len(bio_rows), "always_yes": ALWAYS_YES, "incomplete": True}
            continue
        systems[system] = summarize_system(system, bio_rows, bool_rows, always_yes=ALWAYS_YES)
    calls, retries, errors = _call_stats(rows)
    return {
        "always_yes": ALWAYS_YES,
        "seed": SEED,
        "device": "cuda",
        "daily_llm_cap": "off",
        "wall_seconds": wall_seconds,
        "gemini_calls": calls,
        "gemini_retries": retries,
        "gemini_errors": errors,
        "unresolved_titles": unresolved_titles,
        "stopped": stopped,
        "systems": systems,
    }


def _fmt(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def _report(summary: dict) -> str:
    lines = [
        f"always_yes={summary['always_yes']:.0%} beside every accuracy",
        f"gemini_calls={summary['gemini_calls']} retries={summary['gemini_retries']} "
        f"errors={summary['gemini_errors']} wall_seconds={summary['wall_seconds']:.1f}",
    ]
    for name, item in summary["systems"].items():
        if item.get("incomplete"):
            lines.append(f"{name} incomplete n={item['n']} always_yes={item['always_yes']:.0%}")
            continue
        ci = item["accuracy_ci95"]
        lines.append(
            f"{name} accuracy={item['accuracy']:.3f} CI95=[{ci['low']:.3f}, {ci['high']:.3f}] "
            f"always_yes={item['always_yes']:.0%} macro_f1={item['macro_f1']:.3f} "
            f"answer_rate={item['answer_rate']:.3f} accuracy_on_answered={_fmt(item['accuracy_on_answered'])} "
            f"pmid_hit={_fmt(item['gold_pmid_hit_rate'])} "
            f"boolq_cited={_fmt(item['boolq_yes_no_maybe_with_citation'])} "
            f"query_mode={item['query_mode']}"
        )
    if summary.get("stopped"):
        lines.append(summary["stopped"])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compare v1, 50k, live, and closed-book. This calls Gemini.")
    parser.add_argument("--prepare-only", action="store_true", help="Freeze the question ids and do not call Gemini")
    args = parser.parse_args(argv)
    if args.prepare_only:
        manifest = prepare_selection()
        print(
            f"prepared bioasq={manifest['bioasq_n']} yes={manifest['bioasq_yes']} "
            f"boolq_kept={manifest['boolq_kept']}",
            flush=True,
        )
        return
    bio_rows, bool_rows, _manifest = load_selection()
    run_experiment(bio_rows, bool_rows)


if __name__ == "__main__":
    main()
