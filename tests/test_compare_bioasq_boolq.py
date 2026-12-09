"""Scoring and selection tests. They do not call Gemini."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import eval_compare_bioasq_boolq as compare
from rag.prompts import CLOSED_BOOK_PROMPT_ID, LIVE_PROMPT_ID, PROMPT_ID, load_prompt, render_closed_book


def test_near_rule_keeps_the_closest_real_pair_and_drops_a_one_token_edit():
    left = "are high flow nasal cannulae effective for treatment of preterm infants"
    right = "are high flow nasal cannulae noisier than bubble cpap for preterm infants"
    assert compare.near_duplicate(left, right) is False
    edited = left.replace("infants", "infant")
    assert compare.near_duplicate(left, edited) is True


def test_dedupe_keeps_the_first_yes_and_drops_a_conflict():
    rows = [
        {"type": "yesno", "id": "a", "question": "Same question?", "answer": "yes"},
        {"type": "yesno", "id": "b", "question": "Same question?", "answer": "yes."},
        {"type": "yesno", "id": "c", "question": "Clash?", "answer": "yes"},
        {"type": "yesno", "id": "d", "question": "Clash?", "answer": "no"},
        {"type": "summary", "id": "e", "question": "Ignore", "answer": "yes"},
    ]
    assert [row["id"] for row in compare.dedupe_yesno(rows)] == ["a"]


def test_exact_and_near_overlap_are_removed_before_sampling():
    question = "are high flow nasal cannulae effective for treatment of preterm infants"
    rows = [
        {"type": "yesno", "id": "exact", "question": question, "answer": "yes"},
        {"type": "yesno", "id": "near", "question": question.replace("infants", "infant"), "answer": "no"},
        {"type": "yesno", "id": "keep", "question": "is upadacitinib effective for crohn s disease", "answer": "yes"},
    ]
    clean, n_exact, n_near = compare.drop_pubmedqa_overlaps(rows, [question])
    assert n_exact == 1
    assert n_near == 1
    assert [row["id"] for row in clean] == ["keep"]


def test_boolq_draw_removes_the_four_approved_indexes_and_does_not_refill():
    draw = compare.boolq_draw()
    removed = {item["index"] for item in draw if not item["kept"]}
    assert len(draw) == 50
    assert removed == {677, 1016, 1481, 2276}
    assert sum(item["kept"] for item in draw) == 46


def test_gold_pmids_use_the_last_number_in_each_document_url():
    documents = [
        "http://www.ncbi.nlm.nih.gov/pubmed/21784067",
        "http://www.ncbi.nlm.nih.gov/pubmed/21784067",
        "https://pubmed.ncbi.nlm.nih.gov/20805556/",
    ]
    assert compare.gold_pmids_from_documents(documents) == ["21784067", "20805556"]


def test_maybe_and_refusals_are_wrong_and_macro_f1_is_yes_no_only():
    rows = [
        {"gold": "yes", "label": "yes"},
        {"gold": "yes", "label": "no"},
        {"gold": "no", "label": "no"},
        {"gold": "no", "label": "maybe"},
    ]
    assert sum(row["label"] == row["gold"] for row in rows) == 2
    assert compare.macro_f1(rows) == (2 / 3 + 0.5) / 2
    refused = [{"gold": "yes", "label": label} for label in (
        "maybe",
        "insufficient_evidence",
        "out_of_scope",
        "parse_fail",
        "gemini_error",
    )]
    assert sum(row["label"] == row["gold"] for row in refused) == 0
    assert compare.macro_f1(refused) == 0.0


def test_summary_keeps_always_yes_beside_accuracy_and_scores_citations():
    bio = []
    for _ in range(70):
        bio.append(
            {
                "gold": "yes",
                "label": "yes",
                "pmid_hit": True,
                "source_count": 1,
                "generation_attempts": 1,
                "query_mode": "keywords_and",
            }
        )
    for _ in range(30):
        bio.append(
            {
                "gold": "no",
                "label": "maybe",
                "pmid_hit": False,
                "source_count": 0,
                "generation_attempts": 0,
                "query_mode": "fallback_or",
            }
        )
    bool_rows = [
        {"label": "yes", "source_count": 1, "generation_attempts": 1, "query_mode": "keywords_and"},
        {"label": "no", "source_count": 0, "generation_attempts": 1, "query_mode": "keywords_and"},
        {"label": "out_of_scope", "source_count": 4, "generation_attempts": 1, "query_mode": "fallback_or"},
    ]
    summary = compare.summarize_system("v1", bio, bool_rows, always_yes=0.70)
    assert summary["accuracy"] == 0.70
    assert summary["always_yes"] == 0.70
    assert summary["answer_rate"] == 0.70
    assert summary["accuracy_on_answered"] == 1.0
    assert summary["macro_f1"] == 0.5
    assert summary["gold_pmid_hit_rate"] == 0.70
    assert summary["boolq_yes_no_maybe_with_citation"] == 1
    assert summary["gemini_calls"] == 73
    interval = summary["accuracy_ci95"]
    assert interval["low"] <= summary["accuracy"] <= interval["high"]
    again = compare.bootstrap_accuracy(bio)
    assert (again["low"], again["high"]) == (interval["low"], interval["high"])

    live = compare.summarize_system("live_v2", bio, bool_rows, always_yes=0.70)
    assert live["always_yes"] == 0.70
    assert live["query_mode"] == {"keywords_and": 72, "fallback_or": 31}

    closed = compare.summarize_system("closed_book", bio, [], always_yes=0.70)
    assert closed["always_yes"] == 0.70
    assert closed["gold_pmid_hit_rate"] is None
    assert closed["boolq_yes_no_maybe_with_citation"] is None
    assert closed["gemini_calls"] == 70


def test_pmid_hit_counts_only_cited_pmids():
    assert compare.pmid_hit(["9", "21784067"], ["21784067"]) is True
    assert compare.pmid_hit([], ["21784067"]) is False
    assert compare.pmid_hit(["9"], ["21784067"]) is False


def test_closed_book_row_has_no_citation_and_live_keeps_a_floor_logit():
    closed = compare._row_from_payload(
        "closed_book",
        "bioasq",
        {"id": "a", "gold": "yes", "gold_pmids": ["1"]},
        {
            "label": "yes",
            "sources": [1],
            "evidence": [{"pubid": "1", "title": "Title"}],
            "generation_attempts": 2,
        },
        0.2,
    )
    assert closed["cited_pmids"] == []
    assert closed["pmid_hit"] is False
    assert closed["generation_attempts"] == 2
    assert closed["top1_medcpt_logit"] is None

    live = compare._row_from_payload(
        "live_v2",
        "bioasq",
        {"id": "b", "gold": "no", "gold_pmids": ["5"]},
        {
            "label": "insufficient_evidence",
            "sources": [],
            "evidence": [{"pubid": "5", "score": -0.25, "score_kind": "medcpt_logit", "title": "A paper"}],
            "retrieval": {"query_mode": "fallback_or"},
            "generation_attempts": 0,
        },
        1.0,
    )
    assert live["pmid_hit"] is False
    assert live["source_count"] == 0
    assert live["top1_medcpt_logit"] == -0.25
    assert live["query_mode"] == "fallback_or"

    cited = compare._row_from_payload(
        "50k",
        "bioasq",
        {"id": "c", "gold": "yes", "gold_pmids": ["21784067"]},
        {
            "label": "yes",
            "sources": [2],
            "evidence": [{"pubid": 9, "title": ""}, {"pubid": 21784067, "title": ""}],
            "rerank": {"top1_logit": 3.5},
            "generation_attempts": 1,
        },
        0.4,
    )
    assert cited["cited_pmids"] == ["21784067"]
    assert cited["pmid_hit"] is True
    assert cited["top1_medcpt_logit"] == 3.5
    assert cited["source_count"] == 1


def test_closed_book_prompt_has_no_passages_and_matches_the_parser_format():
    template = load_prompt(CLOSED_BOOK_PROMPT_ID)
    assert template.count("{question}") == 1
    assert "{context}" not in template
    assert "Passages:" not in template
    rendered = render_closed_book("Does this stay literal?")
    assert "Question: Does this stay literal?" in rendered
    assert "Answer: <yes|no|maybe>" in rendered
    assert "{question}" not in rendered
    exp10 = load_prompt(PROMPT_ID)
    live = load_prompt(LIVE_PROMPT_ID)
    assert "out_of_scope" not in exp10
    assert "{context}" in exp10 and "{context}" in live
    assert "insufficient_evidence" in live


def test_frozen_selection_is_the_approved_100_and_46():
    bio, kept, manifest = compare.load_selection()
    assert len(bio) == 100
    assert sum(row["gold"] == "yes" for row in bio) == 70
    assert sum(row["gold"] == "no" for row in bio) == 30
    assert len(kept) == 46
    assert manifest["exact_overlap_removed"] == 0
    assert manifest["near_overlap_removed"] == 0
    assert manifest["boolq_excluded"] == [677, 1016, 1481, 2276]
    assert manifest["always_yes"] == 0.70
    removed = {row["index"] for row in compare._read_jsonl(compare.BOOLQ_PATH) if not row["kept"]}
    assert removed == {677, 1016, 1481, 2276}
