"""Score a fresh live-gate check set. This script does not call Gemini.

The threshold 15.85 is fixed from the earlier calibration file. This script
does not search for a new threshold. Holdout rows are stored apart from that
calibration file.

Rule A (one threshold) was chosen on the calibration set before this file is
used: original and fallback_or each already have a gap that contains 15.85,
and rejecting every fallback_or query would drop medical questions whose
top-1 logit is about 16.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import calibrate_live_gate as gate

HOLDOUT_SEED = 20261209
THRESHOLD = 15.85
SAMPLE_SIZE = 30
USER_MEDICAL_SIZE = 10
OOS_PATH = ROOT / "scripts" / "data" / "live_out_of_scope_holdout.jsonl"
USER_PATH = ROOT / "scripts" / "data" / "live_user_medical.jsonl"
PROGRESS_PATH = ROOT / "artifacts" / "live-gate-holdout.jsonl"
NAMED_CALIBRATION = (
    "How many countries are in South America?",
    "In what year did the Berlin Wall fall?",
    "What is a strike in baseball?",
    "Who painted the Mona Lisa?",
    "Who won the 2018 FIFA World Cup?",
)


def main() -> int:
    """Print the calibration split, then score the untouched check set."""
    calibration = _read_jsonl(gate.PROGRESS_PATH)
    _print_mode_table("Calibration by query_mode", calibration, ("in_scope", "out_of_scope"))
    _print_named(calibration)
    questions = _holdout_questions()
    _assert_disjoint(calibration, questions)
    rows = _score_holdout(questions)
    _print_mode_table(
        f"Holdout at fixed threshold {THRESHOLD:.2f}",
        rows,
        ("dev_holdout", "oos_holdout", "user_medical"),
    )
    _print_decisions(rows)
    return 0


def _holdout_questions() -> list[dict]:
    used = {
        int(row["index"])
        for row in _read_jsonl(gate.PROGRESS_PATH)
        if row["group"] == "in_scope"
    }
    if len(used) != SAMPLE_SIZE:
        raise RuntimeError(f"expected {SAMPLE_SIZE} calibration dev rows, got {len(used)}")
    examples = gate._load_dev_examples()
    pool = [row for row in examples if int(row["index"]) not in used]
    chosen = sorted(random.Random(HOLDOUT_SEED).sample(pool, SAMPLE_SIZE), key=lambda row: row["index"])
    dev = [
        {
            "id": f"dev-h{row['index']}",
            "group": "dev_holdout",
            "index": row["index"],
            "question": row["question"],
        }
        for row in chosen
    ]
    oos = _load_questions(OOS_PATH, "oos_holdout", SAMPLE_SIZE)
    user = _load_questions(USER_PATH, "user_medical", USER_MEDICAL_SIZE)
    return dev + oos + user


def _load_questions(path: Path, group: str, expected: int) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        item["group"] = group
        rows.append(item)
    if len(rows) != expected:
        raise RuntimeError(f"{path.name} expected {expected} questions, got {len(rows)}")
    return rows


def _assert_disjoint(calibration: list[dict], questions: list[dict]) -> None:
    old_indexes = {int(row["index"]) for row in calibration if row["group"] == "in_scope"}
    new_indexes = {int(row["index"]) for row in questions if row["group"] == "dev_holdout"}
    if old_indexes & new_indexes:
        raise RuntimeError("holdout dev indexes overlap the calibration sample")
    train = {row["question"].casefold() for row in gate._load_dev_examples()}
    # The manifest slice is only the dev range. Compare user questions with every
    # labeled train row so a copied PubMedQA question is refused.
    from datasets import load_dataset

    manifest = json.loads((gate.ARTIFACT_DIR / "manifest.json").read_text(encoding="utf-8"))
    dataset_block = manifest["dataset"]
    dataset = load_dataset(
        dataset_block["id"],
        dataset_block["config"],
        revision=dataset_block["requested_revision"],
    )
    labeled = {str(row["question"]).strip().casefold() for row in dataset[dataset_block["split"]]}
    copied = [
        row["id"]
        for row in questions
        if row["group"] == "user_medical" and row["question"].strip().casefold() in labeled
    ]
    if copied:
        raise RuntimeError(f"user medical questions copy PubMedQA: {copied}")
    if train & {row["question"].strip().casefold() for row in questions if row["group"] == "user_medical"}:
        raise RuntimeError("user medical questions overlap the dev slice")
    old_text = {row["question"].strip().casefold() for row in calibration}
    clash = [row["id"] for row in questions if row["question"].strip().casefold() in old_text]
    if clash:
        raise RuntimeError(f"holdout questions repeat the calibration text: {clash}")


def _score_holdout(questions: list[dict]) -> list[dict]:
    gate._load_local_env()
    done = {gate._key(row): row for row in _read_jsonl(PROGRESS_PATH)}
    pending = [item for item in questions if gate._key(item) not in done]
    retriever = gate.LivePubMedRetriever(cache_dir=gate.DEFAULT_CACHE_DIR)
    reranker = gate.MedCPTReranker(device="cpu")
    print(f"holdout cached={len(done)} pending={len(pending)} seed={HOLDOUT_SEED}", flush=True)
    try:
        if pending:
            reranker.load()
        for offset, item in enumerate(pending, start=1):
            print(f"[{offset}/{len(pending)}] start {item['group']} {item['id']}", flush=True)
            row = gate._score_with_retry(retriever, reranker, item)
            _append(row)
            done[gate._key(item)] = row
            print(
                f"[{offset}/{len(pending)}] {item['group']} {item['id']} "
                f"mode={_query_mode(row)} top1={gate._fmt(row['top1_logit'])}",
                flush=True,
            )
    finally:
        retriever.close()
    return [done[gate._key(item)] for item in questions]


def _print_mode_table(title: str, rows: list[dict], groups: tuple[str, ...]) -> None:
    print(f"\n{title}", flush=True)
    print("group\tquery_mode\tn\tempty\tmin\tmedian\tmax\tpass\treject", flush=True)
    for group in groups:
        for query_mode in ("original", "fallback_or"):
            members = [row for row in rows if row["group"] == group and _query_mode(row) == query_mode]
            scores = [float(row["top1_logit"]) for row in members if row["top1_logit"] is not None]
            empty = sum(row["top1_logit"] is None for row in members)
            passed = sum(_passes(row) for row in members)
            print(
                f"{group}\t{query_mode}\t{len(members)}\t{empty}\t"
                f"{gate._fmt(min(scores) if scores else None)}\t"
                f"{gate._fmt(gate._percentile(sorted(scores), 0.50) if scores else None)}\t"
                f"{gate._fmt(max(scores) if scores else None)}\t"
                f"{passed}\t{len(members) - passed}",
                flush=True,
            )


def _print_named(rows: list[dict]) -> None:
    print("\nNamed calibration questions", flush=True)
    by_text = {row["question"]: row for row in rows}
    for text in NAMED_CALIBRATION:
        row = by_text[text]
        print(
            f"{_query_mode(row)}\t{gate._fmt(row['top1_logit'])}\t{row['question']}\t{row['query']}",
            flush=True,
        )


def _print_decisions(rows: list[dict]) -> None:
    print("\nHoldout rows", flush=True)
    print("group\tid\ttopic\tquery_mode\ttop1\tdecision\tquestion", flush=True)
    for row in rows:
        decision = "pass" if _passes(row) else "reject"
        print(
            f"{row['group']}\t{row['id']}\t{row.get('topic', '')}\t{_query_mode(row)}\t"
            f"{gate._fmt(row['top1_logit'])}\t{decision}\t{row['question']}",
            flush=True,
        )


def _passes(row: dict) -> bool:
    top1 = row["top1_logit"]
    return top1 is not None and float(top1) >= THRESHOLD


def _query_mode(row: dict) -> str:
    if row["query_kind"] == "or_fallback":
        return "fallback_or"
    if row["query_kind"] == "original":
        return "original"
    raise RuntimeError(f"unexpected query_kind {row['query_kind']}")


def _read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _append(row: dict) -> None:
    PROGRESS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with PROGRESS_PATH.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
