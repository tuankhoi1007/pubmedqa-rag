"""Score the keyword-AND live search. This script does not call Gemini.

The threshold grid is descriptive. It does not select 15.85 and it does not
write a gate into the engine.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import calibrate_live_gate as gate

USER_PATH = ROOT / "scripts" / "data" / "live_user_medical.jsonl"
OOS_PATHS = (
    ROOT / "scripts" / "data" / "live_out_of_scope.jsonl",
    ROOT / "scripts" / "data" / "live_out_of_scope_holdout.jsonl",
)
HOLDOUT_PATH = ROOT / "artifacts" / "live-gate-holdout.jsonl"
PROGRESS_PATH = ROOT / "artifacts" / "live-gate-keywords.jsonl"
OLD_USER_IDS = tuple(f"user-{number:02d}" for number in range(1, 11))


def main() -> int:
    """Rescore the fixed question lists with the keyword query."""
    questions = _questions()
    _assert_user_questions_are_not_pubmedqa(questions)
    rows = _score(questions)
    _print_table(rows)
    _print_before_after(rows)
    _print_floor_grid(rows)
    return 0


def _questions() -> list[dict]:
    user = _load_jsonl(USER_PATH, "user_medical", 30)
    oos = []
    for path in OOS_PATHS:
        oos.extend(_load_jsonl(path, "out_of_scope", 30))
    if len(oos) != 60:
        raise RuntimeError(f"expected 60 out-of-scope questions, got {len(oos)}")
    previous = [
        row for row in _read(HOLDOUT_PATH) if row["group"] == "dev_holdout"
    ]
    if len(previous) != 30:
        raise RuntimeError(f"expected 30 stored dev holdout questions, got {len(previous)}")
    dev = [
        {
            "id": row["id"],
            "group": "dev_holdout",
            "index": row.get("index"),
            "question": row["question"],
        }
        for row in previous
    ]
    return user + oos + dev


def _load_jsonl(path: Path, group: str, expected: int) -> list[dict]:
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


def _assert_user_questions_are_not_pubmedqa(questions: list[dict]) -> None:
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


def _score(questions: list[dict]) -> list[dict]:
    gate._load_local_env()
    done = {gate._key(row): row for row in _read(PROGRESS_PATH)}
    pending = [item for item in questions if gate._key(item) not in done]
    retriever = gate.LivePubMedRetriever(cache_dir=gate.DEFAULT_CACHE_DIR)
    reranker = gate.MedCPTReranker(device="cpu")
    print(f"keyword-and cached={len(done)} pending={len(pending)}", flush=True)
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
                f"mode={row['query_mode']} kept={row['articles_kept']} "
                f"top1={gate._fmt(row['top1_logit'])}",
                flush=True,
            )
    finally:
        retriever.close()
    return [done[gate._key(item)] for item in questions]


def _print_table(rows: list[dict]) -> None:
    print("\nBy group and query_mode", flush=True)
    print(
        "group\tquery_mode\tn\tempty\tkept_min\tkept_median\tkept_max\t"
        "top1_min\ttop1_p10\ttop1_median\ttop1_max",
        flush=True,
    )
    for group in ("user_medical", "out_of_scope", "dev_holdout"):
        for query_mode in ("keywords_and", "fallback_or"):
            members = [row for row in rows if row["group"] == group and row["query_mode"] == query_mode]
            kept = [int(row["articles_kept"]) for row in members]
            scores = [float(row["top1_logit"]) for row in members if row["top1_logit"] is not None]
            empty = sum(row["top1_logit"] is None for row in members)
            print(
                f"{group}\t{query_mode}\t{len(members)}\t{empty}\t"
                f"{_num(min(kept) if kept else None)}\t{_num(_mid(kept))}\t{_num(max(kept) if kept else None)}\t"
                f"{gate._fmt(min(scores) if scores else None)}\t"
                f"{gate._fmt(gate._percentile(sorted(scores), 0.10) if scores else None)}\t"
                f"{gate._fmt(gate._percentile(sorted(scores), 0.50) if scores else None)}\t"
                f"{gate._fmt(max(scores) if scores else None)}",
                flush=True,
            )


def _print_before_after(rows: list[dict]) -> None:
    old = {row["id"]: row for row in _read(HOLDOUT_PATH) if row["group"] == "user_medical"}
    new = {row["id"]: row for row in rows if row["id"] in OLD_USER_IDS}
    print("\nTen earlier user questions, full-sentence search then keyword AND", flush=True)
    print("id\tkept_before\tkept_after\ttop1_before\ttop1_after\tmode_after\tquery_after", flush=True)
    for item_id in OLD_USER_IDS:
        before = old[item_id]
        after = new[item_id]
        print(
            f"{item_id}\t{before['articles_kept']}\t{after['articles_kept']}\t"
            f"{gate._fmt(before['top1_logit'])}\t{gate._fmt(after['top1_logit'])}\t"
            f"{after['query_mode']}\t{after['query']}",
            flush=True,
        )
    statin = new["user-01"]
    print(
        f"statin_articles_kept={statin['articles_kept']} esearch_count={statin['esearch_count']}",
        flush=True,
    )


def _print_floor_grid(rows: list[dict]) -> None:
    medical = [row for row in rows if row["group"] == "user_medical"]
    outside = [row for row in rows if row["group"] == "out_of_scope"]
    print("\nFloor grid: reject when there is no abstract or top-1 < threshold", flush=True)
    print("threshold\tuser_rejected\toss_blocked", flush=True)
    for threshold in [x / 2 for x in range(-10, 33)]:
        rejected = sum(_below(row, threshold) for row in medical)
        blocked = sum(_below(row, threshold) for row in outside)
        if rejected <= 1:
            print(f"{threshold:.1f}\t{rejected}\t{blocked}", flush=True)


def _below(row: dict, threshold: float) -> bool:
    top1 = row["top1_logit"]
    return top1 is None or float(top1) < threshold


def _mid(values: list[int]) -> float | None:
    if not values:
        return None
    return gate._percentile([float(value) for value in sorted(values)], 0.50)


def _num(value: object) -> str:
    if value is None:
        return ""
    return f"{float(value):.1f}"


def _read(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _append(row: dict) -> None:
    PROGRESS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with PROGRESS_PATH.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
