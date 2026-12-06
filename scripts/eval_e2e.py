"""Score PubMedQA end to end through ``RAGEngine.answer``.

The held-out slice is train indices ``[start, end)``. The default is
``[200, 700)``, after the 200 rows used to measure retrieval. Each finished
answer is appended to ``per_question.jsonl`` and flushed before the next
question, so a restarted run skips indices already stored.

A ``GeminiRequestError`` is appended to ``errors.jsonl`` and is not stored
as an answer, so that index is tried again on the next run. Three
``rate_limit`` errors in a row stop the process. A timeout, another Gemini
error, or a successful answer resets that streak.

``out_of_scope`` and ``parse_fail`` stay in the accuracy denominator. Both
are wrong predictions and lower recall of the gold label. Macro-F1 is the
unweighted mean of yes, no, and maybe only. The confusion matrix still has
columns for ``parse_fail`` and ``out_of_scope``.

The default reranker is ``none``. That path keeps the v1 prompt, the v1
result directory, and the v1 summary keys. ``--reranker medcpt`` reorders
the dense candidates before the same prompt. The output directory then
names both the reranker and the index. A directory that already holds a
different run is refused.

Running ``main`` calls Gemini. Tests pass an object with ``answer`` instead.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import NormalDist

from rag.gemini import GeminiRequestError

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACT = ROOT / "artifacts" / "pubmedqa-bge-small-v1"
DEFAULT_OUT = ROOT / "results" / "e2e-heldout-exp10-k10"
DEFAULT_START = 200
DEFAULT_END = 700
EVAL_TOP_K = 10
PER_QUESTION_NAME = "per_question.jsonl"
ERRORS_NAME = "errors.jsonl"
SUMMARY_NAME = "summary.json"
RATE_LIMIT_STREAK_LIMIT = 3
GOLD_LABELS = ("yes", "no", "maybe")
NON_ANSWER_LABELS = ("parse_fail", "out_of_scope")
Z_95 = NormalDist().inv_cdf(0.975)
_RERANK_SUMMARY_KEYS = (
    "reranker_revision",
    "reranker_dtype",
    "rerank_candidates",
    "rerank_batch_size",
    "rerank_device",
)


class OutputConfigError(RuntimeError):
    """The output directory already holds a different run."""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate RAGEngine.answer on a PubMedQA slice. This calls Gemini."
    )
    parser.add_argument("--start", type=int, default=DEFAULT_START, help="First train index (default 200)")
    parser.add_argument(
        "--end",
        type=int,
        default=DEFAULT_END,
        help="Train index stop, exclusive (default 700)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT,
        help="Directory for per_question.jsonl, errors.jsonl, and summary.json",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum questions to attempt this run, including Gemini errors",
    )
    parser.add_argument(
        "--artifacts",
        type=Path,
        default=None,
        help=f"Index directory (default {DEFAULT_ARTIFACT})",
    )
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=None,
        help="Alias of --artifacts",
    )
    parser.add_argument(
        "--reranker",
        choices=("none", "medcpt"),
        default="none",
        help="Optional cross-encoder. none keeps the dense top-k (default)",
    )
    parser.add_argument(
        "--rerank-candidates",
        type=int,
        default=50,
        help="Dense candidates to rerank when --reranker medcpt (default 50)",
    )
    return parser.parse_args(argv)


def check_args(args: argparse.Namespace) -> None:
    if isinstance(args.start, bool) or isinstance(args.end, bool):
        raise ValueError("require 0 <= --start < --end")
    if args.start < 0 or args.end <= args.start:
        raise ValueError("require 0 <= --start < --end")
    if args.limit is not None and (isinstance(args.limit, bool) or args.limit < 1):
        raise ValueError("--limit must be a positive integer")
    if args.reranker not in ("none", "medcpt"):
        raise ValueError("--reranker must be none or medcpt")
    if (
        isinstance(args.rerank_candidates, bool)
        or not isinstance(args.rerank_candidates, int)
        or args.rerank_candidates < 1
    ):
        raise ValueError("--rerank-candidates must be a positive integer")
    if args.reranker == "medcpt" and args.rerank_candidates < EVAL_TOP_K:
        raise ValueError(f"--rerank-candidates must be >= {EVAL_TOP_K}")
    chosen = [path for path in (args.artifacts, args.artifact_dir) if path is not None]
    if len(chosen) == 2 and Path(chosen[0]).resolve() != Path(chosen[1]).resolve():
        raise ValueError("--artifacts and --artifact-dir differ")


def flag_given(argv: list[str], name: str) -> bool:
    prefix = name + "="
    return any(item == name or item.startswith(prefix) for item in argv)


def resolve_artifact(args: argparse.Namespace) -> Path:
    """Use ``--artifacts`` or its alias, otherwise the v1 index."""
    chosen = [path for path in (args.artifacts, args.artifact_dir) if path is not None]
    if not chosen:
        return DEFAULT_ARTIFACT
    return Path(chosen[0])


def _is_default_artifact(path) -> bool:
    return Path(path).resolve() == DEFAULT_ARTIFACT.resolve()


def index_tag(artifact_dir: Path) -> str:
    """Short index name used in the result directory."""
    name = Path(artifact_dir).name
    if name == "pubmedqa-bge-small-v1":
        return "v1"
    prefix = "pubmedqa-bge-small-distractor-"
    if name.startswith(prefix) and name[len(prefix) :].isdigit():
        return "N" + name[len(prefix) :]
    cleaned = "".join(char if char.isalnum() or char in "-_" else "-" for char in name).strip("-")
    return cleaned or "index"


def resolve_out_dir(artifact_dir: Path, reranker: str, out_dir: Path, *, explicit: bool) -> Path:
    """Keep the v1 directory for default none. Otherwise name reranker and index."""
    if explicit:
        return Path(out_dir)
    if reranker == "none" and _is_default_artifact(artifact_dir):
        return DEFAULT_OUT
    tag = index_tag(artifact_dir)
    if reranker == "none":
        name = f"e2e-heldout-exp10-k10-{tag}"
    else:
        name = f"e2e-heldout-exp10-k10-{reranker}-{tag}"
    return ROOT / "results" / name


def _summary_extras(config: dict) -> dict:
    """Keys recorded only when the run is not the default none/v1 slice."""
    extras: dict = {}
    if config.get("reranker") not in (None, "none"):
        extras["reranker"] = config["reranker"]
        for key in _RERANK_SUMMARY_KEYS:
            if key in config:
                extras[key] = config[key]
    if "start" in config or "end" in config:
        start = config.get("start", DEFAULT_START)
        end = config.get("end", DEFAULT_END)
        if start != DEFAULT_START or end != DEFAULT_END:
            extras["start"] = start
            extras["end"] = end
    artifacts = config.get("artifacts")
    if artifacts is not None and not _is_default_artifact(artifacts):
        extras["artifacts"] = str(Path(artifacts).resolve())
    return extras


def _stored_artifacts(stored: dict) -> str:
    if "artifacts" not in stored or stored["artifacts"] is None:
        return str(DEFAULT_ARTIFACT.resolve())
    return str(Path(stored["artifacts"]).resolve())


def _same_run(stored: dict, identity: dict) -> bool:
    if stored.get("model") != identity["model"]:
        return False
    if stored.get("prompt_id") != identity["prompt_id"]:
        return False
    if stored.get("top_k") != identity["top_k"]:
        return False
    if stored.get("min_score") != identity["min_score"]:
        return False
    if stored.get("artifact_manifest_hash") != identity["artifact_manifest_hash"]:
        return False
    if stored.get("reranker", "none") != identity["reranker"]:
        return False
    if int(stored.get("start", DEFAULT_START)) != int(identity["start"]):
        return False
    if int(stored.get("end", DEFAULT_END)) != int(identity["end"]):
        return False
    if _stored_artifacts(stored) != str(Path(identity["artifacts"]).resolve()):
        return False
    if identity["reranker"] != "none":
        for key in ("reranker_revision", "reranker_dtype", "rerank_candidates", "rerank_batch_size"):
            if stored.get(key) != identity[key]:
                return False
    return True


def guard_output_dir(out_dir: Path, identity: dict) -> None:
    """Refuse when the directory already has results for a different config.

    An empty directory is allowed. A matching config is allowed so a run can
    resume. ``rerank_device`` is recorded but not compared.
    """
    out_dir = Path(out_dir)
    present = [out_dir / name for name in (PER_QUESTION_NAME, ERRORS_NAME, SUMMARY_NAME) if (out_dir / name).is_file()]
    if not present:
        return
    summary_path = out_dir / SUMMARY_NAME
    if not summary_path.is_file():
        raise OutputConfigError(
            f"{out_dir} already has result files but no {SUMMARY_NAME}; refusing to run"
        )
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise OutputConfigError(f"{summary_path} is not JSON; refusing to run") from exc
    stored = summary.get("config") if isinstance(summary, dict) else None
    if not isinstance(stored, dict):
        raise OutputConfigError(f"{summary_path} has no config; refusing to run")
    if not _same_run(stored, identity):
        raise OutputConfigError(
            f"{out_dir} already has results for a different config; refusing to run"
        )


def manifest_sha256(artifact_dir: Path) -> str:
    """SHA-256 hex digest of the raw ``manifest.json`` bytes."""
    path = Path(artifact_dir) / "manifest.json"
    return hashlib.sha256(path.read_bytes()).hexdigest()


def wilson_interval(correct: int, n: int) -> dict[str, float | str]:
    """Wilson score interval for ``correct`` successes in ``n`` trials at 95%."""
    if isinstance(correct, bool) or isinstance(n, bool):
        raise ValueError("correct and n must be integers")
    if not isinstance(correct, int) or not isinstance(n, int) or n < 1:
        raise ValueError("n must be a positive integer")
    if correct < 0 or correct > n:
        raise ValueError("correct must be between 0 and n")
    z = Z_95
    proportion = correct / n
    z2 = z * z
    denominator = 1.0 + z2 / n
    center = (proportion + z2 / (2.0 * n)) / denominator
    margin = (
        z
        * math.sqrt((proportion * (1.0 - proportion) + z2 / (4.0 * n)) / n)
        / denominator
    )
    low = center - margin
    high = center + margin
    if correct == 0:
        low = 0.0
    if correct == n:
        high = 1.0
    return {
        "method": "wilson",
        "level": 0.95,
        "low": min(max(low, 0.0), 1.0),
        "high": min(max(high, 0.0), 1.0),
    }


def _prediction_columns(preds: list[str]) -> list[str]:
    """Gold labels, then the two non-answers, then any other prediction."""
    extras = sorted(set(preds).difference(GOLD_LABELS).difference(NON_ANSWER_LABELS))
    return list(GOLD_LABELS) + list(NON_ANSWER_LABELS) + extras


def _prf(golds: list[str], preds: list[str], label: str) -> dict[str, float | int]:
    tp = sum(gold == label and pred == label for gold, pred in zip(golds, preds))
    fp = sum(gold != label and pred == label for gold, pred in zip(golds, preds))
    fn = sum(gold == label and pred != label for gold, pred in zip(golds, preds))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if precision + recall else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "support": tp + fn,
    }


def build_summary(rows: list[dict], config: dict) -> dict:
    """Score every stored row. Non-answers stay in ``n`` and out of macro-F1."""
    golds = [str(row["gold"]) for row in rows]
    preds = [str(row["pred"]) for row in rows]
    n = len(rows)
    correct = sum(gold == pred for gold, pred in zip(golds, preds))
    per_label = {label: _prf(golds, preds, label) for label in GOLD_LABELS} if n else {}
    row_labels = list(GOLD_LABELS)
    column_labels = _prediction_columns(preds)
    matrix = [
        [
            sum(gold == row_label and pred == column_label for gold, pred in zip(golds, preds))
            for column_label in column_labels
        ]
        for row_label in row_labels
    ]
    parse_fail = sum(pred == "parse_fail" for pred in preds)
    out_of_scope = sum(pred == "out_of_scope" for pred in preds)
    answered = [(gold, pred) for gold, pred in zip(golds, preds) if pred in GOLD_LABELS]
    answered_correct = sum(gold == pred for gold, pred in answered)
    summary = {
        "n": n,
        "correct": correct,
        "accuracy": (correct / n) if n else None,
        "accuracy_ci95": wilson_interval(correct, n) if n else None,
        "coverage": ((n - out_of_scope - parse_fail) / n) if n else None,
        "accuracy_on_answered": (answered_correct / len(answered)) if answered else None,
        "macro_f1": (
            sum(per_label[label]["f1"] for label in GOLD_LABELS) / len(GOLD_LABELS)
        ) if n else None,
        "per_label": per_label,
        "confusion_matrix": {
            "row_labels": row_labels,
            "column_labels": column_labels,
            "matrix": matrix,
        },
        "parse_fail": parse_fail,
        "out_of_scope": out_of_scope,
        "config": {
            "model": config["model"],
            "prompt_id": config["prompt_id"],
            "top_k": config["top_k"],
            "min_score": config["min_score"],
            "artifact_manifest_hash": config["artifact_manifest_hash"],
            "artifact_manifest_hash_algorithm": "sha256",
            **_summary_extras(config),
        },
        "scoring": {
            "accuracy": "pred == gold over every stored question; out_of_scope and parse_fail remain in n",
            "coverage": "(n - out_of_scope - parse_fail) / n",
            "accuracy_on_answered": "pred == gold among predictions that are yes, no, or maybe",
            "macro_f1": "unweighted mean of F1 for yes, no, and maybe; a non-answer is a false negative for its gold label",
            "confusion_matrix": "rows are gold yes/no/maybe; columns are those labels plus parse_fail and out_of_scope",
            "interval": "Wilson score interval at 95%",
            "rows": "every line in per_question.jsonl",
        },
    }
    return summary


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    seen: set[int] = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"{path} line {line_number} is not JSON") from exc
        if not isinstance(row, dict) or "index" not in row:
            raise RuntimeError(f"{path} line {line_number} is missing index")
        index = row["index"]
        if isinstance(index, bool) or not isinstance(index, int):
            raise RuntimeError(f"{path} line {line_number} index is not an integer")
        if index in seen:
            raise RuntimeError(f"{path} duplicate index {index}")
        seen.add(index)
        rows.append(row)
    return rows


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def write_summary(per_path: Path, summary_path: Path, config: dict) -> dict:
    summary = build_summary(read_jsonl(per_path), config)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = summary_path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, summary_path)
    return summary


def result_row(example: dict, result: dict) -> dict:
    label = result.get("label")
    if not isinstance(label, str) or not label:
        raise RuntimeError(f"answer() for index {example['index']} returned no label")
    if "top1_score" in result and result["top1_score"] is not None:
        top1_score = float(result["top1_score"])
    else:
        evidence = result.get("evidence") or []
        if not evidence or "score" not in evidence[0]:
            raise RuntimeError(f"answer() for index {example['index']} has no top-1 score")
        top1_score = float(evidence[0]["score"])
    sources = result.get("sources")
    if not isinstance(sources, list):
        raise RuntimeError(f"answer() for index {example['index']} sources must be a list")
    raw_response = result.get("raw_response")
    if not isinstance(raw_response, str):
        raise RuntimeError(f"answer() for index {example['index']} raw_response must be a string")
    row = {
        "index": example["index"],
        "pubid": example["pubid"],
        "question": example["question"],
        "gold": example["gold"],
        "pred": label,
        "raw_response": raw_response,
        "top1_score": top1_score,
        "sources": sources,
        "latency": float(result["latency_seconds"]),
        "generation_seconds": float(result["generation_seconds"]),
    }
    rerank = result.get("rerank")
    if isinstance(rerank, dict):
        row["rerank_ms"] = float(rerank["ms"])
        row["dense_ranks"] = [int(rank) for rank in rerank["dense_ranks"]]
        row["rerank_ranks"] = [int(rank) for rank in rerank["ranks"]]
    return row


def run_questions(examples: list[dict], engine, out_dir: Path, *, limit: int | None, config: dict) -> dict:
    """Answer pending examples and refresh ``summary.json`` from the whole file."""
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
        raise ValueError("limit must be a positive integer")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    per_path = out_dir / PER_QUESTION_NAME
    error_path = out_dir / ERRORS_NAME
    summary_path = out_dir / SUMMARY_NAME
    done = {row["index"] for row in read_jsonl(per_path)}
    pending = [example for example in examples if example["index"] not in done]
    if limit is not None:
        pending = pending[:limit]
    print(
        f"pending {len(pending)} already_done {len(done)} limit {limit if limit is not None else 'all'}",
        flush=True,
    )
    streak = 0
    stopped = False
    attempted = 0
    try:
        for example in pending:
            try:
                result = engine.answer(example["question"])
            except GeminiRequestError as exc:
                append_jsonl(
                    error_path,
                    {
                        "index": example["index"],
                        "pubid": example["pubid"],
                        "question": example["question"],
                        "kind": exc.kind,
                    },
                )
                attempted += 1
                print(f"error index={example['index']} kind={exc.kind}", flush=True)
                if exc.kind == "rate_limit":
                    streak += 1
                    if streak >= RATE_LIMIT_STREAK_LIMIT:
                        stopped = True
                        print(
                            f"stopped after {RATE_LIMIT_STREAK_LIMIT} consecutive rate_limit errors",
                            flush=True,
                        )
                        break
                else:
                    streak = 0
                continue
            streak = 0
            row = result_row(example, result)
            append_jsonl(per_path, row)
            attempted += 1
            message = (
                f"index={row['index']} gold={row['gold']} pred={row['pred']} "
                f"top1={row['top1_score']:.4f} latency={row['latency']:.3f}"
            )
            if "rerank_ms" in row:
                message += (
                    f" rerank_ms={row['rerank_ms']:.1f}"
                    f" dense_ranks={row['dense_ranks']} rerank_ranks={row['rerank_ranks']}"
                )
            print(message, flush=True)
    finally:
        summary = write_summary(per_path, summary_path, config)
    if summary["n"]:
        answered = summary["accuracy_on_answered"]
        answered_text = "none" if answered is None else f"{answered:.4f}"
        print(
            f"n={summary['n']} accuracy={summary['accuracy']:.4f} "
            f"coverage={summary['coverage']:.4f} accuracy_on_answered={answered_text} "
            f"macro_f1={summary['macro_f1']:.4f} "
            f"parse_fail={summary['parse_fail']} out_of_scope={summary['out_of_scope']}",
            flush=True,
        )
    else:
        print("n=0", flush=True)
    print(summary_path, flush=True)
    return {
        "stopped": stopped,
        "attempted": attempted,
        "summary": summary,
        "per_question": per_path,
        "errors": error_path,
    }


def _json_pubid(value):
    from numbers import Integral

    if isinstance(value, bool) or not isinstance(value, Integral):
        return value
    return int(value)


def labeled_question_source(manifest: dict) -> dict:
    """Return the labeled-question coordinates stored in an index manifest.

    The v1 manifest keeps them under ``dataset``. A distractor manifest keeps
    the same labeled split under ``base``. ``distractor`` describes extra
    passages and is not the question source.
    """
    if not isinstance(manifest, dict):
        raise RuntimeError("manifest is not an object")
    dataset = manifest.get("dataset")
    if isinstance(dataset, dict):
        block = dataset
        id_key = "id"
    else:
        base = manifest.get("base")
        if not isinstance(base, dict):
            raise RuntimeError("manifest is missing dataset")
        block = base
        id_key = "dataset_id"
    source = {
        "id": block.get(id_key),
        "config": block.get("config"),
        "split": block.get("split"),
        "requested_revision": block.get("requested_revision"),
    }
    for key, value in source.items():
        if not isinstance(value, str) or not value.strip():
            raise RuntimeError(f"manifest question source {key} is missing")
    return source


def load_examples(artifact_dir: Path, start: int, end: int) -> list[dict]:
    """Train rows ``[start, end)`` at the manifest dataset revision."""
    from datasets import load_dataset

    manifest = json.loads((Path(artifact_dir) / "manifest.json").read_text(encoding="utf-8"))
    source = labeled_question_source(manifest)
    dataset = load_dataset(
        source["id"],
        source["config"],
        revision=source["requested_revision"],
    )
    split_name = source["split"]
    if split_name not in dataset:
        raise KeyError(f"split {split_name!r} is not in the loaded dataset")
    train = dataset[split_name]
    if len(train) < end:
        raise RuntimeError(f"train split has {len(train)} rows, requested end {end}")
    selected = train.select(range(start, end))
    examples = []
    for offset, row in enumerate(selected):
        index = start + offset
        question = row["question"]
        if not isinstance(question, str) or not question.strip():
            raise RuntimeError(f"train index {index} has an empty question")
        gold = str(row["final_decision"]).strip().lower()
        if gold not in ("yes", "no", "maybe"):
            raise RuntimeError(f"train index {index} has unexpected gold {gold!r}")
        examples.append(
            {
                "index": index,
                "pubid": _json_pubid(row["pubid"]),
                "question": question,
                "gold": gold,
            }
        )
    return examples


def _ensure_api_key() -> None:
    """Load a local ``.env`` without overriding the process environment."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        pass
    else:
        load_dotenv(ROOT / ".env", override=False)
    from rag.gemini import require_api_key

    require_api_key(os.environ)


def evaluate(
    artifact_dir: Path,
    out_dir: Path,
    *,
    start: int,
    end: int,
    limit: int | None,
    reranker: str = "none",
    rerank_candidates: int = 50,
) -> dict:
    """Load the index and call ``RAGEngine.answer`` on the slice."""
    from rag.engine import DEFAULT_MIN_SCORE, RAGConfig, RAGEngine

    prepared = RAGConfig(
        artifact_dir=artifact_dir,
        device="cuda",
        top_k=EVAL_TOP_K,
        min_score=DEFAULT_MIN_SCORE,
        reranker=reranker,
        rerank_candidates=rerank_candidates,
    )
    identity = {
        "model": prepared.generation_model,
        "prompt_id": prepared.prompt_id,
        "top_k": prepared.top_k,
        "min_score": prepared.min_score,
        "artifact_manifest_hash": manifest_sha256(artifact_dir),
        "reranker": prepared.reranker,
        "start": start,
        "end": end,
        "artifacts": str(Path(artifact_dir).resolve()),
    }
    if prepared.reranker != "none":
        from rag.rerank import DEFAULT_BATCH_SIZE, MEDCPT_REVISION

        identity["reranker_revision"] = MEDCPT_REVISION
        identity["reranker_dtype"] = "float32"
        identity["rerank_candidates"] = prepared.rerank_candidates
        identity["rerank_batch_size"] = DEFAULT_BATCH_SIZE
        identity["rerank_device"] = prepared.device
    guard_output_dir(out_dir, identity)

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; refusing to run end-to-end on CPU")
    _ensure_api_key()
    examples = load_examples(artifact_dir, start, end)
    engine = RAGEngine(prepared)
    engine.load_resources()
    if prepared.reranker != "none":
        info = engine.reranker_info()
        if info is None:
            raise RuntimeError("medcpt reranker did not load")
        if info["revision"] != identity["reranker_revision"]:
            raise RuntimeError(
                f"MedCPT revision {info['revision']} != pinned {identity['reranker_revision']}"
            )
        if info["dtype"] != "float32":
            raise RuntimeError(f"MedCPT dtype is {info['dtype']}, expected float32")
        identity["rerank_device"] = info["device"]
        identity["rerank_batch_size"] = info["batch_size"]
    print(
        f"slice [{start}, {end}) model={identity['model']} prompt={identity['prompt_id']} "
        f"reranker={prepared.reranker}",
        flush=True,
    )
    return run_questions(examples, engine, out_dir, limit=limit, config=identity)


def main(argv: list[str] | None = None) -> int:
    import sys

    argv_list = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(argv_list)
    try:
        check_args(args)
        artifact = resolve_artifact(args)
        out_dir = resolve_out_dir(
            artifact,
            args.reranker,
            args.out_dir,
            explicit=flag_given(argv_list, "--out-dir"),
        )
    except ValueError as exc:
        print(exc, flush=True)
        return 2
    try:
        result = evaluate(
            artifact,
            out_dir,
            start=args.start,
            end=args.end,
            limit=args.limit,
            reranker=args.reranker,
            rerank_candidates=args.rerank_candidates,
        )
    except OutputConfigError as exc:
        print(exc, flush=True)
        return 2
    if result["stopped"]:
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
