"""Offline reproduction of the v3 and v3.1 tables.

Run from the repository root::

    python -m scripts.analysis.run --cache-dir PATH

``--cache-dir`` or ``PUBMEDQA_ANALYSIS_CACHE`` is required. The default
reads the cache and does not score MedCPT. ``--score-medcpt`` rebuilds the
chunk lists from the local index and the cached cross-encoder. It does not
call Gemini. An output directory that already exists is refused.
"""

from __future__ import annotations

if __name__ == "__main__" and __package__ in (None, ""):
    raise SystemExit("Run this as: python -m scripts.analysis.run")

import argparse
import json
from datetime import date
from pathlib import Path

from scripts.analysis.coverage import analyze_slice, assemble
from scripts.analysis.io import (
    AnalysisIOError,
    cache_files,
    git_provenance,
    prepare_output_dir,
    read_jsonl,
    repo_root,
    resolve_cache_dir,
    sha256_file,
    write_json,
)
from scripts.analysis.reconstruct import (
    SPOTLIGHT_INDEXES,
    ChunkCatalog,
    ReconstructionError,
    check_against_e2e,
    index_rows,
)
from scripts.analysis.stats import BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED, Z_95

V31_EXCLUDED = (600, 609, 697)
HELD_OUT = (200, 700)
DEV = (0, 200)

E2E_RELATIVE = {
    "v1": Path("results") / "e2e-heldout-exp10-k10" / "per_question.jsonl",
    "dense": Path("results") / "e2e-heldout-exp10-k10-N50000" / "per_question.jsonl",
    "medcpt": Path("results") / "e2e-heldout-exp10-k10-medcpt-N50000" / "per_question.jsonl",
}
V1_ARTIFACT = Path("artifacts") / "pubmedqa-bge-small-v1"
DIST_ARTIFACT = Path("artifacts") / "pubmedqa-bge-small-distractor-50000"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Directory that contains data/review2 and data/review3. No default path.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="New results directory. Default: results/analysis-heldout-YYYYMMDD",
    )
    parser.add_argument(
        "--date",
        default=None,
        help="YYYYMMDD used in the default output directory name. Default: today.",
    )
    parser.add_argument(
        "--score-medcpt",
        action="store_true",
        help="Rebuild dense lists and MedCPT logits from the local cached model. Does not call Gemini.",
    )
    parser.add_argument(
        "--reuse-cache",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Read recon_raw, v1 logits, and the dev cache. This is the default.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    root = repo_root()
    cache_dir = resolve_cache_dir(args.cache_dir)
    out_dir = _output_dir(root, args)
    if out_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing analysis output: {out_dir}")
    if args.score_medcpt:
        raw_rows, logit_rows, dev_rows = _score_medcpt(root)
        cache_paths: dict[str, Path] = {}
        reused = False
    elif args.reuse_cache:
        cache_paths = cache_files(cache_dir)
        raw_rows = read_jsonl(cache_paths["recon_raw"])
        logit_rows = read_jsonl(cache_paths["v1_medcpt_logits"])
        dev_rows = read_jsonl(cache_paths["recon_dev"])
        reused = True
    else:
        raise AnalysisIOError("pass --reuse-cache or --score-medcpt")

    inputs = _input_paths(root)
    for label, path in inputs.items():
        if not path.is_file():
            raise AnalysisIOError(f"missing input {label}: {path}")
    e2e = {run: index_rows(read_jsonl(path), run) for run, path in _e2e_paths(root).items()}
    raw = index_rows(raw_rows, "recon_raw")
    logits = index_rows(logit_rows, "v1_medcpt_logits")
    dev = index_rows(dev_rows, "recon_dev")
    common = sorted(set(e2e["v1"]) & set(e2e["dense"]) & set(e2e["medcpt"]) & set(raw))
    missing_logits = [index for index in common if index not in logits]
    if missing_logits:
        raise ReconstructionError(f"v1 MedCPT logits are missing indexes {missing_logits[:20]}")
    if sorted(dev) != list(range(*DEV)):
        raise ReconstructionError(f"dev cache does not cover indexes {DEV[0]}..{DEV[1] - 1}")
    v1_catalog = ChunkCatalog.from_rows(read_jsonl(inputs["metadata_v1"]))
    dist_catalog = ChunkCatalog.from_rows(read_jsonl(inputs["metadata_dist"]))
    reconstruction = check_against_e2e(e2e, raw)
    questions = assemble(common, e2e, raw, logits, v1_catalog, dist_catalog)
    dev_list = [dev[index] for index in range(*DEV)]
    excluded = [index for index in V31_EXCLUDED if index in set(common)]
    slices = {
        "n500": questions,
        "v31_drop_600_609_697": [question for question in questions if question["index"] not in set(V31_EXCLUDED)],
    }
    analyzed = {
        name: analyze_slice(rows, dist_catalog, dev_rows=dev_list)
        for name, rows in slices.items()
    }
    git = git_provenance(root)
    provenance = {
        "git_head": git["head"],
        "git_branch": git["branch"],
        "cache_dir": str(cache_dir),
        "reused_cache": reused,
        "scored_medcpt": bool(args.score_medcpt),
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "wilson_z": Z_95,
        "wilson_note": (
            "Z = 1.959964 is the four-decimal normal 97.5% quantile used by the "
            "v3 scripts. eval_e2e.wilson_interval keeps the unrounded quantile."
        ),
        "input_paths": {label: str(path.resolve()) for label, path in inputs.items()},
        "input_sha256": {label: sha256_file(path) for label, path in inputs.items()},
        "cache_sha256": {label: sha256_file(path) for label, path in cache_paths.items()},
        "v31_excluded_present": excluded,
    }
    summary = {
        "provenance": provenance,
        "reconstruction": reconstruction,
        "slices": {
            name: {"n": report["n"], "headline": report["headline"]} for name, report in analyzed.items()
        },
    }
    prepare_output_dir(out_dir)
    write_json(out_dir / "summary.json", summary)
    write_json(out_dir / "analysis.json", {"provenance": provenance, "slices": analyzed})
    print(json.dumps(summary["slices"], ensure_ascii=False, indent=2))
    print(f"wrote {out_dir}")
    return 0


def _output_dir(root: Path, args: argparse.Namespace) -> Path:
    if args.out_dir is not None:
        return Path(args.out_dir)
    day = args.date or date.today().strftime("%Y%m%d")
    if len(day) != 8 or not day.isdigit():
        raise AnalysisIOError(f"--date must be YYYYMMDD, got {day!r}")
    return root / "results" / f"analysis-heldout-{day}"


def _e2e_paths(root: Path) -> dict[str, Path]:
    return {run: root / relative for run, relative in E2E_RELATIVE.items()}


def _input_paths(root: Path) -> dict[str, Path]:
    paths = {f"e2e_{run}": path for run, path in _e2e_paths(root).items()}
    paths["manifest_v1"] = root / V1_ARTIFACT / "manifest.json"
    paths["metadata_v1"] = root / V1_ARTIFACT / "metadata.jsonl"
    paths["manifest_dist"] = root / DIST_ARTIFACT / "manifest.json"
    paths["metadata_dist"] = root / DIST_ARTIFACT / "metadata.jsonl"
    return paths


def _score_medcpt(root: Path):
    """Rebuild the cache from the local bge index and cached MedCPT weights."""
    from rag.engine import RAGConfig, RAGEngine
    from rag.rerank import MEDCPT_REVISION

    from scripts.analysis.io import load_labeled_examples

    v1_dir = root / V1_ARTIFACT
    dist_dir = root / DIST_ARTIFACT
    heldout = load_labeled_examples(dist_dir, *HELD_OUT)
    dev = load_labeled_examples(dist_dir, *DEV)
    dense_engine = RAGEngine(RAGConfig(artifact_dir=v1_dir, device="cuda", top_k=10, reranker="none"))
    dense_engine.load_resources()
    medcpt_engine = RAGEngine(
        RAGConfig(artifact_dir=dist_dir, device="cuda", top_k=10, reranker="medcpt", rerank_candidates=50)
    )
    medcpt_engine.load_resources()
    info = medcpt_engine.reranker_info()
    if info is None or info["revision"] != MEDCPT_REVISION or info["dtype"] != "float32":
        raise ReconstructionError(f"MedCPT reranker info {info} does not match the pinned fp32 revision")
    reranker = medcpt_engine._ensure_reranker()
    raw_rows = []
    logit_rows = []
    for offset, example in enumerate(heldout, start=1):
        question = example["question"]
        v1_hits = dense_engine._dense_hits(question)
        dist_hits = medcpt_engine._dense_hits(question)
        scored = reranker.rerank(question, [hit.text for hit in dist_hits])
        order = [int(position) for position in scored["order"]]
        if sorted(order) != list(range(len(dist_hits))):
            raise ReconstructionError(f"invalid MedCPT order at index {example['index']}")
        v1_scored = reranker.rerank(question, [hit.text for hit in v1_hits])
        raw_rows.append(
            {
                "index": example["index"],
                "pubid": example["pubid"],
                "gold": example["gold"],
                "v1_chunk_ids": [hit.chunk_id for hit in v1_hits],
                "v1_pubids": [hit.pubid for hit in v1_hits],
                "v1_scores": [hit.score for hit in v1_hits],
                "d50_chunk_ids": [hit.chunk_id for hit in dist_hits],
                "d50_pubids": [hit.pubid for hit in dist_hits],
                "d50_scores": [hit.score for hit in dist_hits],
                "medcpt_order": order,
                "medcpt_logits": scored["scores"],
            }
        )
        logit_rows.append(
            {
                "index": example["index"],
                "v1_chunk_ids": [hit.chunk_id for hit in v1_hits],
                "v1_medcpt_logits": v1_scored["scores"],
            }
        )
        if offset == 1 or offset % 25 == 0 or offset == len(heldout):
            print(f"score held-out {offset}/{len(heldout)}", flush=True)
    dev_rows = []
    for offset, example in enumerate(dev, start=1):
        dist_hits = medcpt_engine._dense_hits(example["question"])
        scored = reranker.rerank(example["question"], [hit.text for hit in dist_hits])
        order = [int(position) for position in scored["order"]]
        dev_rows.append(
            {
                "index": example["index"],
                "pubid": example["pubid"],
                "gold": example["gold"],
                "d50_chunk_ids": [hit.chunk_id for hit in dist_hits],
                "d50_scores": [hit.score for hit in dist_hits],
                "medcpt_order": order,
                "medcpt_logits": scored["scores"],
            }
        )
        if offset == 1 or offset % 25 == 0 or offset == len(dev):
            print(f"score dev {offset}/{len(dev)}", flush=True)
    return raw_rows, logit_rows, dev_rows


if __name__ == "__main__":
    raise SystemExit(main())
