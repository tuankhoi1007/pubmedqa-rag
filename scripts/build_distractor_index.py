"""Build a PubMedQA index that keeps the v1 chunks and appends distractors.

The first 3358 vectors are copied with ``IndexFlatIP.reconstruct_n``. They are
not embedded again. Distractor abstracts come from ``pqa_artificial`` at the
dataset revision recorded in the v1 manifest. Labeled pubids are removed, each
remaining pubid keeps its first train row, and ``numpy`` Generator seed 42
picks N of those rows. The picked positions are sorted, so chunk order follows
artificial train order.

N=0 writes only the copied v1 chunks. N>0 is refused until
``results/retrieval-distractor-N0/summary.json`` shows the v1 dense metrics.
This script does not call Gemini and does not write into the v1 directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import time
from numbers import Integral
from pathlib import Path

import numpy as np

import build_index
from rag.embedding import (
    DTYPE,
    INDEX_TYPE,
    METRIC,
    MODEL_ID,
    NORMALIZATION,
    POOLING,
    embed_texts,
)

DATASET_ID = build_index.DATASET_ID
LABELED_CONFIG = "pqa_labeled"
ARTIFICIAL_CONFIG = "pqa_artificial"
SPLIT = "train"
SEED = 42
EXPECTED_BASE_CHUNKS = 3358
EXPECTED_DATASET_REVISION = "9001f2853fb87cab8d220904e0de81ac6973b318"
EXPECTED_MODEL_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
DEFAULT_SANITY_SUMMARY = Path("results") / "retrieval-distractor-N0" / "summary.json"
BUILD_STATS_NAME = "build_stats.json"


def refuse_output_dir(base_dir: Path, out_dir: Path) -> None:
    """Refuse an output path that is the v1 directory or a folder inside it."""
    base = Path(base_dir).resolve()
    out = Path(out_dir).resolve()
    if out == base or base in out.parents:
        raise RuntimeError(f"refusing to write into the v1 artifact directory: {out}")


def _as_pubid(value, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{label} pubid must be an integer")
    return int(value)


def collapse_artificial(pubids, labeled_pubids) -> tuple[list[int], dict[str, int]]:
    """Return eligible artificial row indices and the two exclusion counts.

    A row whose pubid is in ``labeled_pubids`` is excluded. The count is the
    number of distinct labeled pubids that appear, not the number of rows.
    Each other pubid keeps its first train row. Later rows of that pubid
    increment ``artificial_duplicate_rows_dropped``.
    """
    labeled = {_as_pubid(pubid, "labeled") for pubid in labeled_pubids}
    found: set[int] = set()
    seen: set[int] = set()
    eligible: list[int] = []
    duplicates = 0
    for index, raw in enumerate(pubids):
        pubid = _as_pubid(raw, "artificial")
        if pubid in labeled:
            found.add(pubid)
            continue
        if pubid in seen:
            duplicates += 1
            continue
        seen.add(pubid)
        eligible.append(index)
    return eligible, {
        "labeled_pubids_found_in_artificial": len(found),
        "artificial_duplicate_rows_dropped": duplicates,
    }


def sample_positions(n_eligible: int, n: int, seed: int = SEED) -> list[int]:
    """Pick ``n`` positions into the eligible list, then sort them."""
    if isinstance(n, bool) or not isinstance(n, Integral) or int(n) < 0:
        raise ValueError("n must be a non-negative integer")
    if isinstance(seed, bool) or not isinstance(seed, Integral):
        raise ValueError("seed must be an integer")
    if isinstance(n_eligible, bool) or not isinstance(n_eligible, Integral) or int(n_eligible) < 0:
        raise ValueError("n_eligible must be a non-negative integer")
    n = int(n)
    n_eligible = int(n_eligible)
    if n == 0:
        return []
    if n > n_eligible:
        raise ValueError(f"need {n} abstracts, only {n_eligible} eligible")
    rng = np.random.default_rng(int(seed))
    chosen = np.sort(rng.choice(n_eligible, size=n, replace=False))
    return [int(index) for index in chosen]


def chosen_row_indices(eligible: list[int], n: int, seed: int = SEED) -> list[int]:
    """Map sorted sample positions back to artificial train-row indices."""
    return [eligible[index] for index in sample_positions(len(eligible), n, seed)]


def prefix_records(base_rows: list[dict]) -> list[dict]:
    records = []
    for row in base_rows:
        text = row["text"]
        if not isinstance(text, str):
            raise TypeError("base chunk text must be a str")
        records.append({"pubid": _as_pubid(row["pubid"], "base"), "text": text})
    return records


def chunk_examples(examples) -> list[dict]:
    """Chunk with ``build_index.iter_chunks``: example order, then context order."""
    return [
        {"pubid": _as_pubid(pubid, "distractor"), "text": text}
        for pubid, text in build_index.iter_chunks(examples)
    ]


def combine_vectors(base_vectors: np.ndarray, extra_vectors: np.ndarray | None) -> np.ndarray:
    """Keep the copied base matrix first and append distractor vectors."""
    base = np.ascontiguousarray(base_vectors, dtype=np.float32)
    if base.ndim != 2 or base.shape[0] == 0 or base.shape[1] == 0:
        raise ValueError("base vectors must have shape (n, d) with n and d > 0")
    if extra_vectors is None or len(extra_vectors) == 0:
        return base
    extra = np.ascontiguousarray(extra_vectors, dtype=np.float32)
    if extra.ndim != 2 or extra.shape[1] != base.shape[1]:
        raise ValueError("extra vectors dimension does not match the base index")
    return np.concatenate([base, extra], axis=0)


def bm25_tokenizer_record() -> dict:
    """Describe the notebook BM25 tokenizer. The index itself does not use it."""
    path = Path(__file__).with_name("nltk_english_stopwords.txt")
    words = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(words) != len(set(words)):
        raise RuntimeError("stopword list has duplicate entries")
    return {
        "class": "BM25Okapi",
        "k1": 1.5,
        "b": 0.75,
        "epsilon": 0.25,
        "tokenizer": "rag.core.clean_and_tokenize",
        "steps": ["lowercase", "strip punctuation", "split on whitespace", "drop stopwords"],
        "lowercase": True,
        "strip_punctuation": True,
        "punctuation": "string.punctuation",
        "split": "whitespace",
        "stopword_source": "scripts/nltk_english_stopwords.txt",
        "stopword_count": len(words),
    }


def assemble_distractor_manifest(
    *,
    dataset_revision: str,
    model_revision: str,
    base_chunks: int,
    base_manifest_sha256: str,
    n_abstracts: int,
    seed: int,
    counts: dict[str, int],
    distractor_chunks: int,
    dimension: int,
    truncation: dict,
    library_versions: dict[str, str],
) -> dict:
    if not dataset_revision or not model_revision or not base_manifest_sha256:
        raise ValueError("revisions and the base manifest hash are required")
    if base_chunks < 1 or dimension < 1 or n_abstracts < 0 or distractor_chunks < 0:
        raise ValueError("chunk counts must be non-negative and the base must be non-empty")
    for key in (
        "labeled_pubids_found_in_artificial",
        "artificial_duplicate_rows_dropped",
    ):
        value = counts[key]
        if isinstance(value, bool) or not isinstance(value, Integral) or int(value) < 0:
            raise ValueError(f"{key} must be a non-negative integer")
    return {
        "base": {
            "dataset_id": DATASET_ID,
            "config": LABELED_CONFIG,
            "split": SPLIT,
            "requested_revision": dataset_revision,
            "num_chunks": base_chunks,
            "manifest_sha256": base_manifest_sha256,
        },
        "distractor": {
            "dataset_id": DATASET_ID,
            "config": ARTIFICIAL_CONFIG,
            "split": SPLIT,
            "requested_revision": dataset_revision,
            "n_abstracts": n_abstracts,
            "seed": seed,
            "sample_order": "eligible train order, sampled positions sorted",
            "labeled_pubids_found_in_artificial": int(
                counts["labeled_pubids_found_in_artificial"]
            ),
            "artificial_duplicate_rows_dropped": int(
                counts["artificial_duplicate_rows_dropped"]
            ),
            "num_chunks": distractor_chunks,
            "count_rules": {
                "labeled_pubids_found_in_artificial": (
                    "distinct pqa_labeled pubids that occur at least once in "
                    "pqa_artificial; every row with those pubids is excluded"
                ),
                "artificial_duplicate_rows_dropped": (
                    "non-labeled rows skipped because that pubid was already kept, "
                    "walking pqa_artificial in train order"
                ),
            },
        },
        "model": {"id": MODEL_ID, "requested_revision": model_revision},
        "pooling": POOLING,
        "normalization": NORMALIZATION,
        "metric": METRIC,
        "index": INDEX_TYPE,
        "dtype": DTYPE,
        "dimension": dimension,
        "num_chunks": base_chunks + distractor_chunks,
        "truncation": truncation,
        "library_versions": library_versions,
        "bm25": bm25_tokenizer_record(),
        "vectors": (
            "base rows copied with IndexFlatIP.reconstruct_n; "
            "distractor rows embedded with embed_texts"
        ),
    }


def materialize(out_dir, base_vectors, base_rows, extra_records, extra_vectors, manifest):
    """Write one distractor artifact. The base directory is not an argument."""
    records = prefix_records(base_rows) + list(extra_records)
    vectors = combine_vectors(base_vectors, extra_vectors)
    if len(records) != vectors.shape[0]:
        raise ValueError("records and vectors differ in length")
    if not np.array_equal(
        vectors[: len(base_rows)],
        np.ascontiguousarray(base_vectors, dtype=np.float32),
    ):
        raise RuntimeError("base vectors changed before save")
    return build_index.save_artifacts(out_dir, vectors, records, manifest)


def write_build_stats(out_dir: Path, embed_seconds: float, resources: dict | None = None) -> Path:
    out_dir = Path(out_dir)
    path = out_dir / BUILD_STATS_NAME
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    if isinstance(embed_seconds, bool) or not isinstance(embed_seconds, (int, float)):
        raise TypeError("embed_seconds must be a number")
    if embed_seconds < 0:
        raise ValueError("embed_seconds must be non-negative")
    body = {"embed_seconds": embed_seconds}
    if resources:
        body["resources"] = resources
    payload = json.dumps(body, indent=2) + "\n"
    with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
        tmp_path = Path(tmp) / BUILD_STATS_NAME
        tmp_path.write_text(payload, encoding="utf-8")
        os.replace(tmp_path, path)
    return path


def _check_base_manifest(manifest: dict) -> None:
    dataset = manifest.get("dataset")
    model = manifest.get("model")
    if not isinstance(dataset, dict) or not isinstance(model, dict):
        raise RuntimeError("v1 manifest is missing dataset or model")
    expected_dataset = {"id": DATASET_ID, "config": LABELED_CONFIG, "split": SPLIT}
    for key, expected in expected_dataset.items():
        if dataset.get(key) != expected:
            raise RuntimeError(f"v1 dataset.{key}={dataset.get(key)!r}, expected {expected!r}")
    if dataset.get("requested_revision") != EXPECTED_DATASET_REVISION:
        raise RuntimeError(
            "v1 dataset revision "
            f"{dataset.get('requested_revision')!r} != {EXPECTED_DATASET_REVISION}"
        )
    if model.get("id") != MODEL_ID or model.get("requested_revision") != EXPECTED_MODEL_REVISION:
        raise RuntimeError(
            f"v1 model {model.get('id')!r} {model.get('requested_revision')!r} "
            f"!= {MODEL_ID} {EXPECTED_MODEL_REVISION}"
        )
    for key, expected in (
        ("pooling", POOLING),
        ("normalization", NORMALIZATION),
        ("metric", METRIC),
        ("index", INDEX_TYPE),
        ("dtype", DTYPE),
    ):
        if manifest.get(key) != expected:
            raise RuntimeError(f"v1 manifest {key}={manifest.get(key)!r}, expected {expected!r}")
    if manifest.get("num_chunks") != EXPECTED_BASE_CHUNKS:
        raise RuntimeError(
            f"v1 num_chunks={manifest.get('num_chunks')!r}, expected {EXPECTED_BASE_CHUNKS}"
        )
    if manifest.get("dimension") != 384:
        raise RuntimeError(f"v1 dimension={manifest.get('dimension')!r}, expected 384")
    truncation = manifest.get("truncation")
    if not isinstance(truncation, dict):
        raise RuntimeError("v1 manifest is missing truncation")


def load_base(base_dir: Path):
    """Read the v1 manifest, metadata, and vectors. Nothing is written."""
    base_dir = Path(base_dir)
    manifest_path = base_dir / "manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    _check_base_manifest(manifest)
    rows = build_index.read_metadata(base_dir / "metadata.jsonl")
    index = build_index.load_index(base_dir / "index.faiss")
    if index.ntotal != len(rows) or index.ntotal != manifest["num_chunks"]:
        raise RuntimeError(
            f"v1 index ntotal={index.ntotal}, metadata={len(rows)}, "
            f"manifest={manifest['num_chunks']}"
        )
    if index.d != manifest["dimension"]:
        raise RuntimeError(f"v1 index dimension {index.d} != manifest {manifest['dimension']}")
    vectors = np.ascontiguousarray(index.reconstruct_n(0, index.ntotal), dtype=np.float32)
    if vectors.shape != (len(rows), manifest["dimension"]):
        raise RuntimeError(f"reconstructed v1 vectors have shape {vectors.shape}")
    digest = hashlib.sha256(manifest_bytes).hexdigest()
    return manifest, rows, vectors, digest


def load_split(config: str, revision: str):
    from datasets import load_dataset

    dataset = load_dataset(DATASET_ID, config, revision=revision)
    if SPLIT not in dataset:
        raise KeyError(f"split {SPLIT!r} is not in {config}")
    return dataset[SPLIT]


def require_n0_sanity(summary_path: Path) -> None:
    """Stop N>0 until the N=0 dense metrics match v1."""
    import eval_distractor

    path = Path(summary_path)
    if not path.is_file():
        raise RuntimeError(
            f"N=0 sanity summary is missing ({path}); refusing to build a distractor corpus"
        )
    summary = json.loads(path.read_text(encoding="utf-8"))
    if summary.get("n_abstracts") != 0:
        raise RuntimeError(f"{path} is not the N=0 sanity summary")
    problems = eval_distractor.dense_mismatch(summary)
    if problems:
        detail = "; ".join(problems)
        raise RuntimeError(f"N=0 dense metrics do not match v1; refusing to continue: {detail}")


def embed_new_chunks(texts, *, dimension: int, embedder) -> tuple[np.ndarray, float]:
    """Embed distractor texts. An empty list does not call ``embedder``."""
    if dimension < 1:
        raise ValueError("dimension must be positive")
    if not texts:
        return np.zeros((0, dimension), dtype=np.float32), 0.0
    started = time.perf_counter()
    vectors = embedder(texts)
    elapsed = time.perf_counter() - started
    matrix = np.ascontiguousarray(vectors, dtype=np.float32)
    if matrix.shape != (len(texts), dimension):
        raise RuntimeError(f"embedded matrix is {matrix.shape}, expected {(len(texts), dimension)}")
    return matrix, elapsed


def process_peak_ram_bytes() -> int | None:
    """Peak working set of this process, from Windows. ``None`` if it cannot be read."""
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    kernel = ctypes.WinDLL("kernel32")
    psapi = ctypes.WinDLL("psapi")
    get_current = kernel.GetCurrentProcess
    get_current.restype = wintypes.HANDLE
    info = psapi.GetProcessMemoryInfo
    info.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    info.restype = wintypes.BOOL
    counters = Counters()
    counters.cb = ctypes.sizeof(Counters)
    ok = info(get_current(), ctypes.byref(counters), counters.cb)
    if not ok:
        return None
    return int(counters.PeakWorkingSetSize)


def _gpu_used_bytes() -> int | None:
    import subprocess

    try:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
        )
        return int(output.strip().splitlines()[0]) * 1024 * 1024
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def cuda_embedder(model_revision: str, batch_size: int, expected_truncation: dict):
    """Return a callable that embeds with the v1 model revision on CUDA.

    ``embed.resources`` is filled after the call with peak memory readings.
    """
    import threading

    import torch
    from transformers import AutoModel, AutoTokenizer

    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; refusing to embed on CPU")
    torch.cuda.reset_peak_memory_stats()
    stop = threading.Event()
    gpu_samples: list[int] = []

    def _sample_gpu() -> None:
        while True:
            used = _gpu_used_bytes()
            if used is not None:
                gpu_samples.append(used)
            if stop.wait(1.0):
                break

    sampler = threading.Thread(target=_sample_gpu, daemon=True)
    sampler.start()
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=model_revision)
        actual = build_index.describe_truncation(tokenizer)
        if actual != expected_truncation:
            raise RuntimeError(f"tokenizer truncation {actual} != v1 {expected_truncation}")
        model = AutoModel.from_pretrained(MODEL_ID, revision=model_revision)
        model.eval()
        device = torch.device("cuda")
        model.to(device)
        parameter = next(model.parameters())
        if parameter.device.type != "cuda" or parameter.dtype != torch.float32:
            raise RuntimeError(
                f"model parameter is {parameter.device} {parameter.dtype}, expected cuda float32"
            )
    except Exception:
        stop.set()
        sampler.join(timeout=2)
        raise

    resources: dict = {}

    def embed(texts: list[str]) -> np.ndarray:
        parts = []
        try:
            for batch_index, start in enumerate(range(0, len(texts), batch_size)):
                batch = texts[start : start + batch_size]
                parts.append(embed_texts(batch, tokenizer, model, device, len(batch)))
                done = start + len(batch)
                if done == len(texts) or batch_index % 100 == 0:
                    print(f"embedded {done}/{len(texts)}", flush=True)
            torch.cuda.synchronize()
            return np.concatenate(parts, axis=0)
        finally:
            stop.set()
            sampler.join(timeout=2)
            used = _gpu_used_bytes()
            if used is not None:
                gpu_samples.append(used)
            resources["torch_peak_allocated_bytes"] = int(torch.cuda.max_memory_allocated())
            resources["torch_peak_reserved_bytes"] = int(torch.cuda.max_memory_reserved())
            if gpu_samples:
                resources["gpu_memory_used_peak_bytes"] = max(gpu_samples)

    embed.resources = resources
    return embed


def build(
    base_dir: Path,
    out_dir: Path,
    *,
    n: int,
    seed: int = SEED,
    batch_size: int = 32,
    sanity_summary: Path = DEFAULT_SANITY_SUMMARY,
) -> dict[str, Path]:
    """Copy v1 and, when N>0, append sampled artificial chunks."""
    refuse_output_dir(base_dir, out_dir)
    if isinstance(n, bool) or not isinstance(n, Integral) or int(n) < 0:
        raise ValueError("n must be a non-negative integer")
    n = int(n)
    if n > 0:
        require_n0_sanity(sanity_summary)
    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    manifest, rows, vectors, base_sha = load_base(base_dir)
    dataset_revision = manifest["dataset"]["requested_revision"]
    model_revision = manifest["model"]["requested_revision"]
    labeled = load_split(LABELED_CONFIG, dataset_revision)
    labeled_ids = {_as_pubid(pubid, "labeled") for pubid in labeled["pubid"]}
    meta_ids = {_as_pubid(row["pubid"], "base") for row in rows}
    if labeled_ids != meta_ids:
        raise RuntimeError(
            f"pqa_labeled has {len(labeled_ids)} pubids and v1 metadata has {len(meta_ids)}"
        )
    artificial = load_split(ARTIFICIAL_CONFIG, dataset_revision)
    eligible, counts = collapse_artificial(artificial["pubid"], labeled_ids)
    row_indices = chosen_row_indices(eligible, n, seed)
    examples = artificial.select(row_indices) if row_indices else []
    extra_records = chunk_examples(examples)
    if n > 0:
        embedder = cuda_embedder(model_revision, batch_size, manifest["truncation"])
    else:
        def embedder(_texts):
            raise RuntimeError("N=0 must not embed")

    extra_vectors, embed_seconds = embed_new_chunks(
        [record["text"] for record in extra_records],
        dimension=int(manifest["dimension"]),
        embedder=embedder,
    )
    resources = getattr(embedder, "resources", None) or None
    if resources is not None and not resources:
        resources = None
    out_manifest = assemble_distractor_manifest(
        dataset_revision=dataset_revision,
        model_revision=model_revision,
        base_chunks=len(rows),
        base_manifest_sha256=base_sha,
        n_abstracts=n,
        seed=int(seed),
        counts=counts,
        distractor_chunks=len(extra_records),
        dimension=int(manifest["dimension"]),
        truncation=manifest["truncation"],
        library_versions=build_index.library_versions(),
    )
    written = materialize(out_dir, vectors, rows, extra_records, extra_vectors, out_manifest)
    peak_ram = process_peak_ram_bytes()
    if peak_ram is not None:
        if resources is None:
            resources = {}
        resources["process_peak_ram_bytes"] = peak_ram
    if resources is not None and not resources:
        resources = None
    written[BUILD_STATS_NAME] = write_build_stats(out_dir, embed_seconds, resources)
    print(
        "labeled_pubids_found_in_artificial "
        f"{counts['labeled_pubids_found_in_artificial']}"
    )
    print(
        "artificial_duplicate_rows_dropped "
        f"{counts['artificial_duplicate_rows_dropped']}"
    )
    print(f"num_chunks {out_manifest['num_chunks']}")
    print(f"embed_seconds {embed_seconds:.3f}")
    if resources:
        for key, value in resources.items():
            print(f"{key} {value}")
    for path in written.values():
        print(path)
    return written


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Copy the v1 PubMedQA index and append pqa_artificial distractors. Does not call Gemini."
    )
    parser.add_argument("--base-dir", required=True, type=Path, help="Read-only v1 artifact directory")
    parser.add_argument("--out-dir", required=True, type=Path, help="New distractor artifact directory")
    parser.add_argument("--n", required=True, type=int, help="Distractor abstracts to append; 0 copies v1 only")
    parser.add_argument("--seed", type=int, default=SEED, help="Sample seed (default 42)")
    parser.add_argument("--batch-size", type=int, default=32, help="Encoder batch size (default 32)")
    parser.add_argument(
        "--sanity-summary",
        type=Path,
        default=DEFAULT_SANITY_SUMMARY,
        help="N=0 summary.json that must match v1 dense metrics before N>0",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        build(
            args.base_dir,
            args.out_dir,
            n=args.n,
            seed=args.seed,
            batch_size=args.batch_size,
            sanity_summary=args.sanity_summary,
        )
    except FileExistsError as exc:
        print(exc, flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
