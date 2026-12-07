"""Read analysis inputs and write a new results directory.

The cache directory is never implied. Pass ``--cache-dir`` or set
``PUBMEDQA_ANALYSIS_CACHE``. An output directory that already exists is
left untouched.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path

CACHE_ENV = "PUBMEDQA_ANALYSIS_CACHE"

_CACHE_FILES = {
    "recon_raw": ("data", "review2", "recon_raw.jsonl"),
    "v1_medcpt_logits": ("data", "review3", "v1_medcpt_logits.jsonl"),
    "recon_dev": ("data", "review3", "recon_dev.jsonl"),
}


class AnalysisIOError(RuntimeError):
    """An input path, cache file, or JSON payload cannot be used."""


def repo_root() -> Path:
    """Repository root, from this file's location."""
    return Path(__file__).resolve().parents[2]


def ensure_script_path() -> None:
    """Put ``src`` and ``scripts`` on ``sys.path`` without shadowing this package.

    Tests import ``eval_e2e`` and ``eval_retrieval`` as top-level modules.
    Appending keeps the repository root ahead of ``scripts/``, so
    ``import scripts`` still resolves to this package.
    """
    root = repo_root()
    for entry in (str(root / "src"), str(root / "scripts")):
        if entry not in sys.path:
            sys.path.append(entry)


def read_jsonl(path: Path) -> list[dict]:
    """Read one JSON object per non-empty line."""
    path = Path(path)
    rows: list[dict] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise AnalysisIOError(f"{path}:{line_number} is not JSON") from exc
            if not isinstance(row, dict):
                raise AnalysisIOError(f"{path}:{line_number} is not a JSON object")
            rows.append(row)
    return rows


def sha256_file(path: Path) -> str:
    """SHA-256 hex digest of the raw file bytes."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_cache_dir(explicit: Path | None, *, environ: Mapping[str, str] | None = None) -> Path:
    """Return the cache directory from the flag or ``PUBMEDQA_ANALYSIS_CACHE``."""
    source = os.environ if environ is None else environ
    if explicit is not None:
        raw = str(explicit)
        origin = "--cache-dir"
    else:
        raw = source.get(CACHE_ENV, "")
        origin = CACHE_ENV
    if not str(raw).strip():
        raise AnalysisIOError(
            "analysis cache directory is required: pass --cache-dir or set "
            f"{CACHE_ENV}"
        )
    path = Path(str(raw)).expanduser().resolve()
    if not path.is_dir():
        raise AnalysisIOError(f"{origin} is not a directory: {path}")
    return path


def cache_files(cache_dir: Path) -> dict[str, Path]:
    """Locate the three offline cache files under ``cache_dir``."""
    found = {name: Path(cache_dir).joinpath(*parts) for name, parts in _CACHE_FILES.items()}
    missing = [str(path) for path in found.values() if not path.is_file()]
    if missing:
        joined = ", ".join(missing)
        raise AnalysisIOError(f"analysis cache is missing: {joined}")
    return found


def prepare_output_dir(path: Path) -> Path:
    """Create ``path``. Refuse when it already exists as a file or directory."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing analysis output: {path}")
    path.mkdir(parents=True)
    return path


def write_json(path: Path, payload: dict) -> None:
    """Write JSON via a temporary file in the same directory, then replace.

    The destination file must not already exist.
    """
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    if not path.parent.is_dir():
        raise AnalysisIOError(f"output directory does not exist: {path.parent}")
    handle = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="\n",
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
        delete=False,
    )
    tmp = Path(handle.name)
    try:
        with handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


def git_provenance(repo: Path) -> dict[str, str]:
    """``git rev-parse`` HEAD and the current branch name."""
    return {
        "head": _git(repo, ["rev-parse", "HEAD"]),
        "branch": _git(repo, ["rev-parse", "--abbrev-ref", "HEAD"]),
    }


def load_labeled_examples(artifact_dir: Path, start: int, end: int) -> list[dict]:
    """Train rows ``[start, end)`` via ``eval_e2e.load_examples``.

    Used only when ``--score-medcpt`` rebuilds the cache. The default path
    does not call this.
    """
    ensure_script_path()
    from eval_e2e import load_examples

    return load_examples(artifact_dir, start, end)


def _git(repo: Path, args: list[str]) -> str:
    completed = subprocess.run(
        ["git", *args],
        cwd=repo,
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip()
        raise AnalysisIOError(f"git {' '.join(args)} failed: {detail}")
    return completed.stdout.strip()
