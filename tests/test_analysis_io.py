"""IO tests for the offline analysis. No artifacts, no GPU, no network."""

import hashlib
import json
from pathlib import Path

import pytest

from scripts.analysis.io import (
    CACHE_ENV,
    AnalysisIOError,
    cache_files,
    prepare_output_dir,
    read_jsonl,
    resolve_cache_dir,
    sha256_file,
    write_json,
)


def test_cache_dir_requires_a_flag_or_the_environment_variable(tmp_path):
    with pytest.raises(AnalysisIOError, match="--cache-dir"):
        resolve_cache_dir(None, environ={})

    cache = tmp_path / "cache"
    cache.mkdir()
    resolved = resolve_cache_dir(None, environ={CACHE_ENV: str(cache)})
    assert resolved == cache.resolve()
    assert resolve_cache_dir(cache, environ={}) == cache.resolve()


def test_missing_cache_files_are_named(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    with pytest.raises(AnalysisIOError, match="recon_raw.jsonl"):
        cache_files(cache)


def test_existing_output_directory_is_refused(tmp_path):
    out = tmp_path / "analysis-heldout-20261207"
    out.mkdir()
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        prepare_output_dir(out)

    target = tmp_path / "fresh"
    created = prepare_output_dir(target)
    assert created == target
    assert target.is_dir()


def test_json_roundtrip_does_not_replace_an_existing_file(tmp_path):
    path = tmp_path / "summary.json"
    write_json(path, {"n": 1, "label": "yes"})
    assert json.loads(path.read_text(encoding="utf-8")) == {"n": 1, "label": "yes"}
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        write_json(path, {"n": 2})


def test_jsonl_and_sha256(tmp_path):
    path = tmp_path / "rows.jsonl"
    payload = '{"index": 1, "gold": "yes"}\n\n{"index": 2, "gold": "no"}\n'
    path.write_bytes(payload.encode("utf-8"))
    assert read_jsonl(path) == [
        {"index": 1, "gold": "yes"},
        {"index": 2, "gold": "no"},
    ]
    assert sha256_file(path) == hashlib.sha256(payload.encode("utf-8")).hexdigest()


def test_sources_do_not_hardcode_a_cache_drive():
    root = Path(__file__).resolve().parents[1] / "scripts" / "analysis"
    text = "\n".join(path.read_text(encoding="utf-8") for path in root.glob("*.py"))
    assert "pubmedqa-rag-analysis-backup" not in text
    assert "D:\\" not in text
    assert "D:/" not in text
