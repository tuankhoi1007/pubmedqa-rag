"""Entry-point guards. They do not read artifacts, call the GPU, or score MedCPT."""

import pytest

from scripts.analysis.io import AnalysisIOError, CACHE_ENV
from scripts.analysis.run import main


def test_cache_flag_or_environment_is_required(tmp_path, monkeypatch):
    monkeypatch.delenv(CACHE_ENV, raising=False)
    with pytest.raises(AnalysisIOError, match="PUBMEDQA_ANALYSIS_CACHE"):
        main(["--out-dir", str(tmp_path / "out")])


def test_environment_variable_selects_the_cache_directory(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    cache.mkdir()
    monkeypatch.setenv(CACHE_ENV, str(cache))
    with pytest.raises(AnalysisIOError, match="recon_raw.jsonl"):
        main(["--out-dir", str(tmp_path / "out")])
    assert not (tmp_path / "out").exists()


def test_existing_output_directory_is_refused(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    out = tmp_path / "analysis-heldout-20261207"
    out.mkdir()
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        main(["--cache-dir", str(cache), "--out-dir", str(out)])
