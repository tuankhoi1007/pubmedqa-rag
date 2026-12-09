"""The one-question script must not call NCBI when the question is missing."""

import importlib.util
from pathlib import Path


def _load():
    path = Path(__file__).resolve().parents[1] / "scripts" / "try_live.py"
    spec = importlib.util.spec_from_file_location("try_live_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_missing_question_exits_before_ncbi(capsys):
    module = _load()
    assert module.main([]) == 2
    captured = capsys.readouterr()
    assert "Usage:" in captured.err
    assert captured.out == ""
