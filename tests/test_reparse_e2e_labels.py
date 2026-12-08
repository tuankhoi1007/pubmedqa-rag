import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import reparse_e2e_labels


def _write(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )


def test_missing_raw_response_cannot_be_rechecked(tmp_path):
    path = tmp_path / "per_question.jsonl"
    _write(path, [{"index": 200, "pred": "no", "question": "hidden question text"}])
    result = reparse_e2e_labels.scan_jsonl(path)
    assert result["recheckable"] is False
    assert result["missing_raw_response"] == 1
    text = reparse_e2e_labels.format_report(result)
    assert "cannot recheck" in text
    assert "hidden question text" not in text


def test_whole_word_parse_reports_a_changed_label(tmp_path):
    path = tmp_path / "per_question.jsonl"
    _write(
        path,
        [
            {"index": 200, "pred": "no", "raw_response": "Answer: Not enough evidence"},
            {"index": 201, "pred": "yes", "raw_response": "Answer: yes"},
            {"index": 202, "pred": "out_of_scope", "raw_response": ""},
        ],
    )
    result = reparse_e2e_labels.scan_jsonl(path)
    assert result["recheckable"] is True
    assert result["changed_indexes"] == [200]
    assert result["out_of_scope"] == 1
    assert reparse_e2e_labels.main([str(path)]) == 0


def test_matching_labels_report_no_changes(tmp_path, capsys):
    path = tmp_path / "per_question.jsonl"
    _write(path, [{"index": 1, "pred": "no", "raw_response": "Answer: no, the effect was absent"}])
    assert reparse_e2e_labels.main([str(path)]) == 0
    captured = capsys.readouterr().out
    assert "0 of 1 parsed labels would change" in captured
    assert "the effect was absent" not in captured
