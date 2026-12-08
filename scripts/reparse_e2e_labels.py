"""Reparse stored end-to-end answers from ``raw_response``.

This script does not call Gemini and does not write result files. A file
that lacks ``raw_response`` cannot be rechecked. ``out_of_scope`` is a gate
label, not a parsed label, so those rows are not counted as changes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rag.core import parse_label


def scan_jsonl(path: Path) -> dict:
    """Count rows whose parsed label would differ from the stored ``pred``."""
    path = Path(path)
    rows = 0
    missing = 0
    gate = 0
    changed: list[int] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"{path} line {line_number} is not JSON") from exc
        if not isinstance(row, dict):
            raise RuntimeError(f"{path} line {line_number} is not an object")
        rows += 1
        if "raw_response" not in row or not isinstance(row.get("raw_response"), str):
            missing += 1
            continue
        pred = row.get("pred")
        if pred == "out_of_scope":
            gate += 1
            continue
        parsed = parse_label(row["raw_response"])
        if parsed != pred:
            index = row.get("index")
            changed.append(index if isinstance(index, int) and not isinstance(index, bool) else line_number)
    return {
        "path": str(path),
        "rows": rows,
        "missing_raw_response": missing,
        "out_of_scope": gate,
        "changed_indexes": changed,
        "recheckable": missing == 0 and rows > 0,
    }


def format_report(result: dict) -> str:
    """One line. It does not include the stored model text."""
    path = result["path"]
    if not result["recheckable"]:
        return (
            f"{path}: cannot recheck; "
            f"{result['missing_raw_response']} of {result['rows']} rows have no raw_response"
        )
    return (
        f"{path}: {len(result['changed_indexes'])} of {result['rows']} "
        "parsed labels would change"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Reparse per_question.jsonl raw_response values. This does not call Gemini."
    )
    parser.add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args(argv)
    for path in args.paths:
        if not path.is_file():
            print(f"{path}: file not found", flush=True)
            return 2
        print(format_report(scan_jsonl(path)), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
