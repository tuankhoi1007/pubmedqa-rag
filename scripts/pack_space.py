"""Copy a Space tree into dist/space and load live_v2 from that tree.

The GitHub README stays at the repository root. The packed README is
deploy/space/README.md, which carries the Docker frontmatter. Nothing is
uploaded. Secrets are not read and not written.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKED = ROOT / "dist" / "space"
PROMPT_DIR = Path("src") / "rag" / "prompts"

# Runtime files that do not live under src/. Prompts are inside the package
# and are checked separately so a missed template fails here.
OUTSIDE_SRC = (
    "pyproject.toml",
    "README.md",
    "Dockerfile",
    ".dockerignore",
)


def main() -> None:
    if PACKED.exists():
        shutil.rmtree(PACKED)
    PACKED.mkdir(parents=True)
    shutil.copy2(ROOT / "pyproject.toml", PACKED / "pyproject.toml")
    shutil.copy2(ROOT / "deploy" / "space" / "README.md", PACKED / "README.md")
    shutil.copy2(ROOT / "deploy" / "space" / "Dockerfile", PACKED / "Dockerfile")
    shutil.copy2(ROOT / "deploy" / "space" / ".dockerignore", PACKED / ".dockerignore")
    shutil.copytree(
        ROOT / "src",
        PACKED / "src",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
    )
    _require_outside_src()
    _require_prompts()
    _reject_secrets_and_data()
    _smoke()
    print(f"packed {PACKED}")


def _require_outside_src() -> None:
    missing = [name for name in OUTSIDE_SRC if not (PACKED / name).is_file()]
    if missing:
        raise SystemExit(f"packed tree is missing {missing}")
    readme = (PACKED / "README.md").read_text(encoding="utf-8")
    frontmatter = readme.split("---", 2)
    if len(frontmatter) < 3 or "sdk: docker" not in frontmatter[1]:
        raise SystemExit("packed README is missing Docker frontmatter")
    github = (ROOT / "README.md").read_text(encoding="utf-8")
    if github.startswith("---"):
        raise SystemExit("GitHub README must not carry Space frontmatter")


def _require_prompts() -> None:
    source = ROOT / PROMPT_DIR
    dest = PACKED / PROMPT_DIR
    names = sorted(path.name for path in source.iterdir() if path.is_file())
    if not names:
        raise SystemExit(f"no prompt files in {source}")
    missing = [name for name in names if not (dest / name).is_file()]
    if missing:
        raise SystemExit(f"packed prompts are missing {missing}")
    for name in names:
        if (source / name).read_bytes() != (dest / name).read_bytes():
            raise SystemExit(f"packed prompt {name} does not match the source")
    live = (dest / "live_v2.txt").read_text(encoding="utf-8")
    if "{question}" not in live or "{context}" not in live or "insufficient_evidence" not in live:
        raise SystemExit("packed live_v2.txt is not the live template")


def _reject_secrets_and_data() -> None:
    banned = {".env", "artifacts", "results", ".venv"}
    found = [path.name for path in PACKED.rglob("*") if path.name in banned]
    if found:
        raise SystemExit(f"packed tree contains {found}")


def _smoke() -> None:
    code = (
        "from rag.prompts import LIVE_PROMPT_ID, load_prompt; "
        "text = load_prompt(LIVE_PROMPT_ID); "
        "assert LIVE_PROMPT_ID == 'live_v2', LIVE_PROMPT_ID; "
        "assert '{question}' in text and '{context}' in text; "
        "assert 'insufficient_evidence' in text and 'out_of_scope' in text; "
        "print('live_v2', len(text))"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(PACKED / "src")
    for name in ("GEMINI_API_KEY", "NCBI_API_KEY"):
        env.pop(name, None)
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=PACKED,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    sys.stdout.write(completed.stdout)
    if completed.returncode != 0:
        sys.stderr.write(completed.stderr)
        raise SystemExit(completed.returncode)


if __name__ == "__main__":
    main()
