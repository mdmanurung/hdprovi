"""Shipped pages cite only evidence files that git keeps."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGES = [ROOT / "README.md", ROOT / "CHANGELOG.md", *(ROOT / "docs").glob("*.md"), *(ROOT / "docs/guides").glob("*.md")]


def test_cited_evidence_files_are_kept_by_git():
    cited = {
        (page.name, path.rstrip("."))
        for page in PAGES
        if page.name not in ("release_readiness.md", "contributing.md")  # not on the docs site
        for path in re.findall(r"`((?:experiments|benchmarks|docs|tests)/[\w./-]+)`", page.read_text())
    }
    assert cited
    missing = sorted(c for c in cited if not (ROOT / c[1]).exists())
    assert not missing, f"cited but absent: {missing}"
    try:
        listed = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard"], cwd=ROOT, capture_output=True, text=True
        )
    except FileNotFoundError:
        pytest.skip("git is not installed")
    if listed.returncode:
        pytest.skip("not a git checkout")
    kept = set(listed.stdout.splitlines())
    ignored = sorted(c for c in cited if not any(k == c[1] or k.startswith(c[1].rstrip("/") + "/") for k in kept))
    assert not ignored, f"cited but ignored by git: {ignored}"
