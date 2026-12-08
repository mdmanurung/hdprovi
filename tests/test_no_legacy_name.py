"""The old package name may stay only in the places listed in ALLOWED_*."""

import fnmatch
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# Whole paths that keep the old name (history, sealed oracle files, migration notes).
ALLOWED_PATHS = [
    "docs/adr/*",
    "docs/reviews/*",
    "REVIEW.md",
    "AMBIENT_ISOTYPE_REVIEW.md",
    "docs/migration.md",
    "tests/legacy_oracle/d8c8e997/*",
    "tests/legacy_oracle/generate_legacy_oracle.py",
    "tests/legacy_oracle/cpu_portability_policy.json",
    "tests/test_legacy_checkpoint_load.py",
    "tests/test_no_legacy_name.py",
    "benchmarks/*",
]

# Mixed files: a hit is allowed when its line holds one of these substrings.
ALLOWED_LINES = {
    "CHANGELOG.md": ["mrtotalvi-uz-r1"],
    "README.md": ["MrTotalVI (package `mrtotalvi`)"],
    "docs/user_guide.md": ["adr/0007-mrtotalvi-v2-centered-counterfactuals.md"],
    "tests/legacy_oracle/cpu_portability.py": [
        'ORACLE_MODEL_NAMES = ("mrtotalvi",)',
        "mrtotalvi-pre-v2-oracle-cpu-portability-v1",
        "mrtotalvi-pre-v2-oracle-cpu-portability-assessment-v1",
        'model_name == "mrtotalvi"',
    ],
    "tests/test_hdprovi_v2.py": [
        "mrtotalvi-pre-v2-oracle-cpu-portability-v1",
        '"mrtotalvi"',
        "mrtotalvi-counterfactual-v1",
    ],
    "src/hdprovi/_counterfactual.py": ["mrtotalvi-counterfactual-v1"],
    "src/hdprovi/_model.py": ["_LEGACY_MODEL_NAMES", "MrTotalVI", "_LEGACY_MODULE_NAMES"],
    "docs/release_readiness.md": ["ModuleNotFoundError: mrtotalvi", "MrTotalVI_plan_v3"],
    "tests/test_gloscope.py": ["mrtotalvi_bench"],
    "tests/test_sample_embedding_prior.py": ['"mrtotalvi", "MrTotalVI"'],
}

# CHANGELOG.md also keeps the old name under "### Renamed" and from "## 0.1.0.dev0" down.
CHANGELOG_HISTORY_HEADING = "## 0.1.0.dev0"
CHANGELOG_RENAMED_HEADING = "### Renamed"


def _git(*args):
    try:
        out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False)
    except FileNotFoundError:
        pytest.skip("git is not installed")
    if out.returncode > 1:
        pytest.skip("not a git checkout")
    return out.stdout.splitlines()


def _changelog_ranges():
    """Return 1-based (first, last) line ranges of the allowed CHANGELOG sections."""
    lines = (ROOT / "CHANGELOG.md").read_text().splitlines()
    ranges, start = [], None
    for n, line in enumerate(lines, 1):
        if line.startswith(CHANGELOG_HISTORY_HEADING):
            ranges.append((n, len(lines)))
            break
        if start is not None and line.startswith("#"):
            ranges.append((start, n - 1))
            start = None
        if line.startswith(CHANGELOG_RENAMED_HEADING):
            start = n
    if start is not None:
        ranges.append((start, len(lines)))
    return ranges


def _allowed(path, line_no, text, ranges):
    if any(fnmatch.fnmatch(path, glob) for glob in ALLOWED_PATHS):
        return True
    if path == "CHANGELOG.md" and any(a <= line_no <= b for a, b in ranges):
        return True
    return any(s in text for s in ALLOWED_LINES.get(path, []))


def test_no_legacy_name_in_text():
    hits = _git("grep", "-n", "-I", "-i", "-e", "mrtotalvi", "-e", "mrtotalvae")
    ranges = _changelog_ranges()
    leftover = []
    for hit in hits:
        path, line_no, text = hit.split(":", 2)
        if not _allowed(path, int(line_no), text, ranges):
            leftover.append(f"{path}:{line_no}: {text.strip()}")
    assert not leftover, "old name found:\n" + "\n".join(leftover)


def test_no_legacy_name_in_paths():
    paths = _git("ls-files")
    bad = [
        p
        for p in paths
        if "mrtotal" in p.lower() and not p.startswith(("tests/legacy_oracle/d8c8e997/mrtotalvi/", "docs/adr/"))
    ]
    assert not bad, f"old name in paths: {bad}"
