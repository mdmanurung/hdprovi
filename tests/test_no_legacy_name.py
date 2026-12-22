"""The old package name may stay only in the places listed in ALLOWED_*."""

import fnmatch
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# Whole paths that keep the old name (review records, sealed oracle files, benchmark and experiment folders,
# whose run files hold checkout and data paths).
ALLOWED_PATHS = [
    "docs/reviews/*",
    "REVIEW.md",
    "AMBIENT_ISOTYPE_REVIEW.md",
    "tests/legacy_oracle/d8c8e997/*",
    "tests/legacy_oracle/generate_legacy_oracle.py",
    "tests/legacy_oracle/cpu_portability_policy.json",
    "tests/test_legacy_checkpoint_load.py",
    "tests/test_no_legacy_name.py",
    "benchmarks/*",
    "experiments/*",
]

# Mixed files: a hit is allowed when its line holds one of these substrings.
ALLOWED_LINES = {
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
    "src/hdprovi/model/_counterfactual.py": ["mrtotalvi-counterfactual-v1"],
    "src/hdprovi/model/_hdprovi.py": ["_LEGACY_MODEL_NAMES", "MrTotalVI", "_LEGACY_MODULE_NAMES"],
    "src/hdprovi/model/_migration.py": ["_LEGACY_MODEL_NAMES", "MrTotalVI", "_LEGACY_MODULE_NAMES", "mrtotalvi"],
    "tests/test_serialization_and_migration.py": ["MrTotalVI", '"mrtotalvi"'],
    "tests/test_gloscope.py": ["mrtotalvi_bench"],
    "tests/test_sample_embedding_prior.py": ['"mrtotalvi", "MrTotalVI"'],
}


def _git(*args):
    try:
        out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False)
    except FileNotFoundError:
        pytest.skip("git is not installed")
    if out.returncode > 1:
        pytest.skip("not a git checkout")
    return out.stdout.splitlines()


def _allowed(path, text):
    if any(fnmatch.fnmatch(path, glob) for glob in ALLOWED_PATHS):
        return True
    return any(s in text for s in ALLOWED_LINES.get(path, []))


def test_no_legacy_name_in_text():
    hits = _git("grep", "-n", "-I", "-i", "-e", "mrtotalvi", "-e", "mrtotalvae")
    leftover = []
    for hit in hits:
        path, line_no, text = hit.split(":", 2)
        if not _allowed(path, text):
            leftover.append(f"{path}:{line_no}: {text.strip()}")
    assert not leftover, "old name found:\n" + "\n".join(leftover)


def test_no_legacy_name_in_paths():
    paths = _git("ls-files")
    bad = [p for p in paths if "mrtotal" in p.lower() and not p.startswith("tests/legacy_oracle/d8c8e997/mrtotalvi/")]
    assert not bad, f"old name in paths: {bad}"
