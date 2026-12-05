"""The README quick start, run on a local copy of the public 10x 5k PBMC protein data (opt-in)."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

DATA = os.environ.get("HDPROVI_10X_DIR")
EXAMPLE = Path(__file__).resolve().parents[1] / "docs/examples/first_fit.py"


@pytest.mark.skipif(
    DATA is None, reason="set HDPROVI_10X_DIR to a folder with the 5k PBMC protein raw and filtered .h5 files"
)
def test_first_fit_example_runs_and_orders_markers():
    out = subprocess.run([sys.executable, str(EXAMPLE), DATA, "20"], capture_output=True, text=True, check=True).stdout
    lines = [line for line in out.splitlines() if "median native count" in line]
    assert len(lines) == 2
    for line in lines:
        positive = float(line.split("RNA-positive:")[1].split("RNA-negative:")[0])
        negative = float(line.split("RNA-negative:")[1])
        assert positive > negative
