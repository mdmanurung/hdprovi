"""Checks of the batch additions in benchmarks/simulate.py.

Purpose: the additions change nothing when off, and plant what they say when on.
Run: .venv/bin/python -m pytest -q benchmarks/test_simulate.py
Inputs: mrtotalvi_bench/plan_v3_20261130/sim/simulate_v3.py (skipped if absent).
Outputs: none.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from simulate import simulate_citeseq_v3

ORIGINAL = Path("/exports/para-lipg-hpc/mdmanurung/mrtotalvi_bench/plan_v3_20261130/sim/simulate_v3.py")
SMALL = {"seed": 3, "donors_per_condition": 4, "cells_per_donor": 60, "n_empty": 400}


@pytest.mark.skipif(not ORIGINAL.exists(), reason="original simulator not on this machine")
def test_off_reproduces_the_original():
    spec = importlib.util.spec_from_file_location("simulate_v3", ORIGINAL)
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    new, old = simulate_citeseq_v3(**SMALL), original.simulate_citeseq_v3(**SMALL)
    np.testing.assert_array_equal(new[0].X, old[0].X)
    pd.testing.assert_frame_equal(new[0].obsm["protein"], old[0].obsm["protein"])
    assert (new[2]["raw_counts"] != old[2]["raw_counts"]).nnz == 0


def test_crossed_design_puts_every_donor_in_both_captures():
    adata = simulate_citeseq_v3(**SMALL, crossed=True)[0]
    assert (pd.crosstab(adata.obs["donor"], adata.obs["batch"]) == 30).all().all()


def test_batch_gains_shift_rna_and_protein_between_captures():
    base = simulate_citeseq_v3(**SMALL, crossed=True)
    shifted = simulate_citeseq_v3(**SMALL, crossed=True, rna_batch_sd=0.5, adt_batch_sd=0.5)
    gain = shifted[1]["adt_log_gain"]
    well0 = (shifted[0].obs["batch"] == "well0").to_numpy()
    ratio = shifted[1]["ambient"][well0] / base[1]["ambient"][well0]
    np.testing.assert_allclose(np.log(ratio).to_numpy(), np.tile(gain.iloc[0], (well0.sum(), 1)))
    assert not np.array_equal(base[0].X, shifted[0].X)


def test_native_zero_stays_zero_under_gains():
    adata, truth, _ = simulate_citeseq_v3(**SMALL, crossed=True, adt_batch_sd=0.5)
    assert (truth["native"][truth["absent_targets"]] == 0).all().all()
    assert (truth["native"][truth["isotypes"]] == 0).all().all()
