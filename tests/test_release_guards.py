"""Guards added before 2.0.0: the training schedule, statistical warnings and the memory check."""

from __future__ import annotations

import itertools
import warnings

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from scipy.spatial.distance import pdist, squareform

from hdprovi._contracts import warn_if_samples_share_donors
from hdprovi.model._cohort_v2 import sample_group_test
from hdprovi.model._hdprovi import _reference_schedule
from hdprovi.model._v2_counterfactual import _donor_label_permutations


@pytest.mark.parametrize(
    ("given", "resolved"),
    [
        ((None, None, None), (150, 100)),
        ((120, None, None), (120, 80)),
        ((400, None, None), (400, 100)),
        ((1, None, None), (1, None)),
        ((None, 20, None), (150, 20)),
        ((None, None, 500), (150, None)),
    ],
)
def test_reference_schedule(given, resolved):
    assert _reference_schedule(*given) == resolved


@pytest.mark.parametrize("n_obs", [5_000, 50_000, 500_000])
def test_default_warmup_finishes_at_any_size(n_obs):
    """The step rule it replaces stopped at a KL weight of 0.69 for 54,000 cells and 0.08 for 500,000."""
    epochs, warmup = _reference_schedule(None, None, None)
    steps_per_epoch = int(np.ceil(n_obs * 0.9 / 256))
    assert (epochs - 1) * steps_per_epoch >= warmup * steps_per_epoch


def test_mirrored_splits_count_once():
    splits, exact = _donor_label_permutations(4, 4, 100, np.random.default_rng(0))
    assert exact and len(splits) == 35
    assert splits[0].tolist() == [0, 1, 2, 3]
    seen = {frozenset(s.tolist()) for s in splits}
    assert all(frozenset(range(8)) - s not in seen for s in seen)
    unequal, _ = _donor_label_permutations(3, 5, 100, np.random.default_rng(0))
    assert len(unequal) == len(list(itertools.combinations(range(8), 3)))


def _divergence(n_a, n_b):
    rng = np.random.default_rng(0)
    names = [f"s{i:02d}" for i in range(16)]
    dist = squareform(pdist(rng.normal(size=(16, 5))))
    cells = np.r_[np.full(8, n_a), np.full(8, n_b)]
    div = xr.DataArray(
        dist,
        dims=("sample_x", "sample_y"),
        coords={"sample_x": names, "sample_y": names, "n_cells": ("sample_x", cells)},
    )
    return div, pd.DataFrame({"sample": names, "g": ["A"] * 8 + ["B"] * 8})


@pytest.mark.parametrize(("n_a", "n_b", "warns"), [(100, 1000, True), (300, 450, False)])
def test_sample_group_test_warns_on_unequal_cell_numbers(n_a, n_b, warns):
    div, obs = _divergence(n_a, n_b)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sample_group_test(div, obs, sample_key="sample", group_key="g", n_permutations=99, pairwise=False)
    assert any("Median cells per sample differ" in str(w.message) for w in caught) is warns


def test_repeated_donors_without_donor_key_warn():
    obs = pd.DataFrame({"sample": [f"s{i}" for i in range(8)], "patient_id": [f"p{i // 2}" for i in range(8)]})
    with pytest.warns(UserWarning, match="donor_key='patient_id'"):
        warn_if_samples_share_donors(obs, sample_key="sample", samples=obs["sample"])
    unique = obs.assign(patient_id=obs["sample"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warn_if_samples_share_donors(unique, sample_key="sample", samples=unique["sample"])
