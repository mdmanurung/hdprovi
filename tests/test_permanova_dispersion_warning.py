"""sample_group_test warns when groups differ in spread (review finding A4)."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.distance import pdist, squareform

from hdprovi.model._cohort_v2 import sample_group_test


def _run(sd_small_group, seed=1):
    rng = np.random.default_rng(seed)
    x = np.vstack([rng.normal(0, sd_small_group, (8, 5)), rng.normal(0, 1.0, (24, 5))])
    names = [f"s{i}" for i in range(32)]
    obs = pd.DataFrame({"sample": names, "g": ["A"] * 8 + ["B"] * 24})
    return squareform(pdist(x)), obs, names


def test_unequal_spread_raises_user_warning():
    dist, obs, names = _run(sd_small_group=4.0)
    with pytest.warns(UserWarning, match="differ in spread"):
        res = sample_group_test(
            dist, obs, sample_key="sample", group_key="g", samples=names, n_permutations=199, pairwise=False
        )
    assert res["permdisp"]["dispersion_warning"]


def test_equal_spread_stays_silent():
    dist, obs, names = _run(sd_small_group=1.0)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*differ in spread.*")
        res = sample_group_test(
            dist, obs, sample_key="sample", group_key="g", samples=names, n_permutations=199, pairwise=False
        )
    assert not res["permdisp"]["dispersion_warning"]
