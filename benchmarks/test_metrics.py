"""Hand-computed checks of benchmarks/metrics.py.

Purpose: each metric gives the value worked out by hand on a tiny case.
Run: .venv/bin/python -m pytest -q benchmarks/test_metrics.py
Inputs: none.
Outputs: none.
"""

import metrics as m
import numpy as np
import pandas as pd


def _frame(**cols):
    return pd.DataFrame(cols, index=["a", "b", "c", "d"])


def test_removal_is_one_minus_ratio_of_means():
    raw = _frame(P=[10.0, 10.0, 99.0, 99.0], Q=[4.0, 4.0, 0.0, 0.0], R=[0.0] * 4)
    den = _frame(P=[1.0, 3.0, 99.0, 99.0], Q=[4.0, 4.0, 0.0, 0.0], R=[1.0] * 4)
    neg = _frame(P=[True, True, False, False], Q=[True, True, False, False], R=[True] * 4)
    # P: 1 - 2/10 = 0.8; Q: 0; R has no raw counts and is left out.
    assert m.removal(raw, den, neg) == 0.4


def test_detection_rate_uses_one_count():
    den = _frame(P=[0.99, 1.0, 5.0, 0.0], Q=[2.0, 2.0, 2.0, 2.0])
    mask = _frame(P=[True, True, True, False], Q=[True, False, False, False])
    assert np.isclose(m.detection_rate(den, mask), (2 / 3 + 1) / 2)


def test_lineage_auroc_perfect_and_reversed():
    values = _frame(P=[9.0, 8.0, 1.0, 0.0])
    pos, neg = _frame(P=[True, True, False, False]), _frame(P=[False, False, True, True])
    assert m.lineage_auroc(values, pos, neg) == 1.0
    assert m.lineage_auroc(values, neg, pos) == 0.0


def test_marker_masks_need_min_group(monkeypatch):
    monkeypatch.setattr(m, "MIN_GROUP", 2)
    group = pd.Series(["CD4 T", "CD4 T", "CD8 T", "CD8 T"], index=list("abcd"))
    pos, neg = m.marker_masks(["CD4_ADT", "CD14_ADT", "x"], group, m.SORTED_CONTRASTS)
    assert list(pos.columns) == ["CD4_ADT"]
    assert pos["CD4_ADT"].tolist() == [True, True, False, False]
    assert neg["CD4_ADT"].tolist() == [False, False, True, True]


def test_dead_and_flat_ignore_isotypes():
    raw = _frame(P=[1.0, 2.0, 3.0, 4.0], Q=[1.0, 2.0, 3.0, 4.0], iso=[1.0] * 4)
    den = _frame(P=[0.0] * 4, Q=[4.0, 3.0, 2.0, 1.0], iso=[0.0] * 4)
    assert m.dead_proteins(den, ["iso"]) == ["P"]
    assert m.flat_proteins(raw, den, ["iso"]) == ["P", "Q"]


def test_capture_mixing_separated_and_mixed():
    rng = np.random.default_rng(0)
    n = 400
    donor, label = np.zeros(n, int), np.zeros(n, int)
    batch = np.arange(n) % 2
    mixed = rng.normal(size=(n, 2))
    apart = mixed + 100 * batch[:, None]
    assert m.capture_mixing_within_donor(apart, donor, batch, label) == 0.0
    assert 0.9 < m.capture_mixing_within_donor(mixed, donor, batch, label) < 1.1


def test_capture_mixing_is_nan_without_repeated_donors():
    donor = np.repeat([0, 1], 20)
    latent = np.random.default_rng(0).normal(size=(40, 2))
    assert np.isnan(m.capture_mixing_within_donor(latent, donor, donor, np.zeros(40)))


def test_paired_difference():
    out = m.paired_difference(pd.Series([2.0, 3.0, 4.0]), pd.Series([1.0, 1.0, 1.0]))
    assert out == {"mean": 2.0, "sd": 1.0, "n": 3}


def test_non_dominated_respects_floors():
    scores = pd.DataFrame({"x": [0.9, 0.5, 0.91], "y": [0.9, 0.5, 0.40]}, index=["good", "bad", "tradeoff"])
    floors = pd.Series({"x": 0.05, "y": 0.05})
    assert m.non_dominated(scores, floors) == ["good"]
    floors["y"] = 1.0
    assert m.non_dominated(scores, floors) == ["good", "tradeoff"]


def test_marker_stem_handles_antibody_and_gene_names():
    names = ["CD8a_TotalSeqB", "CD3_PROT", "FCGR3A_ADT", "MS4A1_ADT", "CD8A_ADT"]
    assert [m.marker_stem(n) for n in names] == ["CD8", "CD3", "CD16", "CD20", "CD8"]


def test_native_log1p_rmse_aligns_by_name():
    truth = _frame(P=[0.0, 1.0, 3.0, 7.0], Q=[1.0] * 4)
    assert m.native_log1p_rmse(truth.iloc[::-1], truth) == 0.0
    off = _frame(P=[np.e - 1] * 4)
    assert np.isclose(m.native_log1p_rmse(off, _frame(P=[0.0] * 4)), 1.0)
