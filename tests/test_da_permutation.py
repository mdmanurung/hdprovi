"""Donor-level permutation test of differential abundance (roadmap decisions G29, G45)."""

from math import comb

import numpy as np
import pandas as pd
import pytest
import scvi

import mrtotalvi._stats as stats
from mrtotalvi import MrTotalVI


def _obs(n_per_level=8, cells_per_sample=3):
    samples = [f"s{i:02d}" for i in range(2 * n_per_level)]
    rows = [
        {"sample": s, "cond": "A" if i < n_per_level else "B", "ct": "T" if c < 2 else "M"}
        for i, s in enumerate(samples)
        for c in range(cells_per_sample)
    ]
    obs = pd.DataFrame(rows)
    obs.index = [f"c{i}" for i in range(len(obs))]
    return obs, samples


def _stub(monkeypatch, per_sample_value):
    """Replace the density pass with an aggregator whose group score is the mean sample value."""
    values = pd.Series(per_sample_value)

    def fake(*_args, **_kwargs):
        def aggregate(group_samples):
            return np.full(_stub.n_cells, values.loc[list(group_samples)].mean())

        return None, aggregate

    monkeypatch.setattr(stats, "differential_abundance", fake)


def _run(obs, samples, **kwargs):
    adata = type("A", (), {"obs": obs})()
    _stub.n_cells = len(obs)
    return stats.differential_abundance_test(
        None,
        adata=adata,
        sample_key="sample",
        sample_cov_key="cond",
        groupby="ct",
        validated_sample_order=samples,
        density_estimator="knn",
        **kwargs,
    )


def test_label_permutations_exact_and_random():
    rng = np.random.default_rng(0)
    splits, exact = stats._label_permutations(4, 8, 10000, 99, rng)
    assert exact and len(splits) == comb(8, 4) == 70
    splits, exact = stats._label_permutations(8, 16, 100, 99, rng)
    assert not exact and len(splits) == 99


def test_perfect_separation_gives_the_smallest_exact_pvalue(monkeypatch):
    obs, samples = _obs()
    _stub(monkeypatch, {s: (1.0 if i < 8 else 0.0) for i, s in enumerate(samples)})
    # 8 v 8 has C(16, 8) = 12870 splits, above the default max_exact of 10000 (G45).
    assert not _run(obs, samples, n_permutations=9)["exact"].any()
    result = _run(obs, samples, max_exact=20000)
    # Two-sided: the observed split and its complement both reach |statistic| = 1.
    assert result["exact"].all()
    assert result["n_permutations"].iloc[0] == comb(16, 8)
    np.testing.assert_allclose(result["statistic"].to_numpy(), 1.0)
    np.testing.assert_allclose(result["pvalue"].to_numpy(), 2 / comb(16, 8))


def test_no_difference_gives_pvalue_one(monkeypatch):
    obs, samples = _obs()
    _stub(monkeypatch, dict.fromkeys(samples, 0.5))
    result = _run(obs, samples, max_exact=20000)
    np.testing.assert_allclose(result["statistic"].to_numpy(), 0.0)
    np.testing.assert_allclose(result["pvalue"].to_numpy(), 1.0)
    np.testing.assert_allclose(result["padj"].to_numpy(), 1.0)


def test_random_permutations_use_plus_one_pvalue(monkeypatch):
    obs, samples = _obs()
    _stub(monkeypatch, {s: (1.0 if i < 8 else 0.0) for i, s in enumerate(samples)})
    result = _run(obs, samples, max_exact=10, n_permutations=199, random_state=1)
    assert not result["exact"].any()
    # With 199 random splits the observed extreme is almost never matched: p = (1 + b) / 200.
    assert (result["pvalue"] >= 1 / 200).all()
    assert (result["pvalue"] <= 5 / 200).all()


def test_design_checks(monkeypatch):
    obs, samples = _obs(n_per_level=4)
    _stub(monkeypatch, dict.fromkeys(samples, 0.0))
    with pytest.raises(ValueError, match="at least 8 samples"):
        _run(obs, samples)
    with pytest.raises(ValueError, match="'posterior' is not calibrated"):
        stats.differential_abundance_test(
            None,
            adata=type("A", (), {"obs": obs})(),
            sample_key="sample",
            sample_cov_key="cond",
            groupby="ct",
            validated_sample_order=samples,
            density_estimator="posterior",
        )


def test_model_method_runs_end_to_end():
    scvi.settings.seed = 0
    adata = scvi.data.synthetic_iid(batch_size=40, n_genes=8, n_proteins=3, n_batches=2, n_labels=2)
    adata.obs["sample"] = np.asarray([f"s{i % 4}" for i in range(adata.n_obs)])
    adata.obs["cond"] = np.where(adata.obs["sample"].isin(["s0", "s1"]), "A", "B")
    MrTotalVI.setup_anndata(adata, protein_expression_obsm_key="protein_expression", sample_key="sample")
    model = MrTotalVI(adata, sample_key="sample", n_latent=3, n_latent_u=2)
    model.train(max_epochs=1, accelerator="cpu", batch_size=40)
    result = model.differential_abundance_test(
        "cond", "labels", density_estimator="knn", knn_k=5, min_samples_per_group=2
    )
    assert set(result.index) == set(adata.obs["labels"].astype(str))
    assert result["exact"].all() and (result["n_permutations"] == comb(4, 2)).all()
    assert result["pvalue"].between(0, 1).all()


# --- strata: permute the labels only within strata (feat/da-test-strata) -------------------


def _obs_strata(sex_of_sample):
    """Eight samples, s00-s03 level A and s04-s07 level B, with a per-sample ``sex`` column."""
    obs, samples = _obs()
    obs = obs[obs["sample"].isin(samples[:4] + samples[8:12])].copy()
    keep = samples[:4] + samples[8:12]
    obs["cond"] = np.where(obs["sample"].isin(samples[:4]), "A", "B")
    obs["sex"] = obs["sample"].map(dict(zip(keep, sex_of_sample, strict=True)))
    return obs, keep


_BALANCED_SEX = ["F", "F", "M", "M", "F", "F", "M", "M"]  # each sex: 2 A and 2 B
_CONFOUNDED_SEX = ["F", "F", "F", "M", "F", "M", "M", "M"]  # F: 3 A and 1 B; M: 1 A and 3 B


def test_strata_default_is_unchanged(monkeypatch):
    # Golden values from the code before the strata argument (random_state=1, 199 splits; exact 8 v 8).
    obs, samples = _obs()
    _stub(monkeypatch, {s: (i % 5) * 0.3 + (0.4 if i < 8 else 0.0) for i, s in enumerate(samples)})
    random_split = _run(obs, samples, max_exact=10, n_permutations=199, random_state=1)
    np.testing.assert_array_equal(random_split["pvalue"].to_numpy(), [0.36, 0.36])
    exact = _run(obs, samples, max_exact=20000)
    np.testing.assert_allclose(exact["pvalue"].to_numpy(), 4034 / 12870, rtol=0, atol=1e-15)
    for kwargs in ({"max_exact": 10, "n_permutations": 199, "random_state": 1}, {"max_exact": 20000}):
        pd.testing.assert_frame_equal(_run(obs, samples, strata=None, **kwargs), _run(obs, samples, **kwargs))


def test_stratified_permutations_keep_the_count_of_group_a_per_stratum():
    codes = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2])
    is_a = np.array([1, 1, 0, 0, 1, 0, 0, 0, 0, 1, 1], dtype=bool)
    expected = {0: 2, 1: 1, 2: 2}
    exact, is_exact = stats._stratified_label_permutations(codes, is_a, 10000, 99, np.random.default_rng(0))
    assert is_exact and len(exact) == comb(4, 2) * comb(5, 1) * comb(2, 2) == 30
    assert len({tuple(s) for s in exact}) == 30
    assert tuple(np.flatnonzero(is_a)) in {tuple(s) for s in exact}
    rand, is_exact = stats._stratified_label_permutations(codes, is_a, 5, 99, np.random.default_rng(0))
    assert not is_exact and len(rand) == 99
    for split in exact + rand:
        assert {c: int(np.isin(np.flatnonzero(codes == c), split).sum()) for c in expected} == expected


def test_strata_exact_pvalue_on_a_tiny_design(monkeypatch):
    obs, samples = _obs_strata(_BALANCED_SEX)
    _stub(monkeypatch, {s: (1.0 if i < 4 else 0.0) for i, s in enumerate(samples)})
    kwargs = {"min_samples_per_group": 4}
    plain = _run(obs, samples, **kwargs)
    assert (plain["n_permutations"] == comb(8, 4)).all()
    np.testing.assert_allclose(plain["pvalue"].to_numpy(), 2 / 70)
    stratified = _run(obs, samples, strata="sex", **kwargs)
    # Two sexes, each 2 A of 4: C(4,2)^2 = 36 splits; only the observed split and its complement reach 1.
    assert stratified["exact"].all() and (stratified["n_permutations"] == 36).all()
    np.testing.assert_allclose(stratified["pvalue"].to_numpy(), 2 / 36)
    np.testing.assert_allclose(stratified["statistic"].to_numpy(), 1.0)


def test_strata_remove_confounding_by_the_stratifier(monkeypatch):
    obs, samples = _obs_strata(_CONFOUNDED_SEX)
    # The sample value follows sex only; condition has no effect inside a sex.
    _stub(monkeypatch, {s: (1.0 if x == "F" else 0.0) for s, x in zip(samples, _CONFOUNDED_SEX, strict=True)})
    kwargs = {"min_samples_per_group": 4}
    plain = _run(obs, samples, **kwargs)
    # k = number of females among group A: |2k - 4| / 4 >= 0.5 for k in {0, 1, 3, 4}: 34 of 70 splits.
    np.testing.assert_allclose(plain["pvalue"].to_numpy(), 34 / 70)
    stratified = _run(obs, samples, strata=["sex"], **kwargs)
    assert (stratified["n_permutations"] == comb(4, 3) * comb(4, 1)).all()
    np.testing.assert_allclose(stratified["statistic"].to_numpy(), 0.5)
    np.testing.assert_allclose(stratified["pvalue"].to_numpy(), 1.0)
    random_split = _run(obs, samples, strata="sex", max_exact=5, n_permutations=50, random_state=3, **kwargs)
    assert not random_split["exact"].any()
    np.testing.assert_allclose(random_split["pvalue"].to_numpy(), 1.0)


def test_strata_two_columns_form_the_cross(monkeypatch):
    obs, samples = _obs_strata(_BALANCED_SEX)
    obs["band"] = obs["sample"].map({s: ("young" if i % 2 == 0 else "old") for i, s in enumerate(samples)})
    _stub(monkeypatch, {s: (1.0 if i < 4 else 0.0) for i, s in enumerate(samples)})
    with pytest.warns(UserWarning, match="cannot reach"):
        result = _run(obs, samples, strata=["sex", "band"], min_samples_per_group=4)
    # sex x band cells hold two samples each, one per level of cond: 2^4 = 16 splits.
    assert (result["n_permutations"] == 16).all()


def test_strata_design_checks(monkeypatch):
    obs, samples = _obs_strata(_BALANCED_SEX)
    _stub(monkeypatch, dict.fromkeys(samples, 0.0))
    kwargs = {"min_samples_per_group": 4}
    with pytest.raises(KeyError, match="'age'"):
        _run(obs, samples, strata="age", **kwargs)
    uneven = obs.assign(sex=np.where(obs.index == obs.index[0], "M", obs["sex"]))
    with pytest.raises(ValueError, match="not constant within"):
        _run(uneven, samples, strata="sex", **kwargs)
    # Condition nested in the stratifier: no stratum holds both levels, so no label can move.
    nested = obs.assign(sex=np.where(obs["cond"] == "A", "F", "M"))
    with pytest.raises(ValueError, match="no permutation"):
        _run(nested, samples, strata="sex", **kwargs)


def test_model_method_strata_end_to_end():
    scvi.settings.seed = 0
    adata = scvi.data.synthetic_iid(batch_size=40, n_genes=8, n_proteins=3, n_batches=2, n_labels=2)
    adata.obs["sample"] = np.asarray([f"s{i % 4}" for i in range(adata.n_obs)])
    adata.obs["cond"] = np.where(adata.obs["sample"].isin(["s0", "s1"]), "A", "B")
    adata.obs["sex"] = np.where(adata.obs["sample"].isin(["s0", "s2"]), "F", "M")
    MrTotalVI.setup_anndata(adata, protein_expression_obsm_key="protein_expression", sample_key="sample")
    model = MrTotalVI(adata, sample_key="sample", n_latent=3, n_latent_u=2)
    model.train(max_epochs=1, accelerator="cpu", batch_size=40)
    with pytest.warns(UserWarning, match="cannot reach"):
        result = model.differential_abundance_test(
            "cond", "labels", density_estimator="knn", knn_k=5, min_samples_per_group=2, strata="sex"
        )
    # Each sex holds one A and one B sample: 2 x 2 = 4 splits.
    assert result["exact"].all() and (result["n_permutations"] == 4).all()
    assert result["pvalue"].between(0, 1).all()
    with pytest.raises(KeyError, match="'age'"):
        model.differential_abundance_test(
            "cond", "labels", density_estimator="knn", knn_k=5, min_samples_per_group=2, strata="age"
        )


def test_strata_with_missing_values_raise(monkeypatch):
    obs, samples = _obs_strata(_BALANCED_SEX)
    _stub(monkeypatch, dict.fromkeys(samples, 0.0))
    kwargs = {"min_samples_per_group": 4}
    # NaN in a strata column would form its own stratum; it must fail and name the sample.
    with_nan = obs.assign(sex=obs["sex"].mask(obs["sample"] == "s01"))
    with pytest.raises(ValueError, match=r"missing.*s01"):
        _run(with_nan, samples, strata="sex", **kwargs)
    with_none = obs.assign(sex=obs["sex"].astype(object).where(obs["sample"] != "s09", None))
    with pytest.raises(ValueError, match=r"missing.*s09"):
        _run(with_none, samples, strata=["sex"], **kwargs)
    categorical = obs.assign(sex=pd.Categorical(obs["sex"].mask(obs["sample"] == "s01")))
    with pytest.raises(ValueError, match="missing"):
        _run(categorical, samples, strata="sex", **kwargs)
    # Only a strata column is checked: NaN elsewhere in obs does not matter.
    other = obs.assign(extra=np.nan)
    assert len(_run(other, samples, strata="sex", **kwargs)) == 2


def test_warns_when_the_splits_cannot_reach_alpha(monkeypatch):
    obs, samples = _obs_strata(_BALANCED_SEX)
    _stub(monkeypatch, {s: (1.0 if i < 4 else 0.0) for i, s in enumerate(samples)})
    # Exact, strata: C(2,1)^4 = 16 splits, smallest p = 1/16 = 0.0625 > 0.05.
    obs["band"] = obs["sample"].map({s: ("young" if i % 2 == 0 else "old") for i, s in enumerate(samples)})
    with pytest.warns(UserWarning, match=r"16 .*cannot reach alpha=0\.05"):
        _run(obs, samples, strata=["sex", "band"], min_samples_per_group=4)
    # Exact, no strata: 2 v 2 gives 6 splits.
    small, small_samples = _obs_strata(_BALANCED_SEX)
    keep = ["s00", "s01", "s08", "s09"]
    small = small[small["sample"].isin(keep)]
    with pytest.warns(UserWarning, match=r"6 .*cannot reach"):
        _run(small, keep, min_samples_per_group=2)
    # Random splits: p = (1 + b) / (1 + n) is at least 1 / 11 for 10 splits.
    with pytest.warns(UserWarning, match=r"11 .*cannot reach"):
        _run(obs, samples, max_exact=5, n_permutations=10, random_state=0, min_samples_per_group=4)


def test_no_warning_when_the_splits_can_reach_alpha(monkeypatch):
    import warnings

    obs, samples = _obs_strata(_BALANCED_SEX)
    _stub(monkeypatch, {s: (1.0 if i < 4 else 0.0) for i, s in enumerate(samples)})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _run(obs, samples, min_samples_per_group=4)  # 70 splits
        _run(obs, samples, strata="sex", min_samples_per_group=4)  # 36 splits
        _run(obs, samples, max_exact=5, n_permutations=19, random_state=0, min_samples_per_group=4)  # 1/20
