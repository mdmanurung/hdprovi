"""Per-cell native-count intervals: protein_native_intervals, calibrate_protein_intervals, and the
quantiles option of get_protein_noise_decomposition."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from hdprovi import HDProVI, calibrate_protein_intervals, protein_native_intervals
from hdprovi.preprocessing import estimate_adt_ambient
from tests._simulate_adt import ISOTYPES, simulate_citeseq

QS = (0.025, 0.5, 0.975)


def _model(adata, profile, seed):
    torch.manual_seed(seed)
    model = HDProVI(
        adata,
        sample_key="donor",
        ambient_profile=profile,
        n_latent=4,
        protein_noise_model="ambient_isotype",
        isotype_names=ISOTYPES,
    )
    model.is_trained_ = True
    return model


@pytest.fixture(scope="module")
def fitted():
    adata, _, empties = simulate_citeseq(seed=0, cells_per_donor=30, n_empty=800)
    profile = estimate_adt_ambient(
        empties["raw_counts"],
        empties["raw_barcodes"],
        adata.obs_names,
        empties["feature_names"],
        adt_features=empties["adt_features"],
    )
    HDProVI.setup_anndata(adata, protein_expression_obsm_key="protein", sample_key="donor", batch_key="batch")
    # two "seeds": same data and setup, different initial weights
    return [_model(adata, profile, 0), _model(adata, profile, 1)], adata


def _observed(adata, columns):
    # independent of the package: the raw protein matrix, as given to setup_anndata
    prot = adata.obsm["protein"]
    return prot[columns].to_numpy(float) if isinstance(prot, pd.DataFrame) else None


def test_decomposition_default_has_no_interval_keys(fitted):
    (model, _), adata = fitted
    out = model.get_protein_noise_decomposition(adata, n_draws=2)
    assert not any(k.startswith("native_count_") for k in out)


def test_decomposition_quantiles_bounded_by_observed(fitted):
    (model, _), adata = fitted
    with pytest.warns(UserWarning, match="noisy interval tails"):
        out = model.get_protein_noise_decomposition(adata, n_draws=20, quantiles=QS)
    lo, med, hi = (out[f"native_count_q{q:g}"] for q in QS)
    assert list(lo.columns) == list(out["native"].columns)  # isotypes dropped as for the means
    assert (lo.values <= med.values).all() and (med.values <= hi.values).all()
    assert (lo.values >= 0).all()
    observed = _observed(adata, lo.columns)
    assert observed is not None
    # native counts split the observed count, so no draw exceeds it
    assert (hi.values <= observed + 1e-6).all()


def test_intervals_reproducible_and_keep_global_rng(fitted):
    models, adata = fitted
    state = torch.get_rng_state().clone()
    a = protein_native_intervals(models, adata, n_draws=30, random_state=7)
    assert torch.equal(state, torch.get_rng_state())
    b = protein_native_intervals(models, adata, n_draws=30, random_state=7)
    for key in a:
        pd.testing.assert_frame_equal(a[key], b[key])


def test_pooled_intervals_report_between_seed_share(fitted):
    models, adata = fitted
    single = protein_native_intervals(models[0], adata, n_draws=30)
    pooled = protein_native_intervals(models, adata, n_draws=30)
    assert set(pooled) == {"q0.025", "q0.5", "q0.975", "mean", "between_seed_share"}
    assert (single["between_seed_share"].values == 0).all()
    share = pooled["between_seed_share"].values
    assert np.nanmin(share) >= 0 and np.nanmax(share) <= 1 + 1e-6
    assert pooled["mean"].shape == single["mean"].shape


def test_intervals_subset_and_order_follow_indices(fitted):
    (model, _), adata = fitted
    idx = np.array([5, 0, 3])
    out = protein_native_intervals(model, adata, idx, n_draws=10)
    assert list(out["q0.5"].index) == list(adata.obs_names[idx])


@pytest.mark.parametrize("bad", [(0.0, 0.5), (0.5, 1.0), ()])
def test_intervals_reject_bad_quantiles(fitted, bad):
    (model, _), adata = fitted
    with pytest.raises(ValueError, match="quantiles"):
        protein_native_intervals(model, adata, quantiles=bad, n_draws=5)


def test_intervals_need_a_model():
    with pytest.raises(ValueError, match="at least one model"):
        protein_native_intervals([])


def _toy_intervals():
    # 10 control cells (native = 0) and 5 other cells, 3 proteins
    cells = [f"c{i}" for i in range(15)]
    lo = pd.DataFrame(0.0, index=cells, columns=["A", "B", "C"])
    lo.loc["c0":"c9", "A"] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 2]  # 1 of 10 above 0 by 2 counts
    lo.loc["c0":"c9", "C"] = [5] * 10  # always above 0 by 5 counts: protein-specific bias
    hi = lo + 3
    return {"q0.025": lo, "q0.975": hi}, [f"c{i}" for i in range(10)]


def test_calibrate_picks_smallest_offset_and_flags_proteins():
    intervals, controls = _toy_intervals()
    res = calibrate_protein_intervals(intervals, controls, target=0.95, max_offset=20)
    # offset 0: 19/30 covered; offset 2: 20/30; offset 5: 30/30
    assert res["offset"] == 5
    assert res["pooled_coverage"] == pytest.approx(1.0)
    assert res["proteins"]["status"].tolist() == ["calibrated"] * 3
    assert (res["lower"].values >= 0).all()
    np.testing.assert_allclose(res["upper"].values, intervals["q0.975"].values + 5)


def test_calibrate_flags_protein_when_offset_capped():
    intervals, controls = _toy_intervals()
    res = calibrate_protein_intervals(intervals, controls, target=0.6, max_offset=20)
    # offset 0 already gives 19/30 = 0.633 >= 0.6, but protein C is never covered
    assert res["offset"] == 0
    assert dict(res["proteins"]["status"]) == {"A": "calibrated", "B": "calibrated", "C": "uncalibrated"}
    assert res["pooled_within_tolerance"] is False  # 0.633 vs 0.6 is outside +/- 0.02


def test_calibrate_reports_failure_when_no_offset_reaches_target():
    intervals, controls = _toy_intervals()
    res = calibrate_protein_intervals(intervals, controls, target=0.95, max_offset=1)
    assert res["offset"] is None
    assert (res["proteins"]["status"] == "uncalibrated").all()
    assert res["pooled_within_tolerance"] is False


def test_calibrate_rejects_unknown_controls_and_keys():
    intervals, _ = _toy_intervals()
    with pytest.raises(KeyError, match="control cells"):
        calibrate_protein_intervals(intervals, ["nope"])
    with pytest.raises(KeyError, match="q0.05"):
        calibrate_protein_intervals(intervals, ["c0"], lower="q0.05")


def test_calibrate_accepts_entry_mask():
    intervals, _ = _toy_intervals()
    mask = pd.DataFrame(False, index=intervals["q0.025"].index, columns=["A", "B", "C"])
    mask.loc[[f"c{i}" for i in range(10)], "A"] = True  # protein A known absent in the control cells only
    res = calibrate_protein_intervals(intervals, mask, target=0.95)
    assert res["offset"] == 2  # 9/10 at offset 0, 10/10 at offset 2
    assert dict(res["proteins"]["status"]) == {"A": "calibrated", "B": "no controls", "C": "no controls"}
    with pytest.raises(KeyError, match="cover every cell"):
        calibrate_protein_intervals(intervals, mask.iloc[:5])


def _reference_native_mean(model, adata, idx, n_draws, mode, *, outlier_bg_prob=0.01):
    """E[native count] per cell and protein, from the module's outputs and each mode's own
    definition of the native share (not the code under test)."""
    from scvi import REGISTRY_KEYS

    torch.manual_seed(3)
    mod = model.module
    mod.eval()
    tensors = next(iter(model._make_data_loader(adata=adata, indices=idx, batch_size=len(idx))))
    with torch.inference_mode():
        inf = mod.inference(**mod._get_inference_input(tensors), n_samples=n_draws)
        gen = mod.generative(**mod._get_generative_input(tensors, inf))
    py_, eff = gen["py_"], gen["per_batch_efficiency"]
    y = tensors[REGISTRY_KEYS.PROTEIN_EXP_KEY].float()
    pos = torch.nan_to_num(
        mod._bayes_posterior_positivity(
            y,
            eff * py_["rate_back"],
            eff * py_["rate_fore"],
            None,
            py_["r"],
            mixing_logits=py_["mixing"],
            outlier_bg_prob=outlier_bg_prob,
        )
    )
    if mode == "totalvi":
        share = (py_["fore_scale"] - 1.0) / py_["fore_scale"]
    else:
        share = py_["native_mean"] / py_["rate_fore"]
    return (pos * share.clamp(0, 1) * y).mean(dim=0).numpy()


@pytest.mark.parametrize("mode", ["ambient_isotype", "totalvi"])
def test_draw_mean_matches_native_share(fitted, mode):
    (model, _), adata = fitted
    if mode == "totalvi":
        torch.manual_seed(0)
        model = HDProVI(adata, sample_key="donor", n_latent=4, protein_noise_model="totalvi")
        model.is_trained_ = True
    idx = np.arange(20)
    out = protein_native_intervals(model, adata, idx, n_draws=1500, drop_isotypes=False)
    ref = _reference_native_mean(model, adata, idx, 1500, mode)
    # per-protein totals over 20 cells agree within Monte Carlo error; a biased share would not
    np.testing.assert_allclose(out["mean"].to_numpy().sum(0), ref.sum(0), rtol=0.1, atol=1.0)


def test_rows_follow_requested_order(fitted):
    (model, _), adata = fitted
    a = protein_native_intervals(model, adata, [5, 0, 3], n_draws=2000)["mean"]
    b = protein_native_intervals(model, adata, [0, 3, 5], n_draws=2000)["mean"]
    np.testing.assert_allclose(a.sum(1).to_numpy(), b.loc[a.index].sum(1).to_numpy(), rtol=0.1, atol=1.0)


def test_between_seed_share_small_for_identical_fits(fitted):
    (model, _), adata = fitted
    share = protein_native_intervals([model, model], adata, np.arange(30), n_draws=400)["between_seed_share"]
    # same weights twice: seed means differ by draw noise only, about 1 / n_draws of the variance
    assert np.nanmean(share.to_numpy()) < 0.02


def test_intervals_nan_for_unmeasured_proteins(synthetic_mixed_panel_mudata):
    from hdprovi.preprocessing import estimate_adt_ambient_per_sample

    fx = synthetic_mixed_panel_mudata
    mdata = fx["mdata"]
    ambient = estimate_adt_ambient_per_sample(
        {sid: fx["lanes"][sid] for sid in ["S_0", "S_1", "S_2", "S_3"]},
        adt_features=fx["adt_features"],
        index_key="sample",
        method="umi_window",
        shrinkage="empirical_bayes",
    )
    HDProVI.setup_mudata(
        mdata,
        rna_layer="counts",
        protein_layer="counts",
        sample_key="sample",
        batch_key="batch",
        modalities={"rna_layer": "rna", "protein_layer": "prot", "sample_key": "rna", "batch_key": "rna"},
    )
    model = HDProVI(
        mdata,
        sample_key="sample",
        protein_noise_model="ambient_isotype",
        ambient_profile=ambient,
        isotype_names=fx["isotype_names"],
        measured_proteins_by_sample=fx["measured_by_sample"],
        n_latent=4,
    )
    model.is_trained_ = True
    out = protein_native_intervals(model, mdata, n_draws=5)["q0.5"]
    samples = mdata["rna"].obs.loc[out.index, "sample"].astype(str)
    for sample, measured in fx["measured_by_sample"].items():
        rows = out.loc[(samples == sample).to_numpy()]
        unmeasured = [p for p in out.columns if p not in set(measured)]
        assert rows[unmeasured].isna().all().all()
        assert rows[[p for p in out.columns if p in set(measured)]].notna().all().all()


def test_calibrate_rejects_duplicate_cell_names():
    intervals, controls = _toy_intervals()
    dup = {k: pd.concat([v, v.iloc[:1]]) for k, v in intervals.items()}
    with pytest.raises(ValueError, match="duplicate"):
        calibrate_protein_intervals(dup, controls)
