"""ADR-0011: ambient calibration and the opt-in protein noise models."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from hdprovi import HDProVI
from hdprovi._exceptions import AmbientProfileError, FeatureMismatchError
from hdprovi.preprocessing import (
    AmbientProfile,
    LaneAmbientInput,
    estimate_adt_ambient,
    estimate_adt_ambient_per_sample,
)
from tests._simulate_adt import ISOTYPES, simulate_citeseq


@pytest.fixture(scope="module")
def sim():
    adata, truth, empties = simulate_citeseq(seed=0, cells_per_donor=40, n_empty=800)
    profile = estimate_adt_ambient(
        empties["raw_counts"],
        empties["raw_barcodes"],
        adata.obs_names,
        empties["feature_names"],
        adt_features=empties["adt_features"],
    )
    return adata, truth, empties, profile


def _model(sim, **kwargs):
    adata, _, _, profile = sim
    adata = adata.copy()
    HDProVI.setup_anndata(adata, protein_expression_obsm_key="protein", sample_key="donor", batch_key="batch")
    return HDProVI(adata, sample_key="donor", ambient_profile=profile, n_latent=4, **kwargs), adata


def test_profile_recovers_planted_composition(sim):
    _, truth, _, profile = sim
    planted = truth["composition"].values
    # Independent expectation: the simulator's planted Dirichlet composition.
    assert np.abs(profile.profile - planted).sum() < 0.05
    assert profile.profile.sum() == pytest.approx(1.0)
    assert profile.settings["prob"] == 0.995


def test_adt_only_selection_fails_closed(sim):
    adata, _, empties, _ = sim
    raw = empties["raw_counts"].tocsc()
    adt_cols = [empties["feature_names"].index(n) for n in empties["adt_features"]]
    # scAR's cutoff scales with feature count, so a 22-feature matrix selects nothing.
    with pytest.raises(ValueError, match="whole transcriptome"):
        estimate_adt_ambient(raw[:, adt_cols], empties["raw_barcodes"], adata.obs_names, empties["adt_features"])


def test_profile_rejects_mismatched_feature_names(sim):
    _, _, _, profile = sim
    with pytest.raises(ValueError, match="do not match"):
        profile.aligned(list(profile.feature_names[:-1]) + ["not_a_protein"])
    reordered = profile.aligned(profile.feature_names[::-1])
    np.testing.assert_allclose(reordered.profile, profile.profile[::-1])


def test_default_model_has_no_new_parameters(sim):
    model, _ = _model(sim)
    names = dict(model.module.named_parameters())
    assert not any(n.startswith(("nuisance_", "nuisance_encoder")) for n in names)
    assert model.module.protein_noise_model == "totalvi"


def test_profile_keeps_the_summed_droplet_counts(sim):
    _, _, _, profile = sim
    # Independent expectation: the profile is the normalised sum, so sum * profile = counts.
    assert profile.droplet_counts is not None
    np.testing.assert_allclose(profile.droplet_counts / profile.droplet_counts.sum(), profile.profile)
    rev = profile.aligned(profile.feature_names[::-1])
    np.testing.assert_allclose(rev.droplet_counts, profile.droplet_counts[::-1])


def test_isotype_mode_fails_closed_without_isotypes(sim):
    with pytest.raises(ValueError, match="at least one isotype"):
        _model(sim, protein_noise_model="ambient_isotype")


def test_unknown_isotype_name_fails(sim):
    with pytest.raises(ValueError, match="not on the protein axis"):
        _model(sim, protein_noise_model="ambient_isotype", isotype_names=["IgG_missing"])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"protein_noise_model": "ambient"},
        {"protein_noise_model": "ambient_isotype", "isotype_names": ISOTYPES},
        {"protein_background_source": "z_base"},
    ],
)
def test_opt_in_modes_train_and_decompose(sim, kwargs):
    model, adata = _model(sim, **kwargs)
    model.train(max_epochs=2, accelerator="cpu", batch_size=128)
    comp = model.get_protein_noise_decomposition(n_draws=3)
    for key in ("native", "ambient", "nonspecific", "observed"):
        assert np.isfinite(comp[key].values).all()
        assert (comp[key].values >= 0).all()
    # The free-ambient component exists only in the ambient modes.
    if kwargs.get("protein_noise_model", "totalvi") == "totalvi":
        assert (comp["ambient"].values == 0).all()
    else:
        assert (comp["ambient"].values > 0).all()
    if "isotype_names" in kwargs:
        assert not set(ISOTYPES) & set(comp["native"].columns)


def test_isotype_columns_have_no_native_term(sim):
    model, adata = _model(sim, protein_noise_model="ambient_isotype", isotype_names=ISOTYPES)
    tensors = next(iter(model._make_data_loader(adata=adata, batch_size=32)))
    out = model.module.protein_components(tensors)
    iso = model.module.isotype_index
    assert torch.all(out["native"][:, iso] == 0)


def test_counterfactual_decoding_succeeds_ambient_clean_in_opt_in_modes(sim):
    model, _ = _model(sim, protein_noise_model="ambient_isotype", isotype_names=ISOTYPES)
    z = torch.zeros(2, model.module.n_latent)
    lib = torch.ones(2, 1)
    batch = torch.zeros(2, 1, dtype=torch.long)
    out = model.module.decode_counterfactual(z, lib, batch)
    assert out["protein_native"].shape == (2, model.module.n_input_proteins)
    iso = model.module.isotype_index
    assert torch.isnan(out["protein_native"][:, iso]).all()
    target_cols = [i for i in range(model.module.n_input_proteins) if i not in set(iso.tolist())]
    assert torch.isfinite(out["protein_native"][:, target_cols]).all()
    assert (out["protein_native"][:, target_cols] >= 0).all()


def test_zbase_background_ignores_sample_switch(sim):
    model, adata = _model(sim, protein_background_source="z_base")
    tensors = next(iter(model._make_data_loader(adata=adata, batch_size=16)))
    module = model.module
    module.eval()
    with torch.no_grad():
        inf = module.inference(**module._get_inference_input(tensors))
        gen_in = module._get_generative_input(tensors, inf)
        a = module.generative(**gen_in)["py_"]["back_alpha"]
        # A different z with the same z_base: the background must not move.
        gen_in["z"] = gen_in["z"] + 1.0
        b = module.generative(**gen_in)["py_"]["back_alpha"]
    torch.testing.assert_close(a, b)


def test_per_batch_profiles_stack_in_registry_order():
    adata, _, empties = simulate_citeseq(seed=1, cells_per_donor=40, n_empty=800, batch_specific_ambient=True)
    by = empties["droplet_batch"]
    profiles = {
        b: estimate_adt_ambient(
            empties["raw_counts"][by == b],
            np.asarray(empties["raw_barcodes"])[by == b],
            adata.obs_names[(adata.obs["batch"] == b).to_numpy()],  # only the cells of this droplet set
            empties["feature_names"],
            adt_features=empties["adt_features"],
        )
        for b in np.unique(by)
    }
    HDProVI.setup_anndata(adata, protein_expression_obsm_key="protein", sample_key="donor", batch_key="batch")
    model = HDProVI(adata, sample_key="donor", ambient_profile=profiles, protein_noise_model="ambient", n_latent=4)
    table = model.module.ambient_profile.numpy()
    np.testing.assert_allclose(table[0], profiles["well0"].profile, rtol=1e-5)
    np.testing.assert_allclose(table[1], profiles["well1"].profile, rtol=1e-5)
    with pytest.raises(ValueError, match="No ambient profile"):
        HDProVI(adata, sample_key="donor", ambient_profile={"well0": profiles["well0"]}, protein_noise_model="ambient")


@pytest.mark.parametrize("batch_size", [2, 256])  # 2 crosses minibatch boundaries
def test_decomposition_follows_request_order_on_backed_adata(sim, tmp_path, batch_size):
    """scvi sorts backed minibatches; the returned rows must follow the requested order."""
    import anndata as ad

    model, adata = _model(sim, protein_noise_model="ambient")
    model.is_trained_ = True  # request order is the subject here, not fitting
    adata.write_h5ad(tmp_path / "a.h5ad")
    backed = ad.read_h5ad(tmp_path / "a.h5ad", backed="r")
    model._validate_anndata(backed)
    request = np.array([37, 2, 25, 0, 30, 1, 2])  # unsorted, with a duplicate
    # Both calls load the same unique rows in ascending order, so with the same seed
    # they draw the same posterior samples; only the final reordering differs.
    torch.manual_seed(0)
    ref = model.get_protein_noise_decomposition(backed, indices=np.unique(request), batch_size=batch_size)
    torch.manual_seed(0)
    out = model.get_protein_noise_decomposition(backed, indices=request, batch_size=batch_size)
    for key in ("native", "ambient", "nonspecific", "observed", "foreground_probability"):
        assert list(out[key].index) == list(backed.obs_names[request])
        np.testing.assert_allclose(out[key].values, ref[key].loc[backed.obs_names[request]].values, rtol=1e-6)


def test_per_batch_profiles_accept_numeric_batch_keys():
    adata, _, empties = simulate_citeseq(seed=1, cells_per_donor=40, n_empty=800, batch_specific_ambient=True)
    adata.obs["batch_num"] = adata.obs["batch"].map({"well0": 0, "well1": 1}).astype(int)
    by = empties["droplet_batch"]
    profiles = {
        int(b[-1]): estimate_adt_ambient(
            empties["raw_counts"][by == b],
            np.asarray(empties["raw_barcodes"])[by == b],
            adata.obs_names[(adata.obs["batch"] == b).to_numpy()],  # only the cells of this droplet set
            empties["feature_names"],
            adt_features=empties["adt_features"],
        )
        for b in np.unique(by)
    }
    HDProVI.setup_anndata(adata, protein_expression_obsm_key="protein", sample_key="donor", batch_key="batch_num")
    model = HDProVI(adata, sample_key="donor", ambient_profile=profiles, protein_noise_model="ambient", n_latent=4)
    np.testing.assert_allclose(model.module.ambient_profile.numpy()[0], profiles[0].profile, rtol=1e-5)
    np.testing.assert_allclose(model.module.ambient_profile.numpy()[1], profiles[1].profile, rtol=1e-5)
    # Float batch labels (as read from a column with NaNs) match integer keys, and back.
    adata.obs["batch_float"] = adata.obs["batch_num"].astype(float)
    HDProVI.setup_anndata(adata, protein_expression_obsm_key="protein", sample_key="donor", batch_key="batch_float")
    model = HDProVI(adata, sample_key="donor", ambient_profile=profiles, protein_noise_model="ambient", n_latent=4)
    np.testing.assert_allclose(model.module.ambient_profile.numpy()[1], profiles[1].profile, rtol=1e-5)
    HDProVI.setup_anndata(adata, protein_expression_obsm_key="protein", sample_key="donor", batch_key="batch_num")
    float_keys = {float(k): v for k, v in profiles.items()}
    model = HDProVI(adata, sample_key="donor", ambient_profile=float_keys, protein_noise_model="ambient", n_latent=4)
    np.testing.assert_allclose(model.module.ambient_profile.numpy()[1], profiles[1].profile, rtol=1e-5)
    with pytest.raises(ValueError, match="collide as strings"):
        HDProVI(
            adata,
            sample_key="donor",
            ambient_profile={0: profiles[0], 1: profiles[1], "1": profiles[1]},
            protein_noise_model="ambient",
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"protein_noise_model": "ambient"},
        {"protein_noise_model": "ambient_isotype", "isotype_names": ISOTYPES},
        {"protein_background_source": "z_base"},
    ],
)
def test_observed_equals_the_likelihood_mixture_mean(sim, kwargs):
    """observed = eff * (pi * mean_back + (1 - pi) * mean_fore), rebuilt from the model."""
    model, adata = _model(sim, **kwargs)
    module = model.module
    module.eval()
    tensors = next(iter(model._make_data_loader(adata=adata, batch_size=32)))
    torch.manual_seed(0)
    out = module.protein_components(tensors)
    torch.manual_seed(0)
    with torch.no_grad():
        inf = module.inference(**module._get_inference_input(tensors))
        gen = module.generative(**module._get_generative_input(tensors, inf))
    py_, eff = gen["py_"], gen["per_batch_efficiency"]
    pi = torch.sigmoid(py_["mixing"])
    amb = py_["ambient_mean"]
    if kwargs.get("protein_noise_model") == "ambient_isotype":
        back = amb + py_["nonspecific_mean"]
        fore = back + py_["native_mean"]
        # Free ambient is the burden times this batch's profile row.
        np.testing.assert_allclose(
            amb.numpy(), (torch.exp(inf["log_c"]) * module.ambient_profile[0]).numpy(), rtol=1e-5
        )
    else:
        b_mean = torch.exp(py_["back_alpha"] + 0.5 * py_["back_beta"].square())
        back = amb + b_mean
        fore = amb + b_mean * py_["fore_scale"]
    expected = eff * (pi * back + (1 - pi) * fore)
    np.testing.assert_allclose(out["observed"].numpy(), expected.numpy(), rtol=1e-4)


def test_iterations_must_be_positive(sim):
    _, _, empties, _ = sim
    adata = sim[0]
    with pytest.raises(ValueError, match="iterations must be a positive integer"):
        estimate_adt_ambient(
            empties["raw_counts"],
            empties["raw_barcodes"],
            adata.obs_names,
            empties["feature_names"],
            adt_features=empties["adt_features"],
            iterations=0,
        )


def test_protein_absent_from_empties_warns(sim):
    adata, _, empties, _ = sim
    raw = empties["raw_counts"].tolil()
    col = empties["feature_names"].index(empties["adt_features"][0])
    is_cell = np.isin(empties["raw_barcodes"], adata.obs_names)
    raw[np.flatnonzero(~is_cell), col] = 0
    with pytest.warns(UserWarning, match="not estimable"):
        estimate_adt_ambient(
            raw.tocsr(),
            empties["raw_barcodes"],
            adata.obs_names,
            empties["feature_names"],
            adt_features=empties["adt_features"],
        )


def test_decomposition_drops_isotypes_with_integer_protein_names(sim):
    # Integer protein column labels: isotype_names are matched as strings at setup,
    # so the decomposition must compare str names too, or isotypes leak through.
    import dataclasses

    adata, truth, empties, profile = sim
    adata = adata.copy()
    old = list(adata.obsm["protein"].columns)
    adata.obsm["protein"].columns = range(len(old))
    int_profile = dataclasses.replace(profile, feature_names=[old.index(str(n)) for n in profile.feature_names])
    iso = [str(old.index(n)) for n in ISOTYPES]
    HDProVI.setup_anndata(adata, protein_expression_obsm_key="protein", sample_key="donor", batch_key="batch")
    model = HDProVI(
        adata,
        sample_key="donor",
        ambient_profile=int_profile,
        n_latent=4,
        protein_noise_model="ambient_isotype",
        isotype_names=iso,
    )
    model.is_trained_ = True
    out = model.get_protein_noise_decomposition(indices=np.arange(8), n_draws=2)
    for frame in out.values():
        assert not set(map(str, frame.columns)) & set(iso)
        assert frame.shape[1] == len(old) - len(iso)


def test_fractional_counts_are_refused_like_setup_anndata(sim):
    """500.002 per droplet is 0.002 off an integer: the shared raw-count validator refuses it (atol 1e-8)."""
    adata, _, empties, _ = sim
    raw = empties["raw_counts"].tocsr().astype(np.float64)
    raw.data[0] = 500.002  # the review's case: inside np.allclose's default rtol (5e-3) but not an integer count
    with pytest.raises(ValueError, match="integer counts"):
        estimate_adt_ambient(
            raw,
            empties["raw_barcodes"],
            adata.obs_names,
            empties["feature_names"],
            adt_features=empties["adt_features"],
        )


def test_per_sample_ambient_profile_scar_umi_window_and_eb_shrinkage(synthetic_multidonor_citeseq):
    lanes_raw = synthetic_multidonor_citeseq["lanes"]
    adt_features = synthetic_multidonor_citeseq["adt_features"]
    truth_rates = synthetic_multidonor_citeseq["truth"]["true_ambient_rates"]

    lane_inputs = {
        sid: LaneAmbientInput(
            raw_counts=spec["raw_X"],
            raw_barcodes=spec["raw_barcodes"],
            cell_barcodes=spec["cell_barcodes"],
            feature_names=spec["feature_names"],
            adt_features=adt_features,
        )
        for sid, spec in lanes_raw.items()
    }

    prof_scar = estimate_adt_ambient_per_sample(lane_inputs, adt_features=adt_features, index_key="sample", prob=0.5)
    assert prof_scar.index_key == "sample"
    assert prof_scar.rates.shape == (8, len(adt_features))
    np.testing.assert_allclose(prof_scar.rates.sum(axis=1).to_numpy(), 1.0, atol=1e-6)
    # Treated samples have elevated P_2/P_3 ambient share compared to control samples
    ctrl_p2 = prof_scar.rates.loc[["S_0", "S_1", "S_2", "S_3"], "P_2"].mean()
    trt_p2 = prof_scar.rates.loc[["S_4", "S_5", "S_6", "S_7"], "P_2"].mean()
    assert trt_p2 > 2.0 * ctrl_p2

    # Empirical Bayes shrinkage pulls lane rates strictly closer to the cohort pooled mean
    prof_eb = estimate_adt_ambient_per_sample(
        lane_inputs,
        adt_features=adt_features,
        index_key="sample",
        prob=0.5,
        shrinkage="empirical_bayes",
        eb_prior_strength=5000.0,
    )
    pooled_est = prof_scar.rates.mean(axis=0).to_numpy()
    dist_raw = np.abs(prof_scar.rates.to_numpy() - pooled_est).mean()
    dist_eb = np.abs(prof_eb.rates.to_numpy() - pooled_est).mean()
    assert dist_eb < dist_raw

    # Optional UMI-window selector produces finite valid compositions
    prof_umi = estimate_adt_ambient_per_sample(
        lane_inputs,
        adt_features=adt_features,
        index_key="sample",
        method="umi_window",
        umi_bounds=(2, 200),
    )
    assert prof_umi.rates.shape == (8, len(adt_features))
    np.testing.assert_allclose(prof_umi.rates.sum(axis=1).to_numpy(), 1.0, atol=1e-6)

    # JSON round-trip preserves exact rates, digest, index_key, and droplet counts
    restored = AmbientProfile.from_dict(prof_scar.to_dict())
    assert restored.feature_digest == prof_scar.feature_digest
    assert restored.index_key == "sample"
    assert restored.index == prof_scar.index
    np.testing.assert_allclose(restored.profile, prof_scar.profile, atol=1e-12)
    assert restored.n_empty_droplets == prof_scar.n_empty_droplets

    # Verify truth correlation on per-sample rates
    truth_norm = truth_rates.div(truth_rates.sum(axis=1), axis=0)
    corr = np.corrcoef(prof_scar.rates.to_numpy().ravel(), truth_norm.to_numpy().ravel())[0, 1]
    assert corr > 0.95


def test_ambient_profile_strict_no_silent_broadcast_and_hashed_lanes(synthetic_multidonor_citeseq):
    lanes_raw = synthetic_multidonor_citeseq["lanes"]
    adt_features = synthetic_multidonor_citeseq["adt_features"]
    adata = synthetic_multidonor_citeseq["adata"].copy()

    # Single pooled profile refuses silent broadcast to multiple samples
    s0 = lanes_raw["S_0"]
    pooled = estimate_adt_ambient(
        s0["raw_X"],
        s0["raw_barcodes"],
        s0["cell_barcodes"],
        s0["feature_names"],
        adt_features=adt_features,
        prob=0.5,
    )
    with pytest.raises(AmbientProfileError, match="silently broadcast"):
        pooled.align_to_samples(["S_0", "S_1"])
    broadcast = pooled.align_to_samples(["S_0", "S_1"], allow_pooled_broadcast=True)
    assert broadcast.shape == (2, len(adt_features))
    np.testing.assert_allclose(broadcast[0], broadcast[1])

    # Feature mismatch raises FeatureMismatchError
    with pytest.raises(FeatureMismatchError, match="do not match"):
        pooled.align_to_features(adt_features[:-1] + ["WRONG"])

    # Hashed-lane profile indexed by 'lane' maps multiple samples via sample_to_group and works in HDProVI
    lane_map = {f"S_{i}": ("L_ctrl" if i < 4 else "L_trt") for i in range(8)}
    adata.obs["lane"] = adata.obs["sample"].astype(str).map(lane_map).astype("category")
    lane_prof = estimate_adt_ambient_per_sample(
        {"L_ctrl": lanes_raw["S_0"], "L_trt": lanes_raw["S_4"]},
        adt_features=adt_features,
        index_key="lane",
        prob=0.5,
    )
    aligned = lane_prof.align_to_samples([f"S_{i}" for i in range(8)], sample_to_group=lane_map)
    assert aligned.shape == (8, len(adt_features))
    np.testing.assert_allclose(aligned[0], aligned[3])
    np.testing.assert_allclose(aligned[4], aligned[7])
    assert not np.allclose(aligned[0], aligned[4])

    HDProVI.setup_anndata(adata, protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch")
    model = HDProVI(
        adata,
        sample_key="sample",
        protein_noise_model="ambient_isotype",
        ambient_profile=lane_prof,
        isotype_names=synthetic_multidonor_citeseq["isotype_names"],
        n_latent=6,
        n_latent_u=4,
    )
    assert model.module.ambient_indexing == "sample"
    assert model.module.sample_ambient_rates.shape == (8, len(adt_features))
    model.train(max_epochs=2, accelerator="cpu", batch_size=64)
    comp = model.get_protein_noise_decomposition(n_draws=2)
    assert np.isfinite(comp["native"].to_numpy()).all()
    assert np.isfinite(comp["native_posterior"].to_numpy()).all()
    assert (comp["native_posterior"].to_numpy() >= 0).all()
    assert (comp["ambient"].to_numpy() > 0).all()


def test_ambient_isotype_nonnegative_and_isotype_reg(synthetic_multidonor_citeseq):
    """nonspecific_nonnegative keeps loadings positive, nonspecific_isotype_reg trains cleanly, and native_posterior scales."""
    adata = synthetic_multidonor_citeseq["adata"].copy()
    adt_features = list(adata.obsm["protein"].columns)
    lanes = synthetic_multidonor_citeseq["lanes"]
    prof = estimate_adt_ambient_per_sample(
        {s: lanes[s] for s in sorted(lanes)},
        adt_features=adt_features,
        index_key="sample",
        method="umi_window",
    )
    HDProVI.setup_anndata(adata, protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch")

    with pytest.raises(ValueError, match="nonspecific_isotype_reg"):
        HDProVI(
            adata,
            sample_key="sample",
            protein_noise_model="ambient_isotype",
            ambient_profile=prof,
            isotype_names=synthetic_multidonor_citeseq["isotype_names"],
            nonspecific_isotype_reg=-0.1,
        )

    model = HDProVI(
        adata,
        sample_key="sample",
        protein_noise_model="ambient_isotype",
        ambient_profile=prof,
        isotype_names=synthetic_multidonor_citeseq["isotype_names"],
        nonspecific_nonnegative=True,
        nonspecific_isotype_reg=0.2,
        n_latent=6,
        n_latent_u=4,
    )
    assert (model.module._effective_nuisance_lambda() > 0).all()
    model.train(max_epochs=2, accelerator="cpu", batch_size=64)
    assert (model.module._effective_nuisance_lambda() > 0).all()

    comp = model.get_protein_noise_decomposition(n_draws=2)
    comp_sf = model.get_protein_noise_decomposition(n_draws=2, size_factor="total_adt")
    assert set(comp.keys()) >= {
        "native",
        "native_posterior",
        "ambient",
        "nonspecific",
        "observed",
        "positive_probability",
    }
    assert np.isfinite(comp["native_posterior"].to_numpy()).all()
    assert (comp["native_posterior"].to_numpy() >= 0).all()
    assert np.isfinite(comp_sf["native_posterior"].to_numpy()).all()


def test_modality_dropout_and_kl_gated_early_stopping(synthetic_multidonor_citeseq):
    """protein_dropout_rate defaults to 0.15, validates [0, 1), and KL-gated early stopping sets min_epochs."""
    adata = synthetic_multidonor_citeseq["adata"].copy()
    HDProVI.setup_anndata(adata, protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch")
    with pytest.raises(ValueError, match="protein_dropout_rate"):
        HDProVI(adata, sample_key="sample", protein_noise_model="totalvi", protein_dropout_rate=1.0)

    model = HDProVI(adata, sample_key="sample", protein_noise_model="totalvi", n_latent=6, n_latent_u=4)
    assert model.module.protein_dropout_rate == pytest.approx(0.15)
    # With n_epochs_kl_warmup=2 and max_epochs=3, KL-gated early stopping runs at least 2 epochs.
    model.train(
        max_epochs=3,
        accelerator="cpu",
        batch_size=64,
        early_stopping=True,
        early_stopping_after_kl_warmup=True,
        n_epochs_kl_warmup=2,
    )
    assert model.is_trained_
    assert len(model.history["elbo_train"]) >= 2


def test_batch_ambient_log_scale_parity_and_save_load(sim, tmp_path):
    """Pooled and per-batch profiles center the log_c KL prior on empty-droplet UMI totals and round-trip cleanly."""
    adata, _, _, profile = sim
    expected_log_scale = float(np.log(np.sum(profile.droplet_counts) / profile.n_cell_free))
    model, ad_copy = _model(sim, protein_noise_model="ambient_isotype", isotype_names=ISOTYPES)
    assert model.module.ambient_indexing == "batch"
    assert model.ambient_log_scale_by_batch_ == pytest.approx([expected_log_scale])
    assert float(model.module.batch_ambient_log_scale[0]) == pytest.approx(expected_log_scale)

    model.train(max_epochs=2, accelerator="cpu", batch_size=64)
    torch.manual_seed(0)
    elbo_before = float(model.get_elbo(ad_copy))
    sdir = tmp_path / "batch_scale_ckpt"
    model.save(sdir, overwrite=True, save_anndata=True)
    reloaded = HDProVI.load(sdir)
    assert reloaded.ambient_log_scale_by_batch_ == pytest.approx([expected_log_scale])
    assert float(reloaded.module.batch_ambient_log_scale[0]) == pytest.approx(expected_log_scale)
    torch.manual_seed(0)
    assert float(reloaded.get_elbo(reloaded.adata)) == pytest.approx(elbo_before, rel=1e-5)


def test_empty_droplet_aggregate_qc_and_max_adt_umi(sim):
    """estimate_adt_ambient warns on upper-tail ADT aggregates, filters with max_adt_umi, and validates shapes."""
    adata, _, empties, profile = sim
    assert "qc" in profile.settings
    assert profile.settings["qc"]["max_adt_umi"] >= profile.settings["qc"]["median_adt_umi"]

    # Inject a synthetic 2000-UMI antibody aggregate into one non-cell droplet
    raw_agg = empties["raw_counts"].tolil()
    is_cell = np.isin(empties["raw_barcodes"], adata.obs_names)
    non_cell_idx = int(np.flatnonzero(~is_cell)[0])
    adt_col = empties["feature_names"].index(empties["adt_features"][0])
    raw_agg[non_cell_idx, adt_col] = 2000
    with pytest.warns(UserWarning, match="high-UMI ADT outliers"):
        prof_warn = estimate_adt_ambient(
            raw_agg.tocsr(),
            empties["raw_barcodes"],
            adata.obs_names,
            empties["feature_names"],
            adt_features=empties["adt_features"],
            method="umi_window",
            umi_bounds=(2, 5000),
        )
    assert prof_warn.settings["qc"]["max_adt_umi"] >= 2000.0

    # Filtering with max_adt_umi removes the aggregate cleanly
    prof_clean = estimate_adt_ambient(
        raw_agg.tocsr(),
        empties["raw_barcodes"],
        adata.obs_names,
        empties["feature_names"],
        adt_features=empties["adt_features"],
        method="umi_window",
        umi_bounds=(2, 5000),
        max_adt_umi=400,
    )
    assert prof_clean.settings["qc"]["max_adt_umi"] <= 400.0

    # Mismatched stat vector lengths fail closed in AmbientProfile.__post_init__
    with pytest.raises(AmbientProfileError, match="log1p_mean has shape"):
        AmbientProfile(
            feature_names=profile.feature_names,
            profile=profile.profile,
            log1p_mean=profile.log1p_mean[:2],
            log1p_sd=profile.log1p_sd,
            dsb_log_mean=profile.dsb_log_mean,
            dsb_log_sd=profile.dsb_log_sd,
            n_cell_free=100,
        )


def test_per_sample_ambient_missing_lane_fallback(synthetic_multidonor_citeseq):
    """missing_lane_fallback defaults to fail-closed 'error' and supports opt-in 'pooled' with warning."""
    lanes_raw = synthetic_multidonor_citeseq["lanes"]
    adt_features = synthetic_multidonor_citeseq["adt_features"]
    sample_ids = ["S_0", "S_1", "S_2", "S_3"]

    lanes_with_missing = {
        "S_0": lanes_raw["S_0"],
        "S_1": None,
        "S_2": lanes_raw["S_2"],
        "S_3": {"raw_counts": None, "raw_barcodes": [], "cell_barcodes": [], "feature_names": []},
    }

    # 1. Default fail-closed behavior raises AmbientProfileError naming missing lanes
    with pytest.raises(AmbientProfileError, match="S_1"):
        estimate_adt_ambient_per_sample(
            lanes_with_missing,
            adt_features=adt_features,
            index_key="sample",
            method="umi_window",
        )

    # 2. Invalid fallback value raises AmbientProfileError
    with pytest.raises(AmbientProfileError, match="missing_lane_fallback"):
        estimate_adt_ambient_per_sample(
            lanes_with_missing,
            adt_features=adt_features,
            method="umi_window",
            missing_lane_fallback="invalid",  # type: ignore[arg-type]
        )

    # 3. All lanes missing fails closed even under missing_lane_fallback="pooled"
    with pytest.raises(AmbientProfileError, match="no available lanes"):
        estimate_adt_ambient_per_sample(
            {"S_0": None, "S_1": None},
            adt_features=adt_features,
            method="umi_window",
            missing_lane_fallback="pooled",
        )

    # 4. Opt-in missing_lane_fallback="pooled" warns with affected lane names and fills pooled profile
    ref_avail = estimate_adt_ambient_per_sample(
        {"S_0": lanes_raw["S_0"], "S_2": lanes_raw["S_2"]},
        adt_features=adt_features,
        index_key="sample",
        method="umi_window",
    )
    expected_pooled_counts = ref_avail.droplet_counts.sum(axis=0)
    expected_pooled_profile = expected_pooled_counts / expected_pooled_counts.sum()

    with pytest.warns(UserWarning, match=r"S_1.*S_3"):
        prof = estimate_adt_ambient_per_sample(
            lanes_with_missing,
            adt_features=adt_features,
            index_key="sample",
            method="umi_window",
            missing_lane_fallback="pooled",
        )

    assert prof.index == tuple(sample_ids)
    assert prof.n_cell_free == ref_avail.n_cell_free
    assert prof.settings["missing_lane_fallback"] == "pooled"
    assert prof.settings["fallback_lanes"] == ["S_1", "S_3"]
    np.testing.assert_allclose(prof.rates.loc["S_0"].to_numpy(), ref_avail.rates.loc["S_0"].to_numpy(), atol=1e-12)
    np.testing.assert_allclose(prof.rates.loc["S_2"].to_numpy(), ref_avail.rates.loc["S_2"].to_numpy(), atol=1e-12)
    np.testing.assert_allclose(prof.rates.loc["S_1"].to_numpy(), expected_pooled_profile, atol=1e-12)
    np.testing.assert_allclose(prof.rates.loc["S_3"].to_numpy(), expected_pooled_profile, atol=1e-12)
    np.testing.assert_allclose(prof.rates.sum(axis=1).to_numpy(), 1.0, atol=1e-12)

    # 5. Also works cleanly with empirical_bayes shrinkage (missing lanes stay at pooled rate)
    with pytest.warns(UserWarning, match=r"S_1.*S_3"):
        prof_eb = estimate_adt_ambient_per_sample(
            lanes_with_missing,
            adt_features=adt_features,
            index_key="sample",
            method="umi_window",
            shrinkage="empirical_bayes",
            eb_prior_strength=500.0,
            missing_lane_fallback="pooled",
        )
    np.testing.assert_allclose(prof_eb.rates.loc["S_1"].to_numpy(), expected_pooled_profile, atol=1e-12)
    np.testing.assert_allclose(prof_eb.rates.loc["S_3"].to_numpy(), expected_pooled_profile, atol=1e-12)
    np.testing.assert_allclose(prof_eb.rates.sum(axis=1).to_numpy(), 1.0, atol=1e-12)
