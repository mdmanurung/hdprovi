"""Regression tests for HDProVI v4.1.1 Arches query mapping, diagnostics, conformal intervals, WT decoder, and autotune."""

from __future__ import annotations

import inspect
import json
import re
import sys
import types
import warnings

import mudata as md
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import scvi
import torch
from anndata import AnnData

import hdprovi
from hdprovi import (
    AmbientProfile,
    DiagnosticReport,
    DiagnosticThresholds,
    HDProVI,
    WholeTranscriptomeDecoder,
    calibrate_protein_intervals,
    estimate_adt_ambient_per_sample,
    estimate_rna_ambient_per_sample,
)
from hdprovi.diagnostics import (
    check_ambient_isotype_calibration,
    check_protein_collapse,
    check_rna_protein_concordance,
)
from hdprovi.model._hdprovi import _LOADING_CHECKPOINT
from hdprovi.model._migration import META_FILENAME, REMOVED_V2_INIT_DEFAULTS
from tests.test_rna_v4_upgrades import _make_multibatch_citeseq_with_raw

GENES = [f"G_{i}" for i in range(16)]
PROT = [f"P_{i}" for i in range(4)] + ["IgG1", "IgG2"]
ISO = ["IgG1", "IgG2"]


def _make_adata(samples, batches, *, n=20, seed=0, tag="c", prot=PROT, **extra_obs):
    rng = np.random.default_rng(seed)
    rows, names = [], []
    for k, (s, b) in enumerate(zip(samples, batches, strict=True)):
        for i in range(n):
            row = {"sample": s, "batch": b}
            for col, vals in extra_obs.items():
                row[col] = vals[k]
            rows.append(row)
            names.append(f"{tag}{k}_{i}")
    obs = pd.DataFrame(rows, index=names)
    x = rng.poisson(3.0, size=(len(obs), len(GENES))).astype(np.float32)
    ad = AnnData(X=x, obs=obs, var=pd.DataFrame(index=GENES))
    ad.layers["counts"] = x.copy()
    if prot is not None:
        p = rng.poisson(8.0, size=(len(obs), len(prot))).astype(np.float32) + 1.0
        ad.obsm["protein"] = pd.DataFrame(p, index=names, columns=list(prot))
    return ad


def _make_prot_profile(keys, *, index_key="sample", features=PROT, seed=0, with_droplet_counts=True):
    rng = np.random.default_rng(seed)
    n_p = len(features)
    rates = np.stack([rng.dirichlet(np.ones(n_p) * 3.0) for _ in keys])
    keys_t = tuple(str(k) for k in keys)
    dc = rates * rng.uniform(500.0, 4000.0, size=(len(keys), 1)) if with_droplet_counts else None
    return AmbientProfile(
        feature_names=list(features),
        profile=rates,
        log1p_mean=rates,
        log1p_sd=rates + 1.0,
        dsb_log_mean=rates,
        dsb_log_sd=rates + 1.0,
        n_cell_free=100 * len(keys),
        droplet_counts=dc,
        index=keys_t,
        index_key=index_key,
        n_empty_droplets=dict.fromkeys(keys_t, 100) if with_droplet_counts else None,
    )


def _documented_params(obj) -> set[str]:
    doc = inspect.getdoc(obj) or ""
    match = re.search(r"^Parameters\n-+\n(.*?)(?=^\w[\w ]*\n-{3,}|\Z)", doc, re.S | re.M)
    lines = match.group(1).splitlines() if match else []
    heads = [line.split(":")[0] for line in lines if line and not line[0].isspace()]
    return {name.strip().lstrip("*") for head in heads for name in head.split(",")}


# ---------------------------------------------------------------------------
# 1. P0-6a/b/c: Arches query mapping
# ---------------------------------------------------------------------------


def test_p0_6a_arches_query_ambient_uses_replaced_batch_query_column():
    """prepare_query_anndata overwrites unseen batch to ref_order[0] & saves batch_query; load_query_data reads it."""
    ref_ad = _make_adata(["S0", "S1", "S2", "S3"], ["B0", "B1", "B0", "B1"], seed=10, tag="r")
    HDProVI.setup_anndata(
        ref_ad, layer="counts", protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch"
    )
    ref_amb = _make_prot_profile(["S0", "S1", "S2", "S3"], index_key="sample", seed=10)
    ref_model = HDProVI(
        ref_ad,
        sample_key="sample",
        protein_noise_model="ambient_isotype",
        ambient_profile=ref_amb,
        isotype_names=ISO,
        n_latent=4,
        n_latent_u=4,
    )
    ref_model.train(max_epochs=2, accelerator="cpu", batch_size=64, early_stopping=False)

    # Case 1: All query batches unseen by reference ("QB0", "QB1") -> overwritten to "B0", saved in "batch_query".
    q_ad = _make_adata(["Q0", "Q1"], ["QB0", "QB1"], seed=11, tag="q")
    q_amb = _make_prot_profile(["QB0", "QB1"], index_key="batch", seed=12)
    with pytest.warns(UserWarning, match="batch the reference does not have"):
        prep = HDProVI.prepare_query_anndata(q_ad, ref_model)
    assert (prep.obs["batch"].astype(str) == "B0").all()
    assert set(prep.obs["batch_query"].astype(str)) == {"QB0", "QB1"}

    q_model = HDProVI.load_query_data(prep, ref_model, ambient_profile=q_amb)
    rates = q_model.module.sample_ambient_rates.cpu().numpy()
    np.testing.assert_allclose(rates[4], q_amb.profile[0], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(rates[5], q_amb.profile[1], rtol=1e-5, atol=1e-6)

    # Case 2: Mixed known ("B0") + unseen ("QB1") query batches -> both overwritten to "B0", batch_query distinguishes them!
    q_mix = _make_adata(["QM0", "QM1"], ["B0", "QB1"], seed=13, tag="m")
    q_mix_amb = _make_prot_profile(["B0", "QB1"], index_key="batch", seed=14)
    with pytest.warns(UserWarning, match="batch the reference does not have"):
        prep_mix = HDProVI.prepare_query_anndata(q_mix, ref_model)
    assert (prep_mix.obs["batch"].astype(str) == "B0").all()
    q_mix_model = HDProVI.load_query_data(prep_mix, ref_model, ambient_profile=q_mix_amb)
    mix_rates = q_mix_model.module.sample_ambient_rates.cpu().numpy()
    np.testing.assert_allclose(mix_rates[4], q_mix_amb.profile[0], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(mix_rates[5], q_mix_amb.profile[1], rtol=1e-5, atol=1e-6)


def test_p0_6b_arches_preserves_exact_ref_n_obs_per_batch_and_batch_protein_mask(tmp_path):
    """load_query_data restores exact reference n_obs_per_batch and _batch_protein_mask (plus legacy compat)."""
    # Uneven 2-batch reference: B0 has 60 cells (S0, S1, S2 full panel), B1 has 20 cells (S3 RNA-only).
    ref_ad = _make_adata(["S0", "S1", "S2", "S3"], ["B0", "B0", "B0", "B1"], n=20, seed=20, tag="r")
    ref_ad.obsm["protein"].loc[ref_ad.obs["sample"] == "S3"] = 0.0
    HDProVI.setup_anndata(
        ref_ad, layer="counts", protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch"
    )
    ref_amb = _make_prot_profile(["S0", "S1", "S2"], index_key="sample", seed=20)
    ref_model = HDProVI(
        ref_ad,
        sample_key="sample",
        protein_noise_model="ambient_isotype",
        ambient_profile=ref_amb,
        isotype_names=ISO,
        n_latent=4,
        n_latent_u=4,
    )
    ref_model.train(max_epochs=2, accelerator="cpu", batch_size=64, early_stopping=False)
    ref_dir = tmp_path / "ref_partial"
    ref_model.save(ref_dir, overwrite=True)

    assert ref_model.n_obs_per_batch_ == [60.0, 20.0]
    assert "_batch_protein_mask" in ref_model.module.state_dict()
    assert bool(ref_model.module._batch_protein_mask[:, 0].all())
    assert not bool(ref_model.module._batch_protein_mask[:, 1].any())

    q_ad = _make_adata(["Q0"], ["B0"], n=16, seed=21, tag="q", prot=None)
    prep = HDProVI.prepare_query_anndata(q_ad, ref_dir)

    for source in (ref_model, ref_dir):
        q_model = HDProVI.load_query_data(prep, source)
        assert q_model.n_obs_per_batch_ == [60.0, 20.0]
        torch.testing.assert_close(q_model.module.n_obs_per_batch, ref_model.module.n_obs_per_batch, rtol=0.0, atol=0.0)
        assert torch.equal(q_model.module._batch_protein_mask, ref_model.module._batch_protein_mask)
        torch.testing.assert_close(
            q_model.module._effective_log_per_batch_efficiency(),
            ref_model.module._effective_log_per_batch_efficiency(),
            rtol=0.0,
            atol=0.0,
        )
        # Verify max_ref_diff == 0.0 across ALL reference state_dict tensors (slicing [:S_ref] on sample tables).
        ref_sd = ref_model.module.state_dict()
        q_sd = q_model.module.state_dict()
        for key, ref_t in ref_sd.items():
            if key in {"ambient_profile"}:
                torch.testing.assert_close(q_sd[key][:4], ref_t, rtol=0.0, atol=0.0)
            elif q_sd[key].shape == ref_t.shape:
                torch.testing.assert_close(q_sd[key], ref_t, rtol=0.0, atol=0.0, msg=key)
            else:
                torch.testing.assert_close(q_sd[key][:4], ref_t, rtol=0.0, atol=0.0, msg=key)

    # Legacy checkpoint lacking _batch_protein_mask and n_obs_per_batch_ still loads cleanly via fallback.
    legacy_dir = tmp_path / "ref_legacy"
    ref_model.save(legacy_dir, overwrite=True)
    payload = torch.load(legacy_dir / "model.pt", map_location="cpu", weights_only=False)
    payload["model_state_dict"].pop("_batch_protein_mask", None)
    payload["attr_dict"].pop("n_obs_per_batch_", None)
    torch.save(payload, legacy_dir / "model.pt")
    q_legacy = HDProVI.load_query_data(prep, legacy_dir)
    assert q_legacy.module.n_obs_per_batch is not None
    assert float(q_legacy.module.n_obs_per_batch[0].item()) > float(q_legacy.module.n_obs_per_batch[1].item())

    # Full-panel reference + RNA-only query must NOT falsely mask reference batch out of efficiency centering.
    full_ad = _make_adata(["S0", "S1", "S2", "S3"], ["B0", "B1", "B0", "B1"], n=20, seed=22, tag="f")
    HDProVI.setup_anndata(
        full_ad, layer="counts", protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch"
    )
    full_ref = HDProVI(full_ad, sample_key="sample", protein_noise_model="totalvi", n_latent=4, n_latent_u=4)
    full_ref.train(max_epochs=2, accelerator="cpu", batch_size=64, early_stopping=False)
    with torch.no_grad():
        full_ref.module.log_per_batch_efficiency[:, 0].fill_(0.8)
        full_ref.module.log_per_batch_efficiency[:, 1].fill_(-0.8)
    q_rna_only = HDProVI.load_query_data(HDProVI.prepare_query_anndata(q_ad, full_ref), full_ref)
    assert q_rna_only.module._batch_protein_mask is None
    assert q_rna_only.module._all_batch_proteins_measured is True
    torch.testing.assert_close(
        q_rna_only.module._effective_log_per_batch_efficiency(),
        full_ref.module._effective_log_per_batch_efficiency(),
        rtol=0.0,
        atol=0.0,
    )


def test_p0_6c_arches_v2_defaults_donor_key_rna_ambient_and_missing_droplet_counts(tmp_path):
    """P0-6c: v2.x defaults, donor_key forwarding (AnnData & MuData), query rna_ambient_profile, droplet_counts warning."""
    # 1) v2.x saved checkpoint loads cleanly through load_query_data with v2.x defaults preserved
    ref_ad = _make_adata(
        ["S0", "S1", "S2", "S3"],
        ["B0", "B1", "B0", "B1"],
        seed=30,
        tag="r",
        donor_id=["D0", "D0", "D1", "D1"],
    )
    HDProVI.setup_anndata(
        ref_ad,
        layer="counts",
        protein_expression_obsm_key="protein",
        sample_key="sample",
        batch_key="batch",
        donor_key="donor_id",
    )
    ref_amb = _make_prot_profile(["S0", "S1", "S2", "S3"], index_key="sample", seed=30)
    tok = _LOADING_CHECKPOINT.set(True)
    try:
        v2_ref = HDProVI(
            ref_ad,
            sample_key="sample",
            protein_noise_model="ambient_isotype",
            ambient_profile=ref_amb,
            isotype_names=ISO,
            n_latent=4,
            n_latent_u=4,
            scale_global_priors_by_n_obs=False,
            efficiency_prior_mode="independent",
            fore_scale_min_margin=0.0,
        )
    finally:
        _LOADING_CHECKPOINT.reset(tok)
    v2_ref.train(max_epochs=2, accelerator="cpu", batch_size=64, early_stopping=False)
    v2_dir = tmp_path / "v2_ref"
    v2_ref.save(v2_dir, overwrite=True)

    meta_path = v2_dir / META_FILENAME
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["checkpoint_version"] = "2.0"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    payload = torch.load(v2_dir / "model.pt", map_location="cpu", weights_only=False)
    nk = payload["attr_dict"]["init_params_"]["non_kwargs"]
    mk = payload["attr_dict"]["init_params_"].get("kwargs", {}).get("model_kwargs", {})
    nk.update({k: vals[0] for k, vals in REMOVED_V2_INIT_DEFAULTS.items()})
    for v3_key in ("scale_global_priors_by_n_obs", "efficiency_prior_mode", "fore_scale_min_margin"):
        nk.pop(v3_key, None)
        mk.pop(v3_key, None)
    torch.save(payload, v2_dir / "model.pt")

    q_ad = _make_adata(["Q0"], ["B0"], seed=31, tag="q", donor_id=["D_Q0"])
    prep_q = HDProVI.prepare_query_anndata(q_ad, v2_dir)
    q_amb = _make_prot_profile(["Q0"], index_key="sample", seed=31)
    q_v2 = HDProVI.load_query_data(prep_q, v2_dir, ambient_profile=q_amb)
    assert q_v2.module.scale_global_priors_by_n_obs is False
    assert q_v2.module.efficiency_prior_mode == "independent"
    assert q_v2.module.fore_scale_min_margin == pytest.approx(0.0)
    # 2) donor_key forwarded on AnnData
    assert q_v2._resolve_donor_key(None) == "donor_id"

    # Missing droplet_counts on query ambient_profile when ref_uses_scale=True emits clear UserWarning
    q_amb_no_dc = _make_prot_profile(["Q0"], index_key="sample", seed=31, with_droplet_counts=False)
    with pytest.warns(UserWarning, match="droplet_counts"):
        q_warn = HDProVI.load_query_data(prep_q, v2_dir, ambient_profile=q_amb_no_dc)
    assert float(q_warn.module.sample_ambient_log_scale[4].item()) == pytest.approx(0.0)

    # 3) donor_key forwarded on MuData
    r_rna = AnnData(X=ref_ad.layers["counts"].copy(), obs=ref_ad.obs.copy(), var=ref_ad.var.copy())
    r_prot = AnnData(X=ref_ad.obsm["protein"].to_numpy(), obs=pd.DataFrame(index=ref_ad.obs_names))
    r_prot.var_names = PROT
    ref_md = md.MuData({"rna": r_rna, "prot": r_prot})
    HDProVI.setup_mudata(
        ref_md,
        sample_key="sample",
        batch_key="batch",
        donor_key="donor_id",
        modalities={"rna_layer": "rna", "protein_layer": "prot", "sample_key": "rna", "batch_key": "rna"},
    )
    ref_md_m = HDProVI(ref_md, sample_key="sample", protein_noise_model="totalvi", n_latent=4, n_latent_u=4)
    ref_md_m.train(max_epochs=2, accelerator="cpu", batch_size=64, early_stopping=False)
    q_rna_ad = AnnData(X=q_ad.layers["counts"].copy(), obs=q_ad.obs.copy(), var=q_ad.var.copy())
    q_prot_ad = AnnData(X=q_ad.obsm["protein"].to_numpy(), obs=pd.DataFrame(index=q_ad.obs_names))
    q_prot_ad.var_names = PROT
    q_md = md.MuData({"rna": q_rna_ad, "prot": q_prot_ad})
    prep_md = HDProVI.prepare_query_mudata(q_md, ref_md_m)
    q_md_m = HDProVI.load_query_data(prep_md, ref_md_m)
    assert q_md_m._resolve_donor_key(None) == "donor_id"

    # 4) Opt-in rna_ambient_profile on batch-indexed RNA ambient reference + overwritten batch_query lookup
    bundle = _make_multibatch_citeseq_with_raw(seed=4111, n_cells_per_batch=64)
    adata_hvg = bundle["adata_hvg"].copy()
    ref_rna_ad = adata_hvg[adata_hvg.obs["sample"].isin(["S0", "S1", "S2"])].copy()
    ref_rna_ad.obs["sample"] = ref_rna_ad.obs["sample"].cat.remove_unused_categories()
    q_rna_raw = adata_hvg[adata_hvg.obs["sample"].isin(["S3"])].copy()
    q_rna_raw.obs["sample"] = q_rna_raw.obs["sample"].cat.remove_unused_categories()
    # Give query a brand-new unseen batch "QB_NEW" so prepare_query_anndata moves it to batch_query!
    q_rna_raw.obs["batch"] = pd.Categorical(["QB_NEW"] * q_rna_raw.n_obs)

    ref_rna_amb = estimate_rna_ambient_per_sample(
        bundle["raw_lanes"], index_key="batch", min_empty_counts=10, min_empty_droplets=30
    )
    q_rna_amb = estimate_rna_ambient_per_sample(
        {"QB_NEW": bundle["raw_lanes"]["B1"]}, index_key="batch", min_empty_counts=10, min_empty_droplets=30
    )
    HDProVI.setup_anndata(
        ref_rna_ad, layer="counts", protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch"
    )
    ref_rna_model = HDProVI(
        ref_rna_ad,
        sample_key="sample",
        protein_noise_model="totalvi",
        n_latent=6,
        n_latent_u=4,
        rna_ambient_profile=ref_rna_amb,
    )
    ref_rna_model.train(max_epochs=3, n_epochs_kl_warmup=2, batch_size=32, accelerator="cpu", early_stopping=False)
    with pytest.warns(UserWarning, match="batch the reference does not have"):
        prep_rna = HDProVI.prepare_query_anndata(q_rna_raw, ref_rna_model)

    q_rna_model = HDProVI.load_query_data(prep_rna, ref_rna_model, rna_ambient_profile=q_rna_amb)
    assert q_rna_model.module.rna_ambient is True
    assert q_rna_model.module.rna_ambient_by_sample is True
    assert q_rna_model.module.rna_profile.shape == (4, 50)
    # Reference sample rows match their modal batch rows bit-identically; query row matches projected QB_NEW!
    modal_b = ref_rna_model.sample_modal_batch_
    expected_ref_rows = ref_rna_model.module.rna_profile[modal_b]
    torch.testing.assert_close(q_rna_model.module.rna_profile[:3], expected_ref_rows, rtol=0.0, atol=0.0)
    expected_q_proj = q_rna_amb.project_to_genes(list(ref_rna_ad.var_names))
    np.testing.assert_allclose(
        q_rna_model.module.rna_profile[3].cpu().numpy(),
        expected_q_proj.profile[0],
        rtol=1e-5,
        atol=1e-6,
    )
    q_rna_model.train(max_epochs=2, batch_size=32, accelerator="cpu", early_stopping=False)
    q_rna_dir = tmp_path / "q_rna_roundtrip"
    q_rna_model.save(q_rna_dir, overwrite=True)
    reloaded_q = HDProVI.load(q_rna_dir, adata=q_rna_model.adata, accelerator="cpu")
    assert reloaded_q.module.rna_ambient is True
    torch.testing.assert_close(reloaded_q.module.rna_profile, q_rna_model.module.rna_profile, rtol=0.0, atol=0.0)

    # Passing rna_ambient_profile onto a reference WITHOUT RNA ambient warns cleanly and ignores it.
    with pytest.warns(UserWarning, match="Ignoring rna_ambient_profile"):
        HDProVI.load_query_data(prep_q, v2_dir, ambient_profile=q_amb, rna_ambient_profile=q_rna_amb)


# ---------------------------------------------------------------------------
# 2. P0-3: _DiagnosticsMixin._protein_available flattens (1, P) sparse masks
# ---------------------------------------------------------------------------


def test_p0_3_diagnostics_mixin_protein_available_flattens_2d_sparse_mask():
    """Sparse MuData prot.X with 0-count batch protein produces 2D (cells, P) mask in _protein_available."""
    rng = np.random.default_rng(42)
    n_cells, n_genes, n_prots = 48, 16, 6
    batch = np.array(["b0"] * 24 + ["b1"] * 24)
    sample = np.array(["s0"] * 12 + ["s1"] * 12 + ["s2"] * 12 + ["s3"] * 12)
    obs = pd.DataFrame({"sample": sample, "batch": batch}, index=[f"c{i}" for i in range(n_cells)])
    prot_arr = rng.poisson(6, size=(n_cells, n_prots)).astype(np.float32) + 1.0
    prot_arr[:24, 0] = 0.0  # batch b0 misses P0 -> scvi stores (1, P) sparse mask

    rna = AnnData(
        X=sp.csr_matrix(rng.poisson(4, size=(n_cells, n_genes)).astype(np.float32)),
        obs=obs.copy(),
        var=pd.DataFrame(index=[f"G{i}" for i in range(n_genes)]),
    )
    prot = AnnData(
        X=sp.csr_matrix(prot_arr),
        obs=obs.copy(),
        var=pd.DataFrame(index=[f"P{i}" for i in range(n_prots)]),
    )
    mdata = md.MuData({"rna": rna, "prot": prot})
    mdata.obs["sample"] = sample
    mdata.obs["batch"] = batch

    HDProVI.setup_mudata(
        mdata,
        sample_key="sample",
        batch_key="batch",
        modalities={"rna_layer": "rna", "protein_layer": "prot", "sample_key": "rna", "batch_key": "rna"},
    )
    model = HDProVI(mdata, sample_key="sample", protein_noise_model="totalvi", n_latent=4, n_latent_u=2)
    model.is_trained_ = True

    avail = model._protein_available(mdata, None)
    assert avail is not None
    assert avail.shape == (n_cells, n_prots)
    assert avail.dtype == np.bool_
    assert not avail[:24, 0].any()
    assert avail[24:, 0].all()

    decomp = model.get_protein_noise_decomposition(mdata, n_draws=2)
    assert decomp["native"].shape == (n_cells, n_prots)
    assert decomp["native"].iloc[:24, 0].isna().all()
    assert decomp["native"].iloc[24:, 0].notna().all()


# ---------------------------------------------------------------------------
# 3. Diagnostics: rare-marker exemption, ISOTYPE_CALIBRATION_DRIFT, non-HVG marker_pairs, docstrings
# ---------------------------------------------------------------------------


def test_diagnostics_rare_marker_isotype_drift_non_hvg_and_docstrings(synthetic_multidonor_citeseq):
    """Verify hardened rare-marker exemption, ISOTYPE_CALIBRATION_DRIFT, non-HVG marker_pairs, and docstrings."""
    adata = synthetic_multidonor_citeseq["adata"].copy()
    lanes = synthetic_multidonor_citeseq["lanes"]
    ambient = estimate_adt_ambient_per_sample(
        {sid: lanes[sid] for sid in sorted(lanes)},
        adt_features=synthetic_multidonor_citeseq["adt_features"],
        index_key="sample",
        method="umi_window",
    )
    HDProVI.setup_anndata(
        adata, layer="counts", protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch"
    )
    model = HDProVI(
        adata,
        sample_key="sample",
        protein_noise_model="ambient_isotype",
        ambient_profile=ambient,
        isotype_names=synthetic_multidonor_citeseq["isotype_names"],
        n_latent=6,
        n_latent_u=4,
    )
    model.train(max_epochs=15, accelerator="cpu", batch_size=64, plan_kwargs={"n_epochs_kl_warmup": 7})
    decomp = model.get_protein_noise_decomposition(adata, n_draws=5, drop_isotypes=False)

    # 3a) Rare-marker exemption requires genuine denoised positive signal (n_pos_cells >= 1 AND p995_nat >= 1.0).
    target_cols = [c for c in decomp["native"].columns if c not in synthetic_multidonor_citeseq["isotype_names"]]
    base_d = {k: v[target_cols].copy() for k, v in decomp.items()}
    n_obs = adata.n_obs

    # Collapsed antibody: high p995_pos (0.7) on noise, but tiny native_posterior (0.15 < 1.0) -> MUST FAIL!
    collapsed = {k: v.copy() for k, v in base_d.items()}
    collapsed["native"]["P_0"] = 0.05
    collapsed["native_posterior"]["P_0"] = 0.15
    collapsed["ambient"]["P_0"] = 40.0
    collapsed["observed"]["P_0"] = 40.05 + collapsed["nonspecific"]["P_0"]
    collapsed["foreground_probability"]["P_0"] = 0.02
    pos_vec = np.full(n_obs, 0.02)
    pos_vec[: max(3, n_obs // 50)] = 0.70
    collapsed["positive_probability"]["P_0"] = pos_vec
    rep_collapsed = check_protein_collapse(model, adata, decomp=collapsed)
    assert "P_0" in rep_collapsed.switched_off_proteins
    assert rep_collapsed.tables["protein_collapse"].loc["P_0", "status"] == "FAIL"

    # Collapsed antibody with 0 cells >= 0.5 (even with lowered rare_marker_fg_p995=0.3) -> MUST FAIL!
    collapsed_zero_pos = {k: v.copy() for k, v in collapsed.items()}
    collapsed_zero_pos["native_posterior"]["P_0"] = 5.0
    collapsed_zero_pos["positive_probability"]["P_0"] = np.full(n_obs, 0.35)
    rep_zero_pos = check_protein_collapse(
        model,
        adata,
        decomp=collapsed_zero_pos,
        thresholds=DiagnosticThresholds(rare_marker_fg_p995=0.30),
    )
    assert "P_0" in rep_zero_pos.switched_off_proteins

    # Genuine rare marker (1% cells positive with pos=0.95 and native_posterior=15.0 >= 1.0) -> WARN, NOT FAIL!
    rare = {k: v.copy() for k, v in collapsed.items()}
    rare_mask = np.arange(n_obs) % 100 == 0
    rare["native"]["P_0"] = np.where(rare_mask, 15.0, 0.0)
    rare["native_posterior"]["P_0"] = np.where(rare_mask, 15.0, 0.0)
    rare["positive_probability"]["P_0"] = np.where(rare_mask, 0.95, 0.01)
    rep_rare = check_protein_collapse(model, adata, decomp=rare)
    assert "P_0" not in rep_rare.switched_off_proteins
    assert rep_rare.tables["protein_collapse"].loc["P_0", "status"] == "WARN"

    # 3b) ISOTYPE_CALIBRATION_DRIFT: no false positive on healthy model, WARN when isotype fitted mean inflated x25+50
    cal_healthy = check_ambient_isotype_calibration(model, adata, decomp=decomp)
    assert not any(f.code == "ISOTYPE_CALIBRATION_DRIFT" for f in cal_healthy.flags)

    inflated = {k: v.copy() for k, v in decomp.items()}
    iso0 = synthetic_multidonor_citeseq["isotype_names"][0]
    inflated["observed"][iso0] = inflated["observed"][iso0] * 25.0 + 50.0
    cal_drift = check_ambient_isotype_calibration(model, adata, decomp=inflated)
    drift_flags = [f for f in cal_drift.flags if f.code == "ISOTYPE_CALIBRATION_DRIFT"]
    assert len(drift_flags) >= 1
    f0 = next(f for f in drift_flags if f.target == iso0)
    assert f0.severity == "WARN" and f0.scope == "protein"
    assert f0.threshold == pytest.approx(DiagnosticThresholds().isotype_drift_log2_warn)
    assert abs(f0.value) > f0.threshold

    # 3c) Non-HVG marker_pairs warns & skips absent gene while evaluating valid pairs; all-missing raises KeyError
    with pytest.warns(UserWarning, match="NON_HVG_GENE"):
        conc = check_rna_protein_concordance(
            model, adata, marker_pairs={"P_4": "G_10", "P_5": "NON_HVG_GENE"}, decomp=base_d
        )
    assert list(conc.tables["rna_protein_concordance"].index) == ["P_4"]
    with pytest.raises(KeyError, match="None of the marker_pairs genes"):
        check_rna_protein_concordance(model, adata, marker_pairs={"P_4": "ABSENT_1", "P_5": "ABSENT_2"}, decomp=base_d)

    # 3d) Docstrings cover every named parameter on DiagnosticReport, WholeTranscriptomeDecoder.fit_from_model, load_query_data
    for obj, expected in (
        (DiagnosticReport, {"flags", "tables", "metrics", "thresholds"}),
        (DiagnosticReport.plot, {"save_path"}),
        (DiagnosticReport.plot_decontamination, {"pct_diff_threshold", "num_features", "label", "save_path"}),
        (
            WholeTranscriptomeDecoder.fit_from_model,
            {
                "model",
                "adata_full",
                "layer",
                "rna_modality",
                "rna_ambient_profile",
                "min_cells",
                "epochs",
                "batch_size",
                "seed",
                "accelerator",
                "device",
            },
        ),
        (
            HDProVI.load_query_data,
            {
                "adata",
                "reference_model",
                "ambient_profile",
                "rna_ambient_profile",
                "measured_proteins_by_sample",
                "unfrozen",
                "accelerator",
                "device",
            },
        ),
    ):
        missing = expected - _documented_params(obj)
        assert not missing, f"{obj} missing parameter docs: {sorted(missing)}"


# ---------------------------------------------------------------------------
# 4. Conformal intervals: one-sided tolerance for per_protein=True & uncapped warning
# ---------------------------------------------------------------------------


def test_conformal_intervals_per_protein_one_sided_tolerance_and_uncapped_warning():
    """per_protein=True uses one-sided tolerance (>= target - tol) and warns when observed_counts is None."""
    cells = [f"c{i}" for i in range(30)]
    prots = ["A", "B", "C"]
    lo = pd.DataFrame(0.0, index=cells, columns=prots)
    lo.loc[cells[:20], "C"] = 10.0  # requires offset 10 -> all 3 proteins hit 1.0 coverage (> 0.95 + 0.02!)
    hi = lo + 2.0
    controls = cells[:20]
    intervals = {"q0.025": lo, "q0.975": hi}
    obs = pd.DataFrame(12.0, index=cells, columns=prots)

    with pytest.warns(UserWarning, match="uncapped"):
        res_uncapped = calibrate_protein_intervals(intervals, controls, target=0.95, tolerance=0.02, per_protein=True)
    assert res_uncapped["pooled_coverage"] == pytest.approx(1.0)
    assert res_uncapped["pooled_within_tolerance"] is True

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res_capped = calibrate_protein_intervals(
            intervals, controls, target=0.95, tolerance=0.02, per_protein=True, observed_counts=obs
        )
    assert not any("uncapped" in str(w.message) for w in caught)
    assert res_capped["pooled_within_tolerance"] is True
    assert (res_capped["upper"].to_numpy() <= obs.to_numpy()).all()

    # per_protein=False keeps strict two-sided contract (0.633 vs 0.60 +/- 0.02 -> False).
    lo2 = pd.DataFrame(0.0, index=cells[:15], columns=prots)
    lo2.loc[cells[:10], "A"] = [0] * 9 + [2]
    lo2.loc[cells[:10], "C"] = [5] * 10
    res_pooled = calibrate_protein_intervals(
        {"q0.025": lo2, "q0.975": lo2 + 3.0}, cells[:10], target=0.60, tolerance=0.02, per_protein=False
    )
    assert res_pooled["pooled_within_tolerance"] is False


# ---------------------------------------------------------------------------
# 5. WholeTranscriptomeDecoder.predict(): explicit z requires sample_codes for multi-sample ambient
# ---------------------------------------------------------------------------


def test_wt_decoder_explicit_z_requires_sample_codes_and_validates_bounds():
    """Passing explicit z with multi-sample sample-indexed RNA ambient requires valid sample_codes."""
    bundle = _make_multibatch_citeseq_with_raw(seed=4115, n_cells_per_batch=60)
    adata_hvg = bundle["adata_hvg"].copy()
    adata_wt = bundle["adata_wt"].copy()
    sample_lanes = {s: bundle["raw_lanes"]["B0" if s in ("S0", "S1") else "B1"] for s in ("S0", "S1", "S2", "S3")}
    rna_amb_sample = estimate_rna_ambient_per_sample(
        sample_lanes, index_key="sample", min_empty_counts=10, min_empty_droplets=30
    )

    HDProVI.setup_anndata(
        adata_hvg, layer="counts", protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch"
    )
    model = HDProVI(
        adata_hvg,
        sample_key="sample",
        n_latent=6,
        n_latent_u=4,
        protein_noise_model="totalvi",
        rna_ambient_profile=rna_amb_sample,
    )
    model.train(max_epochs=2, n_epochs_kl_warmup=1, batch_size=64, accelerator="cpu", early_stopping=False)
    wt = model.fit_whole_transcriptome_decoder(
        adata_wt,
        layer="counts",
        rna_ambient_profile=rna_amb_sample,
        min_cells=5,
        epochs=3,
        batch_size=64,
        seed=0,
        accelerator="cpu",
    )
    assert wt.ambient_by_sample is True

    z = model.get_latent_representation(adata_hvg, give_mean=True, give_z=True)
    b_codes = np.asarray(model.adata_manager.get_from_registry("batch"), dtype=np.int64).ravel()
    s_codes = np.asarray(model.adata_manager.get_from_registry("sample"), dtype=np.int64).ravel()

    # Missing sample_codes with explicit z raises ValueError (even while _parent_ref is alive!).
    with pytest.raises(ValueError, match="sample_codes is required"):
        wt.predict(adata_wt, z=z, batch_codes=b_codes, layer="counts")

    # Wrong shape or negative sample_codes raise ValueError.
    with pytest.raises(ValueError, match="sample_codes has shape"):
        wt.predict(adata_wt, z=z, batch_codes=b_codes, sample_codes=s_codes[:-1], layer="counts")
    bad_s = s_codes.copy()
    bad_s[0] = -1
    with pytest.raises(ValueError, match="non-negative"):
        wt.predict(adata_wt, z=z, batch_codes=b_codes, sample_codes=bad_s, layer="counts")

    # Valid sample_codes succeeds cleanly.
    out = wt.predict(adata_wt, z=z, batch_codes=b_codes, sample_codes=s_codes, layer="counts")
    assert out["counts_denoised"].shape == (adata_wt.n_obs, wt.n_genes)


# ---------------------------------------------------------------------------
# 6. Autotune: MuData muon ImportError guard & ASHA max_t / grace_period warnings
# ---------------------------------------------------------------------------


def test_autotune_muon_guard_and_asha_max_t_warnings(monkeypatch):
    """run_autotune raises ImportError for real scvi.autotune on MuData without muon, and warns on grace_period >= max_t."""
    ad = _make_adata(["S0", "S1"], ["B0", "B1"], n=20, seed=50)
    r_ad = AnnData(X=ad.layers["counts"].copy(), obs=ad.obs.copy(), var=ad.var.copy())
    p_ad = AnnData(X=ad.obsm["protein"].to_numpy(), obs=pd.DataFrame(index=ad.obs_names))
    p_ad.var_names = PROT
    mdata = md.MuData({"rna": r_ad, "prot": p_ad})
    HDProVI.setup_mudata(
        mdata,
        sample_key="sample",
        batch_key="batch",
        modalities={"rna_layer": "rna", "protein_layer": "prot", "sample_key": "rna", "batch_key": "rna"},
    )
    HDProVI.setup_anndata(
        ad, layer="counts", protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch"
    )

    # 1) Real scvi.autotune module + MuData + missing muon -> ImportError
    def _scvi_like_run(*args, **kwargs):
        return "should_not_run"

    _scvi_like_run.__module__ = "scvi.autotune._tune"
    fake_scvi_mod = types.SimpleNamespace(run_autotune=_scvi_like_run)
    monkeypatch.setitem(sys.modules, "scvi.autotune", fake_scvi_mod)
    monkeypatch.setattr(scvi, "autotune", fake_scvi_mod, raising=False)
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None if name == "muon" else object())

    with pytest.raises(ImportError, match="muon"):
        hdprovi.run_autotune(mdata, metrics="elbo_validation", mode="min", search_space={}, num_samples=1)

    # 2) Monkeypatched test fake (non-scvi.autotune __module__) on MuData -> allowed!
    seen = {}

    def _test_fake(*args, **kwargs):
        seen["called"] = True
        return "ok"

    fake_test_mod = types.SimpleNamespace(run_autotune=_test_fake)
    monkeypatch.setitem(sys.modules, "scvi.autotune", fake_test_mod)
    monkeypatch.setattr(scvi, "autotune", fake_test_mod, raising=False)
    assert (
        hdprovi.run_autotune(
            mdata, metrics="elbo_validation", mode="min", search_space={}, num_samples=1, scheduler="fifo"
        )
        == "ok"
    )
    assert seen["called"] is True

    # 3) ASHA grace_period=100 colliding with default max_t=100 emits UserWarning
    with pytest.warns(UserWarning, match=r"grace_period=100.*max_t=100"):
        hdprovi.run_autotune(
            ad,
            metrics="elbo_validation",
            mode="min",
            search_space={"model_params": {}},
            num_samples=1,
            scheduler="asha",
            scheduler_kwargs={"grace_period": 100},
        )

    # 4) Default grace_period=1 with kl_warmup=100 >= default max_t=100 mentions both grace_period and max_t
    with pytest.warns(UserWarning, match=r"max_t") as rec:
        hdprovi.run_autotune(
            ad,
            metrics="elbo_validation",
            mode="min",
            search_space={"model_params": {}},
            num_samples=1,
            scheduler="asha",
        )
    assert any("grace_period" in str(w.message) and "max_t" in str(w.message) for w in rec)

    # 5) grace_period=100 with max_t=150 emits NO ASHA warning
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        hdprovi.run_autotune(
            ad,
            metrics="elbo_validation",
            mode="min",
            search_space={"model_params": {}},
            num_samples=1,
            scheduler="asha",
            scheduler_kwargs={"grace_period": 100, "max_t": 150},
        )
    assert not any("ASHA" in str(w.message) for w in caught)
