"""Tests for RNA v4 upgrades: whole-transcriptome ambient RNA, frozen-z decoder, batch-corrected counts, and theta diagnostics."""

from __future__ import annotations

import anndata as ad
import mudata as md
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import torch
from sklearn.metrics import roc_auc_score

import hdprovi
from hdprovi import (
    AmbientProfile,
    AmbientProfileError,
    FeatureMismatchError,
    HDProVI,
    RnaAmbientProfile,
    WholeTranscriptomeDecoder,
    estimate_rna_ambient,
    estimate_rna_ambient_level,
    estimate_rna_ambient_per_sample,
)


def _make_multibatch_citeseq_with_raw(
    seed: int = 123,
    *,
    n_cells_per_batch: int = 80,
    n_genes_wt: int = 120,
    n_hvg: int = 50,
    n_prots: int = 10,
    n_empty_per_batch: int = 120,
    batch_rna_shift: float = 0.8,
    batch_adt_shift: float = 0.9,
):
    """Build a 2-batch, 4-sample CITE-seq cohort plus unfiltered droplets with planted RNA ambient & batch shifts."""
    rng = np.random.default_rng(seed)
    n_cells = 2 * n_cells_per_batch
    batches = np.array(["B0"] * n_cells_per_batch + ["B1"] * n_cells_per_batch)
    samples = np.array(
        ["S0"] * (n_cells_per_batch // 2)
        + ["S1"] * (n_cells_per_batch - n_cells_per_batch // 2)
        + ["S2"] * (n_cells_per_batch // 2)
        + ["S3"] * (n_cells_per_batch - n_cells_per_batch // 2)
    )
    cell_type = rng.integers(0, 2, size=n_cells)  # 0 = T-like, 1 = B-like

    gene_names = [f"G_{i}" for i in range(n_genes_wt)]
    gene_ids = [f"ENSG{i:06d}" for i in range(n_genes_wt)]
    prot_names = [f"P_{i}" for i in range(n_prots - 2)] + ["Iso0", "Iso1"]

    # Base RNA rates: G_0..9 T markers, G_10..19 B markers, G_20..29 bimodal, G_30..119 shared + non-HVG markers
    base_rna = np.full((2, n_genes_wt), 0.8, dtype=np.float64)
    base_rna[0, :10] = 28.0
    base_rna[1, :10] = 0.0
    base_rna[0, 10:20] = 0.0
    base_rna[1, 10:20] = 28.0
    # Non-HVG lineage markers (indices 70..85) to verify WholeTranscriptomeDecoder
    base_rna[0, 70:78] = 12.0
    base_rna[1, 70:78] = 0.2
    base_rna[0, 78:86] = 0.2
    base_rna[1, 78:86] = 12.0

    # Batch shift on RNA (multiplicative)
    b_shift_g = np.ones((2, n_genes_wt), dtype=np.float64)
    b_shift_g[1, 30:70] = np.exp(batch_rna_shift)
    b_shift_g[1, 86:] = np.exp(-batch_rna_shift * 0.6)

    # Planted RNA ambient soup strongly enriched in markers (G_0..19) + housekeeping (G_50..69)
    soup_rna = np.full(n_genes_wt, 1.0, dtype=np.float64)
    soup_rna[:20] = 22.0
    soup_rna[50:70] = 18.0
    soup_rna /= soup_rna.sum()

    mu_native = np.zeros((n_cells, n_genes_wt), dtype=np.float64)
    for i in range(n_cells):
        b_i = 0 if batches[i] == "B0" else 1
        mu_native[i] = base_rna[cell_type[i]] * b_shift_g[b_i]
    # Bimodal bursty genes at indices 20..29 (on in 25% of cells at high level, off in 75%)
    burst_on = rng.random((n_cells, 10)) < 0.25
    mu_native[:, 20:30] = np.where(burst_on, 35.0, 0.05)

    amb_burden_true = np.where(batches == "B0", 120.0, 180.0) * rng.lognormal(0.0, 0.15, size=n_cells)
    mu_total_rna = mu_native + amb_burden_true[:, None] * soup_rna[None, :]
    x_wt = rng.poisson(mu_total_rna).astype(np.float32)

    # ADT counts with strong batch effect + ambient + isotypes
    prot_base = np.full((2, n_prots), 1.0, dtype=np.float64)
    prot_base[0, :4] = 80.0
    prot_base[1, 4:8] = 80.0
    prot_base[:, 8:] = 0.0  # isotypes have zero native
    prot_b_eff = np.ones((2, n_prots), dtype=np.float64)
    prot_b_eff[1, :4] = np.exp(batch_adt_shift)
    prot_b_eff[1, 4:8] = np.exp(-batch_adt_shift * 0.7)

    soup_adt = np.ones(n_prots, dtype=np.float64)
    soup_adt[:8] = 2.0
    soup_adt /= soup_adt.sum()
    y_adt = np.zeros((n_cells, n_prots), dtype=np.float32)
    for i in range(n_cells):
        b_i = 0 if batches[i] == "B0" else 1
        rate = prot_b_eff[b_i] * (prot_base[cell_type[i]] + 25.0 * soup_adt + 2.0)
        y_adt[i] = rng.poisson(rate)

    obs_names = [f"cell_{i}" for i in range(n_cells)]
    obs = pd.DataFrame(
        {
            "batch": pd.Categorical(batches, categories=["B0", "B1"]),
            "sample": pd.Categorical(samples, categories=["S0", "S1", "S2", "S3"]),
            "cell_type": pd.Categorical(np.where(cell_type == 0, "T", "B")),
        },
        index=obs_names,
    )
    var_wt = pd.DataFrame({"gene_ids": gene_ids}, index=gene_names)
    prot_df = pd.DataFrame(y_adt, index=obs_names, columns=prot_names)

    adata_wt = ad.AnnData(X=sp.csr_matrix(x_wt), obs=obs.copy(), var=var_wt.copy())
    adata_wt.layers["counts"] = sp.csr_matrix(x_wt)
    adata_wt.obsm["protein"] = prot_df.copy()

    adata_hvg = adata_wt[:, :n_hvg].copy()

    # Build raw droplets per batch (including millions-style zero rows, empty droplets, and cells)
    raw_lanes: dict[str, dict] = {}
    for b_idx, b_name in enumerate(["B0", "B1"]):
        b_mask = batches == b_name
        b_cells_x = x_wt[b_mask]
        b_cell_bcs = np.array(obs_names)[b_mask]
        emp_umi = 35.0 if b_idx == 0 else 50.0
        emp_x = rng.poisson(emp_umi * soup_rna[None, :], size=(n_empty_per_batch, n_genes_wt)).astype(np.float32)
        zero_x = np.zeros((200, n_genes_wt), dtype=np.float32)
        raw_x = sp.csr_matrix(np.vstack([b_cells_x, emp_x, zero_x]))
        raw_bcs = np.concatenate(
            [
                b_cell_bcs,
                [f"{b_name}_emp_{j}" for j in range(n_empty_per_batch)],
                [f"{b_name}_zero_{j}" for j in range(200)],
            ]
        )
        raw_lanes[b_name] = {
            "raw_counts": raw_x,
            "raw_barcodes": raw_bcs,
            "cell_barcodes": b_cell_bcs,
            "gene_names": gene_names,
            "gene_ids": gene_ids,
        }

    # Protein ambient profile (per-batch)
    prot_amb = AmbientProfile(
        feature_names=prot_names,
        profile=np.stack([soup_adt, soup_adt]),
        log1p_mean=np.zeros((2, n_prots)),
        log1p_sd=np.ones((2, n_prots)),
        dsb_log_mean=np.zeros((2, n_prots)),
        dsb_log_sd=np.ones((2, n_prots)),
        n_cell_free=200,
        droplet_counts=np.stack([soup_adt * 2500.0, soup_adt * 2500.0]),
        index=("B0", "B1"),
        index_key="batch",
        n_empty_droplets={"B0": 100, "B1": 100},
    )

    return {
        "adata_wt": adata_wt,
        "adata_hvg": adata_hvg,
        "raw_lanes": raw_lanes,
        "prot_amb": prot_amb,
        "isotypes": ["Iso0", "Iso1"],
        "soup_rna": soup_rna,
        "cell_type": cell_type,
        "batches": batches,
    }


def test_estimate_rna_ambient_whole_transcriptome_and_projection():
    bundle = _make_multibatch_citeseq_with_raw(seed=101)
    lane0 = bundle["raw_lanes"]["B0"]

    prof_wt = estimate_rna_ambient(
        lane0["raw_counts"],
        lane0["raw_barcodes"],
        lane0["cell_barcodes"],
        lane0["gene_names"],
        gene_ids=lane0["gene_ids"],
        min_empty_counts=10,
        min_empty_droplets=30,
    )
    assert isinstance(prof_wt, RnaAmbientProfile)
    assert prof_wt.is_pooled
    assert len(prof_wt.gene_names) == 120
    assert np.isclose(prof_wt.profile.sum(), 1.0)
    assert np.isclose(prof_wt.mass_in_genes[0], 1.0)
    # Composition closely matches planted soup
    assert np.corrcoef(prof_wt.profile, bundle["soup_rna"])[0, 1] > 0.97
    # Estimated whole-transcriptome burden should be well above empty median (~35) and near planted (~120)
    c_wt = float(np.exp(prof_wt.log_ambient_total[0]))
    assert 40.0 <= c_wt <= 240.0

    # Project onto 50-gene HVG subset (by symbol and by Ensembl ID)
    hvg_names = lane0["gene_names"][:50]
    hvg_ids = lane0["gene_ids"][:50]
    prof_hvg = prof_wt.project_to_genes(hvg_names)
    prof_hvg_by_id = prof_wt.project_to_genes([f"ALIAS_{i}" for i in range(50)], gene_ids=hvg_ids)
    assert np.allclose(prof_hvg.profile, prof_hvg_by_id.profile)
    assert np.allclose(prof_hvg.log_ambient_total, prof_hvg_by_id.log_ambient_total)
    expected_mass = float(prof_wt.profile[:50].sum())
    assert np.isclose(prof_hvg.mass_in_genes[0], expected_mass, rtol=1e-5)
    assert np.exp(prof_hvg.log_ambient_total[0]) < c_wt

    # Direct model_genes projection inside estimate_rna_ambient
    prof_direct = estimate_rna_ambient(
        lane0["raw_counts"],
        lane0["raw_barcodes"],
        lane0["cell_barcodes"],
        lane0["gene_names"],
        gene_ids=lane0["gene_ids"],
        model_genes=hvg_names,
        model_gene_ids=hvg_ids,
        min_empty_counts=10,
        min_empty_droplets=30,
    )
    assert np.allclose(prof_direct.profile, prof_hvg.profile)
    assert prof_direct.gene_names == hvg_names

    # JSON serialization round-trip + corruption check
    rt = RnaAmbientProfile.from_dict(prof_wt.to_dict())
    assert rt == prof_wt
    bad = prof_wt.to_dict()
    bad["gene_names"][0] = "CORRUPTED"
    with pytest.raises(FeatureMismatchError):
        RnaAmbientProfile.from_dict(bad)

    # Missing target gene raises FeatureMismatchError
    with pytest.raises(FeatureMismatchError):
        prof_wt.project_to_genes(["G_0", "NOT_A_GENE"])

    # Standalone level estimator validation
    est = estimate_rna_ambient_level(
        bundle["adata_wt"].X.toarray()[:80],
        prof_wt.profile,
        empty_median=35.0,
        n_clusters=2,
        seed=0,
    )
    assert est["n_genes"] >= 10
    assert est["c_selected"] == est["c_cell_q15"]


def test_estimate_rna_ambient_per_sample_intersects_gene_ids():
    bundle = _make_multibatch_citeseq_with_raw(seed=102)
    l0 = dict(bundle["raw_lanes"]["B0"])
    l1 = dict(bundle["raw_lanes"]["B1"])
    # Simulate different GENCODE release in lane B1 (10 fewer trailing genes, renamed symbol for gene 0)
    l1["raw_counts"] = l1["raw_counts"][:, :110]
    l1["gene_names"] = ["G_0_RENAMED"] + list(l1["gene_names"][1:110])
    l1["gene_ids"] = list(l1["gene_ids"][:110])

    with pytest.warns(UserWarning, match="Intersected 110 shared gene_ids"):
        prof_multi = estimate_rna_ambient_per_sample(
            {"B0": l0, "B1": l1},
            index_key="batch",
            min_empty_counts=10,
            min_empty_droplets=30,
        )
    assert prof_multi.index == ("B0", "B1")
    assert prof_multi.index_key == "batch"
    assert prof_multi.profile.shape == (2, 110)
    assert prof_multi.gene_names[0] == "G_0"
    assert prof_multi.gene_ids is not None and prof_multi.gene_ids[0] == "ENSG000000"
    # Higher planted soup in B1 than B0
    assert prof_multi.log_ambient_total[1] > prof_multi.log_ambient_total[0]

    # Strict no-silent-broadcast on pooled profile
    pooled = estimate_rna_ambient(
        l0["raw_counts"],
        l0["raw_barcodes"],
        l0["cell_barcodes"],
        l0["gene_names"],
        min_empty_counts=10,
        min_empty_droplets=30,
    )
    with pytest.raises(AmbientProfileError, match="silently broadcast"):
        pooled.align_to_groups(["B0", "B1"])


def test_hdprovi_rna_ambient_train_posterior_and_save_load_roundtrip(tmp_path):
    bundle = _make_multibatch_citeseq_with_raw(seed=103)
    rna_amb_wt = estimate_rna_ambient_per_sample(
        bundle["raw_lanes"],
        index_key="batch",
        min_empty_counts=10,
        min_empty_droplets=30,
    )
    adata_hvg = bundle["adata_hvg"].copy()
    HDProVI.setup_anndata(
        adata_hvg,
        layer="counts",
        protein_expression_obsm_key="protein",
        sample_key="sample",
        batch_key="batch",
    )
    model = HDProVI(
        adata_hvg,
        sample_key="sample",
        n_latent=8,
        n_latent_u=4,
        n_latent_sample=4,
        protein_noise_model="ambient_isotype",
        ambient_profile=bundle["prot_amb"],
        isotype_names=bundle["isotypes"],
        rna_ambient_profile=rna_amb_wt,
    )
    assert model.module.rna_ambient is True
    assert model.module.rna_profile.shape == (2, 50)
    assert model._rna_ambient_profile is not None
    assert len(model._rna_ambient_profile.gene_names) == 50

    model.train(
        max_epochs=25,
        n_epochs_kl_warmup=10,
        batch_size=64,
        accelerator="cpu",
        early_stopping=False,
        enable_progress_bar=False,
    )

    # Check get_rna_posterior with both n_draws=1 and n_draws=4, plus gene_list & library_size
    post1 = model.get_rna_posterior(adata_hvg, n_draws=1, batch_size=64, random_state=0)
    post4 = model.get_rna_posterior(adata_hvg, n_draws=4, batch_size=64, random_state=0)
    expected_keys = {
        "mean",
        "lower",
        "upper",
        "log_mean",
        "log_sd",
        "prior_conflict",
        "counts_denoised",
        "ambient_clean",
        "native_share",
        "ambient_burden",
        "ambient_fraction",
    }
    assert set(post1.keys()) == expected_keys
    assert set(post4.keys()) == expected_keys
    assert post4["counts_denoised"].shape == (adata_hvg.n_obs, 50)
    assert post4["ambient_burden"].shape == (adata_hvg.n_obs, 1)
    assert post4["ambient_fraction"].shape == (adata_hvg.n_obs, 1)
    assert (post4["ambient_fraction"].to_numpy() > 0.0).all()
    assert (post4["ambient_fraction"].to_numpy() <= 0.90 + 1e-6).all()
    assert (post4["counts_denoised"].to_numpy() <= post4["ambient_clean"].to_numpy() + 1e-5).all()

    # Verify off-lineage RNA ambient removal while retaining on-lineage marker signal
    raw_hvg = adata_hvg.layers["counts"].toarray()
    ct = bundle["cell_type"]
    t_markers = slice(0, 10)
    b_markers = slice(10, 20)
    denoised = post4["counts_denoised"].to_numpy()
    off_raw = raw_hvg[ct == 1, t_markers].sum() + raw_hvg[ct == 0, b_markers].sum()
    off_den = denoised[ct == 1, t_markers].sum() + denoised[ct == 0, b_markers].sum()
    on_raw = raw_hvg[ct == 0, t_markers].sum() + raw_hvg[ct == 1, b_markers].sum()
    on_den = denoised[ct == 0, t_markers].sum() + denoised[ct == 1, b_markers].sum()
    assert off_den < 0.35 * off_raw, f"Expected strong off-lineage RNA soup removal, got {off_den}/{off_raw}"
    assert on_den > 0.80 * on_raw, f"Expected own-lineage RNA retention, got {on_den}/{on_raw}"

    # Clonal spike still triggers prior_conflict
    ad_spike = adata_hvg.copy()
    x_sp = ad_spike.layers["counts"].toarray()
    x_sp[0, 35] = 4000.0
    ad_spike.layers["counts"] = sp.csr_matrix(x_sp)
    post_sp = model.get_rna_posterior(ad_spike, indices=np.arange(10), gene_list=["G_35"], n_draws=3, random_state=0)
    assert bool(post_sp["prior_conflict"].iloc[0, 0]) is True

    # Save / load sidecar round-trip preserves exact parameters and posterior outputs
    save_dir = tmp_path / "rna_amb_ckpt"
    model.save(save_dir, overwrite=True)
    assert (save_dir / "rna_ambient_profile.json").exists()
    reloaded = HDProVI.load(save_dir, adata=adata_hvg, accelerator="cpu")
    assert reloaded.module.rna_ambient is True
    assert reloaded._rna_ambient_profile == model._rna_ambient_profile
    assert torch.allclose(reloaded.module.rna_profile, model.module.rna_profile)
    assert torch.allclose(reloaded.module.rna_log_total, model.module.rna_log_total)
    assert torch.allclose(reloaded.module.rna_log_lib_med, model.module.rna_log_lib_med)
    assert torch.allclose(reloaded.module.rna_rt_alpha_logit, model.module.rna_rt_alpha_logit)
    post_re = reloaded.get_rna_posterior(adata_hvg, n_draws=4, batch_size=64, random_state=0)
    assert np.allclose(post4["counts_denoised"].to_numpy(), post_re["counts_denoised"].to_numpy(), atol=1e-4)

    # Also verify rna_ambient works cleanly with protein_noise_model="totalvi"
    m_tv = HDProVI(
        adata_hvg,
        sample_key="sample",
        n_latent=6,
        n_latent_u=4,
        n_latent_sample=4,
        protein_noise_model="totalvi",
        rna_ambient_profile=rna_amb_wt,
    )
    m_tv.train(max_epochs=2, batch_size=64, accelerator="cpu", early_stopping=False, enable_progress_bar=False)
    p_tv = m_tv.get_rna_posterior(adata_hvg, n_draws=1, batch_size=64, random_state=0)
    assert "counts_denoised" in p_tv


def test_whole_transcriptome_decoder_and_scverse_immutability(tmp_path):
    bundle = _make_multibatch_citeseq_with_raw(seed=104)
    rna_amb_wt = estimate_rna_ambient_per_sample(
        bundle["raw_lanes"],
        index_key="batch",
        min_empty_counts=10,
        min_empty_droplets=30,
    )
    adata_hvg = bundle["adata_hvg"].copy()
    adata_wt = bundle["adata_wt"].copy()
    # Shuffle row order of adata_wt to verify row-order alignment & zero in-place mutation
    perm = np.random.default_rng(7).permutation(adata_wt.n_obs)
    adata_wt_shuf = adata_wt[perm].copy()
    obs_before = adata_wt_shuf.obs.copy()
    uns_keys_before = set(adata_wt_shuf.uns.keys())

    HDProVI.setup_anndata(
        adata_hvg,
        layer="counts",
        protein_expression_obsm_key="protein",
        sample_key="sample",
        batch_key="batch",
    )
    model = HDProVI(
        adata_hvg,
        sample_key="sample",
        n_latent=8,
        n_latent_u=4,
        n_latent_sample=4,
        protein_noise_model="ambient_isotype",
        ambient_profile=bundle["prot_amb"],
        isotype_names=bundle["isotypes"],
        rna_ambient_profile=rna_amb_wt,
    )
    model.train(
        max_epochs=15,
        n_epochs_kl_warmup=8,
        batch_size=64,
        accelerator="cpu",
        early_stopping=False,
        enable_progress_bar=False,
    )
    z_before = model.get_latent_representation(adata_hvg, give_mean=True, give_z=True)

    wt_dec = model.fit_whole_transcriptome_decoder(
        adata_wt_shuf,
        layer="counts",
        rna_ambient_profile=rna_amb_wt,
        min_cells=5,
        epochs=25,
        batch_size=64,
        seed=0,
        accelerator="cpu",
    )
    assert isinstance(wt_dec, WholeTranscriptomeDecoder)
    assert wt_dec.n_genes == 120
    assert wt_dec.training_summary_["n_genes"] == 120
    # Caller adata_wt_shuf and parent model latent space are completely untouched
    pd.testing.assert_frame_equal(adata_wt_shuf.obs, obs_before)
    assert set(adata_wt_shuf.uns.keys()) == uns_keys_before
    z_after = model.get_latent_representation(adata_hvg, give_mean=True, give_z=True)
    assert np.allclose(z_before, z_after)

    # 1) Default sparse-first prediction across ALL genes (no dense (N, G_all) materialization)
    pred_full = wt_dec.predict(adata_wt_shuf, layer="counts", compute_batch_corrected=True)
    assert set(pred_full.keys()) == {"counts_denoised", "ambient_clean", "bc_ratio", "theta", "obs_names", "var_names"}
    x_full_csr = adata_wt_shuf.layers["counts"].tocsr()
    x_zero_mask = x_full_csr.toarray() == 0
    for k in ("counts_denoised", "ambient_clean", "bc_ratio"):
        assert sp.isspmatrix_csr(pred_full[k]), f"{k} must be a scipy.sparse.csr_matrix by default"
        assert pred_full[k].shape == x_full_csr.shape
        assert pred_full[k].nnz <= x_full_csr.nnz
        dense_k = pred_full[k].toarray()
        assert np.all(np.isfinite(dense_k))
        assert (dense_k >= 0.0).all()
        assert np.all(dense_k[x_zero_mask] == 0.0), f"{k} introduced nonzero fill-in at raw zero entries"
    # Off-lineage ambient gating strictly reduces nnz below raw counts
    assert pred_full["counts_denoised"].nnz < x_full_csr.nnz
    assert pred_full["bc_ratio"].nnz <= pred_full["counts_denoised"].nnz
    # Drops directly into an AnnData layer as a sparse CSR matrix
    ad_layer_check = adata_wt_shuf[:, pred_full["var_names"]].copy()
    ad_layer_check.layers["rna_bc"] = pred_full["bc_ratio"]
    assert sp.isspmatrix_csr(ad_layer_check.layers["rna_bc"])

    # 2) Subset sparse prediction matches full-transcriptome bc_ratio bit-for-bit
    non_hvg_genes = [f"G_{i}" for i in range(70, 86)]
    pred_sub_sp = wt_dec.predict(adata_wt_shuf, genes=non_hvg_genes, layer="counts", compute_batch_corrected=True)
    sub_col_pos = pd.Index(pred_full["var_names"]).get_indexer(non_hvg_genes)
    assert sp.isspmatrix_csr(pred_sub_sp["bc_ratio"])
    assert np.allclose(
        pred_sub_sp["bc_ratio"].toarray(),
        pred_full["bc_ratio"][:, sub_col_pos].toarray(),
        atol=1e-5,
    )

    # 3) Opt-in outputs="all" + return_sparse=False returns dense DataFrames for all readouts
    pred_sub = wt_dec.predict(
        adata_wt_shuf,
        genes=non_hvg_genes,
        layer="counts",
        outputs="all",
        return_sparse=False,
        compute_batch_corrected=True,
    )
    for k in ("counts_denoised", "ambient_clean", "posterior", "posterior_total", "scale", "bc_ratio", "bc_decoder"):
        assert isinstance(pred_sub[k], pd.DataFrame)
        assert pred_sub[k].shape == (adata_wt_shuf.n_obs, len(non_hvg_genes))
        assert list(pred_sub[k].index) == list(adata_wt_shuf.obs_names)
        assert list(pred_sub[k].columns) == non_hvg_genes
        assert np.all(np.isfinite(pred_sub[k].to_numpy()))
        assert (pred_sub[k].to_numpy() >= 0.0).all()
    assert list(pred_sub["theta"].index) == non_hvg_genes
    assert (pred_sub["theta"].to_numpy() > 0.0).all()

    # Non-HVG lineage markers (G_70..77 T vs G_78..85 B) separate cell types cleanly in denoised posterior
    ct_shuf = adata_wt_shuf.obs["cell_type"].to_numpy()
    t_mean_on_t = pred_sub["posterior"].loc[ct_shuf == "T", [f"G_{i}" for i in range(70, 78)]].to_numpy().mean()
    t_mean_on_b = pred_sub["posterior"].loc[ct_shuf == "B", [f"G_{i}" for i in range(70, 78)]].to_numpy().mean()
    assert t_mean_on_t > 5.0 * t_mean_on_b

    # Save / load round-trip on WholeTranscriptomeDecoder
    wt_dir = tmp_path / "wt_decoder"
    wt_dec.save(wt_dir, overwrite=True)
    wt_loaded = WholeTranscriptomeDecoder.load(wt_dir, accelerator="cpu")
    pred_loaded = wt_loaded.predict(
        adata_wt_shuf,
        genes=non_hvg_genes,
        model=model,
        layer="counts",
        outputs="all",
        return_sparse=False,
        compute_batch_corrected=True,
    )
    assert np.allclose(pred_sub["posterior"].to_numpy(), pred_loaded["posterior"].to_numpy(), atol=1e-5)
    assert np.allclose(pred_sub["bc_ratio"].to_numpy(), pred_loaded["bc_ratio"].to_numpy(), atol=1e-5)

    # Also works on MuData input (default sparse CSR)
    mdata_wt = md.MuData({"rna": adata_wt_shuf.copy()})
    pred_md = wt_dec.predict(mdata_wt, genes=non_hvg_genes, layer="counts", rna_modality="rna")
    assert sp.isspmatrix_csr(pred_md["counts_denoised"])
    assert np.allclose(pred_sub_sp["counts_denoised"].toarray(), pred_md["counts_denoised"].toarray(), atol=1e-5)


def test_batch_corrected_counts_and_dispersion_diagnostics():
    bundle = _make_multibatch_citeseq_with_raw(seed=105, batch_rna_shift=1.0, batch_adt_shift=1.0)
    adata_hvg = bundle["adata_hvg"].copy()
    HDProVI.setup_anndata(
        adata_hvg,
        layer="counts",
        protein_expression_obsm_key="protein",
        sample_key="sample",
        batch_key="batch",
    )
    model = HDProVI(
        adata_hvg,
        sample_key="sample",
        n_latent=8,
        n_latent_u=4,
        n_latent_sample=4,
        protein_noise_model="ambient_isotype",
        ambient_profile=bundle["prot_amb"],
        isotype_names=bundle["isotypes"],
    )
    model.train(
        max_epochs=45,
        n_epochs_kl_warmup=15,
        lr=1e-2,
        batch_size=32,
        accelerator="cpu",
        early_stopping=False,
        enable_progress_bar=False,
    )

    # Backward compatibility: without rna_ambient_profile, get_rna_posterior keeps the exact 6 original keys
    post_plain = model.get_rna_posterior(adata_hvg, n_draws=2, batch_size=64, random_state=0)
    assert set(post_plain.keys()) == {"mean", "lower", "upper", "log_mean", "log_sd", "prior_conflict"}

    # Batch-corrected counts in both modes + n_draws=1, shuffled indices, and explicit ref_batch
    bc_ratio = model.get_batch_corrected_counts(adata_hvg, mode="ratio", n_draws=4, batch_size=64, random_state=0)
    bc_ratio_dense = model.get_batch_corrected_counts(
        adata_hvg, mode="ratio", sparse_rna=False, n_draws=4, batch_size=64, random_state=0
    )
    bc_dec = model.get_batch_corrected_counts(adata_hvg, mode="decoder", n_draws=4, batch_size=64, random_state=0)
    bc_ref0 = model.get_batch_corrected_counts(adata_hvg, mode="ratio", ref_batch="B0", n_draws=1, random_state=0)

    # Default mode="ratio" returns sparse CSR RNA with exact zero preservation (zero fill-in)
    raw_hvg_csr = adata_hvg.layers["counts"].tocsr()
    raw_hvg_arr = raw_hvg_csr.toarray()
    assert sp.isspmatrix_csr(bc_ratio["rna"])
    assert sp.isspmatrix_csr(bc_ref0["rna"])
    assert isinstance(bc_ratio_dense["rna"], pd.DataFrame)
    assert isinstance(bc_dec["rna"], pd.DataFrame)
    assert bc_ratio["rna"].nnz <= raw_hvg_csr.nnz
    assert np.all(bc_ratio["rna"].toarray()[raw_hvg_arr == 0] == 0.0)
    assert np.allclose(bc_ratio["rna"].toarray(), bc_ratio_dense["rna"].to_numpy(), atol=1e-5)

    # Non-monotonic index order preserves exact row correspondence on sparse CSR output
    shuf_idx = np.array([15, 3, 42, 0, 99, 7])
    bc_shuf = model.get_batch_corrected_counts(
        adata_hvg, indices=shuf_idx, mode="ratio", n_draws=1, batch_size=64, random_state=0
    )
    assert sp.isspmatrix_csr(bc_shuf["rna"])
    assert bc_shuf["rna"].shape == (len(shuf_idx), 50)
    assert list(bc_shuf["protein"].index) == list(adata_hvg.obs_names[shuf_idx])
    assert np.all(bc_shuf["rna"].toarray()[raw_hvg_arr[shuf_idx] == 0] == 0.0)

    for res in (bc_ratio, bc_dec, bc_ref0):
        assert set(res.keys()) == {"rna", "protein"}
        rna_arr = res["rna"].toarray() if sp.issparse(res["rna"]) else res["rna"].to_numpy()
        assert rna_arr.shape == (adata_hvg.n_obs, 50)
        assert res["protein"].shape == (adata_hvg.n_obs, 8)  # 2 isotypes dropped
        assert np.all(np.isfinite(rna_arr))
        assert np.all(np.isfinite(res["protein"].to_numpy()))
        assert (rna_arr >= 0.0).all()
        assert (res["protein"].to_numpy() >= 0.0).all()

    # Quantify batch log-ratio reduction on shifted RNA genes (30..49) and shifted ADT proteins (0..7)
    b0 = bundle["batches"] == "B0"
    b1 = bundle["batches"] == "B1"

    def _mean_abs_batch_log_diff(arr: np.ndarray) -> float:
        m0 = np.log1p(arr[b0].mean(axis=0))
        m1 = np.log1p(arr[b1].mean(axis=0))
        return float(np.mean(np.abs(m1 - m0)))

    raw_rna_shift = _mean_abs_batch_log_diff(raw_hvg_arr[:, 30:50])
    rat_rna_shift = _mean_abs_batch_log_diff(bc_ratio["rna"].toarray()[:, 30:50])
    dec_rna_shift = _mean_abs_batch_log_diff(bc_dec["rna"].to_numpy()[:, 30:50])
    assert rat_rna_shift < 0.6 * raw_rna_shift
    assert dec_rna_shift < 0.6 * raw_rna_shift

    raw_adt_shift = _mean_abs_batch_log_diff(adata_hvg.obsm["protein"].iloc[:, :8].to_numpy())
    rat_adt_shift = _mean_abs_batch_log_diff(bc_ratio["protein"].to_numpy())
    dec_adt_shift = _mean_abs_batch_log_diff(bc_dec["protein"].to_numpy())
    assert rat_adt_shift < 0.5 * raw_adt_shift
    assert dec_adt_shift < 0.5 * raw_adt_shift

    # Validation checks
    with pytest.raises(ValueError, match="mode must be"):
        model.get_batch_corrected_counts(adata_hvg, mode="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="inherently dense"):
        model.get_batch_corrected_counts(adata_hvg, mode="decoder", sparse_rna=True)
    with pytest.raises(ValueError, match="ref_batch"):
        model.get_batch_corrected_counts(adata_hvg, ref_batch="UNKNOWN_BATCH")

    # RNA dispersion diagnostics: bimodal bursty genes (G_20..29) should have low theta_cell (high bimodality_score)
    diag = model.get_rna_dispersion_diagnostics(adata_hvg, min_mean=0.05)
    assert list(diag.columns) == [
        "theta_cell",
        "overdispersion",
        "mean_count",
        "shrinkage_weight",
        "bimodality_score",
        "high_heterogeneity_flag",
    ]
    assert list(diag.index) == list(adata_hvg.var_names)
    expected_w = diag["mean_count"] / (diag["mean_count"] + diag["theta_cell"])
    assert np.allclose(diag["shrinkage_weight"].to_numpy(), expected_w.to_numpy())
    assert np.allclose(diag["overdispersion"].to_numpy(), 1.0 / diag["theta_cell"].to_numpy())

    # Compare bimodal genes (G_20..29) vs unimodal shared genes (G_30..49)
    sub_genes = [f"G_{i}" for i in range(20, 50)]
    y_bim = np.array([1 if i < 30 else 0 for i in range(20, 50)])
    auc = float(roc_auc_score(y_bim, diag.loc[sub_genes, "bimodality_score"].to_numpy()))
    assert auc > 0.85, f"Expected bimodal detector AUROC > 0.85, got {auc:.3f}"

    # Also verify gene_dispersion='gene-batch' summarizes cleanly across batches
    m_gb = HDProVI(
        adata_hvg,
        sample_key="sample",
        n_latent=6,
        n_latent_u=4,
        n_latent_sample=4,
        gene_dispersion="gene-batch",
        protein_noise_model="totalvi",
    )
    m_gb.train(max_epochs=2, batch_size=64, accelerator="cpu", early_stopping=False, enable_progress_bar=False)
    diag_gb = m_gb.get_rna_dispersion_diagnostics(adata_hvg)
    assert diag_gb.shape == (50, 6)
    assert np.all(np.isfinite(diag_gb["theta_cell"].to_numpy()))


def test_top_level_exports():
    for name in (
        "RnaAmbientProfile",
        "WholeTranscriptomeDecoder",
        "estimate_rna_ambient",
        "estimate_rna_ambient_level",
        "estimate_rna_ambient_per_sample",
    ):
        assert hasattr(hdprovi, name), f"Missing top-level export {name}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_rna_ambient_cuda_graph_capture_and_wt_decoder_gpu():
    """Verify rna_ambient=True captures the CUDA graph cleanly (no host-sync fallback) and WT decoder runs on GPU."""
    bundle = _make_multibatch_citeseq_with_raw(seed=106, n_cells_per_batch=128)
    rna_amb_wt = estimate_rna_ambient_per_sample(
        bundle["raw_lanes"],
        index_key="batch",
        min_empty_counts=10,
        min_empty_droplets=30,
    )
    adata_hvg = bundle["adata_hvg"].copy()
    HDProVI.setup_anndata(
        adata_hvg,
        layer="counts",
        protein_expression_obsm_key="protein",
        sample_key="sample",
        batch_key="batch",
    )
    model = HDProVI(
        adata_hvg,
        sample_key="sample",
        n_latent=8,
        n_latent_u=4,
        n_latent_sample=4,
        protein_noise_model="ambient_isotype",
        ambient_profile=bundle["prot_amb"],
        isotype_names=bundle["isotypes"],
        rna_ambient_profile=rna_amb_wt,
    )
    model.train(
        max_epochs=4,
        n_epochs_kl_warmup=2,
        batch_size=64,
        accelerator="gpu",
        devices=1,
        early_stopping=False,
        enable_progress_bar=False,
    )
    plan = model.trainer.lightning_module
    assert isinstance(plan._step_graph, tuple), (
        "HDProVI with rna_ambient_profile must stay CUDA-graph-capturable without host-to-device sync fallbacks."
    )
    post = model.get_rna_posterior(adata_hvg, n_draws=2, batch_size=64, random_state=0)
    assert np.all(np.isfinite(post["counts_denoised"].to_numpy()))

    bc_gpu = model.get_batch_corrected_counts(adata_hvg, mode="ratio", n_draws=2, batch_size=64, random_state=0)
    assert sp.isspmatrix_csr(bc_gpu["rna"])
    assert bc_gpu["rna"].nnz <= adata_hvg.layers["counts"].tocsr().nnz

    wt_dec = model.fit_whole_transcriptome_decoder(
        bundle["adata_wt"],
        layer="counts",
        rna_ambient_profile=rna_amb_wt,
        min_cells=5,
        epochs=5,
        batch_size=64,
        seed=0,
        accelerator="gpu",
    )
    assert wt_dec.device.type == "cuda"
    pred = wt_dec.predict(bundle["adata_wt"], genes=[f"G_{i}" for i in range(70, 80)], compute_batch_corrected=True)
    assert sp.isspmatrix_csr(pred["bc_ratio"])
    assert np.all(np.isfinite(pred["bc_ratio"].data))


def test_wt_decoder_subset_and_save_load_determinism_with_rna_ambient(tmp_path):
    """Predicting on a cell subset or reloaded WT decoder must match full-cohort predictions with rna_ambient."""
    bundle = _make_multibatch_citeseq_with_raw(seed=107, n_cells_per_batch=96)
    rna_amb_wt = estimate_rna_ambient_per_sample(
        bundle["raw_lanes"],
        index_key="batch",
        min_empty_counts=10,
        min_empty_droplets=30,
    )
    adata_hvg = bundle["adata_hvg"].copy()
    HDProVI.setup_anndata(
        adata_hvg,
        layer="counts",
        protein_expression_obsm_key="protein",
        sample_key="sample",
        batch_key="batch",
    )
    model = HDProVI(
        adata_hvg,
        sample_key="sample",
        n_latent=6,
        n_latent_u=4,
        n_latent_sample=4,
        protein_noise_model="ambient_isotype",
        ambient_profile=bundle["prot_amb"],
        isotype_names=bundle["isotypes"],
        rna_ambient_profile=rna_amb_wt,
    )
    model.train(
        max_epochs=3,
        n_epochs_kl_warmup=2,
        batch_size=64,
        accelerator="cpu",
        early_stopping=False,
        enable_progress_bar=False,
    )
    wt = model.fit_whole_transcriptome_decoder(
        bundle["adata_wt"],
        layer="counts",
        rna_ambient_profile=rna_amb_wt,
        min_cells=5,
        epochs=5,
        batch_size=64,
        seed=0,
        accelerator="cpu",
    )
    pred_full_1 = wt.predict(bundle["adata_wt"], layer="counts", compute_batch_corrected=True)
    pred_full_2 = wt.predict(bundle["adata_wt"], layer="counts", compute_batch_corrected=True)
    for key in ("counts_denoised", "ambient_clean", "bc_ratio"):
        diff_rep = float(np.abs((pred_full_1[key] - pred_full_2[key]).data).max(initial=0.0))
        assert diff_rep < 1e-5, f"Non-deterministic repeat predict() for {key}: {diff_rep}"

    sub_idx = np.array([5, 17, 42, 100, 150, 180])
    adata_sub = bundle["adata_wt"][sub_idx].copy()
    wt_dir = tmp_path / "wt_sub"
    wt.save(wt_dir, overwrite=True)
    wt_loaded = WholeTranscriptomeDecoder.load(wt_dir, accelerator="cpu", parent_model=model)
    pred_sub = wt_loaded.predict(adata_sub, layer="counts", compute_batch_corrected=True)
    for key in ("counts_denoised", "ambient_clean", "bc_ratio"):
        diff_sub = float(np.abs((pred_full_1[key][sub_idx] - pred_sub[key]).data).max(initial=0.0))
        assert diff_sub < 1e-4, f"Subset / reloaded WT predict() drifted for {key}: {diff_sub}"
