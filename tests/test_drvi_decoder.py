"""Unit and integration tests for opt-in experimental DRVI RNA decoder & interpretability suite.

Covers:
- Self-contained SplitAdditiveRNADecoder (2D & 3D MC shapes, covariates, ZINB, inspect_mode)
- End-to-end HDProVI(decoder_mode="drvi") with ambient_isotype, totalvi, and ZINB
- save()/load() round-trip, Arches load_query_data() surgery, WholeTranscriptomeDecoder parity
- Interpretability & posterior-collapse suite: get_latent_dimension_stats(), get_split_effects()
  (ood/ind/both, directional/non-directional, local RNG isolation), test_split_effects(),
  check_drvi_posterior_collapse(), run_diagnostics() integration, and plot_latent_dimension_stats()
- Guardrails: MLP default rejects DRVI-only methods cleanly; auto DESeq2 size-factor guard at delta=0.1
"""

from __future__ import annotations

import os
from pathlib import Path

import anndata as ad
import matplotlib
import numpy as np
import pytest
import scvi
import torch

from hdprovi import (
    HDProVI,
    estimate_adt_ambient_per_sample,
    plot_latent_dimension_stats,
)
from hdprovi.diagnostics import check_drvi_posterior_collapse
from hdprovi.module import SplitAdditiveRNADecoder
from tests.conftest import _build_multidonor_citeseq

_MULE_H5AD_ENV = os.environ.get("HDPROVI_MULE_H5AD", "")
MULE_H5AD = Path(_MULE_H5AD_ENV) if _MULE_H5AD_ENV else None

matplotlib.use("Agg")


def test_split_additive_rna_decoder_shapes_modes_and_mc_broadcasting():
    torch.manual_seed(0)
    for split_method in ("split_map", "split_mask"):
        for agg in ("logsumexp", "mean"):
            for reuse in ("everywhere", "hidden", "last", "hidden_except_first", "nowhere"):
                dec = SplitAdditiveRNADecoder(
                    n_input=6,
                    n_output=12,
                    n_split=6,
                    split_method=split_method,
                    split_aggregation=agg,
                    n_cat_list=[3, 2],
                    n_continuous_cov=2,
                    n_layers=2,
                    n_hidden=16,
                    reuse_weights=reuse,
                    model_zero_inflation=True,
                )
                z2 = torch.randn(5, 6)
                b2 = torch.randint(0, 3, (5, 1))
                c2 = torch.randint(0, 2, (5, 1))
                cont2 = torch.randn(5, 2)

                dec.inspect_mode = False
                logit2, drop2, per2 = dec(z2, b2, c2, cont=cont2)
                assert logit2.shape == (5, 12)
                assert drop2 is not None and drop2.shape == (5, 12)
                assert per2 is None

                # inspect_mode returns per-split logits (B, n_split, G)
                dec.inspect_mode = True
                logit2_i, _, per2_i = dec(z2, b2, c2, cont=cont2)
                torch.testing.assert_close(logit2_i, logit2)
                assert per2_i is not None and per2_i.shape == (5, 6, 12)

                # 3D MC draw shape (n_samples, B, n_latent) with 2D covariates broadcasts cleanly
                z3 = torch.randn(4, 5, 6)
                logit3, drop3, per3 = dec(z3, b2, c2, cont=cont2)
                assert logit3.shape == (4, 5, 12)
                assert drop3 is not None and drop3.shape == (4, 5, 12)
                assert per3 is not None and per3.shape == (4, 5, 6, 12)


def test_split_additive_rna_decoder_single_batch_covariates_and_split_mask_blocks():
    torch.manual_seed(11)
    # 1. Single-batch (n_cat=1) followed by multi-level categorical covariates must not double-filter
    for n_cat_list in ([1, 2], [1, 2, 1, 3]):
        for split_method in ("split_map", "split_mask"):
            dec = SplitAdditiveRNADecoder(
                n_input=6,
                n_output=10,
                n_split=3,
                split_method=split_method,
                n_cat_list=n_cat_list,
                n_continuous_cov=1,
                n_hidden=16,
            )
            z = torch.randn(4, 6)
            cats_a = [torch.zeros((4, 1), dtype=torch.long) for _ in n_cat_list]
            cats_b = [torch.full((4, 1), c - 1, dtype=torch.long) for c in n_cat_list]
            cont = torch.randn(4, 1)
            out_a, _, _ = dec(z, *cats_a, cont=cont)
            out_b, _, _ = dec(z, *cats_b, cont=cont)
            assert out_a.shape == (4, 10)
            assert not torch.allclose(out_a, out_b)

    # 2. split_mask with 1 < n_split < n_latent (d = 2) must keep each split strictly block-diagonal
    dec_mask = SplitAdditiveRNADecoder(
        n_input=6,
        n_output=8,
        n_split=3,
        split_method="split_mask",
        n_hidden=16,
    )
    z_vec = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]])
    expected = torch.tensor(
        [
            [
                [1.0, 2.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 3.0, 4.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 5.0, 6.0],
            ]
        ]
    )
    torch.testing.assert_close(dec_mask._apply_split(z_vec), expected)
    z_3d = z_vec.unsqueeze(0).expand(2, 1, 6)
    torch.testing.assert_close(dec_mask._apply_split(z_3d), expected.unsqueeze(0).expand(2, 1, 3, 6))


def test_drvi_split_stats_and_ind_backed_duplicate_index_parity(fitted_drvi_model, tmp_path):
    model = fitted_drvi_model["model"]
    adata = fitted_drvi_model["adata"]
    h5_path = tmp_path / "backed_drvi.h5ad"
    adata.write_h5ad(h5_path)
    backed = ad.read_h5ad(h5_path, backed="r")
    try:
        dup_idx = np.array([0, 0, 1, 2, 2, 2, 3, 4], dtype=np.int64)
        st_mem = model.get_latent_dimension_stats(adata, indices=dup_idx)
        st_bak = model.get_latent_dimension_stats(backed, indices=dup_idx)
        for col in (
            "reconstruction_effect",
            "reconstruction_effect_pos",
            "reconstruction_effect_neg",
            "mean",
            "variance",
        ):
            np.testing.assert_allclose(st_bak[col].to_numpy(), st_mem[col].to_numpy(), rtol=1e-5, atol=1e-5)

        ind_mem = model.get_split_effects(adata, indices=dup_idx, method="ind", hide_vanished=False, top_n=5)
        ind_bak = model.get_split_effects(backed, indices=dup_idx, method="ind", hide_vanished=False, top_n=5)
        np.testing.assert_allclose(ind_bak["scores"].to_numpy(), ind_mem["scores"].to_numpy(), rtol=1e-5, atol=1e-5)
    finally:
        backed.file.close()


@pytest.fixture(scope="module")
def fitted_drvi_model(tmp_path_factory):
    scvi.settings.seed = 0
    fx = _build_multidonor_citeseq(seed=101)
    adata = fx["adata"].copy()
    samples = sorted(adata.obs["sample"].astype(str).unique().tolist())
    adata.obs["age"] = adata.obs["sample"].astype(str).map({s: float(25 + 5 * i) for i, s in enumerate(samples)})
    adata.obs["sex"] = (
        adata.obs["sample"].astype(str).map({s: ("F" if i % 2 == 0 else "M") for i, s in enumerate(samples)})
    )

    ambient = estimate_adt_ambient_per_sample(
        {sid: fx["lanes"][sid] for sid in samples},
        adt_features=fx["adt_features"],
        index_key="sample",
        method="umi_window",
    )
    HDProVI.setup_anndata(
        adata,
        layer="counts",
        protein_expression_obsm_key="protein",
        sample_key="sample",
        batch_key="batch",
    )
    model = HDProVI(
        adata,
        sample_key="sample",
        protein_noise_model="ambient_isotype",
        ambient_profile=ambient,
        isotype_names=fx["isotype_names"],
        n_latent=6,
        n_latent_u=4,
        n_latent_sample=4,
        decoder_mode="drvi",
        drvi_kwargs={"n_split": 6, "reuse_weights": "everywhere", "n_hidden": 32},
    )
    model.train(max_epochs=15, accelerator="cpu", batch_size=64, n_epochs_kl_warmup=5)
    return {"model": model, "adata": adata, "ambient": ambient, "fx": fx}


def test_drvi_end_to_end_interpretability_diagnostics_and_plotting(fitted_drvi_model, tmp_path):
    model = fitted_drvi_model["model"]
    adata = fitted_drvi_model["adata"]

    assert model.module.decoder_mode == "drvi"
    assert model.module.decoder.drvi_rna is not None
    assert model.module.decoder.px_decoder is None
    assert "decoder_mode: drvi" in model.summary_string

    # 1. Latent dimension stats & posterior collapse check
    stats_df = model.get_latent_dimension_stats(adata, vanished_threshold=0.5)
    assert len(stats_df) == 6
    for col in (
        "original_dim_id",
        "title",
        "order",
        "reconstruction_effect",
        "reconstruction_effect_pos",
        "reconstruction_effect_neg",
        "max_value",
        "z_base_var",
        "eps_var",
        "donor_var_fraction",
        "vanished",
        "vanished_positive_direction",
        "vanished_negative_direction",
    ):
        assert col in stats_df.columns
    assert np.isfinite(stats_df["reconstruction_effect"]).all()
    assert ((stats_df["donor_var_fraction"] >= 0.0) & (stats_df["donor_var_fraction"] <= 1.0)).all()

    # 2. get_split_effects across ood / ind / both + local RNG isolation
    state_before = np.random.get_state()[1].copy()
    eff_both = model.get_split_effects(
        adata,
        method="both",
        directional=True,
        n_steps=6,
        n_samples=4,
        hide_vanished=False,
        top_n=5,
        random_state=42,
    )
    state_after = np.random.get_state()[1]
    np.testing.assert_array_equal(state_before, state_after)

    assert set(eff_both.keys()) == {"stats", "scores", "raw_scores", "top_genes"}
    assert eff_both["scores"].shape == (adata.n_vars, 12)  # 6 splits x 2 directions
    assert "OOD_combined_positive" in eff_both["raw_scores"]
    assert "IND_exp_weighted_mean_negative" in eff_both["raw_scores"]
    assert len(eff_both["top_genes"]) == 12

    eff_nodir = model.get_split_effects(
        adata, method="ood", directional=False, n_steps=6, n_samples=4, hide_vanished=False
    )
    assert eff_nodir["scores"].shape == (adata.n_vars, 6)

    # 3. test_split_effects (2-group + covariates & continuous covariate_key)
    split_de = model.test_split_effects(
        adata,
        group1="treated",
        group2="control",
        group_key="condition",
        covariates=["sex"],
        cell_type_key="cell_type",
        cell_type="T_cell",
        hide_vanished=False,
        top_n_genes=5,
    )
    assert len(split_de) == 6
    assert {"eb_effect", "eb_pvalue", "eb_fdr", "is_sig", "top_genes_pos", "top_genes_neg"}.issubset(split_de.columns)
    assert np.isfinite(split_de["eb_pvalue"]).all()

    split_age = model.test_split_effects(
        adata,
        covariate_key="age",
        covariates=["sex"],
        hide_vanished=False,
    )
    assert len(split_age) == 6
    assert np.isfinite(split_age["eb_pvalue"]).all()

    # 4. Differential expression auto DESeq2 size-factor guard on DRVI (off at delta=0.1, on at delta=0.2)
    de_d01 = model.differential_expression(
        adata,
        group1="treated",
        group2="control",
        group_key="condition",
        delta=0.1,
        n_bootstrap=20,
        switched_off_proteins=[],
    )
    de_d02 = model.differential_expression(
        adata,
        group1="treated",
        group2="control",
        group_key="condition",
        delta=0.2,
        n_bootstrap=20,
        switched_off_proteins=[],
    )
    assert de_d01["rna"].attrs["normalize_size_factors"] is False
    assert de_d02["rna"].attrs["normalize_size_factors"] is True

    # 5. Batch-corrected sparse RNA counts & protein decomposition work seamlessly
    bc = model.get_batch_corrected_counts(adata, mode="ratio", n_draws=2)
    assert bc["rna"].shape == adata.shape
    assert bc["protein"].shape[0] == adata.n_obs

    # 6. Diagnostics integration & plotting
    col_rep = check_drvi_posterior_collapse(model, adata)
    assert "drvi_latent_dimension_stats" in col_rep.tables
    assert "drvi_vanished_fraction" in col_rep.metrics

    full_rep = model.run_diagnostics(adata, n_draws=2, include_ppc=False)
    assert full_rep.metrics["decoder_mode"] == "drvi"
    assert "drvi_latent_dimension_stats" in full_rep.tables

    fig_path = tmp_path / "drvi_stats.png"
    fig = plot_latent_dimension_stats(stats_df, save_path=str(fig_path))
    assert fig_path.exists() and fig_path.stat().st_size > 0
    matplotlib.pyplot.close(fig)


def test_drvi_save_load_arches_wt_and_zinb_parity(fitted_drvi_model, tmp_path):
    model = fitted_drvi_model["model"]
    adata = fitted_drvi_model["adata"]

    # 1. Exact save/load round-trip
    save_dir = tmp_path / "drvi_ckpt"
    model.save(save_dir, overwrite=True, save_anndata=False)
    loaded = HDProVI.load(save_dir, adata=adata, accelerator="cpu")
    assert loaded.module.decoder_mode == "drvi"
    assert loaded.module.decoder.drvi_rna is not None
    np.testing.assert_allclose(
        loaded.get_latent_representation(adata, give_z=True),
        model.get_latent_representation(adata, give_z=True),
        rtol=1e-5,
        atol=1e-5,
    )
    cf_orig = model.sample_counterfactual_expression(
        adata, indices=np.arange(8), target_samples=["S_0", "S_4"], n_draws=2, random_state=0
    )
    cf_load = loaded.sample_counterfactual_expression(
        adata, indices=np.arange(8), target_samples=["S_0", "S_4"], n_draws=2, random_state=0
    )
    np.testing.assert_allclose(cf_load["rna_rate"].values, cf_orig["rna_rate"].values, rtol=1e-5, atol=1e-5)

    # 2. Arches load_query_data parity (reference DRVI decoder stays frozen)
    q_ad = adata[:24].copy()
    q_ad.obs_names = [f"q_{i}" for i in range(q_ad.n_obs)]
    q_ad.obs["sample"] = "Q_new"
    q_ad.uns.pop("_scvi_uuid", None)
    q_ambient = estimate_adt_ambient_per_sample(
        {"Q_new": fitted_drvi_model["fx"]["lanes"]["S_0"]},
        adt_features=fitted_drvi_model["fx"]["adt_features"],
        index_key="sample",
        method="umi_window",
    )
    q_model = HDProVI.load_query_data(q_ad, save_dir, ambient_profile=q_ambient, accelerator="cpu")
    assert q_model.module.decoder_mode == "drvi"
    ref_w = q_model.module.decoder.drvi_rna.px_scale_decoder.weight.detach().clone()
    q_model.train(max_epochs=2, accelerator="cpu", batch_size=12, n_epochs_kl_warmup=1)
    torch.testing.assert_close(q_model.module.decoder.drvi_rna.px_scale_decoder.weight.detach(), ref_w)

    # 3. WholeTranscriptomeDecoder parity on DRVI model
    wt = model.fit_whole_transcriptome_decoder(
        adata, layer="counts", min_cells=1, epochs=2, batch_size=64, accelerator="cpu"
    )
    wt_pred = wt.predict(adata, layer="counts", outputs=["counts_denoised"])
    assert wt_pred["counts_denoised"].shape == adata.shape

    # 4. ZINB likelihood + MLP guardrails
    scvi.settings.seed = 0
    ad_tiny = scvi.data.synthetic_iid(batch_size=32, n_genes=10, n_proteins=4, n_batches=2, n_labels=2)
    ad_tiny.obs["sample"] = np.asarray([f"s{i % 4}" for i in range(ad_tiny.n_obs)])
    HDProVI.setup_anndata(
        ad_tiny, protein_expression_obsm_key="protein_expression", sample_key="sample", batch_key="batch"
    )

    m_zinb = HDProVI(
        ad_tiny,
        sample_key="sample",
        protein_noise_model="totalvi",
        gene_likelihood="zinb",
        n_latent=4,
        n_latent_u=4,
        decoder_mode="drvi",
    )
    m_zinb.train(max_epochs=2, accelerator="cpu", batch_size=32)
    cf_z = m_zinb.sample_counterfactual_expression(
        ad_tiny, indices=np.arange(6), target_samples=["s0", "s1"], n_draws=2
    )
    assert np.isfinite(cf_z["rna_rate"].values).all()

    # MLP model rejects DRVI-only methods cleanly while still supporting get_latent_dimension_stats
    m_mlp = HDProVI(ad_tiny, sample_key="sample", protein_noise_model="totalvi", n_latent=4, n_latent_u=4)
    m_mlp.train(max_epochs=1, accelerator="cpu", batch_size=32)
    mlp_stats = m_mlp.get_latent_dimension_stats(ad_tiny)
    assert len(mlp_stats) == 4 and mlp_stats["reconstruction_effect"].isna().all()
    with pytest.raises(ValueError, match="decoder_mode='drvi'"):
        m_mlp.get_split_effects(ad_tiny)
    with pytest.raises(ValueError, match="decoder_mode='drvi'"):
        m_mlp.test_split_effects(ad_tiny, group1=["s0", "s1"], group2=["s2", "s3"])


@pytest.mark.skipif(
    MULE_H5AD is None or not MULE_H5AD.exists(),
    reason="Set HDPROVI_MULE_H5AD to run real Mulè PBMC test",
)
def test_drvi_real_mule_pbmc_subset_interpretability_and_split_tests():
    """Real public PBMC arm: verify DRVI decoder + split effects + donor split test end-to-end."""
    assert MULE_H5AD is not None
    full = ad.read_h5ad(MULE_H5AD, backed="r")
    obs = full.obs[["sample", "batch", "sex", "age_group"]].copy()
    for c in obs.columns:
        obs[c] = obs[c].astype(str)
    donors_keep = sorted(s for s in obs["sample"].unique() if s not in ("unstained", "d209"))[:8]
    rng = np.random.default_rng(0)
    idx_list = []
    for s in donors_keep:
        s_idx = np.flatnonzero(obs["sample"].to_numpy() == s)
        idx_list.append(rng.choice(s_idx, size=min(40, s_idx.size), replace=False))
    sel = np.sort(np.concatenate(idx_list))
    sub = full[sel, :200].to_memory()
    full.file.close()
    sub.uns.pop("_scvi_uuid", None)
    prot_key = "protein" if "protein" in sub.obsm else next(iter(sub.obsm.keys()))

    scvi.settings.seed = 0
    HDProVI.setup_anndata(
        sub,
        layer="counts" if "counts" in sub.layers else None,
        protein_expression_obsm_key=prot_key,
        sample_key="sample",
        batch_key="batch",
    )
    model = HDProVI(
        sub,
        sample_key="sample",
        protein_noise_model="totalvi",
        n_latent=6,
        n_latent_u=4,
        n_latent_sample=4,
        decoder_mode="drvi",
        drvi_kwargs={"n_split": 6, "reuse_weights": "everywhere", "n_hidden": 32},
    )
    model.train(max_epochs=6, accelerator="cpu", batch_size=64, n_epochs_kl_warmup=3, enable_progress_bar=False)
    stats = model.get_latent_dimension_stats(sub)
    assert len(stats) == 6 and np.isfinite(stats["reconstruction_effect"]).all()
    eff = model.get_split_effects(sub, method="ood", n_steps=6, n_samples=4, hide_vanished=False, top_n=5)
    assert eff["scores"].shape == (200, 12)
    split_res = model.test_split_effects(sub, group1="old", group2="young", group_key="age_group", hide_vanished=False)
    assert len(split_res) == 6 and np.isfinite(split_res["eb_pvalue"]).all()
