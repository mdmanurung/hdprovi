"""Regression tests for Batch 2 hostile-review fixes across contracts, model, I/O, migration, Arches, and WT decoder."""

from __future__ import annotations

import json
from types import MappingProxyType

import mudata as md
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import torch
from anndata import AnnData
from lightning.pytorch.callbacks import Callback
from scvi import REGISTRY_KEYS, settings

from hdprovi import (
    AmbientProfile,
    AmbientProfileError,
    FeatureMismatchError,
    HDProVI,
    MaskConfigurationError,
    WholeTranscriptomeDecoder,
    check_design,
    estimate_rna_ambient_per_sample,
)
from hdprovi._contracts import authoritative_protein_names, take_matrix_rows
from hdprovi.model._arches import _pad_profile_to_reference, _recompute_sample_log_scales
from hdprovi.model._io_mixin import _native_rna_rate
from hdprovi.model._migration import (
    AMBIENT_FILENAME,
    MASK_FILENAME,
    META_FILENAME,
    read_rna_ambient_sidecar,
    read_v2_sidecars,
    strip_removed_v2_init_params,
)
from hdprovi.model._whole_transcriptome import _zero_skip_nb_nll
from tests.test_rna_v4_upgrades import _make_multibatch_citeseq_with_raw

GENES = [f"G_{i}" for i in range(14)]
PROT = [f"P_{i}" for i in range(10)] + ["IgG1", "IgG2"]
ISO = ["IgG1", "IgG2"]


def _make_adata(
    samples,
    batches,
    *,
    n: int = 18,
    seed: int = 0,
    tag: str = "c",
    genes: list[str] = GENES,
    prot: list[str] | None = PROT,
    sparse_x: bool = False,
    sparse_prot: bool = False,
    with_gene_ids: bool = False,
    **extra_obs,
) -> AnnData:
    rng = np.random.default_rng(seed)
    rows, names = [], []
    for k, (s, b) in enumerate(zip(samples, batches, strict=True)):
        bs = b if isinstance(b, list) else [b]
        for i in range(n):
            row = {"sample": s, "batch": bs[i % len(bs)]}
            for col, vals in extra_obs.items():
                row[col] = vals[k]
            rows.append(row)
            names.append(f"{tag}{k}_{i}")
    obs = pd.DataFrame(rows, index=names)
    x = rng.poisson(3.0, size=(len(obs), len(genes))).astype(np.float32)
    var = pd.DataFrame(index=pd.Index(genes))
    if with_gene_ids:
        var["gene_ids"] = [f"ENSG{i:06d}" for i in range(len(genes))]
    x_mat = sp.csr_matrix(x) if sparse_x else x
    adata = AnnData(X=x_mat.copy(), obs=obs, var=var)
    adata.layers["counts"] = x_mat.copy()
    if prot is not None:
        p = rng.poisson(8.0, size=(len(obs), len(prot))).astype(np.float32) + 1.0
        if sparse_prot:
            adata.obsm["protein"] = sp.csr_matrix(p)
            adata.uns["protein_names"] = list(prot)
        else:
            adata.obsm["protein"] = pd.DataFrame(p, index=names, columns=list(prot))
    return adata


def _make_prot_profile(
    keys=None,
    *,
    index_key: str | None = "sample",
    features: list[str] = PROT,
    seed: int = 0,
    with_droplet_counts: bool = True,
    n_empty: int = 100,
) -> AmbientProfile:
    rng = np.random.default_rng(seed)
    p = len(features)
    if keys is None:
        rates = rng.dirichlet(np.ones(p) * 3.0)
        return AmbientProfile(
            feature_names=list(features),
            profile=rates,
            log1p_mean=rates,
            log1p_sd=rates + 1.0,
            dsb_log_mean=rates,
            dsb_log_sd=rates + 1.0,
            n_cell_free=n_empty,
            droplet_counts=(rates * 1000.0) if with_droplet_counts else None,
        )
    rates = np.stack([rng.dirichlet(np.ones(p) * 3.0) for _ in keys])
    keys_t = tuple(str(k) for k in keys)
    dc = rates * rng.uniform(500.0, 3000.0, size=(len(keys), 1)) if with_droplet_counts else None
    return AmbientProfile(
        feature_names=list(features),
        profile=rates,
        log1p_mean=rates,
        log1p_sd=rates + 1.0,
        dsb_log_mean=rates,
        dsb_log_sd=rates + 1.0,
        n_cell_free=n_empty * len(keys),
        droplet_counts=dc,
        index=keys_t,
        index_key=index_key,
        n_empty_droplets=dict.fromkeys(keys_t, n_empty) if with_droplet_counts else None,
    )


# ---------------------------------------------------------------------------
# P0-6: Early stopping min_epochs & LoudEarlyStopping warmup gate
# ---------------------------------------------------------------------------


def test_p0_6_early_stopping_min_epochs_and_warmup_gate():
    adata = _make_adata(["S0", "S1", "S2", "S3"], ["B0", "B1", "B0", "B1"], n=20, seed=60)
    HDProVI.setup_anndata(
        adata, layer="counts", protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch"
    )
    settings.seed = 0
    model = HDProVI(adata, sample_key="sample", protein_noise_model="totalvi", n_latent=4, n_latent_u=4)
    model.train(
        max_epochs=10,
        n_epochs_kl_warmup=4,
        early_stopping=True,
        early_stopping_patience=1,
        batch_size=32,
        accelerator="cpu",
    )
    assert model.trainer.min_epochs == 5
    assert model.trainer.early_stopping_callback.warmup_epochs == 5
    assert len(model.history["elbo_train"]) >= 5
    assert float(model.history["kl_weight"].iloc[-1, 0]) == pytest.approx(1.0)

    # Capped cleanly when max_epochs < kl_warmup_epochs + 1 (must not fail Lightning validation).
    model2 = HDProVI(adata, sample_key="sample", protein_noise_model="totalvi", n_latent=4, n_latent_u=4)
    model2.train(
        max_epochs=1,
        n_epochs_kl_warmup=3,
        early_stopping=True,
        batch_size=32,
        accelerator="cpu",
    )
    assert model2.trainer.min_epochs == 1


# ---------------------------------------------------------------------------
# P0-8: Frozen reference rows restored on KeyboardInterrupt/exception & save()
# ---------------------------------------------------------------------------


def test_p0_8_interrupted_query_train_restores_frozen_rows_and_ref_u_and_save_restores(tmp_path):
    ref_ad = _make_adata(["S0", "S1", "S2", "S3"], ["B0", "B1", "B0", "B1"], n=16, seed=80, tag="r")
    q_ad = _make_adata(["Q0"], ["B0"], n=16, seed=81, tag="q")
    HDProVI.setup_anndata(
        ref_ad, layer="counts", protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch"
    )
    ref = HDProVI(ref_ad, sample_key="sample", protein_noise_model="totalvi", n_latent=4, n_latent_u=4)
    ref.train(max_epochs=2, n_epochs_kl_warmup=1, batch_size=32, accelerator="cpu", early_stopping=False)

    prep = HDProVI.prepare_query_anndata(q_ad, ref)
    q_model = HDProVI.load_query_data(prep, ref)
    n_ref = q_model._n_ref_samples
    ref_u_before = q_model._ref_u_posterior_loc.copy()
    qu_ref_before = q_model.module.qu.sample_embed.weight.detach()[:n_ref].clone()
    qz_ref_before = q_model.module.qz.embedding.weight.detach()[:n_ref].clone()

    class _DriftAndInterrupt(Callback):
        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            with torch.no_grad():
                q_model.module.qu.sample_embed.weight.data[:n_ref].add_(0.25)
                q_model.module.qz.embedding.weight.data[:n_ref].add_(0.25)
            raise KeyboardInterrupt("simulated ctrl-c")

    with pytest.raises((KeyboardInterrupt, SystemExit)):
        q_model.train(
            max_epochs=2,
            batch_size=16,
            accelerator="cpu",
            early_stopping=False,
            callbacks=[_DriftAndInterrupt()],
        )

    # Frozen reference rows restored bit-identically AND _ref_u_posterior_loc preserved!
    torch.testing.assert_close(
        q_model.module.qu.sample_embed.weight.detach()[:n_ref], qu_ref_before, rtol=0.0, atol=0.0
    )
    torch.testing.assert_close(q_model.module.qz.embedding.weight.detach()[:n_ref], qz_ref_before, rtol=0.0, atol=0.0)
    assert q_model._ref_u_posterior_loc is not None
    np.testing.assert_array_equal(q_model._ref_u_posterior_loc, ref_u_before)

    # Also verify a standard RuntimeError inside training restores frozen rows and preserves _ref_u_posterior_loc
    class _DriftAndRaise(Callback):
        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            with torch.no_grad():
                q_model.module.qu.sample_embed.weight.data[:n_ref].add_(0.35)
                q_model.module.qz.embedding.weight.data[:n_ref].add_(0.35)
            raise RuntimeError("simulated training failure")

    with pytest.raises(RuntimeError, match="simulated training failure"):
        q_model.train(
            max_epochs=2,
            batch_size=16,
            accelerator="cpu",
            early_stopping=False,
            callbacks=[_DriftAndRaise()],
        )
    torch.testing.assert_close(
        q_model.module.qu.sample_embed.weight.detach()[:n_ref], qu_ref_before, rtol=0.0, atol=0.0
    )
    torch.testing.assert_close(q_model.module.qz.embedding.weight.detach()[:n_ref], qz_ref_before, rtol=0.0, atol=0.0)
    assert q_model._ref_u_posterior_loc is not None
    np.testing.assert_array_equal(q_model._ref_u_posterior_loc, ref_u_before)

    # save() also restores drifted frozen reference rows before writing model.pt!
    with torch.no_grad():
        q_model.module.qu.sample_embed.weight.data[:n_ref].add_(0.5)
    save_dir = tmp_path / "q_save"
    q_model.save(save_dir, overwrite=True)
    payload = torch.load(save_dir / "model.pt", map_location="cpu", weights_only=False)
    torch.testing.assert_close(
        payload["model_state_dict"]["qu.sample_embed.weight"][:n_ref], qu_ref_before, rtol=0.0, atol=0.0
    )


# ---------------------------------------------------------------------------
# P0-9: n_empty_droplets canonical coercion & missing-key AmbientProfileError
# ---------------------------------------------------------------------------


def test_p0_9_n_empty_droplets_coercion_and_missing_key_raises():
    prof = _make_prot_profile(["1", "2"], index_key="sample", seed=90, n_empty=500)
    # Coerce float/int key lookup cleanly
    scales = _recompute_sample_log_scales(prof, ["1", "2"], np.array([True, True]))
    expected = np.log(prof.droplet_counts.sum(axis=-1) / 500.0)
    np.testing.assert_allclose(scales, expected, rtol=1e-5)

    # Missing key in n_empty_droplets raises AmbientProfileError instead of defaulting to 1!
    bad_prof = AmbientProfile(
        feature_names=list(PROT),
        profile=prof.profile,
        log1p_mean=prof.log1p_mean,
        log1p_sd=prof.log1p_sd,
        dsb_log_mean=prof.dsb_log_mean,
        dsb_log_sd=prof.dsb_log_sd,
        n_cell_free=500,
        droplet_counts=prof.droplet_counts,
        index=("1", "2"),
        index_key="sample",
        n_empty_droplets={"1": 500},  # "2" missing!
    )
    with pytest.raises(AmbientProfileError, match="n_empty_droplets"):
        _recompute_sample_log_scales(bad_prof, ["1", "2"], np.array([True, True]))

    # Missing key in index raises AmbientProfileError
    with pytest.raises(AmbientProfileError, match="index is missing"):
        _recompute_sample_log_scales(prof, ["1", "999"], np.array([True, True]))


# ---------------------------------------------------------------------------
# P0-10: _reference_record guards None, batch-shaped saved, unscaled droplet_counts=None
# ---------------------------------------------------------------------------


def test_p0_10_reference_record_guards_none_batch_shaped_and_unscaled_droplet_counts(tmp_path):
    ref_ad = _make_adata(["S0", "S1", "S2", "S3"], ["B0", "B1", "B0", "B1"], n=16, seed=100, tag="r")
    ref_ad.obs["lane"] = ref_ad.obs["batch"].astype(str)
    q_ad = _make_adata(["Q0"], ["B0"], n=16, seed=101, tag="q", prot=None)
    HDProVI.setup_anndata(
        ref_ad, layer="counts", protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch"
    )

    # 1) Stacked 2D batch-indexed AmbientProfile reloaded/mapped from disk routes through _rates_by_batch cleanly!
    b_dict = {"B0": _make_prot_profile(None, seed=10), "B1": _make_prot_profile(None, seed=11)}
    ref_b = HDProVI(
        ref_ad,
        sample_key="sample",
        protein_noise_model="ambient_isotype",
        ambient_profile=b_dict,
        isotype_names=ISO,
        n_latent=4,
        n_latent_u=4,
    )
    ref_b.train(max_epochs=1, n_epochs_kl_warmup=1, batch_size=32, accelerator="cpu", early_stopping=False)
    b_dir = tmp_path / "ref_batch_sidecar"
    ref_b.save(b_dir, overwrite=True)
    # Strip dict from model.pt init_params_ so _reference_record reads stacked 2D AmbientProfile(index_key='batch')!
    payload = torch.load(b_dir / "model.pt", map_location="cpu", weights_only=False)
    payload["attr_dict"]["init_params_"]["non_kwargs"]["ambient_profile"] = None
    torch.save(payload, b_dir / "model.pt")
    prep = HDProVI.prepare_query_anndata(q_ad, b_dir)
    q_from_sidecar = HDProVI.load_query_data(prep, b_dir)
    assert q_from_sidecar.module.sample_ambient_rates.shape == (5, len(PROT))
    # Preserves non-zero batch_ambient_log_scale on reference sample rows AND computes query log_scale from droplet_counts!
    expected_ref_ls = ref_b.module.batch_ambient_log_scale.cpu().numpy()[ref_b.sample_modal_batch_]
    np.testing.assert_allclose(
        q_from_sidecar.module.sample_ambient_log_scale.cpu().numpy()[:4], expected_ref_ls, rtol=1e-5, atol=1e-5
    )
    q_cite = _make_adata(["QC0"], ["B0"], n=16, seed=102, tag="qc")
    q_cite_amb = _make_prot_profile(["QC0"], index_key="sample", seed=102, n_empty=100)
    q_cite_m = HDProVI.load_query_data(HDProVI.prepare_query_anndata(q_cite, ref_b), ref_b, ambient_profile=q_cite_amb)
    expected_q_ls = float(np.log(q_cite_amb.droplet_counts.sum() / 100.0))
    np.testing.assert_allclose(
        q_cite_m.module.sample_ambient_log_scale.cpu().numpy()[:4], expected_ref_ls, rtol=1e-5, atol=1e-5
    )
    assert float(q_cite_m.module.sample_ambient_log_scale[4].item()) == pytest.approx(expected_q_ls, rel=1e-5)

    # 2) Missing ambient_profile in both init_params_ and sidecar raises AmbientProfileError (not AttributeError)
    (b_dir / AMBIENT_FILENAME).unlink()
    meta_p = b_dir / META_FILENAME
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    meta["has_ambient_profile"] = False
    meta_p.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(AmbientProfileError, match="no ambient_profile"):
        HDProVI.load_query_data(prep, b_dir)

    # 3) Lane-indexed reference with droplet_counts=None allows unscaled 0.0 even when attr is stripped
    lane_no_dc = _make_prot_profile(["B0", "B1"], index_key="lane", seed=12, with_droplet_counts=False)
    ref_lane = HDProVI(
        ref_ad,
        sample_key="sample",
        protein_noise_model="ambient_isotype",
        ambient_profile=lane_no_dc,
        isotype_names=ISO,
        n_latent=4,
        n_latent_u=4,
    )
    ref_lane.train(max_epochs=1, n_epochs_kl_warmup=1, batch_size=32, accelerator="cpu", early_stopping=False)
    l_dir = tmp_path / "ref_lane_nodc"
    ref_lane.save(l_dir, overwrite=True)
    l_payload = torch.load(l_dir / "model.pt", map_location="cpu", weights_only=False)
    l_payload["attr_dict"].pop("ambient_log_scale_by_sample_", None)
    torch.save(l_payload, l_dir / "model.pt")
    q_lane = HDProVI.load_query_data(HDProVI.prepare_query_anndata(q_ad, l_dir), l_dir)
    torch.testing.assert_close(q_lane.module.sample_ambient_log_scale[:4], torch.zeros(4))


# ---------------------------------------------------------------------------
# P0-11: Query preserves modal_batch, modal_batch_share, n_train_cells, n_obs_per_batch_protein, adversarial
# ---------------------------------------------------------------------------


def test_p0_11_query_preserves_modal_batch_n_obs_bp_override_and_adversarial_load(tmp_path):
    ref_ad = _make_adata(["S0", "S1", "S2", "S3"], ["B0", "B0", "B1", "B1"], n=18, seed=110, tag="r")
    # Zero P_0 in B0 so TOTALVI turns on _use_adversarial_classifier & protein_batch_mask
    ref_ad.obsm["protein"].loc[ref_ad.obs["batch"] == "B0", "P_0"] = 0.0
    HDProVI.setup_anndata(
        ref_ad, layer="counts", protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch"
    )
    with pytest.warns(UserWarning, match="all 0 counts"):
        ref = HDProVI(ref_ad, sample_key="sample", protein_noise_model="totalvi", n_latent=4, n_latent_u=4)
    ref.train(max_epochs=1, n_epochs_kl_warmup=1, batch_size=32, accelerator="cpu", early_stopping=False)
    assert ref._use_adversarial_classifier is True
    assert ref.n_obs_per_batch_protein_ is not None
    assert ref.n_obs_per_sample_ is not None

    ref_dir = tmp_path / "ref_p011"
    ref.save(ref_dir, overwrite=True)
    ref_loaded = HDProVI.load(ref_dir, adata=ref_ad.copy(), accelerator="cpu")
    assert ref_loaded._use_adversarial_classifier is True
    torch.testing.assert_close(ref_loaded.module.n_obs_per_batch_protein, ref.module.n_obs_per_batch_protein)

    # Map RNA-only query onto B0
    q_ad = _make_adata(["Q0"], ["B0"], n=16, seed=111, tag="q", prot=None)
    prep = HDProVI.prepare_query_anndata(q_ad, ref_dir)
    q_model = HDProVI.load_query_data(prep, ref_dir)
    assert q_model.sample_modal_batch_[:4] == ref.sample_modal_batch_
    np.testing.assert_allclose(q_model.sample_modal_batch_share_[:4], ref.sample_modal_batch_share_)
    np.testing.assert_array_equal(q_model.n_train_cells_per_sample_[:4], ref.n_train_cells_per_sample_)
    torch.testing.assert_close(q_model.module.n_obs_per_batch_protein, ref.module.n_obs_per_batch_protein)
    assert "override_missing_proteins" not in q_model.init_params_["kwargs"]["model_kwargs"]
    assert q_model._use_adversarial_classifier is True

    q_model.train(max_epochs=1, batch_size=16, accelerator="cpu", early_stopping=False)
    q_dir = tmp_path / "q_p011"
    q_model.save(q_dir, overwrite=True)
    q_reloaded = HDProVI.load(q_dir, adata=q_model.adata, accelerator="cpu")
    assert q_reloaded._use_adversarial_classifier is True
    # Batch-corrected counts works cleanly with restored modal_batch on reference samples
    bc = q_reloaded.get_batch_corrected_counts(q_reloaded.adata, mode="ratio", n_draws=1, impute_unmeasured=True)
    assert np.isfinite(bc["protein"].to_numpy()).all()


# ---------------------------------------------------------------------------
# P0-12: MuData obs alignment in load_query_data & canonical sample collision checks
# ---------------------------------------------------------------------------


def test_p0_12_mudata_obs_alignment_and_sample_canonicalization():
    ref_ad = _make_adata([1, 2], ["B0", "B1"], n=15, seed=120, tag="r")
    r_mod = AnnData(X=ref_ad.layers["counts"].copy(), obs=ref_ad.obs.copy(), var=ref_ad.var.copy())
    p_mod = AnnData(
        X=ref_ad.obsm["protein"].to_numpy().copy(),
        obs=pd.DataFrame(index=ref_ad.obs_names),
        var=pd.DataFrame(index=pd.Index(PROT)),
    )
    ref_md = md.MuData({"rna": r_mod, "prot": p_mod})
    HDProVI.setup_mudata(
        ref_md,
        sample_key="sample",
        batch_key="batch",
        modalities={"rna_layer": "rna", "protein_layer": "prot", "sample_key": "rna", "batch_key": "rna"},
    )
    ref_m = HDProVI(ref_md, sample_key="sample", protein_noise_model="totalvi", n_latent=4, n_latent_u=4)
    ref_m.train(max_epochs=1, n_epochs_kl_warmup=1, batch_size=32, accelerator="cpu", early_stopping=False)

    # Misaligned MuData modality obs_names rejected in load_query_data
    q_ad = _make_adata([10], ["B0"], n=12, seed=121, tag="q")
    q_md = md.MuData(
        {
            "rna": AnnData(X=q_ad.layers["counts"].copy(), obs=q_ad.obs.copy(), var=q_ad.var.copy()),
            "prot": AnnData(
                X=q_ad.obsm["protein"].to_numpy().copy(),
                obs=pd.DataFrame(index=q_ad.obs_names[::-1]),
                var=pd.DataFrame(index=pd.Index(PROT)),
            ),
        }
    )
    with pytest.raises(ValueError, match="obs_names do not match"):
        HDProVI.load_query_data(q_md, ref_m)

    # Ref-vs-query canonical collision (ref=1 vs query=1.0) rejected
    HDProVI.setup_anndata(
        ref_ad, layer="counts", protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch"
    )
    ref_a = HDProVI(ref_ad, sample_key="sample", protein_noise_model="totalvi", n_latent=4, n_latent_u=4)
    ref_a.train(max_epochs=1, n_epochs_kl_warmup=1, batch_size=32, accelerator="cpu", early_stopping=False)
    q_float_collide = _make_adata([1.0], ["B0"], n=10, seed=122, tag="qf")
    with pytest.raises(ValueError, match="collide"):
        HDProVI.load_query_data(q_float_collide, ref_a)

    # Intra-query canonical collision (10 vs "10" in object column) rejected
    q_intra = _make_adata([10, 11], ["B0", "B0"], n=8, seed=123, tag="qi")
    q_intra.obs["sample"] = pd.Series([10] * 8 + ["10"] * 8, index=q_intra.obs_names, dtype=object)
    with pytest.raises(ValueError, match="collide after canonicalization"):
        HDProVI.prepare_query_anndata(q_intra, ref_a)
    with pytest.raises(ValueError, match="collide after canonicalization"):
        HDProVI.load_query_data(q_intra, ref_a)


# ---------------------------------------------------------------------------
# P0-13: Sidecar ambient restore, sparse 'ambient', stacked batch, sample_indexed_ persistence, Mapping
# ---------------------------------------------------------------------------


def test_p0_13_sidecar_ambient_restore_sparse_ambient_stacked_batch_and_sample_indexed_flag(tmp_path):
    # 1) Sidecar-only ambient_isotype restores ambient_isotype (does NOT silently downgrade to totalvi)
    adata = _make_adata(["S0", "S1", "S2", "S3"], ["B0", "B1", "B0", "B1"], n=16, seed=130)
    HDProVI.setup_anndata(
        adata, layer="counts", protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch"
    )
    prof = _make_prot_profile(["S0", "S1", "S2", "S3"], index_key="sample", seed=130)
    m = HDProVI(
        adata,
        sample_key="sample",
        protein_noise_model="ambient_isotype",
        ambient_profile=prof,
        isotype_names=ISO,
        n_latent=4,
        n_latent_u=4,
    )
    m.train(max_epochs=1, n_epochs_kl_warmup=1, batch_size=32, accelerator="cpu", early_stopping=False)
    sdir = tmp_path / "sidecar_only"
    m.save(sdir, overwrite=True)
    payload = torch.load(sdir / "model.pt", map_location="cpu", weights_only=False)
    payload["attr_dict"]["init_params_"]["non_kwargs"]["ambient_profile"] = None
    torch.save(payload, sdir / "model.pt")
    reloaded = HDProVI.load(sdir, adata=adata.copy(), accelerator="cpu")
    assert reloaded.module.protein_noise_model == "ambient_isotype"
    assert reloaded._ambient_profile is not None

    # 2) Sparse protein matrix (n_proteins=12 > 10) works in protein_noise_model="ambient"
    sp_ad = _make_adata(["S0", "S1"], ["B0", "B1"], n=16, seed=131, sparse_prot=True)
    HDProVI.setup_anndata(
        sp_ad,
        layer="counts",
        protein_expression_obsm_key="protein",
        protein_names_uns_key="protein_names",
        sample_key="sample",
        batch_key="batch",
    )
    m_sp = HDProVI(
        sp_ad,
        sample_key="sample",
        protein_noise_model="ambient",
        ambient_profile=_make_prot_profile(None, seed=131),
        n_latent=4,
        n_latent_u=4,
    )
    m_sp.train(max_epochs=1, n_epochs_kl_warmup=1, batch_size=16, accelerator="cpu", early_stopping=False)
    assert m_sp.is_trained_

    # 3) MappingProxyType per-batch ambient + re-passing stacked 2D batch-indexed AmbientProfile
    ad_well = _make_adata(["S0", "S1", "S2"], [["W0", "W1"], "W0", "W1"], n=16, seed=132)
    ad_well.obs["well"] = ad_well.obs["batch"]
    del ad_well.obs["batch"]
    HDProVI.setup_anndata(
        ad_well, layer="counts", protein_expression_obsm_key="protein", sample_key="sample", batch_key="well"
    )
    b_map = MappingProxyType({"W0": _make_prot_profile(None, seed=1), "W1": _make_prot_profile(None, seed=2)})
    m_map = HDProVI(
        ad_well,
        sample_key="sample",
        protein_noise_model="ambient_isotype",
        ambient_profile=b_map,
        isotype_names=ISO,
        n_latent=4,
        n_latent_u=4,
    )
    stacked_prof = m_map._ambient_profile
    assert stacked_prof.index_key == "batch"
    # Re-passing stacked 2D batch-indexed profile into a fresh model succeeds even when sample spans wells!
    m_repass = HDProVI(
        ad_well,
        sample_key="sample",
        protein_noise_model="ambient_isotype",
        ambient_profile=stacked_prof,
        isotype_names=ISO,
        n_latent=4,
        n_latent_u=4,
    )
    assert m_repass.module.ambient_indexing == "batch"

    # Non-1D AmbientProfile inside per-batch Mapping raises AmbientProfileError
    bad_2d = _make_prot_profile(["W0", "W1"], index_key="well", seed=3)
    with pytest.raises(AmbientProfileError, match="1D pooled"):
        HDProVI(
            ad_well,
            sample_key="sample",
            protein_noise_model="ambient_isotype",
            ambient_profile={"W0": bad_2d, "W1": _make_prot_profile(None, seed=4)},
            isotype_names=ISO,
        )

    # 4) sample_key="donor" with obs["sample"] column + AmbientProfile(index_key="sample") reloads cleanly!
    ad_alias = _make_adata(["L0", "L0", "L1", "L1"], ["B0", "B0", "B1", "B1"], n=15, seed=133)
    ad_alias.obs["donor"] = np.repeat(["D0", "D1", "D2", "D3"], 15)
    HDProVI.setup_anndata(
        ad_alias, layer="counts", protein_expression_obsm_key="protein", sample_key="donor", batch_key="batch"
    )
    lane_as_sample_prof = _make_prot_profile(["L0", "L1"], index_key="sample", seed=133)
    m_alias = HDProVI(
        ad_alias,
        sample_key="donor",
        protein_noise_model="ambient_isotype",
        ambient_profile=lane_as_sample_prof,
        isotype_names=ISO,
        n_latent=4,
        n_latent_u=4,
    )
    assert m_alias.protein_ambient_is_sample_indexed_ is False
    m_alias.train(max_epochs=1, n_epochs_kl_warmup=1, batch_size=32, accelerator="cpu", early_stopping=False)
    alias_dir = tmp_path / "alias_ckpt"
    m_alias.save(alias_dir, overwrite=True)
    reloaded_alias = HDProVI.load(alias_dir, adata=ad_alias.copy(), accelerator="cpu")
    assert reloaded_alias.protein_ambient_is_sample_indexed_ is False
    torch.testing.assert_close(
        reloaded_alias.module.sample_ambient_rates, m_alias.module.sample_ambient_rates, rtol=1e-5, atol=1e-6
    )

    # 5) Mismatched sample_key fails fast before TOTALVI.__init__
    ad_mismatch = _make_adata(["L0", "L1"], ["B0", "B1"], n=15, seed=134)
    ad_mismatch.obs["donor"] = np.repeat(["D0", "D1"], 15)
    HDProVI.setup_anndata(
        ad_mismatch, layer="counts", protein_expression_obsm_key="protein", sample_key="donor", batch_key="batch"
    )
    with pytest.raises(ValueError, match="differs from the sample_key registered"):
        HDProVI(ad_mismatch, sample_key="sample", protein_noise_model="totalvi")


# ---------------------------------------------------------------------------
# P0-14 & WholeTranscriptomeDecoder fixes
# ---------------------------------------------------------------------------


def test_p0_14_and_wt_decoder_fixes(tmp_path):
    bundle = _make_multibatch_citeseq_with_raw(seed=1400, n_cells_per_batch=60)
    adata_hvg = bundle["adata_hvg"].copy()
    adata_wt = bundle["adata_wt"].copy()
    # Add lane column (L0 for S0/S1, L1 for S2/S3) and a continuous covariate to trigger covariate warning
    adata_hvg.obs["lane"] = np.where(adata_hvg.obs["sample"].isin(["S0", "S1"]), "L0", "L1")
    adata_wt.obs["lane"] = adata_hvg.obs["lane"].to_numpy()
    adata_hvg.obs["age"] = np.linspace(20.0, 60.0, adata_hvg.n_obs)

    lane_rna_amb = estimate_rna_ambient_per_sample(
        {"L0": bundle["raw_lanes"]["B0"], "L1": bundle["raw_lanes"]["B1"]},
        index_key="lane",
        min_empty_counts=10,
        min_empty_droplets=30,
    )

    HDProVI.setup_anndata(
        adata_hvg,
        layer="counts",
        protein_expression_obsm_key="protein",
        sample_key="sample",
        batch_key="batch",
        continuous_covariate_keys=["age"],
    )
    model = HDProVI(
        adata_hvg,
        sample_key="sample",
        protein_noise_model="totalvi",
        n_latent=6,
        n_latent_u=4,
        rna_ambient_profile=lane_rna_amb,
    )
    model.train(max_epochs=2, n_epochs_kl_warmup=1, batch_size=64, accelerator="cpu", early_stopping=False)

    # 1) Warns on unmodeled covariates & is deterministic with seed (leaving global torch RNG untouched)
    torch.manual_seed(999)
    expected_rand = torch.rand(4)
    torch.manual_seed(999)
    with pytest.warns(UserWarning, match="continuous_covariate_keys"):
        wt1 = model.fit_whole_transcriptome_decoder(
            adata_wt,
            layer="counts",
            rna_ambient_profile=lane_rna_amb,
            min_cells=5,
            epochs=4,
            batch_size=64,
            seed=42,
            accelerator="cpu",
        )
    torch.testing.assert_close(torch.rand(4), expected_rand)

    torch.manual_seed(12345)  # different global seed must produce bit-identical wt2
    with pytest.warns(UserWarning, match="continuous_covariate_keys"):
        wt2 = model.fit_whole_transcriptome_decoder(
            adata_wt,
            layer="counts",
            rna_ambient_profile=lane_rna_amb,
            min_cells=5,
            epochs=4,
            batch_size=64,
            seed=42,
            accelerator="cpu",
        )
    for k, v in wt1.module.state_dict().items():
        torch.testing.assert_close(v, wt2.module.state_dict()[k], rtol=0.0, atol=0.0, msg=k)

    # 2) Save & load WITHOUT parent_model preserves lane-per-sample sample_to_group (not global mean!)
    wt_dir = tmp_path / "wt_lane"
    wt1.save(wt_dir, overwrite=True)
    wt_no_parent = WholeTranscriptomeDecoder.load(wt_dir, accelerator="cpu")
    assert wt_no_parent.ambient_by_sample is True
    assert wt_no_parent.sample_to_group == {"S0": "L0", "S1": "L0", "S2": "L1", "S3": "L1"}

    z = model.get_latent_representation(adata_hvg, give_mean=True, give_z=True)
    b_codes = np.asarray(model.adata_manager.get_from_registry(REGISTRY_KEYS.BATCH_KEY), dtype=np.int64).ravel()
    s_codes = np.asarray(model.adata_manager.get_from_registry(REGISTRY_KEYS.SAMPLE_KEY), dtype=np.int64).ravel()
    p_orig = wt1.predict(adata_wt, z=z, batch_codes=b_codes, sample_codes=s_codes, layer="counts")
    p_reloaded = wt_no_parent.predict(adata_wt, z=z, batch_codes=b_codes, sample_codes=s_codes, layer="counts")
    np.testing.assert_allclose(
        p_reloaded["ambient_clean"].toarray(), p_orig["ambient_clean"].toarray(), rtol=1e-6, atol=1e-6
    )

    # 3) has_rna_ambient_profile consistency checked in load()
    (wt_dir / "wt_rna_ambient_profile.json").unlink()
    with pytest.raises(FileNotFoundError, match="has_rna_ambient_profile=True"):
        WholeTranscriptomeDecoder.load(wt_dir, accelerator="cpu")

    # 4) n_cells == 0 in predict() returns valid empty matrices cleanly
    empty_wt = adata_wt[:0].copy()
    p_empty = wt1.predict(
        empty_wt,
        z=np.zeros((0, wt1.n_latent), dtype=np.float32),
        batch_codes=np.zeros(0, dtype=np.int64),
        layer="counts",
    )
    assert p_empty["counts_denoised"].shape == (0, wt1.n_genes)

    # 5) Without rna_ambient_profile, sparse counts_denoised/ambient_clean warns & skips decoder forward
    with pytest.warns(UserWarning, match="continuous_covariate_keys"):
        wt_no_amb = model.fit_whole_transcriptome_decoder(
            adata_wt,
            layer="counts",
            rna_ambient_profile=None,
            min_cells=5,
            epochs=2,
            batch_size=64,
            seed=0,
            accelerator="cpu",
        )
    calls = {"n": 0}
    handle = wt_no_amb.module.register_forward_hook(lambda *_args: calls.__setitem__("n", calls["n"] + 1))
    try:
        with pytest.warns(UserWarning, match="without rna_ambient_profile"):
            noop_out = wt_no_amb.predict(adata_wt, model=model, layer="counts", outputs="sparse")
    finally:
        handle.remove()
    assert calls["n"] == 0
    np.testing.assert_array_equal(
        noop_out["counts_denoised"].toarray(),
        adata_wt[:, wt_no_amb.gene_names].layers["counts"].toarray(),
    )

    # 6) _zero_skip_nb_nll avoids float32 cancellation for tiny mu/theta
    x_tiny = torch.zeros((4, 8), dtype=torch.float32)
    x_tiny[0, 0] = 1.0
    mu_tiny = torch.full((4, 8), 1e-4, dtype=torch.float32)
    th_large = torch.full((8,), 100.0, dtype=torch.float32)
    got_nll = _zero_skip_nb_nll(x_tiny, mu_tiny, th_large).numpy()
    # Float64 reference
    mu64, th64, x64 = mu_tiny.double(), th_large.double(), x_tiny.double()
    ref_nll = (
        (
            th64 * torch.log1p(mu64 / th64)
            + x64 * (torch.log(th64 + mu64) - torch.log(mu64))
            + torch.lgamma(x64 + 1.0)
            + torch.lgamma(th64)
            - torch.lgamma(x64 + th64)
        )
        .sum(dim=-1)
        .numpy()
    )
    np.testing.assert_allclose(got_nll, ref_nll, rtol=1e-4, atol=1e-6)

    # 7) _subset_adata_for_model forwards layer when parent registered .X & zero-pads missing protein_key
    ad_x_hvg = bundle["adata_hvg"].copy()
    ad_x_hvg.X = ad_x_hvg.layers["counts"].copy()
    HDProVI.setup_anndata(
        ad_x_hvg, layer=None, protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch"
    )
    m_x = HDProVI(ad_x_hvg, sample_key="sample", protein_noise_model="totalvi", n_latent=4, n_latent_u=4)
    m_x.train(max_epochs=1, n_epochs_kl_warmup=1, batch_size=64, accelerator="cpu", early_stopping=False)
    wt_x = m_x.fit_whole_transcriptome_decoder(
        adata_wt, layer="counts", min_cells=5, epochs=2, batch_size=64, seed=0, accelerator="cpu"
    )
    # New RNA-only cells: X is log1p (invalid raw counts!), raw counts live in layers['raw_counts'], NO obsm['protein']
    new_wt = adata_wt[:12].copy()
    new_wt.obs_names = [f"brand_new_{i}" for i in range(new_wt.n_obs)]
    new_wt.layers["raw_counts"] = new_wt.layers["counts"].copy()
    new_wt.X = np.log1p(new_wt.layers["counts"].toarray())
    del new_wt.obsm["protein"]
    pred_new = wt_x.predict(new_wt, model=m_x, layer="raw_counts", outputs=("posterior",))
    assert pred_new["posterior"].shape == (12, wt_x.n_genes)
    assert np.isfinite(pred_new["posterior"].to_numpy()).all()

    # Non-integer counts rejected in predict()
    bad_wt = adata_wt[:10].copy()
    bad_wt.X = np.log1p(bad_wt.layers["counts"].toarray())
    with pytest.raises(ValueError, match="non-integer-like"):
        wt_x.predict(bad_wt, model=m_x, layer=None, outputs=("posterior",))


# ---------------------------------------------------------------------------
# P1/P2: _contracts.py fixes
# ---------------------------------------------------------------------------


def test_contracts_block_aliasing_sample_cov_authoritative_and_take_rows():
    # Block aliasing: {L0,L1} only in {B0,B1}, {L2,L3} only in {B2,B3}
    obs = pd.DataFrame(
        {
            "sample": [f"S{i}" for i in range(8)],
            "level": ["L0", "L0", "L1", "L1", "L2", "L2", "L3", "L3"],
            "batch": ["B0", "B1", "B0", "B1", "B2", "B3", "B2", "B3"],
        }
    )
    df = check_design(obs, sample_key="sample", covariate_keys=["level", "sample"], batch_key="batch").set_index(
        "covariate"
    )
    assert bool(df.loc["level", "batch_aliased"]) is True
    assert df.loc["sample", "n_levels"] == 8

    # authoritative_protein_names rejects NaN and post-str collisions even when require_strings=False
    ad_nan = AnnData(X=np.zeros((4, 3), dtype=np.float32))
    ad_nan.obsm["p"] = pd.DataFrame(np.zeros((4, 2)), index=ad_nan.obs_names, columns=[np.nan, "B"])
    with pytest.raises(ValueError, match="missing"):
        authoritative_protein_names(
            ad_nan, protein_expression_obsm_key="p", protein_names_uns_key=None, required=False, require_strings=False
        )
    ad_col = AnnData(X=np.zeros((4, 3), dtype=np.float32))
    ad_col.obsm["p"] = pd.DataFrame(np.zeros((4, 2)), index=ad_col.obs_names, columns=[1, "1"])
    with pytest.raises(ValueError, match="string conversion"):
        authoritative_protein_names(
            ad_col, protein_expression_obsm_key="p", protein_names_uns_key=None, required=False, require_strings=False
        )

    # take_matrix_rows supports coo_matrix AND backed-like datasets rejecting duplicate/unsorted indices
    mat = np.arange(15, dtype=np.float32).reshape(5, 3)
    coo = sp.coo_matrix(mat)
    np.testing.assert_array_equal(take_matrix_rows(coo, [3, 1, 3]), mat[[3, 1, 3]])

    class _StrictH5:
        shape = mat.shape
        dtype = mat.dtype

        def __getitem__(self, idx):
            arr = np.asarray(idx)
            if arr.size > 1 and not np.all(np.diff(arr) > 0):
                raise TypeError("Indexing elements must be in increasing order and unique")
            return mat[arr]

    np.testing.assert_array_equal(take_matrix_rows(_StrictH5(), [3, 1, 3]), mat[[3, 1, 3]])


# ---------------------------------------------------------------------------
# P1/P2: _hdprovi.py setup_mudata, rollback, leaked methods, sparse mask
# ---------------------------------------------------------------------------


def test_hdprovi_mudata_setup_rollback_leaked_methods_and_sparse_mask():
    adata = _make_adata(["S0", "S1"], ["B0", "B1"], n=12, seed=150, donor=["D0", "D1"])
    # Failed setup_anndata must not leave _indices on adata.obs
    bad_ad = adata.copy()
    with pytest.raises(KeyError):
        HDProVI.setup_anndata(bad_ad, protein_expression_obsm_key="protein", sample_key="NONEXISTENT")
    assert "_indices" not in bad_ad.obs.columns

    # MuData setup_mudata validates donor_key, rejects duplicate protein var_names, and rolls back _indices on failure
    r_ad = AnnData(X=adata.layers["counts"].copy(), obs=adata.obs.copy(), var=adata.var.copy())
    p_ad = AnnData(
        X=adata.obsm["protein"].to_numpy().copy(),
        obs=pd.DataFrame(index=adata.obs_names),
        var=pd.DataFrame(index=pd.Index(PROT)),
    )
    mdata = md.MuData({"rna": r_ad, "prot": p_ad})
    with pytest.raises(KeyError, match="donor_key"):
        HDProVI.setup_mudata(
            mdata,
            sample_key="sample",
            batch_key="batch",
            donor_key="MISSING_DONOR",
            modalities={"rna_layer": "rna", "protein_layer": "prot", "sample_key": "rna", "batch_key": "rna"},
        )
    assert "_indices" not in mdata.obs.columns

    dup_p = p_ad.copy()
    dup_p.var_names = pd.Index(["DUP"] * len(PROT))
    bad_md = md.MuData({"rna": r_ad.copy(), "prot": dup_p})
    with pytest.raises(ValueError, match="unique"):
        HDProVI.setup_mudata(
            bad_md,
            sample_key="sample",
            batch_key="batch",
            modalities={"rna_layer": "rna", "protein_layer": "prot", "sample_key": "rna", "batch_key": "rna"},
        )

    HDProVI.setup_mudata(
        mdata,
        sample_key="sample",
        batch_key="batch",
        donor_key="donor",
        modalities={"rna_layer": "rna", "protein_layer": "prot", "sample_key": "rna", "batch_key": "rna"},
    )
    model = HDProVI(mdata, sample_key="sample", protein_noise_model="totalvi", n_latent=4, n_latent_u=4)
    assert "donor" in model._get_obs_df().columns

    # Unsupported inherited methods raise NotImplementedError
    with pytest.raises(NotImplementedError):
        model.minify_mudata()
    with pytest.raises(NotImplementedError):
        HDProVI.convert_legacy_save("a", "b")
    with pytest.raises(NotImplementedError):
        model.get_importance_weights()

    # Bare str in measured_proteins_by_sample rejected
    with pytest.raises(MaskConfigurationError, match="not a string"):
        HDProVI(
            mdata,
            sample_key="sample",
            protein_noise_model="totalvi",
            measured_proteins_by_sample={"S0": "P_0", "S1": list(PROT)},
        )


# ---------------------------------------------------------------------------
# P1/P2: _io_mixin.py eval mode, save cleanup, _native_rna_rate, _validate_anndata
# ---------------------------------------------------------------------------


def test_io_mixin_eval_mode_save_cleanup_native_rate_and_validate(tmp_path):
    adata = _make_adata(["S0", "S1"], ["B0", "B1"], n=15, seed=160, panel=["P0", "P1"])
    HDProVI.setup_anndata(
        adata,
        layer="counts",
        protein_expression_obsm_key="protein",
        sample_key="sample",
        batch_key="batch",
        panel_key="panel",
    )
    model = HDProVI(adata, sample_key="sample", protein_noise_model="totalvi", n_latent=4, n_latent_u=4)
    model.train(max_epochs=1, n_epochs_kl_warmup=1, batch_size=32, accelerator="cpu", early_stopping=False)

    # _native_rna_rate leaves no reference cycle in module.__dict__
    assert "generative" not in model.module.__dict__
    with _native_rna_rate(model.module):
        assert "generative" in model.module.__dict__
    assert "generative" not in model.module.__dict__

    # posterior_predictive_sample & get_latent_library_size keep module.training restored
    model.module.train()
    _ = model.posterior_predictive_sample(adata, n_samples=1)
    assert model.module.training is True
    _ = model.get_latent_library_size(adata)
    assert model.module.training is True

    # save(save_anndata=True) removes stale opposite container file
    sdir = tmp_path / "container_cleanup"
    sdir.mkdir()
    stale_mdata = sdir / "mdata.h5mu"
    stale_mdata.write_text("stale", encoding="utf-8")
    model.save(sdir, overwrite=True, save_anndata=True)
    assert (sdir / "adata.h5ad").exists()
    assert not stale_mdata.exists()

    # _validate_anndata does not mutate _indices on failed transfer validation, and resets stale _indices on self.adata
    bad_transfer = adata.copy()
    del bad_transfer.obs["_indices"]
    bad_transfer.obsm["protein"] = np.log1p(bad_transfer.obsm["protein"])
    with pytest.raises(ValueError, match="non-integer-like"):
        model.get_latent_representation(bad_transfer)
    assert "_indices" not in bad_transfer.obs.columns

    model.adata.obs["_indices"] = np.arange(model.adata.n_obs)[::-1]
    _ = model.get_latent_representation()
    np.testing.assert_array_equal(model.adata.obs["_indices"].to_numpy(), np.arange(model.adata.n_obs))


# ---------------------------------------------------------------------------
# P1/P2: _migration.py bool/int trap, versions, sidecar integrity
# ---------------------------------------------------------------------------


def test_migration_sidecar_integrity_bool_int_trap_and_versions(tmp_path):
    # bool/int equality trap caught cleanly
    for bad_kw in (
        {"kl_u_weight": True},
        {"z_u_prior": 1},
        {"init_prior_from_data": 0},
        {"u_prior_label_weight": False},
        {"u_prior_mixture": 1},
    ):
        with pytest.raises(ValueError, match="removed"):
            strip_removed_v2_init_params(dict(bad_kw), loading_checkpoint=True)

    # Valid defaults still strip cleanly
    stripped = strip_removed_v2_init_params(
        {"kl_u_weight": 1.0, "z_u_prior": True, "init_prior_from_data": False, "u_prior_label_weight": 0.0},
        loading_checkpoint=True,
    )
    assert len(stripped) == 4

    # Non-dict JSON rejected
    (tmp_path / META_FILENAME).write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        read_v2_sidecars(tmp_path)

    # Invalid version rejected; 4.1 accepted
    meta_base = {
        "checkpoint_version": "2.banana",
        "protein_names": ["P0", "P1"],
        "gene_names": ["G0", "G1"],
        "sample_names": ["S0"],
        "has_ambient_profile": False,
        "has_rna_ambient_profile": False,
    }
    (tmp_path / META_FILENAME).write_text(json.dumps(meta_base), encoding="utf-8")
    with pytest.raises(ValueError, match="checkpoint_version"):
        read_v2_sidecars(tmp_path)

    meta_v4 = {**meta_base, "checkpoint_version": "4.1"}
    (tmp_path / META_FILENAME).write_text(json.dumps(meta_v4), encoding="utf-8")
    m4, _, _ = read_v2_sidecars(tmp_path)
    assert m4["checkpoint_version"] == "4.1"

    # has_ambient_profile / has_rna_ambient_profile mismatch rejected
    (tmp_path / META_FILENAME).write_text(json.dumps({**meta_v4, "has_ambient_profile": True}), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="has_ambient_profile=True"):
        read_v2_sidecars(tmp_path)

    (tmp_path / META_FILENAME).write_text(json.dumps({**meta_v4, "has_rna_ambient_profile": True}), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="has_rna_ambient_profile=True"):
        read_rna_ambient_sidecar(tmp_path)

    # Corrupted sample_protein_mask.npz (wrong sample_names / shape) rejected
    (tmp_path / META_FILENAME).write_text(json.dumps(meta_v4), encoding="utf-8")
    np.savez_compressed(
        tmp_path / MASK_FILENAME,
        mask=np.ones((1, 2), dtype=bool),
        sample_names=np.array(["WRONG_SAMPLE"]),
        protein_names=np.array(["P0", "P1"]),
    )
    with pytest.raises(FeatureMismatchError, match="sample_names disagree"):
        read_v2_sidecars(tmp_path)


# ---------------------------------------------------------------------------
# P1/P2: _arches.py container mismatch, sparse align, superset profile, partial MuData, warnings
# ---------------------------------------------------------------------------


def test_arches_container_mismatch_sparse_align_superset_partial_mudata_and_warnings():
    ref_ad = _make_adata(
        ["S0", "S1", "S2", "S3"],
        ["B0", "B1", "B0", "B1"],
        n=16,
        seed=170,
        tag="r",
        with_gene_ids=True,
        donor=["D0", "D0", "D1", "D1"],
        age=[25.0, 30.0, 40.0, 45.0],
        sf=[1.0, 1.1, 0.9, 1.2],
        unstained=[False, False, False, True],
    )
    HDProVI.setup_anndata(
        ref_ad, layer="counts", protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch"
    )
    ref_amb = _make_prot_profile(["S0", "S1", "S2", "S3"], index_key="sample", seed=170)
    ref_a = HDProVI(
        ref_ad,
        sample_key="sample",
        protein_noise_model="ambient_isotype",
        ambient_profile=ref_amb,
        isotype_names=ISO,
        n_latent=4,
        n_latent_u=4,
    )
    ref_a.train(max_epochs=1, n_epochs_kl_warmup=1, batch_size=32, accelerator="cpu", early_stopping=False)

    # 1) Sparse query RNA stays sparse, var['gene_ids'] preserved, duplicate gene names rejected
    q_sp = _make_adata(["Q0"], ["B0"], n=12, seed=171, tag="q", sparse_x=True, with_gene_ids=True)
    prep_sp = HDProVI.prepare_query_anndata(q_sp, ref_a)
    assert sp.issparse(prep_sp.X)
    assert sp.issparse(prep_sp.layers["counts"])
    assert list(prep_sp.var["gene_ids"]) == list(ref_ad.var["gene_ids"])

    q_dup = q_sp.copy()
    q_dup.var_names = pd.Index(["DUP"] * q_dup.n_vars)
    with pytest.raises(FeatureMismatchError, match="duplicates"):
        HDProVI.prepare_query_anndata(q_dup, ref_a)

    # 2) Superset query AmbientProfile projects & renormalizes cleanly
    super_feats = [*PROT, "EXTRA_P1", "EXTRA_P2"]
    super_amb = _make_prot_profile(["Q0"], index_key="sample", features=super_feats, seed=172)
    padded = _pad_profile_to_reference(super_amb, PROT, np.ones(len(PROT), dtype=bool))
    assert padded.feature_names == PROT
    np.testing.assert_allclose(padded.profile.sum(axis=-1), 1.0, rtol=1e-6)
    q_super = HDProVI.load_query_data(prep_sp, ref_a, ambient_profile=super_amb)
    assert q_super.module.sample_ambient_rates.shape == (5, len(PROT))

    # 3) Non-AmbientProfile ambient_profile & wrong-width unnamed protein array rejected
    with pytest.raises(TypeError, match="AmbientProfile"):
        HDProVI.load_query_data(prep_sp, ref_a, ambient_profile="not_a_profile")
    bad_width = prep_sp.copy()
    bad_width.obsm["protein"] = np.ones((bad_width.n_obs, 3), dtype=np.float32)
    with pytest.raises(FeatureMismatchError, match="protein columns"):
        HDProVI.load_query_data(bad_width, ref_a, ambient_profile=super_amb)

    # 4) Unused ambient_profile on RNA-only query emits UserWarning
    q_rna_only = _make_adata(["Q1"], ["B0"], n=12, seed=173, tag="qr", prot=None)
    with pytest.warns(UserWarning, match="Ignoring ambient_profile"):
        HDProVI.load_query_data(HDProVI.prepare_query_anndata(q_rna_only, ref_a), ref_a, ambient_profile=super_amb)

    # 5) Container mismatch (MuData vs AnnData) rejected cleanly
    r_ad = AnnData(X=ref_ad.layers["counts"].copy(), obs=ref_ad.obs.copy(), var=ref_ad.var.copy())
    p_ad = AnnData(
        X=ref_ad.obsm["protein"].to_numpy().copy(),
        obs=pd.DataFrame(index=ref_ad.obs_names),
        var=pd.DataFrame(index=pd.Index(PROT)),
    )
    ref_md = md.MuData({"rna": r_ad, "prot": p_ad})
    HDProVI.setup_mudata(
        ref_md,
        sample_key="sample",
        batch_key="batch",
        donor_key="donor",
        size_factor_key="sf",
        continuous_covariate_keys=["age"],
        unstained_key="unstained",
        modalities={
            "rna_layer": "rna",
            "protein_layer": "prot",
            "sample_key": "rna",
            "batch_key": "rna",
            "donor_key": "rna",
            "size_factor_key": "rna",
            "continuous_covariate_keys": "rna",
            "unstained_key": "rna",
        },
    )
    ref_m = HDProVI(ref_md, sample_key="sample", protein_noise_model="totalvi", n_latent=4, n_latent_u=4)
    ref_m.train(max_epochs=1, n_epochs_kl_warmup=1, batch_size=32, accelerator="cpu", early_stopping=False)

    with pytest.raises(TypeError, match="MuData"):
        HDProVI.prepare_query_anndata(q_sp, ref_m)
    with pytest.raises(TypeError, match="AnnData"):
        HDProVI.prepare_query_mudata(ref_md, ref_a)
    with pytest.raises(TypeError, match="MuData"):
        HDProVI.load_query_data(prep_sp, ref_m)

    # 6) Partial-CITE query MuData (prot has subset of cells) + top-level obs batch_query/aux columns preserved!
    q_full = _make_adata(
        ["QM0", "QM1"],
        ["QB_UNSEEN", "QB_UNSEEN"],
        n=10,
        seed=174,
        tag="qm",
        with_gene_ids=True,
        donor=["DQ0", "DQ1"],
        age=[28.0, 35.0],
        sf=[1.0, 1.0],
        unstained=[False, False],
    )
    # Put metadata ONLY on top-level mdata.obs (not in rna.obs), and keep only QM0 cells in prot!
    q_rna_m = AnnData(X=q_full.layers["counts"].copy(), obs=pd.DataFrame(index=q_full.obs_names), var=q_full.var.copy())
    q_prot_sub = AnnData(
        X=q_full.obsm["protein"].iloc[:10].to_numpy().copy(),
        obs=pd.DataFrame(index=q_full.obs_names[:10]),
        var=pd.DataFrame(index=pd.Index(PROT)),
    )
    q_partial_md = md.MuData({"rna": q_rna_m, "prot": q_prot_sub})
    for col in ("sample", "batch", "donor", "age", "sf", "unstained"):
        q_partial_md.obs[col] = q_full.obs[col].reindex(q_partial_md.obs_names)

    with pytest.warns(UserWarning, match="batch the reference does not have"):
        prep_md = HDProVI.prepare_query_mudata(q_partial_md, ref_m)
    assert prep_md.mod["prot"].n_obs == 20
    assert float(prep_md.mod["prot"].X[10:].sum()) == 0.0
    assert "batch_query" in prep_md.mod["rna"].obs.columns
    assert set(prep_md.mod["rna"].obs["batch_query"].astype(str)) == {"QB_UNSEEN"}
    for col in ("donor", "age", "sf", "unstained"):
        assert col in prep_md.mod["rna"].obs.columns
    q_md_model = HDProVI.load_query_data(prep_md, ref_m)
    # QM0 measured, QM1 RNA-only
    mask_q = q_md_model.module.sample_protein_mask.cpu().numpy()
    assert mask_q[4].all() and not mask_q[5].any()
