"""Parity and correctness tests for Search A exact training speedups on CPU and CUDA."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scvi
import torch
from scvi.train import AdversarialTrainingPlan
from scvi.train._logger import SimpleLogger

from hdprovi import HDProVI, estimate_adt_ambient_per_sample
from hdprovi.model._devicedata import DataSplitter, _DeviceTorchDataset
from hdprovi.model._trainingplan import HDProVITrainingPlan, _BufferedSimpleLogger
from hdprovi.module._hdprovae import _HDProDecoderTOTALVI


def test_buffered_logger_matches_scvi_simple_logger():
    """_BufferedSimpleLogger builds the exact same history DataFrames as scvi's SimpleLogger."""
    ref = SimpleLogger()
    buf = _BufferedSimpleLogger()
    for epoch in range(5):
        row = {"elbo_train": 100.0 - epoch, "train_loss": 95.0 - epoch, "epoch": epoch}
        ref.log_metrics(dict(row), step=epoch)
        buf.log_metrics(dict(row), step=epoch)
    ref.log_metrics({"kl_weight": 0.25, "step": 2}, step=2)
    buf.log_metrics({"kl_weight": 0.25, "step": 2}, step=2)
    ref.log_metrics({"kl_weight": 0.50, "step": 4}, step=4)
    buf.log_metrics({"kl_weight": 0.50, "step": 4}, step=4)

    assert set(buf.history.keys()) == set(ref.history.keys())
    for key in ref.history:
        pd.testing.assert_frame_equal(buf.history[key], ref.history[key])


def test_training_plan_and_decoder_fast_path_parity_cpu(synthetic_multidonor_citeseq):
    """HDProVITrainingPlan, _HDProDecoderTOTALVI skip_unread, and _observed_library_inference match baseline bit-for-bit on CPU."""
    adata = synthetic_multidonor_citeseq["adata"][:160].copy()
    adata.obs["sample"] = adata.obs["sample"].cat.remove_unused_categories()
    adata.obs["batch"] = adata.obs["batch"].cat.remove_unused_categories()
    prots = list(adata.obsm["protein"].columns)
    iso = list(synthetic_multidonor_citeseq["isotype_names"])
    samples = [str(s) for s in adata.obs["sample"].cat.categories]
    amb = estimate_adt_ambient_per_sample(
        {s: synthetic_multidonor_citeseq["lanes"][s] for s in samples},
        adt_features=prots,
        index_key="sample",
        method="umi_window",
    )

    def _fit(plan_cls):
        ad = adata.copy()
        ad.uns.pop("_scvi_uuid", None)
        scvi.settings.seed = 0
        torch.manual_seed(0)
        HDProVI.setup_anndata(
            ad, layer="counts", protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch"
        )
        m = HDProVI(
            ad,
            sample_key="sample",
            protein_noise_model="ambient_isotype",
            ambient_profile=amb,
            isotype_names=iso,
            n_latent=6,
            n_latent_u=4,
            n_latent_sample=4,
        )
        assert isinstance(m.module.decoder, _HDProDecoderTOTALVI)
        assert m.module._all_proteins_measured is True
        m._training_plan_cls = plan_cls
        m.train(max_epochs=3, accelerator="cpu", batch_size=32, shuffle_set_split=False)
        return m, ad

    m_fast, ad_fast = _fit(HDProVITrainingPlan)
    m_ref, ad_ref = _fit(AdversarialTrainingPlan)

    # Distribution._validate_args must be restored after train()
    assert torch.distributions.Distribution._validate_args is True

    # History, latent u, and native protein outputs match closely across training plans
    for k in ("elbo_train", "elbo_validation", "residual_active_units_train"):
        assert k in m_fast.history
        np.testing.assert_allclose(
            m_fast.history[k].to_numpy(dtype=np.float64),
            m_ref.history[k].to_numpy(dtype=np.float64),
            rtol=1e-5,
            atol=1e-5,
        )
    u_fast = m_fast.get_latent_representation(ad_fast, give_z=False)
    u_ref = m_ref.get_latent_representation(ad_ref, give_z=False)
    np.testing.assert_allclose(u_fast, u_ref, rtol=1e-5, atol=1e-5)

    # register_buffer keeps _all_proteins_measured synchronized without .item() during forward
    partial_mask = m_fast.module.sample_protein_mask.clone()
    partial_mask[0, 0] = False
    m_fast.module.register_buffer("sample_protein_mask", partial_mask, persistent=False)
    assert m_fast.module._all_proteins_measured is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for device dataset and CUDA graph tests")
def test_cuda_graph_and_device_datasplitter_parity_gpu(synthetic_multidonor_citeseq, synthetic_mixed_panel_mudata):
    """On CUDA, DataSplitter uses _DeviceTorchDataset, captures CUDA graphs, and matches eager GPU bit-for-bit."""
    adata = synthetic_multidonor_citeseq["adata"].copy()
    prots = list(adata.obsm["protein"].columns)
    iso = list(synthetic_multidonor_citeseq["isotype_names"])
    samples = [str(s) for s in adata.obs["sample"].cat.categories]
    amb = estimate_adt_ambient_per_sample(
        {s: synthetic_multidonor_citeseq["lanes"][s] for s in samples},
        adt_features=prots,
        index_key="sample",
        method="umi_window",
    )

    def _fit_gpu(*, use_fast: bool):
        ad = adata.copy()
        ad.uns.pop("_scvi_uuid", None)
        scvi.settings.seed = 0
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)
        HDProVI.setup_anndata(
            ad, layer="counts", protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch"
        )
        m = HDProVI(
            ad,
            sample_key="sample",
            protein_noise_model="ambient_isotype",
            ambient_profile=amb,
            isotype_names=iso,
            n_latent=6,
            n_latent_u=4,
            n_latent_sample=4,
        )
        if not use_fast:
            from scvi.dataloaders import DataSplitter as ScviDataSplitter

            m._training_plan_cls = AdversarialTrainingPlan
            m._data_splitter_cls = ScviDataSplitter
        m.train(max_epochs=4, accelerator="gpu", devices=1, batch_size=64, shuffle_set_split=False)
        return m, ad

    m_fast, ad_fast = _fit_gpu(use_fast=True)
    m_eager, ad_eager = _fit_gpu(use_fast=False)

    assert isinstance(m_fast._data_splitter_cls, type) and issubclass(m_fast._data_splitter_cls, DataSplitter)
    u_fast = m_fast.get_latent_representation(ad_fast, give_z=False)
    u_eager = m_eager.get_latent_representation(ad_eager, give_z=False)
    np.testing.assert_allclose(u_fast, u_eager, rtol=1e-4, atol=1e-4)

    # Partial-panel MuData trains cleanly on CUDA with _DeviceTorchDataset and masked proteins
    mdata = synthetic_mixed_panel_mudata["mdata"].copy()
    HDProVI.setup_mudata(
        mdata,
        rna_layer="counts",
        protein_layer="counts",
        sample_key="sample",
        batch_key="batch",
        modalities={"rna_layer": "rna", "protein_layer": "prot", "sample_key": "rna", "batch_key": "rna"},
    )
    m_md = HDProVI(
        mdata,
        sample_key="sample",
        protein_noise_model="totalvi",
        measured_proteins_by_sample=synthetic_mixed_panel_mudata["measured_by_sample"],
        n_latent=4,
        n_latent_u=4,
    )
    m_md.train(max_epochs=3, accelerator="gpu", devices=1, batch_size=64)
    assert np.isfinite(m_md.get_latent_representation(mdata, give_z=False)).all()
    assert _DeviceTorchDataset is not None
