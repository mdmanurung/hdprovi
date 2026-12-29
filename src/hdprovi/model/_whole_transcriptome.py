"""Post-fit whole-transcriptome Negative Binomial (+ ambient) decoder on frozen HDProVI latents.

Allows users to train :class:`~hdprovi.HDProVI` on the optimal 4k HVG subset (preserving
peak latent mixing, cell-type purity, ADT quality, and low VRAM) and then denoise all
expressed genes (~15k–22k+) with a lightweight frozen-``z`` decoder in ~5–15 seconds.
"""

from __future__ import annotations

import json
import time
import warnings
import weakref
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from scvi import REGISTRY_KEYS
from scvi.distributions import NegativeBinomial
from torch import nn

from hdprovi._contracts import validate_count_matrix
from hdprovi._exceptions import FeatureMismatchError
from hdprovi.preprocessing._ambient import _coerce_row_key
from hdprovi.preprocessing._rna_ambient import RnaAmbientProfile

if TYPE_CHECKING:
    from typing import Literal

    from anndata import AnnData
    from mudata import MuData

    from ._hdprovi import HDProVI

MAX_RHO = 0.90
DEFAULT_BC_RATIO_CLIP = (0.1, 10.0)
_LARGE_DENSE_ELEMS = 200_000_000  # warn above ~800 MB float32 per dense matrix
_SPARSE_WT_OUTPUTS = frozenset({"counts_denoised", "ambient_clean", "bc_ratio"})
_DENSE_WT_OUTPUTS = frozenset({"posterior", "posterior_total", "scale", "bc_decoder"})
_ALL_WT_OUTPUTS = _SPARSE_WT_OUTPUTS | _DENSE_WT_OUTPUTS


class _FrozenZDecoderModule(nn.Module):
    """Lightweight 2-layer NB (+ ambient) decoder mapping frozen ``(z, batch)`` to all genes."""

    def __init__(
        self,
        n_latent: int,
        n_batch: int,
        n_genes: int,
        n_hidden: int = 256,
        eb_theta_prior_sd: float | None = 1.0,
    ) -> None:
        super().__init__()
        self.n_latent = int(n_latent)
        self.n_batch = max(int(n_batch), 1)
        self.n_genes = int(n_genes)
        self.n_hidden = int(n_hidden)
        self.eb_theta_prior_sd = None if eb_theta_prior_sd is None else float(eb_theta_prior_sd)
        in_dim = self.n_latent + self.n_batch
        self.net = nn.Sequential(
            nn.Linear(in_dim, self.n_hidden),
            nn.LayerNorm(self.n_hidden),
            nn.GELU(),
            nn.Linear(self.n_hidden, self.n_hidden),
            nn.LayerNorm(self.n_hidden),
            nn.GELU(),
            nn.Linear(self.n_hidden, self.n_genes),
        )
        self.px_r = nn.Parameter(torch.zeros(self.n_genes, dtype=torch.float32))

    def forward(self, z: torch.Tensor, batch_codes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b_oh = nn.functional.one_hot(batch_codes.long(), num_classes=self.n_batch).to(z.dtype)
        logits = self.net(torch.cat([z, b_oh], dim=-1))
        scale = torch.softmax(logits, dim=-1)
        theta = torch.exp(self.px_r.clamp(-6.0, 6.0))
        return scale, theta


def _extract_rna_adata(adata_full: AnnData | MuData, rna_modality: str) -> AnnData:
    if hasattr(adata_full, "mod"):
        if rna_modality not in adata_full.mod:
            raise KeyError(f"Modality {rna_modality!r} is absent from mdata.mod ({list(adata_full.mod)}).")
        return adata_full.mod[rna_modality]
    return adata_full


def _resolve_device(accelerator: str, device: str | int) -> torch.device:
    if accelerator == "cpu":
        return torch.device("cpu")
    if accelerator in {"gpu", "cuda"}:
        if not torch.cuda.is_available():
            raise RuntimeError("accelerator='gpu' requested but CUDA is not available.")
        idx = 0 if device == "auto" else int(device)
        return torch.device(f"cuda:{idx}")
    if accelerator == "auto":
        if torch.cuda.is_available():
            idx = 0 if device == "auto" else int(device)
            return torch.device(f"cuda:{idx}")
        return torch.device("cpu")
    raise ValueError(f"accelerator must be 'auto', 'cpu', or 'gpu'; got {accelerator!r}.")


def _to_csr_f32(mat: Any) -> sp.csr_matrix:
    if sp.issparse(mat):
        return mat.tocsr().astype(np.float32, copy=False)
    if isinstance(mat, pd.DataFrame):
        return sp.csr_matrix(mat.to_numpy(dtype=np.float32, copy=False))
    return sp.csr_matrix(np.asarray(mat, dtype=np.float32))


class WholeTranscriptomeDecoder:
    """Post-fit whole-transcriptome RNA decoder trained on frozen :class:`~hdprovi.HDProVI` latents.

    Fit via :meth:`~hdprovi.HDProVI.fit_whole_transcriptome_decoder` after training an
    HVG-subset :class:`~hdprovi.HDProVI` model. Trains a compact 2-layer Negative Binomial
    (+ optional ambient mixture) decoder over all expressed genes in sparse minibatches
    without modifying the parent model's latent space ``u``/``z`` or protein parameters.

    Parameters
    ----------
    module
        Trained internal PyTorch decoder module.
    gene_names
        Ordered gene names covered by the decoder.
    batch_categories
        Ordered batch category labels inherited from the parent :class:`~hdprovi.HDProVI` model.
    gene_ids
        Optional stable gene IDs (e.g., Ensembl IDs) aligned with ``gene_names``.
    rna_ambient_profile
        Optional :class:`~hdprovi.RnaAmbientProfile` projected onto ``gene_names``.
    ambient_by_sample
        Whether ``rna_ambient_profile`` rows are indexed by sample rather than batch.
    sample_categories
        Ordered sample category labels inherited from the parent model (used when
        ``ambient_by_sample=True``).
    model_gene_names
        Ordered HVG gene names of the parent :class:`~hdprovi.HDProVI` model (used to scale
        ambient burden from the HVG model to the full transcriptome).
    training_summary
        Summary metrics from training (wall time, peak VRAM, final NLL, cell/gene counts).
    parent_model
        Optional weak reference to the parent :class:`~hdprovi.HDProVI` model so
        :meth:`predict` can be called without re-passing ``model``.
    """

    def __init__(
        self,
        module: nn.Module,
        gene_names: list[str],
        batch_categories: list[str],
        *,
        gene_ids: list[str] | None = None,
        rna_ambient_profile: RnaAmbientProfile | None = None,
        ambient_by_sample: bool = False,
        sample_categories: list[str] | None = None,
        model_gene_names: list[str] | None = None,
        training_summary: dict[str, float | int] | None = None,
        parent_model: HDProVI | None = None,
    ) -> None:
        self.module = module
        self.gene_names = [str(g) for g in gene_names]
        self.gene_ids = None if gene_ids is None else [str(g) for g in gene_ids]
        self.batch_categories = [str(b) for b in batch_categories]
        self.rna_ambient_profile = rna_ambient_profile
        self.ambient_by_sample = bool(ambient_by_sample)
        self.sample_categories = None if sample_categories is None else [str(s) for s in sample_categories]
        self.model_gene_names = None if model_gene_names is None else [str(g) for g in model_gene_names]
        self.training_summary_: dict[str, float | int] = dict(training_summary or {})
        self._parent_ref: weakref.ReferenceType[HDProVI] | None = (
            weakref.ref(parent_model) if parent_model is not None else None
        )

    @property
    def n_genes(self) -> int:
        """Number of expressed genes modeled by this decoder."""
        return len(self.gene_names)

    @property
    def n_latent(self) -> int:
        """Latent dimensionality ``z`` expected by this decoder."""
        return self.module.n_latent

    @property
    def n_batch(self) -> int:
        """Number of batch categories modeled by this decoder."""
        return self.module.n_batch

    @property
    def device(self) -> torch.device:
        """Device holding the decoder parameters."""
        return next(self.module.parameters()).device

    @property
    def theta(self) -> pd.Series:
        """Fitted cell-level Negative Binomial inverse dispersion ``theta`` per gene."""
        vals = torch.exp(self.module.px_r.detach().clamp(-6.0, 6.0)).cpu().numpy()
        return pd.Series(vals, index=pd.Index(self.gene_names, name="gene"), name="theta_cell")

    @staticmethod
    def _resolve_ambient_arrays(
        profile: RnaAmbientProfile,
        *,
        batch_categories: list[str],
        sample_categories: list[str],
        obs_df: pd.DataFrame | None = None,
        sample_key: str | None = None,
        batch_key: str | None = None,
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        """Resolve ``(ambient_rows, log_total_rows, by_sample)`` for the decoder."""
        if profile.is_pooled:
            return (
                np.repeat(profile.profile[None, :], len(batch_categories), axis=0).astype(np.float32),
                np.repeat(profile.log_ambient_total, len(batch_categories)).astype(np.float32),
                False,
            )
        if profile.index_key in {"batch", batch_key}:
            rates, log_tot = profile.align_to_groups(batch_categories)
            return rates.astype(np.float32), log_tot.astype(np.float32), False
        if profile.index_key in {"sample", sample_key}:
            rates, log_tot = profile.align_to_groups(sample_categories)
            return rates.astype(np.float32), log_tot.astype(np.float32), True
        if obs_df is not None and sample_key is not None and profile.index_key in obs_df.columns:
            tmp = obs_df[[sample_key, profile.index_key]].drop_duplicates(subset=[sample_key])
            gmap = {_coerce_row_key(r[sample_key]): _coerce_row_key(r[profile.index_key]) for _, r in tmp.iterrows()}
            rates, log_tot = profile.align_to_groups(sample_categories, group_map=gmap)
            return rates.astype(np.float32), log_tot.astype(np.float32), True
        rates, log_tot = profile.align_to_groups(batch_categories)
        return rates.astype(np.float32), log_tot.astype(np.float32), False

    @staticmethod
    def _estimate_rho_full(
        model: HDProVI,
        adata_model: AnnData | MuData,
        lib_full: np.ndarray,
        group_codes: np.ndarray,
        amb_rates: np.ndarray,
        amb_log_tot: np.ndarray,
        gene_names_full: list[str],
        *,
        batch_size: int = 256,
    ) -> np.ndarray:
        """Estimate per-cell whole-transcriptome ambient fraction ``rho_full``."""
        if getattr(model.module, "rna_ambient", False):
            # Extract per-cell c_eff from the HVG model and divide by the soup mass fraction
            # carried by the HVG model inside the whole-transcriptome gene axis.
            rna_mod_ad = model.adata
            if hasattr(rna_mod_ad, "mod"):
                rna_mod_name = model.adata_manager.registry["setup_args"]["modalities"]["rna_layer"]
                rna_mod_ad = rna_mod_ad.mod[rna_mod_name]
            hvg_names = [str(g) for g in rna_mod_ad.var_names]
            full_idx = pd.Index(gene_names_full).get_indexer(hvg_names)
            valid = full_idx >= 0
            if valid.any():
                mass_hvg_in_full = amb_rates[:, full_idx[valid]].sum(axis=1)
                mass_hvg_in_full = np.maximum(mass_hvg_in_full, 1e-6)
                # Compute per-cell c_eff from model in one eval pass
                c_parts: list[np.ndarray] = []
                mod = model.module
                was_training = mod.training
                mod.eval()
                try:
                    with torch.inference_mode():
                        for tensors in model._make_data_loader(adata=adata_model, batch_size=batch_size):
                            tensors = {
                                k: v.to(model.device) if isinstance(v, torch.Tensor) else v for k, v in tensors.items()
                            }
                            inf = mod.inference(**mod._get_inference_input(tensors), n_samples=1)
                            px_ = mod.generative(**mod._get_generative_input(tensors, inf))["px_"]
                            c_parts.append(px_["c_eff"].reshape(-1).cpu().numpy())
                finally:
                    mod.train(was_training)
                c_hvg = np.concatenate(c_parts, axis=0)
                c_full = c_hvg / mass_hvg_in_full[group_codes]
                return np.clip(c_full / np.maximum(lib_full, 1.0), 0.0, MAX_RHO).astype(np.float32)

        c_prior = np.exp(amb_log_tot)[group_codes]
        return np.clip(c_prior / np.maximum(lib_full, 1.0), 0.0, MAX_RHO).astype(np.float32)

    @classmethod
    def fit_from_model(
        cls,
        model: HDProVI,
        adata_full: AnnData | MuData,
        *,
        layer: str | None = None,
        rna_modality: str = "rna",
        rna_ambient_profile: RnaAmbientProfile | None = None,
        min_cells: int = 10,
        epochs: int = 80,
        batch_size: int = 512,
        lr: float = 5e-3,
        n_hidden: int = 256,
        eb_theta_prior_sd: float | None = 1.0,
        seed: int = 0,
        accelerator: str = "auto",
        device: str | int = "auto",
    ) -> WholeTranscriptomeDecoder:
        """Fit a :class:`WholeTranscriptomeDecoder` on frozen ``z`` from a trained :class:`~hdprovi.HDProVI`."""
        model._check_if_trained(warn=False)
        if isinstance(min_cells, bool) or int(min_cells) < 0:
            raise ValueError(f"min_cells must be an integer >= 0; got {min_cells!r}.")
        if isinstance(epochs, bool) or int(epochs) < 1:
            raise ValueError(f"epochs must be an integer >= 1; got {epochs!r}.")
        if isinstance(batch_size, bool) or int(batch_size) < 1:
            raise ValueError(f"batch_size must be an integer >= 1; got {batch_size!r}.")
        if isinstance(lr, bool) or not np.isfinite(lr) or float(lr) <= 0.0:
            raise ValueError(f"lr must be finite and > 0; got {lr!r}.")
        if isinstance(n_hidden, bool) or int(n_hidden) < 4:
            raise ValueError(f"n_hidden must be an integer >= 4; got {n_hidden!r}.")
        if eb_theta_prior_sd is not None and (
            isinstance(eb_theta_prior_sd, bool) or not np.isfinite(eb_theta_prior_sd) or float(eb_theta_prior_sd) <= 0.0
        ):
            raise ValueError(f"eb_theta_prior_sd must be None or finite and > 0; got {eb_theta_prior_sd!r}.")

        rna_ad = _extract_rna_adata(adata_full, rna_modality)
        if rna_ad.n_obs == 0 or rna_ad.n_vars == 0:
            raise ValueError("adata_full must contain at least one cell and one gene.")

        # Align cell rows to model.adata.obs_names without mutating caller adata_full.
        model_obs_names = pd.Index(model.adata.obs_names.astype(str))
        full_obs_names = pd.Index(rna_ad.obs_names.astype(str))
        if not full_obs_names.is_unique:
            raise ValueError("adata_full.obs_names must be unique.")
        row_pos = full_obs_names.get_indexer(model_obs_names)
        if (row_pos < 0).any():
            n_miss = int((row_pos < 0).sum())
            raise ValueError(
                f"adata_full is missing {n_miss} cell(s) present in model.adata.obs_names; "
                "pass a full-transcriptome object covering every training cell."
            )

        raw_mat = rna_ad.X if layer is None else rna_ad.layers[layer]
        validate_count_matrix(raw_mat, name="adata_full RNA")
        x_csr = _to_csr_f32(raw_mat)
        if not np.array_equal(row_pos, np.arange(rna_ad.n_obs)):
            x_csr = x_csr[row_pos].tocsr()

        all_genes = [str(g) for g in rna_ad.var_names]
        if len(set(all_genes)) != len(all_genes):
            raise ValueError("adata_full.var_names must be unique; call var_names_make_unique() first.")
        all_ids: list[str] | None = None
        if "gene_ids" in rna_ad.var.columns:
            cand_ids = [str(g) for g in rna_ad.var["gene_ids"]]
            if len(set(cand_ids)) == len(cand_ids):
                all_ids = cand_ids

        if int(min_cells) > 0:
            n_det = np.asarray((x_csr > 0).sum(axis=0)).ravel()
            keep_g = np.flatnonzero(n_det >= int(min_cells))
            if keep_g.size == 0:
                raise ValueError(f"No genes in adata_full are detected in at least min_cells={min_cells} cells.")
            x_csr = x_csr[:, keep_g].tocsr()
            kept_genes = [all_genes[int(i)] for i in keep_g]
            kept_ids = None if all_ids is None else [all_ids[int(i)] for i in keep_g]
        else:
            kept_genes = all_genes
            kept_ids = all_ids

        z = model.get_latent_representation(model.adata, give_mean=True, give_z=True)
        batch_codes = np.asarray(model.adata_manager.get_from_registry(REGISTRY_KEYS.BATCH_KEY), dtype=np.int64).ravel()
        sample_codes = np.asarray(
            model.adata_manager.get_from_registry(REGISTRY_KEYS.SAMPLE_KEY), dtype=np.int64
        ).ravel()
        batch_cats = [
            _coerce_row_key(b)
            for b in model.adata_manager.get_state_registry(REGISTRY_KEYS.BATCH_KEY).categorical_mapping
        ]
        sample_cats = [
            _coerce_row_key(s)
            for s in model.adata_manager.get_state_registry(REGISTRY_KEYS.SAMPLE_KEY).categorical_mapping
        ]
        registered_batch_key = model.adata_manager.registry.get("setup_args", {}).get("batch_key")
        n_batch = max(len(batch_cats), 1)
        n_cells, n_genes = x_csr.shape
        lib_full = np.maximum(np.asarray(x_csr.sum(axis=1)).ravel().astype(np.float32), 1.0)

        aligned_amb: RnaAmbientProfile | None = None
        amb_rates: np.ndarray | None = None
        amb_by_sample = False
        rho_full: np.ndarray | None = None
        if rna_ambient_profile is not None:
            if not isinstance(rna_ambient_profile, RnaAmbientProfile):
                raise TypeError(
                    f"rna_ambient_profile must be an RnaAmbientProfile or None; got {type(rna_ambient_profile)}."
                )
            aligned_amb = rna_ambient_profile.project_to_genes(kept_genes, gene_ids=kept_ids)
            amb_rates, amb_log_tot, amb_by_sample = cls._resolve_ambient_arrays(
                aligned_amb,
                batch_categories=batch_cats,
                sample_categories=sample_cats,
                obs_df=model._get_obs_df(model.adata),
                sample_key=model.sample_key,
                batch_key=registered_batch_key,
            )
            group_codes = sample_codes if amb_by_sample else batch_codes
            rho_full = cls._estimate_rho_full(
                model,
                model.adata,
                lib_full,
                group_codes,
                amb_rates,
                amb_log_tot,
                kept_genes,
            )

        dev = _resolve_device(accelerator, device)
        dec = _FrozenZDecoderModule(
            n_latent=z.shape[1],
            n_batch=n_batch,
            n_genes=n_genes,
            n_hidden=int(n_hidden),
            eb_theta_prior_sd=eb_theta_prior_sd,
        ).to(dev)

        z_t = torch.as_tensor(z, dtype=torch.float32, device=dev)
        b_t = torch.as_tensor(batch_codes, dtype=torch.long, device=dev)
        lib_t = torch.as_tensor(lib_full, dtype=torch.float32, device=dev).unsqueeze(-1)
        amb_t = torch.as_tensor(amb_rates, dtype=torch.float32, device=dev) if amb_rates is not None else None
        g_t = (
            torch.as_tensor(sample_codes if amb_by_sample else batch_codes, dtype=torch.long, device=dev)
            if amb_rates is not None
            else None
        )
        rho_t = (
            torch.as_tensor(rho_full, dtype=torch.float32, device=dev).reshape(-1, 1) if rho_full is not None else None
        )

        opt = torch.optim.AdamW(dec.parameters(), lr=float(lr), weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(epochs), eta_min=float(lr) * 0.1)

        rng = np.random.default_rng(int(seed))
        fork_devices = [dev] if dev.type == "cuda" else []
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)

        t0 = time.perf_counter()
        final_loss = float("nan")
        idx_all = np.arange(n_cells)
        dec.train()
        with torch.random.fork_rng(devices=fork_devices):
            torch.manual_seed(int(seed))
            for _ in range(int(epochs)):
                rng.shuffle(idx_all)
                ep_loss = 0.0
                ep_n = 0
                for start in range(0, n_cells, int(batch_size)):
                    sl = idx_all[start : start + int(batch_size)]
                    x_b = torch.as_tensor(x_csr[sl].toarray(), dtype=torch.float32, device=dev)
                    z_b = z_t[sl]
                    bt_b = b_t[sl]
                    lib_b = lib_t[sl]
                    scale, theta = dec(z_b, bt_b)
                    if amb_t is not None and rho_t is not None and g_t is not None:
                        rate = lib_b * torch.lerp(scale, amb_t[g_t[sl]], rho_t[sl])
                    else:
                        rate = lib_b * scale
                    nll = (
                        -NegativeBinomial(mu=rate.clamp_min(1e-8), theta=theta.unsqueeze(0))
                        .log_prob(x_b)
                        .sum(dim=-1)
                        .mean()
                    )
                    if dec.eb_theta_prior_sd is not None:
                        mu_r = dec.px_r.mean()
                        nll = nll + 0.5 * ((dec.px_r - mu_r) / dec.eb_theta_prior_sd).square().sum() / float(n_cells)
                    opt.zero_grad(set_to_none=True)
                    nll.backward()
                    opt.step()
                    ep_loss += float(nll.detach().item()) * len(sl)
                    ep_n += len(sl)
                sched.step()
                final_loss = ep_loss / max(ep_n, 1)

        sec = time.perf_counter() - t0
        peak_mib = torch.cuda.max_memory_allocated(dev) / 2**20 if dev.type == "cuda" else 0.0
        dec.eval()

        model_rna = model.adata
        if hasattr(model_rna, "mod"):
            model_rna = model_rna.mod[model.adata_manager.registry["setup_args"]["modalities"]["rna_layer"]]
        model_genes = [str(g) for g in model_rna.var_names]

        return cls(
            module=dec,
            gene_names=kept_genes,
            batch_categories=batch_cats,
            gene_ids=kept_ids,
            rna_ambient_profile=aligned_amb,
            ambient_by_sample=amb_by_sample,
            sample_categories=sample_cats,
            model_gene_names=model_genes,
            training_summary={
                "decoder_sec": round(sec, 2),
                "decoder_peak_mib": round(peak_mib, 1),
                "final_loss": round(final_loss, 4),
                "n_cells": int(n_cells),
                "n_genes": int(n_genes),
                "epochs": int(epochs),
            },
            parent_model=model,
        )

    @torch.inference_mode()
    def predict(
        self,
        adata_full: AnnData | MuData,
        *,
        genes: Sequence[str] | None = None,
        model: HDProVI | None = None,
        z: np.ndarray | None = None,
        batch_codes: np.ndarray | None = None,
        sample_codes: np.ndarray | None = None,
        layer: str | None = None,
        rna_modality: str = "rna",
        batch_size: int = 512,
        outputs: Literal["sparse", "all"] | Sequence[str] = "sparse",
        return_sparse: bool = True,
        gate_ambient: bool = True,
        compute_batch_corrected: bool = False,
        ref_batch: Any | None = None,
        clip_ratio: tuple[float, float] = DEFAULT_BC_RATIO_CLIP,
    ) -> dict[str, Any]:
        """Stream whole-transcriptome denoised RNA readouts while preserving sparsity.

        By default (``outputs="sparse"``, ``return_sparse=True``), computes only the
        zero-preserving outputs directly on the sparse CSR nonzero coordinates of each
        minibatch—never allocating a dense ``(n_cells, n_genes)`` array in RAM—and returns
        :class:`scipy.sparse.csr_matrix` matrices with guaranteed ``nnz <= nnz(X)``
        (``counts_denoised``, ``ambient_clean``, and ``bc_ratio`` when
        ``compute_batch_corrected=True``). Dense dropout-imputing readouts
        (``posterior``, ``posterior_total``, ``scale``, ``bc_decoder``) remain available
        on opt-in via ``outputs="all"`` or an explicit sequence of output names.

        Parameters
        ----------
        adata_full
            Full-transcriptome ``AnnData`` or ``MuData`` containing raw RNA counts. Never mutated.
        genes
            Optional subset of gene names to return. ``None`` predicts all genes modeled by
            this decoder.
        model
            Parent :class:`~hdprovi.HDProVI` model used to obtain ``z`` and ``batch_codes``
            when ``z`` is not supplied directly. Defaults to the parent model that fit this decoder.
        z
            Optional precomputed latent representation ``(n_cells, n_latent)`` aligned to
            ``adata_full.obs_names``.
        batch_codes
            Optional integer batch codes ``(n_cells,)`` aligned to ``adata_full.obs_names``
            (used when ``z`` is passed without ``model``).
        sample_codes
            Optional integer sample codes ``(n_cells,)`` when ``rna_ambient_profile`` is
            sample-indexed and ``z`` is passed without ``model``.
        layer
            Optional RNA count layer in ``adata_full``; ``None`` uses ``.X``.
        rna_modality
            Modality name when ``adata_full`` is a ``MuData``.
        batch_size
            Cells per streaming minibatch.
        outputs
            Which readouts to compute: ``"sparse"`` (default: ``counts_denoised``,
            ``ambient_clean``, plus ``bc_ratio`` when ``compute_batch_corrected=True``),
            ``"all"`` (also computes dense ``posterior``, ``posterior_total``, ``scale``,
            and ``bc_decoder`` when ``compute_batch_corrected=True``), or an explicit
            sequence of names from
            ``{"counts_denoised", "ambient_clean", "bc_ratio", "posterior", "posterior_total", "scale", "bc_decoder"}``.
        return_sparse
            When ``True`` (default), zero-preserving outputs (``counts_denoised``,
            ``ambient_clean``, ``bc_ratio``) are returned as :class:`scipy.sparse.csr_matrix`
            in exact ``obs_names x var_names`` order. When ``False``, all outputs are returned
            as dense :class:`pandas.DataFrame` objects (still preserving exact ``0.0`` at raw zeros).
        gate_ambient
            When ``True`` (default) and an ``rna_ambient_profile`` is attached, computes
            ``bc_ratio`` from ``p >= 0.5`` ambient-gated counts (``counts_denoised``) rather
            than soft ``ambient_clean``, keeping batch-corrected whole-transcriptome counts
            strictly sparse.
        compute_batch_corrected
            When ``True``, includes ``bc_ratio`` (and ``bc_decoder`` under ``outputs="all"``).
            Also enabled automatically if ``"bc_ratio"`` or ``"bc_decoder"`` is named in ``outputs``.
        ref_batch
            Reference batch category for batch correction. ``None`` (default) uses the
            geometric mean across all registered batches.
        clip_ratio
            ``(low, high)`` multiplicative ratio clamp for ``bc_ratio``.

        Returns
        -------
        dict[str, scipy.sparse.csr_matrix | pandas.DataFrame | pandas.Series | pandas.Index]
            Requested readout matrices (sparse :class:`scipy.sparse.csr_matrix` by default for
            ``counts_denoised``, ``ambient_clean``, ``bc_ratio``; :class:`pandas.DataFrame` for
            dense readouts or when ``return_sparse=False``), plus ``theta``
            (:class:`pandas.Series`), ``obs_names`` (:class:`pandas.Index`), and ``var_names``
            (:class:`pandas.Index`).
        """
        if isinstance(batch_size, bool) or int(batch_size) < 1:
            raise ValueError(f"batch_size must be an integer >= 1; got {batch_size!r}.")
        lo_c, hi_c = clip_ratio
        if not (np.isfinite(lo_c) and np.isfinite(hi_c) and 0.0 < lo_c <= hi_c):
            raise ValueError(f"clip_ratio must be finite with 0 < low <= high; got {clip_ratio!r}.")

        if isinstance(outputs, str):
            if outputs == "sparse":
                req_outputs = ["counts_denoised", "ambient_clean"]
                if compute_batch_corrected:
                    req_outputs.append("bc_ratio")
            elif outputs == "all":
                req_outputs = ["counts_denoised", "ambient_clean", "posterior", "posterior_total", "scale"]
                if compute_batch_corrected:
                    req_outputs += ["bc_ratio", "bc_decoder"]
            else:
                raise ValueError(f"outputs must be 'sparse', 'all', or a sequence of output names; got {outputs!r}.")
        else:
            req_outputs = list(dict.fromkeys(str(k) for k in outputs))
            if not req_outputs:
                raise ValueError("outputs sequence must not be empty.")
            unknown_out = sorted(set(req_outputs) - _ALL_WT_OUTPUTS)
            if unknown_out:
                raise ValueError(f"Unknown outputs {unknown_out}; choose from {sorted(_ALL_WT_OUTPUTS)}.")

        req_set = set(req_outputs)
        sparse_keys = [k for k in req_outputs if k in _SPARSE_WT_OUTPUTS]
        dense_keys = [k for k in req_outputs if k in _DENSE_WT_OUTPUTS]
        need_bc_ratio = "bc_ratio" in req_set
        need_bc_decoder = "bc_decoder" in req_set
        need_any_bc = need_bc_ratio or need_bc_decoder

        rna_ad = _extract_rna_adata(adata_full, rna_modality)
        obs_names = pd.Index(rna_ad.obs_names.astype(str))
        raw_mat = rna_ad.X if layer is None else rna_ad.layers[layer]
        x_full_raw = _to_csr_f32(raw_mat)

        # Align columns of adata_full to decoder gene_names (matching by gene_ids if both have them)
        use_ids = self.gene_ids is not None and "gene_ids" in rna_ad.var.columns
        if use_ids:
            ad_ids = pd.Index(rna_ad.var["gene_ids"].astype(str))
            col_pos = ad_ids.get_indexer(self.gene_ids)
        else:
            ad_names = pd.Index(rna_ad.var_names.astype(str))
            col_pos = ad_names.get_indexer(self.gene_names)
        if (col_pos < 0).any():
            n_miss = int((col_pos < 0).sum())
            raise FeatureMismatchError(
                f"adata_full is missing {n_miss} gene(s) required by this WholeTranscriptomeDecoder."
            )
        x_csr = x_full_raw[:, col_pos].tocsr()
        n_cells = x_csr.shape[0]
        lib_full = np.maximum(np.asarray(x_csr.sum(axis=1)).ravel().astype(np.float32), 1.0)

        is_subset = genes is not None
        if genes is None:
            gene_idx = np.arange(self.n_genes, dtype=np.int64)
            out_genes = list(self.gene_names)
        else:
            req = [str(g) for g in genes]
            gene_idx = pd.Index(self.gene_names).get_indexer(req)
            missing = [req[i] for i, p in enumerate(gene_idx) if p < 0]
            if missing:
                raise FeatureMismatchError(f"Requested genes not in WholeTranscriptomeDecoder: {missing[:10]}.")
            out_genes = req

        will_materialize_dense = bool(dense_keys) or (not return_sparse and bool(sparse_keys))
        if will_materialize_dense and n_cells * len(out_genes) > _LARGE_DENSE_ELEMS:
            warnings.warn(
                f"Materializing dense output(s) for {n_cells:,} cells x {len(out_genes):,} genes "
                f"(~{n_cells * len(out_genes) * 4 / 1e9:.1f} GB per matrix). Use outputs='sparse', "
                "return_sparse=True or pass genes=[...] to bound memory.",
                UserWarning,
                stacklevel=2,
            )

        resolved_model = model if model is not None else (self._parent_ref() if self._parent_ref is not None else None)
        if z is None:
            if resolved_model is None:
                raise ValueError("Pass either `model` or explicit `z` (and `batch_codes`) to predict().")
            model_obs = pd.Index(resolved_model.adata.obs_names.astype(str))
            if obs_names.equals(model_obs):
                z_arr = resolved_model.get_latent_representation(resolved_model.adata, give_mean=True, give_z=True)
                b_arr = np.asarray(
                    resolved_model.adata_manager.get_from_registry(REGISTRY_KEYS.BATCH_KEY), dtype=np.int64
                ).ravel()
                s_arr = np.asarray(
                    resolved_model.adata_manager.get_from_registry(REGISTRY_KEYS.SAMPLE_KEY), dtype=np.int64
                ).ravel()
                adata_for_rho = resolved_model.adata
            else:
                pos_in_model = model_obs.get_indexer(obs_names)
                if (pos_in_model >= 0).all():
                    z_arr = resolved_model.get_latent_representation(
                        resolved_model.adata, indices=pos_in_model, give_mean=True, give_z=True
                    )
                    b_arr = np.asarray(
                        resolved_model.adata_manager.get_from_registry(REGISTRY_KEYS.BATCH_KEY), dtype=np.int64
                    ).ravel()[pos_in_model]
                    s_arr = np.asarray(
                        resolved_model.adata_manager.get_from_registry(REGISTRY_KEYS.SAMPLE_KEY), dtype=np.int64
                    ).ravel()[pos_in_model]
                    adata_for_rho = None
                else:
                    val_ad = resolved_model._validate_anndata(adata_full)
                    z_arr = resolved_model.get_latent_representation(val_ad, give_mean=True, give_z=True)
                    mgr = resolved_model.get_anndata_manager(val_ad)
                    b_arr = np.asarray(mgr.get_from_registry(REGISTRY_KEYS.BATCH_KEY), dtype=np.int64).ravel()
                    s_arr = np.asarray(mgr.get_from_registry(REGISTRY_KEYS.SAMPLE_KEY), dtype=np.int64).ravel()
                    adata_for_rho = val_ad
        else:
            z_arr = np.asarray(z, dtype=np.float32)
            if z_arr.shape != (n_cells, self.n_latent):
                raise ValueError(f"z has shape {z_arr.shape}; expected ({n_cells}, {self.n_latent}).")
            b_arr = (
                np.zeros(n_cells, dtype=np.int64)
                if batch_codes is None
                else np.asarray(batch_codes, dtype=np.int64).ravel()
            )
            s_arr = (
                np.zeros(n_cells, dtype=np.int64)
                if sample_codes is None
                else np.asarray(sample_codes, dtype=np.int64).ravel()
            )
            adata_for_rho = None

        if b_arr.shape != (n_cells,):
            raise ValueError(f"batch_codes has shape {b_arr.shape}; expected ({n_cells},).")

        amb_t: torch.Tensor | None = None
        rho_t: torch.Tensor | None = None
        g_arr: np.ndarray | None = None
        dev = self.device
        if self.rna_ambient_profile is not None:
            obs_df = resolved_model._get_obs_df(resolved_model.adata) if resolved_model is not None else None
            reg_bkey = (
                resolved_model.adata_manager.registry.get("setup_args", {}).get("batch_key")
                if resolved_model is not None
                else None
            )
            amb_rates, amb_log_tot, amb_by_sample = self._resolve_ambient_arrays(
                self.rna_ambient_profile,
                batch_categories=self.batch_categories,
                sample_categories=self.sample_categories or self.batch_categories,
                obs_df=obs_df,
                sample_key=resolved_model.sample_key if resolved_model is not None else None,
                batch_key=reg_bkey,
            )
            g_arr = s_arr if amb_by_sample else b_arr
            if resolved_model is not None and adata_for_rho is not None:
                rho_full = self._estimate_rho_full(
                    resolved_model,
                    adata_for_rho,
                    lib_full,
                    g_arr,
                    amb_rates,
                    amb_log_tot,
                    self.gene_names,
                )
            else:
                c_prior = np.exp(amb_log_tot)[g_arr]
                rho_full = np.clip(c_prior / np.maximum(lib_full, 1.0), 0.0, MAX_RHO).astype(np.float32)
            amb_t = torch.as_tensor(amb_rates, dtype=torch.float32, device=dev)
            rho_t = torch.as_tensor(rho_full, dtype=torch.float32, device=dev).reshape(-1, 1)

        if need_any_bc:
            if ref_batch is None:
                ref_batches = list(range(self.n_batch))
            else:
                key = _coerce_row_key(ref_batch)
                if key not in self.batch_categories:
                    raise ValueError(f"ref_batch={ref_batch!r} is not in batch_categories={self.batch_categories}.")
                ref_batches = [self.batch_categories.index(key)]
        else:
            ref_batches = []

        def _pack_csr(
            vals_t: torch.Tensor, r_arr: np.ndarray, c_arr: np.ndarray, shape: tuple[int, int]
        ) -> sp.csr_matrix:
            vals_np = vals_t.cpu().numpy().astype(np.float32, copy=False)
            pos = vals_np > 0.0
            if not pos.any():
                return sp.csr_matrix(shape, dtype=np.float32)
            return sp.csr_matrix((vals_np[pos], (r_arr[pos], c_arr[pos])), shape=shape, dtype=np.float32)

        self.module.eval()
        keep = torch.as_tensor(gene_idx, dtype=torch.long, device=dev)
        sparse_buf: dict[str, list[sp.csr_matrix]] = {k: [] for k in sparse_keys}
        dense_buf: dict[str, list[np.ndarray]] = {k: [] for k in dense_keys}

        for start in range(0, n_cells, int(batch_size)):
            end = min(start + int(batch_size), n_cells)
            b_len = end - start
            z_b = torch.as_tensor(z_arr[start:end], dtype=torch.float32, device=dev)
            bt_b = torch.as_tensor(b_arr[start:end], dtype=torch.long, device=dev)
            lib_b = torch.as_tensor(lib_full[start:end], dtype=torch.float32, device=dev).unsqueeze(-1)
            gt_b = (
                torch.as_tensor(g_arr[start:end], dtype=torch.long, device=dev)
                if (amb_t is not None and g_arr is not None)
                else None
            )

            scale_all, theta_all = self.module(z_b, bt_b)
            # Precompute counterfactual reference batch log-scales only when needed.
            scale_ref_all: torch.Tensor | None = None
            if need_any_bc:
                log_ref_all = torch.zeros_like(scale_all)
                for b_ref in ref_batches:
                    s_ref_b, _ = self.module(z_b, torch.full_like(bt_b, b_ref))
                    log_ref_all = log_ref_all + torch.log(s_ref_b.clamp_min(1e-10))
                scale_ref_all = torch.exp(log_ref_all / len(ref_batches))

            # 1) Pure O(nnz) sparse path for zero-preserving outputs (counts_denoised, ambient_clean, bc_ratio).
            if sparse_keys:
                # When bc_ratio is requested on a gene subset, operate over full-row nonzeros first so
                # per-cell library rescaling matches predicting all genes bit-for-bit, then slice columns.
                use_full_csr = need_bc_ratio or not is_subset
                x_b_csr = x_csr[start:end] if use_full_csr else x_csr[start:end, gene_idx]
                coo = x_b_csr.tocoo()
                n_cols_csr = x_b_csr.shape[1]
                if coo.nnz == 0:
                    empty_blk = sp.csr_matrix((b_len, len(out_genes)), dtype=np.float32)
                    for k in sparse_keys:
                        sparse_buf[k].append(empty_blk)
                else:
                    r_np = coo.row.astype(np.int64, copy=False)
                    c_np = coo.col.astype(np.int64, copy=False)
                    r_t = torch.as_tensor(r_np, dtype=torch.long, device=dev)
                    c_t = torch.as_tensor(c_np, dtype=torch.long, device=dev)
                    col_full_t = c_t if use_full_csr else keep[c_t]
                    x_nz_t = torch.as_tensor(coo.data, dtype=torch.float32, device=dev)

                    scale_nz = scale_all[r_t, col_full_t]
                    if amb_t is not None and rho_t is not None and gt_b is not None:
                        r_nz = rho_t[start:end].squeeze(-1)[r_t]
                        lib_nz = lib_b.squeeze(-1)[r_t]
                        amb_nz = amb_t[gt_b[r_t], col_full_t]
                        nat_nz = lib_nz * (1.0 - r_nz) * scale_nz
                        rate_nz = nat_nz + lib_nz * r_nz * amb_nz
                        share_nz = (nat_nz / rate_nz.clamp_min(1e-12)).clamp(0.0, 1.0)
                    else:
                        share_nz = torch.ones_like(x_nz_t)

                    c_soft_nz = x_nz_t * share_nz
                    c_thr_nz = torch.where(share_nz >= 0.5, c_soft_nz, torch.zeros_like(c_soft_nz))

                    slice_after = use_full_csr and is_subset
                    if "counts_denoised" in sparse_buf:
                        blk = _pack_csr(c_thr_nz, r_np, c_np, (b_len, n_cols_csr))
                        sparse_buf["counts_denoised"].append(blk[:, gene_idx].tocsr() if slice_after else blk)
                    if "ambient_clean" in sparse_buf:
                        blk = _pack_csr(c_soft_nz, r_np, c_np, (b_len, n_cols_csr))
                        sparse_buf["ambient_clean"].append(blk[:, gene_idx].tocsr() if slice_after else blk)
                    if "bc_ratio" in sparse_buf and scale_ref_all is not None:
                        c_base_nz = c_thr_nz if gate_ambient else c_soft_nz
                        ratio_nz = (scale_ref_all[r_t, col_full_t] / scale_nz.clamp_min(1e-10)).clamp(
                            float(lo_c), float(hi_c)
                        )
                        bc_rat_nz = c_base_nz * ratio_nz
                        orig_tot = torch.zeros(b_len, dtype=torch.float32, device=dev).scatter_add_(0, r_t, c_base_nz)
                        rat_tot = torch.zeros(b_len, dtype=torch.float32, device=dev).scatter_add_(0, r_t, bc_rat_nz)
                        row_scale = torch.where(
                            rat_tot > 1e-6, orig_tot / rat_tot.clamp_min(1e-6), torch.ones_like(rat_tot)
                        )
                        bc_rat_nz = bc_rat_nz * row_scale[r_t]
                        blk = _pack_csr(bc_rat_nz, r_np, c_np, (b_len, n_cols_csr))
                        sparse_buf["bc_ratio"].append(blk[:, gene_idx].tocsr() if slice_after else blk)

            # 2) Opt-in dense path for dropout-imputing readouts (posterior, posterior_total, scale, bc_decoder).
            if dense_keys:
                scale_sub = torch.index_select(scale_all, dim=-1, index=keep)
                if amb_t is not None and rho_t is not None and gt_b is not None:
                    amb_sub = torch.index_select(amb_t[gt_b], dim=-1, index=keep)
                    r_b = rho_t[start:end]
                    native_rate = lib_b * (1.0 - r_b) * scale_sub
                    rate = native_rate + lib_b * r_b * amb_sub
                else:
                    r_b = torch.zeros_like(lib_b)
                    native_rate = lib_b * scale_sub
                    rate = native_rate

                if "scale" in dense_buf:
                    dense_buf["scale"].append(scale_sub.cpu().numpy())
                if "posterior" in dense_buf or "posterior_total" in dense_buf:
                    x_b = torch.as_tensor(x_csr[start:end, gene_idx].toarray(), dtype=torch.float32, device=dev)
                    theta_sub = torch.index_select(theta_all, dim=-1, index=keep).unsqueeze(0)
                    post_tot = (theta_sub + x_b) / (theta_sub / rate.clamp_min(1e-12) + 1.0)
                    if "posterior_total" in dense_buf:
                        dense_buf["posterior_total"].append(post_tot.cpu().numpy())
                    if "posterior" in dense_buf:
                        share = (native_rate / rate.clamp_min(1e-12)).clamp(0.0, 1.0)
                        dense_buf["posterior"].append((share * post_tot).cpu().numpy())
                if "bc_decoder" in dense_buf and scale_ref_all is not None:
                    scale_ref_sub = torch.index_select(scale_ref_all, dim=-1, index=keep)
                    bc_dec = lib_b * (1.0 - r_b) * scale_ref_sub
                    dense_buf["bc_decoder"].append(bc_dec.cpu().numpy())

        result: dict[str, Any] = {}
        for k, blocks in sparse_buf.items():
            mat_csr = sp.vstack(blocks, format="csr")
            mat_csr.eliminate_zeros()
            if return_sparse:
                result[k] = mat_csr
            else:
                result[k] = pd.DataFrame(mat_csr.toarray(), index=obs_names, columns=out_genes)
        for k, parts in dense_buf.items():
            result[k] = pd.DataFrame(np.concatenate(parts, axis=0), index=obs_names, columns=out_genes)
        theta_vals = torch.exp(self.module.px_r.detach().clamp(-6.0, 6.0))[gene_idx].cpu().numpy()
        result["theta"] = pd.Series(theta_vals, index=pd.Index(out_genes, name="gene"), name="theta_cell")
        result["obs_names"] = obs_names
        result["var_names"] = pd.Index(out_genes, name="gene")
        return result

    def save(self, dir_path: str | Path, *, overwrite: bool = False) -> None:
        """Save decoder weights, gene metadata, and optional RNA ambient profile to ``dir_path``.

        Parameters
        ----------
        dir_path
            Directory to write checkpoint files into.
        overwrite
            When ``True``, overwrite existing files in ``dir_path``.
        """
        out_dir = Path(dir_path)
        meta_path = out_dir / "wt_decoder_meta.json"
        if meta_path.exists() and not overwrite:
            raise FileExistsError(f"{out_dir} already holds a WholeTranscriptomeDecoder; pass overwrite=True.")
        out_dir.mkdir(parents=True, exist_ok=True)
        meta = {
            "version": "1.0",
            "n_latent": self.module.n_latent,
            "n_batch": self.module.n_batch,
            "n_genes": self.module.n_genes,
            "n_hidden": self.module.n_hidden,
            "eb_theta_prior_sd": self.module.eb_theta_prior_sd,
            "gene_names": self.gene_names,
            "gene_ids": self.gene_ids,
            "batch_categories": self.batch_categories,
            "ambient_by_sample": self.ambient_by_sample,
            "sample_categories": self.sample_categories,
            "model_gene_names": self.model_gene_names,
            "training_summary": self.training_summary_,
            "has_rna_ambient_profile": self.rna_ambient_profile is not None,
        }
        meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
        torch.save(self.module.state_dict(), out_dir / "wt_decoder_weights.pt")
        amb_path = out_dir / "wt_rna_ambient_profile.json"
        if self.rna_ambient_profile is not None:
            amb_path.write_text(
                json.dumps(self.rna_ambient_profile.to_dict(), indent=2, sort_keys=True), encoding="utf-8"
            )
        elif amb_path.exists():
            amb_path.unlink()

    @classmethod
    def load(
        cls,
        dir_path: str | Path,
        *,
        accelerator: str = "auto",
        device: str | int = "auto",
        parent_model: HDProVI | None = None,
    ) -> WholeTranscriptomeDecoder:
        """Load a saved :class:`WholeTranscriptomeDecoder` from ``dir_path``.

        Parameters
        ----------
        dir_path
            Directory previously written by :meth:`save`.
        accelerator
            Target device type (``"auto"``, ``"cpu"``, or ``"gpu"``).
        device
            Target device index or ``"auto"``.
        parent_model
            Optional parent :class:`~hdprovi.HDProVI` model to associate with the loaded decoder.
        """
        in_dir = Path(dir_path)
        meta = json.loads((in_dir / "wt_decoder_meta.json").read_text(encoding="utf-8"))
        dev = _resolve_device(accelerator, device)
        mod = _FrozenZDecoderModule(
            n_latent=int(meta["n_latent"]),
            n_batch=int(meta["n_batch"]),
            n_genes=int(meta["n_genes"]),
            n_hidden=int(meta["n_hidden"]),
            eb_theta_prior_sd=meta.get("eb_theta_prior_sd"),
        )
        state = torch.load(in_dir / "wt_decoder_weights.pt", map_location="cpu", weights_only=True)
        mod.load_state_dict(state)
        mod.to(dev).eval()
        amb_path = in_dir / "wt_rna_ambient_profile.json"
        rna_amb = (
            RnaAmbientProfile.from_dict(json.loads(amb_path.read_text(encoding="utf-8"))) if amb_path.exists() else None
        )
        return cls(
            module=mod,
            gene_names=meta["gene_names"],
            batch_categories=meta["batch_categories"],
            gene_ids=meta.get("gene_ids"),
            rna_ambient_profile=rna_amb,
            ambient_by_sample=bool(meta.get("ambient_by_sample", False)),
            sample_categories=meta.get("sample_categories"),
            model_gene_names=meta.get("model_gene_names"),
            training_summary=meta.get("training_summary"),
            parent_model=parent_model,
        )


__all__ = ["WholeTranscriptomeDecoder"]
