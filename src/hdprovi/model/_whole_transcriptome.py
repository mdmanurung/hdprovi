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
from torch import nn

from hdprovi._contracts import validate_count_matrix, validate_sample_metadata
from hdprovi._exceptions import FeatureMismatchError
from hdprovi.module._components import _eval_mode, _move_tensors_to_device
from hdprovi.preprocessing._ambient import _coerce_row_key
from hdprovi.preprocessing._normalization import (
    SPARSE_NORMALIZATION_METHODS,
    normalize_sparse_counts,
)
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


def _zero_skip_nb_nll(x: torch.Tensor, mu: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    """Exact Negative Binomial NLL summed over genes, evaluating ``lgamma`` only on ``x > 0``.

    Exploits the identity that at ``x == 0``, NB NLL reduces to ``theta * log(1 + mu / theta)``;
    accumulating the full-matrix zero term and adding the exact ``x > 0`` correction skips
    ``lgamma`` on ~90%+ sparse entries with zero approximation error.
    """
    mu_s = mu.clamp_min(1e-8)
    th_s = theta.unsqueeze(0)
    log1p_mu_th = torch.log1p(mu_s / th_s)
    row_nll = (th_s * log1p_mu_th).sum(dim=-1)
    nz = x > 0
    if nz.any():
        row_i, col_j = nz.nonzero(as_tuple=True)
        xv = x[row_i, col_j]
        mv = mu_s[row_i, col_j]
        tv = theta[col_j]
        ltm = torch.log(tv) + log1p_mu_th[row_i, col_j]
        corr = xv * (ltm - torch.log(mv)) + torch.lgamma(xv + 1.0) + torch.lgamma(tv) - torch.lgamma(xv + tv)
        row_nll = row_nll.index_add(0, row_i, corr)
    return row_nll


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
        rna_ad = adata_full.mod[rna_modality]
        if not rna_ad.obs_names.equals(adata_full.obs_names):
            raise ValueError(
                f"MuData modality {rna_modality!r} obs_names do not match mdata.obs_names in exact order; "
                "align modalities before calling WholeTranscriptomeDecoder."
            )
        return rna_ad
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
    if not isinstance(mat, np.ndarray) and hasattr(mat, "__getitem__"):
        mat = mat[:]
        if sp.issparse(mat):
            return mat.tocsr().astype(np.float32, copy=False)
    return sp.csr_matrix(np.asarray(mat, dtype=np.float32))


def _subset_adata_for_model(
    adata_full: AnnData | MuData,
    model: HDProVI,
    *,
    layer: str | None = None,
    rna_modality: str = "rna",
) -> AnnData | MuData:
    """Subset a full-transcriptome AnnData/MuData onto ``model``'s registered HVGs without mutating input."""
    setup_args = model.adata_manager.registry.get("setup_args", {})
    reg_genes = [str(g) for g in model.adata_manager.get_state_registry(REGISTRY_KEYS.X_KEY).column_names]
    model_rna_ad = model.adata
    model_is_mudata = hasattr(model_rna_ad, "mod")
    model_rna_mod = (setup_args.get("modalities") or {}).get("rna_layer", rna_modality) if model_is_mudata else None
    if model_is_mudata and model_rna_mod is not None:
        model_rna_ad = model_rna_ad.mod[model_rna_mod]

    rna_ad = _extract_rna_adata(adata_full, rna_modality)
    # Match registered HVGs by gene_ids when available on both model and full object, else by var_names.
    model_ids: list[str] | None = None
    if "gene_ids" in model_rna_ad.var.columns:
        cand = [str(g) for g in model_rna_ad.var["gene_ids"]]
        if len(cand) == len(reg_genes) and len(set(cand)) == len(cand):
            model_ids = cand
    if model_ids is None:
        m_prof = getattr(model, "_rna_ambient_profile", None)
        if m_prof is not None and m_prof.gene_ids is not None and len(m_prof.gene_ids) == len(reg_genes):
            model_ids = [str(g) for g in m_prof.gene_ids]

    if model_ids is not None and "gene_ids" in rna_ad.var.columns:
        hvg_pos = pd.Index(rna_ad.var["gene_ids"].astype(str)).get_indexer(model_ids)
    else:
        hvg_pos = pd.Index(rna_ad.var_names.astype(str)).get_indexer(reg_genes)
    if (hvg_pos < 0).any():
        n_miss = int((hvg_pos < 0).sum())
        raise FeatureMismatchError(
            f"adata_full is missing {n_miss} registered HVG gene(s) required by model.adata; "
            "cannot encode new/query cells without all reference HVGs."
        )

    sub_view = rna_ad[:, hvg_pos]
    rna_sub = sub_view.to_memory() if getattr(rna_ad, "isbacked", False) else sub_view.copy()
    rna_sub.var_names = pd.Index(reg_genes)

    reg_rna_layer = setup_args.get("rna_layer") if model_is_mudata else setup_args.get("layer")
    src = rna_sub.X if layer is None else rna_sub.layers[layer]
    if reg_rna_layer is None:
        if layer is not None:
            rna_sub.X = src.copy()
    else:
        if layer is not None or reg_rna_layer not in rna_sub.layers:
            rna_sub.layers[reg_rna_layer] = src.copy()

    reg_prots = [str(p) for p in model.adata_manager.get_state_registry(REGISTRY_KEYS.PROTEIN_EXP_KEY).column_names]

    if model_is_mudata:
        import mudata as md
        from anndata import AnnData as _AnnData

        prot_mod = (setup_args.get("modalities") or {}).get("protein_layer") or "prot"
        prot_layer = setup_args.get("protein_layer")
        if hasattr(adata_full, "mod"):
            mods = {k: v.copy() for k, v in adata_full.mod.items() if k != rna_modality}
        else:
            mods = {}
        mods[model_rna_mod or rna_modality] = rna_sub
        if prot_mod not in mods:
            zero_p = np.zeros((rna_sub.n_obs, len(reg_prots)), dtype=np.float32)
            prot_ad = _AnnData(
                X=zero_p.copy(),
                obs=pd.DataFrame(index=rna_sub.obs_names.copy()),
                var=pd.DataFrame(index=pd.Index(reg_prots)),
            )
            if prot_layer is not None:
                prot_ad.layers[prot_layer] = zero_p.copy()
            mods[prot_mod] = prot_ad
        out_md = md.MuData(mods)
        for col in adata_full.obs.columns:
            if col not in out_md.obs.columns:
                out_md.obs[col] = adata_full.obs[col].reindex(out_md.obs_names)
        for k, v in adata_full.uns.items():
            if not str(k).startswith("_scvi"):
                out_md.uns[k] = v
        return out_md

    prot_key = setup_args.get("protein_expression_obsm_key")
    if prot_key is not None and prot_key not in rna_sub.obsm:
        rna_sub.obsm[prot_key] = pd.DataFrame(
            np.zeros((rna_sub.n_obs, len(reg_prots)), dtype=np.float32),
            index=rna_sub.obs_names,
            columns=reg_prots,
        )
        names_key = setup_args.get("protein_names_uns_key")
        if names_key is not None and names_key not in rna_sub.uns:
            rna_sub.uns[names_key] = list(reg_prots)

    return rna_sub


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
    sample_to_group
        Optional mapping from canonicalized sample ID to ambient profile group key when
        ``ambient_by_sample=True`` and ``rna_ambient_profile`` is indexed by a lane/group
        column rather than directly by sample ID.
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
        sample_to_group: dict[str, str] | None = None,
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
        self.sample_to_group = (
            None
            if sample_to_group is None
            else {_coerce_row_key(k): _coerce_row_key(v) for k, v in sample_to_group.items()}
        )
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
    def _is_sample_indexed_profile(
        index_key: str | None,
        sample_key: str | None,
        obs_df: pd.DataFrame | None,
    ) -> bool:
        """Mirror ``HDProVI._profile_is_sample_indexed`` when ``sample_key != 'sample'``."""
        if index_key is None:
            return False
        if sample_key is not None and index_key == sample_key:
            return True
        if index_key != "sample":
            return False
        return obs_df is None or "sample" not in obs_df.columns

    @staticmethod
    def _build_sample_to_group_map(
        obs_df: pd.DataFrame,
        *,
        sample_key: str,
        group_key: str,
    ) -> dict[str, str]:
        """Validate 1-to-1 sample->group mapping via ``validate_sample_metadata`` (fail closed on multi-lane samples)."""
        _, info = validate_sample_metadata(
            obs_df,
            sample_key=sample_key,
            covariate_keys=[group_key],
        )
        return {_coerce_row_key(k): _coerce_row_key(info.loc[k, group_key]) for k in info.index}

    @staticmethod
    def _resolve_ambient_arrays(
        profile: RnaAmbientProfile,
        *,
        batch_categories: list[str],
        sample_categories: list[str],
        obs_df: pd.DataFrame | None = None,
        sample_key: str | None = None,
        batch_key: str | None = None,
        allow_missing_samples: bool = False,
        expected_by_sample: bool | None = None,
        sample_to_group: dict[str, str] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, bool, dict[str, str] | None]:
        """Resolve ``(ambient_rows, log_total_rows, by_sample, sample_to_group)`` for the decoder."""
        if profile.is_pooled:
            return (
                np.repeat(profile.profile[None, :], len(batch_categories), axis=0).astype(np.float32),
                np.repeat(profile.log_ambient_total, len(batch_categories)).astype(np.float32),
                False,
                None,
            )

        def _align_with_fallback(
            targets: list[str], group_map: dict[str, str] | None = None
        ) -> tuple[np.ndarray, np.ndarray]:
            prof_2d = np.atleast_2d(profile.profile)
            idx_map = {_coerce_row_key(k): i for i, k in enumerate(profile.index or ())}
            mean_prof = prof_2d.mean(axis=0)
            mean_prof = mean_prof / max(float(mean_prof.sum()), 1e-12)
            mean_lt = float(np.mean(profile.log_ambient_total))
            out_r = np.empty((len(targets), prof_2d.shape[1]), dtype=np.float32)
            out_lt = np.empty(len(targets), dtype=np.float32)
            for i, tgt in enumerate(targets):
                key = _coerce_row_key(tgt)
                if group_map is not None:
                    key = group_map.get(key, "")
                if key in idx_map:
                    pos = idx_map[key]
                    out_r[i] = prof_2d[pos]
                    out_lt[i] = profile.log_ambient_total[pos]
                else:
                    out_r[i] = mean_prof
                    out_lt[i] = mean_lt
            return out_r, out_lt

        # Honor persisted ambient_by_sample + sample_to_group from saved checkpoints even without parent_model.
        if expected_by_sample is False:
            rates, log_tot = profile.align_to_groups(batch_categories)
            return rates.astype(np.float32), log_tot.astype(np.float32), False, None
        if expected_by_sample is True:
            gmap = sample_to_group
            if (
                gmap is None
                and not WholeTranscriptomeDecoder._is_sample_indexed_profile(profile.index_key, sample_key, obs_df)
                and obs_df is not None
                and sample_key is not None
                and profile.index_key in obs_df.columns
            ):
                gmap = WholeTranscriptomeDecoder._build_sample_to_group_map(
                    obs_df, sample_key=sample_key, group_key=profile.index_key
                )
            if allow_missing_samples:
                rates, log_tot = _align_with_fallback(sample_categories, group_map=gmap)
                return rates, log_tot, True, gmap
            rates, log_tot = profile.align_to_groups(sample_categories, group_map=gmap)
            return rates.astype(np.float32), log_tot.astype(np.float32), True, gmap

        if WholeTranscriptomeDecoder._is_sample_indexed_profile(profile.index_key, sample_key, obs_df):
            if allow_missing_samples:
                rates, log_tot = _align_with_fallback(sample_categories)
                return rates, log_tot, True, None
            rates, log_tot = profile.align_to_groups(sample_categories)
            return rates.astype(np.float32), log_tot.astype(np.float32), True, None
        if profile.index_key in {"batch", batch_key}:
            rates, log_tot = profile.align_to_groups(batch_categories)
            return rates.astype(np.float32), log_tot.astype(np.float32), False, None
        if obs_df is not None and sample_key is not None and profile.index_key in obs_df.columns:
            gmap = WholeTranscriptomeDecoder._build_sample_to_group_map(
                obs_df, sample_key=sample_key, group_key=profile.index_key
            )
            if allow_missing_samples:
                rates, log_tot = _align_with_fallback(sample_categories, group_map=gmap)
                return rates, log_tot, True, gmap
            rates, log_tot = profile.align_to_groups(sample_categories, group_map=gmap)
            return rates.astype(np.float32), log_tot.astype(np.float32), True, gmap
        if allow_missing_samples:
            rates, log_tot = _align_with_fallback(sample_categories)
            return rates, log_tot, True, None
        rates, log_tot = profile.align_to_groups(batch_categories)
        return rates.astype(np.float32), log_tot.astype(np.float32), False, None

    @staticmethod
    def _resolve_mass_in_genes(
        profile: RnaAmbientProfile,
        *,
        batch_categories: list[str],
        sample_categories: list[str],
        by_sample: bool,
        obs_df: pd.DataFrame | None = None,
        sample_key: str | None = None,
        sample_to_group: dict[str, str] | None = None,
    ) -> np.ndarray:
        """Return ``mass_in_genes`` aligned 1:1 with the rows produced by ``_resolve_ambient_arrays``."""
        targets = sample_categories if by_sample else batch_categories
        if profile.is_pooled:
            return np.full(len(targets), float(profile.mass_in_genes[0]), dtype=np.float64)
        idx_map = {_coerce_row_key(k): i for i, k in enumerate(profile.index or ())}
        mean_m = float(np.mean(profile.mass_in_genes))
        gmap: dict[str, str] | None = sample_to_group
        if (
            gmap is None
            and by_sample
            and not WholeTranscriptomeDecoder._is_sample_indexed_profile(profile.index_key, sample_key, obs_df)
            and obs_df is not None
            and sample_key is not None
            and profile.index_key in obs_df.columns
        ):
            gmap = WholeTranscriptomeDecoder._build_sample_to_group_map(
                obs_df, sample_key=sample_key, group_key=profile.index_key
            )
        out = np.empty(len(targets), dtype=np.float64)
        for i, tgt in enumerate(targets):
            key = _coerce_row_key(tgt)
            if gmap is not None:
                key = gmap.get(key, "")
            out[i] = float(profile.mass_in_genes[idx_map[key]]) if key in idx_map else mean_m
        return out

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
        gene_ids_full: list[str] | None = None,
        wt_mass_in_genes: np.ndarray | None = None,
        indices: np.ndarray | None = None,
        batch_size: int = 256,
    ) -> np.ndarray:
        """Estimate deterministic per-cell whole-transcriptome ambient fraction ``rho_full``."""
        safe_g = np.clip(np.asarray(group_codes, dtype=np.int64), 0, max(amb_rates.shape[0] - 1, 0))
        if getattr(model.module, "rna_ambient", False):
            # Extract per-cell posterior-mean c_eff = E[exp(log_c_rna + alpha * log_lib_ratio)] from
            # the HVG model and divide by the soup mass ratio (mass_HVG / mass_full).
            from ._cohort import _loader_order

            rna_mod_ad = model.adata
            if hasattr(rna_mod_ad, "mod"):
                rna_mod_name = model.adata_manager.registry["setup_args"]["modalities"]["rna_layer"]
                rna_mod_ad = rna_mod_ad.mod[rna_mod_name]
            hvg_names = [str(g) for g in rna_mod_ad.var_names]
            hvg_ids: list[str] | None = None
            if gene_ids_full is not None and "gene_ids" in rna_mod_ad.var.columns:
                cand = [str(g) for g in rna_mod_ad.var["gene_ids"]]
                if len(cand) == len(hvg_names) and len(set(cand)) == len(cand):
                    hvg_ids = cand
            elif gene_ids_full is not None:
                m_prof = getattr(model, "_rna_ambient_profile", None)
                if m_prof is not None and m_prof.gene_ids is not None and len(m_prof.gene_ids) == len(hvg_names):
                    hvg_ids = [str(g) for g in m_prof.gene_ids]

            if hvg_ids is not None and gene_ids_full is not None:
                full_idx = pd.Index(gene_ids_full).get_indexer(hvg_ids)
            else:
                full_idx = pd.Index(gene_names_full).get_indexer(hvg_names)
            valid = full_idx >= 0

            model_prof = getattr(model, "_rna_ambient_profile", None)
            use_mass_ratio = (
                model_prof is not None
                and wt_mass_in_genes is not None
                and bool(np.all(model_prof.mass_in_genes < 1.0 - 1e-6))
            )
            if use_mass_ratio or valid.any():
                loader_indices, inverse = _loader_order(adata_model, indices)
                c_parts: list[np.ndarray] = []
                amb_idx_parts: list[np.ndarray] = []
                mod = model.module
                with _eval_mode(mod), torch.inference_mode():
                    alpha = torch.sigmoid(mod.rna_rt_alpha_logit)
                    for tensors in model._make_data_loader(
                        adata=adata_model, indices=loader_indices, batch_size=batch_size
                    ):
                        tensors = _move_tensors_to_device(tensors, model.device)
                        inf = mod.inference(**mod._get_inference_input(tensors), n_samples=1)
                        lib_g = (
                            inf["library_gene"]
                            if getattr(mod, "use_observed_lib_size", True) or inf.get("ql") is None
                            else torch.exp(inf["ql"].loc)
                        )
                        amb_idx = inf["rna_amb_index"]
                        log_lib_ratio = torch.log(lib_g.clamp_min(1.0)) - mod.rna_log_lib_med[amb_idx]
                        qc_rna = inf["qc_rna"]
                        c_eff = torch.exp(
                            (qc_rna.loc + 0.5 * qc_rna.scale.square() + alpha * log_lib_ratio).clamp(max=20.0)
                        )
                        c_parts.append(c_eff.reshape(-1).cpu().numpy())
                        amb_idx_parts.append(amb_idx.reshape(-1).cpu().numpy())
                c_hvg = np.concatenate(c_parts, axis=0)
                model_amb_idx = np.concatenate(amb_idx_parts, axis=0).astype(np.int64)
                if inverse is not None:
                    c_hvg = c_hvg[inverse]
                    model_amb_idx = model_amb_idx[inverse]

                if use_mass_ratio and model_prof is not None and wt_mass_in_genes is not None:
                    n_m_rows = int(mod.rna_profile.shape[0])
                    m_by_sample = bool(getattr(mod, "rna_ambient_by_sample", False))
                    m_batch_cats = [
                        _coerce_row_key(b)
                        for b in model.adata_manager.get_state_registry(REGISTRY_KEYS.BATCH_KEY).categorical_mapping
                    ]
                    m_sample_cats = [
                        _coerce_row_key(s)
                        for s in model.adata_manager.get_state_registry(REGISTRY_KEYS.SAMPLE_KEY).categorical_mapping
                    ]
                    m_mass_rows = WholeTranscriptomeDecoder._resolve_mass_in_genes(
                        model_prof,
                        batch_categories=m_batch_cats,
                        sample_categories=m_sample_cats,
                        by_sample=m_by_sample,
                        obs_df=model._get_obs_df(model.adata),
                        sample_key=model.sample_key,
                    )
                    if m_mass_rows.size != n_m_rows:
                        m_mass_rows = np.full(n_m_rows, float(np.mean(model_prof.mass_in_genes)), dtype=np.float64)
                    if not bool(valid.all()):
                        n_dropped = int((~valid).sum())
                        warnings.warn(
                            f"{n_dropped} registered HVG(s) from the parent model were dropped from "
                            "WholeTranscriptomeDecoder (e.g. by min_cells filtering); scaling whole-transcriptome "
                            "ambient burden by mass_HVG / mass_WT.",
                            UserWarning,
                            stacklevel=3,
                        )
                    m_hvg_cell = m_mass_rows[np.clip(model_amb_idx, 0, max(n_m_rows - 1, 0))]
                    m_full_cell = wt_mass_in_genes[np.clip(safe_g, 0, max(len(wt_mass_in_genes) - 1, 0))]
                    # Rescale HVG-space ambient burden back to full-transcriptome count scale using
                    # empty-droplet mass fractions (mass_HVG / mass_WT) so soup fractions stay calibrated.
                    mass_ratio = np.maximum(m_hvg_cell / np.maximum(m_full_cell, 1e-6), 1e-6)
                    c_full = c_hvg / mass_ratio
                else:
                    mass_hvg_in_full = np.maximum(amb_rates[:, full_idx[valid]].sum(axis=1), 1e-6)
                    c_full = c_hvg / mass_hvg_in_full[safe_g]
                return np.clip(c_full / np.maximum(lib_full, 1.0), 0.0, MAX_RHO).astype(np.float32)

        c_prior = np.exp(amb_log_tot)[safe_g]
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
        seed: int = 0,
        accelerator: str = "auto",
        device: str | int = "auto",
    ) -> WholeTranscriptomeDecoder:
        """Fit a :class:`WholeTranscriptomeDecoder` on frozen ``z`` from a trained :class:`~hdprovi.HDProVI`.

        Parameters
        ----------
        model
            Trained parent :class:`~hdprovi.HDProVI` model supplying frozen ``z`` latents and
            batch/sample metadata.
        adata_full
            Full-transcriptome ``AnnData`` or ``MuData`` containing raw RNA counts for all
            training cells in ``model.adata``. Never mutated.
        layer
            Optional RNA count layer inside ``adata_full``; ``None`` uses ``.X``.
        rna_modality
            Modality name containing RNA counts when ``adata_full`` is a ``MuData``.
        rna_ambient_profile
            Optional whole-transcriptome :class:`~hdprovi.RnaAmbientProfile` projected onto
            retained expressed genes to enable ambient-aware decoding.
        min_cells
            Minimum number of cells with nonzero counts required for a gene to be retained.
        epochs
            Maximum number of training epochs for the frozen-``z`` decoder.
        batch_size
            Minibatch size used during decoder fitting.
        seed
            Random seed controlling minibatch shuffling and PyTorch weight initialization.
        accelerator
            Compute accelerator (``"auto"``, ``"cpu"``, or ``"gpu"``).
        device
            Device index, or ``"auto"``.

        Returns
        -------
        :class:`WholeTranscriptomeDecoder`
            Fitted whole-transcriptome decoder ready for streaming :meth:`predict`.
        """
        model._check_if_trained(warn=False)
        if isinstance(min_cells, bool) or int(min_cells) < 0:
            raise ValueError(f"min_cells must be an integer >= 0; got {min_cells!r}.")
        if isinstance(epochs, bool) or int(epochs) < 1:
            raise ValueError(f"epochs must be an integer >= 1; got {epochs!r}.")
        if isinstance(batch_size, bool) or int(batch_size) < 1:
            raise ValueError(f"batch_size must be an integer >= 1; got {batch_size!r}.")
        setup_args_parent = model.adata_manager.registry.get("setup_args", {})
        unmodeled = [
            f"{k}={setup_args_parent[k]!r}"
            for k in ("categorical_covariate_keys", "continuous_covariate_keys", "size_factor_key")
            if setup_args_parent.get(k)
        ]
        if unmodeled:
            warnings.warn(
                f"WholeTranscriptomeDecoder conditions only on (z, batch) and observed library size; "
                f"parent HDProVI registered {', '.join(unmodeled)} which are not modeled explicitly by this decoder.",
                UserWarning,
                stacklevel=2,
            )
        lr = 3e-3
        n_hidden = 256
        eb_theta_prior_sd = 1.0
        patience = 8
        min_delta = 1e-3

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

        dev = _resolve_device(accelerator, device)
        parent_fork_devices = (
            [model.device] if getattr(model, "device", None) is not None and model.device.type == "cuda" else []
        )
        with torch.random.fork_rng(devices=parent_fork_devices):
            torch.manual_seed(int(seed))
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
        amb_sample_to_group: dict[str, str] | None = None
        rho_full: np.ndarray | None = None
        if rna_ambient_profile is not None:
            if not isinstance(rna_ambient_profile, RnaAmbientProfile):
                raise TypeError(
                    f"rna_ambient_profile must be an RnaAmbientProfile or None; got {type(rna_ambient_profile)}."
                )
            aligned_amb = rna_ambient_profile.project_to_genes(kept_genes, gene_ids=kept_ids)
            amb_rates, amb_log_tot, amb_by_sample, amb_sample_to_group = cls._resolve_ambient_arrays(
                aligned_amb,
                batch_categories=batch_cats,
                sample_categories=sample_cats,
                obs_df=model._get_obs_df(model.adata),
                sample_key=model.sample_key,
                batch_key=registered_batch_key,
            )
            wt_mass = cls._resolve_mass_in_genes(
                aligned_amb,
                batch_categories=batch_cats,
                sample_categories=sample_cats,
                by_sample=amb_by_sample,
                obs_df=model._get_obs_df(model.adata),
                sample_key=model.sample_key,
                sample_to_group=amb_sample_to_group,
            )
            group_codes = sample_codes if amb_by_sample else batch_codes
            with torch.random.fork_rng(devices=parent_fork_devices):
                torch.manual_seed(int(seed))
                rho_full = cls._estimate_rho_full(
                    model,
                    model.adata,
                    lib_full,
                    group_codes,
                    amb_rates,
                    amb_log_tot,
                    kept_genes,
                    gene_ids_full=kept_ids,
                    wt_mass_in_genes=wt_mass,
                )

        fork_devices = [dev] if dev.type == "cuda" else []
        rng = np.random.default_rng(int(seed))
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)

        # Permute cells once into contiguous CSR blocks so every minibatch is i.i.d. across
        # batches/donors while avoiding O(batch_size) random CSR row gathers each epoch.
        perm = rng.permutation(n_cells)
        use_val = n_cells >= 200 and int(epochs) > 10
        if use_val:
            n_val = max(min(int(0.1 * n_cells), 2048), min(256, n_cells // 5))
            val_idx = np.sort(perm[:n_val])
            tr_idx = perm[n_val:]
        else:
            val_idx = np.empty(0, dtype=np.int64)
            tr_idx = perm

        n_tr = int(tr_idx.size)
        x_tr_csr = x_csr[tr_idx].tocsr()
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

        z_tr = z_t[tr_idx]
        b_tr = b_t[tr_idx]
        lib_tr = lib_t[tr_idx]
        g_tr = g_t[tr_idx] if g_t is not None else None
        rho_tr = rho_t[tr_idx] if rho_t is not None else None

        if use_val:
            x_val_csr = x_csr[val_idx].tocsr()
            z_val = z_t[val_idx]
            b_val = b_t[val_idx]
            lib_val = lib_t[val_idx]
            g_val = g_t[val_idx] if g_t is not None else None
            rho_val = rho_t[val_idx] if rho_t is not None else None

        bsz = int(batch_size)
        blocks = [(s, min(s + bsz, n_tr)) for s in range(0, n_tr, bsz)]
        best_val = float("inf")
        best_state: dict[str, torch.Tensor] | None = None
        bad_ep = 0
        ep_done = 0
        early_stopped = False

        t0 = time.perf_counter()
        final_loss = float("nan")
        with torch.random.fork_rng(devices=fork_devices):
            torch.manual_seed(int(seed))
            dec = _FrozenZDecoderModule(
                n_latent=z.shape[1],
                n_batch=n_batch,
                n_genes=n_genes,
                n_hidden=int(n_hidden),
                eb_theta_prior_sd=eb_theta_prior_sd,
            ).to(dev)
            opt = torch.optim.AdamW(dec.parameters(), lr=float(lr), weight_decay=1e-4)
            for ep in range(1, int(epochs) + 1):
                ep_done = ep
                dec.train()
                ep_loss = 0.0
                ep_n = 0
                for bi in rng.permutation(len(blocks)):
                    s, e = blocks[int(bi)]
                    x_b = torch.as_tensor(x_tr_csr[s:e].toarray(), dtype=torch.float32, device=dev)
                    scale, theta = dec(z_tr[s:e], b_tr[s:e])
                    if amb_t is not None and rho_tr is not None and g_tr is not None:
                        rate = lib_tr[s:e] * torch.lerp(scale, amb_t[g_tr[s:e]], rho_tr[s:e])
                    else:
                        rate = lib_tr[s:e] * scale
                    nll = _zero_skip_nb_nll(x_b, rate, theta).mean()
                    if dec.eb_theta_prior_sd is not None:
                        mu_r = dec.px_r.mean()
                        nll = nll + 0.5 * ((dec.px_r - mu_r) / dec.eb_theta_prior_sd).square().sum() / float(n_tr)
                    opt.zero_grad(set_to_none=True)
                    nll.backward()
                    opt.step()
                    bs = e - s
                    ep_loss += float(nll.detach().item()) * bs
                    ep_n += bs
                final_loss = ep_loss / max(ep_n, 1)

                if use_val:
                    dec.eval()
                    vsum = 0.0
                    n_val_i = int(val_idx.size)
                    with torch.inference_mode():
                        for vs in range(0, n_val_i, bsz):
                            ve = min(vs + bsz, n_val_i)
                            xv = torch.as_tensor(x_val_csr[vs:ve].toarray(), dtype=torch.float32, device=dev)
                            v_scale, v_theta = dec(z_val[vs:ve], b_val[vs:ve])
                            if amb_t is not None and rho_val is not None and g_val is not None:
                                v_rate = lib_val[vs:ve] * torch.lerp(v_scale, amb_t[g_val[vs:ve]], rho_val[vs:ve])
                            else:
                                v_rate = lib_val[vs:ve] * v_scale
                            vsum += float(_zero_skip_nb_nll(xv, v_rate, v_theta).sum().item())
                    vnll = vsum / float(n_val_i)
                    if vnll < best_val - min_delta:
                        best_val = vnll
                        bad_ep = 0
                        best_state = {k: v.detach().cpu().clone() for k, v in dec.state_dict().items()}
                    else:
                        bad_ep += 1
                        if bad_ep >= patience:
                            early_stopped = True
                            break

        if best_state is not None:
            dec.load_state_dict(best_state)

        sec = time.perf_counter() - t0
        peak_mib = torch.cuda.max_memory_allocated(dev) / 2**20 if dev.type == "cuda" else 0.0
        dec.eval()

        model_rna = model.adata
        if hasattr(model_rna, "mod"):
            model_rna = model_rna.mod[model.adata_manager.registry["setup_args"]["modalities"]["rna_layer"]]
        model_genes = [str(g) for g in model_rna.var_names]

        summary: dict[str, float | int] = {
            "decoder_sec": round(sec, 2),
            "decoder_peak_mib": round(peak_mib, 1),
            "final_loss": round(final_loss, 4),
            "n_cells": int(n_cells),
            "n_genes": int(n_genes),
            "epochs": int(epochs),
            "epochs_trained": int(ep_done),
            "early_stopped": int(early_stopped),
        }
        if use_val and np.isfinite(best_val):
            summary["best_val_nll"] = round(best_val, 4)

        return cls(
            module=dec,
            gene_names=kept_genes,
            batch_categories=batch_cats,
            gene_ids=kept_ids,
            rna_ambient_profile=aligned_amb,
            ambient_by_sample=amb_by_sample,
            sample_categories=sample_cats,
            sample_to_group=amb_sample_to_group,
            model_gene_names=model_genes,
            training_summary=summary,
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
        compute_batch_corrected: bool = False,
        ref_batch: Any | None = None,
        normalization: Literal["counts", "scran_logcounts", "pf_log1p_pf", "log1p_cp10k"] = "counts",
        normalization_kwargs: dict[str, Any] | None = None,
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
        compute_batch_corrected
            When ``True``, includes ``bc_ratio`` (and ``bc_decoder`` under ``outputs="all"``).
            Also enabled automatically if ``"bc_ratio"`` or ``"bc_decoder"`` is named in ``outputs``.
        ref_batch
            Reference batch category for batch correction. ``None`` (default) uses the
            geometric mean across all registered batches.
        normalization
            Optional exact zero-preserving post-hoc normalization applied to the sparse
            count-scale readouts (``counts_denoised``, ``ambient_clean``, ``bc_ratio``):
            ``"counts"`` (default, raw count scale), ``"scran_logcounts"``,
            ``"pf_log1p_pf"``, or ``"log1p_cp10k"``. Raises ``ValueError`` if combined with
            dense expectation readouts (``outputs="all"``, ``posterior``, ``scale``,
            ``bc_decoder``).
        normalization_kwargs
            Optional keyword arguments forwarded to :func:`~hdprovi.normalize_sparse_counts`
            when ``normalization != "counts"`` (for example ``clusters``, ``size_factors``,
            ``target_sum``, or ``min_mean``).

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
        if normalization != "counts" and normalization not in SPARSE_NORMALIZATION_METHODS:
            raise ValueError(
                f"normalization must be 'counts' or one of {SPARSE_NORMALIZATION_METHODS}; got {normalization!r}."
            )
        lo_c, hi_c = DEFAULT_BC_RATIO_CLIP
        gate_ambient = True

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
        if normalization != "counts" and dense_keys:
            raise ValueError(
                f"normalization={normalization!r} applies only to sparse count-scale outputs "
                f"{sorted(_SPARSE_WT_OUTPUTS)}; remove dense outputs {dense_keys} or use normalization='counts'."
            )
        if (
            normalization != "counts"
            and genes is not None
            and not (normalization_kwargs and normalization_kwargs.get("size_factors") is not None)
        ):
            genes = [str(g) for g in genes]
            warnings.warn(
                f"normalization={normalization!r} with a gene subset ({len(genes)} genes) estimates "
                "cell library sums / size factors over the requested subset only; pass full-transcriptome "
                "size_factors via normalization_kwargs={'size_factors': ...} for whole-transcriptome scaling.",
                UserWarning,
                stacklevel=2,
            )
        need_bc_ratio = "bc_ratio" in req_set
        need_bc_decoder = "bc_decoder" in req_set
        need_any_bc = need_bc_ratio or need_bc_decoder

        rna_ad = _extract_rna_adata(adata_full, rna_modality)
        obs_names = pd.Index(rna_ad.obs_names.astype(str))
        if not obs_names.is_unique:
            raise ValueError("adata_full.obs_names must be unique.")
        raw_mat = rna_ad.X if layer is None else rna_ad.layers[layer]
        validate_count_matrix(raw_mat, name="adata_full RNA")
        x_full_raw = _to_csr_f32(raw_mat)

        # Align columns of adata_full to decoder gene_names (matching by gene_ids if both have them)
        use_ids = self.gene_ids is not None and "gene_ids" in rna_ad.var.columns
        if use_ids:
            ad_ids = pd.Index(rna_ad.var["gene_ids"].astype(str))
            if not ad_ids.is_unique:
                raise ValueError("adata_full.var['gene_ids'] must be unique.")
            col_pos = ad_ids.get_indexer(self.gene_ids)
        else:
            ad_names = pd.Index(rna_ad.var_names.astype(str))
            if not ad_names.is_unique:
                raise ValueError("adata_full.var_names must be unique; call var_names_make_unique() first.")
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

        if need_any_bc and ref_batch is not None:
            key_rb = _coerce_row_key(ref_batch)
            if key_rb not in self.batch_categories:
                raise ValueError(f"ref_batch={ref_batch!r} is not in batch_categories={self.batch_categories}.")

        if n_cells == 0:
            if z is not None:
                z_empty = np.asarray(z, dtype=np.float32)
                if z_empty.shape != (0, self.n_latent):
                    raise ValueError(f"z has shape {z_empty.shape}; expected (0, {self.n_latent}).")
            result_empty: dict[str, Any] = {}
            for k in sparse_keys:
                empty_csr = sp.csr_matrix((0, len(out_genes)), dtype=np.float32)
                result_empty[k] = (
                    empty_csr
                    if return_sparse
                    else pd.DataFrame(
                        np.empty((0, len(out_genes)), dtype=np.float32), index=obs_names, columns=out_genes
                    )
                )
            for k in dense_keys:
                result_empty[k] = pd.DataFrame(
                    np.empty((0, len(out_genes)), dtype=np.float32), index=obs_names, columns=out_genes
                )
            theta_vals = torch.exp(self.module.px_r.detach().clamp(-6.0, 6.0))[gene_idx].cpu().numpy()
            result_empty["theta"] = pd.Series(theta_vals, index=pd.Index(out_genes, name="gene"), name="theta_cell")
            result_empty["obs_names"] = obs_names
            result_empty["var_names"] = pd.Index(out_genes, name="gene")
            return result_empty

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
        rho_indices: np.ndarray | None = None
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
                pos_in_model = model_obs.get_indexer(obs_names) if model_obs.is_unique else np.full(n_cells, -1)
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
                    adata_for_rho = resolved_model.adata
                    rho_indices = pos_in_model
                else:
                    hvg_input = _subset_adata_for_model(
                        adata_full, resolved_model, layer=layer, rna_modality=rna_modality
                    )
                    val_ad = resolved_model._validate_anndata(hvg_input)
                    z_arr = resolved_model.get_latent_representation(val_ad, give_mean=True, give_z=True)
                    mgr = resolved_model.get_anndata_manager(val_ad)
                    b_arr = np.asarray(mgr.get_from_registry(REGISTRY_KEYS.BATCH_KEY), dtype=np.int64).ravel()
                    s_arr = np.asarray(mgr.get_from_registry(REGISTRY_KEYS.SAMPLE_KEY), dtype=np.int64).ravel()
                    adata_for_rho = val_ad
            # Map model batch codes by category name into self.batch_categories order.
            model_b_cats = [
                _coerce_row_key(b)
                for b in resolved_model.adata_manager.get_state_registry(REGISTRY_KEYS.BATCH_KEY).categorical_mapping
            ]
            wt_b_cats = [_coerce_row_key(b) for b in self.batch_categories]
            if model_b_cats != wt_b_cats:
                wt_b_map = {b: i for i, b in enumerate(wt_b_cats)}
                unknown_b = [model_b_cats[int(c)] for c in np.unique(b_arr) if model_b_cats[int(c)] not in wt_b_map]
                if unknown_b:
                    raise ValueError(
                        f"Batch category(ies) {unknown_b} from model are absent from WholeTranscriptomeDecoder "
                        f"batch_categories={self.batch_categories}."
                    )
                b_lookup = np.array([wt_b_map.get(b, -1) for b in model_b_cats], dtype=np.int64)
                b_arr = b_lookup[b_arr]
        else:
            z_arr = np.asarray(z, dtype=np.float32)
            if z_arr.shape != (n_cells, self.n_latent):
                raise ValueError(f"z has shape {z_arr.shape}; expected ({n_cells}, {self.n_latent}).")
            if batch_codes is None:
                if self.n_batch > 1:
                    raise ValueError(
                        f"batch_codes is required when passing explicit `z` to a multi-batch "
                        f"WholeTranscriptomeDecoder (n_batch={self.n_batch})."
                    )
                b_arr = np.zeros(n_cells, dtype=np.int64)
            else:
                b_arr = np.asarray(batch_codes, dtype=np.int64).ravel()
            s_arr = None if sample_codes is None else np.asarray(sample_codes, dtype=np.int64).ravel()
            if s_arr is not None:
                if s_arr.shape != (n_cells,):
                    raise ValueError(f"sample_codes has shape {s_arr.shape}; expected ({n_cells},).")
                if s_arr.size and int(s_arr.min()) < 0:
                    raise ValueError("sample_codes must be non-negative.")
            adata_for_rho = None

        if b_arr.shape != (n_cells,):
            raise ValueError(f"batch_codes has shape {b_arr.shape}; expected ({n_cells},).")
        if b_arr.size and (int(b_arr.min()) < 0 or int(b_arr.max()) >= self.n_batch):
            raise ValueError(f"batch_codes out of bounds for n_batch={self.n_batch}.")

        # Without rna_ambient_profile, counts_denoised and ambient_clean are raw counts unchanged: warn & skip forward.
        if self.rna_ambient_profile is None and req_set <= {"counts_denoised", "ambient_clean"}:
            warnings.warn(
                "WholeTranscriptomeDecoder was fitted without rna_ambient_profile; requesting only "
                f"{sorted(req_set)} returns raw counts unchanged. Pass outputs='all' or "
                "compute_batch_corrected=True (or fit with rna_ambient_profile) for denoised readouts.",
                UserWarning,
                stacklevel=2,
            )
            raw_sub = x_csr[:, gene_idx].tocsr() if is_subset else x_csr.copy()
            raw_sub.eliminate_zeros()
            if normalization != "counts":
                raw_sub = normalize_sparse_counts(raw_sub, method=normalization, **(normalization_kwargs or {}))
            result_noop: dict[str, Any] = {}
            for k in sparse_keys:
                if return_sparse:
                    result_noop[k] = raw_sub.copy()
                else:
                    result_noop[k] = pd.DataFrame(raw_sub.toarray(), index=obs_names, columns=out_genes)
            theta_vals = torch.exp(self.module.px_r.detach().clamp(-6.0, 6.0))[gene_idx].cpu().numpy()
            result_noop["theta"] = pd.Series(theta_vals, index=pd.Index(out_genes, name="gene"), name="theta_cell")
            result_noop["obs_names"] = obs_names
            result_noop["var_names"] = pd.Index(out_genes, name="gene")
            return result_noop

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
            wt_sample_cats = self.sample_categories or self.batch_categories
            amb_rates, amb_log_tot, amb_by_sample, resolved_s2g = self._resolve_ambient_arrays(
                self.rna_ambient_profile,
                batch_categories=self.batch_categories,
                sample_categories=wt_sample_cats,
                obs_df=obs_df,
                sample_key=resolved_model.sample_key if resolved_model is not None else None,
                batch_key=reg_bkey,
                allow_missing_samples=True,
                expected_by_sample=self.ambient_by_sample,
                sample_to_group=self.sample_to_group,
            )
            wt_mass = self._resolve_mass_in_genes(
                self.rna_ambient_profile,
                batch_categories=self.batch_categories,
                sample_categories=wt_sample_cats,
                by_sample=amb_by_sample,
                obs_df=obs_df,
                sample_key=resolved_model.sample_key if resolved_model is not None else None,
                sample_to_group=resolved_s2g,
            )
            if amb_by_sample:
                if z is not None and s_arr is None:
                    if len(wt_sample_cats) > 1:
                        raise ValueError(
                            "sample_codes is required when passing explicit `z` to a "
                            "WholeTranscriptomeDecoder with a multi-sample sample-indexed "
                            f"rna_ambient_profile ({len(wt_sample_cats)} samples)."
                        )
                    s_arr = np.zeros(n_cells, dtype=np.int64)
                if s_arr is None:
                    raise RuntimeError("Internal error: sample_codes could not be resolved for sample-indexed ambient.")
                if s_arr.shape != (n_cells,):
                    raise ValueError(f"sample_codes has shape {s_arr.shape}; expected ({n_cells},).")
                if s_arr.size and int(s_arr.min()) < 0:
                    raise ValueError("sample_codes must be non-negative.")
                # Append one mean-reference fallback row so mapped query / unseen samples never trigger IndexError.
                n_known = int(amb_rates.shape[0])
                mean_rate = amb_rates.mean(axis=0, keepdims=True)
                mean_rate = mean_rate / np.maximum(mean_rate.sum(axis=1, keepdims=True), 1e-12)
                amb_rates = np.vstack([amb_rates, mean_rate.astype(np.float32)])
                amb_log_tot = np.concatenate([amb_log_tot, np.array([float(np.mean(amb_log_tot))], dtype=np.float32)])
                wt_mass = np.concatenate([wt_mass, np.array([float(np.mean(wt_mass))], dtype=np.float64)])
                if resolved_model is not None and z is None:
                    model_s_cats = [
                        _coerce_row_key(s)
                        for s in resolved_model.adata_manager.get_state_registry(
                            REGISTRY_KEYS.SAMPLE_KEY
                        ).categorical_mapping
                    ]
                    wt_s_map = {_coerce_row_key(s): i for i, s in enumerate(wt_sample_cats)}
                    row_lookup = np.array([wt_s_map.get(s, n_known) for s in model_s_cats], dtype=np.int64)
                    g_arr = np.where(
                        (s_arr >= 0) & (s_arr < row_lookup.size),
                        row_lookup[np.clip(s_arr, 0, max(row_lookup.size - 1, 0))],
                        n_known,
                    )
                else:
                    g_arr = np.where(s_arr < n_known, s_arr, n_known)
            else:
                g_arr = b_arr
            if resolved_model is not None and adata_for_rho is not None:
                rho_full = self._estimate_rho_full(
                    resolved_model,
                    adata_for_rho,
                    lib_full,
                    g_arr,
                    amb_rates,
                    amb_log_tot,
                    self.gene_names,
                    gene_ids_full=self.gene_ids,
                    wt_mass_in_genes=wt_mass,
                    indices=rho_indices,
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
                if len(ref_batches) == 1 and bool((bt_b == ref_batches[0]).all().item()):
                    scale_ref_all = scale_all
                else:
                    log_ref_all = torch.zeros_like(scale_all)
                    for b_ref in ref_batches:
                        s_ref_b, _ = self.module(z_b, torch.full_like(bt_b, b_ref))
                        log_ref_all = log_ref_all + torch.log(s_ref_b.clamp_min(1e-10))
                    scale_ref_all = torch.exp(log_ref_all / len(ref_batches))
                    scale_ref_all = scale_ref_all / scale_ref_all.sum(dim=-1, keepdim=True).clamp_min(1e-12)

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
        norm_kw = dict(normalization_kwargs or {})
        for k, blocks in sparse_buf.items():
            mat_csr = sp.vstack(blocks, format="csr")
            mat_csr.eliminate_zeros()
            if normalization != "counts":
                mat_csr = normalize_sparse_counts(mat_csr, method=normalization, **norm_kw)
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
            "sample_to_group": self.sample_to_group,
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
        expected_has_amb = bool(meta.get("has_rna_ambient_profile", False))
        if expected_has_amb and not amb_path.exists():
            raise FileNotFoundError(
                f"wt_decoder_meta.json declares has_rna_ambient_profile=True, but {amb_path} is missing."
            )
        if not expected_has_amb and amb_path.exists():
            raise ValueError(
                f"wt_decoder_meta.json declares has_rna_ambient_profile=False, but stale {amb_path} exists."
            )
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
            sample_to_group=meta.get("sample_to_group"),
            model_gene_names=meta.get("model_gene_names"),
            training_summary=meta.get("training_summary"),
            parent_model=parent_model,
        )


__all__ = ["WholeTranscriptomeDecoder"]
