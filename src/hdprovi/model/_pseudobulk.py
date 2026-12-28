"""Noise-aware pseudobulk bridge for frequentist count-based DE (PyDESeq2, edgeR, dreamlet)."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
import torch
from anndata import AnnData
from scipy import sparse
from scvi import REGISTRY_KEYS

from hdprovi._contracts import take_matrix_rows

if TYPE_CHECKING:
    from hdprovi.model._hdprovi import HDProVI


def _as_dense(matrix: Any) -> np.ndarray:
    if sparse.issparse(matrix):
        return np.asarray(matrix.toarray(), dtype=np.float64)
    if isinstance(matrix, pd.DataFrame):
        return matrix.to_numpy(dtype=np.float64)
    if hasattr(matrix, "toarray"):
        return np.asarray(matrix.toarray(), dtype=np.float64)
    return np.asarray(matrix, dtype=np.float64)


@torch.inference_mode()
def _cell_nuisance_summaries(model: HDProVI, adata: Any, *, batch_size: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """Return per-cell ``(log_ambient_burden, mean_nonspecific_h)`` posterior means."""
    n_obs = int(adata.n_obs)
    mode = getattr(model.module, "protein_noise_model", "totalvi")
    if mode == "totalvi" or not hasattr(model.module, "nuisance_encoder"):
        return np.zeros(n_obs, dtype=np.float64), np.zeros(n_obs, dtype=np.float64)

    was_training = model.module.training
    model.module.eval()
    loader = model._make_data_loader(adata=adata, batch_size=batch_size, shuffle=False)
    log_c_parts: list[np.ndarray] = []
    h_parts: list[np.ndarray] = []
    try:
        for tensors in loader:
            tensors = {k: v.to(model.device) if isinstance(v, torch.Tensor) else v for k, v in tensors.items()}
            inf_out = model.module.inference(**model.module._get_inference_input(tensors))
            qc = inf_out.get("qc")
            qh = inf_out.get("qh")
            bsz = int(tensors[REGISTRY_KEYS.X_KEY].shape[0])
            if qc is not None:
                lc = qc.loc.reshape(bsz).detach().cpu().numpy().astype(np.float64)
                cell_mask = inf_out.get("cell_protein_mask")
                if cell_mask is not None:
                    has_prot = cell_mask.any(dim=-1).detach().cpu().numpy().reshape(bsz)
                    lc = np.where(has_prot, lc, np.nan)
                log_c_parts.append(lc)
            else:
                log_c_parts.append(np.full(bsz, np.nan, dtype=np.float64))
            if qh is not None:
                hv = qh.loc.mean(dim=-1).reshape(bsz).detach().cpu().numpy().astype(np.float64)
                cell_mask = inf_out.get("cell_protein_mask")
                iso_mask = getattr(model.module, "isotype_mask", None)
                if cell_mask is not None and iso_mask is not None:
                    has_iso = (cell_mask & iso_mask.unsqueeze(0)).any(dim=-1).detach().cpu().numpy().reshape(bsz)
                    hv = np.where(has_iso, hv, np.nan)
                h_parts.append(hv)
            else:
                h_parts.append(np.full(bsz, np.nan, dtype=np.float64))
    finally:
        if was_training:
            model.module.train()
    return np.concatenate(log_c_parts, axis=0), np.concatenate(h_parts, axis=0)


def export_pseudobulk(
    model: HDProVI,
    adata: AnnData | Any | None = None,
    *,
    cell_type_key: str,
    sample_key: str | None = None,
    min_cells: int = 10,
    protein_gate_threshold: float = 0.5,
    protein_key: Literal["native_posterior", "native"] = "native_posterior",
    n_draws: int = 10,
    batch_size: int = 256,
    as_mudata: bool = False,
) -> dict[str, Any]:
    """Export sample-level pseudobulk objects per ``cell_type_key`` level with noise-aware protein summaries.

    .. warning::
        Raw RNA counts in ``.X`` / ``.layers["counts"]`` can be tested directly with
        ``edgeR``, ``PyDESeq2``, or ``dreamlet``. For **protein** frequentist count-GLM
        p-values, fit the GLM to ``obsm["protein_raw"]`` with ``batch`` and
        ``obs["mean_log_ambient_burden"]`` in the design formula, and use
        ``obsm["protein_native"]`` / ``obsm["protein_background"]`` for ambient-clean
        effect sizes and soup filtering. Treating rounded ``obsm["protein_native"]``
        directly as raw Negative Binomial counts inflates null false-positive rates
        (28% vs. 4% across 50 random 10-vs-10 Mulè CD4 T-cell splits under unadjusted
        ``edgeR`` QL) because joint neural denoising and per-batch background subtraction
        compress within-batch count dispersion.

    Parameters
    ----------
    model
        A trained :class:`~hdprovi.HDProVI` instance.
    adata
        Optional AnnData or MuData (defaults to ``model.adata``).
    cell_type_key
        Cell-level column (for example ``"cell_type"``) defining pseudobulk strata.
    sample_key
        Sample identifier column (defaults to ``model.sample_key``).
    min_cells
        Minimum number of cells required for a ``(sample, group)`` pseudobulk row to be
        retained. Dropped samples are recorded in ``uns["dropped_samples"]``.
    protein_gate_threshold
        Posterior positivity threshold for ``protein_gated`` positive-cell fractions.
    protein_key
        Which decomposition output to aggregate into ``protein_native`` and
        ``protein_native_mean``: ``"native_posterior"`` (default, Bayes posterior
        ``P(fg | y) * native_mean``) or ``"native"`` (prior foreground expectation).
    n_draws
        MC draws for :meth:`~hdprovi.HDProVI.get_protein_noise_decomposition`.
    batch_size
        Minibatch size for decomposition and nuisance extraction.
    as_mudata
        If ``False`` (default), return ``dict[str, AnnData]`` with raw RNA counts in ``X``
        and ``layers["counts"]``, and protein DataFrames in ``obsm["protein_raw"]``,
        ``obsm["protein_native"]``, ``obsm["protein_native_mean"]``, ``obsm["protein_background"]``,
        and ``obsm["protein_gated"]``. If ``True``, return ``dict[str, MuData]`` with ``"rna"``
        and ``"protein"`` modalities.

    Returns
    -------
    dict[str, AnnData | MuData]
        Mapping from each ``cell_type_key`` level to its pseudobulk object.
    """
    model._check_if_trained(warn=False)
    if min_cells < 1:
        raise ValueError("min_cells must be >= 1.")
    if protein_key not in ("native_posterior", "native"):
        raise ValueError(f"protein_key must be 'native_posterior' or 'native'; got {protein_key!r}.")

    target = model._validate_anndata(adata)
    s_key = model.sample_key if sample_key is None else sample_key
    obs_df = model._get_obs_df(target)
    if cell_type_key not in obs_df.columns:
        raise KeyError(f"cell_type_key={cell_type_key!r} is absent from obs.")
    if s_key not in obs_df.columns:
        raise KeyError(f"sample_key={s_key!r} is absent from obs.")
    if obs_df[cell_type_key].isna().any():
        raise ValueError(f"cell_type_key={cell_type_key!r} contains missing values.")
    if obs_df[s_key].isna().any():
        raise ValueError(f"sample_key={s_key!r} contains missing values.")

    manager = model.get_anndata_manager(target, required=True)
    rna_raw = manager.get_from_registry(REGISTRY_KEYS.X_KEY)
    gene_names = [str(g) for g in manager.get_state_registry(REGISTRY_KEYS.X_KEY).column_names]

    prot_raw_full = _as_dense(manager.get_from_registry(REGISTRY_KEYS.PROTEIN_EXP_KEY))
    prot_all_names = [str(n) for n in manager.get_state_registry(REGISTRY_KEYS.PROTEIN_EXP_KEY).column_names]

    decomp = model.get_protein_noise_decomposition(
        target,
        n_draws=n_draws,
        batch_size=batch_size,
        impute_unmeasured=False,
    )
    bio_prot_names = [str(p) for p in decomp[protein_key].columns]
    bio_col_idx = [prot_all_names.index(p) for p in bio_prot_names]
    prot_raw = prot_raw_full[:, bio_col_idx]
    prot_native = decomp[protein_key].to_numpy(dtype=np.float64)
    prot_ambient = decomp["ambient"].to_numpy(dtype=np.float64)
    prot_nonspecific = decomp["nonspecific"].to_numpy(dtype=np.float64)
    prot_bg = prot_ambient + prot_nonspecific
    prot_observed = decomp["observed"].to_numpy(dtype=np.float64)
    prot_pos_prob = decomp["positive_probability"].to_numpy(dtype=np.float64)

    log_c_cells, h_cells = _cell_nuisance_summaries(model, target, batch_size=batch_size)

    # Identify sample-constant metadata columns to carry over to pseudobulk .obs
    sample_vals = obs_df[s_key].astype(str).to_numpy()
    group_vals = obs_df[cell_type_key].astype(str).to_numpy()
    if sample_key is None or sample_key == model.sample_key:
        sample_order = [str(s) for s in model.sample_order]
    else:
        sample_order = list(dict.fromkeys(sample_vals.tolist()))

    computed_cols = ["n_cells", "mean_log_ambient_burden", "mean_nonspecific_h", "ambient_fraction"]
    constant_cols: list[str] = []
    for col in obs_df.columns:
        if col in {s_key, cell_type_key} or str(col).startswith("_"):
            continue
        nunique = obs_df.groupby(s_key, observed=True, dropna=False)[col].nunique(dropna=False)
        if bool((nunique == 1).all()):
            constant_cols.append(str(col))
    clashing = [col for col in constant_cols if col in computed_cols]
    if clashing:
        warnings.warn(
            f"obs columns {clashing} share names with computed pseudobulk columns and are not carried "
            "over; rename them to keep them.",
            UserWarning,
            stacklevel=2,
        )
        constant_cols = [col for col in constant_cols if col not in computed_cols]
    sample_meta = (
        obs_df[[s_key, *constant_cols]]
        .assign(**{s_key: obs_df[s_key].astype(str)})
        .drop_duplicates(subset=[s_key])
        .set_index(s_key)
    )

    out: dict[str, Any] = {}
    mudata_mod = None
    if as_mudata:
        import mudata as md

        mudata_mod = md

    for grp in sorted(set(group_vals.tolist())):
        grp_mask = group_vals == grp
        kept_samples: list[str] = []
        dropped_samples: list[str] = []
        rna_rows: list[np.ndarray] = []
        prot_raw_rows: list[np.ndarray] = []
        prot_nat_rows: list[np.ndarray] = []
        prot_nat_mean_rows: list[np.ndarray] = []
        prot_bg_rows: list[np.ndarray] = []
        prot_gated_rows: list[np.ndarray] = []
        obs_rows: list[dict[str, Any]] = []

        for sid in sample_order:
            cell_m = grp_mask & (sample_vals == sid)
            n_c = int(cell_m.sum())
            if n_c < min_cells:
                dropped_samples.append(sid)
                continue
            kept_samples.append(sid)
            if sparse.issparse(rna_raw):
                rna_sum = np.asarray(rna_raw[cell_m].sum(axis=0), dtype=np.float64).reshape(-1)
            else:
                cell_idx = np.flatnonzero(cell_m)
                sub_rna = take_matrix_rows(rna_raw, cell_idx)
                rna_sum = np.asarray(sub_rna.sum(axis=0), dtype=np.float64).reshape(-1)
            rna_rows.append(rna_sum)

            nat_sub = prot_native[cell_m]
            raw_sub = prot_raw[cell_m]
            amb_sub = prot_ambient[cell_m]
            bg_sub = prot_bg[cell_m]
            obs_sub = prot_observed[cell_m]
            pos_sub = prot_pos_prob[cell_m]

            measured_col = np.isfinite(nat_sub).any(axis=0)
            valid_nat_cnt = np.isfinite(nat_sub).sum(axis=0)
            p_raw_sum = np.where(measured_col, np.nansum(np.where(np.isfinite(nat_sub), raw_sub, 0.0), axis=0), np.nan)
            p_nat_sum = np.where(measured_col, np.nansum(nat_sub, axis=0), np.nan)
            p_bg_sum = np.where(measured_col, np.nansum(np.where(np.isfinite(nat_sub), bg_sub, 0.0), axis=0), np.nan)
            with np.errstate(invalid="ignore"):
                p_nat_mean = np.where(measured_col, p_nat_sum / np.maximum(valid_nat_cnt, 1), np.nan)
                valid_pos = np.isfinite(pos_sub)
                p_gated = np.where(
                    valid_pos.any(axis=0),
                    np.sum((pos_sub >= protein_gate_threshold) & valid_pos, axis=0)
                    / np.maximum(valid_pos.sum(axis=0), 1),
                    np.nan,
                )

            prot_raw_rows.append(p_raw_sum)
            prot_nat_rows.append(p_nat_sum)
            prot_nat_mean_rows.append(p_nat_mean)
            prot_bg_rows.append(p_bg_sum)
            prot_gated_rows.append(p_gated)

            valid_amb = np.isfinite(amb_sub) & np.isfinite(obs_sub)
            amb_tot = float(np.sum(amb_sub[valid_amb])) if valid_amb.any() else float("nan")
            obs_tot = float(np.sum(obs_sub[valid_amb])) if valid_amb.any() else float("nan")
            amb_frac = amb_tot / max(obs_tot, 1e-12) if np.isfinite(amb_tot) else float("nan")

            lc_sub = log_c_cells[cell_m]
            h_sub = h_cells[cell_m]
            mean_lc = float(np.nanmean(lc_sub)) if np.isfinite(lc_sub).any() else float("nan")
            mean_h = float(np.nanmean(h_sub)) if np.isfinite(h_sub).any() else float("nan")

            row_meta: dict[str, Any] = {
                s_key: sid,
                cell_type_key: grp,
                "n_cells": n_c,
                "mean_log_ambient_burden": mean_lc,
                "mean_nonspecific_h": mean_h,
                "ambient_fraction": amb_frac,
            }
            if sid in sample_meta.index:
                for col in constant_cols:
                    row_meta[col] = sample_meta.loc[sid, col]
            obs_rows.append(row_meta)

        if kept_samples:
            pb_obs = pd.DataFrame(obs_rows, index=pd.Index(kept_samples, dtype=str))
            rna_stack = np.vstack(rna_rows).astype(np.float64)
            if np.all(np.isfinite(rna_stack)) and np.all(np.abs(rna_stack - np.rint(rna_stack)) <= 1e-6):
                rna_mat: np.ndarray = np.rint(rna_stack).astype(np.int64)
            else:
                rna_mat = rna_stack
            p_raw_df = pd.DataFrame(np.vstack(prot_raw_rows), index=pb_obs.index, columns=bio_prot_names)
            p_nat_df = pd.DataFrame(np.vstack(prot_nat_rows), index=pb_obs.index, columns=bio_prot_names)
            p_nat_mean_df = pd.DataFrame(np.vstack(prot_nat_mean_rows), index=pb_obs.index, columns=bio_prot_names)
            p_bg_df = pd.DataFrame(np.vstack(prot_bg_rows), index=pb_obs.index, columns=bio_prot_names)
            p_gated_df = pd.DataFrame(np.vstack(prot_gated_rows), index=pb_obs.index, columns=bio_prot_names)
        else:
            empty_idx = pd.Index([], dtype=str)
            pb_obs = pd.DataFrame(index=empty_idx, columns=[s_key, cell_type_key, *computed_cols, *constant_cols])
            rna_mat = np.zeros((0, len(gene_names)), dtype=np.int64)
            p_raw_df = pd.DataFrame(index=empty_idx, columns=bio_prot_names)
            p_nat_df = pd.DataFrame(index=empty_idx, columns=bio_prot_names)
            p_nat_mean_df = pd.DataFrame(index=empty_idx, columns=bio_prot_names)
            p_bg_df = pd.DataFrame(index=empty_idx, columns=bio_prot_names)
            p_gated_df = pd.DataFrame(index=empty_idx, columns=bio_prot_names)

        pb_rna = AnnData(
            X=rna_mat.copy(),
            obs=pb_obs.copy(),
            var=pd.DataFrame(index=pd.Index(gene_names, name="gene")),
        )
        pb_rna.layers["counts"] = rna_mat.copy()
        pb_rna.obsm["protein_raw"] = p_raw_df
        pb_rna.obsm["protein_native"] = p_nat_df
        pb_rna.obsm["protein_native_mean"] = p_nat_mean_df
        pb_rna.obsm["protein_background"] = p_bg_df
        pb_rna.obsm["protein_gated"] = p_gated_df
        pb_rna.uns["dropped_samples"] = dropped_samples
        pb_rna.uns["cell_type_key"] = cell_type_key
        pb_rna.uns["group"] = grp
        pb_rna.uns["min_cells"] = int(min_cells)
        pb_rna.uns["protein_key"] = protein_key
        pb_rna.uns["protein_noise_model"] = getattr(model.module, "protein_noise_model", "totalvi")

        if as_mudata and mudata_mod is not None:
            pb_prot = AnnData(
                X=p_raw_df.to_numpy(dtype=np.float32),
                obs=pb_obs.copy(),
                var=pd.DataFrame(index=pd.Index(bio_prot_names, name="protein")),
            )
            pb_prot.layers["raw"] = p_raw_df.to_numpy(dtype=np.float32)
            pb_prot.layers["native"] = p_nat_df.to_numpy(dtype=np.float32)
            pb_prot.layers["native_mean"] = p_nat_mean_df.to_numpy(dtype=np.float32)
            pb_prot.layers["background"] = p_bg_df.to_numpy(dtype=np.float32)
            pb_prot.layers["gated"] = p_gated_df.to_numpy(dtype=np.float32)
            mdata_pb = mudata_mod.MuData({"rna": pb_rna, "protein": pb_prot})
            mdata_pb.obs = pb_obs.copy()
            mdata_pb.uns["dropped_samples"] = dropped_samples
            out[grp] = mdata_pb
        else:
            out[grp] = pb_rna

    return out
