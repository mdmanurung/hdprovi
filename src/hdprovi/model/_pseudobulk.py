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

from hdprovi._contracts import _as_dense_block, take_matrix_rows, validate_count_matrix
from hdprovi._exceptions import FeatureMismatchError
from hdprovi.module._components import _eval_mode, _move_tensors_to_device

if TYPE_CHECKING:
    from hdprovi.model._hdprovi import HDProVI
    from hdprovi.model._whole_transcriptome import WholeTranscriptomeDecoder


def _aggregate_matrix_rows(indicator_csr: sparse.csr_matrix, matrix: Any) -> np.ndarray:
    """Aggregate rows of ``matrix`` in ``O(nnz)`` via a single ``indicator_csr @ matrix`` product."""
    n_rows = int(indicator_csr.shape[0])
    n_cols = int(matrix.shape[1])
    if n_rows == 0:
        return np.zeros((0, n_cols), dtype=np.float64)
    if sparse.issparse(matrix):
        res = indicator_csr @ matrix
        return np.asarray(res.toarray() if sparse.issparse(res) else res, dtype=np.float64)
    if isinstance(matrix, pd.DataFrame):
        return np.asarray(indicator_csr @ matrix.to_numpy(dtype=np.float64), dtype=np.float64)
    if isinstance(matrix, np.ndarray):
        return np.asarray(indicator_csr @ np.asarray(matrix, dtype=np.float64), dtype=np.float64)
    # Chunked fallback for backed HDF5 datasets so memory stays bounded.
    n_obs = int(matrix.shape[0])
    out = np.zeros((n_rows, n_cols), dtype=np.float64)
    for start in range(0, n_obs, 4096):
        end = min(start + 4096, n_obs)
        idx = np.arange(start, end)
        sub = np.asarray(take_matrix_rows(matrix, idx), dtype=np.float64)
        out += indicator_csr[:, start:end] @ sub
    return out


@torch.inference_mode()
def _cell_nuisance_summaries(
    model: HDProVI,
    adata: Any,
    *,
    batch_size: int = 256,
    indicator_csr: sparse.csr_matrix | None = None,
    aggregate_rna_ambient: bool = False,
    n_draws: int = 10,
) -> dict[str, np.ndarray | None]:
    """Return per-cell protein/RNA nuisance summaries and optional aggregated RNA ambient counts."""
    n_obs = int(adata.n_obs)
    mode = getattr(model.module, "protein_noise_model", "totalvi")
    has_prot_nuis = mode != "totalvi" and hasattr(model.module, "nuisance_encoder")
    has_rna_amb = bool(getattr(model.module, "rna_ambient", False))
    n_rows = int(indicator_csr.shape[0]) if indicator_csr is not None else 0
    do_rna_agg = has_rna_amb and aggregate_rna_ambient and indicator_csr is not None and n_rows > 0

    if not has_prot_nuis and not has_rna_amb:
        return {
            "log_c": np.full(n_obs, np.nan, dtype=np.float64),
            "h": np.full(n_obs, np.nan, dtype=np.float64),
            "log_c_rna": None,
            "rho_rna": None,
            "lib_rna": None,
            "rna_ambient_clean_pb": None,
            "rna_counts_denoised_pb": None,
        }

    n_genes = int(model.summary_stats.n_vars)
    rna_clean_pb = np.zeros((n_rows, n_genes), dtype=np.float64) if do_rna_agg else None
    rna_den_pb = np.zeros((n_rows, n_genes), dtype=np.float64) if do_rna_agg else None

    loader = model._make_data_loader(adata=adata, batch_size=batch_size, shuffle=False)
    log_c_parts: list[np.ndarray] = []
    h_parts: list[np.ndarray] = []
    log_c_rna_parts: list[np.ndarray] = []
    rho_parts: list[np.ndarray] = []
    lib_parts: list[np.ndarray] = []
    devices = [model.device] if model.device.type == "cuda" else []
    n_mc = int(n_draws) if do_rna_agg else 1
    offset = 0
    with _eval_mode(model.module), torch.random.fork_rng(devices=devices):
        if do_rna_agg:
            torch.manual_seed(0)
        alpha = torch.sigmoid(model.module.rna_rt_alpha_logit) if has_rna_amb else None
        for tensors in loader:
            tensors = _move_tensors_to_device(tensors, model.device)
            inf_out = model.module.inference(**model.module._get_inference_input(tensors), n_samples=n_mc)
            bsz = int(tensors[REGISTRY_KEYS.X_KEY].shape[0])
            if has_prot_nuis:
                qc = inf_out.get("qc")
                qh = inf_out.get("qh")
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
            else:
                log_c_parts.append(np.full(bsz, np.nan, dtype=np.float64))
                h_parts.append(np.full(bsz, np.nan, dtype=np.float64))

            if has_rna_amb:
                x = tensors[REGISTRY_KEYS.X_KEY].float()
                lib_b = x.sum(dim=-1, keepdim=True)
                lib_g = (
                    inf_out["library_gene"]
                    if getattr(model.module, "use_observed_lib_size", True) or inf_out.get("ql") is None
                    else torch.exp(inf_out["ql"].loc)
                )
                lib_g_2d = lib_g[0] if lib_g.ndim == 3 else lib_g
                amb_idx = inf_out["rna_amb_index"]
                log_lib_ratio = torch.log(lib_g_2d.clamp_min(1.0)) - model.module.rna_log_lib_med[amb_idx]
                qc_rna = inf_out["qc_rna"]
                log_c_rna_eff = (qc_rna.loc + alpha * log_lib_ratio).reshape(bsz)
                log_c_rna_parts.append(log_c_rna_eff.detach().cpu().numpy().astype(np.float64))
                lib_parts.append(lib_b.reshape(bsz).detach().cpu().numpy().astype(np.float64))

                if do_rna_agg and indicator_csr is not None and rna_clean_pb is not None and rna_den_pb is not None:
                    px_ = model.module.generative(**model.module._get_generative_input(tensors, inf_out))["px_"]
                    prior_mean = px_["rate"].clamp_min(1e-10)
                    native_rate = px_["native_rate"].clamp_min(0.0)
                    share = (native_rate / prior_mean).clamp(0.0, 1.0)
                    if share.ndim == 3:
                        x_eval = x.unsqueeze(0)
                        amb_clean_b = (x_eval * share).mean(dim=0)
                        share_mean_b = share.mean(dim=0)
                    else:
                        amb_clean_b = x * share
                        share_mean_b = share
                    counts_den_b = torch.where(share_mean_b >= 0.5, amb_clean_b, torch.zeros_like(amb_clean_b))
                    rho = px_["rho"]
                    rho_mean = rho.mean(dim=0) if rho.ndim == 3 else rho
                    rho_parts.append(rho_mean.reshape(bsz).detach().cpu().numpy().astype(np.float64))
                    ind_blk = indicator_csr[:, offset : offset + bsz]
                    rna_clean_pb += ind_blk @ amb_clean_b.detach().cpu().numpy().astype(np.float64)
                    rna_den_pb += ind_blk @ counts_den_b.detach().cpu().numpy().astype(np.float64)
                else:
                    c_eff_mean = torch.exp(
                        (qc_rna.loc + 0.5 * qc_rna.scale.square() + alpha * log_lib_ratio).clamp(max=20.0)
                    )
                    rho_est = (c_eff_mean / lib_g_2d.clamp_min(1.0)).clamp(max=0.90)
                    rho_parts.append(rho_est.reshape(bsz).detach().cpu().numpy().astype(np.float64))
            offset += bsz

    return {
        "log_c": np.concatenate(log_c_parts, axis=0) if log_c_parts else np.zeros(0, dtype=np.float64),
        "h": np.concatenate(h_parts, axis=0) if h_parts else np.zeros(0, dtype=np.float64),
        "log_c_rna": np.concatenate(log_c_rna_parts, axis=0) if log_c_rna_parts else None,
        "rho_rna": np.concatenate(rho_parts, axis=0) if rho_parts else None,
        "lib_rna": np.concatenate(lib_parts, axis=0) if lib_parts else None,
        "rna_ambient_clean_pb": rna_clean_pb,
        "rna_counts_denoised_pb": rna_den_pb,
    }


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
    adata_full: AnnData | Any | None = None,
    wt_decoder: WholeTranscriptomeDecoder | None = None,
    wt_layer: str | None = None,
) -> dict[str, Any]:
    """Export sample-level pseudobulk objects per ``cell_type_key`` level with noise-aware RNA/protein summaries.

    .. warning::
        For **RNA** formal count-GLM inference (``edgeR``, ``PyDESeq2``, or
        ``dreamlet``), always fit the GLM to the raw integer counts in ``.X`` /
        ``.layers["counts"]`` (adding ``batch`` and, when ``rna_ambient_profile`` is
        active, ``obs["mean_log_rna_ambient_burden"]`` or
        ``obs["rna_ambient_fraction"]`` as design covariates if ambient RNA may be
        confounded with condition). Do **not** pass float
        ``.layers["rna_ambient_clean"]`` (or rounded denoised counts) directly as raw
        Negative Binomial counts for formal p-values because posterior-mean shrinkage
        compresses dispersion; use ``.layers["rna_ambient_clean"]`` and
        ``.layers["rna_counts_denoised"]`` for ambient-clean effect sizes and soup
        diagnostics. For **protein** frequentist count-GLM p-values, fit the GLM to
        ``obsm["protein_raw"]`` with ``batch`` and ``obs["mean_log_ambient_burden"]``
        in the design formula, and use ``obsm["protein_native"]`` /
        ``obsm["protein_background"]`` for ambient-clean effect sizes and soup
        filtering. Treating rounded ``obsm["protein_native"]`` directly as raw
        Negative Binomial counts inflates null false-positive rates (28% vs. 4%
        across 50 random 10-vs-10 Mulè CD4 T-cell splits under unadjusted ``edgeR``
        QL) because joint neural denoising and per-batch background subtraction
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
        MC draws for :meth:`~hdprovi.HDProVI.get_protein_noise_decomposition` (and
        RNA ambient clean counts when ``rna_ambient_profile`` is configured without
        ``wt_decoder``).
    batch_size
        Minibatch size for decomposition and nuisance extraction.
    as_mudata
        If ``False`` (default), return ``dict[str, AnnData]`` with raw RNA counts in ``X``
        and ``layers["counts"]``, and protein DataFrames in ``obsm["protein_raw"]``,
        ``obsm["protein_native"]``, ``obsm["protein_native_mean"]``, ``obsm["protein_background"]``,
        ``obsm["protein_gated"]``, and ``obsm["protein_n_cells"]``. If ``True``, return
        ``dict[str, MuData]`` with ``"rna"`` and ``"protein"`` modalities (including
        ``layers["n_cells"]`` and ``float64`` count precision on ``protein``).
    adata_full
        Optional full-transcriptome ``AnnData`` or ``MuData`` paired with ``wt_decoder``
        to aggregate whole-transcriptome raw and ambient-cleaned RNA counts.
    wt_decoder
        Optional :class:`~hdprovi.WholeTranscriptomeDecoder` paired with ``adata_full``.
    wt_layer
        Optional count layer inside ``adata_full``; ``None`` uses ``.X``.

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
    if (adata_full is None) != (wt_decoder is None):
        raise ValueError("Pass both `adata_full` and `wt_decoder` together, or neither.")

    target = model._validate_anndata(adata)
    s_key = model.sample_key if sample_key is None else sample_key
    reg_donor_key = model._resolve_donor_key(None) if hasattr(model, "_resolve_donor_key") else None
    if reg_donor_key is not None and str(reg_donor_key) != str(s_key):
        warnings.warn(
            f"export_pseudobulk aggregates by sample_key={s_key!r}, while the model has a "
            f"distinct registered donor_key={reg_donor_key!r}. Multiple samples may be nested "
            f"within the same biological donor; either pass sample_key={reg_donor_key!r} to "
            "collapse to donor-level pseudobulks or include donor blocking/random effects "
            "(e.g., dreamlet or limma::duplicateCorrelation) in downstream DE.",
            UserWarning,
            stacklevel=2,
        )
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
    use_wt = wt_decoder is not None
    wt_rna_mod = (
        (manager.registry.get("setup_args", {}).get("modalities") or {}).get("rna_layer") or "rna"
        if hasattr(adata_full, "mod")
        else "rna"
    )
    wt_pred_input: Any = None
    if use_wt and wt_decoder is not None:
        from hdprovi.model._whole_transcriptome import _extract_rna_adata

        if hasattr(adata_full, "mod") and wt_rna_mod not in adata_full.mod:
            wt_rna_mod = "rna"
        rna_full_ad = _extract_rna_adata(adata_full, wt_rna_mod)
        full_obs = pd.Index(rna_full_ad.obs_names.astype(str))
        if not full_obs.is_unique:
            raise ValueError("adata_full.obs_names must be unique.")
        target_obs = pd.Index(target.obs_names.astype(str))
        row_pos = full_obs.get_indexer(target_obs)
        if (row_pos < 0).any():
            raise ValueError(f"adata_full is missing {int((row_pos < 0).sum())} cell(s) present in adata.obs_names.")
        use_ids = wt_decoder.gene_ids is not None and "gene_ids" in rna_full_ad.var.columns
        if use_ids:
            col_pos = pd.Index(rna_full_ad.var["gene_ids"].astype(str)).get_indexer(wt_decoder.gene_ids)
        else:
            col_pos = pd.Index(rna_full_ad.var_names.astype(str)).get_indexer(wt_decoder.gene_names)
        if (col_pos < 0).any():
            raise FeatureMismatchError(
                f"adata_full is missing {int((col_pos < 0).sum())} gene(s) required by wt_decoder."
            )
        raw_full = rna_full_ad.X if wt_layer is None else rna_full_ad.layers[wt_layer]
        validate_count_matrix(raw_full, name="adata_full RNA")
        if sparse.issparse(raw_full):
            x_wt = raw_full.tocsr(copy=False)
            if not np.array_equal(row_pos, np.arange(rna_full_ad.n_obs)):
                x_wt = x_wt[row_pos].tocsr()
            if not np.array_equal(col_pos, np.arange(rna_full_ad.n_vars)):
                x_wt = x_wt[:, col_pos].tocsr()
        else:
            x_wt_arr = np.asarray(raw_full)
            if not np.array_equal(row_pos, np.arange(rna_full_ad.n_obs)):
                x_wt_arr = x_wt_arr[row_pos]
            if not np.array_equal(col_pos, np.arange(rna_full_ad.n_vars)):
                x_wt_arr = x_wt_arr[:, col_pos]
            x_wt = x_wt_arr
        rna_raw = x_wt
        gene_names = list(wt_decoder.gene_names)
        if np.array_equal(row_pos, np.arange(rna_full_ad.n_obs)):
            wt_pred_input = adata_full
        elif hasattr(adata_full, "mod"):
            m_pos = pd.Index(adata_full.obs_names.astype(str)).get_indexer(target_obs)
            if (m_pos >= 0).all():
                wt_pred_input = adata_full[m_pos].copy()
            else:
                wt_pred_input = (
                    rna_full_ad[row_pos].to_memory()
                    if getattr(rna_full_ad, "isbacked", False)
                    else rna_full_ad[row_pos].copy()
                )
        else:
            wt_pred_input = (
                rna_full_ad[row_pos].to_memory()
                if getattr(rna_full_ad, "isbacked", False)
                else rna_full_ad[row_pos].copy()
            )
    else:
        rna_raw = manager.get_from_registry(REGISTRY_KEYS.X_KEY)
        gene_names = [str(g) for g in manager.get_state_registry(REGISTRY_KEYS.X_KEY).column_names]

    prot_raw_full = _as_dense_block(manager.get_from_registry(REGISTRY_KEYS.PROTEIN_EXP_KEY), dtype=np.float64)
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

    # Map every cell to its (group, sample) pseudobulk row once and build a single O(nnz) indicator matrix.
    sample_vals = obs_df[s_key].astype(str).to_numpy()
    group_vals = obs_df[cell_type_key].astype(str).to_numpy()
    if sample_key is None or sample_key == model.sample_key:
        registered_order = [str(s) for s in model.sample_order]
        reg_set = set(registered_order)
        unseen_samples = [s for s in dict.fromkeys(sample_vals.tolist()) if s not in reg_set]
        sample_order = [*registered_order, *unseen_samples]
    else:
        sample_order = list(dict.fromkeys(sample_vals.tolist()))
    group_order = sorted(set(group_vals.tolist()))

    n_obs = int(target.n_obs)
    n_groups = len(group_order)
    n_samples = len(sample_order)
    g_map = {g: i for i, g in enumerate(group_order)}
    s_map = {s: i for i, s in enumerate(sample_order)}
    g_codes = np.fromiter((g_map[g] for g in group_vals), dtype=np.int64, count=n_obs)
    s_codes = np.fromiter((s_map.get(s, -1) for s in sample_vals), dtype=np.int64, count=n_obs)
    valid_cell = s_codes >= 0
    pair_ids = np.where(valid_cell, g_codes * n_samples + s_codes, -1)
    pair_counts = (
        np.bincount(pair_ids[valid_cell], minlength=n_groups * n_samples).reshape(n_groups, n_samples)
        if n_groups > 0 and n_samples > 0
        else np.zeros((n_groups, n_samples), dtype=np.int64)
    )

    pair_to_row = np.full(n_groups * n_samples, -1, dtype=np.int64)
    grp_kept: dict[str, list[str]] = {}
    grp_dropped: dict[str, list[str]] = {}
    grp_slices: dict[str, tuple[int, int]] = {}
    row_n_cells: list[int] = []
    cur_row = 0
    for g_i, grp in enumerate(group_order):
        r_start = cur_row
        kept_s: list[str] = []
        dropped_s: list[str] = []
        for s_i, sid in enumerate(sample_order):
            n_c = int(pair_counts[g_i, s_i])
            if n_c < min_cells:
                dropped_s.append(sid)
            else:
                kept_s.append(sid)
                pair_to_row[g_i * n_samples + s_i] = cur_row
                row_n_cells.append(n_c)
                cur_row += 1
        grp_kept[grp] = kept_s
        grp_dropped[grp] = dropped_s
        grp_slices[grp] = (r_start, cur_row)

    n_rows = cur_row
    cell_row = np.where(valid_cell, pair_to_row[np.maximum(pair_ids, 0)], -1)
    kept_cells = np.flatnonzero(cell_row >= 0)
    indicator_csr = sparse.csr_matrix(
        (np.ones(kept_cells.size, dtype=np.float64), (cell_row[kept_cells], kept_cells)),
        shape=(n_rows, n_obs),
        dtype=np.float64,
    )
    n_cells_arr = np.asarray(row_n_cells, dtype=np.int64)

    has_rna_ambient = bool(getattr(model.module, "rna_ambient", False))
    wt_has_ambient = bool(use_wt and wt_decoder is not None and wt_decoder.rna_ambient_profile is not None)
    emit_rna_clean_layers = (has_rna_ambient and not use_wt) or wt_has_ambient

    nuis = _cell_nuisance_summaries(
        model,
        target,
        batch_size=batch_size,
        indicator_csr=indicator_csr,
        aggregate_rna_ambient=has_rna_ambient and not use_wt,
        n_draws=n_draws,
    )
    log_c_cells = np.asarray(nuis["log_c"], dtype=np.float64)
    h_cells = np.asarray(nuis["h"], dtype=np.float64)
    log_c_rna_cells = nuis["log_c_rna"]
    rho_rna_cells = nuis["rho_rna"]
    lib_rna_cells = nuis["lib_rna"]

    # Single O(nnz) aggregation across all kept (group, sample) pseudobulk rows.
    rna_pb_all = _aggregate_matrix_rows(indicator_csr, rna_raw)
    rna_clean_all: np.ndarray | None = None
    rna_den_all: np.ndarray | None = None
    if wt_has_ambient and wt_decoder is not None:
        if n_rows > 0:
            wt_pred = wt_decoder.predict(
                wt_pred_input,
                model=model,
                layer=wt_layer,
                rna_modality=wt_rna_mod,
                batch_size=batch_size,
                outputs=("ambient_clean", "counts_denoised"),
                return_sparse=True,
            )
            rna_clean_all = _aggregate_matrix_rows(indicator_csr, wt_pred["ambient_clean"])
            rna_den_all = _aggregate_matrix_rows(indicator_csr, wt_pred["counts_denoised"])
        else:
            rna_clean_all = np.zeros((0, len(gene_names)), dtype=np.float64)
            rna_den_all = np.zeros((0, len(gene_names)), dtype=np.float64)
    elif has_rna_ambient and not use_wt:
        rna_clean_all = (
            nuis["rna_ambient_clean_pb"]
            if nuis["rna_ambient_clean_pb"] is not None
            else np.zeros((n_rows, len(gene_names)), dtype=np.float64)
        )
        rna_den_all = (
            nuis["rna_counts_denoised_pb"]
            if nuis["rna_counts_denoised_pb"] is not None
            else np.zeros((n_rows, len(gene_names)), dtype=np.float64)
        )

    # Exclude unstained control cells from protein pseudobulk summaries while keeping their RNA counts.
    if "unstained_mask" in manager.data_registry:
        unst_cells = np.asarray(manager.get_from_registry("unstained_mask"), dtype=np.float32).reshape(-1) > 0.5
        stained_mask = ~unst_cells
    else:
        stained_mask = np.ones(n_obs, dtype=bool)

    # Vectorized protein and per-row nuisance aggregations via indicator_csr.
    if n_rows > 0:
        valid_nat = np.isfinite(prot_native) & stained_mask[:, None]
        valid_nat_cnt = np.asarray(indicator_csr @ valid_nat.astype(np.float64), dtype=np.float64)
        measured_all = valid_nat_cnt > 0.0
        p_raw_all = np.where(measured_all, indicator_csr @ np.where(valid_nat, prot_raw, 0.0), np.nan)
        p_nat_all = np.where(measured_all, indicator_csr @ np.where(valid_nat, prot_native, 0.0), np.nan)
        p_bg_all = np.where(measured_all, indicator_csr @ np.where(valid_nat, prot_bg, 0.0), np.nan)
        with np.errstate(invalid="ignore"):
            p_nat_mean_all = np.where(measured_all, p_nat_all / np.maximum(valid_nat_cnt, 1.0), np.nan)
            valid_pos = np.isfinite(prot_pos_prob) & stained_mask[:, None]
            valid_pos_cnt = np.asarray(indicator_csr @ valid_pos.astype(np.float64), dtype=np.float64)
            p_gated_all = np.where(
                valid_pos_cnt > 0.0,
                np.asarray(
                    indicator_csr @ ((prot_pos_prob >= protein_gate_threshold) & valid_pos).astype(np.float64),
                    dtype=np.float64,
                )
                / np.maximum(valid_pos_cnt, 1.0),
                np.nan,
            )
        p_ncells_all = np.rint(valid_nat_cnt).astype(np.int64)
        n_prot_cells_all = np.rint(
            np.asarray(indicator_csr @ valid_nat.any(axis=1).astype(np.float64), dtype=np.float64).ravel()
        ).astype(np.int64)

        valid_amb = np.isfinite(prot_ambient) & np.isfinite(prot_observed) & stained_mask[:, None]
        amb_tot_all = np.asarray(
            indicator_csr @ np.where(valid_amb, prot_ambient, 0.0).sum(axis=1), dtype=np.float64
        ).ravel()
        obs_tot_all = np.asarray(
            indicator_csr @ np.where(valid_amb, prot_observed, 0.0).sum(axis=1), dtype=np.float64
        ).ravel()
        amb_any_all = np.asarray(indicator_csr @ valid_amb.any(axis=1).astype(np.float64), dtype=np.float64).ravel() > 0
        amb_frac_all = np.where(amb_any_all & (obs_tot_all > 0.0), amb_tot_all / np.maximum(obs_tot_all, 1e-12), np.nan)

        lc_valid = np.isfinite(log_c_cells) & stained_mask
        lc_cnt = np.asarray(indicator_csr @ lc_valid.astype(np.float64), dtype=np.float64).ravel()
        mean_lc_all = np.where(
            lc_cnt > 0.0,
            np.asarray(indicator_csr @ np.where(lc_valid, log_c_cells, 0.0), dtype=np.float64).ravel()
            / np.maximum(lc_cnt, 1.0),
            np.nan,
        )
        h_valid = np.isfinite(h_cells) & stained_mask
        h_cnt = np.asarray(indicator_csr @ h_valid.astype(np.float64), dtype=np.float64).ravel()
        mean_h_all = np.where(
            h_cnt > 0.0,
            np.asarray(indicator_csr @ np.where(h_valid, h_cells, 0.0), dtype=np.float64).ravel()
            / np.maximum(h_cnt, 1.0),
            np.nan,
        )
        mean_log_rna_amb_all: np.ndarray | None = None
        rna_amb_frac_all: np.ndarray | None = None
        if has_rna_ambient and log_c_rna_cells is not None:
            lcr_valid = np.isfinite(log_c_rna_cells)
            lcr_cnt = np.asarray(indicator_csr @ lcr_valid.astype(np.float64), dtype=np.float64).ravel()
            mean_log_rna_amb_all = np.where(
                lcr_cnt > 0.0,
                np.asarray(indicator_csr @ np.where(lcr_valid, log_c_rna_cells, 0.0), dtype=np.float64).ravel()
                / np.maximum(lcr_cnt, 1.0),
                np.nan,
            )
            if wt_has_ambient and rna_clean_all is not None:
                tot_wt = rna_pb_all.sum(axis=1)
                clean_wt = rna_clean_all.sum(axis=1)
                rna_amb_frac_all = np.where(
                    tot_wt > 0.0,
                    np.clip((tot_wt - clean_wt) / np.maximum(tot_wt, 1e-12), 0.0, 1.0),
                    np.nan,
                )
            elif rho_rna_cells is not None and lib_rna_cells is not None:
                rna_amb_umi = np.asarray(indicator_csr @ (lib_rna_cells * rho_rna_cells), dtype=np.float64).ravel()
                rna_tot_umi = np.asarray(indicator_csr @ lib_rna_cells, dtype=np.float64).ravel()
                rna_amb_frac_all = np.where(rna_tot_umi > 0.0, rna_amb_umi / np.maximum(rna_tot_umi, 1e-12), np.nan)
        elif wt_has_ambient and rna_clean_all is not None:
            tot_wt = rna_pb_all.sum(axis=1)
            clean_wt = rna_clean_all.sum(axis=1)
            rna_amb_frac_all = np.where(
                tot_wt > 0.0,
                np.clip((tot_wt - clean_wt) / np.maximum(tot_wt, 1e-12), 0.0, 1.0),
                np.nan,
            )
    else:
        n_p = len(bio_prot_names)
        p_raw_all = np.zeros((0, n_p), dtype=np.float64)
        p_nat_all = np.zeros((0, n_p), dtype=np.float64)
        p_nat_mean_all = np.zeros((0, n_p), dtype=np.float64)
        p_bg_all = np.zeros((0, n_p), dtype=np.float64)
        p_gated_all = np.zeros((0, n_p), dtype=np.float64)
        p_ncells_all = np.zeros((0, n_p), dtype=np.int64)
        n_prot_cells_all = np.zeros(0, dtype=np.int64)
        amb_frac_all = np.zeros(0, dtype=np.float64)
        mean_lc_all = np.zeros(0, dtype=np.float64)
        mean_h_all = np.zeros(0, dtype=np.float64)
        mean_log_rna_amb_all = np.zeros(0, dtype=np.float64) if has_rna_ambient else None
        rna_amb_frac_all = np.zeros(0, dtype=np.float64) if (has_rna_ambient or wt_has_ambient) else None

    # Identify sample-constant metadata columns to carry over to pseudobulk .obs
    computed_cols = [
        "n_cells",
        "n_protein_cells",
        "mean_log_ambient_burden",
        "mean_nonspecific_h",
        "ambient_fraction",
    ]
    if has_rna_ambient:
        computed_cols.extend(["mean_log_rna_ambient_burden", "rna_ambient_fraction"])
    elif wt_has_ambient:
        computed_cols.append("rna_ambient_fraction")

    obs_s_str = obs_df[s_key].astype(str)
    constant_cols: list[str] = []
    for col in obs_df.columns:
        if col in {s_key, cell_type_key} or str(col).startswith("_"):
            continue
        nunique = obs_df[col].groupby(obs_s_str, observed=True, dropna=False).nunique(dropna=False)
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
        obs_df[[s_key, *constant_cols]].assign(**{s_key: obs_s_str}).drop_duplicates(subset=[s_key]).set_index(s_key)
    )

    out: dict[str, Any] = {}
    mudata_mod = None
    if as_mudata:
        import mudata as md

        mudata_mod = md

    for grp in group_order:
        kept_samples = grp_kept[grp]
        dropped_samples = grp_dropped[grp]
        r_start, r_end = grp_slices[grp]

        if kept_samples:
            obs_rows: list[dict[str, Any]] = []
            for local_i, sid in enumerate(kept_samples):
                r_i = r_start + local_i
                row_meta: dict[str, Any] = {
                    s_key: sid,
                    cell_type_key: grp,
                    "n_cells": int(n_cells_arr[r_i]),
                    "n_protein_cells": int(n_prot_cells_all[r_i]),
                    "mean_log_ambient_burden": float(mean_lc_all[r_i]),
                    "mean_nonspecific_h": float(mean_h_all[r_i]),
                    "ambient_fraction": float(amb_frac_all[r_i]),
                }
                if mean_log_rna_amb_all is not None:
                    row_meta["mean_log_rna_ambient_burden"] = float(mean_log_rna_amb_all[r_i])
                if rna_amb_frac_all is not None:
                    row_meta["rna_ambient_fraction"] = float(rna_amb_frac_all[r_i])
                if sid in sample_meta.index:
                    for col in constant_cols:
                        row_meta[col] = sample_meta.loc[sid, col]
                obs_rows.append(row_meta)
            pb_obs = pd.DataFrame(obs_rows, index=pd.Index(kept_samples, dtype=str))
            rna_stack = rna_pb_all[r_start:r_end]
            if np.all(np.isfinite(rna_stack)) and np.all(np.abs(rna_stack - np.rint(rna_stack)) <= 1e-6):
                rna_mat: np.ndarray = np.rint(rna_stack).astype(np.int64)
            else:
                rna_mat = rna_stack
            p_raw_df = pd.DataFrame(p_raw_all[r_start:r_end], index=pb_obs.index, columns=bio_prot_names)
            p_nat_df = pd.DataFrame(p_nat_all[r_start:r_end], index=pb_obs.index, columns=bio_prot_names)
            p_nat_mean_df = pd.DataFrame(p_nat_mean_all[r_start:r_end], index=pb_obs.index, columns=bio_prot_names)
            p_bg_df = pd.DataFrame(p_bg_all[r_start:r_end], index=pb_obs.index, columns=bio_prot_names)
            p_gated_df = pd.DataFrame(p_gated_all[r_start:r_end], index=pb_obs.index, columns=bio_prot_names)
            p_ncells_df = pd.DataFrame(p_ncells_all[r_start:r_end], index=pb_obs.index, columns=bio_prot_names)
        else:
            empty_idx = pd.Index([], dtype=str)
            pb_obs = pd.DataFrame(index=empty_idx, columns=[s_key, cell_type_key, *computed_cols, *constant_cols])
            rna_mat = np.zeros((0, len(gene_names)), dtype=np.int64)
            p_raw_df = pd.DataFrame(index=empty_idx, columns=bio_prot_names)
            p_nat_df = pd.DataFrame(index=empty_idx, columns=bio_prot_names)
            p_nat_mean_df = pd.DataFrame(index=empty_idx, columns=bio_prot_names)
            p_bg_df = pd.DataFrame(index=empty_idx, columns=bio_prot_names)
            p_gated_df = pd.DataFrame(index=empty_idx, columns=bio_prot_names)
            p_ncells_df = pd.DataFrame(index=empty_idx, columns=bio_prot_names, dtype=np.int64)

        pb_rna = AnnData(
            X=rna_mat.copy(),
            obs=pb_obs.copy(),
            var=pd.DataFrame(index=pd.Index(gene_names, name="gene")),
        )
        pb_rna.layers["counts"] = rna_mat.copy()
        if emit_rna_clean_layers and rna_clean_all is not None and rna_den_all is not None:
            pb_rna.layers["rna_ambient_clean"] = rna_clean_all[r_start:r_end].copy()
            pb_rna.layers["rna_counts_denoised"] = rna_den_all[r_start:r_end].copy()
        pb_rna.obsm["protein_raw"] = p_raw_df
        pb_rna.obsm["protein_native"] = p_nat_df
        pb_rna.obsm["protein_native_mean"] = p_nat_mean_df
        pb_rna.obsm["protein_background"] = p_bg_df
        pb_rna.obsm["protein_gated"] = p_gated_df
        pb_rna.obsm["protein_n_cells"] = p_ncells_df
        pb_rna.uns["dropped_samples"] = dropped_samples
        pb_rna.uns["cell_type_key"] = cell_type_key
        pb_rna.uns["group"] = grp
        pb_rna.uns["min_cells"] = int(min_cells)
        pb_rna.uns["protein_key"] = protein_key
        pb_rna.uns["protein_noise_model"] = getattr(model.module, "protein_noise_model", "totalvi")
        pb_rna.uns["whole_transcriptome"] = bool(use_wt)

        if as_mudata and mudata_mod is not None:
            p_raw_arr = p_raw_df.to_numpy(dtype=np.float64)
            if p_raw_arr.size == 0:
                p_raw_mat: np.ndarray = np.zeros(p_raw_arr.shape, dtype=np.int64)
            elif np.all(np.isfinite(p_raw_arr)) and np.all(np.abs(p_raw_arr - np.rint(p_raw_arr)) <= 1e-6):
                p_raw_mat = np.rint(p_raw_arr).astype(np.int64)
            else:
                p_raw_mat = p_raw_arr
            p_ncells_arr = p_ncells_df.to_numpy(dtype=np.int64)
            measured_mask = p_ncells_arr > 0
            prot_var = pd.DataFrame(
                {"n_measured_samples": measured_mask.sum(axis=0).astype(np.int64)},
                index=pd.Index(bio_prot_names, name="protein"),
            )
            pb_prot = AnnData(
                X=p_raw_mat.copy(),
                obs=pb_obs.copy(),
                var=prot_var,
            )
            pb_prot.layers["raw"] = p_raw_mat.copy()
            pb_prot.layers["native"] = p_nat_df.to_numpy(dtype=np.float64)
            pb_prot.layers["native_mean"] = p_nat_mean_df.to_numpy(dtype=np.float64)
            pb_prot.layers["background"] = p_bg_df.to_numpy(dtype=np.float64)
            pb_prot.layers["gated"] = p_gated_df.to_numpy(dtype=np.float64)
            pb_prot.layers["n_cells"] = p_ncells_arr
            pb_prot.layers["measured_mask"] = measured_mask
            mdata_pb = mudata_mod.MuData({"rna": pb_rna, "protein": pb_prot})
            mdata_pb.obs = pb_obs.copy()
            mdata_pb.uns["dropped_samples"] = dropped_samples
            out[grp] = mdata_pb
        else:
            out[grp] = pb_rna

    return out
