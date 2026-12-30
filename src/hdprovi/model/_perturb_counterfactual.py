"""Compositional covariate counterfactual transfer and unbalanced OT counterfactual pairing."""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
import torch
import xarray as xr
from scipy.special import logsumexp
from scvi import REGISTRY_KEYS

from hdprovi._contracts import validate_sample_metadata
from hdprovi.model._v2_counterfactual import (
    _active_gene_names,
    _bio_protein_indices,
    _build_covariate_design_matrix,
    _check_library_size,
    _collapse_design_by_donor,
    _collapse_matrix_with_weights,
    _decode_z_cf_chunked,
    _estimable_terms,
    _gene_names,
    _in_loaded_rows,
    _loader_rows,
    _project_z_base,
    _refuse_untrained_targets,
    _resolve_batch_indices,
    _resolve_cell_indices,
    _resolve_donor_groups,
    _resolve_protein_batch_spec,
    _resolve_target_indices,
    _ridge_gram_inv,
    _ridge_projection,
    _sample_protein_mask_np,
    _validate_random_state,
    _validate_wt_decoder,
)
from hdprovi.module._components import _eval_mode, _move_tensors_to_device

if TYPE_CHECKING:
    from collections.abc import Sequence

    from anndata import AnnData

    from hdprovi.model._hdprovi import HDProVI
    from hdprovi.model._whole_transcriptome import WholeTranscriptomeDecoder


def _reference_protein_efficiency(
    model: HDProVI,
    batch_indices: Sequence[int],
    protein_batch_mask: np.ndarray | None = None,
) -> torch.Tensor:
    """Geometric-mean per-protein batch efficiency across ``batch_indices``: shape ``(1, P)``.

    When ``protein_batch_mask`` ``(len(batch_indices), P)`` is supplied, averages each
    protein's log efficiency strictly over the batches where that protein was measured.
    """
    log_eff = model.module._effective_log_per_batch_efficiency()  # (P, B)
    idx_t = torch.as_tensor(list(batch_indices), dtype=torch.long, device=log_eff.device)
    selected = log_eff.index_select(1, idx_t)  # (P, K)
    if protein_batch_mask is not None and selected.shape[1] > 1:
        pm_arr = np.asarray(protein_batch_mask, dtype=bool)
        if not pm_arr.all():
            mask_t = torch.as_tensor(pm_arr.T, dtype=log_eff.dtype, device=log_eff.device)  # (P, K)
            denom = mask_t.sum(dim=1)
            valid_p = denom > 0
            mean_log = torch.where(
                valid_p,
                (selected * mask_t).sum(dim=1) / denom.clamp_min(1.0),
                selected.mean(dim=1),
            )
            return torch.exp(mean_log).unsqueeze(0)
    mean_log = selected.mean(dim=1)  # (P,)
    return torch.exp(mean_log).unsqueeze(0)


def _cell_observed_efficiency(model: HDProVI, batch_index: torch.Tensor) -> torch.Tensor:
    """Observed per-cell protein batch efficiency ``(B, P)``."""
    log_eff = model.module._effective_log_per_batch_efficiency()  # (P, n_batch)
    b_codes = batch_index.reshape(-1).to(torch.long)
    return torch.exp(log_eff[:, b_codes].T)


def _normalize_target_covariate_table(
    target_covariates: Mapping[str, Any] | Sequence[Mapping[str, Any]] | pd.DataFrame,
    cov_list: Sequence[str],
) -> pd.DataFrame:
    if isinstance(target_covariates, pd.DataFrame):
        df = target_covariates.copy()
        df.index = pd.Index([str(i) for i in df.index], name="target_profile")
    elif isinstance(target_covariates, Mapping):
        df = pd.DataFrame([dict(target_covariates)], index=pd.Index(["target_0"], name="target_profile"))
    else:
        rows = [dict(r) for r in target_covariates]
        if not rows:
            raise ValueError("target_covariates must be non-empty.")
        df = pd.DataFrame(rows, index=pd.Index([f"target_{i}" for i in range(len(rows))], name="target_profile"))
    if len(df) == 0:
        raise ValueError("target_covariates must contain at least one target profile.")
    missing = [c for c in cov_list if c not in df.columns]
    if missing:
        raise KeyError(f"target_covariates is missing required covariate column(s): {missing}.")
    return df


def _encode_covariate_rows(
    df: pd.DataFrame,
    cov_list: Sequence[str],
    spec: Mapping[str, Mapping[str, Any]],
) -> tuple[np.ndarray, np.ndarray]:
    """Encode covariate DataFrame rows using the training design spec.

    Returns ``(design_matrix, out_of_numeric_range)``.
    """
    n_rows = len(df)
    cols: list[np.ndarray] = [np.ones(n_rows, dtype=np.float64)]
    out_of_range = np.zeros(n_rows, dtype=bool)
    for key in cov_list:
        s = spec[str(key)]
        if s["kind"] == "numeric":
            vals = pd.to_numeric(df[key], errors="raise").to_numpy(dtype=np.float64)
            if not np.isfinite(vals).all():
                raise ValueError(f"Target covariate {key!r} contains non-finite values.")
            cols.append((vals - float(s["mean"])) / float(s["std"]))
            span = abs(float(s["max"]) - float(s["min"]))
            tol = 1e-9 * max(span, abs(float(s["min"])), abs(float(s["max"])), 1e-12)
            out_of_range |= (vals < float(s["min"]) - tol) | (vals > float(s["max"]) + tol)
        else:
            cats = list(s["levels"])
            vals_str = df[key].astype(str).to_numpy()
            unknown = sorted(set(vals_str.tolist()) - set(cats))
            if unknown:
                raise ValueError(
                    f"Target covariate {key!r} has unknown level(s) {unknown}; valid training levels are {cats}."
                )
            for level in cats[1:]:
                cols.append((vals_str == level).astype(np.float64))
    return np.column_stack(cols), out_of_range


@torch.inference_mode()
def predict_covariate_counterfactual(
    model: HDProVI,
    adata: AnnData | Any | None = None,
    *,
    sample_cov_keys: str | Sequence[str],
    target_covariates: Mapping[str, Any] | Sequence[Mapping[str, Any]] | pd.DataFrame,
    reference_mode: Literal["basal", "observed"] = "basal",
    sample_subset: Sequence[Any] | None = None,
    donor_key: str | None = None,
    indices: Any | None = None,
    admissibility: xr.DataArray | None = None,
    ridge_alpha: float = 1e-2,
    library_size: float = 1e4,
    transform_batch: int | str | None = None,
    wt_decoder: WholeTranscriptomeDecoder | None = None,
    batch_size: int = 256,
    target_chunk_size: int = 32,
    max_gb: float | None = 2.0,
    impute_unmeasured: bool = False,
) -> xr.Dataset:
    """Synthesize counterfactual expression for arbitrary or combinatorial covariate profiles.

    Inspired by CPA, Biolord, and scGen: learns local ``u``-conditioned ridge covariate slopes
    ``B(u_i)`` across training donors and synthesizes counterfactual latent states ``z_cf``,
    RNA rates (or whole-transcriptome RNA via ``wt_decoder``), and ambient-clean native protein
    for every requested profile in ``target_covariates``:

    * ``reference_mode="basal"`` (default): compositional synthesis
      ``z_cf(u_i, c*) = z_base(u_i) + x(c*)^T B(u_i)`` (arbitrary covariate combinations or
      dose/age curves).
    * ``reference_mode="observed"``: context transfer onto observed or query-mapped cells
      ``z_cf(i, c*) = z_obs(i) + (x(c*) - x(c_obs(i)))^T B(u_i)`` (preserves each cell/donor's
      observed baseline while transferring the local covariate shift).

    Explicitly guards interpolation vs. extrapolation via ridge leverage ``h(c*)`` relative to
    the training maximum ``h_max``, training numeric bounds, and observed categorical
    combinations, emitting a warning when any requested target extrapolates outside the
    training covariate hull.
    """
    model._check_if_trained(warn=False)
    if reference_mode not in {"basal", "observed"}:
        raise ValueError(f"reference_mode must be 'basal' or 'observed'; got {reference_mode!r}.")
    if ridge_alpha < 0 or not np.isfinite(ridge_alpha):
        raise ValueError("ridge_alpha must be finite and >= 0.")
    _check_library_size(library_size)
    _validate_wt_decoder(model, wt_decoder)
    batch_indices, batch_attr = _resolve_batch_indices(model, transform_batch)
    prot_batch_indices, prot_batch_mask = _resolve_protein_batch_spec(model, batch_indices, transform_batch)
    cov_list = [sample_cov_keys] if isinstance(sample_cov_keys, str) else list(sample_cov_keys)
    if not cov_list:
        raise ValueError("sample_cov_keys must contain at least one column name.")

    target = model._validate_anndata(adata)
    obs_df = model._get_obs_df(target)
    resolved_donor_key = model._resolve_donor_key(donor_key)

    # Fit covariate design from obs_df whenever sample_cov_keys and all training samples are present;
    # fall back to model.adata only for query/subset objects missing training samples or covariates.
    obs_has_covs = set(cov_list) <= set(obs_df.columns)
    obs_samples_str = (
        {str(s) for s in pd.unique(obs_df[model.sample_key].dropna()).tolist()}
        if model.sample_key in obs_df.columns
        else set()
    )
    model_samples_str = {str(s) for s in model.sample_order}
    obs_has_training_samples = bool(model_samples_str) and (model_samples_str <= obs_samples_str)
    if obs_has_covs and obs_has_training_samples:
        ref_obs = obs_df
    else:
        model_obs = model._get_obs_df(model.adata)
        if adata is not None and set(cov_list) <= set(model_obs.columns):
            ref_obs = model_obs
        else:
            ref_obs = obs_df

    is_query_model = bool(getattr(model, "_is_query_model", False))
    try:
        selected_samples, info = validate_sample_metadata(
            ref_obs,
            sample_key=model.sample_key,
            covariate_keys=cov_list,
            sample_subset=sample_subset,
            authoritative_order=model.sample_order,
        )
        train_idx, _ = _resolve_target_indices(model, selected_samples)
        _refuse_untrained_targets(model, train_idx)
        unit_info, unit_names, unit_weights = _collapse_design_by_donor(
            info,
            [str(s) for s in selected_samples],
            cov_list,
            ref_obs,
            sample_key=model.sample_key,
            donor_key=resolved_donor_key,
        )
        design, _, spec = _build_covariate_design_matrix(unit_info, cov_list)
    except (KeyError, ValueError) as exc:
        if is_query_model:
            raise ValueError(
                f"Cannot fit covariate slopes for {cov_list} on a query model because model.adata only "
                "contains query cells (missing reference donor covariates or fewer than 2 covariate levels). "
                "Pass an AnnData/MuData containing reference training samples with the required covariates, "
                "specify sample_subset covering trained samples with >= 2 covariate levels, or call "
                f"predict_covariate_counterfactual() on the reference model. Underlying error: {exc}"
            ) from exc
        raise
    unidentified = ~_estimable_terms(design)
    if unidentified.any():
        if is_query_model:
            raise ValueError(
                f"Covariate design for {cov_list} is rank-deficient on this query model's available samples "
                "(query models lack reference donor metadata in model.adata). Pass reference training samples "
                "with covariates or run predict_covariate_counterfactual() on the reference model."
            )
        raise ValueError(
            "Covariate design is rank-deficient on the selected training samples; "
            "drop collinear covariates or add samples before predicting covariate counterfactuals."
        )

    gram_inv = _ridge_gram_inv(design, ridge_alpha)  # (K, K)
    proj_full = gram_inv @ design.T  # (K, U)
    sample_proj_full = proj_full @ unit_weights  # (K, S_train)

    target_df = _normalize_target_covariate_table(target_covariates, cov_list)
    x_star, out_of_range = _encode_covariate_rows(target_df, cov_list, spec)  # (M, K)
    profile_names = list(target_df.index)
    n_profiles = len(profile_names)

    # Interpolation vs. extrapolation diagnostics
    train_leverage = np.einsum("uk,kl,ul->u", design, gram_inv, design)
    max_train_lev = float(np.max(train_leverage))
    target_leverage = np.einsum("mk,kl,ml->m", x_star, gram_inv, x_star)

    cat_keys = [c for c in cov_list if spec[str(c)]["kind"] == "categorical"]
    if cat_keys:
        seen_combos = {tuple(str(unit_info.iloc[u][c]) for c in cat_keys) for u in range(len(unit_info))}
        is_unseen_combo = np.asarray(
            [tuple(str(target_df.iloc[m][c]) for c in cat_keys) not in seen_combos for m in range(n_profiles)],
            dtype=bool,
        )
    else:
        is_unseen_combo = np.zeros(n_profiles, dtype=bool)

    is_extrapolation = out_of_range | is_unseen_combo | (target_leverage > 1.25 * max_train_lev + 1e-9)
    if is_extrapolation.any():
        bad_profiles = [profile_names[m] for m in np.flatnonzero(is_extrapolation)]
        warnings.warn(
            f"Target covariate profile(s) {bad_profiles} extrapolate beyond the training covariate hull "
            f"(ridge leverage > 1.25 * max_train_leverage={max_train_lev:.3g}, outside training numeric range, "
            "or unseen categorical combination). "
            "Linear covariate extrapolation is not guaranteed to hold out of distribution.",
            UserWarning,
            stacklevel=3,
        )

    cell_idx = _resolve_cell_indices(target, indices)
    cell_names = [str(target.obs_names[i]) for i in cell_idx]
    gene_names = _active_gene_names(model, wt_decoder)
    prot_names = [str(n) for n in model.adata_manager.get_state_registry(REGISTRY_KEYS.PROTEIN_EXP_KEY).column_names]
    n_cells = int(cell_idx.size)
    n_latent = int(model.module.n_latent)
    n_genes = len(gene_names)
    n_prots = len(prot_names)

    if max_gb is not None:
        if not np.isfinite(max_gb) or float(max_gb) <= 0.0:
            raise ValueError(f"max_gb must be None or a finite positive number; got {max_gb!r}.")
        est_bytes = n_cells * n_profiles * (n_latent + n_genes + 2 * n_prots) * 4
        if est_bytes > int(float(max_gb) * (1024**3)):
            raise MemoryError(
                f"predict_covariate_counterfactual would allocate ~{est_bytes / (1024**3):.2f} GiB "
                f"(limit max_gb={float(max_gb):.2f} GiB). Reduce indices or target_covariates."
            )

    x_obs_cells: np.ndarray | None = None
    n_obs_out_of_range = 0
    if reference_mode == "observed":
        missing_obs = [c for c in cov_list if c not in obs_df.columns]
        if missing_obs:
            raise KeyError(f"reference_mode='observed' requires sample_cov_keys {missing_obs} in adata.obs.")
        x_obs_cells, obs_out_of_range = _encode_covariate_rows(obs_df.iloc[cell_idx][cov_list], cov_list, spec)
        n_obs_out_of_range = int(obs_out_of_range.sum())
        if n_obs_out_of_range > 0:
            warnings.warn(
                f"{n_obs_out_of_range} cell(s) in adata.obs have observed numeric covariate values outside "
                "the training covariate range in reference_mode='observed'; linear context transfer "
                "(x* - x_obs)^T B(u) extrapolates beyond training support.",
                UserWarning,
                stacklevel=3,
            )

    admissible_train = (
        model._admissibility_rows(admissibility, cell_names)[:, train_idx] if admissibility is not None else None
    )

    sp_mask = _sample_protein_mask_np(model)
    prot_unmeas_mask: np.ndarray | None = None
    if sp_mask is not None and not impute_unmeasured:
        # Mask proteins not measured across all training donors entering the covariate fit so
        # partially measured proteins are not silently imputed across donors lacking them.
        prot_unmeas_mask = ~sp_mask[train_idx].all(axis=0)

    loader_idx, inverse, _ = _loader_rows(target, cell_idx)
    n_loaded = int(loader_idx.size)
    adm_loaded = _in_loaded_rows(admissible_train, inverse, n_loaded) if admissible_train is not None else None
    x_obs_loaded = _in_loaded_rows(x_obs_cells, inverse, n_loaded) if x_obs_cells is not None else None

    z_out = np.empty((n_loaded, n_profiles, n_latent), dtype=np.float32)
    rna_out = np.empty((n_loaded, n_profiles, n_genes), dtype=np.float32)
    prot_out = np.empty((n_loaded, n_profiles, n_prots), dtype=np.float32)
    fg_out = np.empty((n_loaded, n_profiles, n_prots), dtype=np.float32)
    cell_support_frac = np.ones(n_loaded, dtype=np.float32)

    train_t = torch.as_tensor(train_idx, dtype=torch.long, device=model.device)
    step = max(1, int(target_chunk_size))
    loader = model._make_data_loader(adata=target, indices=loader_idx, batch_size=batch_size, shuffle=False)
    cursor = 0
    n_restricted_cells = 0
    n_unidentified_cells = 0
    with _eval_mode(model.module):
        for tensors in loader:
            tensors = _move_tensors_to_device(tensors, model.device)
            inf_out = model.module.inference(**model.module._get_inference_input(tensors))
            u_loc = inf_out["qu"].loc
            bsz = int(u_loc.shape[0])
            k_t = int(train_t.numel())

            if adm_loaded is None:
                beta_b = np.zeros((bsz, design.shape[1], n_latent), dtype=np.float64)
                for start in range(0, k_t, step):
                    end = min(start + step, k_t)
                    t_chunk = train_t[start:end]
                    k_c = end - start
                    u_exp = u_loc.unsqueeze(1).expand(bsz, k_c, u_loc.shape[-1]).reshape(bsz * k_c, u_loc.shape[-1])
                    t_exp = t_chunk.unsqueeze(0).expand(bsz, k_c).reshape(bsz * k_c, 1)
                    _, eps_flat, _ = model.module.qz(u_exp, t_exp, deterministic=True)
                    eps_np = eps_flat.reshape(bsz, k_c, n_latent).cpu().numpy().astype(np.float64)
                    beta_b += np.einsum("ks,bsd->bkd", sample_proj_full[:, start:end], eps_np)
                valid_cell_b = np.ones(bsz, dtype=bool)
            else:
                eps_parts: list[np.ndarray] = []
                for start in range(0, k_t, step):
                    end = min(start + step, k_t)
                    t_chunk = train_t[start:end]
                    k_c = end - start
                    u_exp = u_loc.unsqueeze(1).expand(bsz, k_c, u_loc.shape[-1]).reshape(bsz * k_c, u_loc.shape[-1])
                    t_exp = t_chunk.unsqueeze(0).expand(bsz, k_c).reshape(bsz * k_c, 1)
                    _, eps_flat, _ = model.module.qz(u_exp, t_exp, deterministic=True)
                    eps_parts.append(eps_flat.reshape(bsz, k_c, n_latent).cpu().numpy().astype(np.float64))
                eps_full = np.concatenate(eps_parts, axis=1)
                adm_b = adm_loaded[cursor : cursor + bsz]
                cell_support_frac[cursor : cursor + bsz] = adm_b.mean(axis=1).astype(np.float32)
                beta_b = np.full((bsz, design.shape[1], n_latent), np.nan, dtype=np.float64)
                valid_cell_b = np.zeros(bsz, dtype=bool)
                for i in range(bsz):
                    if adm_b[i].all():
                        beta_b[i] = np.einsum("ks,sd->kd", sample_proj_full, eps_full[i])
                        valid_cell_b[i] = True
                    else:
                        n_restricted_cells += 1
                        eps_masked = np.where(adm_b[i][:, None], eps_full[i], np.nan)
                        eps_u = _collapse_matrix_with_weights(eps_masked, unit_weights)
                        ok_u = np.isfinite(eps_u).all(axis=1)
                        if int(ok_u.sum()) >= design.shape[1] and _estimable_terms(design[ok_u]).all():
                            sub_proj = _ridge_projection(design[ok_u], ridge_alpha)
                            beta_b[i] = sub_proj @ eps_u[ok_u]
                            valid_cell_b[i] = True
                        else:
                            n_unidentified_cells += 1

            if reference_mode == "basal":
                z_base_b = _project_z_base(model, u_loc).cpu().numpy().astype(np.float64)  # (B, D)
                eps_pred = np.einsum("mk,bkd->bmd", x_star, np.nan_to_num(beta_b, nan=0.0))
                z_cf_np = z_base_b[:, None, :] + eps_pred
            else:
                sample_idx_b = tensors[REGISTRY_KEYS.SAMPLE_KEY]
                zb_obs, eps_obs, _ = model.module.qz(u_loc, sample_idx_b, deterministic=True)
                z_obs_b = (zb_obs + eps_obs).cpu().numpy().astype(np.float64)
                if x_obs_loaded is None:
                    raise RuntimeError(
                        "Internal error: x_obs_loaded was not initialized for reference_mode='observed'."
                    )
                dx = x_star[None, :, :] - x_obs_loaded[cursor : cursor + bsz, None, :]  # (B, M, K)
                eps_delta = np.einsum("bmk,bkd->bmd", dx, np.nan_to_num(beta_b, nan=0.0))
                z_cf_np = z_obs_b[:, None, :] + eps_delta

            z_cf_t = torch.as_tensor(z_cf_np, dtype=u_loc.dtype, device=model.device)
            dec = _decode_z_cf_chunked(
                model,
                z_cf_t,
                library_size=library_size,
                batch_indices=batch_indices,
                protein_batch_indices=prot_batch_indices,
                protein_batch_mask=prot_batch_mask,
                cont_covs=tensors.get(REGISTRY_KEYS.CONT_COVS_KEY),
                cat_covs=tensors.get(REGISTRY_KEYS.CAT_COVS_KEY),
                target_chunk_size=target_chunk_size,
                mask_isotypes=True,
                wt_decoder=wt_decoder,
            )

            rna_b = dec["rna_rate"].cpu().numpy()
            prot_b = dec["protein_native"].cpu().numpy()
            fg_b = dec["protein_foreground_probability"].cpu().numpy()
            z_b = z_cf_np.astype(np.float32)

            if prot_unmeas_mask is not None and prot_unmeas_mask.any():
                prot_b[:, :, prot_unmeas_mask] = np.nan
                fg_b[:, :, prot_unmeas_mask] = np.nan
            if not valid_cell_b.all():
                bad = ~valid_cell_b
                z_b[bad] = np.nan
                rna_b[bad] = np.nan
                prot_b[bad] = np.nan
                fg_b[bad] = np.nan

            z_out[cursor : cursor + bsz] = z_b
            rna_out[cursor : cursor + bsz] = rna_b
            prot_out[cursor : cursor + bsz] = prot_b
            fg_out[cursor : cursor + bsz] = fg_b
            cursor += bsz

    if n_restricted_cells > 0:
        warnings.warn(
            f"admissibility restricted training-donor support for {n_restricted_cells} cell(s) "
            f"({n_unidentified_cells} cell(s) lacked full-rank support and were set to NaN). "
            "Note that profile leverage and extrapolation flags reflect the full training design; "
            "inspect 'cell_support_fraction'.",
            UserWarning,
            stacklevel=3,
        )

    if inverse is not None:
        z_out = z_out[inverse]
        rna_out = rna_out[inverse]
        prot_out = prot_out[inverse]
        fg_out = fg_out[inverse]
        cell_support_frac = cell_support_frac[inverse]

    data_vars: dict[str, Any] = {
        "z_cf": (("cell_name", "target_profile", "latent_dim"), z_out),
        "rna_rate": (("cell_name", "target_profile", "gene"), rna_out),
        "protein_native": (("cell_name", "target_profile", "protein"), prot_out),
        "protein_foreground_probability": (("cell_name", "target_profile", "protein"), fg_out),
        "leverage": (("target_profile",), target_leverage.astype(np.float32)),
        "is_extrapolation": (("target_profile",), is_extrapolation.astype(bool)),
        "is_unseen_combination": (("target_profile",), is_unseen_combo.astype(bool)),
    }
    if admissibility is not None:
        data_vars["cell_support_fraction"] = (("cell_name",), cell_support_frac)

    return xr.Dataset(
        data_vars,
        coords={
            "cell_name": cell_names,
            "target_profile": profile_names,
            "latent_dim": np.arange(n_latent),
            "gene": gene_names,
            "protein": prot_names,
        },
        attrs={
            "reference_mode": reference_mode,
            "sample_cov_keys": list(cov_list),
            "ridge_alpha": float(ridge_alpha),
            "max_train_leverage": max_train_lev,
            "n_obs_out_of_range": int(n_obs_out_of_range),
            "n_train_samples": len(selected_samples),
            "n_train_units": len(unit_names),
            "donor_key": resolved_donor_key,
            "library_size": float(library_size),
            "transform_batch": batch_attr,
            "whole_transcriptome": wt_decoder is not None,
            "ambient_clean": True,
        },
    )


def _unbalanced_sinkhorn_log(
    cost: np.ndarray,
    *,
    reg: float,
    reg_m: float,
    max_iter: int = 500,
    tol: float = 1e-6,
) -> tuple[np.ndarray, int, bool]:
    """Log-stabilized entropic unbalanced Sinkhorn OT with ``a x b`` reference measure (Chizat et al. 2018)."""
    n1, n2 = cost.shape
    log_a = np.full(n1, -np.log(n1), dtype=np.float64)
    log_b = np.full(n2, -np.log(n2), dtype=np.float64)
    tau = 1.0 if np.isinf(reg_m) else float(reg_m) / (float(reg_m) + float(reg))

    f = np.zeros(n1, dtype=np.float64)
    g = np.zeros(n2, dtype=np.float64)
    inv_reg = 1.0 / float(reg)
    neg_c_scaled = -cost * inv_reg

    converged = False
    n_iter = 0
    for it in range(1, max_iter + 1):
        n_iter = it
        f_prev = f
        g_prev = g
        lse_g = logsumexp(log_b[None, :] + neg_c_scaled + g[None, :] * inv_reg, axis=1)
        f = -tau * float(reg) * lse_g
        lse_f = logsumexp(log_a[:, None] + neg_c_scaled + f[:, None] * inv_reg, axis=0)
        g = -tau * float(reg) * lse_f
        err = max(float(np.max(np.abs(f - f_prev))), float(np.max(np.abs(g - g_prev))))
        if err < tol:
            converged = True
            break

    log_p = log_a[:, None] + log_b[None, :] + (f[:, None] + g[None, :] - cost) * inv_reg
    # Clip extreme underflow cleanly before exp.
    p = np.exp(np.clip(log_p, -700.0, 50.0))
    return p, n_iter, converged


@torch.inference_mode()
def _extract_observed_log_features(
    model: HDProVI,
    adata: Any,
    cell_idx: np.ndarray,
    *,
    library_size: float,
    batch_indices: Sequence[int],
    protein_batch_mask: np.ndarray | None = None,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract ``(u, log1p_rna_norm, log1p_protein_native_posterior)`` for ``cell_idx``."""
    bio_prot_idx, _ = _bio_protein_indices(model)
    bio_prot_t = torch.as_tensor(bio_prot_idx, dtype=torch.long, device=model.device)
    eff_ref = _reference_protein_efficiency(model, batch_indices, protein_batch_mask=protein_batch_mask)

    loader_idx, inverse, _ = _loader_rows(adata, cell_idx)
    avail_full = model._protein_available(adata, loader_idx) if hasattr(model, "_protein_available") else None
    bio_avail_loaded = avail_full[:, bio_prot_idx] if avail_full is not None else None
    sp_mask = _sample_protein_mask_np(model) if bio_avail_loaded is None else None
    bio_sample_mask = sp_mask[:, bio_prot_idx] if sp_mask is not None else None

    u_parts: list[np.ndarray] = []
    rna_parts: list[np.ndarray] = []
    prot_parts: list[np.ndarray] = []

    loader = model._make_data_loader(adata=adata, indices=loader_idx, batch_size=batch_size, shuffle=False)
    cursor = 0
    with _eval_mode(model.module):
        for tensors in loader:
            tensors = _move_tensors_to_device(tensors, model.device)
            inf_out = model.module.inference(**model.module._get_inference_input(tensors))
            bsz = int(inf_out["qu"].loc.shape[0])
            u_parts.append(inf_out["qu"].loc.cpu().numpy().astype(np.float64))

            x = tensors[REGISTRY_KEYS.X_KEY].float()
            lib = x.sum(dim=-1, keepdim=True).clamp_min(1.0)
            rna_log = torch.log1p(float(library_size) * (x / lib)).cpu().numpy().astype(np.float32)
            rna_parts.append(rna_log)

            p_comp = model.module.protein_components(tensors, n_samples=1)
            eff_orig = _cell_observed_efficiency(model, tensors[REGISTRY_KEYS.BATCH_KEY]).clamp_min(1e-8)
            nat_harm = (p_comp["native_posterior"] / eff_orig) * eff_ref
            prot_log = (
                torch.log1p(nat_harm.index_select(-1, bio_prot_t).clamp_min(0.0)).cpu().numpy().astype(np.float32)
            )
            if bio_avail_loaded is not None:
                unmeas = ~bio_avail_loaded[cursor : cursor + bsz]
                if unmeas.any():
                    prot_log[unmeas] = np.nan
            elif bio_sample_mask is not None:
                s_codes = tensors[REGISTRY_KEYS.SAMPLE_KEY].reshape(-1).cpu().numpy().astype(np.int64)
                unmeas = ~bio_sample_mask[s_codes]
                if unmeas.any():
                    prot_log[unmeas] = np.nan
            if "unstained_mask" in tensors:
                unst = tensors["unstained_mask"].reshape(-1).detach().cpu().numpy() > 0.5
                if unst.any():
                    prot_log[unst, :] = np.nan
            prot_parts.append(prot_log)
            cursor += bsz

    u_all = np.concatenate(u_parts, axis=0)
    rna_all = np.concatenate(rna_parts, axis=0)
    prot_all = np.concatenate(prot_parts, axis=0)
    if inverse is not None:
        u_all = u_all[inverse]
        rna_all = rna_all[inverse]
        prot_all = prot_all[inverse]
    return u_all, rna_all, prot_all


def ot_counterfactual_pairing(
    model: HDProVI,
    adata: AnnData | Any | None = None,
    *,
    group1: str | Sequence[Any],
    group2: str | Sequence[Any],
    group_key: str | None = None,
    indices: Any | None = None,
    reg: float = 0.05,
    reg_m: float = 0.2,
    max_cells_per_group: int = 2000,
    library_size: float = 1e4,
    transform_batch: int | str | None = None,
    batch_size: int = 256,
    random_state: int = 0,
) -> dict[str, Any]:
    """Pair perturbed and control cells via unbalanced Sinkhorn OT in the shared ``u`` space.

    Inspired by CINEMA-OT-W and CellOT: computes an entropic unbalanced optimal transport
    coupling between ``group1`` (perturbed) and ``group2`` (control) cells directly in
    HDProVI's confounder-free shared cell-state space ``u`` (using pure NumPy/SciPy
    log-stabilized Sinkhorn). Finite ``reg_m`` (default ``0.2``) relaxes marginal constraints
    so differential abundance or unmatched cell states do not force cross-type mis-pairing;
    cells with ``marginal_mass_ratio < 0.1`` or absolute row-mass ratio ``row_mass * n1 < 0.05``
    are flagged ``low_support=True`` in ``group1_cells`` and masked to ``NaN`` in ``ite_rna``
    and ``ite_protein_native``. Non-convergence emits a ``UserWarning``.

    Returns model-free barycentric Individual Treatment Effects (ITEs) on library-normalized
    ``log1p`` RNA and ambient-clean, batch-efficiency-harmonized ``log1p`` native protein
    (``native_posterior``) alongside the coupling matrix and per-cell transport diagnostics.
    """
    model._check_if_trained(warn=False)
    if not np.isfinite(reg) or reg <= 0.0:
        raise ValueError(f"reg must be finite and > 0; got {reg!r}.")
    if np.isnan(reg_m) or reg_m <= 0.0:
        raise ValueError(f"reg_m must be > 0 (or np.inf for balanced OT); got {reg_m!r}.")
    if (
        isinstance(max_cells_per_group, bool)
        or not isinstance(max_cells_per_group, (int, np.integer))
        or max_cells_per_group < 2
    ):
        raise ValueError(f"max_cells_per_group must be an integer >= 2; got {max_cells_per_group!r}.")
    _validate_random_state(random_state)
    _check_library_size(library_size)
    batch_indices, batch_attr = _resolve_batch_indices(model, transform_batch)
    prot_batch_indices, prot_batch_mask = _resolve_protein_batch_spec(model, batch_indices, transform_batch)

    target = model._validate_anndata(adata)
    obs_df = model._get_obs_df(target)
    cell_idx = _resolve_cell_indices(target, indices)
    _, g1_names, _, g2_names = _resolve_donor_groups(model, target, group1=group1, group2=group2, group_key=group_key)
    sample_vals = obs_df[model.sample_key].iloc[cell_idx].astype(str).to_numpy()
    idx1 = cell_idx[np.isin(sample_vals, g1_names)]
    idx2 = cell_idx[np.isin(sample_vals, g2_names)]
    if idx1.size < 2 or idx2.size < 2:
        raise ValueError(
            f"ot_counterfactual_pairing requires >= 2 cells per group; got n1={idx1.size}, n2={idx2.size}."
        )

    rng = np.random.default_rng(int(random_state))
    if idx1.size > max_cells_per_group:
        idx1 = np.sort(rng.choice(idx1, size=int(max_cells_per_group), replace=False))
    if idx2.size > max_cells_per_group:
        idx2 = np.sort(rng.choice(idx2, size=int(max_cells_per_group), replace=False))

    u1, rna1, prot1 = _extract_observed_log_features(
        model,
        target,
        idx1,
        library_size=library_size,
        batch_indices=prot_batch_indices,
        protein_batch_mask=prot_batch_mask,
        batch_size=batch_size,
    )
    u2, rna2, prot2 = _extract_observed_log_features(
        model,
        target,
        idx2,
        library_size=library_size,
        batch_indices=prot_batch_indices,
        protein_batch_mask=prot_batch_mask,
        batch_size=batch_size,
    )

    # Squared Euclidean cost in u, median-normalized so reg is scale-invariant.
    u1_sq = np.sum(u1 * u1, axis=1, keepdims=True)
    u2_sq = np.sum(u2 * u2, axis=1, keepdims=True).T
    sq_dist = np.maximum(u1_sq + u2_sq - 2.0 * (u1 @ u2.T), 0.0)
    med_cost = float(np.median(sq_dist))
    cost_scale = med_cost if med_cost > 1e-12 else max(float(np.mean(sq_dist)), 1.0)
    cost_norm = sq_dist / cost_scale

    coupling, n_iter, converged = _unbalanced_sinkhorn_log(cost_norm, reg=float(reg), reg_m=float(reg_m))
    if not converged:
        warnings.warn(
            f"Unbalanced Sinkhorn OT did not converge within {n_iter} iterations "
            f"(reg={reg}, reg_m={reg_m}); inspect summary['converged'] or increase reg.",
            UserWarning,
            stacklevel=3,
        )
    row_mass = coupling.sum(axis=1)
    col_mass = coupling.sum(axis=0)
    row_ratio = row_mass * float(idx1.size)
    col_ratio = col_mass * float(idx2.size)
    row_med = float(np.median(row_ratio))
    col_med = float(np.median(col_ratio))
    row_mass_rel = row_ratio / max(row_med, 1e-12)
    col_mass_rel = col_ratio / max(col_med, 1e-12)
    low_support = (~np.isfinite(row_mass_rel)) | (row_mass_rel < 0.1) | (~np.isfinite(row_ratio)) | (row_ratio < 0.05)

    # Row-normalized barycentric transport weights W_{ij} = P_{ij} / sum_j P_{ij}.
    w_bary = coupling / np.maximum(row_mass[:, None], 1e-30)
    transport_cost = np.sum(w_bary * cost_norm, axis=1)
    best_j = np.argmax(coupling, axis=1)
    matched_u_dist = np.sqrt(sq_dist[np.arange(idx1.size), best_j])

    # Model-free paired ITEs: observed perturbed - barycentrically matched control.
    ite_rna_arr = rna1.astype(np.float64) - (w_bary @ rna2.astype(np.float64))
    if np.isfinite(prot2).all():
        ite_prot_arr = prot1.astype(np.float64) - (w_bary @ prot2.astype(np.float64))
    else:
        fin2 = np.isfinite(prot2).astype(np.float64)
        w_denom = w_bary @ fin2
        ctrl_prot = np.where(
            w_denom >= 0.5, (w_bary @ np.nan_to_num(prot2, nan=0.0)) / np.maximum(w_denom, 0.5), np.nan
        )
        ite_prot_arr = prot1.astype(np.float64) - ctrl_prot

    if low_support.any():
        ite_rna_arr[low_support] = np.nan
        ite_prot_arr[low_support] = np.nan

    names1 = [str(target.obs_names[i]) for i in idx1]
    names2 = [str(target.obs_names[i]) for i in idx2]
    gene_names = _gene_names(model)
    _, prot_names = _bio_protein_indices(model)

    g1_df = pd.DataFrame(
        {
            "sample": obs_df[model.sample_key].iloc[idx1].astype(str).to_numpy(),
            "transport_cost": transport_cost.astype(np.float32),
            "marginal_mass_ratio": row_mass_rel.astype(np.float32),
            "low_support": low_support.astype(bool),
            "matched_control_cell": [names2[int(j)] for j in best_j],
            "matched_u_distance": matched_u_dist.astype(np.float32),
        },
        index=pd.Index(names1, name="cell_name"),
    )
    g2_df = pd.DataFrame(
        {
            "sample": obs_df[model.sample_key].iloc[idx2].astype(str).to_numpy(),
            "marginal_mass_ratio": col_mass_rel.astype(np.float32),
        },
        index=pd.Index(names2, name="cell_name"),
    )

    return {
        "coupling": coupling.astype(np.float32),
        "group1_cells": g1_df,
        "group2_cells": g2_df,
        "ite_rna": pd.DataFrame(ite_rna_arr.astype(np.float32), index=g1_df.index, columns=gene_names),
        "ite_protein_native": pd.DataFrame(ite_prot_arr.astype(np.float32), index=g1_df.index, columns=prot_names),
        "summary": {
            "n_group1_cells": int(idx1.size),
            "n_group2_cells": int(idx2.size),
            "n_low_support": int(low_support.sum()),
            "n_iterations": int(n_iter),
            "converged": bool(converged),
            "total_mass": float(coupling.sum()),
            "cost_scale_median_sq_u": float(cost_scale),
            "mean_transport_cost": float(np.mean(transport_cost)),
            "reg": float(reg),
            "reg_m": float(reg_m),
            "transform_batch": batch_attr,
        },
    }
