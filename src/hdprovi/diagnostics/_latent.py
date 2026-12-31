"""Latent disentanglement, donor posterior predictive checks, and cross-seed stability."""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist
from scvi import REGISTRY_KEYS
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, silhouette_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors

from hdprovi._ensemble import _check_same_cells
from hdprovi.model._cohort_v2 import audit_sample_effects as audit_sample_effects
from hdprovi.module._components import _eval_mode, _move_tensors_to_device

from ._protein import (
    _lookup_col,
    _measured_native,
    _raw_protein_frame,
    _safe_spearman,
    _sample_labels_for_obs,
    _stained_cell_mask,
)
from ._report import DiagnosticFlag, DiagnosticReport, DiagnosticThresholds

if TYPE_CHECKING:
    from collections.abc import Sequence

    from anndata import AnnData

    from hdprovi.model._hdprovi import HDProVI


@torch.inference_mode()
def _collect_latent_components(
    model: HDProVI,
    adata: Any,
    *,
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return posterior means ``(u, z_base, eps, z)`` in cell order for ``adata``."""
    loader = model._make_data_loader(adata=adata, batch_size=batch_size, shuffle=False)
    us: list[np.ndarray] = []
    z_bases: list[np.ndarray] = []
    eps_list: list[np.ndarray] = []
    zs: list[np.ndarray] = []
    with _eval_mode(model.module):
        for tensors in loader:
            tensors = _move_tensors_to_device(tensors, model.device)
            inf_out = model.module.inference(**model.module._get_inference_input(tensors))
            u_loc = inf_out["qu"].loc
            # Deterministic posterior mean of z_base and eps given u_loc
            sample_idx = tensors[REGISTRY_KEYS.SAMPLE_KEY]
            z_base, eps, _ = model.module.qz(u_loc, sample_idx, deterministic=True)
            z = z_base + eps
            us.append(u_loc.detach().cpu().numpy())
            z_bases.append(z_base.detach().cpu().numpy())
            eps_list.append(eps.detach().cpu().numpy())
            zs.append(z.detach().cpu().numpy())
    if not us:
        n_u = int(getattr(model.module, "n_latent_u", model.module.n_latent))
        n_z = int(model.module.n_latent)
        return (
            np.empty((0, n_u), dtype=np.float32),
            np.empty((0, n_z), dtype=np.float32),
            np.empty((0, n_z), dtype=np.float32),
            np.empty((0, n_z), dtype=np.float32),
        )
    return (
        np.concatenate(us, axis=0),
        np.concatenate(z_bases, axis=0),
        np.concatenate(eps_list, axis=0),
        np.concatenate(zs, axis=0),
    )


def _cv_balanced_accuracy(features: np.ndarray, labels: np.ndarray, *, max_splits: int = 5) -> float:
    """Stratified cross-validated linear-probe balanced accuracy (fold-local standardization)."""
    feats = np.asarray(features, dtype=np.float64)
    lbls = np.asarray(labels)
    if feats.ndim != 2 or feats.shape[0] == 0 or not np.all(np.isfinite(feats)):
        return float("nan")
    uniq, counts = np.unique(lbls, return_counts=True)
    small_classes = uniq[counts < 2]
    if small_classes.size > 0:
        keep_classes = uniq[counts >= 2]
        if keep_classes.size < 2:
            return float("nan")
        warnings.warn(
            f"Excluding {small_classes.size} sample(s) with fewer than 2 cells from the "
            "cross-validated donor linear probe.",
            UserWarning,
            stacklevel=2,
        )
        keep_mask = np.isin(lbls, keep_classes)
        feats = feats[keep_mask]
        lbls = lbls[keep_mask]
        _, counts = np.unique(lbls, return_counts=True)
    if counts.size < 2:
        return float("nan")
    n_splits = int(min(max_splits, counts.min()))
    if n_splits < 2:
        return float("nan")

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
    preds = np.empty_like(lbls)
    for train_idx, test_idx in cv.split(feats, lbls):
        x_tr = feats[train_idx]
        x_te = feats[test_idx]
        mu = np.mean(x_tr, axis=0, keepdims=True)
        sd = np.std(x_tr, axis=0, keepdims=True)
        sd = np.where(sd > 1e-8, sd, 1.0)
        x_tr_norm = (x_tr - mu) / sd
        x_te_norm = (x_te - mu) / sd
        clf = LogisticRegression(max_iter=300, random_state=0)
        clf.fit(x_tr_norm, lbls[train_idx])
        preds[test_idx] = clf.predict(x_te_norm)
    return float(balanced_accuracy_score(lbls, preds))


def _knn_label_entropy(features: np.ndarray, labels: np.ndarray, *, k: int = 15, workers: int = 1) -> float:
    """Normalized kNN label mixing entropy in ``[0, 1]`` (1 = maximally mixed across samples)."""
    feats = np.asarray(features, dtype=np.float64)
    n_cells = feats.shape[0]
    if n_cells < 3 or not np.all(np.isfinite(feats)):
        return float("nan")
    _, inv_labels = np.unique(labels, return_inverse=True)
    n_classes = int(inv_labels.max()) + 1 if n_cells > 0 else 0
    if n_classes < 2:
        return float("nan")
    k_eff = min(int(k), n_cells - 1)
    max_ent = min(float(np.log(k_eff)), float(np.log(n_classes)))
    if k_eff < 2 or max_ent <= 0.0:
        return float("nan")
    tree = cKDTree(feats)
    _, indices = tree.query(feats, k=k_eff + 1, workers=int(workers))
    neigh_labels = inv_labels[indices[:, 1:]]
    # Exact multiplicity identity: H_i = -(1/k) * sum_m log(c_{i,m} / k) = -sum_g (n_g/k) log(n_g/k).
    # Sorting each row and extracting run lengths gives the exact class counts across all rows in O(N k log k).
    sorted_lbl = np.sort(neigh_labels, axis=1)
    is_new = np.empty_like(sorted_lbl, dtype=np.bool_)
    is_new[:, 0] = True
    if k_eff > 1:
        is_new[:, 1:] = sorted_lbl[:, 1:] != sorted_lbl[:, :-1]
    starts = np.flatnonzero(is_new.ravel())
    lengths = np.diff(np.append(starts, n_cells * k_eff))
    probs = np.arange(1, k_eff + 1, dtype=np.float64) / float(k_eff)
    ent_table = -probs * np.log(probs)
    mean_entropy = float(ent_table[lengths - 1].sum()) / float(n_cells)
    return float(mean_entropy / max_ent)


def check_latent_disentanglement(
    model: HDProVI,
    adata: AnnData | Any | None = None,
    *,
    cell_type_key: str | None = None,
    thresholds: DiagnosticThresholds | None = None,
    batch_size: int = 256,
) -> DiagnosticReport:
    """Audit ``u``/``eps``/``z`` disentanglement, residual collapse, and donor leakage.

    Parameters
    ----------
    model
        A trained :class:`~hdprovi.HDProVI` model.
    adata
        AnnData or MuData to use. Defaults to the object the model was set up with.
    cell_type_key
        Column of ``adata.obs`` with cell types, for the silhouette.
    thresholds
        Limits for the flags. ``None`` uses the defaults of :class:`~hdprovi.DiagnosticThresholds`.
    batch_size
        Cells per minibatch. It changes speed and memory only.
    """
    thr = DiagnosticThresholds() if thresholds is None else thresholds
    target = model._validate_anndata(adata)
    manager = model.get_anndata_manager(target, required=True)
    sample_codes = np.asarray(manager.get_from_registry(REGISTRY_KEYS.SAMPLE_KEY), dtype=np.int64).reshape(-1)
    uniq_samples, sample_counts = np.unique(sample_codes, return_counts=True)
    n_samples = int(uniq_samples.size)
    n_probe_samples = int(np.sum(sample_counts >= 2))

    u, z_base, eps, z = _collect_latent_components(model, target, batch_size=batch_size)
    n_cells = int(u.shape[0])
    flags: list[DiagnosticFlag] = []

    latents_finite = (
        np.all(np.isfinite(u)) and np.all(np.isfinite(z_base)) and np.all(np.isfinite(eps)) and np.all(np.isfinite(z))
    )
    if not latents_finite:
        flags.append(
            DiagnosticFlag(
                code="NUMERICAL_NONFINITE",
                severity="FAIL",
                scope="latent",
                target="latent",
                value=float("nan"),
                threshold=0.0,
                message="Non-finite (NaN or Inf) values encountered in posterior latent components (u/z_base/eps/z).",
            )
        )

    if n_cells > 0 and latents_finite:
        z_base_c = z_base - np.mean(z_base, axis=0, keepdims=True)
        eps_c = eps - np.mean(eps, axis=0, keepdims=True)
        z_base_var = float(np.mean(np.sum(z_base_c**2, axis=1)))
        eps_var = float(np.mean(np.sum(eps_c**2, axis=1)))
        r_eps = eps_var / float(np.fmax(z_base_var + eps_var, 1e-12))
        median_eps_norm = float(np.median(np.linalg.norm(eps, axis=1)))
    else:
        z_base_var = float("nan")
        eps_var = float("nan")
        r_eps = float("nan")
        median_eps_norm = float("nan")

    acc_u = _cv_balanced_accuracy(u, sample_codes)
    acc_z = _cv_balanced_accuracy(z, sample_codes)
    chance = 1.0 / max(n_probe_samples if n_probe_samples >= 2 else n_samples, 1)
    excess_u = (acc_u - chance) / max(1.0 - chance, 1e-12) if np.isfinite(acc_u) and chance < 1.0 else float("nan")
    knn_entropy_u = _knn_label_entropy(u, sample_codes)

    cell_type_sil = float("nan")
    if cell_type_key is not None and latents_finite and n_cells > 0:
        obs_df = model._get_obs_df(target)
        if cell_type_key not in obs_df.columns:
            raise KeyError(f"cell_type_key={cell_type_key!r} is absent from obs columns.")
        ct_series = obs_df[cell_type_key]
        valid_ct = ct_series.notna().to_numpy()
        ct_labels = ct_series[valid_ct].astype(str).to_numpy()
        if np.unique(ct_labels).size >= 2 and len(ct_labels) > np.unique(ct_labels).size:
            n_ct = len(ct_labels)
            cell_type_sil = float(
                silhouette_score(
                    u[valid_ct],
                    ct_labels,
                    sample_size=min(10_000, n_ct),
                    random_state=0,
                )
            )

    if latents_finite and n_cells >= 2 and (z_base_var < 1e-6 or (n_samples >= 2 and r_eps > 0.999)):
        flags.append(
            DiagnosticFlag(
                code="BIOLOGICAL_LATENT_COLLAPSE",
                severity="FAIL",
                scope="latent",
                target="z_base",
                value=z_base_var,
                threshold=1e-6,
                message=(
                    f"Biological latent z_base collapsed to near-zero variance (z_base_var={z_base_var:.4g}, "
                    f"r_eps={r_eps:.4g})."
                ),
            )
        )

    if latents_finite and n_samples >= 2 and np.isfinite(r_eps):
        if r_eps < thr.residual_collapse_fail:
            flags.append(
                DiagnosticFlag(
                    code="RESIDUAL_COLLAPSE",
                    severity="FAIL",
                    scope="latent",
                    target="eps",
                    value=r_eps,
                    threshold=thr.residual_collapse_fail,
                    message=(
                        f"Sample residual eps collapsed (r_eps={r_eps:.4g} < {thr.residual_collapse_fail:.4g}, "
                        f"median ||eps||={median_eps_norm:.4g})."
                    ),
                )
            )
        elif r_eps < thr.residual_collapse_warn:
            flags.append(
                DiagnosticFlag(
                    code="RESIDUAL_COLLAPSE",
                    severity="WARN",
                    scope="latent",
                    target="eps",
                    value=r_eps,
                    threshold=thr.residual_collapse_warn,
                    message=(
                        f"Sample residual eps is very small (r_eps={r_eps:.4g} < {thr.residual_collapse_warn:.4g})."
                    ),
                )
            )

    # Chance-normalized excess accuracy stays sensitive across both 2-donor and large (20+-donor) cohorts.
    if np.isfinite(excess_u) and excess_u > thr.donor_leakage_acc_u_warn:
        flags.append(
            DiagnosticFlag(
                code="DONOR_LEAKAGE_IN_U",
                severity="WARN",
                scope="latent",
                target="u",
                value=excess_u,
                threshold=thr.donor_leakage_acc_u_warn,
                message=(
                    f"Donor identity is strongly predictable from u (acc_u={acc_u:.3f}, "
                    f"excess_acc_u={excess_u:.3f} > {thr.donor_leakage_acc_u_warn:.2f}, "
                    f"acc_z={acc_z:.3f}, chance={chance:.3f})."
                ),
            )
        )

    if n_samples >= 2 and np.isfinite(knn_entropy_u) and knn_entropy_u < thr.knn_sample_entropy_warn:
        flags.append(
            DiagnosticFlag(
                code="LOW_SAMPLE_MIXING_IN_U",
                severity="WARN",
                scope="latent",
                target="u",
                value=knn_entropy_u,
                threshold=thr.knn_sample_entropy_warn,
                message=(
                    f"Local kNN sample mixing entropy in u is low "
                    f"(knn_sample_entropy_u={knn_entropy_u:.3f} < {thr.knn_sample_entropy_warn:.2f})."
                ),
            )
        )

    # Check pz_scale clamp if learn_z_u_prior_scale was enabled
    pz_scale = getattr(model.module, "pz_scale", None)
    pz_scale_clamped = False
    if isinstance(pz_scale, torch.nn.Parameter):
        min_log_scale = float(pz_scale.detach().min().item())
        if min_log_scale <= -3.9:
            pz_scale_clamped = True
            flags.append(
                DiagnosticFlag(
                    code="PZ_SCALE_CLAMPED",
                    severity="WARN",
                    scope="latent",
                    target="pz_scale",
                    value=min_log_scale,
                    threshold=-3.9,
                    message=f"Learned pz_scale hit the -4 clamp floor (min={min_log_scale:.3f}).",
                )
            )

    metrics = {
        "r_eps": r_eps,
        "z_base_var": z_base_var,
        "median_eps_norm": median_eps_norm,
        "sample_probe_acc_u": acc_u,
        "sample_probe_excess_acc_u": excess_u,
        "sample_probe_acc_z": acc_z,
        "sample_probe_chance": chance,
        "knn_sample_entropy_u": knn_entropy_u,
        "cell_type_silhouette_u": cell_type_sil,
        "pz_scale_clamped": pz_scale_clamped,
    }
    table = pd.DataFrame([metrics], index=["latent"])
    return DiagnosticReport(flags=flags, tables={"latent_disentanglement": table}, metrics=metrics, thresholds=thr)


def check_donor_ppc(
    model: HDProVI,
    adata: AnnData | Any | None = None,
    *,
    group_key: str | None = None,
    min_cells: int | None = None,
    decomp: Mapping[str, pd.DataFrame] | None = None,
    n_draws: int = 10,
    batch_size: int = 256,
    thresholds: DiagnosticThresholds | None = None,
) -> DiagnosticReport:
    """Donor-level (and optional donor x group) posterior predictive check + donor specificity.

    Compares observed raw means vs fitted posterior expected means per ``(sample[, group], protein)``
    on measured entries, computes standardized residuals (so perturbed donor-protein pairs rank #1),
    and evaluates own-donor vs permuted-donor prediction error (``donor_specificity_margin``).
    When ``group_key`` is set, strata with fewer than ``min_cells`` (default
    ``thresholds.ppc_min_cells_per_stratum``, 5) measured cells are excluded to avoid 1-cell shot noise.

    Parameters
    ----------
    model
        A trained :class:`~hdprovi.HDProVI` model.
    adata
        AnnData or MuData to use. Defaults to the object the model was set up with.
    group_key
        Column of ``adata.obs`` to split each donor by.
    min_cells
        Smallest number of measured cells per stratum. ``None`` uses 1, or the threshold's value with
        ``group_key``.
    decomp
        Output of :meth:`~hdprovi.HDProVI.get_protein_noise_decomposition`. ``None`` computes it.
    n_draws
        Posterior draws for the noise decomposition, when it is computed here.
    batch_size
        Cells per minibatch. It changes speed and memory only.
    thresholds
        Limits for the flags. ``None`` uses the defaults of :class:`~hdprovi.DiagnosticThresholds`.
    """
    thr = DiagnosticThresholds() if thresholds is None else thresholds
    eff_min_cells = (
        (thr.ppc_min_cells_per_stratum if group_key is not None else 1) if min_cells is None else int(min_cells)
    )
    if isinstance(min_cells, bool) or eff_min_cells < 1:
        raise ValueError(f"min_cells must be a positive integer; got {min_cells!r}.")
    target = model._validate_anndata(adata)
    if decomp is None:
        decomp = model.get_protein_noise_decomposition(
            target, n_draws=n_draws, batch_size=batch_size, impute_unmeasured=False
        )

    pred_df = decomp["observed"]
    raw_df = _raw_protein_frame(model, target, row_index=pred_df.index)
    sample_col = _sample_labels_for_obs(model, target, row_index=pred_df.index)
    if group_key is not None:
        obs_df = model._get_obs_df(target)
        if not obs_df.index.equals(pred_df.index):
            obs_df = obs_df.loc[pred_df.index]
        if group_key not in obs_df.columns:
            raise KeyError(f"group_key={group_key!r} is absent from obs columns.")
        na_mask = obs_df[group_key].isna().to_numpy()
        if na_mask.any():
            warnings.warn(
                f"group_key={group_key!r} has {int(na_mask.sum())} cell(s) with missing values; "
                "excluding them from donor PPC.",
                UserWarning,
                stacklevel=2,
            )
            keep_obs = ~na_mask
            pred_df = pred_df.loc[keep_obs]
            raw_df = raw_df.loc[keep_obs]
            sample_col = sample_col[keep_obs]
            obs_df = obs_df.loc[keep_obs]
        group_col = obs_df[group_key].astype(str).to_numpy()
        strata_keys = [f"{s}::{g}" for s, g in zip(sample_col, group_col, strict=True)]
    else:
        strata_keys = [str(s) for s in sample_col]

    strata_arr = np.asarray(strata_keys, dtype=object)
    prots = list(pred_df.columns)
    raw_cols = [_lookup_col(raw_df, p) for p in prots]
    pred_mat = pred_df.to_numpy(dtype=np.float64)
    raw_mat = raw_df[raw_cols].to_numpy(dtype=np.float64)
    n_obs = pred_mat.shape[0]
    flags: list[DiagnosticFlag] = []

    if n_obs > 0 and len(prots) > 0:
        pred_measured = _measured_native(model, target, pred_df)
        stained_ppc = _stained_cell_mask(model, target, pred_df.index)
        rows_idx = target.obs_names.get_indexer_for(pred_df.index)
        avail_ppc = model._protein_available(target, rows_idx)
        if avail_ppc is not None:
            mgr_ppc = model.get_anndata_manager(target, required=True)
            reg_prots = [str(n) for n in mgr_ppc.get_state_registry(REGISTRY_KEYS.PROTEIN_EXP_KEY).column_names]
            col_indices = [reg_prots.index(str(p)) for p in prots]
            measured_mat = avail_ppc[:, col_indices] & stained_ppc[:, None]
        else:
            measured_mat = np.broadcast_to(stained_ppc[:, None], pred_mat.shape).copy()
        nonfinite_pred = measured_mat & ~np.isfinite(pred_mat)
        if nonfinite_pred.any():
            flags.append(
                DiagnosticFlag(
                    code="NUMERICAL_NONFINITE",
                    severity="FAIL",
                    scope="sample",
                    target="protein",
                    value=float(nonfinite_pred.sum()),
                    threshold=0.0,
                    message=f"Donor PPC encountered {int(nonfinite_pred.sum())} non-finite predicted entries on measured cells.",
                )
            )
        valid_mat = np.isfinite(pred_measured) & stained_ppc[:, None] & np.isfinite(raw_mat)
        if "native" in decomp and len(decomp["native"]) > 0:
            nat_sub = decomp["native"].loc[pred_df.index, prots]
            valid_mat = valid_mat & np.isfinite(_measured_native(model, target, nat_sub))
    else:
        valid_mat = np.zeros_like(pred_mat, dtype=bool)
    pred_safe = np.where(valid_mat, pred_mat, 0.0)
    raw_safe = np.where(valid_mat, raw_mat, 0.0)

    n_skipped_min_cells = 0
    if n_obs > 0 and len(prots) > 0:
        unique_strata, strata_codes = np.unique(strata_arr, return_inverse=True)
        n_strata = len(unique_strata)
        st_ind = sparse.csr_matrix(
            (np.ones(n_obs, dtype=np.float64), (strata_codes, np.arange(n_obs))),
            shape=(n_strata, n_obs),
        )
        counts_mat = np.rint(st_ind @ valid_mat.astype(np.float64)).astype(np.int64)
        obs_sum_mat = st_ind @ raw_safe
        pred_sum_mat = st_ind @ pred_safe
        has_any = counts_mat > 0
        kept = counts_mat >= eff_min_cells
        n_skipped_min_cells = int((has_any & ~kept).sum())
        st_idx, p_idx = np.nonzero(kept)
        if st_idx.size:
            n_cells_vec = counts_mat[st_idx, p_idx]
            obs_mean_vec = obs_sum_mat[st_idx, p_idx] / n_cells_vec
            pred_mean_vec = pred_sum_mat[st_idx, p_idx] / n_cells_vec
            log2_err_vec = np.log2((obs_mean_vec + 1.0) / (pred_mean_vec + 1.0))
            ppc_table = pd.DataFrame(
                {
                    "stratum": unique_strata[st_idx].tolist(),
                    "protein": [prots[j] for j in p_idx],
                    "n_cells": n_cells_vec.astype(int),
                    "observed_mean": obs_mean_vec,
                    "predicted_mean": pred_mean_vec,
                    "log2_residual": log2_err_vec,
                    "abs_log2_residual": np.abs(log2_err_vec),
                }
            )
        else:
            ppc_table = pd.DataFrame()
    else:
        ppc_table = pd.DataFrame()

    if len(ppc_table):
        ppc_table = ppc_table.sort_values("abs_log2_residual", ascending=False).reset_index(drop=True)
        ppc_corr = _safe_spearman(
            np.log1p(ppc_table["observed_mean"].to_numpy(dtype=np.float64)),
            np.log1p(ppc_table["predicted_mean"].to_numpy(dtype=np.float64)),
        )
        within_rhos: list[float] = []
        for _, grp in ppc_table.groupby("protein", sort=False):
            r_p = _safe_spearman(
                np.log1p(grp["observed_mean"].to_numpy(dtype=np.float64)),
                np.log1p(grp["predicted_mean"].to_numpy(dtype=np.float64)),
            )
            if np.isfinite(r_p):
                within_rhos.append(r_p)
        ppc_within_prot_corr = float(np.median(within_rhos)) if within_rhos else float("nan")
        max_abs_res = float(ppc_table["abs_log2_residual"].max())
    else:
        ppc_corr = float("nan")
        ppc_within_prot_corr = float("nan")
        max_abs_res = float("nan")

    # Own-vs-permuted donor specificity on donor-level mean profiles (measured proteins)
    own_err = float("nan")
    other_err = float("nan")
    specificity_margin = float("nan")
    if n_obs > 0 and len(prots) > 0:
        donors, donor_codes = np.unique(sample_col, return_inverse=True)
        n_donors = len(donors)
        d_ind = sparse.csr_matrix(
            (np.ones(n_obs, dtype=np.float64), (donor_codes, np.arange(n_obs))),
            shape=(n_donors, n_obs),
        )
        d_cnt = d_ind @ valid_mat.astype(np.float64)
        log_raw = np.where(valid_mat, np.log1p(np.maximum(raw_safe, 0.0)), 0.0)
        log_pred = np.where(valid_mat, np.log1p(np.maximum(pred_safe, 0.0)), 0.0)
        d_obs_sum = d_ind @ log_raw
        d_pred_sum = d_ind @ log_pred
        active_donors = d_cnt.sum(axis=1) > 0
        with np.errstate(invalid="ignore", divide="ignore"):
            obs_arr = np.where(d_cnt > 0, d_obs_sum / np.maximum(d_cnt, 1.0), np.nan)[active_donors]
            pred_arr = np.where(d_cnt > 0, d_pred_sum / np.maximum(d_cnt, 1.0), np.nan)[active_donors]
        if obs_arr.shape[0] >= 2:
            own_errs: list[float] = []
            other_errs: list[float] = []
            n_d = obs_arr.shape[0]
            for i in range(n_d):
                valid_i = np.isfinite(obs_arr[i]) & np.isfinite(pred_arr[i])
                if not valid_i.any():
                    continue
                own_errs.append(float(np.mean((obs_arr[i, valid_i] - pred_arr[i, valid_i]) ** 2)))
                for j in range(n_d):
                    if i == j:
                        continue
                    valid_ij = np.isfinite(obs_arr[i]) & np.isfinite(pred_arr[j])
                    if valid_ij.any():
                        other_errs.append(float(np.mean((obs_arr[i, valid_ij] - pred_arr[j, valid_ij]) ** 2)))
            if own_errs and other_errs:
                own_err = float(np.mean(own_errs))
                other_err = float(np.mean(other_errs))
                specificity_margin = other_err - own_err

    if ppc_table.empty:
        flags.append(
            DiagnosticFlag(
                code="DONOR_PPC_NOT_TESTED",
                severity="WARN",
                scope="sample",
                target="protein",
                value=float(n_skipped_min_cells),
                threshold=float(eff_min_cells),
                message=(
                    f"The donor check tested nothing: all {n_skipped_min_cells} sample-protein strata with "
                    f"measured cells have fewer than {eff_min_cells} of them."
                ),
            )
        )
    if np.isfinite(ppc_corr) and ppc_corr < thr.ppc_min_corr_warn:
        flags.append(
            DiagnosticFlag(
                code="DONOR_PPC_LOW_CORRELATION",
                severity="WARN",
                scope="sample",
                target="protein",
                value=ppc_corr,
                threshold=thr.ppc_min_corr_warn,
                message=f"Donor PPC protein correlation is low (Spearman rho={ppc_corr:.3f}).",
            )
        )
    if np.isfinite(max_abs_res) and len(ppc_table):
        worst = ppc_table.iloc[0]
        worst_target = f"{worst['stratum']}:{worst['protein']}"
        if max_abs_res >= thr.ppc_max_abs_log2_residual_fail:
            flags.append(
                DiagnosticFlag(
                    code="DONOR_PPC_LARGE_RESIDUAL",
                    severity="FAIL",
                    scope="sample",
                    target=worst_target,
                    value=max_abs_res,
                    threshold=thr.ppc_max_abs_log2_residual_fail,
                    message=(
                        f"Severe donor PPC residual on {worst_target} "
                        f"(|log2 residual|={max_abs_res:.2f} >= {thr.ppc_max_abs_log2_residual_fail:.2f})."
                    ),
                )
            )
        elif max_abs_res >= thr.ppc_max_abs_log2_residual_warn:
            flags.append(
                DiagnosticFlag(
                    code="DONOR_PPC_LARGE_RESIDUAL",
                    severity="WARN",
                    scope="sample",
                    target=worst_target,
                    value=max_abs_res,
                    threshold=thr.ppc_max_abs_log2_residual_warn,
                    message=(
                        f"Large donor PPC residual on {worst_target} "
                        f"(|log2 residual|={max_abs_res:.2f} >= {thr.ppc_max_abs_log2_residual_warn:.2f})."
                    ),
                )
            )
    if np.isfinite(specificity_margin) and specificity_margin < thr.ppc_specificity_min_margin:
        flags.append(
            DiagnosticFlag(
                code="DONOR_PPC_NONSPECIFIC",
                severity="WARN",
                scope="sample",
                target="donor_specificity",
                value=specificity_margin,
                threshold=thr.ppc_specificity_min_margin,
                message=(
                    f"Own-donor prediction MSE ({own_err:.4f}) is not better than permuted-donor MSE ({other_err:.4f})."
                ),
            )
        )

    metrics = {
        "ppc_protein_spearman": ppc_corr,
        "ppc_within_protein_spearman": ppc_within_prot_corr,
        "ppc_max_abs_log2_residual": max_abs_res,
        "ppc_own_donor_mse": own_err,
        "ppc_permuted_donor_mse": other_err,
        "ppc_donor_specificity_margin": specificity_margin,
        "ppc_n_strata_skipped_min_cells": int(n_skipped_min_cells),
    }
    return DiagnosticReport(flags=flags, tables={"donor_ppc": ppc_table}, metrics=metrics, thresholds=thr)


def latent_stability(
    embeddings_by_seed: Mapping[Any, np.ndarray] | Sequence[np.ndarray],
    *,
    k: int = 15,
    max_cells: int = 2000,
    random_state: int = 0,
) -> dict[str, Any]:
    """Rotation-invariant cross-seed latent stability via kNN overlap and distance rank correlation.

    Parameters
    ----------
    embeddings_by_seed
        Mapping ``seed -> (n_cells, n_dim)`` or sequence of ``>= 2`` aligned embedding matrices.
    k
        Number of nearest neighbors per cell for Jaccard overlap.
    max_cells
        Maximum number of cells subsampled deterministically for pairwise distance rank correlation.
    random_state
        Seed for deterministic cell subsampling when ``n_cells > max_cells``.

    Returns
    -------
    dict
        Keys ``knn_overlap_mean``, ``knn_overlap_min``, ``distance_spearman_mean``,
        ``distance_spearman_min``, and ``pairwise`` (DataFrame of all seed pairs).
        The kNN overlap is ``NaN`` (with a warning) when ``k`` reaches ``n_cells - 1``, and
        both metrics are ``NaN`` for a pair with a constant embedding: neither case can
        tell stable from unstable embeddings.
    """
    if isinstance(embeddings_by_seed, Mapping):
        seed_keys = list(embeddings_by_seed.keys())
        mats = [np.asarray(embeddings_by_seed[s], dtype=np.float64) for s in seed_keys]
    else:
        mats = [np.asarray(m, dtype=np.float64) for m in embeddings_by_seed]
        seed_keys = list(range(len(mats)))

    if len(mats) < 2:
        raise ValueError("latent_stability requires at least two seed embeddings.")
    if k < 1:
        raise ValueError("k must be >= 1.")
    if max_cells < 2:
        raise ValueError("max_cells must be >= 2.")
    n_cells = mats[0].shape[0]
    if n_cells < 2:
        raise ValueError("latent_stability requires at least 2 cells.")
    for mat in mats:
        if mat.ndim != 2 or mat.shape[0] != n_cells:
            raise ValueError("All seed embeddings must be 2D arrays with the same number of cells.")

    if n_cells > max_cells:
        rng = np.random.default_rng(random_state)
        sub = np.sort(rng.choice(n_cells, size=max_cells, replace=False))
        mats = [m[sub] for m in mats]
        n_cells = max_cells

    k_eff = min(k, max(n_cells - 1, 1))
    saturated = k_eff >= n_cells - 1
    if saturated:
        warnings.warn(
            f"k={k} reaches n_cells - 1 = {n_cells - 1}: every other cell is a neighbour, so the kNN "
            "overlap is 1.0 for any embedding and is reported as NaN. Use more cells or a smaller k.",
            UserWarning,
            stacklevel=2,
        )
    constant = [bool(np.all(np.ptp(mat, axis=0) <= 1e-12)) for mat in mats]
    if any(constant):
        warnings.warn(
            f"Seed embedding(s) {[seed_keys[i] for i, c in enumerate(constant) if c]} are constant, so "
            "their neighbours and distances carry no information; their pairs are reported as NaN.",
            UserWarning,
            stacklevel=2,
        )
    knn_sets: list[list[set[int]]] = []
    dist_vecs: list[np.ndarray] = []
    for mat in mats:
        nn = NearestNeighbors(n_neighbors=k_eff + 1, metric="euclidean").fit(mat)
        nbrs = nn.kneighbors(mat, return_distance=False)[:, 1:]
        knn_sets.append([set(row.tolist()) for row in nbrs])
        dist_vecs.append(pdist(mat, metric="euclidean"))

    rows: list[dict[str, Any]] = []
    for i in range(len(mats)):
        for j in range(i + 1, len(mats)):
            jaccards = [
                len(knn_sets[i][c] & knn_sets[j][c]) / max(len(knn_sets[i][c] | knn_sets[j][c]), 1)
                for c in range(n_cells)
            ]
            uninformative = constant[i] or constant[j]
            knn_ov = float("nan") if saturated or uninformative else float(np.mean(jaccards))
            rho = float("nan") if uninformative else _safe_spearman(dist_vecs[i], dist_vecs[j])
            rows.append(
                {
                    "seed_a": seed_keys[i],
                    "seed_b": seed_keys[j],
                    "knn_overlap": knn_ov,
                    "distance_spearman": rho,
                }
            )
    pair_df = pd.DataFrame(rows)
    return {
        "knn_overlap_mean": float(pair_df["knn_overlap"].mean()),
        "knn_overlap_min": float(pair_df["knn_overlap"].min()),
        "distance_spearman_mean": float(pair_df["distance_spearman"].mean()),
        "distance_spearman_min": float(pair_df["distance_spearman"].min()),
        "pairwise": pair_df,
    }


def check_seed_stability(
    seed_results: Mapping[Any, Any] | Sequence[Any],
    *,
    component: str = "native_posterior",
    thresholds: DiagnosticThresholds | None = None,
) -> DiagnosticReport:
    """Assess cross-seed stability on embeddings or per-seed protein decompositions.

    Accepts:

    - Mapping ``seed -> np.ndarray`` (or sequence of arrays) of latent embeddings, OR
    - Mapping ``seed -> dict`` containing ``"latent"`` and/or ``"decomposition"``
      (output of :meth:`~hdprovi.HDProVI.get_protein_noise_decomposition`), OR
    - Mapping ``seed -> pd.DataFrame`` of native protein estimates.

    Parameters
    ----------
    seed_results
        Results per training seed, in one of the forms above.
    component
        Which decomposition table to compare.
    thresholds
        Limits for the flags. ``None`` uses the defaults of :class:`~hdprovi.DiagnosticThresholds`.
    """
    thr = DiagnosticThresholds() if thresholds is None else thresholds
    flags: list[DiagnosticFlag] = []
    tables: dict[str, pd.DataFrame] = {}
    metrics: dict[str, Any] = {}

    if isinstance(seed_results, dict) or hasattr(seed_results, "items"):
        items = dict(seed_results.items())
    else:
        items = dict(enumerate(seed_results))

    if len(items) < 2:
        raise ValueError("check_seed_stability requires at least two seeds.")

    import xarray as xr

    first = next(iter(items.values()))
    embeddings: dict[Any, np.ndarray] = {}
    embedding_indices: dict[Any, pd.Index] = {}
    native_frames: dict[Any, pd.DataFrame] = {}
    fg_frames: dict[Any, pd.DataFrame] = {}

    if isinstance(first, np.ndarray):
        embeddings = {k: np.asarray(v, dtype=np.float64) for k, v in items.items()}
    elif isinstance(first, pd.DataFrame):
        native_frames = dict(items)
    elif isinstance(first, xr.Dataset):
        for k, ds in items.items():
            if not isinstance(ds, xr.Dataset):
                raise TypeError(f"Inconsistent seed_results element type for seed {k!r}: {type(ds)}.")
            if component in ds.data_vars:
                nat_key: str | None = component
            elif component == "native_posterior" and "native" in ds.data_vars:
                nat_key = "native"
            elif component != "native_posterior":
                raise KeyError(
                    f"Requested component {component!r} is absent from seed {k!r} xarray.Dataset "
                    f"(available data_vars: {list(ds.data_vars)})."
                )
            else:
                nat_key = None
            if nat_key is not None:
                nat_da = ds[nat_key]
                if "draw" in nat_da.dims:
                    nat_da = nat_da.mean(dim="draw")
                row_dim = next((d for d in nat_da.dims if d != "protein"), nat_da.dims[0])
                nat_arr = nat_da.transpose(row_dim, "protein").values
                row_idx = ds.coords[row_dim].values if row_dim in ds.coords else np.arange(nat_arr.shape[0])
                prot_cols = ds.coords["protein"].values if "protein" in ds.coords else np.arange(nat_arr.shape[1])
                native_frames[k] = pd.DataFrame(nat_arr, index=row_idx, columns=prot_cols)
            fg_key = (
                "foreground_probability"
                if "foreground_probability" in ds.data_vars
                else ("protein_foreground_probability" if "protein_foreground_probability" in ds.data_vars else None)
            )
            if fg_key is not None:
                fg_da = ds[fg_key]
                if "draw" in fg_da.dims:
                    fg_da = fg_da.mean(dim="draw")
                row_dim = next((d for d in fg_da.dims if d != "protein"), fg_da.dims[0])
                fg_arr = fg_da.transpose(row_dim, "protein").values
                row_idx = ds.coords[row_dim].values if row_dim in ds.coords else np.arange(fg_arr.shape[0])
                prot_cols = ds.coords["protein"].values if "protein" in ds.coords else np.arange(fg_arr.shape[1])
                fg_frames[k] = pd.DataFrame(fg_arr, index=row_idx, columns=prot_cols)
            if "latent" in ds.data_vars:
                lat_da = ds["latent"]
                lat_arr = np.asarray(lat_da.values, dtype=np.float64)
                lat_row_dim = lat_da.dims[0]
                lat_idx = (
                    pd.Index(ds.coords[lat_row_dim].values)
                    if lat_row_dim in ds.coords
                    else pd.RangeIndex(lat_arr.shape[0])
                )
                embeddings[k] = lat_arr
                embedding_indices[k] = lat_idx
        if embedding_indices and len(embedding_indices) == len(items):
            emb_keys = list(embedding_indices.keys())
            ref_emb_idx = embedding_indices[emb_keys[0]]
            for s in emb_keys[1:]:
                _check_same_cells(embedding_indices[s], ref_emb_idx, s, emb_keys[0])
                if not embedding_indices[s].equals(ref_emb_idx):
                    order = embedding_indices[s].get_indexer_for(ref_emb_idx)
                    embeddings[s] = embeddings[s][order]
        if not embeddings and not native_frames:
            raise ValueError("xarray.Dataset seed_results must contain 'native' and/or 'latent' data_vars.")
    elif isinstance(first, Mapping):
        if any("latent" in v for v in items.values()):
            if not all("latent" in v for v in items.values()):
                raise KeyError("Some seeds contain 'latent' while others do not.")
            embeddings = {k: np.asarray(v["latent"], dtype=np.float64) for k, v in items.items()}

        has_decomp = any("decomposition" in v for v in items.values())
        has_direct_frames = any(
            isinstance(v.get(component), pd.DataFrame)
            or isinstance(v.get("native"), pd.DataFrame)
            or isinstance(v.get("native_posterior"), pd.DataFrame)
            for v in items.values()
        )
        if has_decomp:
            if not all("decomposition" in v for v in items.values()):
                raise KeyError("Some seeds contain 'decomposition' while others do not.")
            sub_maps = {k: v["decomposition"] for k, v in items.items()}
        elif has_direct_frames:
            sub_maps = items
        else:
            sub_maps = {}

        if sub_maps:
            if all(component in m for m in sub_maps.values()):
                use_k = component
            elif component == "native_posterior" and all("native" in m for m in sub_maps.values()):
                use_k = "native"
            else:
                raise KeyError(
                    f"Requested component {component!r} is missing from one or more seed decomposition mappings."
                )
            native_frames = {k: m[use_k] for k, m in sub_maps.items()}
            if all("foreground_probability" in m for m in sub_maps.values()):
                fg_frames = {k: m["foreground_probability"] for k, m in sub_maps.items()}
        elif component != "native_posterior" and not embeddings:
            raise KeyError(f"Requested component {component!r} is missing from seed_results mappings.")

        if not embeddings and not native_frames:
            raise ValueError(
                "Mapping seed_results must contain 'native', 'latent', or 'decomposition' entries across all seeds."
            )
    else:
        raise TypeError(f"Unsupported seed_results element type: {type(first)}.")

    if embeddings:
        lat_stab = latent_stability(embeddings)
        metrics["seed_knn_overlap_mean"] = lat_stab["knn_overlap_mean"]
        metrics["seed_knn_overlap_min"] = lat_stab["knn_overlap_min"]
        metrics["seed_distance_spearman_mean"] = lat_stab["distance_spearman_mean"]
        metrics["seed_distance_spearman_min"] = lat_stab["distance_spearman_min"]
        tables["seed_latent_stability"] = lat_stab["pairwise"]
        constant_any = any(bool(np.all(np.ptp(m, axis=0) <= 1e-12)) for m in embeddings.values())
        if constant_any:
            flags.append(
                DiagnosticFlag(
                    code="SEED_LATENT_INSTABILITY",
                    severity="WARN",
                    scope="latent",
                    target="embedding",
                    value=0.0,
                    threshold=thr.seed_knn_overlap_warn,
                    message="One or more seed embeddings collapsed to a constant vector.",
                )
            )
        elif (np.isfinite(lat_stab["knn_overlap_min"]) and lat_stab["knn_overlap_min"] < thr.seed_knn_overlap_warn) or (
            np.isfinite(lat_stab["knn_overlap_mean"]) and lat_stab["knn_overlap_mean"] < thr.seed_knn_overlap_warn
        ):
            worst_ov = (
                lat_stab["knn_overlap_min"]
                if np.isfinite(lat_stab["knn_overlap_min"])
                else lat_stab["knn_overlap_mean"]
            )
            flags.append(
                DiagnosticFlag(
                    code="SEED_LATENT_INSTABILITY",
                    severity="WARN",
                    scope="latent",
                    target="embedding",
                    value=float(worst_ov),
                    threshold=thr.seed_knn_overlap_warn,
                    message=(
                        f"Cross-seed kNN overlap is low (min={lat_stab['knn_overlap_min']:.3f}, "
                        f"mean={lat_stab['knn_overlap_mean']:.3f} < {thr.seed_knn_overlap_warn:.2f})."
                    ),
                )
            )

    if native_frames:
        seed_keys = list(native_frames.keys())
        ref_index = native_frames[seed_keys[0]].index
        prots = list(native_frames[seed_keys[0]].columns)
        for s in seed_keys[1:]:
            if set(native_frames[s].columns) != set(prots):
                raise ValueError(f"Seed {s!r} protein columns do not match seed {seed_keys[0]!r}.")
            _check_same_cells(native_frames[s].index, ref_index, s, seed_keys[0])
            if not native_frames[s].index.equals(ref_index):
                native_frames[s] = native_frames[s].reindex(ref_index)
            if fg_frames and s in fg_frames:
                _check_same_cells(fg_frames[s].index, ref_index, s, seed_keys[0])
                if not fg_frames[s].index.equals(ref_index):
                    fg_frames[s] = fg_frames[s].reindex(ref_index)
        prot_rows: list[dict[str, Any]] = []
        for prot in prots:
            vecs = [native_frames[s][prot].to_numpy(dtype=np.float64) for s in seed_keys]
            is_const_seed = []
            is_var_seed = []
            for v in vecs:
                fin = np.isfinite(v)
                if fin.sum() >= 3:
                    if np.std(v[fin]) <= 1e-12:
                        is_const_seed.append(True)
                        is_var_seed.append(False)
                    else:
                        is_const_seed.append(False)
                        is_var_seed.append(True)
                else:
                    is_const_seed.append(False)
                    is_var_seed.append(False)
            mixed_collapse = any(is_const_seed) and any(is_var_seed)

            pair_rhos: list[float] = []
            for i in range(len(vecs)):
                for j in range(i + 1, len(vecs)):
                    pair_rhos.append(_safe_spearman(vecs[i], vecs[j]))
            finite_rhos = [r for r in pair_rhos if np.isfinite(r)]
            med_rho = float(np.median(finite_rhos)) if finite_rhos else float("nan")
            min_rho = float(np.min(finite_rhos)) if finite_rhos else float("nan")
            fg_sd = float("nan")
            if fg_frames and all(s in fg_frames and prot in fg_frames[s].columns for s in seed_keys):
                fg_stack = np.stack([fg_frames[s][prot].to_numpy(dtype=np.float64) for s in seed_keys], axis=0)
                valid_cols = np.isfinite(fg_stack).sum(axis=0) >= 2
                if valid_cols.any():
                    fg_sd = float(np.nanmean(np.nanstd(fg_stack[:, valid_cols], axis=0, ddof=1)))
            if mixed_collapse:
                flags.append(
                    DiagnosticFlag(
                        code="SEED_INSTABILITY",
                        severity="WARN",
                        scope="protein",
                        target=str(prot),
                        value=0.0,
                        threshold=thr.seed_protein_spearman_warn,
                        message=(
                            f"Protein {prot!r} collapsed to a constant vector in one or more seeds while "
                            "varying in others."
                        ),
                    )
                )
            elif np.isfinite(min_rho) and min_rho < thr.seed_protein_spearman_warn:
                flags.append(
                    DiagnosticFlag(
                        code="SEED_INSTABILITY",
                        severity="WARN",
                        scope="protein",
                        target=str(prot),
                        value=min_rho,
                        threshold=thr.seed_protein_spearman_warn,
                        message=(
                            f"Protein {prot!r} has unstable native estimates across seeds "
                            f"(min Spearman={min_rho:.3f}, median={med_rho:.3f} < {thr.seed_protein_spearman_warn:.2f})."
                        ),
                    )
                )
            prot_rows.append(
                {
                    "protein": prot,
                    "median_spearman": med_rho,
                    "min_spearman": min_rho,
                    "fg_prob_sd": fg_sd,
                }
            )
        if prot_rows:
            prot_table = pd.DataFrame(prot_rows).set_index("protein")
            finite_sp = prot_table["median_spearman"].dropna()
            finite_min_sp = prot_table["min_spearman"].dropna()
            metrics["seed_protein_median_spearman"] = float(finite_sp.median()) if len(finite_sp) else float("nan")
            metrics["seed_protein_min_spearman"] = float(finite_min_sp.min()) if len(finite_min_sp) else float("nan")
        else:
            prot_table = pd.DataFrame(columns=["median_spearman", "min_spearman", "fg_prob_sd"])
            prot_table.index.name = "protein"
            metrics["seed_protein_median_spearman"] = float("nan")
            metrics["seed_protein_min_spearman"] = float("nan")
        tables["seed_protein_stability"] = prot_table

    return DiagnosticReport(flags=flags, tables=tables, metrics=metrics, thresholds=thr)


def latent_active_units(
    latent: np.ndarray,
    *,
    threshold: float = 0.01,
) -> dict[str, Any]:
    """Measure active latent dimensions and variance spectrum (Burda et al. 2016 + participation ratio).

    Parameters
    ----------
    latent
        2D array of posterior latent means ``(n_cells, n_dims)`` (for example ``u`` or ``z``).
    threshold
        Minimum across-cell variance for a dimension to count as active.

    Returns
    -------
    dict
        ``n_active``, ``n_total``, ``active_fraction``, ``effective_rank``
        (participation ratio ``(sum var)^2 / sum(var^2)``), ``min_var``, ``median_var``,
        ``max_var``, and ``dim_variances`` (1D float64 array).
    """
    arr = np.asarray(latent, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] == 0:
        raise ValueError(f"latent must be a 2D array with >= 2 rows and >= 1 column; got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("latent contains non-finite values.")
    dim_vars = np.var(arr, axis=0, ddof=0)
    n_total = int(arr.shape[1])
    n_active = int(np.sum(dim_vars > float(threshold)))
    var_sum = float(np.sum(dim_vars))
    var_sq_sum = float(np.sum(dim_vars**2))
    eff_rank = float((var_sum**2) / var_sq_sum) if var_sq_sum > 0.0 else 0.0
    return {
        "n_active": n_active,
        "n_total": n_total,
        "active_fraction": float(n_active / n_total),
        "effective_rank": eff_rank,
        "min_var": float(np.min(dim_vars)),
        "median_var": float(np.median(dim_vars)),
        "max_var": float(np.max(dim_vars)),
        "dim_variances": dim_vars,
    }


def evaluate_modality_alignment(
    u_a: np.ndarray,
    u_b: np.ndarray,
    *,
    labels: Sequence[Any] | np.ndarray | None = None,
    k: int = 15,
    recall_k: int = 10,
    max_cells: int = 5000,
    random_state: int = 0,
) -> dict[str, float]:
    """Evaluate paired cross-modal alignment strictly in latent space (never UMAP).

    Computes paired L2/cosine distance, **FOSCTTM** (Fraction of Samples Closer Than the
    True Match, lower is better), **modality mixing** in the joint kNN graph (``0.5`` is ideal
    opposite-modality neighbor fraction; ``modality_mixing`` is normalized to ``[0, 1]`` where
    ``1.0`` is ideal), bidirectional **Recall@k**, and optional bidirectional cross-latent
    kNN label transfer accuracy and Macro-F1 (UniVI-style alignment evaluation).

    Parameters
    ----------
    u_a, u_b
        Paired latent mean arrays ``(n_cells, n_dims)`` for the same cells in two views
        (for example ``u_CITE`` vs. ``u_RNA_only``).
    labels
        Optional 1D cell-type labels aligned to the rows of ``u_a`` / ``u_b``.
    k
        Neighborhood size for modality mixing and cross-latent kNN label transfer.
    recall_k
        Neighborhood size for bidirectional true-match Recall@k.
    max_cells
        Subsample cap (seeded) for quadratic FOSCTTM / Recall@k distance matrices.
    random_state
        RNG seed for subsampling.
    """
    a = np.asarray(u_a, dtype=np.float64)
    b = np.asarray(u_b, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2 or a.shape != b.shape or a.shape[0] < 3:
        raise ValueError(f"u_a and u_b must have matching 2D shape with >= 3 rows; got {a.shape} and {b.shape}.")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("u_a and u_b must contain finite values.")

    n_all = int(a.shape[0])
    diff = a - b
    l2 = np.linalg.norm(diff, axis=1)
    a_norm = np.linalg.norm(a, axis=1)
    b_norm = np.linalg.norm(b, axis=1)
    denom = np.maximum(a_norm * b_norm, 1e-12)
    cos = np.sum(a * b, axis=1) / denom

    if n_all > int(max_cells):
        rng = np.random.default_rng(int(random_state))
        idx = np.sort(rng.choice(n_all, size=int(max_cells), replace=False))
    else:
        idx = np.arange(n_all)

    a_sub = a[idx]
    b_sub = b[idx]
    n_sub = int(a_sub.shape[0])

    # Squared Euclidean cross-distance matrix D[i, j] = ||a_sub[i] - b_sub[j]||^2
    aa = np.sum(a_sub * a_sub, axis=1, keepdims=True)
    bb = np.sum(b_sub * b_sub, axis=1, keepdims=True)
    dist_sq = np.maximum(aa + bb.T - 2.0 * (a_sub @ b_sub.T), 0.0)
    diag = np.diag(dist_sq)
    # FOSCTTM: average of a->b and b->a fraction strictly closer than the paired true match
    foscttm_a2b = float(np.mean(np.sum(dist_sq < diag[:, None], axis=1) / max(n_sub - 1, 1)))
    foscttm_b2a = float(np.mean(np.sum(dist_sq < diag[None, :], axis=0) / max(n_sub - 1, 1)))
    foscttm = 0.5 * (foscttm_a2b + foscttm_b2a)

    rk = min(int(recall_k), n_sub)
    # Recall@k: fraction of cells whose paired match sits among the top-rk nearest cross-modality cells
    rank_a2b = np.sum(dist_sq < diag[:, None], axis=1)
    rank_b2a = np.sum(dist_sq < diag[None, :], axis=0)
    recall_a2b = float(np.mean(rank_a2b < rk))
    recall_b2a = float(np.mean(rank_b2a < rk))

    # Modality mixing in joint [a_sub; b_sub] kNN graph (excluding self)
    k_eff = min(int(k), 2 * n_sub - 1)
    joint = np.vstack([a_sub, b_sub])
    mod_ids = np.concatenate([np.zeros(n_sub, dtype=np.int8), np.ones(n_sub, dtype=np.int8)])
    nn = NearestNeighbors(n_neighbors=k_eff + 1, metric="euclidean").fit(joint)
    nbrs = nn.kneighbors(joint, return_distance=False)[:, 1:]
    opp_frac = float(np.mean(mod_ids[nbrs] != mod_ids[:, None]))
    mixing_norm = float(2.0 * min(opp_frac, 1.0 - opp_frac))

    out: dict[str, float] = {
        "n_cells": float(n_all),
        "n_eval": float(n_sub),
        "l2_mean": float(np.mean(l2)),
        "l2_median": float(np.median(l2)),
        "cosine_mean": float(np.mean(cos)),
        "foscttm": foscttm,
        "foscttm_a_to_b": foscttm_a2b,
        "foscttm_b_to_a": foscttm_b2a,
        "recall_at_k_a_to_b": recall_a2b,
        "recall_at_k_b_to_a": recall_b2a,
        "modality_mixing_opp_frac": opp_frac,
        "modality_mixing": mixing_norm,
    }

    if labels is not None:
        lbl = np.asarray(labels)[idx]
        valid = pd.notna(lbl)
        if int(valid.sum()) >= max(k_eff + 1, 5):
            a_v, b_v, y_v = a_sub[valid], b_sub[valid], lbl[valid].astype(str)
            if np.unique(y_v).size >= 2:
                k_clf = min(int(k), len(y_v) - 1)
                clf_a = KNeighborsClassifier(n_neighbors=k_clf, metric="euclidean").fit(a_v, y_v)
                pred_b = clf_a.predict(b_v)
                clf_b = KNeighborsClassifier(n_neighbors=k_clf, metric="euclidean").fit(b_v, y_v)
                pred_a = clf_b.predict(a_v)
                out["knn_acc_a_to_b"] = float(accuracy_score(y_v, pred_b))
                out["knn_macro_f1_a_to_b"] = float(f1_score(y_v, pred_b, average="macro", zero_division=0))
                out["knn_acc_b_to_a"] = float(accuracy_score(y_v, pred_a))
                out["knn_macro_f1_b_to_a"] = float(f1_score(y_v, pred_a, average="macro", zero_division=0))
    return out


def check_drvi_posterior_collapse(
    model: HDProVI,
    adata: AnnData | Any | None = None,
    *,
    thresholds: DiagnosticThresholds | None = None,
    vanished_threshold: float | None = None,
    batch_size: int = 256,
) -> DiagnosticReport:
    """Audit DRVI split posterior collapse (vanished dimensions) and active-dimension count.

    Uses :meth:`~hdprovi.HDProVI.get_latent_dimension_stats` to identify vanished splits
    (``max(|z_k|) < vanished_threshold``) and emits:

    - ``FAIL`` (``DRVI_ALL_SPLITS_VANISHED``) when every split has collapsed,
    - ``WARN`` (``DRVI_POSTERIOR_COLLAPSE``) when the vanished fraction exceeds
      ``thresholds.drvi_max_vanished_fraction``.

    Parameters
    ----------
    model
        A trained :class:`~hdprovi.HDProVI` instance (typically with ``decoder_mode="drvi"``).
    adata
        Optional AnnData or MuData (defaults to ``model.adata``).
    thresholds
        Optional :class:`~hdprovi.DiagnosticThresholds` overriding defaults.
    vanished_threshold
        Optional override for ``thresholds.drvi_vanished_threshold``.
    batch_size
        Minibatch size for streaming evaluation.
    """
    thr = DiagnosticThresholds() if thresholds is None else thresholds
    v_thr = float(thr.drvi_vanished_threshold if vanished_threshold is None else vanished_threshold)
    stats_df = model.get_latent_dimension_stats(
        adata=adata,
        vanished_threshold=v_thr,
        batch_size=batch_size,
    )
    n_total = int(stats_df.attrs["n_total_dims"])
    n_active = int(stats_df.attrs["n_active_dims"])
    n_vanished = int(stats_df.attrs["n_vanished_dims"])
    van_frac = float(stats_df.attrs["vanished_fraction"])
    eff_rank = float(stats_df.attrs["effective_rank"])

    flags: list[DiagnosticFlag] = []
    if n_active == 0:
        flags.append(
            DiagnosticFlag(
                code="DRVI_ALL_SPLITS_VANISHED",
                severity="FAIL",
                scope="latent",
                target="z",
                value=van_frac,
                threshold=thr.drvi_max_vanished_fraction,
                message=(
                    f"All {n_total} latent dimensions vanished (max(|z|) < {v_thr:.2f}); "
                    "check KL warm-up or learning rate."
                ),
            )
        )
    elif van_frac > thr.drvi_max_vanished_fraction:
        flags.append(
            DiagnosticFlag(
                code="DRVI_POSTERIOR_COLLAPSE",
                severity="WARN",
                scope="latent",
                target="z",
                value=van_frac,
                threshold=thr.drvi_max_vanished_fraction,
                message=(
                    f"{n_vanished}/{n_total} ({100.0 * van_frac:.1f}%) latent splits vanished "
                    f"(max(|z|) < {v_thr:.2f}), above drvi_max_vanished_fraction={thr.drvi_max_vanished_fraction:.2f}."
                ),
            )
        )

    metrics: dict[str, Any] = {
        "drvi_n_total_dims": n_total,
        "drvi_n_active_dims": n_active,
        "drvi_n_vanished_dims": n_vanished,
        "drvi_vanished_fraction": van_frac,
        "drvi_effective_rank": eff_rank,
    }
    return DiagnosticReport(
        flags=flags,
        tables={"drvi_latent_dimension_stats": stats_df},
        metrics=metrics,
        thresholds=thr,
    )
