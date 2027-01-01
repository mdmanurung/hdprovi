"""DRVI split-decoder interpretability, posterior-collapse diagnostics, and donor-level split testing.

Implements native HDProVI equivalents of the DRVI interpretability pipeline
(Moinfar & Theis 2024; ``drvi.readthedocs.io``) without depending on ``scvi.external.drvi``
internals, plus HDProVI-specific hierarchical decomposition (``z_base`` cell-state vs. ``eps``
donor variance) and donor-level Empirical-Bayes factor testing.
"""

from __future__ import annotations

import itertools
import math
import warnings
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import rankdata
from scvi import REGISTRY_KEYS

from hdprovi._contracts import validate_sample_metadata, warn_if_samples_share_donors
from hdprovi.module._components import _eval_mode, _move_tensors_to_device

from ._v2_counterfactual import (
    _benjamini_hochberg,
    _build_covariate_design_matrix,
    _build_two_group_covariate_design,
    _collapse_design_by_donor,
    _collapse_matrix_with_weights,
    _collapse_two_groups_by_donor,
    _compute_eb_moderated_t_arrays,
    _compute_eb_moderated_t_glm,
    _covariate_term_scales,
    _gene_names,
    _loader_rows,
    _refuse_untrained_targets,
    _resolve_cell_indices,
    _resolve_donor_groups,
    _resolve_target_indices,
)

if TYPE_CHECKING:
    from anndata import AnnData
    from mudata import MuData

    from ._hdprovi import HDProVI


def _require_drvi_decoder(model: HDProVI, caller: str) -> Any:
    drvi_rna = getattr(model.module.decoder, "drvi_rna", None)
    if drvi_rna is None:
        raise ValueError(
            f"{caller}() requires a model initialized with decoder_mode='drvi'; "
            f"this model uses decoder_mode={getattr(model.module, 'decoder_mode', 'mlp')!r}."
        )
    return drvi_rna


def get_direct_effect_of_latent_splits(
    unaggregated_params: torch.Tensor,
    split_aggregation: str,
    add_to_counts: float = 1.0,
) -> torch.Tensor:
    """Per-split, per-gene direct effect ``(n_cells, n_splits, n_genes)`` from unaggregated logits."""
    if split_aggregation == "logsumexp":
        total_effect = torch.logsumexp(unaggregated_params, dim=(-2, -1))
        log_add = total_effect + math.log(float(add_to_counts) / 1e6)
        log_params = torch.cat(
            [
                unaggregated_params,
                log_add.reshape(-1, 1, 1).expand(-1, 1, unaggregated_params.shape[-1]),
            ],
            dim=-2,
        )
        probs = F.softmax(log_params, dim=-2)[:, :-1, :]
        return -torch.log((1.0 - probs).clamp_min(1e-7))
    if split_aggregation == "mean":
        return torch.abs(unaggregated_params)
    raise ValueError(f"Unsupported split_aggregation={split_aggregation!r}; expected 'logsumexp' or 'mean'.")


@torch.inference_mode()
def _iter_drvi_split_effects(
    model: HDProVI,
    adata: AnnData | MuData,
    *,
    cell_idx: np.ndarray,
    add_to_counts: float = 1.0,
    directional: bool = False,
    batch_size: int = 256,
):
    """Yield ``(effect_tensor, z_loc, z_base, eps, row_weights)`` per minibatch in ``loader_idx`` order."""
    drvi_rna = _require_drvi_decoder(model, "get_split_effects")
    if directional and int(model.module.n_latent) != int(drvi_rna.n_split):
        raise ValueError(
            "Directional split interpretability requires n_split == n_latent "
            f"(got n_split={drvi_rna.n_split}, n_latent={model.module.n_latent})."
        )
    loader_idx, _, weights = _loader_rows(adata, cell_idx)
    loader = model._make_data_loader(adata=adata, indices=loader_idx, batch_size=batch_size, shuffle=False)
    prev_inspect = drvi_rna.inspect_mode
    drvi_rna.inspect_mode = True
    cursor = 0
    try:
        with _eval_mode(model.module):
            for tensors in loader:
                tensors = _move_tensors_to_device(tensors, model.device)
                inf_out = model.module.inference(**model.module._get_inference_input(tensors))
                u_loc = inf_out["qu"].loc
                sample_idx = tensors[REGISTRY_KEYS.SAMPLE_KEY]
                z_base, eps, _ = model.module.qz(u_loc, sample_idx, deterministic=True)
                z_loc = z_base + eps
                batch_idx = tensors[REGISTRY_KEYS.BATCH_KEY]
                cat_covs = tensors.get(REGISTRY_KEYS.CAT_COVS_KEY)
                cont_covs = tensors.get(REGISTRY_KEYS.CONT_COVS_KEY)
                cat_tuple = tuple(torch.split(cat_covs, 1, dim=1)) if cat_covs is not None else ()
                _, _, per_split = drvi_rna(z_loc, batch_idx, *cat_tuple, cont=cont_covs)
                if per_split is None:
                    raise RuntimeError("drvi_rna did not return per-split logits with inspect_mode=True.")
                eff = get_direct_effect_of_latent_splits(per_split, drvi_rna.split_aggregation, add_to_counts)
                if directional:
                    pos_m = (z_loc > 0).to(eff.dtype).unsqueeze(-1)
                    neg_m = (z_loc < 0).to(eff.dtype).unsqueeze(-1)
                    eff = torch.stack([eff * pos_m, eff * neg_m], dim=1)
                bsz = int(z_loc.shape[0])
                w_row = (
                    None
                    if weights is None
                    else torch.as_tensor(weights[cursor : cursor + bsz], dtype=torch.float64, device=eff.device)
                )
                cursor += bsz
                yield eff, z_loc, z_base, eps, w_row
    finally:
        drvi_rna.inspect_mode = prev_inspect


def _split_knockout_log_effect(
    per_split: torch.Tensor,
    null_split: torch.Tensor,
    *,
    add_to_counts: float = 0.0,
    reference_library_size: float = 1e4,
) -> torch.Tensor:
    """Exact leave-one-split-out knockout log-effect ``ko`` with shape ``(B, K, G)``.

    When ``add_to_counts == 0.0``, computes raw log-rate differences
    ``ko[b, k, g] = L - log(sum_{j != k} exp(l_j) + exp(l0_k))`` where ``L = logsumexp_j l_j``
    (the ``- log(n_split)`` of ``logsumexp`` aggregation cancels). When ``add_to_counts > 0.0``,
    adds a count-scale pseudocount floor anchored at the intact cell's total rate
    ``Z = sum_{j,g} exp(l_jg)`` and ``reference_library_size`` (``log_add = log(Z) +
    log(add_to_counts / reference_library_size)``), yielding
    ``log(S * rho + c0) - log(S * (Z^{(-k)} / Z) * rho^{(-k)} + c0)`` — holding ``Z`` fixed
    so knocking out one split does not create simplex compositional spillover onto unaffected
    genes while suppressing near-zero sparse-gene noise swings. Computed in float64 using
    masked ``logsumexp`` at the per-gene argmax split; ``ko`` is zero where ``l_k == l0_k``.
    """
    lo = per_split.to(torch.float64)
    l0 = null_split.to(torch.float64)
    big_l = torch.logsumexp(lo, dim=-2, keepdim=True)
    argmax_k = lo.argmax(dim=-2, keepdim=True)
    rest_at_max = torch.logsumexp(lo.scatter(-2, argmax_k, float("-inf")), dim=-2, keepdim=True)
    is_max = torch.zeros_like(lo, dtype=torch.bool).scatter_(-2, argmax_k, True)
    frac = torch.exp(lo - big_l).clamp(max=1.0)
    rest = torch.where(is_max, rest_at_max, big_l + torch.log1p(-frac))
    ko_base = torch.logaddexp(rest, l0)
    if float(add_to_counts) > 0.0:
        total_eff = torch.logsumexp(lo, dim=(-2, -1), keepdim=True)
        log_add = total_eff + math.log(float(add_to_counts) / float(reference_library_size))
        ko = torch.logaddexp(big_l, log_add) - torch.logaddexp(ko_base, log_add)
    else:
        ko = big_l - ko_base
    return torch.where(lo == l0, torch.zeros_like(ko), ko)


def _reduce_knockout_usage(ko: torch.Tensor, usage_metric: str, ko_threshold: float) -> torch.Tensor:
    """Per-cell, per-split positive usage ``(B, K)`` in nats from knockout effects ``(B, K, G)``."""
    ko_pos = ko.clamp_min(0.0)
    if usage_metric == "soft_threshold":
        return (ko_pos - float(ko_threshold)).clamp_min(0.0).sum(dim=-1)
    if usage_metric == "l1":
        return ko_pos.sum(dim=-1)
    if usage_metric == "l2":
        return torch.sqrt((ko_pos * ko_pos).sum(dim=-1))
    raise ValueError(f"usage_metric must be 'soft_threshold', 'l1' or 'l2'; got {usage_metric!r}.")


@torch.inference_mode()
def _compute_drvi_split_off_baseline(
    model: HDProVI,
    adata: AnnData | MuData,
    *,
    loader_idx: np.ndarray,
    n_grid: int = 21,
    batch_size: int = 256,
) -> torch.Tensor:
    """Empirical per-split minimum-rate baseline ``z_off`` ``(n_latent,)`` in observed range.

    HDProVI's hierarchical ``z = z_base(u) + eps`` with an ``MoG`` prior on ``u`` does not
    force inactive splits to sit at ``z_k = 0``. Evaluating each split's total additive rate
    energy ``logsumexp_g l_k(z_k, g)`` across observed quantiles (plus ``0`` clipped to the
    observed range) locates each split's true minimum-activity point ``z_off[k]`` without
    extrapolating out-of-distribution.
    """
    drvi_rna = _require_drvi_decoder(model, "consensus_drvi_programs")
    # Deduplicate indices so z_off is identical for backed and in-memory data when cell_idx has duplicates.
    uniq_idx = np.unique(loader_idx)
    loader = model._make_data_loader(adata=adata, indices=uniq_idx, batch_size=batch_size, shuffle=False)
    z_parts: list[np.ndarray] = []
    combo_counts: dict[tuple[int, ...], int] = {}
    cont_sum: np.ndarray | None = None
    cont_n = 0

    with _eval_mode(model.module):
        for tensors in loader:
            tensors = _move_tensors_to_device(tensors, model.device)
            inf_out = model.module.inference(**model.module._get_inference_input(tensors))
            z_base, eps, _ = model.module.qz(inf_out["qu"].loc, tensors[REGISTRY_KEYS.SAMPLE_KEY], deterministic=True)
            z_loc = z_base + eps
            z_parts.append(z_loc.detach().cpu().numpy().astype(np.float64))

            b_np = tensors[REGISTRY_KEYS.BATCH_KEY].detach().reshape(-1, 1).cpu().numpy().astype(np.int64)
            cat_covs = tensors.get(REGISTRY_KEYS.CAT_COVS_KEY)
            if cat_covs is not None:
                c_np = cat_covs.detach().cpu().numpy().astype(np.int64)
                key_mat = np.concatenate([b_np, c_np], axis=1)
            else:
                key_mat = b_np
            uniq, cnts = np.unique(key_mat, axis=0, return_counts=True)
            for row, cnt in zip(uniq, cnts, strict=True):
                k_tup = tuple(int(v) for v in row)
                combo_counts[k_tup] = combo_counts.get(k_tup, 0) + int(cnt)

            cont_covs = tensors.get(REGISTRY_KEYS.CONT_COVS_KEY)
            if cont_covs is not None:
                ct_np = cont_covs.detach().cpu().numpy().astype(np.float64)
                cont_sum = ct_np.sum(axis=0) if cont_sum is None else (cont_sum + ct_np.sum(axis=0))
                cont_n += int(ct_np.shape[0])

        z_all = np.concatenate(z_parts, axis=0)
        n_k = int(z_all.shape[1])
        qgrid = np.quantile(z_all, np.linspace(0.01, 0.99, int(n_grid)), axis=0)
        z_min = z_all.min(axis=0)
        z_max = z_all.max(axis=0)
        zero_clipped = np.clip(np.zeros((1, n_k), dtype=np.float64), z_min[None, :], z_max[None, :])
        grid_np = np.concatenate([qgrid, zero_clipped], axis=0)
        n_g = int(grid_np.shape[0])
        z_grid_t = torch.as_tensor(grid_np, dtype=torch.float32, device=model.device)

        top_combos = sorted(combo_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:16]
        total_w = float(sum(cnt for _, cnt in top_combos))
        cont_mean_t = (
            torch.as_tensor((cont_sum / max(cont_n, 1)).astype(np.float32), device=model.device)
            .unsqueeze(0)
            .expand(n_g, -1)
            if cont_sum is not None
            else None
        )

        prev_inspect = drvi_rna.inspect_mode
        drvi_rna.inspect_mode = True
        energies = np.zeros((n_g, n_k), dtype=np.float64)
        try:
            for combo, cnt in top_combos:
                b_t = torch.full((n_g, 1), combo[0], dtype=torch.long, device=model.device)
                cat_t = tuple(torch.full((n_g, 1), c_val, dtype=torch.long, device=model.device) for c_val in combo[1:])
                _, _, per_s = drvi_rna(z_grid_t, b_t, *cat_t, cont=cont_mean_t)
                assert per_s is not None
                energies += (float(cnt) / total_w) * torch.logsumexp(per_s.to(torch.float64), dim=-1).cpu().numpy()
        finally:
            drvi_rna.inspect_mode = prev_inspect

    best_idx = np.argmin(energies, axis=0)
    z_off_np = grid_np[best_idx, np.arange(n_k)].astype(np.float32)
    return torch.as_tensor(z_off_np, dtype=torch.float32, device=model.device)


@torch.inference_mode()
def _iter_drvi_knockout_effects(
    model: HDProVI,
    adata: AnnData | MuData,
    *,
    cell_idx: np.ndarray,
    usage_metric: str = "soft_threshold",
    ko_threshold: float = 0.1,
    add_to_counts: float = 0.5,
    reference_library_size: float = 1e4,
    batch_size: int = 256,
    z_off: torch.Tensor | None = None,
):
    """Yield per-minibatch directional positive knockout usage and gene accumulators.

    Each item is a dict of numpy arrays:

    - ``usage`` ``(B, 2K)``: ``[s_+ | s_-]`` with ``s_±(c) = reduce_g [ko_kg(c)]_+ · 1[z_k ≷ z_off_k]``,
      exactly 0 when ``z_k == z_off_k``.
    - ``usage_l1`` ``(B, 2K)``: the same with the plain positive-L1 reducer (diagnostic only).
    - ``gene_num`` ``(2K, G)``: ``Σ_c w_c · s_±(c) · [ko_kg(c)]_+`` for this minibatch.
    - ``z``, ``z_base`` ``(B, K)``, ``u`` ``(B, n_latent_u)``, ``batch`` ``(B,)`` codes,
      ``log_library`` ``(B,)`` (``log1p`` of the registered RNA counts).

    ``w_c`` counts how often a loaded row was requested (backed data loads each row once).
    The ``z_off`` null pass uses each cell's own covariates, so no ``reuse_weights``
    assumption is made.
    """
    drvi_rna = _require_drvi_decoder(model, "consensus_drvi_programs")
    if int(model.module.n_latent) != int(drvi_rna.n_split):
        raise ValueError(
            "DRVI consensus requires n_split == n_latent "
            f"(got n_split={drvi_rna.n_split}, n_latent={model.module.n_latent})."
        )
    if str(drvi_rna.split_aggregation) != "logsumexp":
        raise ValueError(f"DRVI consensus requires split_aggregation='logsumexp'; got {drvi_rna.split_aggregation!r}.")
    if usage_metric not in ("soft_threshold", "l1", "l2"):
        raise ValueError(f"usage_metric must be 'soft_threshold', 'l1' or 'l2'; got {usage_metric!r}.")
    if not (np.isfinite(ko_threshold) and float(ko_threshold) >= 0.0):
        raise ValueError(f"ko_threshold must be finite and >= 0; got {ko_threshold!r}.")
    if not (np.isfinite(add_to_counts) and float(add_to_counts) >= 0.0):
        raise ValueError(f"add_to_counts must be finite and >= 0; got {add_to_counts!r}.")
    if not (np.isfinite(reference_library_size) and float(reference_library_size) > 0.0):
        raise ValueError(f"reference_library_size must be finite and > 0; got {reference_library_size!r}.")
    loader_idx, _, weights = _loader_rows(adata, cell_idx)
    if z_off is None:
        z_off_t = _compute_drvi_split_off_baseline(model, adata, loader_idx=loader_idx, batch_size=batch_size)
    else:
        z_off_t = z_off.to(device=model.device, dtype=torch.float32).reshape(-1)
    loader = model._make_data_loader(adata=adata, indices=loader_idx, batch_size=batch_size, shuffle=False)
    prev_inspect = drvi_rna.inspect_mode
    drvi_rna.inspect_mode = True
    cursor = 0
    try:
        with _eval_mode(model.module):
            for tensors in loader:
                tensors = _move_tensors_to_device(tensors, model.device)
                inf_out = model.module.inference(**model.module._get_inference_input(tensors))
                u_loc = inf_out["qu"].loc
                sample_idx = tensors[REGISTRY_KEYS.SAMPLE_KEY]
                z_base, eps, _ = model.module.qz(u_loc, sample_idx, deterministic=True)
                z_loc = z_base + eps
                batch_idx = tensors[REGISTRY_KEYS.BATCH_KEY]
                cat_covs = tensors.get(REGISTRY_KEYS.CAT_COVS_KEY)
                cont_covs = tensors.get(REGISTRY_KEYS.CONT_COVS_KEY)
                cat_tuple = tuple(torch.split(cat_covs, 1, dim=1)) if cat_covs is not None else ()
                z_null = z_off_t.unsqueeze(0).expand_as(z_loc)
                _, _, per_split = drvi_rna(z_loc, batch_idx, *cat_tuple, cont=cont_covs)
                _, _, null_split = drvi_rna(z_null, batch_idx, *cat_tuple, cont=cont_covs)
                if per_split is None or null_split is None:
                    raise RuntimeError("drvi_rna did not return per-split logits with inspect_mode=True.")
                ko = _split_knockout_log_effect(
                    per_split,
                    null_split,
                    add_to_counts=add_to_counts,
                    reference_library_size=reference_library_size,
                )
                pos_m = (z_loc > z_null).to(torch.float64)
                neg_m = (z_loc < z_null).to(torch.float64)
                ko_pos = ko.clamp_min(0.0)
                s_k = _reduce_knockout_usage(ko, usage_metric, ko_threshold)
                l1_k = ko_pos.sum(dim=-1)
                usage = torch.cat([s_k * pos_m, s_k * neg_m], dim=1)
                usage_l1 = torch.cat([l1_k * pos_m, l1_k * neg_m], dim=1)
                bsz = int(z_loc.shape[0])
                if weights is None:
                    w_row = torch.ones(bsz, dtype=torch.float64, device=ko.device)
                else:
                    w_row = torch.as_tensor(weights[cursor : cursor + bsz], dtype=torch.float64, device=ko.device)
                cursor += bsz
                w_pos = s_k * pos_m * w_row[:, None]
                w_neg = s_k * neg_m * w_row[:, None]
                gene_num = torch.cat(
                    [torch.einsum("bk,bkg->kg", w_pos, ko_pos), torch.einsum("bk,bkg->kg", w_neg, ko_pos)], dim=0
                )
                x_counts = tensors[REGISTRY_KEYS.X_KEY]
                log_lib = torch.log1p(x_counts.to(torch.float64).sum(dim=-1))
                yield {
                    "usage": usage.cpu().numpy(),
                    "usage_l1": usage_l1.cpu().numpy(),
                    "gene_num": gene_num.cpu().numpy(),
                    "z": z_loc.detach().cpu().numpy().astype(np.float64),
                    "z_base": z_base.detach().cpu().numpy().astype(np.float64),
                    "u": u_loc.detach().cpu().numpy().astype(np.float64),
                    "batch": batch_idx.detach().reshape(-1).cpu().numpy().astype(np.int64),
                    "log_library": log_lib.reshape(-1).cpu().numpy(),
                }
    finally:
        drvi_rna.inspect_mode = prev_inspect


def _collect_drvi_knockout_effects(
    model: HDProVI,
    adata: AnnData | MuData,
    *,
    cell_idx: np.ndarray,
    usage_metric: str = "soft_threshold",
    ko_threshold: float = 0.1,
    add_to_counts: float = 0.5,
    reference_library_size: float = 1e4,
    batch_size: int = 256,
) -> dict[str, np.ndarray]:
    """Run :func:`_iter_drvi_knockout_effects` and return per-cell arrays in ``cell_idx`` order."""
    loader_idx, inverse, _ = _loader_rows(adata, cell_idx)
    z_off_t = _compute_drvi_split_off_baseline(model, adata, loader_idx=loader_idx, batch_size=batch_size)
    per_cell: dict[str, list[np.ndarray]] = {}
    gene_num: np.ndarray | None = None
    for item in _iter_drvi_knockout_effects(
        model,
        adata,
        cell_idx=cell_idx,
        usage_metric=usage_metric,
        ko_threshold=ko_threshold,
        add_to_counts=add_to_counts,
        reference_library_size=reference_library_size,
        batch_size=batch_size,
        z_off=z_off_t,
    ):
        gene_num = item["gene_num"] if gene_num is None else gene_num + item["gene_num"]
        for key, val in item.items():
            if key != "gene_num":
                per_cell.setdefault(key, []).append(val)
    if gene_num is None:
        raise ValueError("No cells were loaded for the knockout pass.")
    out = {key: np.concatenate(parts, axis=0) for key, parts in per_cell.items()}
    if inverse is not None:
        out = {key: val[inverse] for key, val in out.items()}
    out["gene_num"] = gene_num
    out["z_off"] = z_off_t.detach().cpu().numpy().astype(np.float64)
    return out


@torch.inference_mode()
def get_latent_dimension_stats(
    model: HDProVI,
    adata: AnnData | MuData | None = None,
    *,
    indices: Any | None = None,
    vanished_threshold: float = 0.5,
    add_to_counts: float = 1.0,
    batch_size: int = 256,
) -> pd.DataFrame:
    """Compute DRVI latent-dimension activity, posterior-collapse (vanished), and ``u``/``eps`` stats.

    Computes per-dimension latent activation summary statistics (``max_value``, ``mean``,
    ``min``, ``max``, ``std``, ``std_abs``, ``variance``), DRVI ``vanished`` / directional
    vanished flags (``max_value < vanished_threshold``), HDProVI hierarchical variance
    decomposition (``z_base_var``, ``eps_var``, ``donor_var_fraction``), and — when
    ``decoder_mode == "drvi"`` — exact per-split ``reconstruction_effect`` (plus directional
    ``reconstruction_effect_pos`` and ``reconstruction_effect_neg`` when
    ``n_split == n_latent``).
    """
    model._check_if_trained(warn=False)
    if not (np.isfinite(vanished_threshold) and float(vanished_threshold) >= 0.0):
        raise ValueError(f"vanished_threshold must be finite and >= 0; got {vanished_threshold!r}.")
    if not (np.isfinite(add_to_counts) and float(add_to_counts) > 0.0):
        raise ValueError(f"add_to_counts must be positive; got {add_to_counts!r}.")

    target = model._validate_anndata(adata)
    cell_idx = _resolve_cell_indices(target, indices)
    if cell_idx.size == 0:
        raise ValueError("No cells selected for get_latent_dimension_stats().")

    drvi_rna = getattr(model.module.decoder, "drvi_rna", None)
    has_drvi = drvi_rna is not None
    n_latent = int(model.module.n_latent)

    z_parts: list[np.ndarray] = []
    zb_parts: list[np.ndarray] = []
    eps_parts: list[np.ndarray] = []
    recon_acc: np.ndarray | None = None
    recon_pos_acc: np.ndarray | None = None
    recon_neg_acc: np.ndarray | None = None

    _, inverse, _ = _loader_rows(target, cell_idx)
    if has_drvi:
        n_split = int(drvi_rna.n_split)
        can_dir = n_split == n_latent
        for eff, z_loc, z_base, eps, w_row in _iter_drvi_split_effects(
            model, target, cell_idx=cell_idx, add_to_counts=add_to_counts, directional=False, batch_size=batch_size
        ):
            share = eff.sum(dim=-1).to(torch.float64)  # (B, n_split)
            if w_row is not None:
                share = share * w_row[:, None]
            s_tot = share.sum(dim=0).detach().cpu().numpy().astype(np.float64)
            recon_acc = s_tot if recon_acc is None else (recon_acc + s_tot)
            if can_dir:
                s_pos = (share * (z_loc > 0).to(share.dtype)).sum(dim=0).detach().cpu().numpy().astype(np.float64)
                s_neg = (share * (z_loc < 0).to(share.dtype)).sum(dim=0).detach().cpu().numpy().astype(np.float64)
                recon_pos_acc = s_pos if recon_pos_acc is None else (recon_pos_acc + s_pos)
                recon_neg_acc = s_neg if recon_neg_acc is None else (recon_neg_acc + s_neg)
            z_parts.append(z_loc.detach().cpu().numpy().astype(np.float64))
            zb_parts.append(z_base.detach().cpu().numpy().astype(np.float64))
            eps_parts.append(eps.detach().cpu().numpy().astype(np.float64))
        recon_per_dim = np.repeat(recon_acc, n_latent // n_split) if recon_acc is not None else np.zeros(n_latent)
        recon_pos_dim = recon_pos_acc if can_dir and recon_pos_acc is not None else np.full(n_latent, np.nan)
        recon_neg_dim = recon_neg_acc if can_dir and recon_neg_acc is not None else np.full(n_latent, np.nan)
    else:
        loader_idx, inverse, _ = _loader_rows(target, cell_idx)
        loader = model._make_data_loader(adata=target, indices=loader_idx, batch_size=batch_size, shuffle=False)
        with _eval_mode(model.module):
            for tensors in loader:
                tensors = _move_tensors_to_device(tensors, model.device)
                inf_out = model.module.inference(**model.module._get_inference_input(tensors))
                u_loc = inf_out["qu"].loc
                z_base, eps, _ = model.module.qz(u_loc, tensors[REGISTRY_KEYS.SAMPLE_KEY], deterministic=True)
                z_loc = z_base + eps
                z_parts.append(z_loc.detach().cpu().numpy().astype(np.float64))
                zb_parts.append(z_base.detach().cpu().numpy().astype(np.float64))
                eps_parts.append(eps.detach().cpu().numpy().astype(np.float64))
        recon_per_dim = np.full(n_latent, np.nan, dtype=np.float64)
        recon_pos_dim = np.full(n_latent, np.nan, dtype=np.float64)
        recon_neg_dim = np.full(n_latent, np.nan, dtype=np.float64)

    z_all = np.concatenate(z_parts, axis=0)
    zb_all = np.concatenate(zb_parts, axis=0)
    eps_all = np.concatenate(eps_parts, axis=0)
    if inverse is not None:
        z_all = z_all[inverse]
        zb_all = zb_all[inverse]
        eps_all = eps_all[inverse]

    abs_z = np.abs(z_all)
    max_val = abs_z.max(axis=0)
    mean_z = z_all.mean(axis=0)
    min_z = z_all.min(axis=0)
    max_z = z_all.max(axis=0)
    std_z = z_all.std(axis=0)
    std_abs = abs_z.std(axis=0)
    var_z = np.var(z_all, axis=0)
    zb_var = np.var(zb_all, axis=0)
    eps_var = np.var(eps_all, axis=0)
    tot_hier_var = zb_var + eps_var
    donor_var_frac = np.where(tot_hier_var > 1e-12, eps_var / np.maximum(tot_hier_var, 1e-12), 0.0)

    rank_key = -recon_per_dim if has_drvi else -var_z
    order = np.argsort(np.argsort(rank_key, kind="mergesort"), kind="mergesort")
    titles = [f"DR {int(o) + 1}" for o in order]

    v_thr = float(vanished_threshold)
    vanished = max_val < v_thr
    vanished_pos = max_z < v_thr
    vanished_neg = min_z > -v_thr

    var_sum = float(var_z.sum())
    var_sq = float(np.sum(var_z * var_z))
    eff_rank = float((var_sum * var_sum) / var_sq) if var_sq > 0.0 else 0.0

    df = pd.DataFrame(
        {
            "original_dim_id": np.arange(n_latent, dtype=np.int64),
            "title": titles,
            "order": order.astype(np.int64),
            "reconstruction_effect": recon_per_dim,
            "reconstruction_effect_pos": recon_pos_dim,
            "reconstruction_effect_neg": recon_neg_dim,
            "max_value": max_val,
            "mean": mean_z,
            "min": min_z,
            "max": max_z,
            "std": std_z,
            "std_abs": std_abs,
            "variance": var_z,
            "z_base_var": zb_var,
            "eps_var": eps_var,
            "donor_var_fraction": donor_var_frac,
            "vanished": vanished,
            "vanished_positive_direction": vanished_pos,
            "vanished_negative_direction": vanished_neg,
        },
        index=pd.Index([f"dim_{i}" for i in range(n_latent)], name="latent_dim"),
    ).sort_values("order", kind="mergesort")

    df.attrs.update(
        {
            "n_total_dims": n_latent,
            "n_active_dims": int((~vanished).sum()),
            "n_vanished_dims": int(vanished.sum()),
            "vanished_fraction": float(vanished.mean()),
            "effective_rank": eff_rank,
            "vanished_threshold": v_thr,
            "decoder_mode": str(getattr(model.module, "decoder_mode", "mlp")),
            "n_split": int(drvi_rna.n_split) if has_drvi else None,
        }
    )
    return df


@torch.inference_mode()
def get_effect_of_splits_within_distribution(
    model: HDProVI,
    adata: AnnData | MuData | None = None,
    *,
    indices: Any | None = None,
    add_to_counts: float = 1.0,
    directional: bool = True,
    aggregations: Sequence[Literal["max", "linear_weighted_mean", "exp_weighted_mean"]] | str = "all",
    skip_threshold: float = 1.0,
    batch_size: int = 256,
) -> dict[str, np.ndarray]:
    """In-distribution per-split, per-gene effect scores aggregated across cells (DRVI IND)."""
    model._check_if_trained(warn=False)
    drvi_rna = _require_drvi_decoder(model, "get_effect_of_splits_within_distribution")
    target = model._validate_anndata(adata)
    cell_idx = _resolve_cell_indices(target, indices)
    if cell_idx.size == 0:
        raise ValueError("No cells selected for get_effect_of_splits_within_distribution().")

    if isinstance(aggregations, str):
        agg_list = (
            ["max", "linear_weighted_mean", "exp_weighted_mean"] if aggregations.lower() == "all" else [aggregations]
        )
    else:
        agg_list = list(aggregations)
    valid_aggs = {"max", "linear_weighted_mean", "exp_weighted_mean"}
    bad = [a for a in agg_list if a not in valid_aggs]
    if bad:
        raise ValueError(f"Unsupported aggregation(s) {bad}; choose from {sorted(valid_aggs)} or 'all'.")

    n_split = int(drvi_rna.n_split)
    n_latent = int(model.module.n_latent)
    store: dict[str, dict[str, np.ndarray]] = {}
    for step_i, (eff, z_loc, _, _, w_row) in enumerate(
        _iter_drvi_split_effects(
            model,
            target,
            cell_idx=cell_idx,
            add_to_counts=add_to_counts,
            directional=directional,
            batch_size=batch_size,
        )
    ):
        for agg in agg_list:
            if agg == "max":
                val = eff.amax(dim=0).detach().cpu().numpy().astype(np.float64)
                if step_i == 0:
                    store[agg] = {"result": val}
                else:
                    store[agg]["result"] = np.maximum(store[agg]["result"], val)
            else:
                if directional:
                    w = torch.stack(
                        [
                            z_loc.clamp(min=float(skip_threshold)) - float(skip_threshold),
                            (-z_loc).clamp(min=float(skip_threshold)) - float(skip_threshold),
                        ],
                        dim=1,
                    ).unsqueeze(-1)
                else:
                    norms = z_loc.reshape(*z_loc.shape[:-1], n_split, n_latent // n_split).norm(dim=-1)
                    w = (norms.clamp(min=float(skip_threshold)) - float(skip_threshold)).unsqueeze(-1)
                if agg == "exp_weighted_mean":
                    w = torch.exp(w.clamp(max=20.0)) - 1.0
                if w_row is not None:
                    w = w.to(torch.float64) * w_row.reshape(w_row.shape[0], *([1] * (w.ndim - 1)))
                num = (eff.to(w.dtype) * w).sum(dim=0).detach().cpu().numpy().astype(np.float64)
                den = w.sum(dim=0).detach().cpu().numpy().astype(np.float64)
                if step_i == 0:
                    store[agg] = {"result": num, "sum_w": den}
                else:
                    store[agg]["result"] += num
                    store[agg]["sum_w"] += den

    out: dict[str, np.ndarray] = {}
    for agg in agg_list:
        if agg == "max":
            out[agg] = store[agg]["result"].astype(np.float32)
        else:
            out[agg] = (store[agg]["result"] / np.maximum(store[agg]["sum_w"], 1.0)).astype(np.float32)
    return out


@torch.inference_mode()
def get_effect_of_splits_out_of_distribution(
    model: HDProVI,
    stats_df: pd.DataFrame,
    *,
    n_steps: int = 20,
    n_samples: int = 64,
    add_to_counts: float = 1.0,
    directional: bool = True,
    batch_size: int = 256,
    random_state: int = 0,
) -> dict[str, np.ndarray]:
    """Out-of-distribution latent-traversal split-effect LFCs (``max_possible``, ``min_possible``, ``combined``).

    Follows Moinfar & Theis (2024) with shift-stabilized log-space evaluation and a local
    seeded RNG (never mutating global numpy state).
    """
    model._check_if_trained(warn=False)
    drvi_rna = _require_drvi_decoder(model, "get_effect_of_splits_out_of_distribution")
    n_latent = int(model.module.n_latent)
    if int(drvi_rna.n_split) != n_latent:
        raise ValueError(
            "Out-of-distribution split interpretability requires n_split == n_latent "
            f"(got n_split={drvi_rna.n_split}, n_latent={n_latent})."
        )
    if int(n_steps) < 2 or int(n_steps) % 2 != 0:
        raise ValueError(f"n_steps must be an even integer >= 2; got {n_steps!r}.")
    if int(n_samples) < 1:
        raise ValueError(f"n_samples must be >= 1; got {n_samples!r}.")

    stats_ord = stats_df.sort_values("original_dim_id", kind="mergesort")
    dim_mins = np.minimum(stats_ord["min"].to_numpy(dtype=np.float64), 0.0)
    dim_maxs = np.maximum(stats_ord["max"].to_numpy(dtype=np.float64), 0.0)

    # Enumerate (or sample) registered batch x categorical covariate combinations locally
    n_batch = max(int(model.module.n_batch), 1)
    cat_cards: list[int] = [n_batch]
    if REGISTRY_KEYS.CAT_COVS_KEY in model.adata_manager.data_registry:
        cat_state = model.adata_manager.get_state_registry(REGISTRY_KEYS.CAT_COVS_KEY)
        cat_cards.extend(int(c) for c in cat_state.n_cats_per_key)
    rng = np.random.default_rng(int(random_state))
    total_combos = math.prod(cat_cards)
    if total_combos <= int(n_samples):
        sampled_combos = list(itertools.product(*[range(c) for c in cat_cards]))
    else:
        seen_c: set[tuple[int, ...]] = set()
        sampled_combos = []
        while len(sampled_combos) < int(n_samples):
            cand = tuple(int(rng.integers(0, c)) for c in cat_cards)
            if cand not in seen_c:
                seen_c.add(cand)
                sampled_combos.append(cand)

    n_cont = int(getattr(model.module, "n_continuous_cov", 0))
    half = int(n_steps) // 2
    steps = np.linspace(1.0, 0.0, num=half, endpoint=False, dtype=np.float64)
    span_np = np.concatenate([steps[:, None] * dim_maxs[None, :], steps[:, None] * dim_mins[None, :]], axis=0).astype(
        np.float32
    )
    span_t = torch.as_tensor(span_np, dtype=torch.float32, device=model.device)
    cont_zero = torch.zeros((int(n_steps), n_cont), dtype=torch.float32, device=model.device) if n_cont > 0 else None

    n_combos = len(sampled_combos)
    n_steps_i = int(n_steps)
    combos_per_chunk = max(1, max(1, int(batch_size)) // n_steps_i)
    n_extra = len(cat_cards) - 1

    acc_min: torch.Tensor | None = None
    acc_max: torch.Tensor | None = None
    acc_comb: torch.Tensor | None = None
    prev_inspect = drvi_rna.inspect_mode
    drvi_rna.inspect_mode = True
    try:
        with _eval_mode(model.module):
            for c0 in range(0, n_combos, combos_per_chunk):
                chunk_combos = sampled_combos[c0 : c0 + combos_per_chunk]
                m_c = len(chunk_combos)
                span_rep = span_t.unsqueeze(0).expand(m_c, n_steps_i, n_latent).reshape(m_c * n_steps_i, n_latent)
                b_vals = torch.tensor([cb[0] for cb in chunk_combos], dtype=torch.long, device=model.device)
                b_rep = b_vals.repeat_interleave(n_steps_i).unsqueeze(-1)
                cat_reps = tuple(
                    torch.tensor([cb[1 + j] for cb in chunk_combos], dtype=torch.long, device=model.device)
                    .repeat_interleave(n_steps_i)
                    .unsqueeze(-1)
                    for j in range(n_extra)
                )
                cont_rep = (
                    cont_zero.unsqueeze(0).expand(m_c, n_steps_i, n_cont).reshape(m_c * n_steps_i, n_cont)
                    if cont_zero is not None
                    else None
                )
                eff_parts: list[torch.Tensor] = []
                total_rows = m_c * n_steps_i
                step_bs = max(1, int(batch_size))
                for r0 in range(0, total_rows, step_bs):
                    r1 = min(r0 + step_bs, total_rows)
                    cat_s = tuple(ct[r0:r1] for ct in cat_reps)
                    cont_s = cont_rep[r0:r1] if cont_rep is not None else None
                    _, _, per_split = drvi_rna(span_rep[r0:r1], b_rep[r0:r1], *cat_s, cont=cont_s)
                    assert per_split is not None
                    eff_parts.append(per_split.to(torch.float64))
                eff_batch = torch.cat(eff_parts, dim=0).reshape(m_c, 2, half, n_latent, -1)

                for c_idx in range(m_c):
                    eff_t = eff_batch[c_idx]
                    min_ps = eff_t.amin(dim=(0, 1))  # (K, G)
                    max_ps = eff_t.amax(dim=(0, 1))  # (K, G)
                    dir_max_ps = eff_t.amax(dim=1) if directional else max_ps  # (2, K, G) or (K, G)

                    # Shift-stabilized log-space evaluation prevents float overflow at large logits
                    shift = max_ps.amax(dim=0, keepdim=True)  # (1, G)
                    min_s = min_ps - shift
                    max_s = max_ps - shift
                    dir_s = dir_max_ps - (shift.unsqueeze(0) if directional else shift)

                    log_add = torch.logsumexp(max_s, dim=(0, 1)) + math.log(float(add_to_counts) / 1e6)
                    add_row = log_add.reshape(1, 1).expand(1, min_s.shape[1])
                    lse_min = torch.logsumexp(torch.cat([min_s, add_row], dim=0), dim=0, keepdim=True)
                    lse_max = torch.logsumexp(torch.cat([max_s, add_row], dim=0), dim=0, keepdim=True)

                    exp_lse_min = torch.exp(lse_min)
                    exp_lse_max = torch.exp(lse_max)
                    exp_min = torch.exp(min_s)
                    exp_max = torch.exp(max_s)
                    exp_dir = torch.exp(dir_s)
                    if directional:
                        lse_min_b = lse_min.unsqueeze(0)
                        exp_lse_min = exp_lse_min.unsqueeze(0)
                        exp_lse_max = exp_lse_max.unsqueeze(0)
                        exp_min = exp_min.unsqueeze(0)
                        exp_max = exp_max.unsqueeze(0)
                    else:
                        lse_min_b = lse_min
                    max_possible = (
                        torch.log((exp_lse_min - exp_min + exp_dir).clamp_min(1e-30)) - lse_min_b
                    ).clamp_min(0.0)
                    min_possible = (
                        torch.log((exp_lse_max - exp_max + exp_dir).clamp_min(1e-30))
                        - torch.log((exp_lse_max - exp_max + exp_min).clamp_min(1e-30))
                    ).clamp_min(0.0)
                    combined = max_possible * min_possible

                    acc_min = min_possible if acc_min is None else (acc_min + min_possible)
                    acc_max = max_possible if acc_max is None else (acc_max + max_possible)
                    acc_comb = combined if acc_comb is None else (acc_comb + combined)
    finally:
        drvi_rna.inspect_mode = prev_inspect

    n_c = float(len(sampled_combos))
    assert acc_min is not None and acc_max is not None and acc_comb is not None
    return {
        "min_possible": (acc_min / n_c).detach().cpu().numpy().astype(np.float32),
        "max_possible": (acc_max / n_c).detach().cpu().numpy().astype(np.float32),
        "combined": (acc_comb / n_c).detach().cpu().numpy().astype(np.float32),
    }


def _format_scores_dataframe(
    raw_scores: dict[str, np.ndarray],
    stats_df: pd.DataFrame,
    gene_names: Sequence[str],
    *,
    key: str,
    directional: bool,
    hide_vanished: bool,
) -> pd.DataFrame:
    """Build tidy ``genes x split_titles`` DataFrame ordered by reconstruction effect."""
    stats_orig = stats_df.sort_values("original_dim_id", kind="mergesort").reset_index(drop=True)
    if directional:
        mat = np.concatenate([raw_scores[f"{key}_positive"], raw_scores[f"{key}_negative"]], axis=0)
        info = pd.concat(
            [stats_orig.assign(direction="+"), stats_orig.assign(direction="-")],
            ignore_index=True,
        )
        info["col_title"] = info["title"].astype(str) + info["direction"]
        if hide_vanished:
            van = np.where(
                info["direction"] == "+",
                info["vanished_positive_direction"].to_numpy(dtype=bool),
                info["vanished_negative_direction"].to_numpy(dtype=bool),
            )
            info["keep"] = ~van
        else:
            info["keep"] = True
    else:
        mat = raw_scores[key]
        info = stats_orig.assign(direction="", col_title=stats_orig["title"].astype(str))
        info["keep"] = (~info["vanished"].to_numpy(dtype=bool)) if hide_vanished else True

    kept = info.loc[info["keep"]].sort_values(["order", "direction"], kind="mergesort")
    if kept.empty:
        return pd.DataFrame(index=pd.Index(gene_names, name="gene"))
    sub_mat = mat[kept.index.to_numpy()]
    return pd.DataFrame(sub_mat.T, index=pd.Index(gene_names, name="gene"), columns=kept["col_title"].tolist())


def get_split_effects(
    model: HDProVI,
    adata: AnnData | MuData | None = None,
    *,
    indices: Any | None = None,
    method: Literal["ood", "ind", "both"] = "ood",
    directional: bool = True,
    add_to_counts: float = 1.0,
    n_steps: int = 20,
    n_samples: int = 64,
    skip_threshold: float = 1.0,
    vanished_threshold: float = 0.5,
    hide_vanished: bool = True,
    top_n: int = 10,
    batch_size: int = 256,
    random_state: int = 0,
) -> dict[str, Any]:
    """Run the full DRVI split interpretability suite (stats + OOD/IND gene programs).

    Returns a dictionary containing:
    - ``"stats"``: per-dimension activity, reconstruction effect, vanished/posterior-collapse
      flags, and ``z_base`` vs. ``eps`` donor variance fraction.
    - ``"scores"``: tidy ``genes x active_splits`` DataFrame (``OOD_combined`` for ``"ood"``/
      ``"both"`` or ``IND_exp_weighted_mean`` for ``"ind"``).
    - ``"raw_scores"``: dictionary of all ``(n_splits, n_genes)`` score matrices.
    - ``"top_genes"``: summary DataFrame of the top ``top_n`` driving genes per split/direction.
    """
    model._check_if_trained(warn=False)
    _require_drvi_decoder(model, "get_split_effects")
    if method not in ("ood", "ind", "both"):
        raise ValueError(f"method must be 'ood', 'ind', or 'both'; got {method!r}.")

    target = model._validate_anndata(adata)
    stats_df = get_latent_dimension_stats(
        model,
        target,
        indices=indices,
        vanished_threshold=vanished_threshold,
        add_to_counts=add_to_counts,
        batch_size=batch_size,
    )
    raw_scores: dict[str, np.ndarray] = {}
    if method in ("ood", "both"):
        ood = get_effect_of_splits_out_of_distribution(
            model,
            stats_df,
            n_steps=n_steps,
            n_samples=n_samples,
            add_to_counts=add_to_counts,
            directional=directional,
            batch_size=batch_size,
            random_state=random_state,
        )
        for k, v in ood.items():
            if directional:
                raw_scores[f"OOD_{k}_positive"] = v[0]
                raw_scores[f"OOD_{k}_negative"] = v[1]
            else:
                raw_scores[f"OOD_{k}"] = v

    if method in ("ind", "both"):
        ind = get_effect_of_splits_within_distribution(
            model,
            target,
            indices=indices,
            add_to_counts=add_to_counts,
            directional=directional,
            aggregations="all",
            skip_threshold=skip_threshold,
            batch_size=batch_size,
        )
        for k, v in ind.items():
            if directional:
                raw_scores[f"IND_{k}_positive"] = v[0]
                raw_scores[f"IND_{k}_negative"] = v[1]
            else:
                raw_scores[f"IND_{k}"] = v

    primary_key = "OOD_combined" if method in ("ood", "both") else "IND_exp_weighted_mean"
    gene_names = _gene_names(model)
    scores_df = _format_scores_dataframe(
        raw_scores, stats_df, gene_names, key=primary_key, directional=directional, hide_vanished=hide_vanished
    )

    k_top = max(1, min(int(top_n), len(gene_names)))
    title_meta = stats_df.set_index("title")
    top_rows: list[dict[str, Any]] = []
    for col in scores_df.columns:
        base_title = col[:-1] if directional and col[-1] in ("+", "-") else col
        direction = col[-1] if directional and col[-1] in ("+", "-") else ""
        s_col = scores_df[col]
        top_idx = s_col.nlargest(k_top)
        meta_row = title_meta.loc[base_title]
        top_rows.append(
            {
                "split_title": col,
                "title": base_title,
                "direction": direction,
                "original_dim_id": int(meta_row["original_dim_id"]),
                "reconstruction_effect": float(meta_row["reconstruction_effect"]),
                "donor_var_fraction": float(meta_row["donor_var_fraction"]),
                "vanished": bool(meta_row["vanished"]),
                "max_score": float(top_idx.iloc[0]) if len(top_idx) else float("nan"),
                "top_genes": ", ".join(str(g) for g in top_idx.index),
            }
        )
    top_genes_df = pd.DataFrame(top_rows)
    return {
        "stats": stats_df,
        "scores": scores_df,
        "raw_scores": raw_scores,
        "top_genes": top_genes_df,
    }


@torch.inference_mode()
def _stream_counterfactual_z_means(
    model: HDProVI,
    adata: Any,
    *,
    cell_idx: np.ndarray,
    target_idx: np.ndarray,
    batch_size: int = 256,
) -> np.ndarray:
    """Return ``(len(target_idx), n_latent)`` mean counterfactual ``z`` across ``cell_idx``."""
    targets_t = torch.as_tensor(target_idx, dtype=torch.long, device=model.device)
    n_targets = int(target_idx.size)
    n_latent = int(model.module.n_latent)
    z_sum = np.zeros((n_targets, n_latent), dtype=np.float64)
    total_w = 0.0
    loader_idx, _, weights = _loader_rows(adata, cell_idx)
    loader = model._make_data_loader(adata=adata, indices=loader_idx, batch_size=batch_size, shuffle=False)
    cursor = 0
    with _eval_mode(model.module):
        for tensors in loader:
            tensors = _move_tensors_to_device(tensors, model.device)
            inf_out = model.module.inference(**model.module._get_inference_input(tensors))
            u_loc = inf_out["qu"].loc
            bsz = int(u_loc.shape[0])
            z_cf = model.module.compute_counterfactual_z(u_loc, targets_t, deterministic=True)
            z_np = z_cf.detach().cpu().numpy().astype(np.float64)
            if weights is None:
                z_sum += z_np.sum(axis=0)
                total_w += float(bsz)
            else:
                w = weights[cursor : cursor + bsz].astype(np.float64)
                z_sum += np.tensordot(w, z_np, axes=(0, 0))
                total_w += float(w.sum())
            cursor += bsz
    return z_sum / max(total_w, 1.0)


def test_split_effects(
    model: HDProVI,
    adata: AnnData | MuData | None = None,
    *,
    group1: str | Sequence[Any] | None = None,
    group2: str | Sequence[Any] | None = None,
    group_key: str | None = None,
    covariate_key: str | None = None,
    covariates: str | Sequence[str] | None = None,
    sample_subset: Sequence[Any] | None = None,
    cell_type_key: str | None = None,
    cell_type: str | Sequence[str] | None = None,
    donor_key: str | None = None,
    indices: Any | None = None,
    delta: float = 0.0,
    fdr_target: float = 0.05,
    vanished_threshold: float = 0.5,
    hide_vanished: bool = True,
    top_n_genes: int = 10,
    batch_size: int = 256,
    random_state: int = 0,
) -> pd.DataFrame:
    """Donor-level Empirical-Bayes factor test across DRVI splits annotated with top OOD genes.

    Tests which non-vanished latent splits shift between donor groups (``group1`` vs.
    ``group2``) or along a continuous/binary ``covariate_key``, with optional multi-covariate
    OLS adjustment (``covariates``) and automatic paired-donor detection via ``donor_key``.
    """
    model._check_if_trained(warn=False)
    _require_drvi_decoder(model, "test_split_effects")
    is_cov_mode = covariate_key is not None
    if is_cov_mode and (group1 is not None or group2 is not None):
        raise ValueError("Pass either (group1, group2) or covariate_key, not both.")
    if not is_cov_mode and (group1 is None or group2 is None):
        raise ValueError("Provide either (group1, group2) or covariate_key.")

    target = model._validate_anndata(adata)
    obs_df = model._get_obs_df(target)
    resolved_donor_key = model._resolve_donor_key(donor_key)
    cell_idx = _resolve_cell_indices(target, indices)
    if cell_type is not None and cell_type_key is None:
        raise ValueError("cell_type needs cell_type_key.")
    if cell_type_key is not None:
        if cell_type is None:
            raise ValueError("cell_type must be specified when cell_type_key is provided.")
        if cell_type_key not in obs_df.columns:
            raise KeyError(f"cell_type_key={cell_type_key!r} is absent from obs.")
        allowed = (
            {str(cell_type)}
            if isinstance(cell_type, (str, bytes, int, float, np.generic))
            else {str(v) for v in cell_type}
        )
        cell_idx = cell_idx[np.isin(obs_df[cell_type_key].iloc[cell_idx].astype(str).to_numpy(), list(allowed))]
        if cell_idx.size == 0:
            raise ValueError(f"No cells match {cell_type_key}={cell_type!r}.")

    cov_list = (
        []
        if covariates is None
        else ([str(covariates)] if isinstance(covariates, str) else [str(c) for c in covariates])
    )
    interp = get_split_effects(
        model,
        target,
        method="ood",
        directional=True,
        vanished_threshold=vanished_threshold,
        hide_vanished=False,
        top_n=top_n_genes,
        batch_size=batch_size,
        random_state=random_state,
    )
    stats_orig = interp["stats"].sort_values("original_dim_id", kind="mergesort").reset_index(drop=True)
    vanished_mask = stats_orig["vanished"].to_numpy(dtype=bool)
    eb_excl = vanished_mask if hide_vanished else np.zeros(len(stats_orig), dtype=bool)

    if is_cov_mode:
        all_covs = list(dict.fromkeys([str(covariate_key), *cov_list]))
        selected_samples, info = validate_sample_metadata(
            obs_df,
            sample_key=model.sample_key,
            covariate_keys=all_covs,
            sample_subset=sample_subset,
            authoritative_order=model.sample_order,
        )
        all_targets, all_names = _resolve_target_indices(model, selected_samples)
        _refuse_untrained_targets(model, all_targets)
        if resolved_donor_key is None:
            warn_if_samples_share_donors(obs_df, sample_key=model.sample_key, samples=all_names)
        unit_info, unit_names, unit_weights = _collapse_design_by_donor(
            info, all_names, all_covs, obs_df, sample_key=model.sample_key, donor_key=resolved_donor_key
        )
        design, _, spec = _build_covariate_design_matrix(unit_info, all_covs)
        col_scales = _covariate_term_scales(all_covs, spec)
        contrast = np.zeros(design.shape[1], dtype=np.float64)
        contrast[1] = 1.0 / col_scales[0]
        z_raw = _stream_counterfactual_z_means(
            model, target, cell_idx=cell_idx, target_idx=all_targets, batch_size=batch_size
        )
        z_u = _collapse_matrix_with_weights(z_raw, unit_weights)
        eb_eff, eb_t, eb_p, eb_d0, eb_s0, _ = _compute_eb_moderated_t_glm(
            z_u, design, contrast, excluded_mask=eb_excl, delta=delta
        )
        meta_attrs: dict[str, Any] = {"covariate_key": str(covariate_key), "donor_units": unit_names}
    else:
        g1_idx, g1_names, g2_idx, g2_names = _resolve_donor_groups(
            model, target, group1=group1, group2=group2, group_key=group_key
        )
        all_targets = np.concatenate([g1_idx, g2_idx])
        _refuse_untrained_targets(model, all_targets)
        if resolved_donor_key is None:
            warn_if_samples_share_donors(obs_df, sample_key=model.sample_key, samples=[*g1_names, *g2_names])
        z_raw = _stream_counterfactual_z_means(
            model, target, cell_idx=cell_idx, target_idx=all_targets, batch_size=batch_size
        )
        n1_raw = int(g1_idx.size)
        z_g1, z_g2, g1_units, g2_units, is_paired = _collapse_two_groups_by_donor(
            z_raw[:n1_raw],
            z_raw[n1_raw:],
            g1_names,
            g2_names,
            obs_df,
            sample_key=model.sample_key,
            donor_key=resolved_donor_key,
        )
        if cov_list:
            design, contrast, _ = _build_two_group_covariate_design(
                obs_df,
                sample_key=model.sample_key,
                donor_key=resolved_donor_key,
                g1_names=g1_names,
                g2_names=g2_names,
                g1_units=g1_units,
                g2_units=g2_units,
                is_paired=is_paired,
                covariates=cov_list,
            )
            eb_eff, eb_t, eb_p, eb_d0, eb_s0, _ = _compute_eb_moderated_t_glm(
                np.vstack([z_g1, z_g2]), design, contrast, excluded_mask=eb_excl, delta=delta
            )
        else:
            eb_eff, eb_t, eb_p, eb_d0, eb_s0 = _compute_eb_moderated_t_arrays(
                z_g1, z_g2, excluded_mask=eb_excl, paired=is_paired, delta=delta
            )
        meta_attrs = {"group1_samples": g1_units, "group2_samples": g2_units, "paired_donors": bool(is_paired)}

    eb_fdr = _benjamini_hochberg(eb_p)
    is_sig = (eb_fdr <= fdr_target) & (np.abs(eb_eff) >= delta) if delta > 0.0 else (eb_fdr <= fdr_target)
    is_sig = np.where(np.isfinite(eb_fdr) & (~eb_excl), is_sig, False)

    top_map = interp["top_genes"].set_index("split_title")["top_genes"].to_dict()
    pos_genes = [top_map.get(f"{t}+", "") for t in stats_orig["title"]]
    neg_genes = [top_map.get(f"{t}-", "") for t in stats_orig["title"]]

    out = pd.DataFrame(
        {
            "original_dim_id": stats_orig["original_dim_id"].to_numpy(dtype=np.int64),
            "reconstruction_effect": stats_orig["reconstruction_effect"].to_numpy(dtype=np.float64),
            "donor_var_fraction": stats_orig["donor_var_fraction"].to_numpy(dtype=np.float64),
            "vanished": vanished_mask,
            "eb_effect": eb_eff,
            "eb_t_stat": eb_t,
            "eb_pvalue": eb_p,
            "eb_fdr": eb_fdr,
            "is_sig": is_sig,
            "top_genes_pos": pos_genes,
            "top_genes_neg": neg_genes,
        },
        index=pd.Index(stats_orig["title"].tolist(), name="split"),
    )
    out["_abs_eff"] = out["eb_effect"].abs()
    out = out.sort_values(
        by=["vanished", "eb_pvalue", "_abs_eff"],
        ascending=[True, True, False],
        na_position="last",
        kind="mergesort",
    ).drop(columns=["_abs_eff"])
    out.attrs.update(
        {
            "eb_prior_df": float(eb_d0),
            "eb_prior_var": float(eb_s0),
            "delta": float(delta),
            "fdr_target": float(fdr_target),
            "covariates": cov_list,
            **meta_attrs,
        }
    )
    return out


# --------------------------------------------------------------------------------------
# Multi-seed consensus DRVI gene-program discovery
# --------------------------------------------------------------------------------------


def _anova_eta2(values: np.ndarray, codes: np.ndarray, n_groups: int) -> float:
    """One-way ANOVA variance fraction (eta^2) explained by integer group codes."""
    if n_groups < 2:
        return 0.0
    x = np.asarray(values, dtype=np.float64)
    mean = float(x.mean())
    tot = float(np.sum((x - mean) ** 2))
    if tot <= 1e-30:
        return 0.0
    counts = np.bincount(codes, minlength=n_groups).astype(np.float64)
    sums = np.bincount(codes, weights=x, minlength=n_groups)
    valid = counts > 0.0
    g_means = sums[valid] / counts[valid]
    between = float(np.sum(counts[valid] * (g_means - mean) ** 2))
    return float(np.clip(between / tot, 0.0, 1.0))


def _chunked_linear_r2_log1p(
    usage: np.ndarray,
    basis: np.ndarray,
    *,
    chunk_size: int = 16_384,
) -> np.ndarray:
    """Exact two-pass chunked OLS R^2 of ``log1p(usage)`` ``(N, M)`` regressed on ``[1, basis]`` ``(N, D)``."""
    n_cells, n_cols = usage.shape
    out = np.zeros(n_cols, dtype=np.float64)
    if basis.size == 0 or n_cells <= 1 or n_cols == 0:
        return out
    n_dim = int(basis.shape[1])
    step = max(1, int(chunk_size))

    u_sum = np.zeros(n_dim, dtype=np.float64)
    y_sum = np.zeros(n_cols, dtype=np.float64)
    for start in range(0, n_cells, step):
        end = min(start + step, n_cells)
        u_sum += np.asarray(basis[start:end], dtype=np.float64).sum(axis=0)
        y_sum += np.log1p(np.asarray(usage[start:end], dtype=np.float64)).sum(axis=0)
    u_mean = u_sum / float(n_cells)
    y_mean = y_sum / float(n_cells)

    xtx = np.zeros((n_dim, n_dim), dtype=np.float64)
    xty = np.zeros((n_dim, n_cols), dtype=np.float64)
    ss_tot = np.zeros(n_cols, dtype=np.float64)
    for start in range(0, n_cells, step):
        end = min(start + step, n_cells)
        xc = np.asarray(basis[start:end], dtype=np.float64) - u_mean[None, :]
        yc = np.log1p(np.asarray(usage[start:end], dtype=np.float64)) - y_mean[None, :]
        xtx += xc.T @ xc
        xty += xc.T @ yc
        ss_tot += np.sum(yc * yc, axis=0)

    xtx = 0.5 * (xtx + xtx.T)
    eigvals, eigvecs = np.linalg.eigh(xtx)
    max_eig = float(eigvals[-1]) if eigvals.size else 0.0
    if max_eig <= 1e-24:
        return out
    keep = eigvals > (1e-20 * max_eig)
    if not np.any(keep):
        return out
    proj = eigvecs[:, keep].T @ xty
    ss_exp = np.sum((proj * proj) / eigvals[keep, None], axis=0)
    ss_floor = np.maximum(1e-24, float(n_cells) * (y_mean * y_mean) * 1e-24)
    valid = ss_tot > ss_floor
    out[valid] = np.clip(ss_exp[valid] / ss_tot[valid], 0.0, 1.0)
    return out


def _consensus_registry_signature(model: HDProVI) -> dict[str, Any]:
    """Extract sample, batch, and covariate registry signature for cross-seed parity checks."""
    mgr = model.adata_manager
    data_reg = mgr.data_registry
    sig: dict[str, Any] = {
        "sample_key": str(model.sample_key),
        "sample_order": [str(s) for s in model.sample_order],
    }
    if REGISTRY_KEYS.BATCH_KEY in data_reg:
        b_reg = mgr.get_state_registry(REGISTRY_KEYS.BATCH_KEY)
        sig["batch_key"] = str(getattr(b_reg, "original_key", ""))
        sig["batch_mapping"] = [str(x) for x in getattr(b_reg, "categorical_mapping", ())]
    else:
        sig["batch_key"] = None
        sig["batch_mapping"] = []
    if REGISTRY_KEYS.CAT_COVS_KEY in data_reg:
        c_reg = mgr.get_state_registry(REGISTRY_KEYS.CAT_COVS_KEY)
        field_keys = [str(k) for k in getattr(c_reg, "field_keys", ())]
        raw_maps = getattr(c_reg, "mappings", {}) or {}
        sig["cat_covs"] = {k: [str(v) for v in raw_maps.get(k, ())] for k in field_keys}
    else:
        sig["cat_covs"] = {}
    if REGISTRY_KEYS.CONT_COVS_KEY in data_reg:
        cont_reg = mgr.get_state_registry(REGISTRY_KEYS.CONT_COVS_KEY)
        sig["cont_covs"] = [str(k) for k in getattr(cont_reg, "columns", ())]
    else:
        sig["cont_covs"] = []
    return sig


def _col_pearson_matrix(mat: np.ndarray) -> np.ndarray:
    """Column-wise Pearson correlation matrix ``(M, M)`` with constant columns mapped to 0."""
    xc = mat - mat.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(xc, axis=0)
    safe = np.where(norms > 1e-12, norms, 1.0)
    xn = xc / safe[None, :]
    xn[:, norms <= 1e-12] = 0.0
    corr = xn.T @ xn
    corr = 0.5 * (corr + corr.T)
    return np.clip(corr, -1.0, 1.0)


def _chunked_col_pearson_log1p(mat: np.ndarray, *, chunk_size: int = 16_384) -> np.ndarray:
    """Exact two-pass chunked column-wise Pearson correlation of ``log1p(mat)``.

    Computes the exact full-dataset correlation matrix ``(M, M)`` with ``O(chunk_size * M)``
    peak working memory so ultra-rare cell populations are never lost to cell subsampling,
    while centering in float64 before accumulating ``xc.T @ xc`` to avoid catastrophic
    cancellation on large-offset columns. Constant columns map to ``0.0`` (matching
    ``_col_pearson_matrix``).
    """
    n_cells, n_cols = mat.shape
    if n_cols == 0 or n_cells == 0:
        return np.zeros((n_cols, n_cols), dtype=np.float64)
    step = max(1, int(chunk_size))

    col_sum = np.zeros(n_cols, dtype=np.float64)
    for start in range(0, n_cells, step):
        blk = np.log1p(np.asarray(mat[start : start + step], dtype=np.float64))
        col_sum += blk.sum(axis=0)
    mean = col_sum / float(n_cells)

    gram = np.zeros((n_cols, n_cols), dtype=np.float64)
    for start in range(0, n_cells, step):
        blk = np.log1p(np.asarray(mat[start : start + step], dtype=np.float64))
        xc = blk - mean[None, :]
        gram += xc.T @ xc

    norms = np.sqrt(np.clip(np.diag(gram), 0.0, None))
    valid = norms > 1e-12
    safe = np.where(valid, norms, 1.0)
    corr = gram / np.outer(safe, safe)
    corr[~valid, :] = 0.0
    corr[:, ~valid] = 0.0
    corr = 0.5 * (corr + corr.T)
    return np.clip(corr, -1.0, 1.0)


def _row_cosine_matrix(mat: np.ndarray) -> np.ndarray:
    """Row-wise cosine similarity matrix ``(M, M)`` with zero rows mapped to 0."""
    norms = np.linalg.norm(mat, axis=1)
    safe = np.where(norms > 1e-12, norms, 1.0)
    xn = mat / safe[:, None]
    xn[norms <= 1e-12, :] = 0.0
    cos = xn @ xn.T
    cos = 0.5 * (cos + cos.T)
    return np.clip(cos, 0.0, 1.0)


def _extract_seed_drvi_programs(
    model: HDProVI,
    adata: AnnData | MuData,
    *,
    cell_idx: np.ndarray,
    sim_idx: np.ndarray | None = None,
    seed_label: Any,
    usage_metric: str = "soft_threshold",
    ko_threshold: float = 0.1,
    add_to_counts: float = 0.5,
    reference_library_size: float = 1e4,
    min_active_cells: int = 5,
    min_max_usage: float = 0.0,
    min_z_range: float = 0.5,
    batch_size: int = 256,
) -> dict[str, Any]:
    """Extract active directional knockout programs and per-split diagnostics for one seed."""
    raw = _collect_drvi_knockout_effects(
        model,
        adata,
        cell_idx=cell_idx,
        usage_metric=usage_metric,
        ko_threshold=ko_threshold,
        add_to_counts=add_to_counts,
        reference_library_size=reference_library_size,
        batch_size=batch_size,
    )
    usage = raw["usage"]  # (N, 2K)
    usage_l1 = raw["usage_l1"]  # (N, 2K)
    gene_num = raw["gene_num"]  # (2K, G)
    z = raw["z"]  # (N, K)
    z_off = raw["z_off"]  # (K,)
    z_base = raw["z_base"]  # (N, K)
    u = raw["u"]  # (N, n_latent_u)
    n_k = int(z.shape[1])

    eps = z - z_base
    zb_var = np.var(z_base, axis=0)
    eps_var = np.var(eps, axis=0)
    tot_var = zb_var + eps_var
    dvf_k = np.where(tot_var > 1e-12, eps_var / np.maximum(tot_var, 1e-12), 0.0)
    z_range_k = np.ptp(z, axis=0) if z.shape[0] else np.zeros(n_k, dtype=np.float64)

    active_cols: list[int] = []
    meta_rows: list[dict[str, Any]] = []
    gene_rows: list[np.ndarray] = []

    _ = sim_idx  # retained for call-site compatibility; u_r2 is always computed over all cells
    usage_r2_all = _chunked_linear_r2_log1p(usage, u)

    for j in range(2 * n_k):
        k = j % n_k
        direction = "+" if j < n_k else "-"
        if float(z_range_k[k]) < float(min_z_range):
            continue
        u_col = usage[:, j]
        n_act = int((u_col > 0.0).sum())
        u_sum = float(u_col.sum())
        u_max = float(u_col.max()) if u_col.size else 0.0
        if u_sum <= 0.0 or n_act < min_active_cells or u_max <= min_max_usage:
            continue
        z_dev = z[:, k] - float(z_off[k])
        max_dir_z = (
            float(np.max(np.clip(z_dev, 0.0, None))) if direction == "+" else float(np.max(np.clip(-z_dev, 0.0, None)))
        )
        active_cols.append(j)
        gene_rows.append(gene_num[j] / u_sum)
        meta_rows.append(
            {
                "seed": seed_label,
                "original_dim_id": int(k),
                "direction": direction,
                "split_label": f"dim_{k}{direction}",
                "active_cells": n_act,
                "mean_usage": float(u_col.mean()),
                "max_usage": u_max,
                "max_abs_z": max_dir_z,
                "z_range": float(z_range_k[k]),
                "donor_var_fraction": float(dvf_k[k]),
                "u_r2": float(usage_r2_all[j]),
            }
        )

    n_genes = int(gene_num.shape[1])
    if active_cols:
        idx_arr = np.asarray(active_cols, dtype=np.int64)
        usage_keep = usage[:, idx_arr]
        usage_l1_keep = usage_l1[:, idx_arr]
        gene_keep = np.stack(gene_rows, axis=0)
    else:
        usage_keep = np.zeros((usage.shape[0], 0), dtype=np.float64)
        usage_l1_keep = np.zeros((usage.shape[0], 0), dtype=np.float64)
        gene_keep = np.zeros((0, n_genes), dtype=np.float64)

    return {
        "usage": usage_keep,
        "usage_l1": usage_l1_keep,
        "gene_scores": gene_keep,
        "meta": meta_rows,
        "batch": raw["batch"],
        "log_library": raw["log_library"],
    }


def _cluster_consensus_candidates(
    sim_mat: np.ndarray,
    seed_ids: np.ndarray,
    *,
    match_threshold: float,
) -> list[list[int]]:
    """Disjoint-seed complete-linkage agglomerative clustering of candidate programs.

    Guarantees at most one candidate per seed in every cluster and requires every pair of
    members inside a cluster to have pairwise similarity ``>= match_threshold``. Merges
    greedily by highest average cross-cluster similarity (tie-breaking by minimum linkage
    then smallest canonical member index) for deterministic, chain-free clusters.
    """
    n_cand = int(sim_mat.shape[0])
    if n_cand == 0:
        return []
    clusters: dict[int, list[int]] = {i: [i] for i in range(n_cand)}
    cluster_seeds: dict[int, set[int]] = {i: {int(seed_ids[i])} for i in range(n_cand)}
    # Maintain pairwise min and sum cross-cluster similarities for O(M^2) updates.
    min_link = sim_mat.astype(np.float64).copy()
    sum_link = sim_mat.astype(np.float64).copy()
    same_seed = seed_ids[:, None] == seed_ids[None, :]
    min_link[same_seed] = -1.0
    sum_link[same_seed] = -1.0
    np.fill_diagonal(min_link, -1.0)
    np.fill_diagonal(sum_link, -1.0)

    active = list(range(n_cand))
    thr = float(match_threshold)

    while len(active) > 1:
        best_pair: tuple[int, int] | None = None
        best_key: tuple[float, float, int, int] = (-1.0, -1.0, 0, 0)
        n_act = len(active)
        for ia in range(n_act):
            a = active[ia]
            size_a = len(clusters[a])
            for ib in range(ia + 1, n_act):
                b = active[ib]
                ml = float(min_link[a, b])
                if ml < thr:
                    continue
                mean_sim = float(sum_link[a, b]) / float(size_a * len(clusters[b]))
                key = (mean_sim, ml, -clusters[a][0], -clusters[b][0])
                if key > best_key:
                    best_key = key
                    best_pair = (a, b)
        if best_pair is None:
            break
        a, b = best_pair
        clusters[a] = sorted(clusters[a] + clusters[b])
        cluster_seeds[a] |= cluster_seeds[b]
        del clusters[b]
        del cluster_seeds[b]
        active.remove(b)

        seeds_a = cluster_seeds[a]
        for c in active:
            if c == a:
                continue
            if not seeds_a.isdisjoint(cluster_seeds[c]):
                min_link[a, c] = min_link[c, a] = -1.0
                sum_link[a, c] = sum_link[c, a] = -1.0
            else:
                new_min = min(float(min_link[a, c]), float(min_link[b, c]))
                new_sum = float(sum_link[a, c]) + float(sum_link[b, c])
                min_link[a, c] = min_link[c, a] = new_min
                sum_link[a, c] = sum_link[c, a] = new_sum

    return [clusters[cid] for cid in active]


def consensus_drvi_programs(
    models: Mapping[Any, HDProVI] | Sequence[HDProVI],
    adata: AnnData | MuData | None = None,
    *,
    indices: Any | None = None,
    usage_metric: Literal["soft_threshold", "l1", "l2"] = "soft_threshold",
    ko_threshold: float = 0.1,
    add_to_counts: float = 0.5,
    reference_library_size: float = 1e4,
    min_active_cells: int = 5,
    min_max_usage: float = 0.0,
    min_z_range: float = 0.5,
    similarity_metric: Literal["combined", "usage", "gene"] = "combined",
    match_threshold: float = 0.5,
    reproducible_fraction: float = 0.75,
    aggregation: Literal["median", "mean"] = "median",
    max_cells_similarity: int = 20_000,
    top_n_genes: int = 10,
    batch_size: int = 256,
    random_state: int = 0,
) -> dict[str, Any]:
    """Discover reproducible DRVI gene programs across multiple independently trained seeds.

    For each seed model (trained with ``decoder_mode="drvi"``, ``n_split == n_latent``, and
    ``split_aggregation="logsumexp"``), computes exact leave-one-split-out knockout log-effects
    per cell and gene, splits them into directional ``+``/``-`` non-negative cell usage and
    usage-weighted gene score vectors, and clusters active directional programs across seeds
    using disjoint-seed complete-linkage clustering.

    Each consensus program is classified as ``"reproducible"`` (supported by at least
    ``ceil(reproducible_fraction * n_seeds)`` seeds, minimum 2), ``"partial"`` (at least 2
    seeds but below the reproducible threshold), or ``"singleton"`` (1 seed only), and
    annotated with hierarchical donor variance (``donor_var_fraction``), ``u``-manifold
    alignment (``u_r2``), batch/sample variance fractions (``batch_eta2``, ``sample_eta2``,
    ``max_sample_share``), and library-size correlation (``library_corr``).

    Parameters
    ----------
    models
        Mapping ``{seed: model}`` or sequence of at least two trained :class:`~hdprovi.HDProVI`
        models initialized with ``decoder_mode="drvi"``.
    adata
        AnnData or MuData evaluated across all seeds. Defaults to the first model's training
        data.
    indices
        Optional subset of cell positions. Defaults to all cells.
    usage_metric
        Per-cell knockout-effect reduction across genes: ``"soft_threshold"`` (default, sums
        positive effects ``max(max(ko, 0) - ko_threshold, 0)``), ``"l1"`` (sums
        ``max(ko, 0)``), or ``"l2"`` (Euclidean norm of ``max(ko, 0)``). Note that
        ``soft_to_l1_ratio`` in the returned ``programs`` table is always the ratio of total
        consensus usage under ``usage_metric`` to total raw positive ``L1`` usage.
    ko_threshold
        Dead-zone threshold in nats for ``usage_metric="soft_threshold"`` (default ``0.1``).
    add_to_counts
        Count-scale pseudocount added at ``reference_library_size`` anchored at the intact
        cell's total rate ``Z = sum_{j,g} exp(l_jg)`` when computing knockout log-effects
        ``log(S * rho + c0) - log(S * (Z^{(-k)} / Z) * rho^{(-k)} + c0)`` (default ``0.5``,
        i.e. 50 CPM at ``1e4`` UMIs). Holding ``Z`` fixed avoids simplex compositional
        spillover onto unaffected genes while suppressing noisy log-rate swings on unexpressed
        genes in sparse scRNA-seq. Set ``0.0`` for undamped log-rate differences.
    reference_library_size
        Fixed per-cell library size ``S`` on which ``add_to_counts`` is applied (default
        ``1e4``, CP10K scale), keeping knockout usage invariant to per-cell sequencing depth.
    min_active_cells
        Minimum number of cells with positive knockout usage required for a seed's directional
        split to enter consensus matching.
    min_max_usage
        Minimum peak cell usage required for a seed's directional split to enter matching.
    min_z_range
        Minimum peak-to-peak latent range ``max(z_k) - min(z_k)`` across cells required for
        a split to enter consensus matching (default ``0.5``). Filters collapsed constant-offset
        splits even when their mean is non-zero under HDProVI's hierarchical ``MoG`` prior,
        while preserving rare cell-state and single-donor programs.
    similarity_metric
        Cross-seed similarity used for clustering: ``"combined"`` (default, geometric mean of
        non-negative ``log1p(usage)`` Pearson correlation and centered gene-score Pearson
        correlation), ``"usage"``, or ``"gene"``.
    match_threshold
        Minimum pairwise similarity in ``(0, 1]`` required for every pair of seed members
        within a consensus cluster (default ``0.5``).
    reproducible_fraction
        Minimum fraction of seeds in ``(0, 1]`` required to classify a consensus program as
        ``"reproducible"`` (default ``0.75``, with a floor of 2 seeds).
    aggregation
        How member usage and gene-score vectors are combined across seeds within each cluster:
        ``"median"`` (default, suppresses single-seed spikes) or ``"mean"``.
    max_cells_similarity
        Retained for backwards compatibility (must be ``>= 2``). Cross-seed ``usage_corr``,
        ``u_r2`` (chunked two-pass linear OLS ``R^2`` on ``u``; note that global linear ``R^2``
        is mathematically bounded by program prevalence for very rare populations), and
        ``library_corr`` are all computed exactly across all cells so ultra-rare populations
        are never dropped by subsampling.
    top_n_genes
        Number of top driving genes listed in the ``top_genes`` summary column.
    batch_size
        Minibatch size for streaming knockout forward passes.
    random_state
        Retained for backwards compatibility (exact full-dataset computations are deterministic
        and do not subsample cells).

    Returns
    -------
    dict[str, Any]
        Dictionary with keys:

        - ``"programs"``: per-program summary :class:`pandas.DataFrame` ordered by tier,
          supporting seed count, and mean usage. Includes ``donor_var_fraction`` (computed per
          undirected split axis ``k``), ``u_r2`` (prevalence-dependent global linear ``R^2`` on
          ``u``), ``max_peer_usage_corr`` and ``max_peer_gene_corr`` (highest correlation with
          any other consensus program, flagging redundant splits), ``batch_eta2``,
          ``sample_eta2``, ``max_sample_share``, ``library_corr``, and ``top_genes``.
        - ``"usage"``: ``(n_cells, n_programs)`` float32 :class:`pandas.DataFrame` of
          consensus per-cell program activity in nats.
        - ``"gene_scores"``: ``(n_genes, n_programs)`` float32 :class:`pandas.DataFrame` of
          consensus usage-weighted mean positive knockout log-effects per gene.
        - ``"members"``: per-seed active candidate :class:`pandas.DataFrame` with cluster
          assignment and per-seed diagnostics.
        - ``"summary"``: high-level dictionary of consensus counts and median stability metrics.
    """
    if isinstance(models, (str, bytes)):
        raise TypeError("models must be a mapping or sequence of trained HDProVI models.")
    if isinstance(models, Mapping):
        raw_keys = list(models.keys())
        if any(isinstance(k, (bool, np.bool_)) for k in raw_keys):
            raise TypeError("Seed keys must not be booleans.")
        try:
            seed_labels = sorted(raw_keys)
        except TypeError:
            seed_labels = sorted(raw_keys, key=str)
        model_list = [models[k] for k in seed_labels]
    else:
        model_list = list(models)
        seed_labels = list(range(len(model_list)))

    n_seeds_total = len(model_list)
    if n_seeds_total < 2:
        raise ValueError(f"consensus_drvi_programs requires at least two trained DRVI models; got {n_seeds_total}.")

    if usage_metric not in ("soft_threshold", "l1", "l2"):
        raise ValueError(f"usage_metric must be 'soft_threshold', 'l1', or 'l2'; got {usage_metric!r}.")
    if not (np.isfinite(ko_threshold) and float(ko_threshold) >= 0.0):
        raise ValueError(f"ko_threshold must be finite and >= 0; got {ko_threshold!r}.")
    if not (np.isfinite(add_to_counts) and float(add_to_counts) >= 0.0):
        raise ValueError(f"add_to_counts must be finite and >= 0; got {add_to_counts!r}.")
    if not (np.isfinite(reference_library_size) and float(reference_library_size) > 0.0):
        raise ValueError(f"reference_library_size must be finite and > 0; got {reference_library_size!r}.")
    if int(min_active_cells) < 1:
        raise ValueError(f"min_active_cells must be >= 1; got {min_active_cells!r}.")
    if not (np.isfinite(min_max_usage) and float(min_max_usage) >= 0.0):
        raise ValueError(f"min_max_usage must be finite and >= 0; got {min_max_usage!r}.")
    if not (np.isfinite(min_z_range) and float(min_z_range) >= 0.0):
        raise ValueError(f"min_z_range must be finite and >= 0; got {min_z_range!r}.")
    if similarity_metric not in ("combined", "usage", "gene"):
        raise ValueError(f"similarity_metric must be 'combined', 'usage', or 'gene'; got {similarity_metric!r}.")
    if not (np.isfinite(match_threshold) and 0.0 < float(match_threshold) <= 1.0):
        raise ValueError(f"match_threshold must be in (0, 1]; got {match_threshold!r}.")
    if not (np.isfinite(reproducible_fraction) and 0.0 < float(reproducible_fraction) <= 1.0):
        raise ValueError(f"reproducible_fraction must be in (0, 1]; got {reproducible_fraction!r}.")
    if aggregation not in ("median", "mean"):
        raise ValueError(f"aggregation must be 'median' or 'mean'; got {aggregation!r}.")
    if int(max_cells_similarity) < 2:
        raise ValueError(f"max_cells_similarity must be >= 2; got {max_cells_similarity!r}.")
    if int(top_n_genes) < 1:
        raise ValueError(f"top_n_genes must be >= 1; got {top_n_genes!r}.")
    if int(batch_size) < 1:
        raise ValueError(f"batch_size must be >= 1; got {batch_size!r}.")

    for i in range(n_seeds_total):
        for j in range(i + 1, n_seeds_total):
            if model_list[i] is model_list[j]:
                warnings.warn(
                    f"Seeds {seed_labels[i]!r} and {seed_labels[j]!r} reference the exact same model object; "
                    "consensus reproducibility will be artificially inflated.",
                    UserWarning,
                    stacklevel=2,
                )

    ref_genes: list[str] | None = None
    ref_reg_sig: dict[str, Any] | None = None
    for s_lbl, m in zip(seed_labels, model_list, strict=True):
        m._check_if_trained(warn=False)
        drvi_rna = _require_drvi_decoder(m, "consensus_drvi_programs")
        if int(m.module.n_latent) != int(drvi_rna.n_split):
            raise ValueError(
                f"Seed {s_lbl!r} has n_split={drvi_rna.n_split} != n_latent={m.module.n_latent}; "
                "consensus_drvi_programs requires n_split == n_latent."
            )
        if str(drvi_rna.split_aggregation) != "logsumexp":
            raise ValueError(
                f"Seed {s_lbl!r} uses split_aggregation={drvi_rna.split_aggregation!r}; "
                "consensus_drvi_programs requires split_aggregation='logsumexp'."
            )
        genes_m = list(_gene_names(m))
        if ref_genes is None:
            ref_genes = genes_m
        elif genes_m != ref_genes:
            raise ValueError(f"Seed {s_lbl!r} gene order/names do not match seed {seed_labels[0]!r}.")
        sig_m = _consensus_registry_signature(m)
        if ref_reg_sig is None:
            ref_reg_sig = sig_m
        elif sig_m != ref_reg_sig:
            diffs = [k for k in ref_reg_sig if sig_m.get(k) != ref_reg_sig.get(k)]
            raise ValueError(
                f"Seed {s_lbl!r} data registry does not match seed {seed_labels[0]!r} on field(s) {diffs}; "
                "all consensus seeds must share identical sample_key, sample_order, batch, and covariate registries."
            )

    if ref_genes is None:
        raise RuntimeError("No reference gene names were collected across consensus seeds.")
    # scvi's _validate_anndata / transfer_fields can advance global numpy RNG state; isolate it.
    numpy_state = np.random.get_state()
    try:
        target = model_list[0]._validate_anndata(adata)
        for m in model_list[1:]:
            m._validate_anndata(target)

        cell_idx = _resolve_cell_indices(target, indices)
        if cell_idx.size == 0:
            raise ValueError("No cells selected for consensus_drvi_programs().")

        n_cells = int(cell_idx.size)
        n_genes = len(ref_genes)
        obs_df = model_list[0]._get_obs_df(target)
        obs_names = pd.Index(obs_df.index[cell_idx], name="cell")
        gene_index = pd.Index(ref_genes, name="gene")

        sample_col = model_list[0].sample_key
        sample_cat = pd.Categorical(obs_df[sample_col].iloc[cell_idx].astype(str))
        sample_codes = sample_cat.codes.astype(np.int64)
        sample_names = np.asarray(sample_cat.categories, dtype=str)
        n_samples = int(len(sample_names))

        sim_idx = np.arange(n_cells, dtype=np.int64)

        usage_parts: list[np.ndarray] = []
        usage_l1_parts: list[np.ndarray] = []
        gene_parts: list[np.ndarray] = []
        member_meta: list[dict[str, Any]] = []
        seed_id_parts: list[np.ndarray] = []
        batch_codes: np.ndarray | None = None
        log_library: np.ndarray | None = None

        for s_idx, (s_lbl, m) in enumerate(zip(seed_labels, model_list, strict=True)):
            ext = _extract_seed_drvi_programs(
                m,
                target,
                cell_idx=cell_idx,
                sim_idx=sim_idx,
                seed_label=s_lbl,
                usage_metric=usage_metric,
                ko_threshold=ko_threshold,
                add_to_counts=float(add_to_counts),
                reference_library_size=float(reference_library_size),
                min_active_cells=int(min_active_cells),
                min_max_usage=float(min_max_usage),
                min_z_range=float(min_z_range),
                batch_size=int(batch_size),
            )
            if batch_codes is None:
                batch_codes = ext["batch"]
                log_library = ext["log_library"]
            n_m = len(ext["meta"])
            if n_m > 0:
                usage_parts.append(ext["usage"])
                usage_l1_parts.append(ext["usage_l1"])
                gene_parts.append(ext["gene_scores"])
                member_meta.extend(ext["meta"])
                seed_id_parts.append(np.full(n_m, s_idx, dtype=np.int64))
    finally:
        np.random.set_state(numpy_state)

    if batch_codes is None or log_library is None:
        raise RuntimeError("No batch or library metadata was extracted across consensus seeds.")
    batch_cat = pd.Categorical(batch_codes)
    b_codes = batch_cat.codes.astype(np.int64)
    n_batches = int(len(batch_cat.categories))

    program_cols = [
        "tier",
        "n_seeds",
        "n_seeds_total",
        "seed_fraction",
        "mean_usage",
        "max_usage",
        "active_cells",
        "active_fraction",
        "mean_usage_l1",
        "soft_to_l1_ratio",
        "mean_similarity",
        "mean_usage_corr",
        "mean_gene_corr",
        "mean_gene_cos",
        "usage_between_seed_sd",
        "max_peer_usage_corr",
        "max_peer_gene_corr",
        "donor_var_fraction",
        "u_r2",
        "batch_eta2",
        "sample_eta2",
        "max_sample_share",
        "top_sample",
        "n_active_samples",
        "library_corr",
        "top_genes",
        "members",
    ]
    member_cols = [
        "seed",
        "original_dim_id",
        "direction",
        "split_label",
        "program",
        "tier",
        "active_cells",
        "mean_usage",
        "max_usage",
        "max_abs_z",
        "donor_var_fraction",
        "u_r2",
    ]

    if not member_meta:
        empty_prog = pd.DataFrame(columns=program_cols, index=pd.Index([], name="program"))
        empty_prog.attrs.update(
            {
                "n_seeds": n_seeds_total,
                "n_cells": n_cells,
                "n_genes": n_genes,
                "usage_metric": usage_metric,
                "ko_threshold": float(ko_threshold),
                "add_to_counts": float(add_to_counts),
                "reference_library_size": float(reference_library_size),
                "similarity_metric": similarity_metric,
                "match_threshold": float(match_threshold),
                "reproducible_fraction": float(reproducible_fraction),
                "aggregation": aggregation,
                "n_reproducible": 0,
                "n_partial": 0,
                "n_singleton": 0,
            }
        )
        return {
            "programs": empty_prog,
            "usage": pd.DataFrame(index=obs_names, columns=pd.Index([], name="program"), dtype=np.float32),
            "gene_scores": pd.DataFrame(index=gene_index, columns=pd.Index([], name="program"), dtype=np.float32),
            "members": pd.DataFrame(columns=member_cols),
            "summary": {
                "n_seeds": n_seeds_total,
                "n_candidates_total": 0,
                "n_programs": 0,
                "n_reproducible": 0,
                "n_partial": 0,
                "n_singleton": 0,
                "reproducible_candidate_fraction": 0.0,
                "median_reproducible_usage_corr": float("nan"),
                "median_reproducible_gene_cos": float("nan"),
            },
        }

    u_all = np.concatenate(usage_parts, axis=1)  # (N, M)
    u_l1_all = np.concatenate(usage_l1_parts, axis=1)  # (N, M)
    g_all = np.concatenate(gene_parts, axis=0)  # (M, G)
    seed_ids = np.concatenate(seed_id_parts, axis=0)  # (M,)

    usage_corr = _chunked_col_pearson_log1p(u_all)
    gene_corr = _col_pearson_matrix(g_all.T)
    gene_cos = _row_cosine_matrix(g_all)
    if similarity_metric == "combined":
        sim_mat = np.sqrt(np.clip(usage_corr, 0.0, 1.0) * np.clip(gene_corr, 0.0, 1.0))
    elif similarity_metric == "usage":
        sim_mat = np.clip(usage_corr, 0.0, 1.0)
    else:
        sim_mat = np.clip(gene_corr, 0.0, 1.0)
    sim_mat = 0.5 * (sim_mat + sim_mat.T)
    np.fill_diagonal(sim_mat, 1.0)

    clusters = _cluster_consensus_candidates(sim_mat, seed_ids, match_threshold=float(match_threshold))
    min_rep_seeds = max(2, int(math.ceil(float(reproducible_fraction) * n_seeds_total)))
    k_top = min(int(top_n_genes), n_genes)
    agg_fn = np.median if aggregation == "median" else np.mean
    if n_cells >= 3 and float(np.ptp(log_library)) > 0.0:
        lib_ranks = rankdata(log_library)
        lib_ranks -= lib_ranks.mean()
        lib_rank_norm = float(np.linalg.norm(lib_ranks))
    else:
        lib_ranks = np.empty(0, dtype=np.float64)
        lib_rank_norm = 0.0

    raw_records: list[dict[str, Any]] = []
    for members in clusters:
        n_s = len(members)
        if n_s == 1:
            tier = "singleton"
        elif n_s >= min_rep_seeds:
            tier = "reproducible"
        else:
            tier = "partial"

        u_sub_mat = u_all[:, members]
        u_l1_sub_mat = u_l1_all[:, members]
        g_sub_mat = g_all[members, :]

        cons_u = agg_fn(u_sub_mat, axis=1)
        cons_u_l1 = agg_fn(u_l1_sub_mat, axis=1)
        cons_g = agg_fn(g_sub_mat, axis=0)

        active_mask = cons_u > 0.0
        n_act_cells = int(active_mask.sum())
        mean_u = float(cons_u.mean())
        max_u = float(cons_u.max()) if n_cells else 0.0
        mean_l1 = float(cons_u_l1.mean())
        sum_l1 = float(cons_u_l1.sum())
        soft_ratio = float(cons_u.sum() / sum_l1) if sum_l1 > 1e-12 else 0.0

        if n_s >= 2:
            iu, ju = np.triu_indices(n_s, k=1)
            m_arr = np.asarray(members, dtype=np.int64)
            mean_sim = float(np.mean(sim_mat[m_arr[iu], m_arr[ju]]))
            mean_ucorr = float(np.mean(usage_corr[m_arr[iu], m_arr[ju]]))
            mean_gcorr = float(np.mean(gene_corr[m_arr[iu], m_arr[ju]]))
            mean_gcos = float(np.mean(gene_cos[m_arr[iu], m_arr[ju]]))
            sd_cells = u_sub_mat[active_mask] if n_act_cells > 0 else u_sub_mat
            between_sd = float(np.mean(np.std(sd_cells, axis=1, ddof=1)))
        else:
            mean_sim = float("nan")
            mean_ucorr = float("nan")
            mean_gcorr = float("nan")
            mean_gcos = float("nan")
            between_sd = float("nan")

        dvf_mean = float(np.mean([member_meta[idx]["donor_var_fraction"] for idx in members]))
        u_r2_mean = float(np.mean([member_meta[idx]["u_r2"] for idx in members]))
        b_eta2 = _anova_eta2(cons_u, b_codes, n_batches)
        s_eta2 = _anova_eta2(cons_u, sample_codes, n_samples)

        s_sums = np.bincount(sample_codes, weights=cons_u, minlength=n_samples)
        tot_u = float(s_sums.sum())
        if tot_u > 1e-12 and n_samples > 0:
            top_s_idx = int(np.argmax(s_sums))
            max_s_share = float(s_sums[top_s_idx] / tot_u)
            top_sample = str(sample_names[top_s_idx])
            n_act_samples = int((s_sums > 0.01 * tot_u).sum())
        else:
            max_s_share = 0.0
            top_sample = ""
            n_act_samples = 0

        if lib_rank_norm > 0.0 and float(np.ptp(cons_u)) > 0.0:
            u_ranks = rankdata(cons_u)
            u_ranks -= u_ranks.mean()
            u_rank_norm = float(np.linalg.norm(u_ranks))
            lib_r = (
                float(np.clip(np.dot(u_ranks, lib_ranks) / (u_rank_norm * lib_rank_norm), -1.0, 1.0))
                if u_rank_norm > 0.0
                else 0.0
            )
        else:
            lib_r = 0.0
        top_idx = np.argsort(-cons_g, kind="mergesort")[:k_top]
        top_genes_str = ", ".join(ref_genes[i] for i in top_idx)
        members_str = ", ".join(f"{member_meta[idx]['seed']}:{member_meta[idx]['split_label']}" for idx in members)

        raw_records.append(
            {
                "members_idx": members,
                "usage": cons_u.astype(np.float32),
                "gene_scores": cons_g.astype(np.float32),
                "row": {
                    "tier": tier,
                    "n_seeds": int(n_s),
                    "n_seeds_total": int(n_seeds_total),
                    "seed_fraction": float(n_s / n_seeds_total),
                    "mean_usage": mean_u,
                    "max_usage": max_u,
                    "active_cells": n_act_cells,
                    "active_fraction": float(n_act_cells / n_cells),
                    "mean_usage_l1": mean_l1,
                    "soft_to_l1_ratio": soft_ratio,
                    "mean_similarity": mean_sim,
                    "mean_usage_corr": mean_ucorr,
                    "mean_gene_corr": mean_gcorr,
                    "mean_gene_cos": mean_gcos,
                    "usage_between_seed_sd": between_sd,
                    "max_peer_usage_corr": float("nan"),
                    "max_peer_gene_corr": float("nan"),
                    "donor_var_fraction": dvf_mean,
                    "u_r2": u_r2_mean,
                    "batch_eta2": b_eta2,
                    "sample_eta2": s_eta2,
                    "max_sample_share": max_s_share,
                    "top_sample": top_sample,
                    "n_active_samples": n_act_samples,
                    "library_corr": lib_r,
                    "top_genes": top_genes_str,
                    "members": members_str,
                },
            }
        )

    tier_rank = {"reproducible": 0, "partial": 1, "singleton": 2}
    raw_records.sort(
        key=lambda rec: (
            tier_rank[rec["row"]["tier"]],
            -rec["row"]["n_seeds"],
            -rec["row"]["mean_usage"],
            rec["row"]["members"],
        )
    )

    prog_names = [f"P{i + 1}" for i in range(len(raw_records))]
    prog_index = pd.Index(prog_names, name="program")
    usage_mat = np.stack([rec["usage"] for rec in raw_records], axis=1)
    gene_mat = np.stack([rec["gene_scores"] for rec in raw_records], axis=1)
    if len(raw_records) >= 2:
        peer_u = _chunked_col_pearson_log1p(usage_mat)
        np.fill_diagonal(peer_u, -np.inf)
        max_peer_u = np.max(peer_u, axis=1)
        peer_g = _col_pearson_matrix(gene_mat.astype(np.float64, copy=False))
        np.fill_diagonal(peer_g, -np.inf)
        max_peer_g = np.max(peer_g, axis=1)
        for rec, pu, pg in zip(raw_records, max_peer_u, max_peer_g, strict=True):
            rec["row"]["max_peer_usage_corr"] = float(pu)
            rec["row"]["max_peer_gene_corr"] = float(pg)

    programs_df = pd.DataFrame([rec["row"] for rec in raw_records], index=prog_index)
    usage_df = pd.DataFrame(usage_mat, index=obs_names, columns=prog_index)
    gene_scores_df = pd.DataFrame(gene_mat, index=gene_index, columns=prog_index)

    cand_to_prog: dict[int, tuple[str, str]] = {}
    for pname, rec in zip(prog_names, raw_records, strict=True):
        tier = rec["row"]["tier"]
        for c_idx in rec["members_idx"]:
            cand_to_prog[c_idx] = (pname, tier)

    member_rows_out: list[dict[str, Any]] = []
    for c_idx, meta in enumerate(member_meta):
        pname, tier = cand_to_prog[c_idx]
        member_rows_out.append(
            {
                "seed": meta["seed"],
                "original_dim_id": meta["original_dim_id"],
                "direction": meta["direction"],
                "split_label": meta["split_label"],
                "program": pname,
                "tier": tier,
                "active_cells": meta["active_cells"],
                "mean_usage": meta["mean_usage"],
                "max_usage": meta["max_usage"],
                "max_abs_z": meta["max_abs_z"],
                "donor_var_fraction": meta["donor_var_fraction"],
                "u_r2": meta["u_r2"],
            }
        )
    members_df = pd.DataFrame(member_rows_out, columns=member_cols)

    rep_mask = programs_df["tier"] == "reproducible"
    n_rep = int(rep_mask.sum())
    n_part = int((programs_df["tier"] == "partial").sum())
    n_sing = int((programs_df["tier"] == "singleton").sum())
    rep_cand_frac = float((members_df["tier"] == "reproducible").mean()) if len(members_df) else 0.0
    med_rep_ucorr = float(programs_df.loc[rep_mask, "mean_usage_corr"].median()) if n_rep > 0 else float("nan")
    med_rep_gcos = float(programs_df.loc[rep_mask, "mean_gene_cos"].median()) if n_rep > 0 else float("nan")

    programs_df.attrs.update(
        {
            "n_seeds": n_seeds_total,
            "n_cells": n_cells,
            "n_genes": n_genes,
            "usage_metric": usage_metric,
            "ko_threshold": float(ko_threshold),
            "add_to_counts": float(add_to_counts),
            "reference_library_size": float(reference_library_size),
            "similarity_metric": similarity_metric,
            "match_threshold": float(match_threshold),
            "reproducible_fraction": float(reproducible_fraction),
            "aggregation": aggregation,
            "n_reproducible": n_rep,
            "n_partial": n_part,
            "n_singleton": n_sing,
        }
    )

    return {
        "programs": programs_df,
        "usage": usage_df,
        "gene_scores": gene_scores_df,
        "members": members_df,
        "summary": {
            "n_seeds": n_seeds_total,
            "n_candidates_total": int(len(member_meta)),
            "n_programs": int(len(raw_records)),
            "n_reproducible": n_rep,
            "n_partial": n_part,
            "n_singleton": n_sing,
            "reproducible_candidate_fraction": rep_cand_frac,
            "median_reproducible_usage_corr": med_rep_ucorr,
            "median_reproducible_gene_cos": med_rep_gcos,
        },
    }
