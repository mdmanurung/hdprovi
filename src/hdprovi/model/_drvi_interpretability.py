"""DRVI split-decoder interpretability, posterior-collapse diagnostics, and donor-level split testing.

Implements native HDProVI equivalents of the DRVI interpretability pipeline
(Moinfar & Theis 2024; ``drvi.readthedocs.io``) without depending on ``scvi.external.drvi``
internals, plus HDProVI-specific hierarchical decomposition (``z_base`` cell-state vs. ``eps``
donor variance) and donor-level Empirical-Bayes factor testing.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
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
    """Yield ``(effect_tensor, z_loc, z_base, eps)`` per minibatch in ``loader_idx`` order."""
    drvi_rna = _require_drvi_decoder(model, "get_split_effects")
    if directional and int(model.module.n_latent) != int(drvi_rna.n_split):
        raise ValueError(
            "Directional split interpretability requires n_split == n_latent "
            f"(got n_split={drvi_rna.n_split}, n_latent={model.module.n_latent})."
        )
    loader_idx, _, _ = _loader_rows(adata, cell_idx)
    loader = model._make_data_loader(adata=adata, indices=loader_idx, batch_size=batch_size, shuffle=False)
    prev_inspect = drvi_rna.inspect_mode
    drvi_rna.inspect_mode = True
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
                assert per_split is not None
                eff = get_direct_effect_of_latent_splits(per_split, drvi_rna.split_aggregation, add_to_counts)
                if directional:
                    pos_m = (z_loc > 0).to(eff.dtype).unsqueeze(-1)
                    neg_m = (z_loc < 0).to(eff.dtype).unsqueeze(-1)
                    eff = torch.stack([eff * pos_m, eff * neg_m], dim=1)
                yield eff, z_loc, z_base, eps
    finally:
        drvi_rna.inspect_mode = prev_inspect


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

    if has_drvi:
        n_split = int(drvi_rna.n_split)
        can_dir = n_split == n_latent
        for eff, z_loc, z_base, eps in _iter_drvi_split_effects(
            model, target, cell_idx=cell_idx, add_to_counts=add_to_counts, directional=False, batch_size=batch_size
        ):
            share = eff.sum(dim=-1)  # (B, n_split)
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
        loader_idx, _, _ = _loader_rows(target, cell_idx)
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
            ["max", "linear_weighted_mean", "exp_weighted_mean"]
            if aggregations.lower() == "all"
            else [aggregations]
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
    for step_i, (eff, z_loc, _, _) in enumerate(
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
                num = (eff * w).sum(dim=0).detach().cpu().numpy().astype(np.float64)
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
    cont_zero = (
        torch.zeros((int(n_steps), n_cont), dtype=torch.float32, device=model.device) if n_cont > 0 else None
    )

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
        allowed = {str(cell_type)} if isinstance(cell_type, (str, bytes, int, float, np.generic)) else {
            str(v) for v in cell_type
        }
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
        z_raw = _stream_counterfactual_z_means(model, target, cell_idx=cell_idx, target_idx=all_targets, batch_size=batch_size)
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
        z_raw = _stream_counterfactual_z_means(model, target, cell_idx=cell_idx, target_idx=all_targets, batch_size=batch_size)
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
