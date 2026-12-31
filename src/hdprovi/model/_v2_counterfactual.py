"""HDProVI ambient-clean counterfactuals, shift attribution, covariate effects, and donor DE."""

from __future__ import annotations

import hashlib
import inspect
import itertools
import math
import warnings
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
import torch
import xarray as xr
from scipy.optimize import brentq
from scipy.special import digamma, polygamma
from scipy.stats import norm as scipy_norm
from scipy.stats import t as scipy_t
from scvi import REGISTRY_KEYS

from hdprovi._contracts import validate_sample_metadata, warn_if_samples_share_donors
from hdprovi.model._cohort import _loader_order
from hdprovi.module._components import _eval_mode, _move_tensors_to_device

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from anndata import AnnData

    from hdprovi.model._hdprovi import HDProVI
    from hdprovi.model._whole_transcriptome import WholeTranscriptomeDecoder

# Below 8 donors in the smaller group, donor-level bootstrap DE exhibits elevated
# false-positive rates; matches min_samples_per_group of the cohort tests.
MIN_DONORS_BOOTSTRAP_DE = 8


def _validate_random_state(random_state: Any) -> None:
    """The seed keys Philox noise as a 32-bit word; anything else would be cast silently."""
    if (
        isinstance(random_state, bool)
        or not isinstance(random_state, (int, np.integer))
        or not 0 <= int(random_state) < 2**32
    ):
        raise ValueError("random_state must be an integer in [0, 2**32).")


def _refuse_untrained_targets(model: Any, target_indices: np.ndarray) -> None:
    """Raise when a requested target donor had no training cells, unless explicitly allowed."""
    n_train = getattr(model, "n_train_cells_per_sample_", None)
    if model.allow_untrained_samples or n_train is None:
        return
    untrained = np.asarray([str(v) for v in model.sample_order])[target_indices][
        np.asarray(n_train)[target_indices] == 0
    ]
    if untrained.size:
        raise ValueError(
            f"Target sample(s) {untrained.tolist()} had no training cells, so their counterfactual "
            "outputs are not backed by training data. Drop them from target_samples, or "
            "set model.allow_untrained_samples = True to compute them anyway."
        )


def _counter_normal_noise(
    *,
    seed: int,
    cell_names: np.ndarray,
    n_draws: int,
    n_latent: int,
) -> np.ndarray:
    """Generate Philox noise keyed by seed, cell ID, draw, and coordinate."""
    noise = np.empty((n_draws, cell_names.size, n_latent), dtype=np.float32)
    for cell_index, cell_name in enumerate(cell_names):
        cell_digest = hashlib.sha256(str(cell_name).encode("utf-8")).digest()
        cell_key = int.from_bytes(cell_digest[:8], byteorder="little", signed=False)
        for draw in range(n_draws):
            seed_sequence = np.random.SeedSequence(
                [
                    int(seed) & 0xFFFFFFFF,
                    cell_key & 0xFFFFFFFF,
                    (cell_key >> 32) & 0xFFFFFFFF,
                    int(draw),
                ]
            )
            generator = np.random.Generator(np.random.Philox(seed_sequence))
            noise[draw, cell_index] = generator.standard_normal(
                n_latent,
                dtype=np.float32,
            )
    return noise


def _resolve_cell_indices(adata: Any, indices: Any | None) -> np.ndarray:
    n_obs = int(adata.n_obs)
    if indices is None:
        if n_obs == 0:
            raise ValueError("indices selects no cells (adata has 0 observations).")
        return np.arange(n_obs, dtype=np.int64)
    arr = np.asarray(indices)
    if arr.dtype == bool:
        if arr.shape != (n_obs,):
            raise ValueError(f"Boolean indices must have shape ({n_obs},); got {arr.shape}.")
        idx = np.flatnonzero(arr).astype(np.int64)
        if idx.size == 0:
            raise ValueError("indices selects no cells; pass at least one observation.")
        return idx
    if arr.size == 0:
        raise ValueError("indices selects no cells; pass at least one observation.")
    if not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"indices must be boolean or integer array; got dtype={arr.dtype}.")
    idx = arr.astype(np.int64).reshape(-1)
    if int(idx.min()) < 0 or int(idx.max()) >= n_obs:
        raise ValueError(f"indices out of bounds for n_obs={n_obs}.")
    return idx


def _loader_rows(target: Any, cell_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Cells to hand the data loader, and how its rows map back to ``cell_idx``.

    scvi-tools sorts each minibatch of a backed AnnData and h5py refuses repeated rows, so on
    backed data every requested cell is loaded once, in ascending order. Returns
    ``(loader_idx, inverse, weights)``: ``loaded[inverse]`` is in request order and
    ``weights`` counts the requests of each loaded row. In memory the loader keeps request
    order, and ``inverse`` and ``weights`` are ``None``.
    """
    loader_idx, inverse = _loader_order(target, cell_idx)
    if inverse is None:
        return cell_idx, None, None
    return loader_idx, inverse, np.bincount(inverse, minlength=loader_idx.size)


def _in_loaded_rows(values: np.ndarray, inverse: np.ndarray | None, n_loaded: int) -> np.ndarray:
    """Lay out per-request ``values`` (equal for repeats of one cell) by loaded row."""
    if inverse is None:
        return values
    out = np.empty((n_loaded, *values.shape[1:]), dtype=values.dtype)
    out[inverse] = values
    return out


def _check_library_size(library_size: float) -> None:
    if not np.isfinite(library_size) or library_size <= 0:
        raise ValueError(f"library_size must be a finite positive number; got {library_size!r}.")


def _resolve_target_indices(model: HDProVI, target_samples: Sequence[Any] | None) -> tuple[np.ndarray, list[str]]:
    order = [str(s) for s in model.sample_order]
    if target_samples is None:
        return np.arange(len(order), dtype=np.int64), order
    if isinstance(target_samples, (str, bytes)):
        raise TypeError("target_samples must be a sequence of sample names, not a bare string.")
    name_to_idx = {s: i for i, s in enumerate(order)}
    resolved_names = [str(s) for s in target_samples]
    if not resolved_names:
        raise ValueError("target_samples must be non-empty.")
    if len(set(resolved_names)) != len(resolved_names):
        raise ValueError("target_samples contains duplicate sample names.")
    unknown = [s for s in resolved_names if s not in name_to_idx]
    if unknown:
        raise ValueError(f"Unknown target sample(s): {unknown}.")
    return np.asarray([name_to_idx[s] for s in resolved_names], dtype=np.int64), resolved_names


def _validate_batch_idx(model: HDProVI, transform_batch: int | str) -> int:
    """Batch code of ``transform_batch``: an integer is a code, anything else a category name."""
    n_batch = int(model.module.n_batch)
    if isinstance(transform_batch, (int, np.integer)) and not isinstance(transform_batch, bool):
        b = int(transform_batch)
        if b < 0 or b >= n_batch:
            raise ValueError(f"transform_batch={b} out of bounds for n_batch={n_batch}.")
        return b
    names = list(model.adata_manager.get_state_registry(REGISTRY_KEYS.BATCH_KEY).categorical_mapping)
    if transform_batch in names:
        return names.index(transform_batch)
    str_names = [str(n) for n in names]
    if str(transform_batch) in str_names:
        return str_names.index(str(transform_batch))
    raise ValueError(f"transform_batch={transform_batch!r} is not one of the batch categories {names}.")


def _resolve_batch_indices(model: HDProVI, transform_batch: int | str | None) -> tuple[list[int], int | str]:
    """Resolve ``transform_batch`` to ``(batch_codes, attr_label)``.

    ``None`` decodes across all registered batches and takes their geometric mean
    (``attr_label="all"``); an integer code or batch name decodes into that single batch.
    """
    n_batch = max(int(model.module.n_batch), 1)
    if transform_batch is None:
        return list(range(n_batch)), "all"
    b = _validate_batch_idx(model, transform_batch)
    return [b], int(b)


def _resolve_protein_batch_spec(
    model: HDProVI,
    batch_indices: Sequence[int],
    transform_batch: int | str | None,
) -> tuple[list[int], np.ndarray | None]:
    """Resolve protein decoding batches and an optional ``(n_prot_batches, P)`` per-protein mask.

    When ``transform_batch`` is specified explicitly, that batch is kept for both RNA and
    protein decoding with no per-protein masking. When ``transform_batch=None`` across
    multiple batches, builds a per-``(batch, protein)`` measured/stained mask using the
    persisted ``module._batch_protein_mask`` (preserving reference panel structure on
    Arches query models where ``model.adata_manager`` holds only query cells), dropping
    batches with zero measured biological proteins while averaging partially-measured
    proteins strictly over the batches where each protein was measured.
    """
    batches = [int(b) for b in batch_indices]
    if transform_batch is not None or len(batches) <= 1:
        return batches, None

    n_prots = int(model.module.n_input_proteins)
    bp_mask = np.ones((len(batches), n_prots), dtype=bool)
    bio_prot_idx, _ = _bio_protein_indices(model)
    is_query_model = bool(getattr(model, "_is_query_model", False))

    b_mask = getattr(model.module, "_batch_protein_mask", None)
    if b_mask is not None:
        b_mask_np = b_mask.detach().cpu().numpy().astype(bool)  # (P, B)
        for idx, b in enumerate(batches):
            if b < b_mask_np.shape[1]:
                bp_mask[idx] &= b_mask_np[:, b]
    else:
        pbm = getattr(model.module, "protein_batch_mask", None)
        if pbm is not None and getattr(model.module, "panel_key", None) == REGISTRY_KEYS.BATCH_KEY:
            for idx, b in enumerate(batches):
                entry = pbm.get(str(b), pbm.get(b))
                if entry is not None:
                    bp_mask[idx] &= np.asarray(entry, dtype=bool).reshape(-1)
        elif is_query_model:
            # Legacy query checkpoint lacking persisted _batch_protein_mask: infer from
            # reference sample_protein_mask + sample_modal_batch_ instead of query adata_manager.
            sp_mask = _sample_protein_mask_np(model)
            modal_b = getattr(model, "sample_modal_batch_", None)
            n_ref = int(getattr(model, "_n_ref_samples", 0) or 0)
            if sp_mask is not None and modal_b is not None and n_ref > 0 and len(modal_b) >= n_ref:
                modal_arr = np.asarray(modal_b[:n_ref], dtype=int)
                ref_sp = sp_mask[:n_ref]
                for idx, b in enumerate(batches):
                    in_ref_b = np.flatnonzero(modal_arr == b)
                    if in_ref_b.size > 0:
                        bp_mask[idx] &= ref_sp[in_ref_b].any(axis=0)

    # On non-query models, also incorporate stained-cell / unstained_mask and per-protein
    # sample/panel observations from training adata_manager (skip on query models so RNA-only
    # query cells mapped onto batch 0 never wipe out stained reference batch 0).
    if not is_query_model:
        mgr = getattr(model, "adata_manager", None)
        data_reg = getattr(mgr, "data_registry", None) if mgr is not None else None
        if mgr is not None and data_reg is not None and REGISTRY_KEYS.BATCH_KEY in data_reg:
            batch_codes = np.asarray(mgr.get_from_registry(REGISTRY_KEYS.BATCH_KEY)).reshape(-1).astype(int)
            unst = (
                np.asarray(mgr.get_from_registry("unstained_mask"), dtype=np.float32).reshape(-1) > 0.5
                if "unstained_mask" in data_reg
                else None
            )
            sp_mask = _sample_protein_mask_np(model)
            sample_codes = (
                np.asarray(mgr.get_from_registry(REGISTRY_KEYS.SAMPLE_KEY)).reshape(-1).astype(int)
                if (sp_mask is not None and REGISTRY_KEYS.SAMPLE_KEY in data_reg)
                else None
            )
            pbm = getattr(model.module, "protein_batch_mask", None)
            panel_key = getattr(model.module, "panel_key", None)
            panel_codes = (
                np.asarray(mgr.get_from_registry(panel_key)).reshape(-1).astype(int)
                if (pbm is not None and panel_key is not None and panel_key in data_reg)
                else None
            )
            pbm_flat = (
                {int(k): np.asarray(v, dtype=bool).reshape(-1) for k, v in pbm.items()} if pbm is not None else None
            )
            for idx, b in enumerate(batches):
                in_b = batch_codes == b
                if not in_b.any():
                    continue
                stained_in_b = (~unst[in_b]) if unst is not None else np.ones(int(in_b.sum()), dtype=bool)
                if not stained_in_b.any():
                    bp_mask[idx, :] = False
                    continue
                if sp_mask is not None and sample_codes is not None:
                    s_in_b = sample_codes[in_b][stained_in_b]
                    bp_mask[idx] &= sp_mask[s_in_b].any(axis=0)
                if pbm_flat is not None and panel_codes is not None:
                    p_in_b = panel_codes[in_b][stained_in_b]
                    panel_meas = np.zeros(n_prots, dtype=bool)
                    for pc in np.unique(p_in_b):
                        entry = pbm_flat.get(int(pc))
                        if entry is not None:
                            panel_meas |= entry
                    bp_mask[idx] &= panel_meas

    row_has_bio = bp_mask[:, bio_prot_idx].any(axis=1) if bio_prot_idx.size > 0 else bp_mask.any(axis=1)
    if not row_has_bio.any():
        return batches, None

    kept_idx = np.flatnonzero(row_has_bio)
    kept_batches = [batches[int(i)] for i in kept_idx]
    kept_mask = bp_mask[kept_idx].copy()
    # Any protein measured in zero kept batches falls back to all kept batches so denominators stay >= 1.
    no_batch_prot = ~kept_mask.any(axis=0)
    if no_batch_prot.any():
        kept_mask[:, no_batch_prot] = True
    if len(kept_batches) <= 1 or kept_mask.all():
        return kept_batches, None
    return kept_batches, kept_mask


def _validate_wt_decoder(model: HDProVI, wt_decoder: WholeTranscriptomeDecoder | None) -> None:
    """Check that an optional :class:`~hdprovi.WholeTranscriptomeDecoder` matches ``model``."""
    if wt_decoder is None:
        return
    for attr in ("module", "gene_names", "n_latent", "n_batch"):
        if not hasattr(wt_decoder, attr):
            raise TypeError(f"wt_decoder must be a WholeTranscriptomeDecoder instance; missing attribute {attr!r}.")
    if int(wt_decoder.n_latent) != int(model.module.n_latent):
        raise ValueError(
            f"wt_decoder.n_latent={wt_decoder.n_latent} does not match model.module.n_latent={model.module.n_latent}."
        )
    expected_batch = max(int(model.module.n_batch), 1)
    if int(wt_decoder.n_batch) != expected_batch:
        raise ValueError(
            f"wt_decoder.n_batch={wt_decoder.n_batch} does not match model.module.n_batch={expected_batch}."
        )


def _active_gene_names(model: HDProVI, wt_decoder: WholeTranscriptomeDecoder | None = None) -> list[str]:
    if wt_decoder is not None:
        return [str(g) for g in wt_decoder.gene_names]
    return _gene_names(model)


def _resolve_donor_groups(
    model: HDProVI,
    adata: Any,
    *,
    group1: str | Sequence[Any],
    group2: str | Sequence[Any],
    group_key: str | None = None,
) -> tuple[np.ndarray, list[str], np.ndarray, list[str]]:
    """Resolve ``group1`` and ``group2`` to registered sample index arrays and names."""
    order = [str(s) for s in model.sample_order]
    name_to_idx = {s: i for i, s in enumerate(order)}

    if group_key is not None:
        obs_df = model._get_obs_df(adata)
        _, info = validate_sample_metadata(obs_df, sample_key=model.sample_key, covariate_keys=[group_key])
        info_str = info.copy()
        info_str.index = info_str.index.astype(str)
        present_order = [s for s in order if s in info_str.index]
        g1_names = [s for s in present_order if str(info_str.loc[s, group_key]) == str(group1)]
        g2_names = [s for s in present_order if str(info_str.loc[s, group_key]) == str(group2)]
        if not g1_names:
            raise ValueError(f"No samples found for group1={group1!r} in {group_key!r}.")
        if not g2_names:
            raise ValueError(f"No samples found for group2={group2!r} in {group_key!r}.")
    else:
        if isinstance(group1, str) or isinstance(group2, str):
            raise ValueError("Pass group_key='<obs_col>' when specifying group1/group2 as group level strings.")
        g1_names = [str(s) for s in group1]
        g2_names = [str(s) for s in group2]
        if len(set(g1_names)) != len(g1_names):
            raise ValueError("group1 contains duplicate sample names.")
        if len(set(g2_names)) != len(g2_names):
            raise ValueError("group2 contains duplicate sample names.")

    unknown = [s for s in (*g1_names, *g2_names) if s not in name_to_idx]
    if unknown:
        raise ValueError(f"Unknown sample(s) in group1/group2: {unknown}.")
    overlap = sorted(set(g1_names) & set(g2_names))
    if overlap:
        raise ValueError(f"group1 and group2 must be disjoint; overlapping sample(s): {overlap}.")
    return (
        np.asarray([name_to_idx[s] for s in g1_names], dtype=np.int64),
        g1_names,
        np.asarray([name_to_idx[s] for s in g2_names], dtype=np.int64),
        g2_names,
    )


def _sample_to_donor_map(
    obs_df: pd.DataFrame,
    *,
    sample_key: str,
    donor_key: str,
    sample_names: Sequence[str],
) -> dict[str, str]:
    """Validate that each sample maps to exactly one donor in ``obs_df[donor_key]``."""
    if donor_key not in obs_df.columns:
        raise KeyError(f"donor_key={donor_key!r} is absent from obs.")
    _, info = validate_sample_metadata(
        obs_df,
        sample_key=sample_key,
        covariate_keys=[donor_key],
    )
    info_str = info.copy()
    info_str.index = info_str.index.astype(str)
    missing = [s for s in sample_names if s not in info_str.index]
    if missing:
        raise ValueError(f"Sample(s) {missing} have no rows in obs[{sample_key!r}] to resolve donor_key={donor_key!r}.")
    return {s: str(info_str.loc[s, donor_key]) for s in sample_names}


def _collapse_rows_by_donor(
    mat: np.ndarray,
    sample_names: Sequence[str],
    sample_to_donor: Mapping[str, str],
    donor_order: Sequence[str] | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Average sample rows belonging to the same biological donor (NaN-aware)."""
    donors_for_rows = [sample_to_donor[s] for s in sample_names]
    if donor_order is None:
        unique_donors = list(dict.fromkeys(donors_for_rows))
    else:
        unique_donors = list(donor_order)
    if len(unique_donors) == len(sample_names) and donors_for_rows == unique_donors:
        return mat, unique_donors
    out = np.full((len(unique_donors), mat.shape[1]), np.nan, dtype=np.float64)
    for d_i, donor in enumerate(unique_donors):
        row_idx = [r for r, d in enumerate(donors_for_rows) if d == donor]
        sub = mat[row_idx]
        has_fin = np.isfinite(sub).any(axis=0)
        if has_fin.any():
            with np.errstate(invalid="ignore"):
                out[d_i, has_fin] = np.nanmean(sub[:, has_fin], axis=0)
    return out, unique_donors


def _collapse_two_groups_by_donor(
    g1_mat: np.ndarray,
    g2_mat: np.ndarray,
    g1_names: Sequence[str],
    g2_names: Sequence[str],
    obs_df: pd.DataFrame,
    *,
    sample_key: str,
    donor_key: str | None,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str], bool]:
    """Collapse multi-capture samples to donor level within each group and detect paired donors.

    Returns ``(g1_collapsed, g2_collapsed, g1_units, g2_units, is_paired)``.
    When every biological donor appears in both ``group1`` and ``group2`` (e.g., longitudinal
    or ex-vivo paired perturbation designs), rows are aligned in matching donor order and
    ``is_paired=True``. Mixed partially-paired designs (some shared donors alongside unpaired
    donors) raise ``ValueError``, matching :func:`~hdprovi.check_design`.
    """
    if donor_key is None:
        return g1_mat, g2_mat, list(g1_names), list(g2_names), False
    s2d = _sample_to_donor_map(
        obs_df,
        sample_key=sample_key,
        donor_key=donor_key,
        sample_names=[*g1_names, *g2_names],
    )
    g1_donors_unique = list(dict.fromkeys(s2d[s] for s in g1_names))
    g2_donors_unique = list(dict.fromkeys(s2d[s] for s in g2_names))
    shared = set(g1_donors_unique) & set(g2_donors_unique)
    if shared and set(g1_donors_unique) != set(g2_donors_unique):
        unpaired = sorted(set(g1_donors_unique) ^ set(g2_donors_unique))
        raise ValueError(
            f"Mixed partially-paired design for donor_key={donor_key!r}: {len(shared)} donor(s) "
            f"({sorted(shared)}) appear in both group1 and group2 alongside {len(unpaired)} "
            f"unpaired donor(s) ({unpaired}). Subset to a pure paired cohort (shared donors only) "
            "or a pure between-donor cohort (disjoint donors), matching check_design()."
        )
    if shared:
        aligned_order = g1_donors_unique
        c1, u1 = _collapse_rows_by_donor(g1_mat, g1_names, s2d, donor_order=aligned_order)
        c2, u2 = _collapse_rows_by_donor(g2_mat, g2_names, s2d, donor_order=aligned_order)
        return c1, c2, u1, u2, True
    c1, u1 = _collapse_rows_by_donor(g1_mat, g1_names, s2d, donor_order=g1_donors_unique)
    c2, u2 = _collapse_rows_by_donor(g2_mat, g2_names, s2d, donor_order=g2_donors_unique)
    return c1, c2, u1, u2, False


def _collapse_design_by_donor(
    info: pd.DataFrame,
    selected_samples: Sequence[str],
    cov_list: Sequence[str],
    obs_df: pd.DataFrame,
    *,
    sample_key: str,
    donor_key: str | None,
) -> tuple[pd.DataFrame, list[str], np.ndarray]:
    """Collapse technical replicate captures sharing ``(donor, covariate_profile)`` into unit rows.

    Returns ``(unit_info, unit_names, sample_to_unit_weights)`` where ``sample_to_unit_weights``
    has shape ``(n_units, n_selected_samples)`` with row sums equal to 1.0 (equal average over
    replicates of each unit). Preserves longitudinal designs where a donor changes covariates
    across timepoints while collapsing multi-batch captures with identical covariates.
    """
    n_s = len(selected_samples)
    if donor_key is None:
        return info, list(selected_samples), np.eye(n_s, dtype=np.float64)
    s2d = _sample_to_donor_map(
        obs_df,
        sample_key=sample_key,
        donor_key=donor_key,
        sample_names=selected_samples,
    )
    info_str = info.copy()
    info_str.index = info_str.index.astype(str)
    # Build grouping key (donor, covariate values) so technical replicates collapse while
    # repeated-measures visits of the same donor with different covariate states stay distinct.
    group_keys: list[tuple[Any, ...]] = []
    for s in selected_samples:
        cov_vals = tuple(
            float(info_str.loc[s, c])
            if (pd.api.types.is_numeric_dtype(info_str[c]) and not pd.api.types.is_bool_dtype(info_str[c]))
            else str(info_str.loc[s, c])
            for c in cov_list
        )
        group_keys.append((s2d[s], *cov_vals))
    unique_keys = list(dict.fromkeys(group_keys))
    if len(unique_keys) == n_s:
        return info, list(selected_samples), np.eye(n_s, dtype=np.float64)

    n_u = len(unique_keys)
    key_to_u = {k: i for i, k in enumerate(unique_keys)}
    weights = np.zeros((n_u, n_s), dtype=np.float64)
    rep_rows: list[pd.Series] = []
    unit_names: list[str] = []
    seen_u: set[int] = set()
    for s_i, (s, gk) in enumerate(zip(selected_samples, group_keys, strict=True)):
        u_i = key_to_u[gk]
        weights[u_i, s_i] = 1.0
        if u_i not in seen_u:
            seen_u.add(u_i)
            rep_rows.append(info_str.loc[s])
            donor_id = gk[0]
            unit_names.append(donor_id if sum(1 for k in unique_keys if k[0] == donor_id) == 1 else f"{donor_id}__{s}")
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1.0)
    unit_info = pd.DataFrame(rep_rows, index=pd.Index(unit_names, name=donor_key))
    return unit_info, unit_names, weights


def _bio_protein_indices(model: HDProVI) -> tuple[np.ndarray, list[str]]:
    names = [str(n) for n in model.adata_manager.get_state_registry(REGISTRY_KEYS.PROTEIN_EXP_KEY).column_names]
    isotypes = set(getattr(model, "isotype_names", None) or [])
    keep_idx = [i for i, n in enumerate(names) if n not in isotypes]
    return np.asarray(keep_idx, dtype=np.int64), [names[i] for i in keep_idx]


def _gene_names(model: HDProVI) -> list[str]:
    x_reg = model.adata_manager.get_state_registry(REGISTRY_KEYS.X_KEY)
    return [str(g) for g in x_reg.column_names]


def _project_z_base(model: HDProVI, u: torch.Tensor) -> torch.Tensor:
    fc = getattr(model.module.qz, "fc", None)
    return u if fc is None else fc(u)


def _sample_protein_mask_np(model: HDProVI) -> np.ndarray | None:
    sp = getattr(model.module, "sample_protein_mask", None)
    if sp is None:
        return None
    return sp.detach().cpu().numpy().astype(bool)


def _decode_wt_flat(
    wt_decoder: WholeTranscriptomeDecoder,
    z_flat: torch.Tensor,
    *,
    library_size: float,
    batch_indices: Sequence[int],
) -> torch.Tensor:
    """Decode whole-transcriptome RNA rates from flat ``z_flat`` across ``batch_indices``."""
    wt_dev = wt_decoder.device
    with _eval_mode(wt_decoder.module):
        z_wt = z_flat.to(wt_dev)
        flat_n = int(z_wt.shape[0])
        if len(batch_indices) == 1:
            b_t = torch.full((flat_n,), int(batch_indices[0]), dtype=torch.long, device=wt_dev)
            scale, _ = wt_decoder.module(z_wt, b_t)
            return (float(library_size) * scale).to(z_flat.device)
        log_sum = torch.zeros((flat_n, wt_decoder.n_genes), dtype=z_wt.dtype, device=wt_dev)
        for b in batch_indices:
            b_t = torch.full((flat_n,), int(b), dtype=torch.long, device=wt_dev)
            scale, _ = wt_decoder.module(z_wt, b_t)
            log_sum = log_sum + torch.log(scale.clamp_min(1e-12))
        scale_ref = torch.exp(log_sum / float(len(batch_indices)))
        scale_ref = scale_ref / scale_ref.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        return (float(library_size) * scale_ref).to(z_flat.device)


def _decode_z_cf_chunked(
    model: HDProVI,
    z_cf: torch.Tensor,
    *,
    library_size: float,
    batch_indices: Sequence[int],
    protein_batch_indices: Sequence[int] | None = None,
    protein_batch_mask: np.ndarray | None = None,
    cont_covs: torch.Tensor | None,
    cat_covs: torch.Tensor | None,
    target_chunk_size: int = 32,
    mask_isotypes: bool = True,
    wt_decoder: WholeTranscriptomeDecoder | None = None,
) -> dict[str, torch.Tensor]:
    """Chunked counterfactual decode supporting single-batch, per-protein masked batch average, and ``wt_decoder``.

    Chunk outputs are moved to CPU before concatenation to bound GPU VRAM usage.
    """
    _check_library_size(library_size)
    device = z_cf.device
    is_3d = z_cf.ndim == 4  # (D, B, T, z_dim) vs (B, T, z_dim)
    if is_3d:
        n_draws, bsz, n_targets, z_dim = z_cf.shape
    else:
        n_draws = 1
        bsz, n_targets, z_dim = z_cf.shape

    rna_batches = [int(b) for b in batch_indices]
    prot_batches = list(rna_batches) if protein_batch_indices is None else [int(b) for b in protein_batch_indices]
    if not rna_batches:
        raise ValueError("batch_indices must be non-empty.")
    if not prot_batches:
        prot_batches = list(rna_batches)
    n_rna_b = len(rna_batches)
    n_prot_b = len(prot_batches)
    rna_set = set(rna_batches)
    prot_pos = {b: i for i, b in enumerate(prot_batches)}
    same_single_batch = n_rna_b == 1 and n_prot_b == 1 and rna_batches[0] == prot_batches[0]
    decode_batches = (
        list(prot_batches) if wt_decoder is not None else list(dict.fromkeys([*rna_batches, *prot_batches]))
    )
    prot_mask_t: torch.Tensor | None = None
    prot_denom: torch.Tensor | None = None
    if protein_batch_mask is not None and n_prot_b > 1:
        pm_arr = np.asarray(protein_batch_mask, dtype=bool)
        if pm_arr.shape[0] != n_prot_b:
            raise ValueError(
                f"protein_batch_mask first dimension {pm_arr.shape[0]} does not match len(protein_batch_indices)={n_prot_b}."
            )
        if not pm_arr.all():
            prot_mask_t = torch.as_tensor(pm_arr, dtype=torch.bool, device=device)  # (n_prot_b, P)
            prot_denom = prot_mask_t.sum(dim=0, dtype=z_cf.dtype).clamp_min(1.0).unsqueeze(0)  # (1, P)

    step = max(1, int(target_chunk_size))
    rna_parts: list[torch.Tensor] = []
    prot_parts: list[torch.Tensor] = []
    fg_parts: list[torch.Tensor] = []

    for start in range(0, n_targets, step):
        end = min(start + step, n_targets)
        k = end - start
        if is_3d:
            z_chunk = z_cf[:, :, start:end, :]
            flat_n = n_draws * bsz * k
            cont_flat = (
                cont_covs.view(1, bsz, 1, -1).expand(n_draws, bsz, k, -1).reshape(flat_n, -1)
                if cont_covs is not None
                else None
            )
            cat_flat = (
                cat_covs.view(1, bsz, 1, -1).expand(n_draws, bsz, k, -1).reshape(flat_n, -1)
                if cat_covs is not None
                else None
            )
        else:
            z_chunk = z_cf[:, start:end, :]
            flat_n = bsz * k
            cont_flat = cont_covs.unsqueeze(1).expand(bsz, k, -1).reshape(flat_n, -1) if cont_covs is not None else None
            cat_flat = cat_covs.unsqueeze(1).expand(bsz, k, -1).reshape(flat_n, -1) if cat_covs is not None else None

        z_flat = z_chunk.reshape(flat_n, z_dim)
        lib_flat = torch.full((flat_n, 1), float(library_size), dtype=z_flat.dtype, device=device)
        if same_single_batch:
            batch_flat = torch.full((flat_n, 1), rna_batches[0], dtype=torch.long, device=device)
            dec = model.module.decode_counterfactual(
                z_flat,
                lib_flat,
                batch_flat,
                cont_covs=cont_flat,
                cat_covs=cat_flat,
                mask_isotypes=mask_isotypes,
            )
            rna_val = (
                _decode_wt_flat(wt_decoder, z_flat, library_size=library_size, batch_indices=rna_batches)
                if wt_decoder is not None
                else dec["rna_rate"]
            )
            prot_val = dec["protein_native"]
            fg_val = dec["protein_foreground_probability"]
        else:
            rna_single: torch.Tensor | None = None
            rna_log_acc: torch.Tensor | None = None
            prot_single: torch.Tensor | None = None
            fg_single: torch.Tensor | None = None
            prot_log_acc: torch.Tensor | None = None
            prot_all_zero: torch.Tensor | None = None
            fg_acc: torch.Tensor | None = None
            for b in decode_batches:
                batch_flat = torch.full((flat_n, 1), int(b), dtype=torch.long, device=device)
                dec_b = model.module.decode_counterfactual(
                    z_flat,
                    lib_flat,
                    batch_flat,
                    cont_covs=cont_flat,
                    cat_covs=cat_flat,
                    mask_isotypes=mask_isotypes,
                )
                if wt_decoder is None and b in rna_set:
                    if n_rna_b == 1:
                        rna_single = dec_b["rna_rate"]
                    else:
                        scale_b = dec_b["rna_rate"] / float(library_size)
                        lr = torch.log(scale_b.clamp_min(1e-12))
                        rna_log_acc = lr if rna_log_acc is None else (rna_log_acc + lr)
                if b in prot_pos:
                    pn = dec_b["protein_native"]
                    fg_b = dec_b["protein_foreground_probability"]
                    if n_prot_b == 1:
                        prot_single = pn
                        fg_single = fg_b
                    else:
                        is_zero = pn == 0.0
                        # Preserve NaN on isotypes while preventing log(0) on exact-zero entries.
                        pn_safe = torch.where(torch.isnan(pn), pn, pn.clamp_min(1e-12))
                        lp = torch.log(pn_safe)
                        if prot_mask_t is not None:
                            m_b = prot_mask_t[prot_pos[b]].unsqueeze(0)  # (1, P)
                            lp = torch.where(m_b, lp, torch.zeros_like(lp))
                            fg_term = torch.where(m_b, fg_b, torch.zeros_like(fg_b))
                            is_zero_term = torch.where(m_b, is_zero, torch.ones_like(is_zero))
                        else:
                            fg_term = fg_b
                            is_zero_term = is_zero
                        prot_all_zero = is_zero_term if prot_all_zero is None else (prot_all_zero & is_zero_term)
                        prot_log_acc = lp if prot_log_acc is None else (prot_log_acc + lp)
                        fg_acc = fg_term if fg_acc is None else (fg_acc + fg_term)
            if wt_decoder is not None:
                rna_val = _decode_wt_flat(wt_decoder, z_flat, library_size=library_size, batch_indices=rna_batches)
            elif n_rna_b == 1:
                if rna_single is None:
                    raise RuntimeError("Internal error: single-batch RNA counterfactual rate was not populated.")
                rna_val = rna_single
            else:
                if rna_log_acc is None:
                    raise RuntimeError("Internal error: multi-batch RNA log-rate accumulator was not populated.")
                scale_ref = torch.exp(rna_log_acc / float(n_rna_b))
                scale_ref = scale_ref / scale_ref.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                rna_val = float(library_size) * scale_ref
            if n_prot_b == 1:
                if prot_single is None or fg_single is None:
                    raise RuntimeError("Internal error: single-batch protein counterfactual output was not populated.")
                prot_val = prot_single
                fg_val = fg_single
            else:
                if prot_log_acc is None or prot_all_zero is None or fg_acc is None:
                    raise RuntimeError("Internal error: multi-batch protein accumulators were not populated.")
                denom: torch.Tensor | float = (
                    prot_denom.to(dtype=prot_log_acc.dtype) if prot_denom is not None else float(n_prot_b)
                )
                prot_geom = torch.exp(prot_log_acc / denom)
                prot_val = torch.where(prot_all_zero, torch.zeros_like(prot_geom), prot_geom)
                fg_val = fg_acc / denom

        shape_prefix = (n_draws, bsz, k) if is_3d else (bsz, k)
        rna_parts.append(rna_val.reshape(*shape_prefix, -1).detach().cpu())
        prot_parts.append(prot_val.reshape(*shape_prefix, -1).detach().cpu())
        fg_parts.append(fg_val.reshape(*shape_prefix, -1).detach().cpu())

    cat_dim = 2 if is_3d else 1
    return {
        "rna_rate": torch.cat(rna_parts, dim=cat_dim),
        "protein_native": torch.cat(prot_parts, dim=cat_dim),
        "protein_foreground_probability": torch.cat(fg_parts, dim=cat_dim),
    }


@torch.inference_mode()
def sample_counterfactual_expression(
    model: HDProVI,
    adata: AnnData | Any | None = None,
    *,
    indices: Any | None = None,
    target_samples: Sequence[Any] | None = None,
    n_draws: int = 10,
    library_size: float = 1e4,
    transform_batch: int | str | None = None,
    admissibility: xr.DataArray | None = None,
    wt_decoder: WholeTranscriptomeDecoder | None = None,
    batch_size: int = 256,
    target_chunk_size: int = 32,
    max_gb: float | None = 2.0,
    random_state: int = 0,
    impute_unmeasured: bool = False,
) -> xr.Dataset:
    """Draw MC ambient-clean counterfactual RNA and native protein predictions.

    Enforces a ``max_gb`` memory guard (default 2.0 GiB; ``None`` disables the check) before
    allocation, masks unmeasured ``(target_sample, protein)`` entries to ``NaN`` unless
    ``impute_unmeasured=True``, and masks out-of-support ``(cell, target_sample)`` pairs to
    ``NaN`` when ``admissibility`` is supplied. When ``transform_batch=None`` (default),
    predictions use the geometric mean across all registered batches for RNA and per-protein
    measured/stained batches for protein; when ``wt_decoder`` is supplied, RNA rates cover the
    full expressed transcriptome of the whole-transcriptome decoder.

    The draws for one ``random_state`` are keyed per cell ID and draw via Philox, so each
    cell's draws are invariant to ``batch_size``, cell ordering, and subsetting.
    ``random_state`` is stored in the attrs.
    """
    model._check_if_trained(warn=False)
    if n_draws < 1:
        raise ValueError("n_draws must be >= 1.")
    _validate_random_state(random_state)
    _check_library_size(library_size)
    _validate_wt_decoder(model, wt_decoder)
    batch_indices, batch_attr = _resolve_batch_indices(model, transform_batch)
    prot_batch_indices, prot_batch_mask = _resolve_protein_batch_spec(model, batch_indices, transform_batch)

    target = model._validate_anndata(adata)
    cell_idx = _resolve_cell_indices(target, indices)
    target_idx, target_names = _resolve_target_indices(model, target_samples)
    _refuse_untrained_targets(model, target_idx)
    gene_names = _active_gene_names(model, wt_decoder)
    prot_names = [str(n) for n in model.adata_manager.get_state_registry(REGISTRY_KEYS.PROTEIN_EXP_KEY).column_names]

    n_cells = int(cell_idx.size)
    n_targets = int(target_idx.size)
    n_genes = len(gene_names)
    n_prots = len(prot_names)

    if max_gb is not None:
        if not np.isfinite(max_gb) or float(max_gb) <= 0.0:
            raise ValueError(f"max_gb must be None or a finite positive number; got {max_gb!r}.")
        est_bytes = n_draws * n_cells * n_targets * (n_genes + 2 * n_prots) * 4
        limit_bytes = int(float(max_gb) * (1024**3))
        if est_bytes > limit_bytes:
            raise MemoryError(
                f"sample_counterfactual_expression would allocate ~{est_bytes / (1024**3):.2f} GiB "
                f"(limit max_gb={float(max_gb):.2f} GiB). Reduce indices, target_samples, or n_draws."
            )

    cell_names = [str(target.obs_names[i]) for i in cell_idx]
    admissible_targets: np.ndarray | None = None
    if admissibility is not None:
        admissible_targets = model._admissibility_rows(admissibility, cell_names)[:, target_idx]

    loader_idx, inverse, _ = _loader_rows(target, cell_idx)
    n_loaded = int(loader_idx.size)
    admissible_loaded = (
        _in_loaded_rows(admissible_targets, inverse, n_loaded) if admissible_targets is not None else None
    )

    rna_out = np.empty((n_draws, n_loaded, n_targets, n_genes), dtype=np.float32)
    prot_out = np.empty((n_draws, n_loaded, n_targets, n_prots), dtype=np.float32)
    fg_out = np.empty((n_draws, n_loaded, n_targets, n_prots), dtype=np.float32)

    sp_mask = _sample_protein_mask_np(model)
    target_mask_2d = sp_mask[target_idx] if (sp_mask is not None and not impute_unmeasured) else None

    device = model.device
    targets_t = torch.as_tensor(target_idx, dtype=torch.long, device=device)
    loader = model._make_data_loader(adata=target, indices=loader_idx, batch_size=batch_size, shuffle=False)
    obs_names_is_unique = bool(target.obs_names.is_unique)
    loaded_keys = (
        np.asarray([str(target.obs_names[i]) for i in loader_idx], dtype=object)
        if obs_names_is_unique
        else np.asarray([f"{target.obs_names[i]}\0{int(i)}" for i in loader_idx], dtype=object)
    )
    cursor = 0
    with _eval_mode(model.module):
        for tensors in loader:
            tensors = _move_tensors_to_device(tensors, device)
            inf_out = model.module.inference(**model.module._get_inference_input(tensors))
            qu = inf_out["qu"]
            bsz = int(qu.loc.shape[0])
            eps_np = _counter_normal_noise(
                seed=int(random_state),
                cell_names=loaded_keys[cursor : cursor + bsz],
                n_draws=n_draws,
                n_latent=int(qu.loc.shape[-1]),
            )
            eps_noise = torch.as_tensor(eps_np, dtype=qu.loc.dtype, device=device)
            u_draws = qu.loc.unsqueeze(0) + qu.scale.unsqueeze(0) * eps_noise  # (D, B, u_dim)
            z_cf = model.module.compute_counterfactual_z(u_draws, targets_t, deterministic=True)  # (D, B, T, z_dim)

            dec = _decode_z_cf_chunked(
                model,
                z_cf,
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
            if target_mask_2d is not None:
                unmeas = ~target_mask_2d  # (T, P)
                prot_b[:, :, unmeas] = np.nan
                fg_b[:, :, unmeas] = np.nan
            if admissible_loaded is not None:
                bad_sup = ~admissible_loaded[cursor : cursor + bsz]  # (B, T)
                if bad_sup.any():
                    rna_b[:, bad_sup, :] = np.nan
                    prot_b[:, bad_sup, :] = np.nan
                    fg_b[:, bad_sup, :] = np.nan

            rna_out[:, cursor : cursor + bsz] = rna_b
            prot_out[:, cursor : cursor + bsz] = prot_b
            fg_out[:, cursor : cursor + bsz] = fg_b
            cursor += bsz
    if inverse is not None:
        rna_out, prot_out, fg_out = rna_out[:, inverse], prot_out[:, inverse], fg_out[:, inverse]

    data_vars: dict[str, Any] = {
        "rna_rate": (("draw", "cell_name", "target_sample", "gene"), rna_out),
        "protein_native": (("draw", "cell_name", "target_sample", "protein"), prot_out),
        "protein_foreground_probability": (("draw", "cell_name", "target_sample", "protein"), fg_out),
    }
    attrs: dict[str, Any] = {
        "protein_noise_model": getattr(model.module, "protein_noise_model", "totalvi"),
        "library_size": float(library_size),
        "transform_batch": batch_attr,
        "ambient_clean": True,
        "impute_unmeasured": bool(impute_unmeasured),
        "whole_transcriptome": wt_decoder is not None,
        "random_state": int(random_state),
    }
    if admissible_targets is not None:
        data_vars["in_support"] = (("cell_name", "target_sample"), admissible_targets.astype(bool))
        attrs["support_fraction"] = float(admissible_targets.mean())

    return xr.Dataset(
        data_vars,
        coords={
            "draw": np.arange(n_draws),
            "cell_name": cell_names,
            "target_sample": target_names,
            "gene": gene_names,
            "protein": prot_names,
        },
        attrs=attrs,
    )


def _masked_pairwise_distances(feat: np.ndarray, sample_feat_mask: np.ndarray, p: float) -> np.ndarray:
    """Compute (B, S, S) pairwise Lp distances using only jointly measured features for each (s, t) pair.

    Scales partial-overlap distances to the full-panel scale (``sqrt(P_total / P_ij)`` for L2,
    ``P_total / P_ij`` for L1) so pairs sharing fewer proteins are not artificially shrunk.
    """
    bsz, n_s, n_total = feat.shape
    out = np.full((bsz, n_s, n_s), np.nan, dtype=np.float32)
    for i in range(n_s):
        if sample_feat_mask[i].any():
            out[:, i, i] = 0.0
        for j in range(i + 1, n_s):
            joint = sample_feat_mask[i] & sample_feat_mask[j]
            n_joint = int(joint.sum())
            if n_joint == 0:
                continue
            diff = feat[:, i, joint] - feat[:, j, joint]
            if p == 2.0:
                d = np.sqrt(np.sum(diff * diff, axis=-1)) * np.sqrt(float(n_total) / float(n_joint))
            else:
                d = np.sum(np.abs(diff), axis=-1) * (float(n_total) / float(n_joint))
            out[:, i, j] = d
            out[:, j, i] = d
    return out


@torch.inference_mode()
def local_sample_distances_in_feature_space(
    model: HDProVI,
    adata: AnnData | Any | None = None,
    *,
    space: Literal["rna", "protein_native"] = "protein_native",
    indices: Any | None = None,
    target_samples: Sequence[Any] | None = None,
    batch_size: int = 256,
    give_mean: bool = True,
    norm: Literal["l2", "l1"] = "l2",
    cell_type_key: str | list[str] | None = None,
    keep_cell: bool = True,
    admissibility: Any | None = None,
    max_gb: float | None = 4.0,
    library_size: float = 1e4,
    transform_batch: int | str | None = None,
    wt_decoder: WholeTranscriptomeDecoder | None = None,
    target_chunk_size: int = 32,
    impute_unmeasured: bool = False,
) -> xr.DataArray | xr.Dataset:
    """Streaming per-cell pairwise sample distance matrices in counterfactual RNA or native-protein space."""
    if space not in {"rna", "protein_native"}:
        raise ValueError(f"space must be 'rna' or 'protein_native'; got {space!r}.")
    if norm not in {"l2", "l1"}:
        raise ValueError(f"Unsupported norm {norm!r}; choose 'l2' or 'l1'.")
    _validate_wt_decoder(model, wt_decoder)
    batch_indices, _ = _resolve_batch_indices(model, transform_batch)
    prot_batch_indices, prot_batch_mask = _resolve_protein_batch_spec(model, batch_indices, transform_batch)

    target = model._validate_anndata(adata)
    cell_idx = _resolve_cell_indices(target, indices)
    n_cells = int(cell_idx.size)
    target_idx, sample_names = _resolve_target_indices(model, target_samples)
    _refuse_untrained_targets(model, target_idx)
    n_samples = len(sample_names)
    group_keys = [cell_type_key] if isinstance(cell_type_key, str) else list(cell_type_key or [])
    if not keep_cell and not group_keys:
        raise ValueError("keep_cell=False needs cell_type_key; there would be no output.")

    obs_df = model._get_obs_df(target)
    for key in group_keys:
        if key not in obs_df.columns:
            raise KeyError(f"cell_type_key column {key!r} is not in obs.")
        if obs_df[key].iloc[cell_idx].isna().any():
            raise ValueError(f"cell_type_key column {key!r} contains missing labels.")

    if keep_cell and max_gb is not None:
        est_bytes = n_cells * n_samples * n_samples * 4
        if est_bytes > max_gb * (1024**3):
            raise MemoryError(f"Per-cell distance array would need {est_bytes / (1024**3):.2f} GiB > max_gb={max_gb}.")

    cell_names = [str(target.obs_names[i]) for i in cell_idx]
    admissible: np.ndarray | None = None
    if admissibility is not None:
        admissible = model._admissibility_rows(admissibility, cell_names)[:, target_idx]

    p = 2.0 if norm == "l2" else 1.0
    bio_prot_idx, _ = _bio_protein_indices(model)
    bio_prot_cpu = torch.as_tensor(bio_prot_idx, dtype=torch.long)
    targets_t = torch.as_tensor(target_idx, dtype=torch.long, device=model.device)

    sp_mask = _sample_protein_mask_np(model)
    bio_sp_mask = (
        sp_mask[np.ix_(target_idx, bio_prot_idx)]
        if (
            space == "protein_native"
            and sp_mask is not None
            and not impute_unmeasured
            and not sp_mask[np.ix_(target_idx, bio_prot_idx)].all()
        )
        else None
    )

    loader_idx, inverse, weights = _loader_rows(target, cell_idx)
    n_loaded = int(loader_idx.size)
    if admissible is not None:
        admissible = _in_loaded_rows(admissible, inverse, n_loaded)
    per_cell = np.empty((n_loaded, n_samples, n_samples), dtype=np.float32) if keep_cell else None
    group_sums: dict[str, dict[str, np.ndarray]] = {}
    group_counts: dict[str, dict[str, np.ndarray]] = {}
    group_vals_by_key: dict[str, np.ndarray] = {}
    for key in group_keys:
        vals = obs_df[key].iloc[cell_idx].astype(str).to_numpy()
        group_vals_by_key[key] = _in_loaded_rows(vals, inverse, n_loaded)
        levels = sorted(set(vals.tolist()))
        group_sums[key] = {lv: np.zeros((n_samples, n_samples), dtype=np.float64) for lv in levels}
        group_counts[key] = {lv: np.zeros((n_samples, n_samples), dtype=np.int64) for lv in levels}

    loader = model._make_data_loader(adata=target, indices=loader_idx, batch_size=batch_size, shuffle=False)
    cursor = 0
    with _eval_mode(model.module):
        for tensors in loader:
            tensors = _move_tensors_to_device(tensors, model.device)
            inf_out = model.module.inference(**model.module._get_inference_input(tensors))
            u = inf_out["qu"].loc if give_mean else inf_out["u"]
            bsz = int(u.shape[0])
            z_cf = model.module.compute_counterfactual_z(u, targets_t, deterministic=give_mean)  # (B, S, z_dim)
            dec = _decode_z_cf_chunked(
                model,
                z_cf,
                library_size=library_size,
                batch_indices=batch_indices,
                protein_batch_indices=prot_batch_indices,
                protein_batch_mask=prot_batch_mask,
                cont_covs=tensors.get(REGISTRY_KEYS.CONT_COVS_KEY),
                cat_covs=tensors.get(REGISTRY_KEYS.CAT_COVS_KEY),
                target_chunk_size=target_chunk_size,
                mask_isotypes=True,
                wt_decoder=wt_decoder if space == "rna" else None,
            )

            if space == "rna":
                feat = torch.log1p(dec["rna_rate"].clamp_min(0.0))  # (B, S, G)
                d_batch = (
                    torch.cdist(feat, feat, p=p, compute_mode="donot_use_mm_for_euclid_dist").cpu().numpy()
                )  # (B, S, S)
            else:
                prot = dec["protein_native"].index_select(-1, bio_prot_cpu)
                feat = torch.log1p(prot.clamp_min(0.0))
                if bio_sp_mask is not None:
                    d_batch = _masked_pairwise_distances(feat.cpu().numpy(), bio_sp_mask, p)
                else:
                    d_batch = torch.cdist(feat, feat, p=p, compute_mode="donot_use_mm_for_euclid_dist").cpu().numpy()

            if admissible is not None:
                a_batch = admissible[cursor : cursor + bsz]
                pair_ok = a_batch[:, :, None] & a_batch[:, None, :]
                d_batch = np.where(pair_ok, d_batch, np.nan).astype(np.float32)

            if per_cell is not None:
                per_cell[cursor : cursor + bsz] = d_batch
            for key in group_keys:
                g_slice = group_vals_by_key[key][cursor : cursor + bsz]
                for lv in np.unique(g_slice):
                    m = g_slice == lv
                    sub = d_batch[m]
                    finite = np.isfinite(sub)
                    if weights is None:
                        group_sums[key][str(lv)] += np.where(finite, sub, 0.0).sum(axis=0, dtype=np.float64)
                        group_counts[key][str(lv)] += finite.sum(axis=0, dtype=np.int64)
                    else:
                        w = weights[cursor : cursor + bsz][m][:, None, None]
                        group_sums[key][str(lv)] += (np.where(finite, sub, 0.0) * w).sum(axis=0, dtype=np.float64)
                        group_counts[key][str(lv)] += (finite * w).sum(axis=0, dtype=np.int64)
            cursor += bsz
    if per_cell is not None and inverse is not None:
        per_cell = per_cell[inverse]

    if not group_keys:
        if per_cell is None:
            raise RuntimeError("Internal error: per_cell distance buffer was not allocated.")
        return xr.Dataset(
            {"cell": (("cell_name", "sample_x", "sample_y"), per_cell)},
            coords={"cell_name": cell_names, "sample_x": sample_names, "sample_y": sample_names},
            attrs={"space": space, "norm": norm},
        )

    data_vars: dict[str, Any] = {}
    coords: dict[str, Any] = {"sample_x": sample_names, "sample_y": sample_names}
    if per_cell is not None:
        data_vars["cell"] = (("cell_name", "sample_x", "sample_y"), per_cell)
        coords["cell_name"] = cell_names
    for key in group_keys:
        levels = sorted(group_sums[key].keys())
        means_list: list[np.ndarray] = []
        counts_list: list[np.ndarray] = []
        for lv in levels:
            cnt = group_counts[key][lv]
            with np.errstate(divide="ignore", invalid="ignore"):
                mean_mat = np.where(cnt > 0, group_sums[key][lv] / np.maximum(cnt, 1), np.nan)
            means_list.append(mean_mat)
            counts_list.append(cnt)
        data_vars[f"{key}_distances"] = ((key, "sample_x", "sample_y"), np.stack(means_list, axis=0).astype(np.float32))
        if admissible is not None or bio_sp_mask is not None:
            data_vars[f"{key}_n_cells"] = ((key, "sample_x", "sample_y"), np.stack(counts_list, axis=0))
        coords[key] = levels
    return xr.Dataset(data_vars, coords=coords, attrs={"space": space, "norm": norm})


@torch.inference_mode()
def _stream_counterfactual_sample_means(
    model: HDProVI,
    adata: Any,
    *,
    cell_idx: np.ndarray,
    target_idx: np.ndarray,
    batch_size: int = 256,
    library_size: float = 1e4,
    batch_indices: Sequence[int] = (0,),
    protein_batch_indices: Sequence[int] | None = None,
    protein_batch_mask: np.ndarray | None = None,
    target_chunk_size: int = 32,
    group_labels: np.ndarray | None = None,
    admissible_targets: np.ndarray | None = None,
    wt_decoder: WholeTranscriptomeDecoder | None = None,
    impute_unmeasured: bool = False,
    return_fg_prob: bool = False,
) -> (
    tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, int], dict[str, np.ndarray]]
    | tuple[
        dict[str, np.ndarray],
        dict[str, np.ndarray],
        dict[str, np.ndarray],
        dict[str, int],
        dict[str, np.ndarray],
    ]
):
    """Stream mean counterfactual RNA rates and native proteins per group x target sample.

    When ``admissible_targets`` (boolean ``(n_cells, n_targets)``) is given, each
    ``(group, target)`` mean averages only over cells with support in that target sample;
    targets with zero admissible cells in a group become ``NaN``.
    When ``return_fg_prob=True``, also returns ``prot_fg_means`` (mean foreground probability
    per group x target sample) as the third tuple item.
    """
    bio_prot_idx, _ = _bio_protein_indices(model)
    bio_prot_cpu = torch.as_tensor(bio_prot_idx, dtype=torch.long)
    targets_t = torch.as_tensor(target_idx, dtype=torch.long, device=model.device)
    n_targets = int(target_idx.size)
    n_genes = len(_active_gene_names(model, wt_decoder))
    n_prots = int(bio_prot_idx.size)

    if group_labels is None:
        g_arr = np.full(cell_idx.size, "__all__", dtype=object)
    else:
        g_arr = np.asarray(group_labels, dtype=object)
    levels = sorted(set(g_arr.tolist()))
    rna_sums = {lv: np.zeros((n_targets, n_genes), dtype=np.float64) for lv in levels}
    prot_sums = {lv: np.zeros((n_targets, n_prots), dtype=np.float64) for lv in levels}
    fg_sums = {lv: np.zeros((n_targets, n_prots), dtype=np.float64) for lv in levels} if return_fg_prob else None
    counts = dict.fromkeys(levels, 0)
    target_counts = {lv: np.zeros(n_targets, dtype=np.int64) for lv in levels}

    sp_mask = _sample_protein_mask_np(model)
    bio_target_mask = (
        sp_mask[np.ix_(target_idx, bio_prot_idx)] if (sp_mask is not None and not impute_unmeasured) else None
    )

    loader_idx, inverse, weights = _loader_rows(adata, cell_idx)
    n_loaded = int(loader_idx.size)
    g_arr = _in_loaded_rows(g_arr, inverse, n_loaded)
    adm_loaded = _in_loaded_rows(admissible_targets, inverse, n_loaded) if admissible_targets is not None else None

    loader = model._make_data_loader(adata=adata, indices=loader_idx, batch_size=batch_size, shuffle=False)
    cursor = 0
    with _eval_mode(model.module):
        for tensors in loader:
            tensors = _move_tensors_to_device(tensors, model.device)
            inf_out = model.module.inference(**model.module._get_inference_input(tensors))
            u_loc = inf_out["qu"].loc
            bsz = int(u_loc.shape[0])
            z_cf = model.module.compute_counterfactual_z(u_loc, targets_t, deterministic=True)  # (B, T, z_dim)
            dec = _decode_z_cf_chunked(
                model,
                z_cf,
                library_size=library_size,
                batch_indices=batch_indices,
                protein_batch_indices=protein_batch_indices,
                protein_batch_mask=protein_batch_mask,
                cont_covs=tensors.get(REGISTRY_KEYS.CONT_COVS_KEY),
                cat_covs=tensors.get(REGISTRY_KEYS.CAT_COVS_KEY),
                target_chunk_size=target_chunk_size,
                mask_isotypes=True,
                wt_decoder=wt_decoder,
            )

            rna_b = dec["rna_rate"].cpu().numpy()
            prot_b = dec["protein_native"].index_select(-1, bio_prot_cpu).cpu().numpy()
            fg_b = (
                dec["protein_foreground_probability"].index_select(-1, bio_prot_cpu).cpu().numpy()
                if fg_sums is not None
                else None
            )
            g_slice = g_arr[cursor : cursor + bsz]
            adm_slice = adm_loaded[cursor : cursor + bsz] if adm_loaded is not None else None
            w_slice = weights[cursor : cursor + bsz] if weights is not None else None
            for lv in np.unique(g_slice):
                lv_str = str(lv)
                m = g_slice == lv
                if w_slice is None:
                    counts[lv_str] += int(m.sum())
                    if adm_slice is None:
                        rna_sums[lv_str] += rna_b[m].sum(axis=0, dtype=np.float64)
                        prot_sums[lv_str] += prot_b[m].sum(axis=0, dtype=np.float64)
                        if fg_sums is not None and fg_b is not None:
                            fg_sums[lv_str] += fg_b[m].sum(axis=0, dtype=np.float64)
                        target_counts[lv_str] += int(m.sum())
                    else:
                        a_m = adm_slice[m].astype(np.float64)  # (B_m, T)
                        rna_sums[lv_str] += np.einsum("bt,btg->tg", a_m, rna_b[m])
                        prot_sums[lv_str] += np.einsum("bt,btp->tp", a_m, prot_b[m])
                        if fg_sums is not None and fg_b is not None:
                            fg_sums[lv_str] += np.einsum("bt,btp->tp", a_m, fg_b[m])
                        target_counts[lv_str] += adm_slice[m].sum(axis=0, dtype=np.int64)
                else:
                    w = w_slice[m].astype(np.float64)
                    counts[lv_str] += int(w.sum())
                    if adm_slice is None:
                        rna_sums[lv_str] += np.tensordot(w, rna_b[m], axes=(0, 0))
                        prot_sums[lv_str] += np.tensordot(w, prot_b[m], axes=(0, 0))
                        if fg_sums is not None and fg_b is not None:
                            fg_sums[lv_str] += np.tensordot(w, fg_b[m], axes=(0, 0))
                        target_counts[lv_str] += int(w.sum())
                    else:
                        aw = adm_slice[m].astype(np.float64) * w[:, None]  # (B_m, T)
                        rna_sums[lv_str] += np.einsum("bt,btg->tg", aw, rna_b[m])
                        prot_sums[lv_str] += np.einsum("bt,btp->tp", aw, prot_b[m])
                        if fg_sums is not None and fg_b is not None:
                            fg_sums[lv_str] += np.einsum("bt,btp->tp", aw, fg_b[m])
                        target_counts[lv_str] += np.rint(aw.sum(axis=0)).astype(np.int64)
            cursor += bsz

    rna_means: dict[str, np.ndarray] = {}
    prot_means: dict[str, np.ndarray] = {}
    fg_means: dict[str, np.ndarray] = {}
    zero_support_groups: list[str] = []
    for lv in levels:
        tc = target_counts[lv]  # (T,)
        has_sup = tc > 0
        if not has_sup.all():
            zero_support_groups.append(lv)
        denom = np.maximum(tc, 1).astype(np.float64)[:, None]
        rm = np.where(has_sup[:, None], rna_sums[lv] / denom, np.nan)
        pm = np.where(has_sup[:, None], prot_sums[lv] / denom, np.nan)
        if bio_target_mask is not None:
            pm = np.where(bio_target_mask, pm, np.nan)
        rna_means[lv] = rm
        prot_means[lv] = pm
        if fg_sums is not None:
            fm = np.where(has_sup[:, None], fg_sums[lv] / denom, np.nan)
            if bio_target_mask is not None:
                fm = np.where(bio_target_mask, fm, np.nan)
            fg_means[lv] = fm
    if zero_support_groups:
        warnings.warn(
            f"Some target sample(s) had 0 admissible cells in group(s) {zero_support_groups}; "
            "their counterfactual means are set to NaN.",
            UserWarning,
            stacklevel=4,
        )
    if return_fg_prob:
        return rna_means, prot_means, fg_means, counts, target_counts
    return rna_means, prot_means, counts, target_counts


def _deseq2_size_factor_normalize(
    mat: np.ndarray,
    *,
    min_positive_features: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Group-blind DESeq2 median-of-ratios size-factor normalization across donor rows.

    Eliminates softmax compositional drift on counterfactual RNA rates without using group
    labels (exact permutation invariance). Rows with non-finite values or cohorts with fewer
    than ``min_positive_features`` strictly positive shared genes fall back to factor 1.0.
    """
    arr = np.asarray(mat, dtype=np.float64)
    n_rows = arr.shape[0]
    if n_rows < 2 or arr.shape[1] < min_positive_features:
        return arr.copy(), np.ones(n_rows, dtype=np.float64)
    row_has_data = np.isfinite(arr).any(axis=1)
    if int(row_has_data.sum()) < 2:
        return arr.copy(), np.ones(n_rows, dtype=np.float64)
    sub_rows = arr[row_has_data]
    ok_cols = np.isfinite(sub_rows).all(axis=0) & (sub_rows > 0.0).all(axis=0)
    if int(ok_cols.sum()) < min_positive_features:
        return arr.copy(), np.ones(n_rows, dtype=np.float64)
    log_m = np.log(sub_rows[:, ok_cols])
    geo_ref = np.mean(log_m, axis=0, keepdims=True)
    sf_sub = np.exp(np.median(log_m - geo_ref, axis=1))
    valid_sf = np.isfinite(sf_sub) & (sf_sub > 0.0)
    if not valid_sf.all():
        sf_sub = np.where(valid_sf, sf_sub, 1.0)
    sf_sub = sf_sub / float(np.exp(np.mean(np.log(sf_sub))))
    sf = np.ones(n_rows, dtype=np.float64)
    sf[row_has_data] = sf_sub
    return arr / sf[:, None], sf


def _estimate_auto_pseudocount(
    rna_mat: np.ndarray,
    raw_pct_nonzero: np.ndarray | None,
    *,
    library_size: float = 1e4,
) -> float:
    """Group-blind unweighted donor-pooled 90th-percentile near-zero decoded RNA rate.

    Adapts pseudocount scale automatically between HVG subsets (~4k genes) and whole
    transcriptomes (~20k genes) without dividing by ``n_genes`` and with exact donor-label
    permutation invariance.
    """
    with np.errstate(invalid="ignore"):
        pooled_mu = np.nanmean(np.asarray(rna_mat, dtype=np.float64), axis=0)
    fin = np.isfinite(pooled_mu) & (pooled_mu >= 0.0)
    if not fin.any():
        return 0.5 * (float(library_size) / 1e4)
    cand = None
    if raw_pct_nonzero is not None and raw_pct_nonzero.shape == pooled_mu.shape:
        near_zero = fin & np.isfinite(raw_pct_nonzero) & (raw_pct_nonzero <= 0.005)
        if int(near_zero.sum()) >= 5:
            cand = pooled_mu[near_zero]
        else:
            exact_zero = fin & np.isfinite(raw_pct_nonzero) & (raw_pct_nonzero == 0.0)
            if int(exact_zero.sum()) >= 1:
                cand = pooled_mu[exact_zero]
    if cand is None or cand.size == 0:
        # Fallback when raw counts are dense: bottom decile of pooled decoded means
        vals = pooled_mu[fin]
        cut = float(np.percentile(vals, 10.0))
        cand = vals[vals <= cut]
        if cand.size == 0:
            cand = vals
    pc = float(np.percentile(cand, 90.0))
    hi = 10.0 * (float(library_size) / 1e4)
    if not np.isfinite(pc) or pc <= 0.0:
        return 0.5 * (float(library_size) / 1e4)
    return float(np.clip(pc, 1e-4, hi))


def _nanmean_cols(arr: np.ndarray) -> np.ndarray:
    """Column-wise NaN-aware mean returning NaN for all-NaN columns without RuntimeWarning."""
    fin = np.isfinite(arr)
    cnt = fin.sum(axis=0)
    out = np.full(arr.shape[1], np.nan, dtype=np.float64)
    ok = cnt > 0
    if ok.any():
        out[ok] = np.where(fin[:, ok], arr[:, ok], 0.0).sum(axis=0) / cnt[ok]
    return out


def _extract_raw_rna_slice(
    model: HDProVI,
    adata: Any,
    cell_idx: np.ndarray,
    gene_names: Sequence[str],
    wt_decoder: WholeTranscriptomeDecoder | None,
) -> tuple[Any | None, np.ndarray | None, np.ndarray | None]:
    """Return ``(raw_rna_mat, cell_library_sizes_f64, valid_gene_mask)`` without densifying sparse inputs."""
    from scipy import sparse

    target_rna = adata.mod["rna"] if hasattr(adata, "mod") and "rna" in adata.mod else adata
    if wt_decoder is not None:
        layer = getattr(wt_decoder, "_source_layer", None)
        x_src = target_rna.layers[layer] if (layer is not None and layer in target_rna.layers) else target_rna.X
        var_pos = pd.Index(target_rna.var_names.astype(str)).get_indexer([str(g) for g in gene_names])
        valid = var_pos >= 0
        if not valid.any():
            return None, None, None
        sub = x_src[cell_idx]
        if sparse.issparse(sub):
            sub_csr = sub.tocsr()
            lib = np.maximum(np.asarray(sub_csr.sum(axis=1), dtype=np.float64).ravel(), 1.0)
            return sub_csr[:, var_pos[valid]].tocsr(), lib, valid
        arr = np.asarray(sub, dtype=np.float64)
        lib = np.maximum(arr.sum(axis=1), 1.0)
        return arr[:, var_pos[valid]], lib, valid

    mgr = model.get_anndata_manager(adata, required=False)
    x_mat = mgr.get_from_registry(REGISTRY_KEYS.X_KEY) if mgr is not None else target_rna.X
    sub = x_mat[cell_idx]
    if sparse.issparse(sub):
        sub_csr = sub.tocsr()
        lib = np.maximum(np.asarray(sub_csr.sum(axis=1), dtype=np.float64).ravel(), 1.0)
        return sub_csr, lib, None
    arr = np.asarray(sub, dtype=np.float64)
    lib = np.maximum(arr.sum(axis=1), 1.0)
    return arr, lib, None


def _extract_raw_protein_slice(
    model: HDProVI,
    adata: Any,
    cell_idx: np.ndarray,
    bio_prot_idx: np.ndarray,
) -> np.ndarray | None:
    """Return raw observed biological protein counts ``(len(cell_idx), n_bio_prot)``."""
    from scipy import sparse

    mgr = model.get_anndata_manager(adata, required=False)
    if mgr is None:
        return None
    y_mat = mgr.get_from_registry(REGISTRY_KEYS.PROTEIN_EXP_KEY)
    if isinstance(y_mat, pd.DataFrame):
        arr = y_mat.iloc[cell_idx, bio_prot_idx].to_numpy(dtype=np.float64)
    elif sparse.issparse(y_mat):
        arr = y_mat[cell_idx][:, bio_prot_idx].toarray().astype(np.float64)
    else:
        arr = np.asarray(y_mat[cell_idx][:, bio_prot_idx], dtype=np.float64)
    if "unstained_mask" in mgr.data_registry:
        unst = np.asarray(mgr.get_from_registry("unstained_mask"), dtype=np.float32).reshape(-1)[cell_idx] > 0.5
        if unst.any():
            arr = arr.copy()
            arr[unst, :] = np.nan
    return arr


def _compute_raw_pseudobulk_diagnostics(
    model: HDProVI,
    adata: Any,
    obs_df: pd.DataFrame,
    *,
    cell_idx: np.ndarray,
    sample_names: Sequence[str],
    g1_names: Sequence[str] | None,
    g2_names: Sequence[str] | None,
    resolved_donor_key: str | None,
    gene_names: Sequence[str],
    prot_names: Sequence[str],
    bio_prot_idx: np.ndarray,
    library_size: float,
    rna_pseudocount: float,
    protein_pseudocount: float,
    wt_decoder: WholeTranscriptomeDecoder | None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray | None]:
    """Compute group-blind and per-group observed raw pseudobulk diagnostics (D3) in ``O(nnz)`` for sparse RNA.

    Returns ``(rna_diag_cols, prot_diag_cols, rna_pct_nonzero_pooled)``.
    """
    from scipy import sparse

    n_genes = len(gene_names)
    n_prots = len(prot_names)
    sample_col = obs_df[model.sample_key].iloc[cell_idx].astype(str).to_numpy()
    s_list = [str(s) for s in sample_names]
    s_to_pos = {s: i for i, s in enumerate(s_list)}
    s_codes = np.array([s_to_pos.get(s, -1) for s in sample_col], dtype=np.int64)
    in_active = s_codes >= 0

    rna_raw_mat, rna_lib, rna_valid_cols = _extract_raw_rna_slice(model, adata, cell_idx, gene_names, wt_decoder)
    prot_raw_mat = _extract_raw_protein_slice(model, adata, cell_idx, bio_prot_idx)

    # Mask unmeasured (sample, protein) entries to NaN
    sp_mask = _sample_protein_mask_np(model)
    if prot_raw_mat is not None and sp_mask is not None:
        bio_sm = sp_mask[:, bio_prot_idx]
        s_to_code = {str(s): i for i, s in enumerate(model.sample_order)}
        c_codes = np.array([s_to_code.get(s, -1) for s in sample_col], dtype=np.int64)
        valid_c = c_codes >= 0
        if valid_c.any():
            unmeas = np.zeros_like(prot_raw_mat, dtype=bool)
            unmeas[valid_c] = ~bio_sm[c_codes[valid_c]]
            if unmeas.any():
                prot_raw_mat = prot_raw_mat.copy()
                prot_raw_mat[unmeas] = np.nan

    def _summarize_modality(
        mat: Any | None,
        n_feat: int,
        pc: float,
        *,
        norm_lib: np.ndarray | None,
        valid_cols: np.ndarray | None = None,
    ) -> tuple[dict[str, np.ndarray], np.ndarray | None]:
        nan_f = lambda: np.full(n_feat, np.nan, dtype=np.float64)
        if mat is None or not in_active.any():
            if g1_names is not None and g2_names is not None:
                return (
                    {
                        "raw_mean_g1": nan_f(),
                        "raw_mean_g2": nan_f(),
                        "raw_lfc": nan_f(),
                        "pct_nonzero_g1": nan_f(),
                        "pct_nonzero_g2": nan_f(),
                        "n_donors_nonzero": np.zeros(n_feat, dtype=np.int64),
                    },
                    None,
                )
            return (
                {
                    "raw_mean_pooled": nan_f(),
                    "pct_nonzero": nan_f(),
                    "n_donors_nonzero": np.zeros(n_feat, dtype=np.int64),
                },
                None,
            )

        n_s = len(s_list)
        if sparse.issparse(mat):
            csr = mat.tocsr()
            n_cells_m = csr.shape[0]
            act_idx = np.flatnonzero(in_active)
            # O(nnz) sparse sample-averaging matrix W of shape (n_samples, n_cells)
            s_counts = np.bincount(s_codes[act_idx], minlength=n_s).astype(np.float64)
            cell_w = (
                (float(library_size) / norm_lib[act_idx]) / np.maximum(s_counts[s_codes[act_idx]], 1.0)
                if norm_lib is not None
                else 1.0 / np.maximum(s_counts[s_codes[act_idx]], 1.0)
            )
            w_mat = sparse.csr_matrix(
                (cell_w, (s_codes[act_idx], act_idx)),
                shape=(n_s, n_cells_m),
                dtype=np.float64,
            )
            s_means_sub = np.asarray((w_mat @ csr).toarray(), dtype=np.float64)
            s_means_sub[s_counts == 0, :] = np.nan

            csr_pos = csr.copy()
            csr_pos.data = (csr_pos.data > 0.0).astype(np.float64)
            pct_nz_sub = np.asarray(csr_pos[act_idx].sum(axis=0), dtype=np.float64).ravel() / float(act_idx.size)

            def _sparse_pct_nz(mask_bool: np.ndarray) -> np.ndarray:
                idx_m = np.flatnonzero(mask_bool)
                if idx_m.size == 0:
                    return nan_f()
                p_sub = np.asarray(csr_pos[idx_m].sum(axis=0), dtype=np.float64).ravel() / float(idx_m.size)
                if valid_cols is None:
                    return p_sub
                out_p = nan_f()
                out_p[valid_cols] = p_sub
                return out_p

            if valid_cols is None:
                s_means = s_means_sub
                pct_nz_pool = pct_nz_sub
            else:
                s_means = np.full((n_s, n_feat), np.nan, dtype=np.float64)
                s_means[:, valid_cols] = s_means_sub
                pct_nz_pool = nan_f()
                pct_nz_pool[valid_cols] = pct_nz_sub
            pct_fn = _sparse_pct_nz
        else:
            vals = (mat / norm_lib[:, None]) * float(library_size) if norm_lib is not None else mat
            active_vals = vals[in_active]
            fin_a = np.isfinite(active_vals)
            cnt_a = fin_a.sum(axis=0)
            pct_nz_sub = np.where(cnt_a > 0, (fin_a & (active_vals > 0.0)).sum(axis=0) / np.maximum(cnt_a, 1), np.nan)

            s_means_sub = np.full((n_s, vals.shape[1]), np.nan, dtype=np.float64)
            for s_i in range(n_s):
                m = s_codes == s_i
                if m.any():
                    s_means_sub[s_i] = _nanmean_cols(vals[m])

            if valid_cols is None:
                s_means = s_means_sub
                pct_nz_pool = pct_nz_sub
            else:
                s_means = np.full((n_s, n_feat), np.nan, dtype=np.float64)
                s_means[:, valid_cols] = s_means_sub
                pct_nz_pool = nan_f()
                pct_nz_pool[valid_cols] = pct_nz_sub

            def _dense_pct_nz(mask_bool: np.ndarray) -> np.ndarray:
                if not mask_bool.any():
                    return nan_f()
                v_m = vals[mask_bool]
                f_m = np.isfinite(v_m)
                c_m = f_m.sum(axis=0)
                p_sub = np.where(c_m > 0, (f_m & (v_m > 0.0)).sum(axis=0) / np.maximum(c_m, 1), np.nan)
                if valid_cols is None:
                    return p_sub
                out_p = nan_f()
                out_p[valid_cols] = p_sub
                return out_p

            pct_fn = _dense_pct_nz

        if g1_names is not None and g2_names is not None:
            n1_s = len(g1_names)
            m1_d, m2_d, _, _, _ = _collapse_two_groups_by_donor(
                s_means[:n1_s],
                s_means[n1_s:],
                g1_names,
                g2_names,
                obs_df,
                sample_key=model.sample_key,
                donor_key=resolved_donor_key,
            )
            raw_m1 = _nanmean_cols(m1_d)
            raw_m2 = _nanmean_cols(m2_d)
            with np.errstate(invalid="ignore"):
                raw_lfc = np.log2((raw_m1 + pc) / (raw_m2 + pc))
            in_g1 = np.isin(sample_col, [str(s) for s in g1_names])
            in_g2 = np.isin(sample_col, [str(s) for s in g2_names])
            m_all = np.vstack([m1_d, m2_d])
            n_donors_nz = (np.isfinite(m_all) & (m_all > 0.0)).sum(axis=0).astype(np.int64)
            return (
                {
                    "raw_mean_g1": raw_m1,
                    "raw_mean_g2": raw_m2,
                    "raw_lfc": raw_lfc,
                    "pct_nonzero_g1": pct_fn(in_g1),
                    "pct_nonzero_g2": pct_fn(in_g2),
                    "n_donors_nonzero": n_donors_nz,
                },
                pct_nz_pool,
            )

        if resolved_donor_key is not None and resolved_donor_key != model.sample_key:
            s2d = _sample_to_donor_map(
                obs_df, sample_key=model.sample_key, donor_key=resolved_donor_key, sample_names=s_list
            )
            d_means, _ = _collapse_rows_by_donor(s_means, s_list, s2d)
        else:
            d_means = s_means
        raw_pool = _nanmean_cols(d_means)
        n_donors_nz = (np.isfinite(d_means) & (d_means > 0.0)).sum(axis=0).astype(np.int64)
        return (
            {
                "raw_mean_pooled": raw_pool,
                "pct_nonzero": pct_nz_pool,
                "n_donors_nonzero": n_donors_nz,
            },
            pct_nz_pool,
        )

    rna_diag, rna_pct_nz = _summarize_modality(
        rna_raw_mat, n_genes, rna_pseudocount, norm_lib=rna_lib, valid_cols=rna_valid_cols
    )
    prot_diag, _ = _summarize_modality(prot_raw_mat, n_prots, protein_pseudocount, norm_lib=None)
    return rna_diag, prot_diag, rna_pct_nz


@torch.inference_mode()
def _stream_native_posterior_sample_means(
    model: HDProVI,
    adata: Any,
    obs_df: pd.DataFrame,
    *,
    cell_idx: np.ndarray,
    sample_names: Sequence[str],
    batch_size: int = 256,
    protein_batch_indices: Sequence[int] = (0,),
    protein_batch_mask: np.ndarray | None = None,
    impute_unmeasured: bool = False,
    random_state: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Stream efficiency-harmonized observed-cell ``native_posterior`` and foreground prob per sample (P4c).

    Divides each cell's ``native_posterior`` by its observed batch efficiency
    ``exp(_effective_log_per_batch_efficiency())[p, b]`` and rescales to the target reference
    efficiency, eliminating batch-efficiency leakage while retaining ``u``-absorbed sub-state shifts.
    """
    from hdprovi.model._perturb_counterfactual import _cell_observed_efficiency, _reference_protein_efficiency

    bio_prot_idx, _ = _bio_protein_indices(model)
    bio_prot_t = torch.as_tensor(bio_prot_idx, dtype=torch.long, device=model.device)
    n_prots = int(bio_prot_idx.size)
    s_list = [str(s) for s in sample_names]
    n_samples = len(s_list)
    s_to_pos = {s: i for i, s in enumerate(s_list)}

    sample_col = obs_df[model.sample_key].iloc[cell_idx].astype(str).to_numpy()
    keep_mask = np.isin(sample_col, s_list)
    sub_cell_idx = cell_idx[keep_mask]
    prot_means = np.full((n_samples, n_prots), np.nan, dtype=np.float64)
    fg_means = np.full((n_samples, n_prots), np.nan, dtype=np.float64)
    if sub_cell_idx.size == 0:
        return prot_means, fg_means

    eff_ref = _reference_protein_efficiency(model, protein_batch_indices, protein_batch_mask=protein_batch_mask)
    loader_idx, inverse, weights = _loader_rows(adata, sub_cell_idx)
    n_loaded = int(loader_idx.size)
    s_codes_sub = np.array([s_to_pos[s] for s in sample_col[keep_mask]], dtype=np.int64)
    s_codes_loaded = _in_loaded_rows(s_codes_sub, inverse, n_loaded)

    avail_full = model._protein_available(adata, loader_idx) if hasattr(model, "_protein_available") else None
    bio_avail_loaded = avail_full[:, bio_prot_idx] if (avail_full is not None and not impute_unmeasured) else None
    sp_mask = _sample_protein_mask_np(model) if (bio_avail_loaded is None and not impute_unmeasured) else None
    bio_sp_mask = sp_mask[:, bio_prot_idx] if sp_mask is not None else None

    prot_sums = np.zeros((n_samples, n_prots), dtype=np.float64)
    fg_sums = np.zeros((n_samples, n_prots), dtype=np.float64)
    prot_counts = np.zeros((n_samples, n_prots), dtype=np.float64)

    loader = model._make_data_loader(adata=adata, indices=loader_idx, batch_size=batch_size, shuffle=False)
    devices = [model.device] if model.device.type == "cuda" else []
    cursor = 0
    with _eval_mode(model.module), torch.random.fork_rng(devices=devices):
        torch.manual_seed(int(random_state))
        for tensors in loader:
            tensors = _move_tensors_to_device(tensors, model.device)
            p_comp = model.module.protein_components(tensors, n_samples=1)
            eff_orig = _cell_observed_efficiency(model, tensors[REGISTRY_KEYS.BATCH_KEY]).clamp_min(1e-8)
            nat_harm = (p_comp["native_posterior"] / eff_orig) * eff_ref
            nat_np = nat_harm.index_select(-1, bio_prot_t).clamp_min(0.0).cpu().numpy().astype(np.float64)
            fg_np = p_comp["foreground_probability"].index_select(-1, bio_prot_t).cpu().numpy().astype(np.float64)
            bsz = nat_np.shape[0]
            valid = np.isfinite(nat_np) & np.isfinite(fg_np)
            if bio_avail_loaded is not None:
                valid &= bio_avail_loaded[cursor : cursor + bsz]
            elif bio_sp_mask is not None:
                reg_codes = tensors[REGISTRY_KEYS.SAMPLE_KEY].reshape(-1).cpu().numpy().astype(np.int64)
                valid &= bio_sp_mask[reg_codes]
            if "unstained_mask" in tensors:
                unst = tensors["unstained_mask"].reshape(-1).detach().cpu().numpy() > 0.5
                if unst.any():
                    valid[unst, :] = False

            sc_slice = s_codes_loaded[cursor : cursor + bsz]
            w_slice = weights[cursor : cursor + bsz] if weights is not None else None
            for s_pos in np.unique(sc_slice):
                m = sc_slice == s_pos
                v_m = valid[m]
                if not v_m.any():
                    continue
                if w_slice is None:
                    prot_sums[s_pos] += np.where(v_m, nat_np[m], 0.0).sum(axis=0)
                    fg_sums[s_pos] += np.where(v_m, fg_np[m], 0.0).sum(axis=0)
                    prot_counts[s_pos] += v_m.sum(axis=0)
                else:
                    w_m = w_slice[m].astype(np.float64)[:, None] * v_m
                    prot_sums[s_pos] += (np.where(v_m, nat_np[m], 0.0) * w_m).sum(axis=0)
                    fg_sums[s_pos] += (np.where(v_m, fg_np[m], 0.0) * w_m).sum(axis=0)
                    prot_counts[s_pos] += w_m.sum(axis=0)
            cursor += bsz

    ok = prot_counts > 0.0
    prot_means[ok] = prot_sums[ok] / prot_counts[ok]
    fg_means[ok] = fg_sums[ok] / prot_counts[ok]
    return prot_means, fg_means


def attribute_sample_shifts(
    model: HDProVI,
    adata: AnnData | Any | None = None,
    *,
    group1: str | Sequence[Any],
    group2: str | Sequence[Any],
    group_key: str | None = None,
    cell_type_key: str | None = None,
    donor_key: str | None = None,
    marker_pairs: Mapping[str, str] | Sequence[tuple[str, str]] | None = None,
    indices: Any | None = None,
    admissibility: xr.DataArray | None = None,
    batch_size: int = 256,
    library_size: float = 1e4,
    transform_batch: int | str | None = None,
    wt_decoder: WholeTranscriptomeDecoder | None = None,
    pseudocount: float | None = None,
    protein_pseudocount: float = 0.5,
    discordance_lfc_threshold: float = 0.5,
    impute_unmeasured: bool = False,
) -> dict[str, Any]:
    """Decompose group1-vs-group2 counterfactual shifts into RNA vs ambient-clean native protein.

    Supports biological donor collapsing via ``donor_key`` (defaults to any ``donor_key``
    registered in ``setup_anndata``), support masking via ``admissibility``, geometric-mean
    cross-batch decoding (``transform_batch=None``), and whole-transcriptome RNA decoding
    via ``wt_decoder``.
    """
    model._check_if_trained(warn=False)
    _check_library_size(library_size)
    _validate_wt_decoder(model, wt_decoder)
    pseudocount = 0.5 * (float(library_size) / 1e4) if pseudocount is None else float(pseudocount)
    if pseudocount <= 0 or protein_pseudocount <= 0:
        raise ValueError("pseudocount and protein_pseudocount must be positive.")
    batch_indices, _ = _resolve_batch_indices(model, transform_batch)
    prot_batch_indices, prot_batch_mask = _resolve_protein_batch_spec(model, batch_indices, transform_batch)
    resolved_donor_key = model._resolve_donor_key(donor_key)

    target = model._validate_anndata(adata)
    obs_df = model._get_obs_df(target)
    cell_idx = _resolve_cell_indices(target, indices)
    if cell_idx.size == 0:
        raise ValueError("No cells selected for attribute_sample_shifts().")
    g1_idx, g1_names, g2_idx, g2_names = _resolve_donor_groups(
        model, target, group1=group1, group2=group2, group_key=group_key
    )
    if model.sample_key in obs_df.columns:
        observed_in_query = set(obs_df[model.sample_key].iloc[cell_idx].astype(str).tolist())
        zero_cell_samples = [s for s in (*g1_names, *g2_names) if s not in observed_in_query]
        if zero_cell_samples:
            warnings.warn(
                f"Contrasted donor/sample(s) {zero_cell_samples} have 0 observed cells in the queried "
                "cell selection; their counterfactual expression is extrapolated solely from the donor "
                "embedding without direct positivity support in this cell selection.",
                UserWarning,
                stacklevel=3,
            )
    if resolved_donor_key is None:
        warn_if_samples_share_donors(obs_df, sample_key=model.sample_key, samples=[*g1_names, *g2_names])
    all_targets = np.concatenate([g1_idx, g2_idx])
    _refuse_untrained_targets(model, all_targets)
    n1 = int(g1_idx.size)

    group_labels: np.ndarray | None = None
    if cell_type_key is not None:
        if cell_type_key not in obs_df.columns:
            raise KeyError(f"cell_type_key={cell_type_key!r} is absent from obs.")
        ct_series = obs_df[cell_type_key].iloc[cell_idx]
        if ct_series.isna().any():
            raise ValueError(f"cell_type_key={cell_type_key!r} contains missing values.")
        group_labels = ct_series.astype(str).to_numpy()

    cell_names = [str(target.obs_names[i]) for i in cell_idx]
    admissible_targets = (
        model._admissibility_rows(admissibility, cell_names)[:, all_targets] if admissibility is not None else None
    )

    rna_means, prot_means, counts, target_counts = _stream_counterfactual_sample_means(
        model,
        target,
        cell_idx=cell_idx,
        target_idx=all_targets,
        batch_size=batch_size,
        library_size=library_size,
        batch_indices=batch_indices,
        protein_batch_indices=prot_batch_indices,
        protein_batch_mask=prot_batch_mask,
        group_labels=group_labels,
        admissible_targets=admissible_targets,
        wt_decoder=wt_decoder,
        impute_unmeasured=impute_unmeasured,
    )
    gene_names = _active_gene_names(model, wt_decoder)
    _, prot_names = _bio_protein_indices(model)

    summary_rows: list[dict[str, Any]] = []
    rna_lfc_map: dict[str, np.ndarray] = {}
    prot_lfc_map: dict[str, np.ndarray] = {}

    for lv in sorted(rna_means.keys()):
        r_mat1, r_mat2, g1_units, g2_units, is_paired = _collapse_two_groups_by_donor(
            rna_means[lv][:n1],
            rna_means[lv][n1:],
            g1_names,
            g2_names,
            obs_df,
            sample_key=model.sample_key,
            donor_key=resolved_donor_key,
        )
        p_mat1, p_mat2, _, _, _ = _collapse_two_groups_by_donor(
            prot_means[lv][:n1],
            prot_means[lv][n1:],
            g1_names,
            g2_names,
            obs_df,
            sample_key=model.sample_key,
            donor_key=resolved_donor_key,
        )

        if is_paired:
            with np.errstate(invalid="ignore"):
                r_pair = np.log2((r_mat1 + pseudocount) / (r_mat2 + pseudocount))
                p_pair = np.log2((p_mat1 + protein_pseudocount) / (p_mat2 + protein_pseudocount))
                has_r = np.isfinite(r_pair).any(axis=0)
                has_p = np.isfinite(p_pair).any(axis=0)
                r_lfc = np.where(has_r, np.nanmean(r_pair, axis=0), np.nan)
                p_lfc = np.where(has_p, np.nanmean(p_pair, axis=0), np.nan)
        else:
            has_r1 = np.isfinite(r_mat1).any(axis=0)
            has_r2 = np.isfinite(r_mat2).any(axis=0)
            both_r = has_r1 & has_r2
            with np.errstate(invalid="ignore"):
                r_g1 = np.where(has_r1, np.nanmean(r_mat1, axis=0), np.nan)
                r_g2 = np.where(has_r2, np.nanmean(r_mat2, axis=0), np.nan)

            has_p1 = np.isfinite(p_mat1).any(axis=0)
            has_p2 = np.isfinite(p_mat2).any(axis=0)
            both_p = has_p1 & has_p2
            with np.errstate(invalid="ignore"):
                p_g1 = np.where(has_p1, np.nanmean(p_mat1, axis=0), np.nan)
                p_g2 = np.where(has_p2, np.nanmean(p_mat2, axis=0), np.nan)

            r_lfc = np.where(both_r, np.log2((r_g1 + pseudocount) / (r_g2 + pseudocount)), np.nan)
            p_lfc = np.where(both_p, np.log2((p_g1 + protein_pseudocount) / (p_g2 + protein_pseudocount)), np.nan)
        rna_lfc_map[lv] = r_lfc
        prot_lfc_map[lv] = p_lfc

        finite_r = r_lfc[np.isfinite(r_lfc)]
        r_rms = float(np.sqrt(np.mean(finite_r**2))) if finite_r.size else float("nan")
        finite_p = p_lfc[np.isfinite(p_lfc)]
        p_rms = float(np.sqrt(np.mean(finite_p**2))) if finite_p.size else float("nan")
        prot_frac = p_rms / max(r_rms + p_rms, 1e-12) if (np.isfinite(p_rms) and np.isfinite(r_rms)) else float("nan")
        sup_frac = float(np.mean(target_counts[lv]) / max(counts[lv], 1))
        summary_rows.append(
            {
                "group": lv,
                "n_cells": counts[lv],
                "n_group1_samples": len(g1_units),
                "n_group2_samples": len(g2_units),
                "support_fraction": sup_frac,
                "rna_shift_rms": r_rms,
                "protein_shift_rms": p_rms,
                "protein_shift_fraction": prot_frac,
                "max_abs_rna_lfc": float(np.max(np.abs(finite_r))) if finite_r.size else float("nan"),
                "max_abs_protein_lfc": float(np.max(np.abs(finite_p))) if finite_p.size else float("nan"),
            }
        )

    rna_lfc_df = pd.DataFrame.from_dict(rna_lfc_map, orient="index", columns=gene_names)
    prot_lfc_df = pd.DataFrame.from_dict(prot_lfc_map, orient="index", columns=prot_names)
    summary_df = pd.DataFrame(summary_rows).set_index("group")

    pair_df = pd.DataFrame(
        columns=["group", "protein", "gene", "protein_lfc", "rna_lfc", "discordance", "is_post_transcriptional"]
    )
    if marker_pairs is not None:
        pairs = list(marker_pairs.items()) if hasattr(marker_pairs, "items") else list(marker_pairs)
        pair_rows: list[dict[str, Any]] = []
        for lv in sorted(rna_lfc_map.keys()):
            for prot, gene in pairs:
                if prot not in prot_lfc_df.columns:
                    raise KeyError(f"Protein {prot!r} is absent from biological protein columns.")
                if gene not in rna_lfc_df.columns:
                    raise KeyError(f"Gene {gene!r} is absent from RNA columns.")
                p_val = float(prot_lfc_df.loc[lv, prot])
                r_val = float(rna_lfc_df.loc[lv, gene])
                disc = p_val - r_val if (np.isfinite(p_val) and np.isfinite(r_val)) else float("nan")
                is_pt = (
                    np.isfinite(p_val)
                    and np.isfinite(r_val)
                    and abs(p_val) >= discordance_lfc_threshold
                    and abs(disc) >= discordance_lfc_threshold
                    and (p_val * r_val <= 0.0 or abs(r_val) <= 0.5 * abs(p_val))
                )
                pair_rows.append(
                    {
                        "group": lv,
                        "protein": prot,
                        "gene": gene,
                        "protein_lfc": p_val,
                        "rna_lfc": r_val,
                        "discordance": disc,
                        "is_post_transcriptional": bool(is_pt),
                    }
                )
        pair_df = pd.DataFrame(pair_rows)

    return {
        "summary": summary_df,
        "rna": rna_lfc_df,
        "protein": prot_lfc_df,
        "pair_table": pair_df,
    }


def _build_covariate_design_matrix(
    info: pd.DataFrame,
    covariate_keys: Sequence[str],
) -> tuple[np.ndarray, list[str], dict[str, dict[str, Any]]]:
    """Build design matrix with unpenalized intercept column 0, standardized numeric columns, and column spec."""
    cols: list[np.ndarray] = [np.ones(len(info), dtype=np.float64)]
    names: list[str] = ["intercept"]
    spec: dict[str, dict[str, Any]] = {}
    for key in covariate_keys:
        series = info[key]
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            vals = series.to_numpy(dtype=np.float64)
            if not np.isfinite(vals).all():
                bad = [str(s) for s in info.index[~np.isfinite(vals)]]
                raise ValueError(f"Covariate {key!r} is not finite for sample(s) {bad}; fix or drop them.")
            mean = float(np.mean(vals))
            std = float(np.std(vals))
            is_const = (std == 0.0) or (std <= 1e-14 * abs(mean))
            scale = 1.0 if is_const else std
            cols.append(np.zeros_like(vals) if is_const else (vals - mean) / scale)
            names.append(str(key))
            spec[str(key)] = {
                "kind": "numeric",
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
                "mean": mean,
                "std": scale,
                "is_constant": bool(is_const),
            }
        else:
            cats = sorted(series.astype(str).unique().tolist())
            if len(cats) < 2:
                raise ValueError(f"Categorical covariate {key!r} has fewer than 2 levels in the selected samples.")
            for level in cats[1:]:
                cols.append((series.astype(str).to_numpy() == level).astype(np.float64))
                names.append(f"{key}[{level}]")
            spec[str(key)] = {
                "kind": "categorical",
                "levels": cats,
                "reference": cats[0],
            }
    return np.column_stack(cols), names, spec


def _covariate_term_scales(
    covariate_keys: Sequence[str],
    spec: Mapping[str, Mapping[str, Any]],
) -> np.ndarray:
    """Return per-non-intercept-term unscaling factors (``std`` for numeric, ``1.0`` for categorical dummies)."""
    scales: list[float] = []
    for key in covariate_keys:
        s = spec[str(key)]
        if s["kind"] == "numeric":
            scales.append(float(s["std"]))
        else:
            scales.extend([1.0] * (len(s["levels"]) - 1))
    return np.asarray(scales, dtype=np.float64)


def _ridge_gram_inv(design: np.ndarray, ridge_alpha: float) -> np.ndarray:
    """Compute ``(X^T X + Lambda)^{-1}`` with unpenalized intercept column 0."""
    n_terms = design.shape[1]
    penalty = np.eye(n_terms, dtype=np.float64) * float(ridge_alpha)
    penalty[0, 0] = 0.0
    gram = design.T @ design + penalty
    try:
        return np.linalg.inv(gram)
    except np.linalg.LinAlgError:
        return np.linalg.pinv(gram)


def _ridge_projection(design: np.ndarray, ridge_alpha: float) -> np.ndarray:
    """Compute (K, S) ridge projection matrix with unpenalized intercept column 0."""
    return _ridge_gram_inv(design, ridge_alpha) @ design.T


def _estimable_terms(design: np.ndarray) -> np.ndarray:
    """Flag each non-intercept term whose column is not spanned by the other columns of ``design``."""
    rank = np.linalg.matrix_rank(design)
    return np.array(
        [np.linalg.matrix_rank(np.delete(design, k, axis=1)) < rank for k in range(1, design.shape[1])],
        dtype=bool,
    )


def _collapse_matrix_with_weights(mat: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """NaN-aware weighted row collapse ``(U, S) @ (S, F) -> (U, F)``."""
    if weights.shape[0] == weights.shape[1] and np.allclose(weights, np.eye(weights.shape[0])):
        return mat
    n_u = weights.shape[0]
    out = np.full((n_u, mat.shape[1]), np.nan, dtype=np.float64)
    for u_i in range(n_u):
        cols = np.flatnonzero(weights[u_i] > 0)
        sub = mat[cols]
        w = weights[u_i, cols]
        fin = np.isfinite(sub)
        w_sum = (fin * w[:, None]).sum(axis=0)
        ok = w_sum > 0
        if ok.any():
            out[u_i, ok] = (np.where(fin[:, ok], sub[:, ok], 0.0) * w[:, None]).sum(axis=0) / w_sum[ok]
    return out


def _fit_ridge_with_nan_rows(
    mat_log: np.ndarray,
    design: np.ndarray,
    ridge_alpha: float,
    unidentified: np.ndarray,
    non_intercept_proj: np.ndarray,
    col_scales: np.ndarray | None = None,
) -> np.ndarray:
    """Fit ridge OLS slopes on ``(U, F)`` log-expression, handling NaN rows per feature."""
    n_cov_terms = non_intercept_proj.shape[0]
    if np.isfinite(mat_log).all():
        betas = non_intercept_proj @ mat_log
        betas[unidentified] = np.nan
        return betas
    betas = np.full((n_cov_terms, mat_log.shape[1]), np.nan, dtype=np.float64)
    # Fast path when all columns share the exact same finite row mask (e.g. admissibility masking).
    row_ok = np.isfinite(mat_log).all(axis=1)
    if np.array_equal(np.isfinite(mat_log), np.broadcast_to(row_ok[:, None], mat_log.shape)):
        if int(row_ok.sum()) >= design.shape[1]:
            sub_proj = _ridge_projection(design[row_ok], ridge_alpha)[1:]
            if col_scales is not None:
                sub_proj = sub_proj / col_scales[:, None]
            betas = sub_proj @ mat_log[row_ok]
            betas[~_estimable_terms(design[row_ok])] = np.nan
        return betas
    for f_i in range(mat_log.shape[1]):
        ok = np.isfinite(mat_log[:, f_i])
        if int(ok.sum()) >= design.shape[1]:
            sub_proj = _ridge_projection(design[ok], ridge_alpha)[1:]
            if col_scales is not None:
                sub_proj = sub_proj / col_scales[:, None]
            betas[:, f_i] = sub_proj @ mat_log[ok, f_i]
            mask_unid = unidentified if ok.all() else ~_estimable_terms(design[ok])
            betas[mask_unid, f_i] = np.nan
    return betas


@torch.inference_mode()
def get_sample_covariate_effects(
    model: HDProVI,
    adata: AnnData | Any | None = None,
    *,
    sample_cov_keys: str | Sequence[str],
    sample_subset: Sequence[Any] | None = None,
    donor_key: str | None = None,
    indices: Any | None = None,
    admissibility: xr.DataArray | None = None,
    ridge_alpha: float = 1e-2,
    include_features: bool = False,
    cell_type_key: str | None = None,
    batch_size: int = 256,
    target_chunk_size: int = 32,
    library_size: float = 1e4,
    transform_batch: int | str | None = None,
    wt_decoder: WholeTranscriptomeDecoder | None = None,
    pseudocount: float | Literal["auto"] | None = None,
    protein_pseudocount: float = 0.5,
    normalize_size_factors: bool | Literal["auto"] = "auto",
    delta: float = 0.0,
    fdr_target: float = 0.05,
    impute_unmeasured: bool = False,
) -> xr.Dataset:
    """Closed-form ridge OLS (unpenalized intercept) of sample covariates onto ``eps`` and features.

    Streams the linear ridge projection per minibatch (chunked over ``target_chunk_size``
    samples) onto counterfactual residuals ``eps_theta(mu_u(n), s)`` per cell and, when
    ``include_features=True``, onto ``cell_type_key``-averaged ``log2`` counterfactual RNA
    (or whole-transcriptome RNA via ``wt_decoder``) and ambient-clean native protein
    expression, together with donor-level OLS Empirical-Bayes moderated t / ``limma::treat``
    p-values and BH FDRs (``rna_eb_t_stat``, ``rna_eb_pvalue``, ``rna_eb_fdr``,
    ``protein_native_eb_t_stat``, ``protein_native_eb_pvalue``, ``protein_native_eb_fdr``).
    Supports biological donor collapse via ``donor_key`` and support masking via
    ``admissibility``.
    """
    model._check_if_trained(warn=False)
    if ridge_alpha < 0 or not np.isfinite(ridge_alpha):
        raise ValueError("ridge_alpha must be finite and >= 0.")
    if not np.isfinite(delta) or float(delta) < 0.0:
        raise ValueError(f"delta must be finite and >= 0; got {delta!r}.")
    if not (0.0 < float(fdr_target) < 1.0):
        raise ValueError(f"fdr_target must lie in (0, 1); got {fdr_target!r}.")
    _check_library_size(library_size)
    _validate_wt_decoder(model, wt_decoder)
    if pseudocount is None:
        resolved_pc_mode: str = "fixed"
        eff_pseudocount = 0.5 * (float(library_size) / 1e4)
    elif pseudocount == "auto":
        resolved_pc_mode = "auto"
        eff_pseudocount = 0.5 * (float(library_size) / 1e4)
    else:
        resolved_pc_mode = "fixed"
        eff_pseudocount = float(pseudocount)
    if eff_pseudocount <= 0 or protein_pseudocount <= 0:
        raise ValueError("pseudocount and protein_pseudocount must be positive.")
    if normalize_size_factors == "auto":
        use_sf = (
            float(delta) >= 0.2
            if getattr(model.module, "decoder_mode", "mlp") == "drvi"
            else float(delta) > 0.0
        )
    elif isinstance(normalize_size_factors, bool):
        use_sf = normalize_size_factors
    else:
        raise ValueError(f"normalize_size_factors must be True, False, or 'auto'; got {normalize_size_factors!r}.")
    batch_indices, _ = _resolve_batch_indices(model, transform_batch)
    prot_batch_indices, prot_batch_mask = _resolve_protein_batch_spec(model, batch_indices, transform_batch)
    cov_list = [sample_cov_keys] if isinstance(sample_cov_keys, str) else list(sample_cov_keys)
    if not cov_list:
        raise ValueError("sample_cov_keys must contain at least one column name.")

    target = model._validate_anndata(adata)
    obs_df = model._get_obs_df(target)
    resolved_donor_key = model._resolve_donor_key(donor_key)
    selected_samples, info = validate_sample_metadata(
        obs_df,
        sample_key=model.sample_key,
        covariate_keys=cov_list,
        sample_subset=sample_subset,
        authoritative_order=model.sample_order,
    )
    target_idx, _ = _resolve_target_indices(model, selected_samples)
    _refuse_untrained_targets(model, target_idx)

    unit_info, unit_names, unit_weights = _collapse_design_by_donor(
        info,
        [str(s) for s in selected_samples],
        cov_list,
        obs_df,
        sample_key=model.sample_key,
        donor_key=resolved_donor_key,
    )
    design, term_names, spec = _build_covariate_design_matrix(unit_info, cov_list)
    col_scales = _covariate_term_scales(cov_list, spec)
    proj = _ridge_projection(design, ridge_alpha)  # (K, U)
    non_intercept_proj = proj[1:] / col_scales[:, None]  # (K-1, U) in original covariate units
    sample_proj = non_intercept_proj @ unit_weights  # (K-1, S)
    cov_term_names = term_names[1:]
    # Ridge returns 0 or a shrunk value for a term the design cannot identify, not an estimate.
    unidentified = ~_estimable_terms(design)
    if unidentified.any():
        warnings.warn(
            f"The {len(unit_names)} selected units cannot identify the term(s) "
            f"{[cov_term_names[k] for k in np.flatnonzero(unidentified)]} (collinear, or fewer units than "
            "terms); their effects are NaN.",
            UserWarning,
            stacklevel=3,
        )

    cell_idx = _resolve_cell_indices(target, indices)
    if cell_idx.size == 0:
        raise ValueError("No cells selected for get_sample_covariate_effects().")
    cell_names = [str(target.obs_names[i]) for i in cell_idx]
    admissible_targets = (
        model._admissibility_rows(admissibility, cell_names)[:, target_idx] if admissibility is not None else None
    )
    targets_t = torch.as_tensor(target_idx, dtype=torch.long, device=model.device)
    n_latent = int(model.module.n_latent)
    step = max(1, int(target_chunk_size))

    loader_idx, inverse, _ = _loader_rows(target, cell_idx)
    n_loaded = int(loader_idx.size)
    adm_loaded = _in_loaded_rows(admissible_targets, inverse, n_loaded) if admissible_targets is not None else None

    loader = model._make_data_loader(adata=target, indices=loader_idx, batch_size=batch_size, shuffle=False)
    beta_chunks: list[np.ndarray] = []
    n_cov_terms = non_intercept_proj.shape[0]
    cursor = 0
    with _eval_mode(model.module):
        for tensors in loader:
            tensors = _move_tensors_to_device(tensors, model.device)
            inf_out = model.module.inference(**model.module._get_inference_input(tensors))
            u_loc = inf_out["qu"].loc
            bsz = int(u_loc.shape[0])
            k_t = int(targets_t.numel())
            if adm_loaded is None:
                # Stream target chunks directly into the (B, K-1, D) ridge accumulator to bound GPU VRAM.
                beta_b = np.zeros((bsz, n_cov_terms, n_latent), dtype=np.float64)
                for start in range(0, k_t, step):
                    end = min(start + step, k_t)
                    t_chunk = targets_t[start:end]
                    k_c = end - start
                    u_exp = u_loc.unsqueeze(1).expand(bsz, k_c, u_loc.shape[-1]).reshape(bsz * k_c, u_loc.shape[-1])
                    t_exp = t_chunk.unsqueeze(0).expand(bsz, k_c).reshape(bsz * k_c, 1)
                    _, eps_flat, _ = model.module.qz(u_exp, t_exp, deterministic=True)
                    eps_np = eps_flat.reshape(bsz, k_c, n_latent).cpu().numpy().astype(np.float64)
                    beta_b += np.einsum("ks,bsd->bkd", sample_proj[:, start:end], eps_np)
                beta_chunks.append(beta_b)
            else:
                eps_parts: list[np.ndarray] = []
                for start in range(0, k_t, step):
                    end = min(start + step, k_t)
                    t_chunk = targets_t[start:end]
                    k_c = end - start
                    u_exp = u_loc.unsqueeze(1).expand(bsz, k_c, u_loc.shape[-1]).reshape(bsz * k_c, u_loc.shape[-1])
                    t_exp = t_chunk.unsqueeze(0).expand(bsz, k_c).reshape(bsz * k_c, 1)
                    _, eps_flat, _ = model.module.qz(u_exp, t_exp, deterministic=True)
                    eps_parts.append(eps_flat.reshape(bsz, k_c, n_latent).cpu().numpy().astype(np.float64))
                eps_full = np.concatenate(eps_parts, axis=1)  # (B, S, D)
                adm_b = adm_loaded[cursor : cursor + bsz]  # (B, S)
                beta_b = np.full((bsz, n_cov_terms, n_latent), np.nan, dtype=np.float64)
                for i in range(bsz):
                    if adm_b[i].all():
                        beta_b[i] = np.einsum("ks,sd->kd", sample_proj, eps_full[i])
                        beta_b[i, unidentified] = np.nan
                    else:
                        eps_masked = np.where(adm_b[i][:, None], eps_full[i], np.nan)
                        eps_u = _collapse_matrix_with_weights(eps_masked, unit_weights)
                        ok_u = np.isfinite(eps_u).all(axis=1)
                        if int(ok_u.sum()) >= design.shape[1]:
                            sub_proj = _ridge_projection(design[ok_u], ridge_alpha)[1:] / col_scales[:, None]
                            beta_b[i] = sub_proj @ eps_u[ok_u]
                            beta_b[i, ~_estimable_terms(design[ok_u])] = np.nan
                beta_chunks.append(beta_b)
            cursor += bsz

    beta_cells = np.concatenate(beta_chunks, axis=0)  # (N, K-1, D)
    if inverse is not None:
        beta_cells = beta_cells[inverse]
    beta_cells[:, unidentified] = np.nan
    effect_size = np.linalg.norm(beta_cells, axis=-1)  # (N, K-1)

    data_vars: dict[str, Any] = {
        "beta": (("cell_name", "covariate", "latent_dim"), beta_cells.astype(np.float32)),
        "effect_size": (("cell_name", "covariate"), effect_size.astype(np.float32)),
    }
    coords: dict[str, Any] = {
        "cell_name": cell_names,
        "covariate": cov_term_names,
        "latent_dim": np.arange(n_latent),
    }

    if include_features:
        group_labels = None
        if cell_type_key is not None:
            if cell_type_key not in obs_df.columns:
                raise KeyError(f"cell_type_key={cell_type_key!r} is absent from obs.")
            g_series = obs_df[cell_type_key].iloc[cell_idx]
            if g_series.isna().any():
                raise ValueError(f"cell_type_key={cell_type_key!r} contains missing values.")
            group_labels = g_series.astype(str).to_numpy()
        rna_means, prot_means, _, _ = _stream_counterfactual_sample_means(
            model,
            target,
            cell_idx=cell_idx,
            target_idx=target_idx,
            batch_size=batch_size,
            library_size=library_size,
            batch_indices=batch_indices,
            protein_batch_indices=prot_batch_indices,
            protein_batch_mask=prot_batch_mask,
            target_chunk_size=target_chunk_size,
            group_labels=group_labels,
            admissible_targets=admissible_targets,
            wt_decoder=wt_decoder,
            impute_unmeasured=impute_unmeasured,
        )
        levels = sorted(rna_means.keys())
        gene_names = _active_gene_names(model, wt_decoder)
        _, prot_names = _bio_protein_indices(model)
        rna_beta_list: list[np.ndarray] = []
        prot_beta_list: list[np.ndarray] = []
        rna_eb_lfc_list: list[np.ndarray] = []
        rna_eb_t_list: list[np.ndarray] = []
        rna_eb_p_list: list[np.ndarray] = []
        rna_eb_fdr_list: list[np.ndarray] = []
        prot_eb_lfc_list: list[np.ndarray] = []
        prot_eb_t_list: list[np.ndarray] = []
        prot_eb_p_list: list[np.ndarray] = []
        prot_eb_fdr_list: list[np.ndarray] = []
        for lv in levels:
            rm_u = _collapse_matrix_with_weights(rna_means[lv], unit_weights)
            if use_sf:
                rm_u, _ = _deseq2_size_factor_normalize(rm_u)
            pc_lv = (
                _estimate_auto_pseudocount(rm_u, None, library_size=library_size)
                if resolved_pc_mode == "auto"
                else eff_pseudocount
            )
            pm_u = _collapse_matrix_with_weights(prot_means[lv], unit_weights)
            with np.errstate(invalid="ignore"):
                rm_log = np.where(np.isfinite(rm_u), np.log2(rm_u + pc_lv), np.nan)
                pm_log = np.where(np.isfinite(pm_u), np.log2(pm_u + protein_pseudocount), np.nan)
            rna_beta_list.append(
                _fit_ridge_with_nan_rows(
                    rm_log, design, ridge_alpha, unidentified, non_intercept_proj, col_scales=col_scales
                )
            )
            prot_beta_list.append(
                _fit_ridge_with_nan_rows(
                    pm_log, design, ridge_alpha, unidentified, non_intercept_proj, col_scales=col_scales
                )
            )
            r_lfc_k = np.full((n_cov_terms, len(gene_names)), np.nan, dtype=np.float64)
            r_t_k = np.full((n_cov_terms, len(gene_names)), np.nan, dtype=np.float64)
            r_p_k = np.full((n_cov_terms, len(gene_names)), np.nan, dtype=np.float64)
            r_q_k = np.full((n_cov_terms, len(gene_names)), np.nan, dtype=np.float64)
            p_lfc_k = np.full((n_cov_terms, len(prot_names)), np.nan, dtype=np.float64)
            p_t_k = np.full((n_cov_terms, len(prot_names)), np.nan, dtype=np.float64)
            p_p_k = np.full((n_cov_terms, len(prot_names)), np.nan, dtype=np.float64)
            p_q_k = np.full((n_cov_terms, len(prot_names)), np.nan, dtype=np.float64)
            for k_i in range(n_cov_terms):
                if unidentified[k_i]:
                    continue
                c_vec = np.zeros(design.shape[1], dtype=np.float64)
                c_vec[k_i + 1] = 1.0 / col_scales[k_i]
                rl, rt, rp, _, _, _ = _compute_eb_moderated_t_glm(rm_log, design, c_vec, delta=float(delta))
                pl, pt, pp, _, _, _ = _compute_eb_moderated_t_glm(pm_log, design, c_vec, delta=float(delta))
                r_lfc_k[k_i], r_t_k[k_i], r_p_k[k_i], r_q_k[k_i] = rl, rt, rp, _benjamini_hochberg(rp)
                p_lfc_k[k_i], p_t_k[k_i], p_p_k[k_i], p_q_k[k_i] = pl, pt, pp, _benjamini_hochberg(pp)
            rna_eb_lfc_list.append(r_lfc_k)
            rna_eb_t_list.append(r_t_k)
            rna_eb_p_list.append(r_p_k)
            rna_eb_fdr_list.append(r_q_k)
            prot_eb_lfc_list.append(p_lfc_k)
            prot_eb_t_list.append(p_t_k)
            prot_eb_p_list.append(p_p_k)
            prot_eb_fdr_list.append(p_q_k)
        data_vars["rna_log2_beta"] = (
            ("group", "covariate", "gene"),
            np.stack(rna_beta_list, axis=0).astype(np.float32),
        )
        data_vars["protein_native_log2_beta"] = (
            ("group", "covariate", "protein"),
            np.stack(prot_beta_list, axis=0).astype(np.float32),
        )
        data_vars["rna_eb_lfc"] = (
            ("group", "covariate", "gene"),
            np.stack(rna_eb_lfc_list, axis=0).astype(np.float32),
        )
        data_vars["rna_eb_t_stat"] = (
            ("group", "covariate", "gene"),
            np.stack(rna_eb_t_list, axis=0).astype(np.float32),
        )
        data_vars["rna_eb_pvalue"] = (
            ("group", "covariate", "gene"),
            np.stack(rna_eb_p_list, axis=0).astype(np.float64),
        )
        data_vars["rna_eb_fdr"] = (
            ("group", "covariate", "gene"),
            np.stack(rna_eb_fdr_list, axis=0).astype(np.float64),
        )
        data_vars["protein_native_eb_lfc"] = (
            ("group", "covariate", "protein"),
            np.stack(prot_eb_lfc_list, axis=0).astype(np.float32),
        )
        data_vars["protein_native_eb_t_stat"] = (
            ("group", "covariate", "protein"),
            np.stack(prot_eb_t_list, axis=0).astype(np.float32),
        )
        data_vars["protein_native_eb_pvalue"] = (
            ("group", "covariate", "protein"),
            np.stack(prot_eb_p_list, axis=0).astype(np.float64),
        )
        data_vars["protein_native_eb_fdr"] = (
            ("group", "covariate", "protein"),
            np.stack(prot_eb_fdr_list, axis=0).astype(np.float64),
        )
        coords["group"] = levels
        coords["gene"] = gene_names
        coords["protein"] = prot_names

    return xr.Dataset(
        data_vars,
        coords=coords,
        attrs={
            "ridge_alpha": float(ridge_alpha),
            "delta": float(delta),
            "fdr_target": float(fdr_target),
            "normalize_size_factors": bool(use_sf),
            "n_samples": len(selected_samples),
            "n_units": len(unit_names),
            "donor_key": resolved_donor_key,
            "whole_transcriptome": wt_decoder is not None,
        },
    )


def _fit_smyth_eb_prior(s2: np.ndarray, df: np.ndarray) -> tuple[float, float]:
    """Estimate Empirical-Bayes prior ``(d0, s0_sq)`` across features (Smyth 2004, ``limma::fitFDist``)."""
    valid = np.isfinite(s2) & np.isfinite(df) & (s2 > 1e-12) & (df > 0)
    if int(valid.sum()) < 3:
        return 0.0, float("nan")
    s2_v = s2[valid]
    df_v = df[valid]
    half_df = 0.5 * df_v
    e = np.log(s2_v) - digamma(half_df) + np.log(half_df)
    e_mean = float(np.mean(e))
    v_excess = float(np.var(e, ddof=1) - np.mean(polygamma(1, half_df)))
    if not np.isfinite(v_excess) or v_excess <= 1e-12:
        return float("inf"), float(np.exp(e_mean))

    # Solve trigamma(x) = v_excess for x = d0 / 2 > 0 (strictly decreasing on (0, inf)).
    lo, hi = 1e-6, 1e6
    if v_excess >= float(polygamma(1, lo)):
        x_star = lo
    elif v_excess <= float(polygamma(1, hi)):
        return float("inf"), float(np.exp(e_mean))
    else:
        x_star = float(brentq(lambda x: float(polygamma(1, x)) - v_excess, lo, hi, xtol=1e-10, maxiter=64))
    d0 = 2.0 * x_star
    s0_sq = float(np.exp(e_mean + float(digamma(x_star)) - math.log(x_star)))
    return d0, s0_sq


def _smyth_eb_treat_from_stats(
    lfc: np.ndarray,
    s2: np.ndarray,
    df: np.ndarray,
    v_unscaled: np.ndarray,
    *,
    delta: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, np.ndarray]:
    """Apply Smyth (2004) EB variance moderation and McCarthy & Smyth (2009) ``limma::treat``."""
    delta_f = float(delta)
    n_feat = lfc.shape[0]
    d0, s0_sq = _fit_smyth_eb_prior(s2, df)
    t_stat = np.full(n_feat, np.nan, dtype=np.float64)
    pvalue = np.full(n_feat, np.nan, dtype=np.float64)
    se_out = np.full(n_feat, np.nan, dtype=np.float64)

    ok_idx = np.flatnonzero(np.isfinite(lfc) & np.isfinite(s2) & np.isfinite(df) & (df > 0) & np.isfinite(v_unscaled))
    if ok_idx.size:
        lfc_o = lfc[ok_idx]
        s2_o = s2[ok_idx]
        df_o = df[ok_idx]
        v_o = np.maximum(v_unscaled[ok_idx], 0.0)
        if np.isinf(d0) and np.isfinite(s0_sq) and s0_sq > 0:
            s2_post = np.full_like(s2_o, s0_sq)
            se = np.sqrt(np.maximum(s2_post, 1e-12) * v_o)
            t_o = np.where((lfc_o == 0.0) & (s2_o == 0.0), 0.0, lfc_o / se)
            if delta_f > 0.0:
                abs_lfc = np.abs(lfc_o)
                t_right = (abs_lfc - delta_f) / se
                t_left = (abs_lfc + delta_f) / se
                p_o = np.minimum(1.0, scipy_norm.sf(t_right) + scipy_norm.sf(t_left))
            else:
                p_o = 2.0 * scipy_norm.sf(np.abs(t_o))
        else:
            if d0 > 0.0 and np.isfinite(s0_sq):
                s2_post = (d0 * s0_sq + df_o * s2_o) / (d0 + df_o)
                df_post = d0 + df_o
            else:
                s2_post = s2_o
                df_post = df_o
            se = np.sqrt(np.maximum(s2_post, 1e-12) * v_o)
            t_o = np.where((lfc_o == 0.0) & (s2_post <= 1e-12), 0.0, lfc_o / se)
            if delta_f > 0.0:
                abs_lfc = np.abs(lfc_o)
                t_right = (abs_lfc - delta_f) / se
                t_left = (abs_lfc + delta_f) / se
                p_o = np.minimum(1.0, scipy_t.sf(t_right, df=df_post) + scipy_t.sf(t_left, df=df_post))
            else:
                p_o = 2.0 * scipy_t.sf(np.abs(t_o), df=df_post)
        t_stat[ok_idx] = t_o
        pvalue[ok_idx] = np.clip(p_o, 0.0, 1.0)
        se_out[ok_idx] = se
    return lfc, t_stat, pvalue, d0, s0_sq, se_out


def _compute_eb_moderated_t_glm(
    y_mat: np.ndarray,
    design: np.ndarray,
    contrast: np.ndarray,
    *,
    excluded_mask: np.ndarray | None = None,
    delta: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, np.ndarray]:
    """General donor OLS ``Y = X B`` + Smyth (2004) / ``limma::treat`` contrast ``c^T B``.

    Handles arbitrary multi-covariate and continuous donor designs with exact estimability
    checks and per-feature NaN-masked column pruning (for partial panels or admissibility).
    Matches :func:`_compute_eb_moderated_t_core` to ``<1e-14`` on 2-group and paired designs.
    """
    if not np.isfinite(delta) or float(delta) < 0.0:
        raise ValueError(f"delta must be finite and >= 0; got {delta!r}.")
    Y = np.asarray(y_mat, dtype=np.float64)
    X = np.asarray(design, dtype=np.float64)
    c = np.asarray(contrast, dtype=np.float64).reshape(-1)
    n_obs, n_feat = Y.shape
    if X.shape[0] != n_obs or X.shape[1] != c.size:
        raise ValueError(f"Incompatible shapes: Y={Y.shape}, X={X.shape}, contrast={c.shape}.")
    excl = np.zeros(n_feat, dtype=bool) if excluded_mask is None else np.asarray(excluded_mask, dtype=bool)

    lfc = np.full(n_feat, np.nan, dtype=np.float64)
    df = np.full(n_feat, np.nan, dtype=np.float64)
    s2 = np.full(n_feat, np.nan, dtype=np.float64)
    v_unscaled = np.full(n_feat, np.nan, dtype=np.float64)

    c_norm = float(np.linalg.norm(c))
    if c_norm <= 1e-12:
        return _smyth_eb_treat_from_stats(lfc, s2, df, v_unscaled, delta=delta)

    active_idx = np.flatnonzero(~excl)
    if active_idx.size == 0:
        return _smyth_eb_treat_from_stats(lfc, s2, df, v_unscaled, delta=delta)

    def _fit_design_subset(X_sub: np.ndarray, c_sub: np.ndarray) -> tuple[bool, float, np.ndarray, float]:
        keep_cols = np.linalg.norm(X_sub, axis=0) > 1e-12
        if not np.allclose(c_sub[~keep_cols], 0.0, atol=1e-12):
            return False, 0.0, np.zeros(0), float("nan")
        X_k = X_sub[:, keep_cols]
        c_k = c_sub[keep_cols]
        if X_k.size == 0:
            return False, 0.0, np.zeros(0), float("nan")
        rank = int(np.linalg.matrix_rank(X_k))
        df_sub = float(X_k.shape[0] - rank)
        if df_sub <= 0.0:
            return False, 0.0, np.zeros(0), float("nan")
        X_pinv = np.linalg.pinv(X_k)
        # Contrast c_k is estimable iff it lies in the row space of X_k: ||c_k - X_k^+ X_k c_k|| == 0
        proj_c = X_pinv @ (X_k @ c_k)
        if float(np.linalg.norm(c_k - proj_c)) > 1e-7 * max(float(np.linalg.norm(c_k)), 1e-12):
            return False, 0.0, np.zeros(0), float("nan")
        g_pinv = X_pinv @ X_pinv.T
        v_val = float(c_k @ g_pinv @ c_k)
        if not np.isfinite(v_val) or v_val <= 0.0:
            return False, 0.0, np.zeros(0), float("nan")
        return True, df_sub, X_pinv, v_val

    y_act = Y[:, active_idx]
    fin_act = np.isfinite(y_act)
    full_cols_rel = np.flatnonzero(fin_act.all(axis=0))
    if full_cols_rel.size > 0:
        ok_full, df_full, X_pinv_full, v_full = _fit_design_subset(X, c)
        if ok_full:
            keep_cols = np.linalg.norm(X, axis=0) > 1e-12
            X_k = X[:, keep_cols]
            c_k = c[keep_cols]
            y_full = y_act[:, full_cols_rel]
            B_full = X_pinv_full @ y_full
            resid_full = y_full - X_k @ B_full
            orig_idx = active_idx[full_cols_rel]
            lfc[orig_idx] = c_k @ B_full
            df[orig_idx] = df_full
            s2[orig_idx] = np.sum(resid_full * resid_full, axis=0) / df_full
            v_unscaled[orig_idx] = v_full

    # Group partial-NaN columns by identical finite-row mask so pinv(X_sub) runs once per panel pattern.
    partial_cols_rel = np.flatnonzero(~fin_act.all(axis=0))
    if partial_cols_rel.size > 0:
        mask_groups: dict[bytes, tuple[np.ndarray, list[int]]] = {}
        for rel_j in partial_cols_rel:
            ok_r = fin_act[:, rel_j]
            if int(ok_r.sum()) < 2:
                continue
            key = ok_r.tobytes()
            if key not in mask_groups:
                mask_groups[key] = (ok_r, [])
            mask_groups[key][1].append(int(rel_j))
        for ok_r, rel_list in mask_groups.values():
            X_sub = X[ok_r]
            ok_sub, df_sub, X_pinv_sub, v_sub = _fit_design_subset(X_sub, c)
            if not ok_sub:
                continue
            keep_cols = np.linalg.norm(X_sub, axis=0) > 1e-12
            X_k = X_sub[:, keep_cols]
            c_k = c[keep_cols]
            rel_arr = np.asarray(rel_list, dtype=np.int64)
            orig_idx = active_idx[rel_arr]
            y_sub = y_act[np.ix_(ok_r, rel_arr)]
            b_sub = X_pinv_sub @ y_sub
            r_sub = y_sub - X_k @ b_sub
            lfc[orig_idx] = c_k @ b_sub
            df[orig_idx] = df_sub
            s2[orig_idx] = np.sum(r_sub * r_sub, axis=0) / df_sub
            v_unscaled[orig_idx] = v_sub

    return _smyth_eb_treat_from_stats(lfc, s2, df, v_unscaled, delta=delta)


def _compute_eb_moderated_t_core(
    y1: np.ndarray,
    y2: np.ndarray,
    *,
    excluded_mask: np.ndarray | None = None,
    paired: bool = False,
    delta: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, np.ndarray]:
    """Core Smyth (2004) / McCarthy & Smyth (2009) EB moderated t-test returning ``se`` as well."""
    if not np.isfinite(delta) or delta < 0.0:
        raise ValueError(f"delta must be finite and >= 0; got {delta!r}.")
    n_feat = y1.shape[1]
    excl = np.zeros(n_feat, dtype=bool) if excluded_mask is None else np.asarray(excluded_mask, dtype=bool)
    lfc = np.full(n_feat, np.nan, dtype=np.float64)
    df = np.full(n_feat, np.nan, dtype=np.float64)
    s2 = np.full(n_feat, np.nan, dtype=np.float64)
    v_unscaled = np.full(n_feat, np.nan, dtype=np.float64)

    if paired:
        diff = y1 - y2
        fin = np.isfinite(diff)
        n_j = fin.sum(axis=0)
        ok = (~excl) & (n_j >= 2)
        if ok.any():
            d_ok = diff[:, ok]
            f_ok = fin[:, ok]
            cnt = n_j[ok].astype(np.float64)
            mean_d = np.where(f_ok, d_ok, 0.0).sum(axis=0) / cnt
            resid = np.where(f_ok, d_ok - mean_d[None, :], 0.0)
            df_ok = cnt - 1.0
            lfc[ok] = mean_d
            df[ok] = df_ok
            s2[ok] = np.sum(resid * resid, axis=0) / df_ok
            v_unscaled[ok] = 1.0 / cnt
    else:
        f1 = np.isfinite(y1)
        f2 = np.isfinite(y2)
        n1_j = f1.sum(axis=0)
        n2_j = f2.sum(axis=0)
        ok = (~excl) & (n1_j >= 2) & (n2_j >= 2)
        if ok.any():
            y1_ok = y1[:, ok]
            y2_ok = y2[:, ok]
            f1_ok = f1[:, ok]
            f2_ok = f2[:, ok]
            c1 = n1_j[ok].astype(np.float64)
            c2 = n2_j[ok].astype(np.float64)
            m1 = np.where(f1_ok, y1_ok, 0.0).sum(axis=0) / c1
            m2 = np.where(f2_ok, y2_ok, 0.0).sum(axis=0) / c2
            r1 = np.where(f1_ok, y1_ok - m1[None, :], 0.0)
            r2 = np.where(f2_ok, y2_ok - m2[None, :], 0.0)
            df_ok = c1 + c2 - 2.0
            lfc[ok] = m1 - m2
            df[ok] = df_ok
            s2[ok] = (np.sum(r1 * r1, axis=0) + np.sum(r2 * r2, axis=0)) / df_ok
            v_unscaled[ok] = (1.0 / c1) + (1.0 / c2)

    return _smyth_eb_treat_from_stats(lfc, s2, df, v_unscaled, delta=delta)


def _compute_eb_moderated_t_arrays(
    y1: np.ndarray,
    y2: np.ndarray,
    *,
    excluded_mask: np.ndarray | None = None,
    paired: bool = False,
    delta: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Compute Empirical-Bayes moderated t-statistics and ``limma::treat`` p-values on log2 matrices.

    When ``delta == 0.0``, implements the exact Smyth (2004) moderated t-test. When
    ``delta > 0.0``, implements the exact McCarthy & Smyth (2009) ``limma::treat``
    composite-null test (``H0: |LFC| <= delta``). Returns ``(lfc, t_stat, pvalue, d0, s0_sq)``.
    """
    lfc, t_stat, pvalue, d0, s0_sq, _ = _compute_eb_moderated_t_core(
        y1,
        y2,
        excluded_mask=excluded_mask,
        paired=paired,
        delta=delta,
    )
    return lfc, t_stat, pvalue, d0, s0_sq


def _dirichlet_bootstrap_de_table(
    g1_mat: np.ndarray,
    g2_mat: np.ndarray,
    feature_names: Sequence[str],
    *,
    n_bootstrap: int,
    delta: float,
    fdr_target: float,
    pseudocount: float,
    rng: np.random.Generator,
    excluded_mask: np.ndarray | None = None,
    low_expr_mask: np.ndarray | None = None,
    paired: bool = False,
    glm_design: np.ndarray | None = None,
    glm_contrast: np.ndarray | None = None,
    sort: bool = True,
) -> pd.DataFrame:
    """Donor-level Dirichlet Bayesian bootstrap + Empirical-Bayes moderated t-test DE table.

    ``excluded_mask`` marks collapsed/switched-off features (masked to ``NaN`` across all
    effect and inference columns). ``low_expr_mask`` marks group-blind independently filtered
    low-expression features (excluded from the Smyth EB variance prior and multiple testing
    so ``eb_pvalue``/``eb_fdr`` are ``NaN`` and ``is_de_eb``/``is_de_fdr`` are ``False``,
    while keeping point-estimate ``lfc_mean`` and group means visible for inspection).
    When ``glm_design`` and ``glm_contrast`` are provided, computes covariate-adjusted donor
    OLS Empirical-Bayes moderated t / ``limma::treat`` statistics via
    :func:`_compute_eb_moderated_t_glm`.
    """
    n1, n_feat = g1_mat.shape
    n2 = g2_mat.shape[0]
    if n1 < 2 or n2 < 2:
        raise ValueError(
            f"Donor-bootstrapped differential_expression requires >= 2 donors per group; got n1={n1}, n2={n2}."
        )

    excl = np.zeros(n_feat, dtype=bool) if excluded_mask is None else np.asarray(excluded_mask, dtype=bool).copy()
    low_excl = np.zeros(n_feat, dtype=bool) if low_expr_mask is None else np.asarray(low_expr_mask, dtype=bool).copy()
    eb_excl = excl | low_excl
    lfc_mean = np.full(n_feat, np.nan, dtype=np.float64)
    lfc_median = np.full(n_feat, np.nan, dtype=np.float64)
    lfc_sd = np.full(n_feat, np.nan, dtype=np.float64)
    prob_up = np.full(n_feat, np.nan, dtype=np.float64)
    prob_down = np.full(n_feat, np.nan, dtype=np.float64)
    prob_de = np.full(n_feat, np.nan, dtype=np.float64)
    bayes_factor = np.full(n_feat, np.nan, dtype=np.float64)
    group1_mean = np.full(n_feat, np.nan, dtype=np.float64)
    group2_mean = np.full(n_feat, np.nan, dtype=np.float64)

    all_finite = np.isfinite(g1_mat).all() and np.isfinite(g2_mat).all()
    if all_finite:
        if paired:
            w = rng.dirichlet(np.ones(n1, dtype=np.float64), size=n_bootstrap)
            per_donor_lfc = np.log2((g1_mat + pseudocount) / (g2_mat + pseudocount))
            lfc_boot = w @ per_donor_lfc
        else:
            w1 = rng.dirichlet(np.ones(n1, dtype=np.float64), size=n_bootstrap)
            w2 = rng.dirichlet(np.ones(n2, dtype=np.float64), size=n_bootstrap)
            m1 = w1 @ g1_mat
            m2 = w2 @ g2_mat
            lfc_boot = np.log2((m1 + pseudocount) / (m2 + pseudocount))

        lfc_mean = np.mean(lfc_boot, axis=0)
        lfc_median = np.median(lfc_boot, axis=0)
        lfc_sd = np.std(lfc_boot, axis=0, ddof=1)
        prob_up = np.mean(lfc_boot > delta, axis=0)
        prob_down = np.mean(lfc_boot < -delta, axis=0)
        if delta > 0.0:
            # Directional posterior probability avoids summing opposite tails on noisy zero-centered nulls.
            prob_de = np.maximum(prob_up, prob_down)
        else:
            # Directional posterior evidence when delta == 0 (0 at exact null, 1 at pure separation)
            prob_de = np.maximum(0.0, 2.0 * np.maximum(prob_up, prob_down) - 1.0)
        prob_not_de = np.clip(1.0 - prob_de, 1e-12, 1.0)
        bayes_factor = np.log(np.clip(prob_de, 1e-12, 1.0) / prob_not_de)
        group1_mean = g1_mat.mean(axis=0)
        group2_mean = g2_mat.mean(axis=0)
    else:
        for j in range(n_feat):
            v1 = g1_mat[:, j]
            v2 = g2_mat[:, j]
            f1 = np.isfinite(v1)
            f2 = np.isfinite(v2)
            if f1.any():
                group1_mean[j] = float(np.mean(v1[f1]))
            if f2.any():
                group2_mean[j] = float(np.mean(v2[f2]))
            if paired:
                both = f1 & f2
                if int(both.sum()) < 2:
                    continue
                w = rng.dirichlet(np.ones(int(both.sum()), dtype=np.float64), size=n_bootstrap)
                lfc_b = w @ np.log2((v1[both] + pseudocount) / (v2[both] + pseudocount))
            else:
                v1_f = v1[f1]
                v2_f = v2[f2]
                if v1_f.size < 2 or v2_f.size < 2:
                    continue
                w1 = rng.dirichlet(np.ones(v1_f.size, dtype=np.float64), size=n_bootstrap)
                w2 = rng.dirichlet(np.ones(v2_f.size, dtype=np.float64), size=n_bootstrap)
                lfc_b = np.log2((w1 @ v1_f + pseudocount) / (w2 @ v2_f + pseudocount))
            lfc_mean[j] = float(np.mean(lfc_b))
            lfc_median[j] = float(np.median(lfc_b))
            lfc_sd[j] = float(np.std(lfc_b, ddof=1))
            p_up = float(np.mean(lfc_b > delta))
            p_dn = float(np.mean(lfc_b < -delta))
            prob_up[j] = p_up
            prob_down[j] = p_dn
            p_de = max(p_up, p_dn) if delta > 0.0 else max(0.0, 2.0 * max(p_up, p_dn) - 1.0)
            prob_de[j] = p_de
            bayes_factor[j] = float(np.log(max(p_de, 1e-12) / max(1.0 - p_de, 1e-12)))

    # Empirical-Bayes moderated t-test (Smyth 2004 / McCarthy & Smyth 2009 limma::treat) across donor log2 means.
    with np.errstate(invalid="ignore"):
        y1 = np.where(np.isfinite(g1_mat), np.log2(g1_mat + pseudocount), np.nan)
        y2 = np.where(np.isfinite(g2_mat), np.log2(g2_mat + pseudocount), np.nan)
    if glm_design is not None and glm_contrast is not None:
        y_all = np.vstack([y1, y2])
        eb_lfc, eb_t, eb_p, eb_d0, eb_s0_sq, _ = _compute_eb_moderated_t_glm(
            y_all,
            glm_design,
            glm_contrast,
            excluded_mask=eb_excl,
            delta=delta,
        )
    else:
        eb_lfc, eb_t, eb_p, eb_d0, eb_s0_sq = _compute_eb_moderated_t_arrays(
            y1,
            y2,
            excluded_mask=eb_excl,
            paired=paired,
            delta=delta,
        )
    eb_fdr = _benjamini_hochberg(eb_p)
    is_de_eb = (eb_fdr <= fdr_target) & (np.abs(eb_lfc) >= delta) if delta > 0.0 else (eb_fdr <= fdr_target)
    is_de_eb = np.where(np.isfinite(eb_fdr) & (~eb_excl), is_de_eb, False)

    df = pd.DataFrame(
        {
            "lfc_mean": lfc_mean,
            "lfc_median": lfc_median,
            "lfc_sd": lfc_sd,
            "prob_up": prob_up,
            "prob_down": prob_down,
            "prob_de": prob_de,
            "bayes_factor": bayes_factor,
            "group1_mean": group1_mean,
            "group2_mean": group2_mean,
            "excluded_switched_off": excl,
            "excluded_low_expression": low_excl,
            "eb_lfc": eb_lfc,
            "eb_t_stat": eb_t,
            "eb_pvalue": eb_p,
            "eb_fdr": eb_fdr,
            "is_de_eb": is_de_eb,
        },
        index=pd.Index(feature_names, name="feature"),
    )

    # Mask excluded switched-off proteins before expected FDP ranking
    if excl.any():
        for col in (
            "lfc_mean",
            "lfc_median",
            "lfc_sd",
            "prob_up",
            "prob_down",
            "prob_de",
            "bayes_factor",
            "eb_lfc",
            "eb_t_stat",
            "eb_pvalue",
            "eb_fdr",
        ):
            df.loc[excl, col] = np.nan
        df.loc[excl, "is_de_eb"] = False

    # Expected FDP (Newton et al. / scVI Bayesian FDR) separately within this modality,
    # assigning every tie group of equal prob_de the FDP at the end of the tie group so
    # identical features never split arbitrarily by column index.
    valid_idx = np.flatnonzero(~eb_excl & np.isfinite(prob_de))
    expected_fdr = np.full(n_feat, np.nan, dtype=np.float64)
    is_de_fdr = np.zeros(n_feat, dtype=bool)
    if valid_idx.size > 0:
        valid_prob = prob_de[valid_idx]
        order = np.argsort(-valid_prob, kind="mergesort")
        sorted_prob = valid_prob[order]
        sorted_pep = 1.0 - sorted_prob
        cum_fdr = np.cumsum(sorted_pep) / np.arange(1, valid_idx.size + 1, dtype=np.float64)
        # Propagate the tie-group end value across all elements with identical prob_de
        n_v = valid_idx.size
        pos = 0
        while pos < n_v:
            end = pos + 1
            while end < n_v and sorted_prob[end] == sorted_prob[pos]:
                end += 1
            cum_fdr[pos:end] = cum_fdr[end - 1]
            pos = end
        # Ensure monotonicity in rank order
        cum_fdr = np.minimum.accumulate(cum_fdr[::-1])[::-1]
        ordered_orig = valid_idx[order]
        expected_fdr[ordered_orig] = cum_fdr
        is_de_fdr[ordered_orig] = cum_fdr <= fdr_target

    df["expected_fdr"] = expected_fdr
    df["is_de_fdr"] = is_de_fdr
    df.attrs["eb_prior_df"] = float(eb_d0)
    df.attrs["eb_prior_var"] = float(eb_s0_sq)
    return _sort_de_table(df) if sort else df


def _sort_de_table(df: pd.DataFrame) -> pd.DataFrame:
    """Order a DE table: kept features first, then by ``eb_pvalue`` ascending and ``|eb_lfc|`` descending."""
    df = df.copy()
    excl_any = df["excluded_switched_off"].astype(bool)
    if "excluded_low_expression" in df.columns:
        excl_any = excl_any | df["excluded_low_expression"].astype(bool)
    df["_excl_sort"] = excl_any
    if "eb_pvalue" in df.columns:
        lfc_col = "eb_lfc" if "eb_lfc" in df.columns else "lfc_mean"
        df["_abs_lfc"] = df[lfc_col].abs()
        return df.sort_values(
            by=["_excl_sort", "eb_pvalue", "_abs_lfc"],
            ascending=[True, True, False],
            na_position="last",
            kind="mergesort",
        ).drop(columns=["_abs_lfc", "_excl_sort"])
    df["_abs_lfc"] = df["lfc_mean"].abs()
    return df.sort_values(
        by=["_excl_sort", "prob_de", "_abs_lfc"],
        ascending=[True, False, False],
        na_position="last",
        kind="mergesort",
    ).drop(columns=["_abs_lfc", "_excl_sort"])


def _benjamini_hochberg(pvalues: np.ndarray) -> np.ndarray:
    """BH-adjusted p-values over the finite entries of ``pvalues``; NaN stays NaN."""
    out = np.full(pvalues.shape, np.nan, dtype=np.float64)
    finite = np.flatnonzero(np.isfinite(pvalues))
    if finite.size:
        order = finite[np.argsort(pvalues[finite], kind="mergesort")]
        ranked = pvalues[order] * finite.size / np.arange(1, finite.size + 1)
        out[order] = np.minimum(np.minimum.accumulate(ranked[::-1])[::-1], 1.0)
    return out


def _donor_label_permutations(n1: int, n2: int, n_permutations: int, rng: np.random.Generator) -> tuple[list, bool]:
    """Group-1 donor positions for each relabelling, and whether they enumerate every split.

    With at most ``n_permutations`` distinct splits all are returned (the observed one first);
    otherwise ``n_permutations`` random splits are drawn. With equal group sizes a split and
    its mirror image give the same ``|stat|``, so only one of the two is listed.
    """
    n = n1 + n2
    if math.comb(n, n1) // (2 if n1 == n2 else 1) <= n_permutations:
        observed = tuple(range(n1))
        splits = [observed] + [
            c for c in itertools.combinations(range(n), n1) if c != observed and (n1 != n2 or c[0] == 0)
        ]
        return [np.asarray(c, dtype=np.int64) for c in splits], True
    return [np.sort(rng.permutation(n)[:n1]) for _ in range(n_permutations)], False


def _paired_sign_permutations(
    n_donors: int, n_permutations: int, rng: np.random.Generator
) -> tuple[list[np.ndarray], bool]:
    """Sign-flip vectors for paired within-donor permutations (first element fixed to +1 for two-sided symmetry)."""
    n_distinct = 1 << max(n_donors - 1, 0)
    if n_distinct <= n_permutations:
        obs = np.ones(n_donors, dtype=np.float64)
        flips = [obs]
        for bits in itertools.product((1.0, -1.0), repeat=n_donors - 1):
            if all(b == 1.0 for b in bits):
                continue
            flips.append(np.asarray((1.0, *bits), dtype=np.float64))
        return flips, True
    flips = []
    for _ in range(n_permutations):
        s = rng.choice(np.array([-1.0, 1.0]), size=n_donors)
        s[0] = 1.0
        flips.append(s)
    return flips, False


def _permutation_calibration(
    mat: np.ndarray,
    n1: int,
    observed: pd.DataFrame,
    *,
    n_permutations: int,
    n_bootstrap: int,
    delta: float,
    fdr_target: float,
    pseudocount: float,
    rng: np.random.Generator,
    excluded_mask: np.ndarray | None,
    paired: bool = False,
) -> tuple[pd.DataFrame, int, bool]:
    """Fast vectorized donor-label permutation p-values for EB moderated t / composite-null ``limma::treat``.

    When ``delta == 0.0``, permutes ``|eb_t_stat|`` under the point null ``H0: LFC == 0``.
    When ``delta > 0.0``, tests the composite null ``H0: |LFC| <= delta`` by boundary-shifting
    group 1 toward group 2 by ``sign(lfc_obs) * delta`` (leaving within-group variances and
    moderated SEs unchanged so group 1 and group 2 are exchangeable at the ``|LFC| == delta``
    boundary) and permuting the directional treat statistic ``(|lfc_obs| - delta) / se_mod``
    against ``|t_perm_shifted|``. This eliminates the 50% boundary false-positive rate of
    point-null permutations with post-hoc ``|eb_lfc| >= delta`` filtering.

    ``observed`` is the unsorted table of the observed split. A split whose statistic is NaN
    for a feature (too few measured donors in a group) does not count for that feature.
    Falls back to bootstrap ``prob_de`` if ``eb_t_stat`` is absent from ``observed``.
    """
    n_total_rows, n_feat = mat.shape
    use_eb = "eb_t_stat" in observed.columns
    if use_eb:
        with np.errstate(invalid="ignore"):
            y_all = np.where(np.isfinite(mat), np.log2(mat + pseudocount), np.nan)
        delta_f = float(delta)
        n2 = n_total_rows - n1
        if delta_f > 0.0:
            obs_lfc, obs_t, _, _, _, obs_se = _compute_eb_moderated_t_core(
                y_all[:n1],
                y_all[n1:],
                excluded_mask=excluded_mask,
                paired=paired,
                delta=0.0,
            )
            obs_fin = np.isfinite(obs_t) & np.isfinite(obs_se) & np.isfinite(obs_lfc)
            sgn_obs = np.where(np.isfinite(obs_lfc) & (obs_lfc < 0.0), -1.0, 1.0)
            # Shift group 1 by clip(obs_lfc, -delta, delta): features with |obs_lfc| > delta
            # sit at the active composite-null boundary (|LFC| == delta), while features inside
            # the null (|obs_lfc| <= delta) are zero-centered so they do not inject artificial
            # between-group variance into the EB prior (d0, s0_sq) across permutations.
            shift = np.where(np.isfinite(obs_lfc), np.clip(obs_lfc, -delta_f, delta_f), 0.0)
            y_perm = y_all.copy()
            y_perm[:n1] = y_all[:n1] - shift[None, :]
            t_right_obs = np.where(obs_fin, (np.abs(obs_lfc) - delta_f) / obs_se, np.nan)
            t_left_obs = np.where(obs_fin, (np.abs(obs_lfc) + delta_f) / obs_se, np.nan)
            mirror_folded = paired or (n1 == n2)

            n_ext_r = np.zeros(n_feat, dtype=np.float64)
            n_ext_l = np.zeros(n_feat, dtype=np.float64)
            n_valid = np.zeros(n_feat, dtype=np.float64)
            if paired:
                y_diff = y_perm[:n1] - y_perm[n1:]
                flips, exact = _paired_sign_permutations(n1, n_permutations, rng)
                iter_flips = flips[1:] if exact else flips
                zeros_ref = np.zeros_like(y_diff)
                for sgn in iter_flips:
                    _, perm_t, _, _, _ = _compute_eb_moderated_t_arrays(
                        y_diff * sgn[:, None],
                        zeros_ref,
                        excluded_mask=excluded_mask,
                        paired=True,
                        delta=0.0,
                    )
                    fin = np.isfinite(perm_t)
                    st = sgn_obs * perm_t
                    n_ext_r += fin & (st >= t_right_obs - 1e-12)
                    n_ext_r += fin & (-st >= t_right_obs - 1e-12)
                    n_ext_l += fin & (st >= t_left_obs - 1e-12)
                    n_ext_l += fin & (-st >= t_left_obs - 1e-12)
                    n_valid += 2.0 * fin
                n_done = len(flips)
            else:
                splits, exact = _donor_label_permutations(n1, n2, n_permutations, rng)
                iter_splits = splits[1:] if exact else splits
                for g1 in iter_splits:
                    in1 = np.zeros(n_total_rows, dtype=bool)
                    in1[g1] = True
                    _, perm_t, _, _, _ = _compute_eb_moderated_t_arrays(
                        y_perm[in1],
                        y_perm[~in1],
                        excluded_mask=excluded_mask,
                        paired=False,
                        delta=0.0,
                    )
                    fin = np.isfinite(perm_t)
                    st = sgn_obs * perm_t
                    if mirror_folded:
                        n_ext_r += fin & (st >= t_right_obs - 1e-12)
                        n_ext_r += fin & (-st >= t_right_obs - 1e-12)
                        n_ext_l += fin & (st >= t_left_obs - 1e-12)
                        n_ext_l += fin & (-st >= t_left_obs - 1e-12)
                        n_valid += 2.0 * fin
                    else:
                        n_ext_r += fin & (st >= t_right_obs - 1e-12)
                        n_ext_l += fin & (-st >= t_left_obs - 1e-12)
                        n_valid += fin
                n_done = len(splits)

            if mirror_folded:
                obs_r = (t_right_obs >= t_right_obs - 1e-12).astype(np.float64) + (
                    -t_right_obs >= t_right_obs - 1e-12
                ).astype(np.float64)
                obs_l = (t_right_obs >= t_left_obs - 1e-12).astype(np.float64) + (
                    -t_right_obs >= t_left_obs - 1e-12
                ).astype(np.float64)
                denom = n_valid + 2.0
            else:
                obs_r = np.ones(n_feat, dtype=np.float64)
                obs_l = (-t_right_obs >= t_left_obs - 1e-12).astype(np.float64)
                denom = n_valid + 1.0
            pvalues = np.where(obs_fin, np.minimum(1.0, (n_ext_r + obs_r + n_ext_l + obs_l) / denom), np.nan)
            fdr = _benjamini_hochberg(pvalues)
            is_de_perm = np.where(np.isfinite(fdr), (fdr <= fdr_target) & (t_right_obs > 0.0), False)
            frame = pd.DataFrame(
                {"permutation_pvalue": pvalues, "permutation_fdr": fdr, "is_de_permutation": is_de_perm},
                index=observed.index,
            )
            return frame, n_done, exact

        obs_stat = np.abs(observed["eb_t_stat"].to_numpy(dtype=np.float64))
        n_extreme = np.zeros(n_feat, dtype=np.float64)
        n_valid = np.zeros(n_feat, dtype=np.float64)
        if paired:
            y_diff = y_all[:n1] - y_all[n1:]
            flips, exact = _paired_sign_permutations(n1, n_permutations, rng)
            iter_flips = flips[1:] if exact else flips
            zeros_ref = np.zeros_like(y_diff)
            for sgn in iter_flips:
                _, perm_t, _, _, _ = _compute_eb_moderated_t_arrays(
                    y_diff * sgn[:, None],
                    zeros_ref,
                    excluded_mask=excluded_mask,
                    paired=True,
                    delta=0.0,
                )
                p_abs = np.abs(perm_t)
                fin = np.isfinite(p_abs)
                n_extreme += fin & (p_abs >= obs_stat - 1e-12)
                n_valid += fin
            n_done = len(flips)
        else:
            splits, exact = _donor_label_permutations(n1, n2, n_permutations, rng)
            iter_splits = splits[1:] if exact else splits
            for g1 in iter_splits:
                in1 = np.zeros(n_total_rows, dtype=bool)
                in1[g1] = True
                _, perm_t, _, _, _ = _compute_eb_moderated_t_arrays(
                    y_all[in1],
                    y_all[~in1],
                    excluded_mask=excluded_mask,
                    paired=False,
                    delta=0.0,
                )
                p_abs = np.abs(perm_t)
                fin = np.isfinite(p_abs)
                n_extreme += fin & (p_abs >= obs_stat - 1e-12)
                n_valid += fin
            n_done = len(splits)
        pvalues = np.where(np.isfinite(obs_stat), (n_extreme + 1.0) / (n_valid + 1.0), np.nan)
        fdr = _benjamini_hochberg(pvalues)
        is_de_perm = np.where(np.isfinite(fdr), fdr <= fdr_target, False)
        frame = pd.DataFrame(
            {"permutation_pvalue": pvalues, "permutation_fdr": fdr, "is_de_permutation": is_de_perm},
            index=observed.index,
        )
        return frame, n_done, exact

    # Legacy fallback when observed lacks eb_t_stat
    names = [str(i) for i in range(n_feat)]
    splits, exact = _donor_label_permutations(n1, n_total_rows - n1, n_permutations, rng)
    obs_prob = observed["prob_de"].to_numpy(dtype=np.float64)
    obs_abs = observed["lfc_mean"].abs().to_numpy(dtype=np.float64)
    n_extreme = np.zeros(n_feat, dtype=np.float64)
    n_valid = np.zeros(n_feat, dtype=np.float64)
    for g1 in splits if not exact else splits[1:]:
        in1 = np.zeros(n_total_rows, dtype=bool)
        in1[g1] = True
        perm = _dirichlet_bootstrap_de_table(
            mat[in1],
            mat[~in1],
            names,
            n_bootstrap=n_bootstrap,
            delta=delta,
            fdr_target=fdr_target,
            pseudocount=pseudocount,
            rng=rng,
            excluded_mask=excluded_mask,
            sort=False,
        )
        perm_prob = perm["prob_de"].to_numpy(dtype=np.float64)
        perm_abs = perm["lfc_mean"].abs().to_numpy(dtype=np.float64)
        n_extreme += (perm_prob > obs_prob) | ((perm_prob == obs_prob) & (perm_abs >= obs_abs))
        n_valid += np.isfinite(perm_prob)
    n_total = len(splits)
    pvalues = np.where(np.isfinite(obs_prob), (n_extreme + 1.0) / (n_valid + 1.0), np.nan)
    fdr = _benjamini_hochberg(pvalues)
    is_de_perm = (fdr <= fdr_target) & (obs_abs >= delta) if delta > 0.0 else (fdr <= fdr_target)
    is_de_perm = np.where(np.isfinite(fdr), is_de_perm, False)
    frame = pd.DataFrame(
        {"permutation_pvalue": pvalues, "permutation_fdr": fdr, "is_de_permutation": is_de_perm},
        index=observed.index,
    )
    return frame, n_total, exact


def _freedman_lane_glm_permutation_calibration(
    mat: np.ndarray,
    design: np.ndarray,
    contrast: np.ndarray,
    observed: pd.DataFrame,
    *,
    n_permutations: int,
    delta: float,
    fdr_target: float,
    pseudocount: float,
    rng: np.random.Generator,
    excluded_mask: np.ndarray | None,
) -> tuple[pd.DataFrame, int, bool]:
    """Freedman-Lane donor-residual permutation p-values for covariate-adjusted GLM EB-t / ``limma::treat``."""
    n_rows, n_feat = mat.shape
    with np.errstate(invalid="ignore"):
        y_all = np.where(np.isfinite(mat), np.log2(mat + pseudocount), np.nan)
    obs_lfc, obs_t, _, _, _, obs_se = _compute_eb_moderated_t_glm(
        y_all,
        design,
        contrast,
        excluded_mask=excluded_mask,
        delta=0.0,
    )
    obs_fin = np.isfinite(obs_t) & np.isfinite(obs_se) & np.isfinite(obs_lfc)
    delta_f = float(delta)

    # Reduced design X_null drops the column(s) carrying the tested contrast
    test_cols = np.flatnonzero(np.abs(contrast) > 1e-12)
    null_cols = [j for j in range(design.shape[1]) if j not in set(test_cols.tolist())]
    X_null = design[:, null_cols] if null_cols else np.ones((n_rows, 1), dtype=np.float64)
    X_null_pinv = np.linalg.pinv(X_null)

    # For delta > 0, shift out clip(obs_lfc, -delta, delta) along the tested predictor so
    # residuals are exchangeable at the |LFC| == delta boundary.
    y_work = y_all.copy()
    if delta_f > 0.0 and test_cols.size == 1:
        t_col = int(test_cols[0])
        c_scale = float(contrast[t_col])
        shift = np.where(np.isfinite(obs_lfc), np.clip(obs_lfc, -delta_f, delta_f) / c_scale, 0.0)
        y_work = y_all - design[:, t_col : t_col + 1] * shift[None, :]

    # Fit reduced model per feature (NaN-safe) to obtain fitted values and residuals
    y_hat_null = np.full_like(y_work, np.nan)
    resid_null = np.full_like(y_work, np.nan)
    fin_all = np.isfinite(y_work)
    full_cols = np.flatnonzero(fin_all.all(axis=0))
    if full_cols.size:
        b_null = X_null_pinv @ y_work[:, full_cols]
        y_hat_null[:, full_cols] = X_null @ b_null
        resid_null[:, full_cols] = y_work[:, full_cols] - y_hat_null[:, full_cols]
    for j in np.flatnonzero(~fin_all.all(axis=0)):
        ok = fin_all[:, j]
        if int(ok.sum()) > X_null.shape[1]:
            xn = X_null[ok]
            bh = np.linalg.pinv(xn) @ y_work[ok, j]
            yh = xn @ bh
            y_hat_null[ok, j] = yh
            resid_null[ok, j] = y_work[ok, j] - yh

    n_perm = int(n_permutations)
    if delta_f > 0.0:
        sgn_obs = np.where(np.isfinite(obs_lfc) & (obs_lfc < 0.0), -1.0, 1.0)
        t_right_obs = np.where(obs_fin, (np.abs(obs_lfc) - delta_f) / obs_se, np.nan)
        t_left_obs = np.where(obs_fin, (np.abs(obs_lfc) + delta_f) / obs_se, np.nan)
        n_ext_r = np.zeros(n_feat, dtype=np.float64)
        n_ext_l = np.zeros(n_feat, dtype=np.float64)
        n_valid = np.zeros(n_feat, dtype=np.float64)
        for _ in range(n_perm):
            perm = rng.permutation(n_rows)
            y_star = y_hat_null + resid_null[perm]
            _, perm_t, _, _, _, _ = _compute_eb_moderated_t_glm(
                y_star, design, contrast, excluded_mask=excluded_mask, delta=0.0
            )
            fin = np.isfinite(perm_t)
            st = sgn_obs * perm_t
            n_ext_r += fin & (st >= t_right_obs - 1e-12)
            n_ext_l += fin & (st >= t_left_obs - 1e-12)
            n_valid += fin
        obs_r = np.ones(n_feat, dtype=np.float64)
        obs_l = (-t_right_obs >= t_left_obs - 1e-12).astype(np.float64)
        pvalues = np.where(obs_fin, np.minimum(1.0, (n_ext_r + obs_r + n_ext_l + obs_l) / (n_valid + 1.0)), np.nan)
        fdr = _benjamini_hochberg(pvalues)
        is_de_perm = np.where(np.isfinite(fdr), (fdr <= fdr_target) & (t_right_obs > 0.0), False)
    else:
        obs_stat = np.abs(obs_t)
        n_extreme = np.zeros(n_feat, dtype=np.float64)
        n_valid = np.zeros(n_feat, dtype=np.float64)
        for _ in range(n_perm):
            perm = rng.permutation(n_rows)
            y_star = y_hat_null + resid_null[perm]
            _, perm_t, _, _, _, _ = _compute_eb_moderated_t_glm(
                y_star, design, contrast, excluded_mask=excluded_mask, delta=0.0
            )
            p_abs = np.abs(perm_t)
            fin = np.isfinite(p_abs)
            n_extreme += fin & (p_abs >= obs_stat - 1e-12)
            n_valid += fin
        pvalues = np.where(obs_fin, (n_extreme + 1.0) / (n_valid + 1.0), np.nan)
        fdr = _benjamini_hochberg(pvalues)
        is_de_perm = np.where(np.isfinite(fdr), fdr <= fdr_target, False)

    frame = pd.DataFrame(
        {"permutation_pvalue": pvalues, "permutation_fdr": fdr, "is_de_permutation": is_de_perm},
        index=observed.index,
    )
    return frame, n_perm, False


def _build_two_group_covariate_design(
    obs_df: pd.DataFrame,
    *,
    sample_key: str,
    donor_key: str | None,
    g1_names: Sequence[str],
    g2_names: Sequence[str],
    g1_units: Sequence[str],
    g2_units: Sequence[str],
    is_paired: bool,
    covariates: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Build donor-level design ``[intercept, group1_vs_group2, covariates (+ paired donor blocks)]``."""
    n1 = len(g1_units)
    n2 = len(g2_units)
    n_u = n1 + n2
    all_samples = [*[str(s) for s in g1_names], *[str(s) for s in g2_names]]
    cov_list = [str(c) for c in covariates]
    missing = [c for c in cov_list if c not in obs_df.columns]
    if missing:
        raise KeyError(f"Covariate column(s) {missing} are absent from adata.obs.")

    _, info = validate_sample_metadata(
        obs_df,
        sample_key=sample_key,
        covariate_keys=cov_list,
        sample_subset=all_samples,
    )
    info_str = info.copy()
    info_str.index = info_str.index.astype(str)

    # Collapse per-sample covariates onto (g1_units, g2_units) order
    def _unit_cov_table(s_names: Sequence[str], u_names: Sequence[str]) -> pd.DataFrame:
        if donor_key is None or donor_key == sample_key:
            return info_str.loc[[str(s) for s in s_names], cov_list].reset_index(drop=True)
        s2d = _sample_to_donor_map(obs_df, sample_key=sample_key, donor_key=donor_key, sample_names=s_names)
        rows = []
        for u in u_names:
            members = [str(s) for s in s_names if s2d[str(s)] == str(u)]
            sub = info_str.loc[members, cov_list]
            row_vals = {}
            for c in cov_list:
                if pd.api.types.is_numeric_dtype(sub[c]) and not pd.api.types.is_bool_dtype(sub[c]):
                    row_vals[c] = float(sub[c].mean())
                else:
                    uniq = list(dict.fromkeys(sub[c].astype(str).tolist()))
                    if len(uniq) > 1:
                        # Bridge donor spanning multiple batches/levels: encode multi-level combination
                        row_vals[c] = "__".join(sorted(uniq))
                    else:
                        row_vals[c] = uniq[0]
            rows.append(row_vals)
        return pd.DataFrame(rows)

    cov_df = pd.concat([_unit_cov_table(g1_names, g1_units), _unit_cov_table(g2_names, g2_units)], ignore_index=True)

    cols: list[np.ndarray] = [
        np.ones(n_u, dtype=np.float64),
        np.concatenate([np.ones(n1, dtype=np.float64), np.zeros(n2, dtype=np.float64)]),
    ]
    names: list[str] = ["intercept", "group1_vs_group2"]
    cur = np.column_stack(cols)
    cur_rank = int(np.linalg.matrix_rank(cur))

    if is_paired:
        for d_i in range(1, n1):
            d_col = np.zeros(n_u, dtype=np.float64)
            d_col[d_i] = 1.0
            d_col[n1 + d_i] = 1.0
            trial = np.column_stack([cur, d_col])
            rk = int(np.linalg.matrix_rank(trial))
            if rk > cur_rank:
                cols.append(d_col)
                names.append(f"donor[{g1_units[d_i]}]")
                cur = trial
                cur_rank = rk

    for c in cov_list:
        s = cov_df[c]
        cand: list[tuple[str, np.ndarray]] = []
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            vals = s.to_numpy(dtype=np.float64)
            if not np.isfinite(vals).all():
                raise ValueError(f"Covariate {c!r} contains non-finite values.")
            std = float(np.std(vals))
            if std > 1e-12:
                cand.append((c, (vals - float(np.mean(vals))) / std))
        else:
            vals_str = s.astype(str).to_numpy()
            levels = sorted(set(vals_str.tolist()))
            if len(levels) >= 2:
                for lv in levels[1:]:
                    cand.append((f"{c}[{lv}]", (vals_str == lv).astype(np.float64)))
        for cname, cvec in cand:
            trial = np.column_stack([cur, cvec])
            rk = int(np.linalg.matrix_rank(trial))
            if rk > cur_rank:
                cols.append(cvec)
                names.append(cname)
                cur = trial
                cur_rank = rk

    if n_u - cur_rank < 1:
        raise ValueError(
            f"Covariate-adjusted DE design has insufficient residual df (n_donors={n_u}, rank={cur_rank}). "
            "Reduce covariates or add donors."
        )
    contrast = np.zeros(cur.shape[1], dtype=np.float64)
    contrast[1] = 1.0
    return cur, contrast, names


def donor_bootstrapped_differential_expression(
    model: HDProVI,
    adata: AnnData | Any | None = None,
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
    admissibility: xr.DataArray | None = None,
    n_bootstrap: int = 500,
    delta: float = 0.5,
    fdr_target: float = 0.05,
    exclude_switched_off: bool = True,
    switched_off_proteins: Sequence[str] | None = None,
    batch_size: int = 256,
    library_size: float = 1e4,
    transform_batch: int | str | None = None,
    wt_decoder: WholeTranscriptomeDecoder | None = None,
    pseudocount: float | Literal["auto"] | None = None,
    protein_pseudocount: float = 0.5,
    normalize_size_factors: bool | Literal["auto"] = "auto",
    protein_mode: Literal["counterfactual", "native_posterior"] = "counterfactual",
    min_group_mean: float = 0.0,
    min_protein_mean: float = 1.0,
    min_protein_fg_prob: float = 0.05,
    random_state: int = 0,
    impute_unmeasured: bool = False,
    n_permutations: int = 0,
) -> dict[str, pd.DataFrame]:
    """Donor-level counterfactual DE for RNA and ambient-clean native protein (exploratory screening).

    Combines exact McCarthy & Smyth (2009) ``limma::treat`` composite-null Empirical-Bayes
    moderated t-testing (``H0: |LFC| <= delta`` when ``delta > 0``; exact Smyth 2004
    moderated t-test when ``delta == 0``) across donor log2 means (``eb_lfc``, ``eb_t_stat``,
    ``eb_pvalue``, ``eb_fdr``, ``is_de_eb``) with Dirichlet donor-bootstrap effect summaries
    (``lfc_mean``, ``prob_de``, ``expected_fdr``, ``is_de_fdr``) in 2-group mode and optional
    fast vectorized donor-label / Freedman-Lane permutations (``n_permutations > 0``).

    Supports:
    - DESeq2 median-of-ratios size-factor normalization on counterfactual RNA means
      (``normalize_size_factors="auto"`` enables it when ``delta > 0``, off at ``delta == 0``).
    - Multi-covariate donor OLS adjustment (``covariates=["sex", "batch"]``) and continuous
      or binary donor covariate testing (``covariate_key="age"``).
    - Opt-in group-blind auto RNA pseudocount (``pseudocount="auto"``) adapting between HVGs
      and whole-transcriptome decoding.
    - Group-blind protein low-expression / low-foreground prior filtering
      (``min_protein_mean=1.0``, ``min_protein_fg_prob=0.05``) preventing Smyth ``s0_sq``
      collapse on small panels.
    - Opt-in efficiency-harmonized observed-cell ``protein_mode="native_posterior"`` for
      recovering ``u``-absorbed sub-state protein shifts (while counterfactual remains default).
    - Observed raw pseudobulk diagnostic columns (``raw_mean_g1``, ``raw_mean_g2``,
      ``raw_lfc``, ``pct_nonzero_g1``, ``pct_nonzero_g2``, ``n_donors_nonzero``).

    For formal frequentist DE claims on raw integer counts, export donor pseudobulks with
    :meth:`~hdprovi.HDProVI.export_pseudobulk` and test with ``edgeR``, ``PyDESeq2``, or
    ``dreamlet``.
    """
    model._check_if_trained(warn=False)
    is_cov_mode = covariate_key is not None
    if is_cov_mode and (group1 is not None or group2 is not None):
        raise ValueError("Pass either (group1, group2) or covariate_key, not both.")
    if not is_cov_mode and (group1 is None or group2 is None):
        raise ValueError("Provide either (group1, group2) or covariate_key.")
    if n_bootstrap < 10:
        raise ValueError("n_bootstrap must be >= 10.")
    if isinstance(n_permutations, bool) or not isinstance(n_permutations, (int, np.integer)) or n_permutations < 0:
        raise ValueError(f"n_permutations must be a non-negative integer; got {n_permutations!r}.")
    if delta < 0:
        raise ValueError("delta must be >= 0.")
    if not (0.0 < fdr_target < 1.0):
        raise ValueError("fdr_target must lie in (0, 1).")
    if protein_mode not in ("counterfactual", "native_posterior"):
        raise ValueError(f"protein_mode must be 'counterfactual' or 'native_posterior'; got {protein_mode!r}.")
    if normalize_size_factors == "auto":
        use_sf = (
            float(delta) >= 0.2
            if getattr(model.module, "decoder_mode", "mlp") == "drvi"
            else float(delta) > 0.0
        )
    elif isinstance(normalize_size_factors, bool):
        use_sf = normalize_size_factors
    else:
        raise ValueError(f"normalize_size_factors must be True, False, or 'auto'; got {normalize_size_factors!r}.")
    if not (np.isfinite(min_group_mean) and min_group_mean >= 0.0):
        raise ValueError("min_group_mean must be finite and >= 0.")
    if not (np.isfinite(min_protein_mean) and min_protein_mean >= 0.0):
        raise ValueError("min_protein_mean must be finite and >= 0.")
    if not (np.isfinite(min_protein_fg_prob) and 0.0 <= min_protein_fg_prob <= 1.0):
        raise ValueError("min_protein_fg_prob must lie in [0, 1].")
    _check_library_size(library_size)
    _validate_wt_decoder(model, wt_decoder)
    if pseudocount is None:
        pc_mode = "fixed"
        fixed_pseudocount = 0.5 * (float(library_size) / 1e4)
    elif pseudocount == "auto":
        pc_mode = "auto"
        fixed_pseudocount = 0.5 * (float(library_size) / 1e4)
    else:
        pc_mode = "fixed"
        fixed_pseudocount = float(pseudocount)
    if fixed_pseudocount <= 0 or protein_pseudocount <= 0:
        raise ValueError("pseudocount and protein_pseudocount must be positive.")

    cov_list = (
        []
        if covariates is None
        else ([str(covariates)] if isinstance(covariates, str) else [str(c) for c in covariates])
    )
    batch_indices, batch_attr = _resolve_batch_indices(model, transform_batch)
    prot_batch_indices, prot_batch_mask = _resolve_protein_batch_spec(model, batch_indices, transform_batch)
    resolved_donor_key = model._resolve_donor_key(donor_key)

    target = model._validate_anndata(adata)
    obs_df = model._get_obs_df(target)
    cell_idx = _resolve_cell_indices(target, indices)
    if cell_type is not None and cell_type_key is None:
        raise ValueError("cell_type needs cell_type_key, the obs column that holds those labels.")
    if cell_type_key is not None:
        if cell_type is None:
            raise ValueError("cell_type must be specified when cell_type_key is provided.")
        if cell_type_key not in obs_df.columns:
            raise KeyError(f"cell_type_key={cell_type_key!r} is absent from obs.")
        sub_series = obs_df[cell_type_key].iloc[cell_idx]
        if sub_series.isna().any():
            raise ValueError(f"cell_type_key={cell_type_key!r} contains missing values.")
        if isinstance(cell_type, (str, bytes, int, float, np.generic)):
            allowed = {str(cell_type)}
        else:
            allowed = {str(v) for v in cell_type}
        vals = sub_series.astype(str).to_numpy()
        cell_idx = cell_idx[np.isin(vals, list(allowed))]
        if cell_idx.size == 0:
            raise ValueError(f"No cells match {cell_type_key}={cell_type!r}.")
    elif cell_idx.size == 0:
        raise ValueError("No cells selected for differential_expression().")

    gene_names = _active_gene_names(model, wt_decoder)
    bio_prot_idx, prot_names = _bio_protein_indices(model)

    # Resolve switched-off proteins once (shared across 2-group and covariate_key modes)
    excluded_set: set[str] = set()
    if switched_off_proteins is not None:
        if isinstance(switched_off_proteins, (str, bytes)):
            raise TypeError("switched_off_proteins must be a list of protein names, not a bare string.")
        all_prot_names = [
            str(n) for n in model.adata_manager.get_state_registry(REGISTRY_KEYS.PROTEIN_EXP_KEY).column_names
        ]
        unknown = sorted({str(p) for p in switched_off_proteins} - set(all_prot_names))
        if unknown:
            raise ValueError(f"switched_off_proteins names unknown protein(s) {unknown}; proteins: {all_prot_names}.")
    if exclude_switched_off:
        if switched_off_proteins is not None:
            excluded_set = {str(p) for p in switched_off_proteins}
        else:
            from hdprovi.diagnostics import check_protein_collapse

            devices = [model.device] if model.device.type == "cuda" else []
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(int(random_state))
                sig_params = inspect.signature(check_protein_collapse).parameters
                if "indices" in sig_params:
                    rep = check_protein_collapse(model, target, indices=cell_idx, n_draws=5, batch_size=batch_size)
                elif cell_idx.size < target.n_obs and getattr(check_protein_collapse, "__module__", "").startswith(
                    "hdprovi."
                ):
                    eval_idx = cell_idx
                    mgr = model.get_anndata_manager(target, required=True)
                    if "unstained_mask" in mgr.data_registry:
                        u_all = np.asarray(mgr.get_from_registry("unstained_mask"), dtype=np.float32).reshape(-1) > 0.5
                        stained_idx = cell_idx[~u_all[cell_idx]]
                        if stained_idx.size > 0:
                            eval_idx = stained_idx
                    decomp_sub = model.get_protein_noise_decomposition(
                        target,
                        indices=eval_idx,
                        n_draws=5,
                        batch_size=batch_size,
                        impute_unmeasured=False,
                    )
                    rep = check_protein_collapse(model, target, decomp=decomp_sub, n_draws=5, batch_size=batch_size)
                else:
                    rep = check_protein_collapse(model, target, n_draws=5, batch_size=batch_size)
            excluded_set = set(rep.switched_off_proteins)
            if excluded_set:
                warnings.warn(
                    f"differential_expression excludes {sorted(excluded_set)}, flagged PROTEIN_SWITCHED_OFF by "
                    "check_protein_collapse; markers of populations under 5% of cells can be flagged although "
                    "they are not collapsed. Pass switched_off_proteins=[...] (or [] to keep all).",
                    UserWarning,
                    stacklevel=3,
                )
    prot_excl_mask = np.asarray([p in excluded_set for p in prot_names], dtype=bool)

    # ------------------------------------------------------------------
    # Mode A: Continuous or binary sample-level covariate GLM mode (D6)
    # ------------------------------------------------------------------
    if is_cov_mode:
        all_cov_keys = list(dict.fromkeys([str(covariate_key), *cov_list]))
        selected_samples, info = validate_sample_metadata(
            obs_df,
            sample_key=model.sample_key,
            covariate_keys=all_cov_keys,
            sample_subset=sample_subset,
            authoritative_order=model.sample_order,
        )
        all_targets, all_sample_names = _resolve_target_indices(model, selected_samples)
        _refuse_untrained_targets(model, all_targets)
        if resolved_donor_key is None:
            warn_if_samples_share_donors(obs_df, sample_key=model.sample_key, samples=all_sample_names)

        unit_info, unit_names, unit_weights = _collapse_design_by_donor(
            info,
            all_sample_names,
            all_cov_keys,
            obs_df,
            sample_key=model.sample_key,
            donor_key=resolved_donor_key,
        )
        design, term_names, spec = _build_covariate_design_matrix(unit_info, all_cov_keys)
        col_scales = _covariate_term_scales(all_cov_keys, spec)
        test_spec = spec[str(covariate_key)]
        if test_spec["kind"] == "categorical" and len(test_spec["levels"]) != 2:
            raise ValueError(
                f"covariate_key={covariate_key!r} must be numeric or binary; got levels {test_spec['levels']}."
            )
        contrast = np.zeros(design.shape[1], dtype=np.float64)
        contrast[1] = 1.0 / col_scales[0]

        cell_names = [str(target.obs_names[i]) for i in cell_idx]
        admissible_targets = (
            model._admissibility_rows(admissibility, cell_names)[:, all_targets] if admissibility is not None else None
        )
        rna_means, prot_means, prot_fg_means, counts, target_counts = _stream_counterfactual_sample_means(
            model,
            target,
            cell_idx=cell_idx,
            target_idx=all_targets,
            batch_size=batch_size,
            library_size=library_size,
            batch_indices=batch_indices,
            protein_batch_indices=prot_batch_indices,
            protein_batch_mask=prot_batch_mask,
            group_labels=None,
            admissible_targets=admissible_targets,
            wt_decoder=wt_decoder,
            impute_unmeasured=impute_unmeasured,
            return_fg_prob=True,
        )
        rna_raw = rna_means["__all__"]
        if protein_mode == "native_posterior":
            prot_raw, prot_fg_raw = _stream_native_posterior_sample_means(
                model,
                target,
                obs_df,
                cell_idx=cell_idx,
                sample_names=all_sample_names,
                batch_size=batch_size,
                protein_batch_indices=prot_batch_indices,
                protein_batch_mask=prot_batch_mask,
                impute_unmeasured=impute_unmeasured,
                random_state=random_state,
            )
        else:
            prot_raw = prot_means["__all__"]
            prot_fg_raw = prot_fg_means["__all__"]

        rna_mat = _collapse_matrix_with_weights(rna_raw, unit_weights)
        prot_mat = _collapse_matrix_with_weights(prot_raw, unit_weights)
        prot_fg_mat = _collapse_matrix_with_weights(prot_fg_raw, unit_weights)

        rna_sf = np.ones(rna_mat.shape[0], dtype=np.float64)
        if use_sf:
            rna_mat, rna_sf = _deseq2_size_factor_normalize(rna_mat)

        rna_diag, prot_diag, rna_pct_nz = _compute_raw_pseudobulk_diagnostics(
            model,
            target,
            obs_df,
            cell_idx=cell_idx,
            sample_names=all_sample_names,
            g1_names=None,
            g2_names=None,
            resolved_donor_key=resolved_donor_key,
            gene_names=gene_names,
            prot_names=prot_names,
            bio_prot_idx=bio_prot_idx,
            library_size=library_size,
            rna_pseudocount=fixed_pseudocount,
            protein_pseudocount=protein_pseudocount,
            wt_decoder=wt_decoder,
        )
        eff_pseudocount = (
            _estimate_auto_pseudocount(rna_mat, rna_pct_nz, library_size=library_size)
            if pc_mode == "auto"
            else fixed_pseudocount
        )

        with np.errstate(invalid="ignore"):
            pooled_r = np.nanmean(rna_mat, axis=0)
            pooled_p = np.nanmean(prot_mat, axis=0)
            pooled_fg = np.nanmean(prot_fg_mat, axis=0)
        rna_low_excl = (
            (np.isfinite(pooled_r) & (pooled_r < float(min_group_mean)))
            if min_group_mean > 0.0
            else np.zeros(len(gene_names), dtype=bool)
        )
        prot_low_excl = (
            (
                (np.isfinite(pooled_p) & (pooled_p < float(min_protein_mean)))
                | (np.isfinite(pooled_fg) & (pooled_fg < float(min_protein_fg_prob)))
            )
            & (~prot_excl_mask)
        )

        def _build_cov_table(
            mat_u: np.ndarray,
            names: Sequence[str],
            pc: float,
            excl_sw: np.ndarray,
            excl_low: np.ndarray,
            diag_cols: dict[str, np.ndarray],
        ) -> pd.DataFrame:
            eb_excl = excl_sw | excl_low
            with np.errstate(invalid="ignore"):
                y_log = np.where(np.isfinite(mat_u), np.log2(mat_u + pc), np.nan)
                p_mean = np.nanmean(mat_u, axis=0)
            eb_lfc, eb_t, eb_p, eb_d0, eb_s0_sq, _ = _compute_eb_moderated_t_glm(
                y_log, design, contrast, excluded_mask=eb_excl, delta=delta
            )
            eb_fdr = _benjamini_hochberg(eb_p)
            is_de_eb = (eb_fdr <= fdr_target) & (np.abs(eb_lfc) >= delta) if delta > 0.0 else (eb_fdr <= fdr_target)
            is_de_eb = np.where(np.isfinite(eb_fdr) & (~eb_excl), is_de_eb, False)
            frame = pd.DataFrame(
                {
                    "pooled_mean": p_mean,
                    "excluded_switched_off": excl_sw,
                    "excluded_low_expression": excl_low,
                    "eb_lfc": eb_lfc,
                    "eb_t_stat": eb_t,
                    "eb_pvalue": eb_p,
                    "eb_fdr": eb_fdr,
                    "is_de_eb": is_de_eb,
                    **diag_cols,
                },
                index=pd.Index(names, name="feature"),
            )
            if excl_sw.any():
                for col in ("eb_lfc", "eb_t_stat", "eb_pvalue", "eb_fdr"):
                    frame.loc[excl_sw, col] = np.nan
                frame.loc[excl_sw, "is_de_eb"] = False
            frame.attrs["eb_prior_df"] = float(eb_d0)
            frame.attrs["eb_prior_var"] = float(eb_s0_sq)
            return frame

        rna_df = _build_cov_table(
            rna_mat, gene_names, eff_pseudocount, np.zeros(len(gene_names), dtype=bool), rna_low_excl, rna_diag
        )
        prot_df = _build_cov_table(
            prot_mat, prot_names, protein_pseudocount, prot_excl_mask, prot_low_excl, prot_diag
        )
        prot_df["mean_fg_prob"] = pooled_fg
        permutation_attrs: dict[str, Any] = {}
        if n_permutations > 0:
            perm_rng = np.random.default_rng([int(random_state), 1])
            for frame, mat_u, pc, eb_excl in (
                (rna_df, rna_mat, eff_pseudocount, rna_low_excl),
                (prot_df, prot_mat, protein_pseudocount, prot_excl_mask | prot_low_excl),
            ):
                calib, n_done, exact = _freedman_lane_glm_permutation_calibration(
                    mat_u,
                    design,
                    contrast,
                    frame,
                    n_permutations=int(n_permutations),
                    delta=delta,
                    fdr_target=fdr_target,
                    pseudocount=pc,
                    rng=perm_rng,
                    excluded_mask=eb_excl,
                )
                for col in calib.columns:
                    frame[col] = calib[col].to_numpy()
            permutation_attrs = {
                "n_permutations": int(n_done),
                "permutation_scheme": "freedman_lane_donor_residuals",
                "permutation_statistic": "eb_treat_t_stat" if delta > 0.0 else "eb_t_stat",
            }
        rna_df = _sort_de_table(rna_df)
        prot_df = _sort_de_table(prot_df)
        sup_frac = float(np.mean(target_counts["__all__"]) / max(counts["__all__"], 1))
        for mod_name, frame in (("rna", rna_df), ("protein", prot_df)):
            frame.attrs.update(
                {
                    "covariate_key": str(covariate_key),
                    "covariates": cov_list,
                    "design_terms": term_names,
                    "donor_units": unit_names,
                    "donor_key": resolved_donor_key,
                    "transform_batch": batch_attr,
                    "support_fraction": sup_frac,
                    "whole_transcriptome": wt_decoder is not None,
                    "delta": float(delta),
                    "fdr_target": float(fdr_target),
                    "normalize_size_factors": bool(use_sf) if mod_name == "rna" else False,
                    "pseudocount": float(eff_pseudocount) if mod_name == "rna" else float(protein_pseudocount),
                    "pseudocount_mode": pc_mode if mod_name == "rna" else "fixed",
                    "protein_mode": protein_mode if mod_name == "protein" else "counterfactual",
                    "random_state": int(random_state),
                    "impute_unmeasured": bool(impute_unmeasured),
                    **({"rna_size_factors": rna_sf} if mod_name == "rna" else {}),
                    **permutation_attrs,
                }
            )
        return {"rna": rna_df, "protein": prot_df}

    # ------------------------------------------------------------------
    # Mode B: 2-group contrast (with optional multi-covariate GLM D6)
    # ------------------------------------------------------------------
    g1_idx, g1_names, g2_idx, g2_names = _resolve_donor_groups(
        model, target, group1=group1, group2=group2, group_key=group_key
    )
    if model.sample_key in obs_df.columns:
        observed_in_query = set(obs_df[model.sample_key].iloc[cell_idx].astype(str).tolist())
        zero_cell_samples = [s for s in (*g1_names, *g2_names) if s not in observed_in_query]
        if zero_cell_samples:
            warnings.warn(
                f"Contrasted donor/sample(s) {zero_cell_samples} have 0 observed cells in the queried "
                "cell selection; their counterfactual expression is extrapolated solely from the donor "
                "embedding without direct positivity support in this cell selection.",
                UserWarning,
                stacklevel=3,
            )
    if resolved_donor_key is None:
        warn_if_samples_share_donors(obs_df, sample_key=model.sample_key, samples=[*g1_names, *g2_names])
    all_targets = np.concatenate([g1_idx, g2_idx])
    _refuse_untrained_targets(model, all_targets)
    n1_raw = int(g1_idx.size)

    cell_names = [str(target.obs_names[i]) for i in cell_idx]
    admissible_targets = (
        model._admissibility_rows(admissibility, cell_names)[:, all_targets] if admissibility is not None else None
    )
    if admissible_targets is not None:
        # Intersect support across all active contrasted donors so both groups are averaged
        # on the exact same common-support cells rather than mixing cell composition into LFCs.
        active_targets = admissible_targets.any(axis=0)
        if active_targets.any():
            common_cells = admissible_targets[:, active_targets].all(axis=1)
            if not common_cells.any():
                warnings.warn(
                    "Common-support intersection across active contrasted donors has 0 admissible "
                    "cells; counterfactual means and DE statistics will be NaN.",
                    UserWarning,
                    stacklevel=3,
                )
            admissible_targets = np.where(active_targets[None, :], common_cells[:, None], False)

    rna_means, prot_means, prot_fg_means, counts, target_counts = _stream_counterfactual_sample_means(
        model,
        target,
        cell_idx=cell_idx,
        target_idx=all_targets,
        batch_size=batch_size,
        library_size=library_size,
        batch_indices=batch_indices,
        protein_batch_indices=prot_batch_indices,
        protein_batch_mask=prot_batch_mask,
        group_labels=None,
        admissible_targets=admissible_targets,
        wt_decoder=wt_decoder,
        impute_unmeasured=impute_unmeasured,
        return_fg_prob=True,
    )
    rna_raw = rna_means["__all__"]
    if protein_mode == "native_posterior":
        prot_raw, prot_fg_raw = _stream_native_posterior_sample_means(
            model,
            target,
            obs_df,
            cell_idx=cell_idx,
            sample_names=[*g1_names, *g2_names],
            batch_size=batch_size,
            protein_batch_indices=prot_batch_indices,
            protein_batch_mask=prot_batch_mask,
            impute_unmeasured=impute_unmeasured,
            random_state=random_state,
        )
    else:
        prot_raw = prot_means["__all__"]
        prot_fg_raw = prot_fg_means["__all__"]

    r_g1, r_g2, g1_units, g2_units, is_paired = _collapse_two_groups_by_donor(
        rna_raw[:n1_raw],
        rna_raw[n1_raw:],
        g1_names,
        g2_names,
        obs_df,
        sample_key=model.sample_key,
        donor_key=resolved_donor_key,
    )
    p_g1, p_g2, _, _, _ = _collapse_two_groups_by_donor(
        prot_raw[:n1_raw],
        prot_raw[n1_raw:],
        g1_names,
        g2_names,
        obs_df,
        sample_key=model.sample_key,
        donor_key=resolved_donor_key,
    )
    pfg_g1, pfg_g2, _, _, _ = _collapse_two_groups_by_donor(
        prot_fg_raw[:n1_raw],
        prot_fg_raw[n1_raw:],
        g1_names,
        g2_names,
        obs_df,
        sample_key=model.sample_key,
        donor_key=resolved_donor_key,
    )
    n1 = int(r_g1.shape[0])
    n_min = min(n1, int(r_g2.shape[0]))
    if n_min < MIN_DONORS_BOOTSTRAP_DE and n_permutations == 0:
        warnings.warn(
            f"The smaller group has {n_min} donors. With fewer than {MIN_DONORS_BOOTSTRAP_DE} per group, many calls "
            "of this bootstrap can be false (44-52% with 4 per group in a simulation). Prefer eb_fdr/is_de_eb "
            "(Empirical-Bayes moderated t-test) or test donor pseudobulks from export_pseudobulk() with edgeR, "
            "DESeq2 or dreamlet.",
            UserWarning,
            stacklevel=3,
        )

    # Group-blind DESeq2 median-of-ratios size-factor normalization on counterfactual RNA (D1a)
    rna_mat = np.vstack([r_g1, r_g2])
    rna_sf = np.ones(rna_mat.shape[0], dtype=np.float64)
    if use_sf:
        rna_mat, rna_sf = _deseq2_size_factor_normalize(rna_mat)
        r_g1 = rna_mat[:n1]
        r_g2 = rna_mat[n1:]

    prot_mat = np.vstack([p_g1, p_g2])
    prot_fg_mat = np.vstack([pfg_g1, pfg_g2])

    # Raw pseudobulk diagnostic columns (D3) + optional auto RNA pseudocount (D2)
    rna_diag, prot_diag, rna_pct_nz = _compute_raw_pseudobulk_diagnostics(
        model,
        target,
        obs_df,
        cell_idx=cell_idx,
        sample_names=[*g1_names, *g2_names],
        g1_names=g1_names,
        g2_names=g2_names,
        resolved_donor_key=resolved_donor_key,
        gene_names=gene_names,
        prot_names=prot_names,
        bio_prot_idx=bio_prot_idx,
        library_size=library_size,
        rna_pseudocount=fixed_pseudocount,
        protein_pseudocount=protein_pseudocount,
        wt_decoder=wt_decoder,
    )
    eff_pseudocount = (
        _estimate_auto_pseudocount(rna_mat, rna_pct_nz, library_size=library_size)
        if pc_mode == "auto"
        else fixed_pseudocount
    )
    if pc_mode == "auto":
        with np.errstate(invalid="ignore"):
            rna_diag["raw_lfc"] = np.log2(
                (rna_diag["raw_mean_g1"] + eff_pseudocount) / (rna_diag["raw_mean_g2"] + eff_pseudocount)
            )

    glm_design: np.ndarray | None = None
    glm_contrast: np.ndarray | None = None
    glm_terms: list[str] | None = None
    if cov_list:
        glm_design, glm_contrast, glm_terms = _build_two_group_covariate_design(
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

    rng = np.random.default_rng(int(random_state))
    sort_now = n_permutations == 0
    rna_low_excl = np.zeros(len(gene_names), dtype=bool)
    if min_group_mean > 0.0:
        # Group-blind pooled mean across contrasted donors (Bourgon independent filtering + permutation invariant).
        with np.errstate(invalid="ignore"):
            pooled_r = np.nanmean(rna_mat, axis=0)
        rna_low_excl = np.isfinite(pooled_r) & (pooled_r < float(min_group_mean))

    pooled_p = _nanmean_cols(prot_mat)
    pooled_fg = _nanmean_cols(prot_fg_mat)
    prot_low_excl = (
        (
            (np.isfinite(pooled_p) & (pooled_p < float(min_protein_mean)))
            | (np.isfinite(pooled_fg) & (pooled_fg < float(min_protein_fg_prob)))
        )
        & (~prot_excl_mask)
    )

    rna_df = _dirichlet_bootstrap_de_table(
        r_g1,
        r_g2,
        gene_names,
        n_bootstrap=n_bootstrap,
        delta=delta,
        fdr_target=fdr_target,
        pseudocount=eff_pseudocount,
        rng=rng,
        excluded_mask=None,
        low_expr_mask=rna_low_excl,
        paired=is_paired,
        glm_design=glm_design,
        glm_contrast=glm_contrast,
        sort=False,
    )
    prot_df = _dirichlet_bootstrap_de_table(
        p_g1,
        p_g2,
        prot_names,
        n_bootstrap=n_bootstrap,
        delta=delta,
        fdr_target=fdr_target,
        pseudocount=protein_pseudocount,
        rng=rng,
        excluded_mask=prot_excl_mask,
        low_expr_mask=prot_low_excl,
        paired=is_paired,
        glm_design=glm_design,
        glm_contrast=glm_contrast,
        sort=False,
    )
    for col, vals in rna_diag.items():
        rna_df[col] = vals
    prot_df["mean_fg_prob"] = pooled_fg
    for col, vals in prot_diag.items():
        prot_df[col] = vals

    permutation_attrs: dict[str, Any] = {}
    if n_permutations > 0:
        # Its own stream, so the default columns match a call without permutations.
        perm_rng = np.random.default_rng([int(random_state), 1])
        tables = []
        for frame, mat, pc, excl in (
            (rna_df, rna_mat, eff_pseudocount, rna_low_excl),
            (prot_df, prot_mat, protein_pseudocount, prot_excl_mask | prot_low_excl),
        ):
            if glm_design is not None and glm_contrast is not None:
                calib, n_done, exact = _freedman_lane_glm_permutation_calibration(
                    mat,
                    glm_design,
                    glm_contrast,
                    frame,
                    n_permutations=int(n_permutations),
                    delta=delta,
                    fdr_target=fdr_target,
                    pseudocount=pc,
                    rng=perm_rng,
                    excluded_mask=excl,
                )
            else:
                calib, n_done, exact = _permutation_calibration(
                    mat,
                    n1,
                    frame,
                    n_permutations=int(n_permutations),
                    n_bootstrap=n_bootstrap,
                    delta=delta,
                    fdr_target=fdr_target,
                    pseudocount=pc,
                    rng=perm_rng,
                    excluded_mask=excl,
                    paired=is_paired,
                )
            for column in calib.columns:
                frame[column] = calib[column].to_numpy()
            tables.append(_sort_de_table(frame))
        rna_df, prot_df = tables
        min_p = 1.0 / n_done if exact else 1.0 / (n_done + 1.0)
        # Benjamini-Hochberg calls k tied features at the smallest p-value only if k >= n_tested * min_p / fdr.
        limits = []
        for frame, unit in ((rna_df, "genes"), (prot_df, "proteins")):
            n_tested = int(frame["permutation_pvalue"].notna().sum())
            n_needed = math.ceil(n_tested * min_p / fdr_target - 1e-9)
            if n_needed > n_tested > 0:
                limits.append(f"none of {n_tested} {unit} can be called")
            elif n_needed > 1:
                limits.append(f"at least {n_needed} of {n_tested} {unit} must share it before any is called")
        if limits:
            warnings.warn(
                f"The smallest attainable permutation p-value is {min_p:.3g} "
                f"({n_done} {'distinct donor splits' if exact else 'permutations'}). At fdr_target={fdr_target}, "
                f"{'; '.join(limits)}. Add {'donors' if exact else 'permutations'}, or test donor pseudobulks "
                "from export_pseudobulk().",
                UserWarning,
                stacklevel=3,
            )
        permutation_attrs = {
            "n_permutations": int(n_done),
            "permutation_scheme": (
                "freedman_lane_donor_residuals"
                if glm_design is not None
                else (
                    ("every distinct donor sign-flip" if is_paired else "every distinct donor split")
                    if exact
                    else ("random donor sign-flips" if is_paired else "random donor relabellings, group sizes kept")
                )
            ),
            "permutation_statistic": "eb_treat_t_stat" if delta > 0.0 else "eb_t_stat",
        }
    elif sort_now:
        rna_df = _sort_de_table(rna_df)
        prot_df = _sort_de_table(prot_df)

    sup_frac = float(np.mean(target_counts["__all__"]) / max(counts["__all__"], 1))
    for mod_name, frame in (("rna", rna_df), ("protein", prot_df)):
        frame.attrs.update(
            {
                "group1_samples": g1_units,
                "group2_samples": g2_units,
                "donor_key": resolved_donor_key,
                "paired_donors": bool(is_paired),
                "covariates": cov_list,
                **({"design_terms": glm_terms} if glm_terms is not None else {}),
                "transform_batch": batch_attr,
                "support_fraction": sup_frac,
                "whole_transcriptome": wt_decoder is not None,
                "n_bootstrap": int(n_bootstrap),
                "delta": float(delta),
                "fdr_target": float(fdr_target),
                "normalize_size_factors": bool(use_sf) if mod_name == "rna" else False,
                "pseudocount": float(eff_pseudocount) if mod_name == "rna" else float(protein_pseudocount),
                "pseudocount_mode": pc_mode if mod_name == "rna" else "fixed",
                "protein_mode": protein_mode if mod_name == "protein" else "counterfactual",
                "calibration_scope": "donor_eb_moderated_t_and_dirichlet_bootstrap_on_counterfactual_means",
                "expected_fdr_meaning": (
                    "running mean of 1 - prob_de over features ranked by prob_de; a per-feature bootstrap "
                    "quantity with no multiplicity calibration, not error control"
                ),
                "random_state": int(random_state),
                "impute_unmeasured": bool(impute_unmeasured),
                **({"rna_size_factors": rna_sf} if mod_name == "rna" else {}),
                **permutation_attrs,
            }
        )
    return {"rna": rna_df, "protein": prot_df}
