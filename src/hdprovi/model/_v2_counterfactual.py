"""HDProVI v2.0 ambient-clean counterfactuals, shift attribution, covariate effects, and donor DE."""

from __future__ import annotations

import hashlib
import itertools
import math
import warnings
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
import torch
import xarray as xr
from scvi import REGISTRY_KEYS

from hdprovi._contracts import validate_sample_metadata
from hdprovi.model._cohort import _loader_order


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


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from anndata import AnnData

    from hdprovi.model._hdprovi import HDProVI

# Below this many donors in the smaller group the bootstrap DE warns: false calls were 44-52% at 4 per group
# and 0% at 8 in one simulation (ed5_de_power_fdr.tsv). It equals min_samples_per_group of the cohort tests.
MIN_DONORS_BOOTSTRAP_DE = 8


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
    if isinstance(transform_batch, (int, np.integer)):
        b = int(transform_batch)
        if b < 0 or b >= n_batch:
            raise ValueError(f"transform_batch={b} out of bounds for n_batch={n_batch}.")
        return b
    names = list(model.adata_manager.get_state_registry(REGISTRY_KEYS.BATCH_KEY).categorical_mapping)
    if transform_batch not in names:
        raise ValueError(f"transform_batch={transform_batch!r} is not one of the batch categories {names}.")
    return names.index(transform_batch)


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


def _decode_z_cf_chunked(
    model: HDProVI,
    z_cf: torch.Tensor,
    u: torch.Tensor,
    *,
    library_size: float,
    batch_idx: int,
    cont_covs: torch.Tensor | None,
    cat_covs: torch.Tensor | None,
    target_chunk_size: int = 32,
    mask_isotypes: bool = True,
) -> dict[str, torch.Tensor]:
    """Chunked counterfactual decode handling cont_covs, cat_covs, and protein_background_source='z_base'."""
    _check_library_size(library_size)
    device = z_cf.device
    is_3d = z_cf.ndim == 4  # (D, B, T, z_dim) vs (B, T, z_dim)
    if is_3d:
        n_draws, bsz, n_targets, z_dim = z_cf.shape
    else:
        n_draws = 1
        bsz, n_targets, z_dim = z_cf.shape

    use_z_base = getattr(model.module, "protein_background_source", "z") == "z_base"
    z_base_u = _project_z_base(model, u) if use_z_base else None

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
            zb_flat = (
                z_base_u.unsqueeze(2).expand(n_draws, bsz, k, z_dim).reshape(flat_n, z_dim)
                if z_base_u is not None
                else None
            )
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
            zb_flat = (
                z_base_u.unsqueeze(1).expand(bsz, k, z_dim).reshape(flat_n, z_dim) if z_base_u is not None else None
            )
            cont_flat = cont_covs.unsqueeze(1).expand(bsz, k, -1).reshape(flat_n, -1) if cont_covs is not None else None
            cat_flat = cat_covs.unsqueeze(1).expand(bsz, k, -1).reshape(flat_n, -1) if cat_covs is not None else None

        z_flat = z_chunk.reshape(flat_n, z_dim)
        lib_flat = torch.full((flat_n, 1), float(library_size), dtype=z_flat.dtype, device=device)
        batch_flat = torch.full((flat_n, 1), int(batch_idx), dtype=torch.long, device=device)
        dec = model.module.decode_counterfactual(
            z_flat,
            lib_flat,
            batch_flat,
            cont_covs=cont_flat,
            cat_covs=cat_flat,
            z_base=zb_flat,
            mask_isotypes=mask_isotypes,
        )
        shape_prefix = (n_draws, bsz, k) if is_3d else (bsz, k)
        rna_parts.append(dec["rna_rate"].reshape(*shape_prefix, -1))
        prot_parts.append(dec["protein_native"].reshape(*shape_prefix, -1))
        fg_parts.append(dec["protein_foreground_probability"].reshape(*shape_prefix, -1))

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
    transform_batch: int | str = 0,
    batch_size: int = 256,
    target_chunk_size: int = 32,
    max_gb: float = 2.0,
    random_state: int = 0,
    impute_unmeasured: bool = False,
) -> xr.Dataset:
    """Draw MC ambient-clean counterfactual RNA and native protein predictions.

    Enforces a ``max_gb`` memory guard (default 2.0 GiB) before allocation and masks
    unmeasured ``(target_sample, protein)`` entries to ``NaN`` unless ``impute_unmeasured=True``.

    The draws for one ``random_state`` are keyed per cell ID and draw via Philox, so each
    cell's draws are invariant to ``batch_size``, cell ordering, and subsetting.
    ``random_state`` is stored in the attrs.
    """
    model._check_if_trained(warn=False)
    if n_draws < 1:
        raise ValueError("n_draws must be >= 1.")
    _validate_random_state(random_state)
    _check_library_size(library_size)
    batch_idx = _validate_batch_idx(model, transform_batch)

    target = model._validate_anndata(adata)
    cell_idx = _resolve_cell_indices(target, indices)
    target_idx, target_names = _resolve_target_indices(model, target_samples)
    _refuse_untrained_targets(model, target_idx)
    gene_names = _gene_names(model)
    prot_names = [str(n) for n in model.adata_manager.get_state_registry(REGISTRY_KEYS.PROTEIN_EXP_KEY).column_names]

    n_cells = int(cell_idx.size)
    n_targets = int(target_idx.size)
    n_genes = len(gene_names)
    n_prots = len(prot_names)

    est_bytes = n_draws * n_cells * n_targets * (n_genes + 2 * n_prots) * 4
    limit_bytes = int(max_gb * (1024**3))
    if est_bytes > limit_bytes:
        raise MemoryError(
            f"sample_counterfactual_expression would allocate ~{est_bytes / (1024**3):.2f} GiB "
            f"(limit max_gb={max_gb:.2f} GiB). Reduce indices, target_samples, or n_draws."
        )

    loader_idx, inverse, _ = _loader_rows(target, cell_idx)
    n_loaded = int(loader_idx.size)
    rna_out = np.empty((n_draws, n_loaded, n_targets, n_genes), dtype=np.float32)
    prot_out = np.empty((n_draws, n_loaded, n_targets, n_prots), dtype=np.float32)
    fg_out = np.empty((n_draws, n_loaded, n_targets, n_prots), dtype=np.float32)

    sp_mask = _sample_protein_mask_np(model)
    target_mask_2d = sp_mask[target_idx] if (sp_mask is not None and not impute_unmeasured) else None

    device = model.device
    targets_t = torch.as_tensor(target_idx, dtype=torch.long, device=device)
    was_training = model.module.training
    model.module.eval()
    loader = model._make_data_loader(adata=target, indices=loader_idx, batch_size=batch_size, shuffle=False)
    obs_names_is_unique = bool(target.obs_names.is_unique)
    loaded_keys = (
        np.asarray([str(target.obs_names[i]) for i in loader_idx], dtype=object)
        if obs_names_is_unique
        else np.asarray([f"{target.obs_names[i]}\0{int(i)}" for i in loader_idx], dtype=object)
    )
    cursor = 0
    try:
        for tensors in loader:
            tensors = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in tensors.items()}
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
                u_draws,
                library_size=library_size,
                batch_idx=batch_idx,
                cont_covs=tensors.get(REGISTRY_KEYS.CONT_COVS_KEY),
                cat_covs=tensors.get(REGISTRY_KEYS.CAT_COVS_KEY),
                target_chunk_size=target_chunk_size,
                mask_isotypes=True,
            )

            rna_b = dec["rna_rate"].cpu().numpy()
            prot_b = dec["protein_native"].cpu().numpy()
            fg_b = dec["protein_foreground_probability"].cpu().numpy()
            if target_mask_2d is not None:
                unmeas = ~target_mask_2d  # (T, P)
                prot_b[:, :, unmeas] = np.nan
                fg_b[:, :, unmeas] = np.nan

            rna_out[:, cursor : cursor + bsz] = rna_b
            prot_out[:, cursor : cursor + bsz] = prot_b
            fg_out[:, cursor : cursor + bsz] = fg_b
            cursor += bsz
    finally:
        if was_training:
            model.module.train()
    if inverse is not None:
        rna_out, prot_out, fg_out = rna_out[:, inverse], prot_out[:, inverse], fg_out[:, inverse]

    cell_names = [str(target.obs_names[i]) for i in cell_idx]
    return xr.Dataset(
        {
            "rna_rate": (("draw", "cell_name", "target_sample", "gene"), rna_out),
            "protein_native": (("draw", "cell_name", "target_sample", "protein"), prot_out),
            "protein_foreground_probability": (("draw", "cell_name", "target_sample", "protein"), fg_out),
        },
        coords={
            "draw": np.arange(n_draws),
            "cell_name": cell_names,
            "target_sample": target_names,
            "gene": gene_names,
            "protein": prot_names,
        },
        attrs={
            "protein_noise_model": getattr(model.module, "protein_noise_model", "totalvi"),
            "library_size": float(library_size),
            "transform_batch": int(batch_idx),
            "ambient_clean": True,
            "impute_unmeasured": bool(impute_unmeasured),
            "random_state": int(random_state),
        },
    )


def _masked_pairwise_distances(feat: np.ndarray, sample_feat_mask: np.ndarray, p: float) -> np.ndarray:
    """Compute (B, S, S) pairwise Lp distances using only jointly measured features for each (s, t) pair."""
    bsz, n_s, _ = feat.shape
    out = np.full((bsz, n_s, n_s), np.nan, dtype=np.float32)
    for i in range(n_s):
        if sample_feat_mask[i].any():
            out[:, i, i] = 0.0
        for j in range(i + 1, n_s):
            joint = sample_feat_mask[i] & sample_feat_mask[j]
            if not joint.any():
                continue
            diff = feat[:, i, joint] - feat[:, j, joint]
            if p == 2.0:
                d = np.sqrt(np.sum(diff * diff, axis=-1))
            else:
                d = np.sum(np.abs(diff), axis=-1)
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
    batch_size: int = 256,
    give_mean: bool = True,
    norm: Literal["l2", "l1"] = "l2",
    cell_type_key: str | list[str] | None = None,
    keep_cell: bool = True,
    admissibility: Any | None = None,
    max_gb: float | None = 4.0,
    library_size: float = 1e4,
    transform_batch: int | str = 0,
    target_chunk_size: int = 32,
    impute_unmeasured: bool = False,
) -> xr.DataArray | xr.Dataset:
    """Streaming per-cell pairwise sample distance matrices in counterfactual RNA or native-protein space."""
    if space not in {"rna", "protein_native"}:
        raise ValueError(f"space must be 'rna' or 'protein_native'; got {space!r}.")
    if norm not in {"l2", "l1"}:
        raise ValueError(f"Unsupported norm {norm!r}; choose 'l2' or 'l1'.")
    batch_idx = _validate_batch_idx(model, transform_batch)

    target = model._validate_anndata(adata)
    cell_idx = _resolve_cell_indices(target, indices)
    n_cells = int(cell_idx.size)
    sample_names = [str(s) for s in model.sample_order]
    n_samples = len(sample_names)
    group_keys = [cell_type_key] if isinstance(cell_type_key, str) else list(cell_type_key or [])
    if not keep_cell and not group_keys:
        raise ValueError("keep_cell=False needs cell_type_key; there would be no output.")

    obs_df = model._get_obs_df(target)
    for key in group_keys:
        if key not in obs_df.columns:
            raise KeyError(f"cell_type_key column {key!r} is not in obs.")
        if obs_df[key].isna().any():
            raise ValueError(f"cell_type_key column {key!r} contains missing labels.")

    if keep_cell and max_gb is not None:
        est_bytes = n_cells * n_samples * n_samples * 4
        if est_bytes > max_gb * (1024**3):
            raise MemoryError(f"Per-cell distance array would need {est_bytes / (1024**3):.2f} GiB > max_gb={max_gb}.")

    cell_names = [str(target.obs_names[i]) for i in cell_idx]
    admissible: np.ndarray | None = None
    if admissibility is not None:
        admissible = model._admissibility_rows(admissibility, cell_names)

    p = 2.0 if norm == "l2" else 1.0
    bio_prot_idx, _ = _bio_protein_indices(model)
    bio_prot_t = torch.as_tensor(bio_prot_idx, dtype=torch.long, device=model.device)
    targets_t = torch.arange(n_samples, dtype=torch.long, device=model.device)

    sp_mask = _sample_protein_mask_np(model)
    bio_sp_mask = (
        sp_mask[:, bio_prot_idx]
        if (
            space == "protein_native"
            and sp_mask is not None
            and not impute_unmeasured
            and not sp_mask[:, bio_prot_idx].all()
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

    was_training = model.module.training
    model.module.eval()
    loader = model._make_data_loader(adata=target, indices=loader_idx, batch_size=batch_size, shuffle=False)
    cursor = 0
    try:
        for tensors in loader:
            tensors = {k: v.to(model.device) if isinstance(v, torch.Tensor) else v for k, v in tensors.items()}
            inf_out = model.module.inference(**model.module._get_inference_input(tensors))
            u = inf_out["qu"].loc if give_mean else inf_out["u"]
            bsz = int(u.shape[0])
            z_cf = model.module.compute_counterfactual_z(u, targets_t, deterministic=give_mean)  # (B, S, z_dim)
            dec = _decode_z_cf_chunked(
                model,
                z_cf,
                u,
                library_size=library_size,
                batch_idx=batch_idx,
                cont_covs=tensors.get(REGISTRY_KEYS.CONT_COVS_KEY),
                cat_covs=tensors.get(REGISTRY_KEYS.CAT_COVS_KEY),
                target_chunk_size=target_chunk_size,
                mask_isotypes=True,
            )

            if space == "rna":
                feat = torch.log1p(dec["rna_rate"].clamp_min(0.0))  # (B, S, G)
                d_batch = (
                    torch.cdist(feat, feat, p=p, compute_mode="donot_use_mm_for_euclid_dist").cpu().numpy()
                )  # (B, S, S)
            else:
                prot = dec["protein_native"].index_select(-1, bio_prot_t)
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
    finally:
        if was_training:
            model.module.train()
    if per_cell is not None and inverse is not None:
        per_cell = per_cell[inverse]

    if not group_keys:
        assert per_cell is not None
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
    batch_idx: int = 0,
    target_chunk_size: int = 32,
    group_labels: np.ndarray | None = None,
    impute_unmeasured: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, int]]:
    """Stream mean counterfactual RNA rates and native proteins per group x target sample."""
    bio_prot_idx, _ = _bio_protein_indices(model)
    bio_prot_t = torch.as_tensor(bio_prot_idx, dtype=torch.long, device=model.device)
    targets_t = torch.as_tensor(target_idx, dtype=torch.long, device=model.device)
    n_targets = int(target_idx.size)
    n_genes = len(_gene_names(model))
    n_prots = int(bio_prot_idx.size)

    if group_labels is None:
        g_arr = np.full(cell_idx.size, "__all__", dtype=object)
    else:
        g_arr = np.asarray(group_labels, dtype=object)
    levels = sorted(set(g_arr.tolist()))
    rna_sums = {lv: np.zeros((n_targets, n_genes), dtype=np.float64) for lv in levels}
    prot_sums = {lv: np.zeros((n_targets, n_prots), dtype=np.float64) for lv in levels}
    counts = dict.fromkeys(levels, 0)

    sp_mask = _sample_protein_mask_np(model)
    bio_target_mask = (
        sp_mask[np.ix_(target_idx, bio_prot_idx)] if (sp_mask is not None and not impute_unmeasured) else None
    )

    loader_idx, inverse, weights = _loader_rows(adata, cell_idx)
    g_arr = _in_loaded_rows(g_arr, inverse, int(loader_idx.size))

    was_training = model.module.training
    model.module.eval()
    loader = model._make_data_loader(adata=adata, indices=loader_idx, batch_size=batch_size, shuffle=False)
    cursor = 0
    try:
        for tensors in loader:
            tensors = {k: v.to(model.device) if isinstance(v, torch.Tensor) else v for k, v in tensors.items()}
            inf_out = model.module.inference(**model.module._get_inference_input(tensors))
            u_loc = inf_out["qu"].loc
            bsz = int(u_loc.shape[0])
            z_cf = model.module.compute_counterfactual_z(u_loc, targets_t, deterministic=True)  # (B, T, z_dim)
            dec = _decode_z_cf_chunked(
                model,
                z_cf,
                u_loc,
                library_size=library_size,
                batch_idx=batch_idx,
                cont_covs=tensors.get(REGISTRY_KEYS.CONT_COVS_KEY),
                cat_covs=tensors.get(REGISTRY_KEYS.CAT_COVS_KEY),
                target_chunk_size=target_chunk_size,
                mask_isotypes=True,
            )

            rna_b = dec["rna_rate"].cpu().numpy()
            prot_b = dec["protein_native"].index_select(-1, bio_prot_t).cpu().numpy()
            g_slice = g_arr[cursor : cursor + bsz]
            for lv in np.unique(g_slice):
                m = g_slice == lv
                if weights is None:
                    rna_sums[str(lv)] += rna_b[m].sum(axis=0, dtype=np.float64)
                    prot_sums[str(lv)] += prot_b[m].sum(axis=0, dtype=np.float64)
                    counts[str(lv)] += int(m.sum())
                else:
                    w = weights[cursor : cursor + bsz][m]
                    rna_sums[str(lv)] += np.tensordot(w, rna_b[m], axes=(0, 0))
                    prot_sums[str(lv)] += np.tensordot(w, prot_b[m], axes=(0, 0))
                    counts[str(lv)] += int(w.sum())
            cursor += bsz
    finally:
        if was_training:
            model.module.train()

    rna_means = {lv: rna_sums[lv] / max(counts[lv], 1) for lv in levels}
    prot_means: dict[str, np.ndarray] = {}
    for lv in levels:
        pm = prot_sums[lv] / max(counts[lv], 1)
        if bio_target_mask is not None:
            pm = np.where(bio_target_mask, pm, np.nan)
        prot_means[lv] = pm
    return rna_means, prot_means, counts


def attribute_sample_shifts(
    model: HDProVI,
    adata: AnnData | Any | None = None,
    *,
    group1: str | Sequence[Any],
    group2: str | Sequence[Any],
    group_key: str | None = None,
    cell_type_key: str | None = None,
    marker_pairs: Mapping[str, str] | Sequence[tuple[str, str]] | None = None,
    indices: Any | None = None,
    batch_size: int = 256,
    library_size: float = 1e4,
    transform_batch: int | str = 0,
    pseudocount: float | None = None,
    protein_pseudocount: float = 0.5,
    discordance_lfc_threshold: float = 0.5,
    impute_unmeasured: bool = False,
) -> dict[str, Any]:
    """Decompose group1-vs-group2 counterfactual shifts into RNA vs ambient-clean native protein.

    Returns a dictionary containing:

    - ``summary``: per-cell-type (or global) DataFrame of RNA vs native-protein shift RMS (root mean square of the
      log2 fold changes over features)
      and ``protein_shift_fraction``.
    - ``rna``: DataFrame ``(cell_type, gene)`` of log2 fold changes (group1 / group2).
    - ``protein``: DataFrame ``(cell_type, protein)`` of ambient-clean native log2 fold changes
      (``NaN`` where either group lacks measured donors unless ``impute_unmeasured=True``).
    - ``pair_table``: DataFrame of cognate ``(protein, gene)`` discordance and
      ``is_post_transcriptional`` calls (when ``marker_pairs`` is supplied).
    """
    model._check_if_trained(warn=False)
    _check_library_size(library_size)
    pseudocount = 0.5 * (float(library_size) / 1e4) if pseudocount is None else float(pseudocount)
    if pseudocount <= 0 or protein_pseudocount <= 0:
        raise ValueError("pseudocount and protein_pseudocount must be positive.")
    batch_idx = _validate_batch_idx(model, transform_batch)

    target = model._validate_anndata(adata)
    cell_idx = _resolve_cell_indices(target, indices)
    if cell_idx.size == 0:
        raise ValueError("No cells selected for attribute_sample_shifts().")
    g1_idx, g1_names, g2_idx, g2_names = _resolve_donor_groups(
        model, target, group1=group1, group2=group2, group_key=group_key
    )
    all_targets = np.concatenate([g1_idx, g2_idx])
    _refuse_untrained_targets(model, all_targets)
    n1 = int(g1_idx.size)

    group_labels: np.ndarray | None = None
    if cell_type_key is not None:
        obs_df = model._get_obs_df(target)
        if cell_type_key not in obs_df.columns:
            raise KeyError(f"cell_type_key={cell_type_key!r} is absent from obs.")
        ct_series = obs_df[cell_type_key].iloc[cell_idx]
        if ct_series.isna().any():
            raise ValueError(f"cell_type_key={cell_type_key!r} contains missing values.")
        group_labels = ct_series.astype(str).to_numpy()

    rna_means, prot_means, counts = _stream_counterfactual_sample_means(
        model,
        target,
        cell_idx=cell_idx,
        target_idx=all_targets,
        batch_size=batch_size,
        library_size=library_size,
        batch_idx=batch_idx,
        group_labels=group_labels,
        impute_unmeasured=impute_unmeasured,
    )
    gene_names = _gene_names(model)
    _, prot_names = _bio_protein_indices(model)

    summary_rows: list[dict[str, Any]] = []
    rna_lfc_map: dict[str, np.ndarray] = {}
    prot_lfc_map: dict[str, np.ndarray] = {}

    for lv in sorted(rna_means.keys()):
        r_g1 = rna_means[lv][:n1].mean(axis=0)
        r_g2 = rna_means[lv][n1:].mean(axis=0)
        p_mat1 = prot_means[lv][:n1]
        p_mat2 = prot_means[lv][n1:]
        has_p1 = np.isfinite(p_mat1).any(axis=0)
        has_p2 = np.isfinite(p_mat2).any(axis=0)
        both_p = has_p1 & has_p2
        with np.errstate(invalid="ignore"):
            p_g1 = np.where(has_p1, np.nanmean(p_mat1, axis=0), np.nan)
            p_g2 = np.where(has_p2, np.nanmean(p_mat2, axis=0), np.nan)

        r_lfc = np.log2((r_g1 + pseudocount) / (r_g2 + pseudocount))
        p_lfc = np.where(both_p, np.log2((p_g1 + protein_pseudocount) / (p_g2 + protein_pseudocount)), np.nan)
        rna_lfc_map[lv] = r_lfc
        prot_lfc_map[lv] = p_lfc

        r_rms = float(np.sqrt(np.mean(r_lfc**2)))
        finite_p = p_lfc[np.isfinite(p_lfc)]
        p_rms = float(np.sqrt(np.mean(finite_p**2))) if finite_p.size else float("nan")
        prot_frac = p_rms / max(r_rms + p_rms, 1e-12) if np.isfinite(p_rms) else float("nan")
        summary_rows.append(
            {
                "group": lv,
                "n_cells": counts[lv],
                "n_group1_samples": len(g1_names),
                "n_group2_samples": len(g2_names),
                "rna_shift_rms": r_rms,
                "protein_shift_rms": p_rms,
                "protein_shift_fraction": prot_frac,
                "max_abs_rna_lfc": float(np.max(np.abs(r_lfc))),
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
                disc = p_val - r_val if np.isfinite(p_val) else float("nan")
                is_pt = (
                    np.isfinite(p_val)
                    and abs(p_val) >= discordance_lfc_threshold
                    and abs(disc) >= discordance_lfc_threshold
                    and abs(r_val) <= 0.5 * abs(p_val)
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
) -> tuple[np.ndarray, list[str]]:
    """Build design matrix with unpenalized intercept column 0 and encoded covariates."""
    cols: list[np.ndarray] = [np.ones(len(info), dtype=np.float64)]
    names: list[str] = ["intercept"]
    for key in covariate_keys:
        series = info[key]
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            vals = series.to_numpy(dtype=np.float64)
            if not np.isfinite(vals).all():
                bad = [str(s) for s in info.index[~np.isfinite(vals)]]
                raise ValueError(f"Covariate {key!r} is not finite for sample(s) {bad}; fix or drop them.")
            cols.append(vals)
            names.append(str(key))
        else:
            cats = sorted(series.astype(str).unique().tolist())
            if len(cats) < 2:
                raise ValueError(f"Categorical covariate {key!r} has fewer than 2 levels in the selected samples.")
            for level in cats[1:]:
                cols.append((series.astype(str).to_numpy() == level).astype(np.float64))
                names.append(f"{key}[{level}]")
    return np.column_stack(cols), names


def _ridge_projection(design: np.ndarray, ridge_alpha: float) -> np.ndarray:
    """Compute (K, S) ridge projection matrix with unpenalized intercept column 0."""
    n_terms = design.shape[1]
    penalty = np.eye(n_terms, dtype=np.float64) * float(ridge_alpha)
    penalty[0, 0] = 0.0
    gram = design.T @ design + penalty
    try:
        return np.linalg.solve(gram, design.T)
    except np.linalg.LinAlgError:
        return np.linalg.pinv(gram) @ design.T


def _estimable_terms(design: np.ndarray) -> np.ndarray:
    """Flag each non-intercept term whose column is not spanned by the other columns of ``design``."""
    rank = np.linalg.matrix_rank(design)
    return np.array(
        [np.linalg.matrix_rank(np.delete(design, k, axis=1)) < rank for k in range(1, design.shape[1])],
        dtype=bool,
    )


@torch.inference_mode()
def get_sample_covariate_effects(
    model: HDProVI,
    adata: AnnData | Any | None = None,
    *,
    sample_cov_keys: str | Sequence[str],
    sample_subset: Sequence[Any] | None = None,
    indices: Any | None = None,
    ridge_alpha: float = 1e-2,
    include_features: bool = False,
    cell_type_key: str | None = None,
    batch_size: int = 256,
    library_size: float = 1e4,
    transform_batch: int | str = 0,
    pseudocount: float | None = None,
    protein_pseudocount: float = 0.5,
    impute_unmeasured: bool = False,
) -> xr.Dataset:
    """Closed-form ridge OLS (unpenalized intercept) of sample covariates onto ``eps`` and features.

    Streams the linear ridge projection per minibatch onto counterfactual residuals
    ``eps_theta(mu_u(n), s)`` per cell and, when ``include_features=True``, onto
    ``cell_type_key``-averaged ``log2`` counterfactual RNA and ambient-clean native protein
    expression (masking unmeasured proteins unless ``impute_unmeasured=True``).

    A protein that some samples did not measure is fitted on the measured samples only.
    Its ``protein_native_log2_beta`` is ``NaN`` for every term these samples cannot
    identify, for example a covariate level (or the reference level) that none of them has.
    A term the selected samples cannot identify at all (a covariate collinear with others,
    or fewer samples than terms) is ``NaN`` in every output, and a warning names it.
    """
    model._check_if_trained(warn=False)
    if ridge_alpha < 0 or not np.isfinite(ridge_alpha):
        raise ValueError("ridge_alpha must be finite and >= 0.")
    _check_library_size(library_size)
    pseudocount = 0.5 * (float(library_size) / 1e4) if pseudocount is None else float(pseudocount)
    if pseudocount <= 0 or protein_pseudocount <= 0:
        raise ValueError("pseudocount and protein_pseudocount must be positive.")
    batch_idx = _validate_batch_idx(model, transform_batch)
    cov_list = [sample_cov_keys] if isinstance(sample_cov_keys, str) else list(sample_cov_keys)
    if not cov_list:
        raise ValueError("sample_cov_keys must contain at least one column name.")

    target = model._validate_anndata(adata)
    obs_df = model._get_obs_df(target)
    selected_samples, info = validate_sample_metadata(
        obs_df,
        sample_key=model.sample_key,
        covariate_keys=cov_list,
        sample_subset=sample_subset,
        authoritative_order=model.sample_order,
    )
    target_idx, _ = _resolve_target_indices(model, selected_samples)
    _refuse_untrained_targets(model, target_idx)
    design, term_names = _build_covariate_design_matrix(info, cov_list)
    proj = _ridge_projection(design, ridge_alpha)  # (K, S)
    non_intercept_proj = proj[1:]  # (K-1, S)
    cov_term_names = term_names[1:]
    # Ridge returns 0 or a shrunk value for a term the design cannot identify, not an estimate.
    unidentified = ~_estimable_terms(design)
    if unidentified.any():
        warnings.warn(
            f"The {len(selected_samples)} selected samples cannot identify the term(s) "
            f"{[cov_term_names[k] for k in np.flatnonzero(unidentified)]} (collinear, or fewer samples than "
            "terms); their effects are NaN.",
            UserWarning,
            stacklevel=3,
        )

    cell_idx = _resolve_cell_indices(target, indices)
    if cell_idx.size == 0:
        raise ValueError("No cells selected for get_sample_covariate_effects().")
    targets_t = torch.as_tensor(target_idx, dtype=torch.long, device=model.device)
    n_latent = int(model.module.n_latent)

    loader_idx, inverse, _ = _loader_rows(target, cell_idx)
    was_training = model.module.training
    model.module.eval()
    loader = model._make_data_loader(adata=target, indices=loader_idx, batch_size=batch_size, shuffle=False)
    beta_chunks: list[np.ndarray] = []
    try:
        for tensors in loader:
            tensors = {k: v.to(model.device) if isinstance(v, torch.Tensor) else v for k, v in tensors.items()}
            inf_out = model.module.inference(**model.module._get_inference_input(tensors))
            u_loc = inf_out["qu"].loc
            bsz = int(u_loc.shape[0])
            k_t = int(targets_t.numel())
            u_exp = u_loc.unsqueeze(1).expand(bsz, k_t, u_loc.shape[-1]).reshape(bsz * k_t, u_loc.shape[-1])
            t_exp = targets_t.unsqueeze(0).expand(bsz, k_t).reshape(bsz * k_t, 1)
            _, eps_flat, _ = model.module.qz(u_exp, t_exp, deterministic=True)
            eps_sel = eps_flat.reshape(bsz, k_t, n_latent)
            eps_np = eps_sel.cpu().numpy().astype(np.float64)
            # Contract ridge projection per minibatch to avoid buffering full (N, S, D)
            beta_chunks.append(np.einsum("ks,bsd->bkd", non_intercept_proj, eps_np))
    finally:
        if was_training:
            model.module.train()

    beta_cells = np.concatenate(beta_chunks, axis=0)  # (N, K-1, D)
    if inverse is not None:
        beta_cells = beta_cells[inverse]
    beta_cells[:, unidentified] = np.nan
    effect_size = np.linalg.norm(beta_cells, axis=-1)  # (N, K-1)
    cell_names = [str(target.obs_names[i]) for i in cell_idx]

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
        rna_means, prot_means, _ = _stream_counterfactual_sample_means(
            model,
            target,
            cell_idx=cell_idx,
            target_idx=target_idx,
            batch_size=batch_size,
            library_size=library_size,
            batch_idx=batch_idx,
            group_labels=group_labels,
            impute_unmeasured=impute_unmeasured,
        )
        levels = sorted(rna_means.keys())
        gene_names = _gene_names(model)
        _, prot_names = _bio_protein_indices(model)
        rna_betas = np.stack(
            [non_intercept_proj @ np.log2(rna_means[lv] + pseudocount) for lv in levels], axis=0
        ).astype(np.float32)
        rna_betas[:, unidentified] = np.nan

        prot_beta_list: list[np.ndarray] = []
        n_cov_terms = non_intercept_proj.shape[0]
        for lv in levels:
            pm = prot_means[lv]  # (S, P)
            if np.isfinite(pm).all():
                pb = non_intercept_proj @ np.log2(pm + protein_pseudocount)
                pb[unidentified] = np.nan
            else:
                pb = np.full((n_cov_terms, pm.shape[1]), np.nan, dtype=np.float64)
                for p_i in range(pm.shape[1]):
                    ok = np.isfinite(pm[:, p_i])
                    if int(ok.sum()) >= design.shape[1]:
                        sub_proj = _ridge_projection(design[ok], ridge_alpha)[1:]
                        pb[:, p_i] = sub_proj @ np.log2(pm[ok, p_i] + protein_pseudocount)
                        if not ok.all():
                            # Ridge returns 0 or a shrunk value for these terms, not an estimate.
                            pb[~_estimable_terms(design[ok]), p_i] = np.nan
            prot_beta_list.append(pb)
        prot_betas = np.stack(prot_beta_list, axis=0).astype(np.float32)
        data_vars["rna_log2_beta"] = (("group", "covariate", "gene"), rna_betas)
        data_vars["protein_native_log2_beta"] = (("group", "covariate", "protein"), prot_betas)
        coords["group"] = levels
        coords["gene"] = gene_names
        coords["protein"] = prot_names

    return xr.Dataset(
        data_vars,
        coords=coords,
        attrs={"ridge_alpha": float(ridge_alpha), "n_samples": len(selected_samples)},
    )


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
    sort: bool = True,
) -> pd.DataFrame:
    """Donor-level Dirichlet Bayesian bootstrap DE with tie-safe per-modality expected FDP.

    Rows follow ``feature_names`` when ``sort=False``; see :func:`_sort_de_table`.
    """
    n1, n_feat = g1_mat.shape
    n2 = g2_mat.shape[0]
    if n1 < 2 or n2 < 2:
        raise ValueError(
            f"Donor-bootstrapped differential_expression requires >= 2 donors per group; got n1={n1}, n2={n2}."
        )

    excl = np.zeros(n_feat, dtype=bool) if excluded_mask is None else np.asarray(excluded_mask, dtype=bool).copy()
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
            prob_de = np.mean(np.abs(lfc_boot) > delta, axis=0)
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
            v1 = v1[np.isfinite(v1)]
            v2 = v2[np.isfinite(v2)]
            if v1.size > 0:
                group1_mean[j] = float(np.mean(v1))
            if v2.size > 0:
                group2_mean[j] = float(np.mean(v2))
            if v1.size < 2 or v2.size < 2:
                continue
            w1 = rng.dirichlet(np.ones(v1.size, dtype=np.float64), size=n_bootstrap)
            w2 = rng.dirichlet(np.ones(v2.size, dtype=np.float64), size=n_bootstrap)
            lfc_b = np.log2((w1 @ v1 + pseudocount) / (w2 @ v2 + pseudocount))
            lfc_mean[j] = float(np.mean(lfc_b))
            lfc_median[j] = float(np.median(lfc_b))
            lfc_sd[j] = float(np.std(lfc_b, ddof=1))
            p_up = float(np.mean(lfc_b > delta))
            p_dn = float(np.mean(lfc_b < -delta))
            prob_up[j] = p_up
            prob_down[j] = p_dn
            p_de = float(np.mean(np.abs(lfc_b) > delta)) if delta > 0.0 else max(0.0, 2.0 * max(p_up, p_dn) - 1.0)
            prob_de[j] = p_de
            bayes_factor[j] = float(np.log(max(p_de, 1e-12) / max(1.0 - p_de, 1e-12)))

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
        },
        index=pd.Index(feature_names, name="feature"),
    )

    # Mask excluded proteins before expected FDP ranking
    if excl.any():
        for col in ("lfc_mean", "lfc_median", "lfc_sd", "prob_up", "prob_down", "prob_de", "bayes_factor"):
            df.loc[excl, col] = np.nan

    # Expected FDP (Newton et al. / scVI Bayesian FDR) separately within this modality,
    # assigning every tie group of equal prob_de the FDP at the end of the tie group so
    # identical features never split arbitrarily by column index.
    valid_idx = np.flatnonzero(~excl & np.isfinite(prob_de))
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
    return _sort_de_table(df) if sort else df


def _sort_de_table(df: pd.DataFrame) -> pd.DataFrame:
    """Order a DE table: kept features first, then by ``prob_de`` and ``|lfc_mean|``, descending."""
    df = df.copy()
    df["_abs_lfc"] = df["lfc_mean"].abs()
    return df.sort_values(
        by=["excluded_switched_off", "prob_de", "_abs_lfc"],
        ascending=[True, False, False],
        na_position="last",
    ).drop(columns=["_abs_lfc"])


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
    its mirror image give the same ``|lfc|``, so only one of the two is listed.
    """
    n = n1 + n2
    if math.comb(n, n1) // (2 if n1 == n2 else 1) <= n_permutations:
        observed = tuple(range(n1))
        splits = [observed] + [
            c for c in itertools.combinations(range(n), n1) if c != observed and (n1 != n2 or c[0] == 0)
        ]
        return [np.asarray(c, dtype=np.int64) for c in splits], True
    return [np.sort(rng.permutation(n)[:n1]) for _ in range(n_permutations)], False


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
) -> tuple[pd.DataFrame, int, bool]:
    """Donor-label permutation p-values of ``prob_de``, BH-adjusted within the modality.

    ``observed`` is the unsorted table of the observed split. A split whose ``prob_de`` is NaN
    for a feature (too few measured donors in a group) does not count for that feature.
    """
    names = [str(i) for i in range(mat.shape[1])]
    n = mat.shape[0]
    splits, exact = _donor_label_permutations(n1, n - n1, n_permutations, rng)
    obs_prob = observed["prob_de"].to_numpy(dtype=np.float64)
    obs_abs = observed["lfc_mean"].abs().to_numpy(dtype=np.float64)
    n_extreme = np.zeros(len(names), dtype=np.float64)
    n_valid = np.zeros(len(names), dtype=np.float64)
    for g1 in splits if not exact else splits[1:]:
        in1 = np.zeros(n, dtype=bool)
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
        # prob_de saturates at 1 for clear shifts, so |lfc_mean| breaks its ties; full ties count as extreme.
        n_extreme += (perm_prob > obs_prob) | ((perm_prob == obs_prob) & (perm_abs >= obs_abs))
        n_valid += np.isfinite(perm_prob)
    n_total = len(splits)
    # The observed split counts once in numerator and denominator, for exact and random splits alike.
    pvalues = np.where(np.isfinite(obs_prob), (n_extreme + 1.0) / (n_valid + 1.0), np.nan)
    fdr = _benjamini_hochberg(pvalues)
    frame = pd.DataFrame(
        {"permutation_pvalue": pvalues, "permutation_fdr": fdr, "is_de_permutation": fdr <= fdr_target},
        index=observed.index,
    )
    return frame, n_total, exact


def donor_bootstrapped_differential_expression(
    model: HDProVI,
    adata: AnnData | Any | None = None,
    *,
    group1: str | Sequence[Any],
    group2: str | Sequence[Any],
    group_key: str | None = None,
    cell_type_key: str | None = None,
    cell_type: str | Sequence[str] | None = None,
    indices: Any | None = None,
    n_bootstrap: int = 500,
    delta: float = 0.5,
    fdr_target: float = 0.05,
    exclude_switched_off: bool = True,
    switched_off_proteins: Sequence[str] | None = None,
    batch_size: int = 256,
    library_size: float = 1e4,
    transform_batch: int | str = 0,
    pseudocount: float | None = None,
    protein_pseudocount: float = 0.5,
    min_group_mean: float = 0.0,
    random_state: int = 0,
    impute_unmeasured: bool = False,
    n_permutations: int = 0,
) -> dict[str, pd.DataFrame]:
    """Exploratory donor-bootstrapped counterfactual DE for RNA and ambient-clean native protein.

    Resamples biological donors (never individual cells) via a Dirichlet(1, ..., 1) Bayesian
    bootstrap of ``group1`` vs ``group2`` donor means, separately per feature. ``prob_de`` is
    the bootstrap share of ``|lfc| > delta``. ``expected_fdr`` is the running mean of
    ``1 - prob_de`` over features ranked by ``prob_de``, per modality, and ``is_de_fdr`` marks
    ``expected_fdr <= fdr_target``. These are bootstrap ranking quantities, not error control:
    each feature has its own prior-free bootstrap, so ``1 - prob_de`` is not a posterior
    probability and nothing corrects for the number of features. Measured on a 20-donor
    CITE-seq cohort (4,000 genes, ``pseudocount=0.5``), these calls named at least one gene in
    17 of 100 random 10-vs-10 donor splits with no real difference (9 of 100 sex-balanced; 69
    of 100 at ``pseudocount=0.01``). For inference, pass
    ``n_permutations`` (below) or test donor pseudobulks from ``export_pseudobulk``.

    ``n_permutations > 0`` adds a donor-label permutation calibration of ``prob_de``:
    ``permutation_pvalue`` is the share of donor relabellings (group sizes kept) whose
    ``prob_de`` reaches the observed one (ties in ``prob_de``, common at 1, are broken by
    ``|lfc_mean|``), ``permutation_fdr`` is its Benjamini-Hochberg
    adjustment within the modality, and ``is_de_permutation`` marks
    ``permutation_fdr <= fdr_target``. With at most ``n_permutations`` distinct splits all of
    them are enumerated; the smallest attainable p-value is then ``1 / C(n1 + n2, n1)`` (twice
    that with equal group sizes, where mirrored splits count once), so small cohorts cannot
    reach a low FDR. A warning says how many features must share the smallest p-value before
    any can be called. The default ``0`` leaves
    the output unchanged. Each permutation reruns the bootstrap, so the cost grows linearly.

    Switched-off proteins are excluded when ``exclude_switched_off=True``: either the names in
    ``switched_off_proteins`` or, by default, those flagged by
    :func:`~hdprovi.diagnostics.check_protein_collapse` (a warning names them). Unmeasured
    donors are dropped per protein on partial-panel/RNA-only cohorts (unless ``impute_unmeasured=True``).

    Native protein LFCs can carry ambient signal the model attributed to native protein,
    when ambient differs between groups; longer training makes it worse. Compare protein
    calls with :func:`~hdprovi.diagnostics.check_ambient_isotype_calibration` before trusting them.
    """
    model._check_if_trained(warn=False)
    if n_bootstrap < 10:
        raise ValueError("n_bootstrap must be >= 10.")
    if isinstance(n_permutations, bool) or not isinstance(n_permutations, (int, np.integer)) or n_permutations < 0:
        raise ValueError(f"n_permutations must be a non-negative integer; got {n_permutations!r}.")
    if delta < 0:
        raise ValueError("delta must be >= 0.")
    if not (0.0 < fdr_target < 1.0):
        raise ValueError("fdr_target must lie in (0, 1).")
    _check_library_size(library_size)
    pseudocount = 0.5 * (float(library_size) / 1e4) if pseudocount is None else float(pseudocount)
    if pseudocount <= 0 or protein_pseudocount <= 0:
        raise ValueError("pseudocount and protein_pseudocount must be positive.")
    batch_idx = _validate_batch_idx(model, transform_batch)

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

    g1_idx, g1_names, g2_idx, g2_names = _resolve_donor_groups(
        model, target, group1=group1, group2=group2, group_key=group_key
    )
    all_targets = np.concatenate([g1_idx, g2_idx])
    _refuse_untrained_targets(model, all_targets)
    n1 = int(g1_idx.size)
    n_min = min(n1, int(g2_idx.size))
    if n_min < MIN_DONORS_BOOTSTRAP_DE and n_permutations == 0:
        warnings.warn(
            f"The smaller group has {n_min} donors. With fewer than {MIN_DONORS_BOOTSTRAP_DE} per group, many calls "
            "of this bootstrap can be false (44-52% with 4 per group in a simulation). Use the table as a ranking, "
            "and test donor pseudobulks from export_pseudobulk() with edgeR, DESeq2 or dreamlet.",
            UserWarning,
            stacklevel=3,
        )

    rna_means, prot_means, _ = _stream_counterfactual_sample_means(
        model,
        target,
        cell_idx=cell_idx,
        target_idx=all_targets,
        batch_size=batch_size,
        library_size=library_size,
        batch_idx=batch_idx,
        group_labels=None,
        impute_unmeasured=impute_unmeasured,
    )
    rna_mat = rna_means["__all__"]  # (n1 + n2, G)
    prot_mat = prot_means["__all__"]  # (n1 + n2, P_bio)

    gene_names = _gene_names(model)
    _, prot_names = _bio_protein_indices(model)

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

            rep = check_protein_collapse(model, target, n_draws=5, batch_size=batch_size)
            excluded_set = set(rep.switched_off_proteins)
            if excluded_set:
                warnings.warn(
                    f"differential_expression excludes {sorted(excluded_set)}, flagged PROTEIN_SWITCHED_OFF by "
                    "check_protein_collapse; markers of populations under 5% of cells can be flagged although "
                    "they are not collapsed. Pass switched_off_proteins=[...] or exclude_switched_off=False to keep them.",
                    UserWarning,
                    stacklevel=3,
                )
    prot_excl_mask = np.asarray([p in excluded_set for p in prot_names], dtype=bool)

    if not (np.isfinite(min_group_mean) and min_group_mean >= 0.0):
        raise ValueError("min_group_mean must be finite and >= 0.")
    eff_pseudocount = 0.5 * (float(library_size) / 1e4) if pseudocount is None else float(pseudocount)
    rng = np.random.default_rng(int(random_state))
    sort_now = n_permutations == 0
    rna_excl_mask: np.ndarray | None = None
    if min_group_mean > 0.0:
        rna_excl_mask = np.maximum(rna_mat[:n1].mean(axis=0), rna_mat[n1:].mean(axis=0)) < float(min_group_mean)
    rna_df = _dirichlet_bootstrap_de_table(
        rna_mat[:n1],
        rna_mat[n1:],
        gene_names,
        n_bootstrap=n_bootstrap,
        delta=delta,
        fdr_target=fdr_target,
        pseudocount=eff_pseudocount,
        rng=rng,
        excluded_mask=rna_excl_mask,
        sort=sort_now,
    )
    prot_df = _dirichlet_bootstrap_de_table(
        prot_mat[:n1],
        prot_mat[n1:],
        prot_names,
        n_bootstrap=n_bootstrap,
        delta=delta,
        fdr_target=fdr_target,
        pseudocount=protein_pseudocount,
        rng=rng,
        excluded_mask=prot_excl_mask,
        sort=sort_now,
    )
    permutation_attrs: dict[str, Any] = {}
    if n_permutations > 0:
        # Its own stream, so the default columns match a call without permutations.
        perm_rng = np.random.default_rng([int(random_state), 1])
        tables = []
        for frame, mat, pc, excl in (
            (rna_df, rna_mat, eff_pseudocount, rna_excl_mask),
            (prot_df, prot_mat, protein_pseudocount, prot_excl_mask),
        ):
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
                "every distinct donor split" if exact else "random donor relabellings, group sizes kept"
            ),
        }
    for frame in (rna_df, prot_df):
        frame.attrs.update(
            {
                "group1_samples": g1_names,
                "group2_samples": g2_names,
                "n_bootstrap": int(n_bootstrap),
                "delta": float(delta),
                "fdr_target": float(fdr_target),
                "calibration_scope": "donor_dirichlet_bootstrap_on_counterfactual_means",
                "expected_fdr_meaning": (
                    "running mean of 1 - prob_de over features ranked by prob_de; a per-feature bootstrap "
                    "quantity with no multiplicity calibration, not error control"
                ),
                "random_state": int(random_state),
                "impute_unmeasured": bool(impute_unmeasured),
                **permutation_attrs,
            }
        )
    return {"rna": rna_df, "protein": prot_df}
