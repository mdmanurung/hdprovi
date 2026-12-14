"""Surgical query-to-reference mapping (ArchesMixin-style) for HDProVI v2.0."""

from __future__ import annotations

import copy
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import torch
from anndata import AnnData
from scipy import sparse
from scvi import REGISTRY_KEYS

from hdprovi._contracts import validate_sample_metadata
from hdprovi._exceptions import AmbientProfileError, FeatureMismatchError, MaskConfigurationError
from hdprovi.preprocessing._ambient import AmbientProfile, _coerce_row_key

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from hdprovi.model._hdprovi import HDProVI


def _extract_reference_spec(reference_model: str | Path | HDProVI) -> dict[str, Any]:
    """Read reference gene names, protein names, and setup args from a model or checkpoint dir."""
    from hdprovi.model._hdprovi import HDProVI
    from hdprovi.model._migration import read_v2_sidecars

    if isinstance(reference_model, HDProVI):
        mgr = reference_model.adata_manager
        setup_args = dict(mgr.registry.get("setup_args", {}))
        genes = [str(g) for g in mgr.get_state_registry(REGISTRY_KEYS.X_KEY).column_names]
        proteins = [str(p) for p in mgr.get_state_registry(REGISTRY_KEYS.PROTEIN_EXP_KEY).column_names]
        return {
            "genes": genes,
            "proteins": proteins,
            "setup_args": setup_args,
            "sample_key": reference_model.sample_key,
            "batch_key": setup_args.get("batch_key"),
            "protein_key": setup_args.get("protein_expression_obsm_key"),
            "layer": setup_args.get("layer") or setup_args.get("rna_layer"),
            "protein_layer": setup_args.get("protein_layer"),
            "modalities": setup_args.get("modalities"),
            "is_mudata": hasattr(reference_model.adata, "mod"),
        }

    meta, _, _ = read_v2_sidecars(reference_model)
    if meta is not None:
        from scvi.model.base._save_load import _load_saved_files

        from hdprovi.model._migration import _legacy_module_aliases

        with _legacy_module_aliases():
            attr_dict, _, _, _ = _load_saved_files(str(reference_model), False, map_location="cpu")
        setup_args = dict(attr_dict["registry_"]["setup_args"])
        return {
            "genes": [str(g) for g in meta["gene_names"]],
            "proteins": [str(p) for p in meta["protein_names"]],
            "setup_args": setup_args,
            "sample_key": setup_args.get("sample_key", "sample"),
            "batch_key": setup_args.get("batch_key"),
            "protein_key": setup_args.get("protein_expression_obsm_key"),
            "layer": setup_args.get("layer") or setup_args.get("rna_layer"),
            "protein_layer": setup_args.get("protein_layer"),
            "modalities": setup_args.get("modalities"),
            "is_mudata": "modalities" in setup_args and setup_args["modalities"] is not None,
        }
    raise FeatureMismatchError(
        f"Reference checkpoint {reference_model!r} lacks v2.0 metadata (hdprovi_meta.json); "
        "migrate it first with HDProVI.convert_legacy_save() or pass a loaded HDProVI instance."
    )


def _align_matrix_columns(
    matrix: Any,
    source_names: Sequence[str],
    target_names: Sequence[str],
) -> tuple[np.ndarray, list[str]]:
    """Align a 2D count matrix from ``source_names`` onto exact ``target_names`` order (zero-pad missing)."""
    src = [str(n) for n in source_names]
    tgt = [str(n) for n in target_names]
    src_map = {name: i for i, name in enumerate(src)}
    n_obs = int(matrix.shape[0])
    dense = (
        np.asarray(matrix.toarray(), dtype=np.float32)
        if sparse.issparse(matrix)
        else (
            matrix.to_numpy(dtype=np.float32)
            if isinstance(matrix, pd.DataFrame)
            else np.asarray(matrix, dtype=np.float32)
        )
    )
    out = np.zeros((n_obs, len(tgt)), dtype=np.float32)
    present: list[str] = []
    for j, name in enumerate(tgt):
        if name in src_map:
            out[:, j] = dense[:, src_map[name]]
            present.append(name)
    return out, present


def prepare_query_anndata(
    adata: AnnData,
    reference_model: str | Path | HDProVI,
    *,
    inplace: bool = False,
) -> AnnData:
    """Align a query ``AnnData`` (CITE-seq or RNA-only) to a trained reference ``HDProVI``.

    - RNA genes are reordered to exact reference order; extra genes are dropped and missing
      genes are zero-padded.
    - If ``protein_expression_obsm_key`` is present as a DataFrame (or matches reference
      width), proteins are aligned to exact reference order and unmeasured proteins are
      zero-padded. If absent (RNA-only query), an all-zero protein DataFrame is created.
    - Measured reference protein names are recorded in
      ``adata.uns["_hdprovi_query_measured_proteins"]``.
    """
    spec = _extract_reference_spec(reference_model)
    ref_genes: list[str] = spec["genes"]
    ref_prots: list[str] = spec["proteins"]
    rna_layer = spec["layer"]
    prot_key = spec["protein_key"] or "protein"

    src_rna = adata.layers[rna_layer] if (rna_layer is not None and rna_layer in adata.layers) else adata.X
    aligned_rna, _ = _align_matrix_columns(src_rna, list(adata.var_names), ref_genes)

    obs_copy = adata.obs.copy()
    new_var = pd.DataFrame(index=pd.Index(ref_genes, name=adata.var.index.name))
    prepared = AnnData(X=aligned_rna.copy(), obs=obs_copy, var=new_var)
    if rna_layer is not None:
        prepared.layers[rna_layer] = aligned_rna.copy()
    for k, v in adata.uns.items():
        if not str(k).startswith("_scvi"):
            prepared.uns[k] = copy.deepcopy(v)

    if prot_key in adata.obsm:
        raw_prot = adata.obsm[prot_key]
        if isinstance(raw_prot, pd.DataFrame):
            aligned_prot, measured_prots = _align_matrix_columns(raw_prot, list(raw_prot.columns), ref_prots)
        elif raw_prot.shape[1] == len(ref_prots):
            aligned_prot = (
                np.asarray(raw_prot.toarray(), dtype=np.float32)
                if sparse.issparse(raw_prot)
                else np.asarray(raw_prot, dtype=np.float32)
            )
            measured_prots = list(ref_prots)
        else:
            raise FeatureMismatchError(
                f"Query adata.obsm[{prot_key!r}] is an unnamed array with {raw_prot.shape[1]} columns, "
                f"which does not match reference width {len(ref_prots)}. Pass a pandas DataFrame with protein names."
            )
    else:
        aligned_prot = np.zeros((adata.n_obs, len(ref_prots)), dtype=np.float32)
        measured_prots = []

    prepared.obsm[prot_key] = pd.DataFrame(aligned_prot, index=prepared.obs_names, columns=ref_prots)
    prepared.uns["_hdprovi_query_measured_proteins"] = measured_prots
    if inplace:
        adata._init_as_actual(prepared)
        return adata
    return prepared


def prepare_query_mudata(
    mdata: Any,
    reference_model: str | Path | HDProVI,
    *,
    rna_mod: str | None = None,
    prot_mod: str | None = None,
) -> Any:
    """Align a query ``MuData`` (full/partial CITE-seq or RNA-only) to a reference ``HDProVI``."""
    import mudata as md

    spec = _extract_reference_spec(reference_model)
    ref_genes: list[str] = spec["genes"]
    ref_prots: list[str] = spec["proteins"]
    modalities = spec.get("modalities") or {}
    r_mod = rna_mod or modalities.get("rna_layer") or "rna"
    p_mod = prot_mod or modalities.get("protein_layer") or "prot"
    rna_layer = spec["layer"]
    prot_layer = spec["protein_layer"]

    if r_mod not in mdata.mod:
        raise KeyError(f"RNA modality {r_mod!r} is absent from query MuData modalities {list(mdata.mod.keys())}.")
    src_rna_ad = mdata.mod[r_mod]
    src_rna = (
        src_rna_ad.layers[rna_layer] if (rna_layer is not None and rna_layer in src_rna_ad.layers) else src_rna_ad.X
    )
    aligned_rna, _ = _align_matrix_columns(src_rna, list(src_rna_ad.var_names), ref_genes)
    new_rna = AnnData(
        X=aligned_rna.copy(),
        obs=src_rna_ad.obs.copy(),
        var=pd.DataFrame(index=pd.Index(ref_genes)),
    )
    if rna_layer is not None:
        new_rna.layers[rna_layer] = aligned_rna.copy()

    if p_mod in mdata.mod:
        src_prot_ad = mdata.mod[p_mod]
        if not src_prot_ad.obs_names.equals(src_rna_ad.obs_names):
            src_prot_ad = src_prot_ad[src_rna_ad.obs_names].copy()
        src_prot = (
            src_prot_ad.layers[prot_layer]
            if (prot_layer is not None and prot_layer in src_prot_ad.layers)
            else src_prot_ad.X
        )
        aligned_prot, measured_prots = _align_matrix_columns(src_prot, list(src_prot_ad.var_names), ref_prots)
        prot_obs = src_prot_ad.obs.copy()
    else:
        aligned_prot = np.zeros((new_rna.n_obs, len(ref_prots)), dtype=np.float32)
        measured_prots = []
        prot_obs = src_rna_ad.obs.copy()

    new_prot = AnnData(
        X=aligned_prot.copy(),
        obs=prot_obs,
        var=pd.DataFrame(index=pd.Index(ref_prots)),
    )
    if prot_layer is not None:
        new_prot.layers[prot_layer] = aligned_prot.copy()

    prepared = md.MuData({r_mod: new_rna, p_mod: new_prot})
    # Preserve top-level MuData obs columns and non-_scvi uns entries
    if hasattr(mdata, "obs") and len(mdata.obs.columns) > 0:
        for col in mdata.obs.columns:
            if col not in prepared.obs.columns:
                prepared.obs[col] = mdata.obs[col].reindex(prepared.obs_names)
    if hasattr(mdata, "uns"):
        for k, v in mdata.uns.items():
            if not str(k).startswith("_scvi"):
                prepared.uns[k] = copy.deepcopy(v)
    prepared.uns["_hdprovi_query_measured_proteins"] = measured_prots
    return prepared


def _resolve_mudata_obs_target(
    mdata: Any,
    modalities: Mapping[str, str | None],
    arg_name: str,
    col_name: str,
    r_mod: str,
) -> tuple[pd.DataFrame, str | None]:
    """Return ``(obs_df, target_mod_or_None)`` matching ``setup_mudata()`` resolution rules."""
    if arg_name in modalities:
        target_mod = modalities[arg_name]
        if target_mod is None:
            return mdata.obs, None
        return mdata.mod[target_mod].obs, target_mod
    if col_name in mdata.obs.columns:
        return mdata.obs, None
    if col_name in mdata.mod[r_mod].obs.columns:
        return mdata.mod[r_mod].obs, r_mod
    return mdata.obs, None


def _merged_mudata_obs(mdata: Any, modalities: Mapping[str, str | None], r_mod: str) -> pd.DataFrame:
    """Build a single index-aligned obs DataFrame from top-level and modality obs."""
    obs = mdata.obs.copy()
    ordered_mods: list[str] = []
    for mod_name in [modalities.get("sample_key"), modalities.get("batch_key"), r_mod, *mdata.mod.keys()]:
        if mod_name is not None and mod_name in mdata.mod and mod_name not in ordered_mods:
            ordered_mods.append(mod_name)
    for mod_name in ordered_mods:
        m_obs = mdata.mod[mod_name].obs
        for col in m_obs.columns:
            if col not in obs.columns:
                obs[col] = m_obs[col].reindex(obs.index)
    return obs


def _recompute_sample_log_scales(
    profile: AmbientProfile,
    sample_order: Sequence[str],
    has_prot_mask: np.ndarray,
    *,
    sample_to_group: Mapping[str, str] | None = None,
) -> np.ndarray | None:
    """Compute per-sample ``log(mean_empty_counts)`` from an indexed ``AmbientProfile``."""
    if profile.droplet_counts is None or profile.n_empty_droplets is None or not profile.index:
        return None
    idx_map = {_coerce_row_key(k): i for i, k in enumerate(profile.index)}
    row_totals = np.atleast_2d(np.asarray(profile.droplet_counts, dtype=np.float64)).sum(axis=-1)
    log_scales = np.zeros(len(sample_order), dtype=np.float32)
    for s_i, (sid, ok) in enumerate(zip(sample_order, has_prot_mask, strict=True)):
        if not ok:
            continue
        key = _coerce_row_key(sid)
        if sample_to_group is not None:
            if key not in sample_to_group:
                continue
            key = sample_to_group[key]
        if key in idx_map:
            n_emp = max(int(profile.n_empty_droplets.get(key, 1)), 1)
            mean_emp = float(row_totals[idx_map[key]]) / n_emp
            log_scales[s_i] = float(np.log(max(mean_emp, 1e-3)))
    return log_scales


def _rates_by_batch(
    batch_rates: np.ndarray, sample_batch: Sequence[int] | None, samples: Sequence[str], has_protein: np.ndarray
) -> np.ndarray:
    """One ambient row per reference sample: the row of the batch holding most of its cells."""
    batch = np.full(len(samples), -1) if sample_batch is None else np.asarray(sample_batch, dtype=int)
    unknown = [s for s, b, ok in zip(samples, batch, has_protein, strict=True) if ok and b < 0]
    if unknown:
        raise AmbientProfileError(
            f"The batch of reference sample(s) {unknown} is unknown, so their ambient profile cannot be chosen. "
            "Load the reference with training data that holds them and pass the loaded model to load_query_data()."
        )
    return np.asarray(batch_rates, dtype=np.float32)[np.maximum(batch, 0)]


def _reference_record(reference_model: str | Path | HDProVI) -> dict[str, Any]:
    """Everything query mapping needs from a reference, read from its saved form.

    A loaded model is saved to a temporary folder first, so a model and its folder cannot differ.
    """
    from scvi.model.base._save_load import _load_saved_files

    from hdprovi.model._hdprovi import HDProVI
    from hdprovi.model._migration import REF_U_FILENAME, _legacy_module_aliases, read_v2_sidecars

    if isinstance(reference_model, HDProVI):
        with tempfile.TemporaryDirectory() as folder:
            reference_model.save(folder, overwrite=True)
            return _reference_record(folder)

    meta, ambient, mask = read_v2_sidecars(reference_model)
    meta = meta or {}  # 1.0.0 folders have no sidecars
    with _legacy_module_aliases():
        attrs, _, state, _ = _load_saved_files(str(reference_model), False, map_location="cpu")
    if not attrs.get("is_trained_", True):
        raise RuntimeError("Query mapping onto an untrained model is not possible; train the reference first.")
    registry = attrs["registry_"]
    init_params = attrs["init_params_"]
    non_kwargs = init_params["non_kwargs"]
    fields = registry["field_registries"]
    sample_key = non_kwargs.get("sample_key") or registry["setup_args"].get("sample_key", "sample")
    samples = [str(s) for s in fields[REGISTRY_KEYS.SAMPLE_KEY]["state_registry"]["categorical_mapping"]]
    proteins = [str(p) for p in fields[REGISTRY_KEYS.PROTEIN_EXP_KEY]["state_registry"]["column_names"]]
    noise_model = meta.get("protein_noise_model", non_kwargs.get("protein_noise_model", "totalvi"))
    # A query model records its reference's setting; for a reference, TOTALVI derives it from the registry.
    use_adversarial = attrs.get("use_adversarial_classifier_")
    if use_adversarial is None:
        override = (init_params.get("kwargs") or {}).get("model_kwargs", {}).get("override_missing_proteins")
        override = non_kwargs.get("override_missing_proteins", override)
        use_adversarial = "protein_batch_mask" in fields[REGISTRY_KEYS.PROTEIN_EXP_KEY]["state_registry"]
        use_adversarial = use_adversarial and not override
    mask = np.ones((len(samples), len(proteins)), dtype=bool) if mask is None else mask

    # One ambient row and log burden scale per reference sample, as the reference model uses them.
    rates = np.full((len(samples), len(proteins)), 1.0 / max(len(proteins), 1), dtype=np.float32)
    log_scale = np.zeros(len(samples), dtype=np.float32)
    if noise_model != "totalvi":
        saved = np.atleast_2d(state["ambient_profile"].numpy().astype(np.float32))
        given = non_kwargs.get("ambient_profile")
        given = ambient if given is None else given
        if isinstance(given, dict) or given.index_key is None:  # one pooled row or one per batch, without a scale
            if saved.shape[0] == 1:
                rates = np.tile(saved, (len(samples), 1))
            else:
                rates = _rates_by_batch(saved, attrs.get("sample_modal_batch_"), samples, mask.any(axis=1))
        else:
            rates = saved
            scale = attrs.get("ambient_log_scale_by_sample_")
            if scale is None and given.index_key in ("sample", sample_key):
                scale = _recompute_sample_log_scales(given.align_to_features(proteins), samples, mask.any(axis=1))
                scale = log_scale if scale is None else scale
            if scale is None or not np.all(np.isfinite(scale)):
                raise AmbientProfileError(
                    f"The ambient scale of some samples of this {given.index_key!r}-indexed reference is unknown. "
                    "Load the reference with training data that holds every sample and pass the loaded model to "
                    "load_query_data()."
                )
            log_scale = np.asarray(scale, dtype=np.float32)

    counts = attrs.get("n_train_cells_per_sample_")
    ref_u_path = Path(reference_model) / REF_U_FILENAME
    return {
        "registry": registry,
        "init_params": init_params,
        "state": state,
        "sample_key": sample_key,
        "sample_order": samples,
        "batch_order": [str(b) for b in fields[REGISTRY_KEYS.BATCH_KEY]["state_registry"]["categorical_mapping"]],
        "protein_names": proteins,
        "gene_names": [str(g) for g in fields[REGISTRY_KEYS.X_KEY]["state_registry"]["column_names"]],
        "isotype_names": meta.get("isotype_names", non_kwargs.get("isotype_names")),
        "noise_model": noise_model,
        "protein_mask": mask.astype(bool),
        "ambient_rates": rates,
        "ambient_log_scale": log_scale,
        "use_mask_channels": bool((non_kwargs.get("qu_kwargs") or {}).get("use_protein_mask_channels", False)),
        "u_posterior": np.load(ref_u_path, allow_pickle=False) if ref_u_path.exists() else None,
        "vamp_sha": attrs.get("vamp_training_indices_sha256_"),
        "use_adversarial": bool(use_adversarial),
        "n_train_cells": (
            np.asarray(counts, dtype=np.int64).copy()
            if counts is not None and len(counts) == len(samples)
            else np.ones(len(samples), dtype=np.int64)
        ),
    }


def load_query_data(
    cls: type[HDProVI],
    adata: AnnData | Any,
    reference_model: str | Path | HDProVI,
    *,
    ambient_profile: AmbientProfile | None = None,
    measured_proteins_by_sample: Mapping[Any, Sequence[str]] | None = None,
    unfrozen: bool = False,
    freeze_encoder: bool = True,
    freeze_decoder: bool = True,
    freeze_reference_samples: bool = True,
    freeze_nuisance: bool = True,
    accelerator: str = "auto",
    device: str | int = "auto",
) -> HDProVI:
    """Load a query ``AnnData`` or ``MuData`` onto a reference ``HDProVI`` via surgical Arches mapping.

    Supports full-panel CITE-seq, partial-panel CITE-seq, and RNA-only query datasets.
    Expands and registers row-freezing hooks on **both** ``EncoderXU_TotalVI.sample_embed``
    and ``EncoderUZ.embedding`` so reference rows ``[:S_ref]`` and frozen reference weights
    remain bit-identical before and after query training.
    """
    from hdprovi.model._hdprovi import _LOADING_CHECKPOINT

    # 1. Read the reference; the caller's model is never touched
    ref = _reference_record(reference_model)
    ref_registry, ref_init_params, ref_state = ref["registry"], ref["init_params"], ref["state"]
    ref_sample_key, ref_sample_order, ref_batch_order = ref["sample_key"], ref["sample_order"], ref["batch_order"]
    ref_prot_names, ref_gene_names = ref["protein_names"], ref["gene_names"]
    ref_noise_model, ref_sp_mask = ref["noise_model"], ref["protein_mask"]
    ref_amb_rates, ref_amb_log_scale = ref["ambient_rates"], ref["ambient_log_scale"]

    # 2. Validate query RNA & protein feature alignment BEFORE mutating anything
    is_mudata = hasattr(adata, "mod")
    setup_args = dict(ref_registry["setup_args"])
    modalities = dict(setup_args.get("modalities") or {})
    if is_mudata:
        r_mod = modalities.get("rna_layer") or "rna"
        p_mod = modalities.get("protein_layer") or "prot"
        if r_mod not in adata.mod or p_mod not in adata.mod:
            raise FeatureMismatchError(
                f"Query MuData lacks required modalities ({r_mod!r}, {p_mod!r}); call prepare_query_mudata()."
            )
        if [str(g) for g in adata.mod[r_mod].var_names] != ref_gene_names:
            raise FeatureMismatchError(
                "Query MuData RNA var_names do not match reference; call prepare_query_mudata()."
            )
        if [str(p) for p in adata.mod[p_mod].var_names] != ref_prot_names:
            raise FeatureMismatchError(
                "Query MuData protein var_names do not match reference; call prepare_query_mudata()."
            )
        query_obs = _merged_mudata_obs(adata, modalities, r_mod)
    else:
        if [str(g) for g in adata.var_names] != ref_gene_names:
            raise FeatureMismatchError("Query AnnData var_names do not match reference; call prepare_query_anndata().")
        prot_key = setup_args.get("protein_expression_obsm_key")
        if prot_key not in adata.obsm:
            raise FeatureMismatchError(
                f"Query AnnData lacks adata.obsm[{prot_key!r}]; call prepare_query_anndata() first."
            )
        p_mat = adata.obsm[prot_key]
        if isinstance(p_mat, pd.DataFrame) and [str(c) for c in p_mat.columns] != ref_prot_names:
            raise FeatureMismatchError(
                "Query protein columns do not match reference; call prepare_query_anndata() first."
            )
        query_obs = adata.obs.copy()

    if ref_sample_key not in query_obs.columns:
        raise KeyError(f"Query metadata lacks sample_key={ref_sample_key!r}.")
    if query_obs[ref_sample_key].isna().any():
        raise ValueError(f"Query metadata sample_key={ref_sample_key!r} contains missing values.")

    # 3. Validate query sample IDs (reject collisions with reference samples!)
    query_sample_vals = query_obs[ref_sample_key].astype(str)
    unique_query_samples = list(pd.unique(query_sample_vals))
    colliding = sorted(set(unique_query_samples) & set(ref_sample_order))
    if colliding:
        raise ValueError(
            f"Query sample ID(s) {colliding} collide with reference sample IDs; "
            "rename query samples so they are distinct from frozen reference samples."
        )
    new_query_samples = unique_query_samples
    combined_samples = [*ref_sample_order, *new_query_samples]
    n_ref_samples = len(ref_sample_order)
    n_total_samples = len(combined_samples)
    n_prots = len(ref_prot_names)

    # 4. Build combined (S_ref + S_query, P) sample_protein_mask BEFORE registration
    combined_mask = np.zeros((n_total_samples, n_prots), dtype=bool)
    combined_mask[:n_ref_samples] = ref_sp_mask

    prot_to_idx = {p: i for i, p in enumerate(ref_prot_names)}
    if measured_proteins_by_sample is not None:
        by_s = {_coerce_row_key(k): [str(p) for p in v] for k, v in measured_proteins_by_sample.items()}
        for idx_q, sid in enumerate(new_query_samples, start=n_ref_samples):
            sid_k = _coerce_row_key(sid)
            if sid_k not in by_s:
                raise MaskConfigurationError(f"measured_proteins_by_sample is missing query sample {sid!r}.")
            unknown_p = sorted(set(by_s[sid_k]) - set(prot_to_idx))
            if unknown_p:
                raise MaskConfigurationError(
                    f"Unknown protein(s) in measured_proteins_by_sample[{sid!r}]: {unknown_p}."
                )
            for p in by_s[sid_k]:
                combined_mask[idx_q, prot_to_idx[p]] = True
    elif "_hdprovi_query_measured_proteins" in adata.uns:
        measured_list = [str(p) for p in adata.uns["_hdprovi_query_measured_proteins"]]
        for idx_q in range(n_ref_samples, n_total_samples):
            for p in measured_list:
                if p in prot_to_idx:
                    combined_mask[idx_q, prot_to_idx[p]] = True
    else:
        if is_mudata:
            p_layer = setup_args.get("protein_layer")
            raw_p = adata.mod[p_mod].layers[p_layer] if p_layer is not None else adata.mod[p_mod].X
        else:
            raw_p = adata.obsm[setup_args.get("protein_expression_obsm_key")]
        p_arr = (
            np.asarray(raw_p.toarray(), dtype=np.float64)
            if sparse.issparse(raw_p)
            else (
                raw_p.to_numpy(dtype=np.float64)
                if isinstance(raw_p, pd.DataFrame)
                else np.asarray(raw_p, dtype=np.float64)
            )
        )
        s_str_arr = query_sample_vals.to_numpy()
        for idx_q, sid in enumerate(new_query_samples, start=n_ref_samples):
            rows = s_str_arr == sid
            if rows.any():
                combined_mask[idx_q] = p_arr[rows].sum(axis=0) > 0

    # 5. Build combined ambient buffers & combined sample-indexed AmbientProfile BEFORE registration
    combined_amb_rates = np.full((n_total_samples, n_prots), 1.0 / max(n_prots, 1), dtype=np.float32)
    combined_amb_rates[:n_ref_samples] = ref_amb_rates
    combined_amb_log_scale = np.zeros(n_total_samples, dtype=np.float32)
    combined_amb_log_scale[:n_ref_samples] = ref_amb_log_scale

    citeseq_new_samples = [
        sid for idx_q, sid in enumerate(new_query_samples, start=n_ref_samples) if combined_mask[idx_q].any()
    ]
    if ref_noise_model != "totalvi" and citeseq_new_samples:
        if ambient_profile is None:
            raise AmbientProfileError(
                f"Query CITE-seq samples {citeseq_new_samples} require `ambient_profile` under "
                f"reference protein_noise_model={ref_noise_model!r}. (RNA-only queries do not.)"
            )
        aligned_q_amb = ambient_profile.align_to_features(ref_prot_names)
        # A pooled or per-batch reference has no per-sample scale; adding one would inflate query ambient.
        ref_uses_scale = bool(np.any(ref_amb_log_scale))
        if aligned_q_amb.index_key is not None:
            if aligned_q_amb.index_key in ("sample", ref_sample_key):
                q_keys = [_coerce_row_key(s) for s in citeseq_new_samples]
                q_rates = aligned_q_amb.align_to_samples(q_keys).astype(np.float32)
                sample_to_group = None
            else:
                if aligned_q_amb.index_key not in query_obs.columns:
                    raise AmbientProfileError(
                        f"Query AmbientProfile.index_key={aligned_q_amb.index_key!r} is absent from query obs."
                    )
                _, q_info = validate_sample_metadata(
                    query_obs,
                    sample_key=ref_sample_key,
                    covariate_keys=[aligned_q_amb.index_key],
                )
                q_info_map = {
                    _coerce_row_key(k): _coerce_row_key(q_info.loc[k, aligned_q_amb.index_key]) for k in q_info.index
                }
                sample_to_group = {_coerce_row_key(s): q_info_map[_coerce_row_key(s)] for s in citeseq_new_samples}
                q_keys = [_coerce_row_key(s) for s in citeseq_new_samples]
                q_rates = aligned_q_amb.align_to_samples(q_keys, sample_to_group=sample_to_group).astype(np.float32)
            for row_i, sid in enumerate(citeseq_new_samples):
                combined_amb_rates[combined_samples.index(sid)] = q_rates[row_i]
            q_log_scales = _recompute_sample_log_scales(
                aligned_q_amb,
                citeseq_new_samples,
                np.ones(len(citeseq_new_samples), dtype=bool),
                sample_to_group=sample_to_group,
            )
            if ref_uses_scale and q_log_scales is not None:
                for row_i, sid in enumerate(citeseq_new_samples):
                    combined_amb_log_scale[combined_samples.index(sid)] = q_log_scales[row_i]
        else:
            if len(citeseq_new_samples) > 1:
                raise AmbientProfileError(
                    "A pooled 1D ambient_profile cannot be silently broadcast across multiple CITE-seq query "
                    f"samples {citeseq_new_samples}; pass a sample- or lane-indexed AmbientProfile."
                )
            p_vec = np.asarray(aligned_q_amb.profile, dtype=np.float32).reshape(-1)
            sid = citeseq_new_samples[0]
            s_pos = combined_samples.index(sid)
            combined_amb_rates[s_pos] = p_vec
            if ref_uses_scale and aligned_q_amb.droplet_counts is not None and aligned_q_amb.n_cell_free > 0:
                mean_emp = float(np.asarray(aligned_q_amb.droplet_counts, dtype=np.float64).sum()) / max(
                    int(aligned_q_amb.n_cell_free), 1
                )
                combined_amb_log_scale[s_pos] = float(np.log(max(mean_emp, 1e-3)))

    # 6. Copy query object so caller's obs is never mutated in place, then register with full setup_args
    work_adata = adata.copy()
    batch_key = setup_args.get("batch_key")
    sample_cat = pd.Categorical(query_sample_vals, categories=combined_samples)

    if is_mudata:
        _, s_mod = _resolve_mudata_obs_target(work_adata, modalities, "sample_key", ref_sample_key, r_mod)
        if s_mod is None:
            work_adata.obs[ref_sample_key] = sample_cat
        else:
            work_adata.mod[s_mod].obs[ref_sample_key] = sample_cat

        if batch_key is not None:
            _, b_mod = _resolve_mudata_obs_target(work_adata, modalities, "batch_key", batch_key, r_mod)
            if batch_key in query_obs.columns:
                query_batch_vals = query_obs[batch_key].astype(str)
                known_batches = set(ref_batch_order)
                mapped_batches = [b if b in known_batches else ref_batch_order[0] for b in query_batch_vals]
            else:
                mapped_batches = [ref_batch_order[0]] * work_adata.n_obs
            batch_cat = pd.Categorical(mapped_batches, categories=ref_batch_order)
            if b_mod is None:
                work_adata.obs[batch_key] = batch_cat
            else:
                work_adata.mod[b_mod].obs[batch_key] = batch_cat

        cls.setup_mudata(
            work_adata,
            rna_layer=setup_args.get("rna_layer"),
            protein_layer=setup_args.get("protein_layer"),
            sample_key=ref_sample_key,
            batch_key=batch_key,
            labels_key=setup_args.get("labels_key"),
            panel_key=setup_args.get("panel_key"),
            size_factor_key=setup_args.get("size_factor_key"),
            categorical_covariate_keys=setup_args.get("categorical_covariate_keys"),
            continuous_covariate_keys=setup_args.get("continuous_covariate_keys"),
            modalities=setup_args.get("modalities"),
        )
    else:
        work_adata.obs[ref_sample_key] = sample_cat
        if batch_key is not None:
            if batch_key in query_obs.columns:
                query_batch_vals = query_obs[batch_key].astype(str)
                known_batches = set(ref_batch_order)
                mapped_batches = [b if b in known_batches else ref_batch_order[0] for b in query_batch_vals]
            else:
                mapped_batches = [ref_batch_order[0]] * work_adata.n_obs
            work_adata.obs[batch_key] = pd.Categorical(mapped_batches, categories=ref_batch_order)
        cls.setup_anndata(
            work_adata,
            layer=setup_args.get("layer"),
            protein_expression_obsm_key=setup_args.get("protein_expression_obsm_key"),
            protein_names_uns_key=setup_args.get("protein_names_uns_key"),
            sample_key=ref_sample_key,
            batch_key=batch_key,
            labels_key=setup_args.get("labels_key"),
            size_factor_key=setup_args.get("size_factor_key"),
            categorical_covariate_keys=setup_args.get("categorical_covariate_keys"),
            continuous_covariate_keys=setup_args.get("continuous_covariate_keys"),
        )

    # 7. Build a real combined sample-indexed AmbientProfile so save()/load() round-trips cleanly
    combined_ambient_profile: AmbientProfile | None = None
    if ref_noise_model != "totalvi":
        row_scales = np.exp(combined_amb_log_scale.astype(np.float64))[:, None]
        synth_droplet_counts = combined_amb_rates.astype(np.float64) * row_scales
        n_empty_map = {_coerce_row_key(sid): 1 for sid in combined_samples}
        combined_ambient_profile = AmbientProfile(
            feature_names=ref_prot_names,
            profile=combined_amb_rates.astype(np.float64),
            log1p_mean=np.zeros((n_total_samples, n_prots), dtype=np.float64),
            log1p_sd=np.ones((n_total_samples, n_prots), dtype=np.float64),
            dsb_log_mean=np.zeros((n_total_samples, n_prots), dtype=np.float64),
            dsb_log_sd=np.ones((n_total_samples, n_prots), dtype=np.float64),
            n_cell_free=max(len(combined_samples), 1),
            settings={"source": "query_combined_sample_indexed"},
            droplet_counts=synth_droplet_counts,
            index=tuple(combined_samples),
            index_key="sample",
            n_empty_droplets=n_empty_map,
        )

    # 8. Instantiate query model with reference architecture + expanded sample count, then load ref weights
    non_kwargs = dict(ref_init_params.get("non_kwargs", {}))
    model_kwargs = dict(ref_init_params.get("kwargs", {}).get("model_kwargs", {}))
    for drop_k in ("ambient_profile", "measured_proteins_by_sample"):
        non_kwargs.pop(drop_k, None)
        model_kwargs.pop(drop_k, None)

    qu_kw = dict(non_kwargs.get("qu_kwargs") or {})
    qu_kw["use_protein_mask_channels"] = ref["use_mask_channels"]
    non_kwargs["qu_kwargs"] = qu_kw
    non_kwargs["protein_noise_model"] = ref_noise_model
    non_kwargs["isotype_names"] = ref["isotype_names"]
    non_kwargs["ambient_profile"] = combined_ambient_profile
    non_kwargs["measured_proteins_by_sample"] = {
        sid: [ref_prot_names[j] for j in np.flatnonzero(combined_mask[i])] for i, sid in enumerate(combined_samples)
    }
    # Never re-initialize or overwrite a frozen reference Vamp prior during query training!
    non_kwargs["init_prior_from_data"] = False
    non_kwargs["freeze_prior_after_init"] = False
    model_kwargs["override_missing_proteins"] = True

    token = _LOADING_CHECKPOINT.set(True)
    try:
        query_model = cls(work_adata, **non_kwargs, **model_kwargs)
    finally:
        _LOADING_CHECKPOINT.reset(token)

    # 9. Load reference state dict (surgically copying [:S_ref] into all expanded sample tables)
    q_state = query_model.module.state_dict()
    sample_table_keys = {
        "qu.sample_embed.weight",
        "qu.cond_norm1.gamma_embedding.weight",
        "qu.cond_norm1.beta_embedding.weight",
        "qu.cond_norm2.gamma_embedding.weight",
        "qu.cond_norm2.beta_embedding.weight",
        "qz.embedding.weight",
    }
    skip_buffers = {"ambient_profile", "sample_ambient_rates", "sample_ambient_log_scale", "sample_protein_mask"}
    for key, ref_tensor in ref_state.items():
        if key not in q_state or key in skip_buffers:
            continue
        q_tensor = q_state[key]
        if q_tensor.shape == ref_tensor.shape:
            q_state[key] = ref_tensor.to(dtype=q_tensor.dtype, device=q_tensor.device).clone()
        elif key in sample_table_keys and ref_tensor.shape[0] == n_ref_samples and q_tensor.shape[0] == n_total_samples:
            merged = q_tensor.clone()
            merged[:n_ref_samples].copy_(ref_tensor.to(dtype=q_tensor.dtype, device=q_tensor.device))
            q_state[key] = merged
        else:
            raise FeatureMismatchError(
                f"Incompatible parameter shape for {key!r}: reference {tuple(ref_tensor.shape)} vs query {tuple(q_tensor.shape)}."
            )
    query_model.module.load_state_dict(q_state, strict=False)

    # Restore exact combined sample buffers
    query_model.module.register_buffer(
        "sample_protein_mask",
        torch.as_tensor(combined_mask, dtype=torch.bool, device=query_model.device),
        persistent=False,
    )
    query_model.module.register_buffer(
        "sample_ambient_rates",
        torch.as_tensor(combined_amb_rates, dtype=torch.float32, device=query_model.device),
        persistent=False,
    )
    query_model.module.register_buffer(
        "sample_ambient_log_scale",
        torch.as_tensor(combined_amb_log_scale, dtype=torch.float32, device=query_model.device),
        persistent=False,
    )
    if ref_noise_model != "totalvi":
        query_model.module.register_buffer(
            "ambient_profile",
            torch.as_tensor(combined_amb_rates, dtype=torch.float32, device=query_model.device),
        )
        query_model.module.ambient_indexing = "sample"
        query_model._ambient_profile = combined_ambient_profile
        query_model.init_params_["non_kwargs"]["ambient_profile"] = combined_ambient_profile

    # 10. Apply surgical parameter freezing & reference-row gradient + weight-decay guards
    if unfrozen:
        freeze_encoder = False
        freeze_decoder = False
        freeze_reference_samples = False
        freeze_nuisance = False
    surgery_cfg = {
        "n_ref_samples": n_ref_samples,
        "freeze_encoder": bool(freeze_encoder),
        "freeze_decoder": bool(freeze_decoder),
        "freeze_reference_samples": bool(freeze_reference_samples),
        "freeze_nuisance": bool(freeze_nuisance),
    }
    query_model.module.configure_query_surgery(**surgery_cfg)
    query_model._is_query_model = True
    query_model._n_ref_samples = n_ref_samples
    query_model._query_surgery_config = surgery_cfg
    query_model._ref_train_cells_per_sample = ref["n_train_cells"]
    query_model._ref_sample_names = ref_sample_order
    query_model._query_sample_names = new_query_samples
    query_model._ref_u_posterior_loc = ref["u_posterior"]
    if query_model.ambient_log_scale_by_sample_ is not None:
        query_model.ambient_log_scale_by_sample_ = query_model.module.sample_ambient_log_scale.tolist()
    query_model.vamp_training_indices_sha256_ = ref["vamp_sha"]
    query_model._use_adversarial_classifier = ref["use_adversarial"]
    query_model.use_adversarial_classifier_ = ref["use_adversarial"]
    query_model.is_trained_ = False

    if accelerator != "auto" or device != "auto":
        from scvi.model._utils import parse_device_args

        _, _, target_device = parse_device_args(
            accelerator=accelerator,
            devices=device,
            return_device="torch",
            validate_single_device=True,
        )
        query_model.to_device(target_device)

    return query_model
