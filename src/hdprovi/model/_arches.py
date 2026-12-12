"""Surgical query-to-reference mapping (ArchesMixin-style) for HDProVI v2.0."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import torch
from anndata import AnnData
from scipy import sparse
from scvi import REGISTRY_KEYS

from hdprovi._exceptions import AmbientProfileError, FeatureMismatchError, MaskConfigurationError
from hdprovi.preprocessing._ambient import AmbientProfile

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
    prepared.uns["_hdprovi_query_measured_proteins"] = measured_prots
    return prepared


def expand_embedding_and_freeze_prefix(
    emb: torch.nn.Embedding,
    new_num_embeddings: int,
    *,
    freeze_prefix: bool = True,
    init_std: float = 0.01,
) -> tuple[torch.nn.Embedding, tuple[torch.Tensor, int, torch.Tensor] | None]:
    """Expand ``nn.Embedding`` rows from ``old_n`` to ``new_num_embeddings`` preserving ``[:old_n]``."""
    old_n, dim = emb.weight.shape
    if new_num_embeddings < old_n:
        raise ValueError(f"Cannot shrink embedding from {old_n} to {new_num_embeddings}.")
    device = emb.weight.device
    dtype = emb.weight.dtype
    new_emb = torch.nn.Embedding(new_num_embeddings, dim, device=device, dtype=dtype)
    with torch.no_grad():
        new_emb.weight[:old_n].copy_(emb.weight)
        if new_num_embeddings > old_n:
            torch.nn.init.normal_(new_emb.weight[old_n:], mean=0.0, std=init_std)
    if freeze_prefix:
        saved = emb.weight.detach().clone()
        w_param: torch.Tensor = new_emb.weight
        w_param.requires_grad_(True)

        def _zero_prefix(grad: torch.Tensor) -> torch.Tensor:
            out = grad.clone()
            out[:old_n].zero_()
            return out

        w_param.register_hook(_zero_prefix)
        return new_emb, (w_param, old_n, saved)
    return new_emb, None


def expand_param_along_dim_and_freeze_prefix(
    param: torch.nn.Parameter,
    new_size: int,
    *,
    dim: int = 0,
    freeze_prefix: bool = True,
    fill_value: float = 0.0,
) -> tuple[torch.nn.Parameter, tuple[torch.nn.Parameter, int, int, torch.Tensor] | None]:
    """Expand a parameter along ``dim`` preserving ``[:old_size]`` and optionally freezing the prefix."""
    old_size = int(param.shape[dim])
    if new_size < old_size:
        raise ValueError(f"Cannot shrink parameter along dim {dim} from {old_size} to {new_size}.")
    new_shape = list(param.shape)
    new_shape[dim] = new_size
    new_data = torch.full(new_shape, fill_value, dtype=param.dtype, device=param.device)
    slices_old = [slice(None)] * param.ndim
    slices_old[dim] = slice(0, old_size)
    with torch.no_grad():
        new_data[tuple(slices_old)].copy_(param.data)
    new_param = torch.nn.Parameter(new_data, requires_grad=True)
    if freeze_prefix:
        saved = param.detach().clone()

        def _zero_prefix(grad: torch.Tensor) -> torch.Tensor:
            out = grad.clone()
            out[tuple(slices_old)].zero_()
            return out

        new_param.register_hook(_zero_prefix)
        return new_param, (new_param, dim, old_size, saved)
    return new_param, None


def load_query_data(
    cls: type[HDProVI],
    adata: AnnData | Any,
    reference_model: str | Path | HDProVI,
    *,
    ambient_profile: AmbientProfile | None = None,
    measured_proteins_by_sample: Mapping[Any, Sequence[str]] | None = None,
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
    from hdprovi.model._hdprovi import HDProVI

    # 1. Load or clone reference model without mutating caller's reference instance
    if isinstance(reference_model, HDProVI):
        ref_model = reference_model
        ref_state = {k: v.detach().cpu().clone() for k, v in ref_model.module.state_dict().items()}
        ref_registry = copy.deepcopy(ref_model.adata_manager.registry)
        ref_init_params = copy.deepcopy(ref_model.init_params_)
        ref_ambient = copy.deepcopy(getattr(ref_model, "_ambient_profile", None))
        ref_isotypes = copy.deepcopy(getattr(ref_model, "isotype_names", None))
        ref_sample_order = [str(s) for s in ref_model.sample_order]
        ref_batch_order = [
            str(b) for b in ref_model.adata_manager.get_state_registry(REGISTRY_KEYS.BATCH_KEY).categorical_mapping
        ]
        ref_prot_names = [
            str(p) for p in ref_model.adata_manager.get_state_registry(REGISTRY_KEYS.PROTEIN_EXP_KEY).column_names
        ]
        ref_gene_names = [str(g) for g in ref_model.adata_manager.get_state_registry(REGISTRY_KEYS.X_KEY).column_names]
        ref_sp_mask = ref_model.module.sample_protein_mask.detach().cpu().numpy().astype(bool)
        ref_amb_rates = ref_model.module.sample_ambient_rates.detach().cpu().numpy().astype(np.float32)
        ref_amb_log_scale = ref_model.module.sample_ambient_log_scale.detach().cpu().numpy().astype(np.float32)
        ref_noise_model = getattr(ref_model.module, "protein_noise_model", "totalvi")
        ref_sample_key = ref_model.sample_key
        ref_use_mask_channels = bool(getattr(ref_model.module.qu, "use_protein_mask_channels", False))
        ref_u_posterior_loc = ref_model.get_latent_representation(ref_model.adata, give_mean=True, give_z=False)
    else:
        from scvi.model.base._save_load import _load_saved_files

        from hdprovi.model._migration import _legacy_module_aliases, read_v2_sidecars

        v2_meta, ref_ambient, v2_mask = read_v2_sidecars(reference_model)
        with _legacy_module_aliases():
            attr_dict, var_names, ref_state, _ = _load_saved_files(str(reference_model), False, map_location="cpu")
        ref_registry = copy.deepcopy(attr_dict["registry_"])
        ref_init_params = copy.deepcopy(attr_dict["init_params_"])
        ref_sample_key = ref_init_params["non_kwargs"].get("sample_key") or ref_registry["setup_args"].get(
            "sample_key", "sample"
        )
        ref_sample_order = [
            str(s)
            for s in ref_registry["field_registries"][REGISTRY_KEYS.SAMPLE_KEY]["state_registry"]["categorical_mapping"]
        ]
        ref_batch_order = [
            str(b)
            for b in ref_registry["field_registries"][REGISTRY_KEYS.BATCH_KEY]["state_registry"]["categorical_mapping"]
        ]
        ref_prot_names = [
            str(p)
            for p in ref_registry["field_registries"][REGISTRY_KEYS.PROTEIN_EXP_KEY]["state_registry"]["column_names"]
        ]
        ref_gene_names = [str(g) for g in v2_meta["gene_names"]] if v2_meta is not None else [str(g) for g in var_names]
        ref_isotypes = (
            v2_meta.get("isotype_names") if v2_meta is not None else ref_init_params["non_kwargs"].get("isotype_names")
        )
        ref_noise_model = (
            v2_meta.get("protein_noise_model", "totalvi")
            if v2_meta is not None
            else ref_init_params["non_kwargs"].get("protein_noise_model", "totalvi")
        )
        ref_sp_mask = (
            v2_mask.astype(bool)
            if v2_mask is not None
            else np.ones((len(ref_sample_order), len(ref_prot_names)), dtype=bool)
        )
        ref_amb_rates = np.full(
            (len(ref_sample_order), len(ref_prot_names)), 1.0 / len(ref_prot_names), dtype=np.float32
        )
        ref_amb_log_scale = np.zeros(len(ref_sample_order), dtype=np.float32)
        if ref_ambient is not None and ref_ambient.index_key is not None:
            aligned_ref = ref_ambient.align_to_features(ref_prot_names)
            if aligned_ref.index is not None and set(ref_sample_order) <= set(aligned_ref.index):
                ref_amb_rates = aligned_ref.align_to_samples(ref_sample_order).astype(np.float32)
        ref_qu_kw = ref_init_params.get("non_kwargs", {}).get("qu_kwargs") or {}
        ref_use_mask_channels = bool(ref_qu_kw.get("use_protein_mask_channels", not bool(ref_sp_mask.all())))
        ref_u_posterior_loc = None

    # 2. Validate query RNA & protein feature alignment
    is_mudata = hasattr(adata, "mod")
    setup_args = dict(ref_registry["setup_args"])
    if is_mudata:
        modalities = setup_args.get("modalities") or {"rna_layer": "rna", "protein_layer": "prot"}
        r_mod = modalities.get("rna_layer", "rna")
        p_mod = modalities.get("protein_layer", "prot")
        if [str(g) for g in adata.mod[r_mod].var_names] != ref_gene_names:
            raise FeatureMismatchError(
                "Query MuData RNA var_names do not match reference; call prepare_query_mudata()."
            )
        if [str(p) for p in adata.mod[p_mod].var_names] != ref_prot_names:
            raise FeatureMismatchError(
                "Query MuData protein var_names do not match reference; call prepare_query_mudata()."
            )
        query_obs = adata.mod[r_mod].obs.copy()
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

    # 3. Resolve combined sample categories: [ref_samples..., new_query_samples...]
    query_sample_vals = query_obs[ref_sample_key].astype(str)
    unique_query_samples = list(pd.unique(query_sample_vals))
    new_query_samples = [s for s in unique_query_samples if s not in set(ref_sample_order)]
    combined_samples = [*ref_sample_order, *new_query_samples]
    n_ref_samples = len(ref_sample_order)

    # Ensure batch_key exists on query; map unseen batches or keep ref batch categories
    batch_key = setup_args.get("batch_key")
    if batch_key is not None and batch_key in query_obs.columns:
        query_batch_vals = query_obs[batch_key].astype(str)
        # Preserve reference batch codes; map any unseen query batch to ref_batch_order[0] so encoder/decoder
        # one-hot batch dims remain bit-identical while query sample embeddings absorb donor/cohort shifts.
        known_batches = set(ref_batch_order)
        mapped_batches = [b if b in known_batches else ref_batch_order[0] for b in query_batch_vals]
        batch_cat = pd.Categorical(mapped_batches, categories=ref_batch_order)
        if is_mudata:
            adata.mod[r_mod].obs[batch_key] = batch_cat
        else:
            adata.obs[batch_key] = batch_cat

    sample_cat = pd.Categorical(query_sample_vals, categories=combined_samples)
    if is_mudata:
        adata.mod[r_mod].obs[ref_sample_key] = sample_cat
        cls.setup_mudata(
            adata,
            rna_layer=setup_args.get("rna_layer"),
            protein_layer=setup_args.get("protein_layer"),
            sample_key=ref_sample_key,
            batch_key=batch_key,
            labels_key=setup_args.get("labels_key"),
            modalities=setup_args.get("modalities"),
        )
    else:
        adata.obs[ref_sample_key] = sample_cat
        cls.setup_anndata(
            adata,
            layer=setup_args.get("layer"),
            protein_expression_obsm_key=setup_args.get("protein_expression_obsm_key"),
            sample_key=ref_sample_key,
            batch_key=batch_key,
            labels_key=setup_args.get("labels_key"),
        )

    # 4. Build combined (S_ref + S_query, P) sample_protein_mask
    n_total_samples = len(combined_samples)
    n_prots = len(ref_prot_names)
    combined_mask = np.zeros((n_total_samples, n_prots), dtype=bool)
    combined_mask[:n_ref_samples] = ref_sp_mask

    prot_to_idx = {p: i for i, p in enumerate(ref_prot_names)}
    if measured_proteins_by_sample is not None:
        by_s = {str(k): [str(p) for p in v] for k, v in measured_proteins_by_sample.items()}
        for idx_q, sid in enumerate(new_query_samples, start=n_ref_samples):
            if sid not in by_s:
                raise MaskConfigurationError(f"measured_proteins_by_sample is missing query sample {sid!r}.")
            unknown_p = sorted(set(by_s[sid]) - set(prot_to_idx))
            if unknown_p:
                raise MaskConfigurationError(
                    f"Unknown protein(s) in measured_proteins_by_sample[{sid!r}]: {unknown_p}."
                )
            for p in by_s[sid]:
                combined_mask[idx_q, prot_to_idx[p]] = True
    elif "_hdprovi_query_measured_proteins" in adata.uns:
        measured_list = [str(p) for p in adata.uns["_hdprovi_query_measured_proteins"]]
        for idx_q in range(n_ref_samples, n_total_samples):
            for p in measured_list:
                if p in prot_to_idx:
                    combined_mask[idx_q, prot_to_idx[p]] = True
    else:
        # Auto-infer from query protein counts per new sample
        mgr = cls._get_most_recent_anndata_manager(adata)
        p_mat = mgr.get_from_registry(REGISTRY_KEYS.PROTEIN_EXP_KEY)
        p_arr = (
            np.asarray(p_mat.toarray(), dtype=np.float64)
            if sparse.issparse(p_mat)
            else (
                p_mat.to_numpy(dtype=np.float64)
                if isinstance(p_mat, pd.DataFrame)
                else np.asarray(p_mat, dtype=np.float64)
            )
        )
        s_codes = np.asarray(mgr.get_from_registry(REGISTRY_KEYS.SAMPLE_KEY), dtype=int).reshape(-1)
        for idx_q in range(n_ref_samples, n_total_samples):
            rows = s_codes == idx_q
            if rows.any():
                combined_mask[idx_q] = p_arr[rows].sum(axis=0) > 0

    # 5. Build combined ambient buffers (RNA-only query samples do not require ambient_profile)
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
        if aligned_q_amb.index_key is not None:
            q_rates = aligned_q_amb.align_to_samples(citeseq_new_samples).astype(np.float32)
            idx_map = {str(k): i for i, k in enumerate(aligned_q_amb.index or ())}
            row_totals = (
                np.asarray(aligned_q_amb.droplet_counts, dtype=np.float64).sum(axis=-1)
                if aligned_q_amb.droplet_counts is not None
                else None
            )
            for row_i, sid in enumerate(citeseq_new_samples):
                s_pos = combined_samples.index(sid)
                combined_amb_rates[s_pos] = q_rates[row_i]
                if row_totals is not None and aligned_q_amb.n_empty_droplets is not None and sid in idx_map:
                    n_emp = max(int(aligned_q_amb.n_empty_droplets.get(sid, 1)), 1)
                    combined_amb_log_scale[s_pos] = float(np.log(max(float(row_totals[idx_map[sid]]) / n_emp, 1e-3)))
        else:
            p_vec = np.asarray(aligned_q_amb.profile, dtype=np.float32).reshape(-1)
            for sid in citeseq_new_samples:
                combined_amb_rates[combined_samples.index(sid)] = p_vec

    # 6. Instantiate query model with reference architecture + expanded sample count, then load ref weights
    non_kwargs = dict(ref_init_params.get("non_kwargs", {}))
    model_kwargs = dict(ref_init_params.get("kwargs", {}).get("model_kwargs", {}))
    for drop_k in ("ambient_profile", "measured_proteins_by_sample"):
        non_kwargs.pop(drop_k, None)
        model_kwargs.pop(drop_k, None)

    # Supply a valid ambient_profile to __init__ when reference used ambient mode
    init_ambient = ref_ambient if ref_ambient is not None else ambient_profile
    if ref_noise_model != "totalvi" and init_ambient is None:
        # RNA-only query mapped onto a saved ambient reference without sidecar profile
        init_ambient = AmbientProfile(
            feature_names=ref_prot_names,
            profile=np.full(n_prots, 1.0 / n_prots, dtype=np.float64),
            log1p_mean=np.zeros(n_prots, dtype=np.float64),
            log1p_sd=np.ones(n_prots, dtype=np.float64),
            dsb_log_mean=np.zeros(n_prots, dtype=np.float64),
            dsb_log_sd=np.ones(n_prots, dtype=np.float64),
            n_cell_free=100,
            settings={"source": "query_rna_only_placeholder"},
        )
    elif init_ambient is not None and init_ambient.index_key is not None:
        # Collapse to 1D placeholder for constructor; we immediately overwrite with exact combined per-sample buffers
        init_ambient = AmbientProfile(
            feature_names=ref_prot_names,
            profile=combined_amb_rates.mean(axis=0).astype(np.float64),
            log1p_mean=np.zeros(n_prots, dtype=np.float64),
            log1p_sd=np.ones(n_prots, dtype=np.float64),
            dsb_log_mean=np.zeros(n_prots, dtype=np.float64),
            dsb_log_sd=np.ones(n_prots, dtype=np.float64),
            n_cell_free=100,
            settings={"source": "query_combined"},
        )

    qu_kw = dict(non_kwargs.get("qu_kwargs") or {})
    qu_kw["use_protein_mask_channels"] = ref_use_mask_channels
    non_kwargs["qu_kwargs"] = qu_kw
    non_kwargs["protein_noise_model"] = ref_noise_model
    non_kwargs["isotype_names"] = ref_isotypes
    non_kwargs["ambient_profile"] = init_ambient
    non_kwargs["measured_proteins_by_sample"] = {
        sid: [ref_prot_names[j] for j in np.flatnonzero(combined_mask[i])] for i, sid in enumerate(combined_samples)
    }
    from hdprovi.model._hdprovi import _LOADING_CHECKPOINT

    token = _LOADING_CHECKPOINT.set(True)
    try:
        query_model = cls(adata, **non_kwargs, **model_kwargs)
    finally:
        _LOADING_CHECKPOINT.reset(token)

    # 7. Load reference state dict (surgically copying [:S_ref] into all expanded sample tables)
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

    # 8. Apply surgical parameter freezing & reference-row gradient + weight-decay guards
    query_model.module.configure_query_surgery(
        n_ref_samples=n_ref_samples,
        freeze_encoder=freeze_encoder,
        freeze_decoder=freeze_decoder,
        freeze_reference_samples=freeze_reference_samples,
        freeze_nuisance=freeze_nuisance,
    )
    query_model._is_query_model = True
    query_model._n_ref_samples = n_ref_samples
    query_model._ref_sample_names = ref_sample_order
    query_model._query_sample_names = new_query_samples
    query_model._ref_u_posterior_loc = ref_u_posterior_loc
    query_model.is_trained_ = False
    return query_model
