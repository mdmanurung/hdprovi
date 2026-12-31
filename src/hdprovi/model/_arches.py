"""Surgical query-to-reference mapping (ArchesMixin-style) for HDProVI v2.0."""

from __future__ import annotations

import copy
import tempfile
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import torch
from anndata import AnnData
from scipy import sparse
from scvi import REGISTRY_KEYS

from hdprovi._contracts import validate_count_matrix, validate_sample_metadata
from hdprovi._exceptions import AmbientProfileError, FeatureMismatchError, MaskConfigurationError
from hdprovi.preprocessing._ambient import AmbientProfile, _coerce_row_key

if TYPE_CHECKING:
    from collections.abc import Sequence

    from hdprovi.model._hdprovi import HDProVI
    from hdprovi.preprocessing._rna_ambient import RnaAmbientProfile


def _check_unprefixed_folder(folder: str | Path) -> None:
    """Raise a clear error for a folder saved with ``prefix=``, which query mapping by path cannot read."""
    path = Path(folder)
    if path.is_dir() and not (path / "model.pt").exists():
        prefixed = sorted(p.name for p in path.glob("*model.pt"))
        if prefixed:
            raise FeatureMismatchError(
                f"Reference folder {str(path)!r} holds {prefixed} but no 'model.pt': it was saved with prefix=. "
                "Load it with HDProVI.load(folder, prefix=...) and pass the loaded model instead of the path."
            )


def _extract_reference_spec(reference_model: str | Path | HDProVI) -> dict[str, Any]:
    """Read reference gene names, protein names, and setup args from a model or checkpoint dir."""
    from hdprovi.model._hdprovi import HDProVI
    from hdprovi.model._migration import read_rna_ambient_sidecar, read_v2_sidecars

    if isinstance(reference_model, HDProVI):
        mgr = reference_model.adata_manager
        setup_args = dict(mgr.registry.get("setup_args", {}))
        genes = [str(g) for g in mgr.get_state_registry(REGISTRY_KEYS.X_KEY).column_names]
        proteins = [str(p) for p in mgr.get_state_registry(REGISTRY_KEYS.PROTEIN_EXP_KEY).column_names]
        is_mudata = hasattr(reference_model.adata, "mod")
        gene_ids: list[str] | None = None
        ref_rna_ad = (
            reference_model.adata.mod[(setup_args.get("modalities") or {}).get("rna_layer", "rna")]
            if is_mudata and (setup_args.get("modalities") or {}).get("rna_layer", "rna") in reference_model.adata.mod
            else (None if is_mudata else reference_model.adata)
        )
        if ref_rna_ad is not None and "gene_ids" in ref_rna_ad.var.columns and len(ref_rna_ad.var) == len(genes):
            cand = [str(g) for g in ref_rna_ad.var["gene_ids"]]
            if len(set(cand)) == len(cand):
                gene_ids = cand
        if gene_ids is None:
            rna_prof = getattr(reference_model, "_rna_ambient_profile", None)
            if rna_prof is not None and rna_prof.gene_ids is not None and len(rna_prof.gene_ids) == len(genes):
                gene_ids = [str(g) for g in rna_prof.gene_ids]
        return {
            "genes": genes,
            "gene_ids": gene_ids,
            "proteins": proteins,
            "setup_args": setup_args,
            "sample_key": reference_model.sample_key,
            "batch_key": setup_args.get("batch_key"),
            "protein_key": setup_args.get("protein_expression_obsm_key"),
            "layer": setup_args.get("layer") or setup_args.get("rna_layer"),
            "protein_layer": setup_args.get("protein_layer"),
            "modalities": setup_args.get("modalities"),
            "is_mudata": is_mudata,
            "registry": mgr.registry,
        }

    _check_unprefixed_folder(reference_model)
    meta, _, _ = read_v2_sidecars(reference_model)
    from hdprovi._scvi_compat import _load_saved_files
    from hdprovi.model._migration import HUB_SIDECAR_ATTR, unpack_hub_sidecar_bundle

    attr_dict, _, _, _ = _load_saved_files(str(reference_model), False, map_location="cpu")
    rna_prof = read_rna_ambient_sidecar(reference_model)
    if meta is None and isinstance(attr_dict, dict) and HUB_SIDECAR_ATTR in attr_dict:
        meta, _, _, embedded_rna = unpack_hub_sidecar_bundle(attr_dict.get(HUB_SIDECAR_ATTR))
        if rna_prof is None:
            rna_prof = embedded_rna
    if meta is not None:
        setup_args = dict(attr_dict["registry_"]["setup_args"])
        genes = [str(g) for g in meta["gene_names"]]
        gene_ids = (
            [str(g) for g in rna_prof.gene_ids]
            if rna_prof is not None and rna_prof.gene_ids is not None and len(rna_prof.gene_ids) == len(genes)
            else None
        )
        return {
            "genes": genes,
            "gene_ids": gene_ids,
            "proteins": [str(p) for p in meta["protein_names"]],
            "setup_args": setup_args,
            "sample_key": setup_args.get("sample_key", "sample"),
            "batch_key": setup_args.get("batch_key"),
            "protein_key": setup_args.get("protein_expression_obsm_key"),
            "layer": setup_args.get("layer") or setup_args.get("rna_layer"),
            "protein_layer": setup_args.get("protein_layer"),
            "modalities": setup_args.get("modalities"),
            "is_mudata": "modalities" in setup_args and setup_args["modalities"] is not None,
            "registry": attr_dict["registry_"],
        }
    raise FeatureMismatchError(
        f"Reference checkpoint {reference_model!r} lacks checkpoint metadata (hdprovi_meta.json); "
        "pass a v2.x/v3.x checkpoint folder or a loaded HDProVI instance."
    )


def _category_lookup(categories: Sequence[Any]) -> dict[str, Any]:
    """Map the string forms of each category (``2``, ``2.0`` and ``"2"`` agree) to the category itself."""
    lookup = {_coerce_row_key(c): c for c in categories}
    lookup.update({str(c): c for c in categories})
    return lookup


def _match_categories(values: pd.Series, categories: Sequence[Any]) -> tuple[np.ndarray, list[Any], int]:
    """Reference category of each value, as an object array (``None`` where unmatched).

    Returns the matched values, the distinct unmatched values, and the count of missing values.
    """
    lookup = _category_lookup(categories)
    missing = values.isna().to_numpy()
    out = np.empty(len(values), dtype=object)
    unseen: list[Any] = []
    codes = {}
    for v in pd.unique(values[~missing]):
        hit = lookup.get(str(v), lookup.get(_coerce_row_key(v)))
        codes[v] = hit
        if hit is None:
            unseen.append(v)
    for i, (v, is_na) in enumerate(zip(values.to_numpy(), missing, strict=True)):
        out[i] = None if is_na else codes[v]
    return out, unseen, int(missing.sum())


def _reference_coded_columns(
    obs: pd.DataFrame,
    registry: Mapping[str, Any],
    *,
    stacklevel: int = 3,
) -> dict[tuple[str, str], pd.Categorical]:
    """Query obs columns coded with the reference categories, keyed by ``(setup argument, column)``.

    Sample ids become strings. A missing or unknown batch, panel, or label takes the first
    reference category, with a warning. Categorical covariates must use reference levels.
    """
    setup_args = registry.get("setup_args", {})
    fields = registry.get("field_registries", {})
    coded: dict[tuple[str, str], pd.Categorical] = {}
    n_obs = obs.shape[0]

    sample_key = setup_args.get("sample_key")
    if sample_key is not None and sample_key in obs.columns and not obs[sample_key].isna().any():
        raw_vals = obs[sample_key]
        raw_unique = list(pd.unique(raw_vals))
        canon_by_raw: dict[str, list[Any]] = {}
        for rv in raw_unique:
            canon_by_raw.setdefault(_coerce_row_key(rv), []).append(rv)
        intra_collisions = {k: vs for k, vs in canon_by_raw.items() if len(vs) > 1}
        if intra_collisions:
            raise ValueError(
                f"Query obs[{sample_key!r}] contains distinct sample IDs that collide after "
                f"canonicalization: {intra_collisions}."
            )
        sample_vals = [_coerce_row_key(v) for v in raw_vals.to_numpy()]
        coded[("sample_key", sample_key)] = pd.Categorical(sample_vals, categories=list(dict.fromkeys(sample_vals)))

    fallbacks = [("batch_key", REGISTRY_KEYS.BATCH_KEY, "batch"), ("panel_key", "panel", "panel")]
    for arg_name, field_name, what in fallbacks:
        col = setup_args.get(arg_name)
        if col is None or field_name not in fields:
            continue
        ref_order = [str(c) for c in fields[field_name]["state_registry"]["categorical_mapping"]]
        if col in obs.columns:
            matched, unseen, n_missing = _match_categories(obs[col], ref_order)
        else:
            matched, unseen, n_missing = np.full(n_obs, None, dtype=object), [], n_obs
        unmatched = np.array([m is None for m in matched], dtype=bool)
        if unmatched.any():
            where = (
                f"lacks the reference {what} column {col!r}"
                if col not in obs.columns
                else (
                    f"has {int(unmatched.sum())} cells in obs[{col!r}] with a {what} the reference does not have "
                    f"({unseen[:5]}{' ...' if len(unseen) > 5 else ''}; {n_missing} missing)"
                )
            )
            warnings.warn(
                f"The query {where}. These cells are decoded as reference {what} {ref_order[0]!r}. Set obs[{col!r}] "
                f"to the reference {what} closest to the query to choose another one.",
                UserWarning,
                stacklevel=stacklevel,
            )
            matched[unmatched] = ref_order[0]
        coded[(arg_name, col)] = pd.Categorical(matched, categories=ref_order)

    labels_key = setup_args.get("labels_key")
    if labels_key is not None and REGISTRY_KEYS.LABELS_KEY in fields:
        ref_labels = list(fields[REGISTRY_KEYS.LABELS_KEY]["state_registry"]["categorical_mapping"])
        if labels_key in obs.columns:
            matched, unseen, n_missing = _match_categories(obs[labels_key], ref_labels)
        else:
            matched, unseen, n_missing = np.full(n_obs, None, dtype=object), ["<no column>"], n_obs
        unmatched = np.array([m is None for m in matched], dtype=bool)
        if unmatched.any():
            warnings.warn(
                f"Query obs[{labels_key!r}] holds labels the reference does not have ({unseen[:5]}; {n_missing} "
                f"missing). The query model codes them as {ref_labels[0]!r}. A prepared query keeps its own "
                f"labels in obs[{labels_key + '_query'!r}].",
                UserWarning,
                stacklevel=stacklevel,
            )
            matched[unmatched] = ref_labels[0]
        coded[("labels_key", labels_key)] = pd.Categorical(matched, categories=ref_labels)

    cov_keys = setup_args.get("categorical_covariate_keys") or []
    if cov_keys and REGISTRY_KEYS.CAT_COVS_KEY in fields:
        mappings = fields[REGISTRY_KEYS.CAT_COVS_KEY]["state_registry"]["mappings"]
        for col in cov_keys:
            if col not in obs.columns:
                raise KeyError(f"Query metadata lacks the reference categorical covariate {col!r}.")
            ref_levels = list(mappings[col])
            matched, unseen, n_missing = _match_categories(obs[col], ref_levels)
            if unseen or n_missing:
                raise ValueError(
                    f"Query obs[{col!r}] holds levels the reference does not have ({unseen[:5]}; {n_missing} "
                    f"missing). The frozen reference has no embedding for them; use the reference levels "
                    f"{ref_levels}."
                )
            coded[("categorical_covariate_keys", col)] = pd.Categorical(matched, categories=ref_levels)
    return coded


def _align_matrix_columns(
    matrix: Any,
    source_names: Sequence[str],
    target_names: Sequence[str],
    *,
    preserve_sparse: bool = False,
) -> tuple[np.ndarray | sparse.csr_matrix, list[str]]:
    """Align a 2D count matrix from ``source_names`` onto exact ``target_names`` order (zero-pad missing)."""
    src = [str(n) for n in source_names]
    tgt = [str(n) for n in target_names]
    if len(set(src)) != len(src):
        seen: set[str] = set()
        dups = sorted({n for n in src if n in seen or seen.add(n)})
        raise FeatureMismatchError(f"Source feature names contain duplicates: {dups[:10]}.")
    if len(set(tgt)) != len(tgt):
        seen_t: set[str] = set()
        dups_t = sorted({n for n in tgt if n in seen_t or seen_t.add(n)})
        raise FeatureMismatchError(f"Target feature names contain duplicates: {dups_t[:10]}.")
    src_map = {name: i for i, name in enumerate(src)}
    n_obs = int(matrix.shape[0])
    src_idx: list[int] = []
    tgt_idx: list[int] = []
    present: list[str] = []
    for j, name in enumerate(tgt):
        if name in src_map:
            src_idx.append(src_map[name])
            tgt_idx.append(j)
            present.append(name)
    if preserve_sparse and sparse.issparse(matrix):
        if not src_idx:
            return sparse.csr_matrix((n_obs, len(tgt)), dtype=np.float32), present
        proj = sparse.csr_matrix(
            (np.ones(len(src_idx), dtype=np.float32), (np.asarray(src_idx), np.asarray(tgt_idx))),
            shape=(len(src), len(tgt)),
            dtype=np.float32,
        )
        out_csr = (matrix.tocsr().astype(np.float32, copy=False) @ proj).tocsr()
        return out_csr, present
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
    if src_idx:
        out[:, np.asarray(tgt_idx)] = dense[:, np.asarray(src_idx)]
    return out, present


def _check_overlap(
    present_genes: Sequence[str],
    ref_genes: Sequence[str],
    *,
    n_query_proteins: int,
    measured_proteins: Sequence[str],
) -> None:
    """Raise when no reference gene is in the query; warn on low gene overlap or no matching protein."""
    from hdprovi._scvi_compat import MIN_VAR_NAME_RATIO

    if not present_genes:
        raise FeatureMismatchError(
            "None of the reference genes is in the query, so the query RNA would be all zeros. Check that the "
            "query and the reference name genes the same way (for example both symbols or both Ensembl IDs)."
        )
    ratio = len(present_genes) / max(len(ref_genes), 1)
    if ratio < MIN_VAR_NAME_RATIO:
        warnings.warn(
            f"The query holds {len(present_genes)} of {len(ref_genes)} reference genes ({ratio:.0%}); the missing "
            "ones are set to zero counts, which may map the query poorly.",
            UserWarning,
            stacklevel=3,
        )
    if n_query_proteins > 0 and not measured_proteins:
        warnings.warn(
            f"The query has {n_query_proteins} proteins but none matches a reference protein name, so it is "
            "mapped as an RNA-only query. Rename the query proteins to the reference names to use them.",
            UserWarning,
            stacklevel=3,
        )


def _write_coded_column(
    obs: pd.DataFrame,
    col: str,
    values: pd.Categorical,
    *,
    original: pd.Series | None = None,
) -> None:
    """Write a coded column; a batch, panel or label value it replaced is kept in ``obs[col + "_query"]``."""
    src = original if original is not None else (obs[col] if col in obs.columns else None)
    if src is not None:
        before = [None if pd.isna(v) else _coerce_row_key(v) for v in src.to_numpy()]
        after = [_coerce_row_key(v) for v in np.asarray(values, dtype=object)]
        if before != after and f"{col}_query" not in obs.columns:
            obs[f"{col}_query"] = src.to_numpy()
    obs[col] = values


def _aligned_var_with_gene_ids(
    src_var: pd.DataFrame,
    ref_genes: Sequence[str],
    ref_gene_ids: Sequence[str] | None,
) -> pd.DataFrame:
    """Construct aligned ``var`` DataFrame on ``ref_genes``, preserving ``gene_ids`` when present."""
    new_var = pd.DataFrame(index=pd.Index(ref_genes, name=src_var.index.name))
    has_src_ids = "gene_ids" in src_var.columns
    if has_src_ids or ref_gene_ids is not None:
        src_id_map = (
            dict(zip([str(g) for g in src_var.index], [str(v) for v in src_var["gene_ids"]], strict=True))
            if has_src_ids
            else {}
        )
        aligned_ids = [
            src_id_map[g] if g in src_id_map else (str(ref_gene_ids[j]) if ref_gene_ids is not None else str(g))
            for j, g in enumerate(ref_genes)
        ]
        new_var["gene_ids"] = aligned_ids
    return new_var


def _keep_previous_measured(measured: list[str], uns: Mapping[str, Any]) -> list[str]:
    """A query prepared before keeps its own measured list: zero-padded proteins stay unmeasured."""
    previous = uns.get("_hdprovi_query_measured_proteins")
    if previous is None:
        return measured
    keep = {str(p) for p in previous}
    return [p for p in measured if p in keep]


def prepare_query_anndata(
    adata: AnnData,
    reference_model: str | Path | HDProVI,
    *,
    inplace: bool = False,
) -> AnnData:
    """Align a query ``AnnData`` (CITE-seq or RNA-only) to a trained reference ``HDProVI``.

    - RNA genes are reordered to exact reference order; extra genes are dropped and missing
      genes are zero-padded. No shared gene raises :class:`~hdprovi.FeatureMismatchError`;
      fewer than 80% of the reference genes warns, as in scvi-tools.
    - If ``protein_expression_obsm_key`` is present as a DataFrame, or as an array named by
      the reference's ``protein_names_uns_key`` entry in ``adata.uns``, proteins are aligned
      by name to exact reference order and unmeasured proteins are zero-padded. An unnamed
      array of reference width is taken to be in reference order. If absent (RNA-only
      query), an all-zero protein DataFrame is created.
    - Measured reference protein names are recorded in
      ``adata.uns["_hdprovi_query_measured_proteins"]``. A query prepared before keeps its
      list, so zero-padded proteins stay unmeasured. :meth:`~hdprovi.HDProVI.load_query_data`
      applies the list only to query samples with any nonzero protein count.
    - Sample ids are written as strings, and batch, panel, label and categorical covariate
      columns are coded with the reference categories. A missing or unknown batch or panel is
      set to the first reference one, with a warning; an unknown covariate level raises.
    """
    if hasattr(adata, "mod"):
        raise TypeError("prepare_query_anndata requires an AnnData; use prepare_query_mudata() for MuData.")
    spec = _extract_reference_spec(reference_model)
    if spec["is_mudata"]:
        raise TypeError(
            "Reference model was registered with MuData; use prepare_query_mudata() instead of prepare_query_anndata()."
        )
    ref_genes: list[str] = spec["genes"]
    ref_prots: list[str] = spec["proteins"]
    rna_layer = spec["layer"]
    prot_key = spec["protein_key"] or "protein"
    names_key = spec["setup_args"].get("protein_names_uns_key")

    src_rna = adata.layers[rna_layer] if (rna_layer is not None and rna_layer in adata.layers) else adata.X
    validate_count_matrix(src_rna, name="query RNA")
    aligned_rna, present_genes = _align_matrix_columns(src_rna, list(adata.var_names), ref_genes, preserve_sparse=True)

    obs_copy = adata.obs.copy()
    new_var = _aligned_var_with_gene_ids(adata.var, ref_genes, spec.get("gene_ids"))
    prepared = AnnData(X=aligned_rna.copy(), obs=obs_copy, var=new_var)
    if rna_layer is not None:
        prepared.layers[rna_layer] = aligned_rna.copy()
    for k, v in adata.uns.items():
        if not str(k).startswith("_scvi"):
            prepared.uns[k] = copy.deepcopy(v)

    n_query_prots = 0
    if prot_key in adata.obsm:
        raw_prot = adata.obsm[prot_key]
        validate_count_matrix(
            raw_prot.to_numpy() if isinstance(raw_prot, pd.DataFrame) else raw_prot, name="query protein"
        )
        n_query_prots = int(raw_prot.shape[1])
        uns_names = adata.uns.get(names_key) if names_key is not None else None
        if isinstance(raw_prot, pd.DataFrame):
            aligned_prot, measured_prots = _align_matrix_columns(raw_prot, list(raw_prot.columns), ref_prots)
        elif uns_names is not None:
            if len(uns_names) != raw_prot.shape[1]:
                raise FeatureMismatchError(
                    f"adata.uns[{names_key!r}] names {len(uns_names)} proteins but adata.obsm[{prot_key!r}] has "
                    f"{raw_prot.shape[1]} columns."
                )
            aligned_prot, measured_prots = _align_matrix_columns(raw_prot, list(uns_names), ref_prots)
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
    _check_overlap(present_genes, ref_genes, n_query_proteins=n_query_prots, measured_proteins=measured_prots)
    measured_prots = _keep_previous_measured(measured_prots, adata.uns)

    coded = _reference_coded_columns(prepared.obs, spec["registry"], stacklevel=3)
    for (arg_name, col), values in coded.items():
        if arg_name in ("batch_key", "panel_key", "labels_key"):
            _write_coded_column(prepared.obs, col, values)
        else:
            prepared.obs[col] = values
    prepared.obsm[prot_key] = pd.DataFrame(aligned_prot, index=prepared.obs_names, columns=ref_prots)
    if names_key is not None:
        prepared.uns[names_key] = list(ref_prots)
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
    """Align a query ``MuData`` (full/partial CITE-seq or RNA-only) to a reference ``HDProVI``.

    ``rna_mod`` and ``prot_mod`` name the query's modalities when they differ from the
    reference's; the returned ``MuData`` uses the reference's modality names. Genes and
    proteins are aligned, and sample, batch, panel, label and covariate columns are coded,
    as in :func:`prepare_query_anndata`; each coded column is written where the reference
    reads it (top-level ``obs`` or a modality's ``obs``).
    """
    import mudata as md

    if not hasattr(mdata, "mod"):
        raise TypeError("prepare_query_mudata requires a MuData; use prepare_query_anndata() for AnnData.")
    spec = _extract_reference_spec(reference_model)
    if not spec["is_mudata"]:
        raise TypeError(
            "Reference model was registered with AnnData; use prepare_query_anndata() instead of prepare_query_mudata()."
        )
    ref_genes: list[str] = spec["genes"]
    ref_prots: list[str] = spec["proteins"]
    modalities = spec.get("modalities") or {}
    ref_r_mod = modalities.get("rna_layer") or "rna"
    ref_p_mod = modalities.get("protein_layer") or "prot"
    r_mod = rna_mod or ref_r_mod
    p_mod = prot_mod or ref_p_mod
    rna_layer = spec["layer"]
    prot_layer = spec["protein_layer"]

    if r_mod not in mdata.mod:
        raise KeyError(f"RNA modality {r_mod!r} is absent from query MuData modalities {list(mdata.mod.keys())}.")
    src_rna_ad = mdata.mod[r_mod]
    src_rna = (
        src_rna_ad.layers[rna_layer] if (rna_layer is not None and rna_layer in src_rna_ad.layers) else src_rna_ad.X
    )
    validate_count_matrix(src_rna, name="query MuData RNA")
    aligned_rna, present_genes = _align_matrix_columns(
        src_rna, list(src_rna_ad.var_names), ref_genes, preserve_sparse=True
    )
    new_rna = AnnData(
        X=aligned_rna.copy(),
        obs=src_rna_ad.obs.copy(),
        var=_aligned_var_with_gene_ids(src_rna_ad.var, ref_genes, spec.get("gene_ids")),
    )
    if rna_layer is not None:
        new_rna.layers[rna_layer] = aligned_rna.copy()

    if p_mod in mdata.mod:
        src_prot_ad = mdata.mod[p_mod]
        if src_prot_ad.obs_names.equals(src_rna_ad.obs_names):
            src_prot = (
                src_prot_ad.layers[prot_layer]
                if (prot_layer is not None and prot_layer in src_prot_ad.layers)
                else src_prot_ad.X
            )
            validate_count_matrix(src_prot, name="query MuData protein")
            aligned_prot, measured_prots = _align_matrix_columns(src_prot, list(src_prot_ad.var_names), ref_prots)
            n_query_prots = int(src_prot_ad.n_vars)
            prot_obs = src_prot_ad.obs.copy()
        else:
            if not src_rna_ad.obs_names.is_unique or not src_prot_ad.obs_names.is_unique:
                raise ValueError("Query MuData RNA and protein modalities must have unique obs_names.")
            extra_cells = src_prot_ad.obs_names.difference(src_rna_ad.obs_names)
            if len(extra_cells) > 0:
                raise ValueError(
                    f"Query MuData protein modality {p_mod!r} contains {len(extra_cells)} cell(s) absent from "
                    f"RNA modality {r_mod!r}; subset to cells present in {r_mod!r} first."
                )
            row_pos = src_rna_ad.obs_names.get_indexer(src_prot_ad.obs_names)
            src_prot = (
                src_prot_ad.layers[prot_layer]
                if (prot_layer is not None and prot_layer in src_prot_ad.layers)
                else src_prot_ad.X
            )
            validate_count_matrix(src_prot, name="query MuData protein")
            sub_aligned, measured_prots = _align_matrix_columns(src_prot, list(src_prot_ad.var_names), ref_prots)
            aligned_prot = np.zeros((new_rna.n_obs, len(ref_prots)), dtype=np.float32)
            aligned_prot[row_pos] = sub_aligned
            n_query_prots = int(src_prot_ad.n_vars)
            prot_obs = src_prot_ad.obs.reindex(src_rna_ad.obs_names)
    else:
        aligned_prot = np.zeros((new_rna.n_obs, len(ref_prots)), dtype=np.float32)
        measured_prots = []
        n_query_prots = 0
        prot_obs = src_rna_ad.obs.copy()
    _check_overlap(present_genes, ref_genes, n_query_proteins=n_query_prots, measured_proteins=measured_prots)
    measured_prots = _keep_previous_measured(measured_prots, mdata.uns)

    new_prot = AnnData(
        X=aligned_prot.copy(),
        obs=prot_obs,
        var=pd.DataFrame(index=pd.Index(ref_prots)),
    )
    if prot_layer is not None:
        new_prot.layers[prot_layer] = aligned_prot.copy()

    prepared = md.MuData({ref_r_mod: new_rna, ref_p_mod: new_prot})
    # Preserve top-level MuData obs columns and non-_scvi uns entries
    if hasattr(mdata, "obs") and len(mdata.obs.columns) > 0:
        for col in mdata.obs.columns:
            if col not in prepared.obs.columns:
                prepared.obs[col] = mdata.obs[col].reindex(prepared.obs_names)
    if hasattr(mdata, "uns"):
        for k, v in mdata.uns.items():
            if not str(k).startswith("_scvi"):
                prepared.uns[k] = copy.deepcopy(v)

    # Code the query columns with the reference categories and put them where the reference reads them.
    query_obs = mdata.obs.reindex(prepared.obs_names).copy()
    for src in (src_rna_ad.obs, prot_obs):
        for col in src.columns:
            if col not in query_obs.columns:
                query_obs[col] = src[col].reindex(prepared.obs_names)
    coded = _reference_coded_columns(query_obs, spec["registry"], stacklevel=3)
    for (arg_name, col), values in coded.items():
        target_mod = modalities.get(arg_name)
        keep = arg_name in ("batch_key", "panel_key", "labels_key")
        orig_series = query_obs[col] if col in query_obs.columns else None
        targets = [prepared.mod[target_mod].obs] if target_mod in prepared.mod else []
        if target_mod not in prepared.mod or col in prepared.obs.columns:
            targets.append(prepared.obs)
        for obs in targets:
            if keep:
                _write_coded_column(obs, col, values, original=orig_series)
            else:
                obs[col] = values
    # Copy auxiliary uncoded reference metadata columns into the modality/obs where the reference reads them.
    passthrough_cols: list[tuple[str, str]] = []
    for arg_name in ("unstained_key", "donor_key", "size_factor_key"):
        col = spec["setup_args"].get(arg_name)
        if col is not None and col in query_obs.columns:
            passthrough_cols.append((arg_name, col))
    for col in spec["setup_args"].get("continuous_covariate_keys") or ():
        if col in query_obs.columns:
            passthrough_cols.append(("continuous_covariate_keys", col))
    for arg_name, col in passthrough_cols:
        target_mod = modalities.get(arg_name)
        if target_mod in prepared.mod:
            if col not in prepared.mod[target_mod].obs.columns:
                prepared.mod[target_mod].obs[col] = query_obs[col].reindex(prepared.obs_names)
        elif col not in prepared.obs.columns:
            prepared.obs[col] = query_obs[col].reindex(prepared.obs_names)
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
    n_emp_map = {_coerce_row_key(k): int(v) for k, v in profile.n_empty_droplets.items()}
    row_totals = np.atleast_2d(np.asarray(profile.droplet_counts, dtype=np.float64)).sum(axis=-1)
    log_scales = np.zeros(len(sample_order), dtype=np.float32)
    for s_i, (sid, ok) in enumerate(zip(sample_order, has_prot_mask, strict=True)):
        if not ok:
            continue
        key = _coerce_row_key(sid)
        if sample_to_group is not None:
            if key not in sample_to_group:
                raise AmbientProfileError(
                    f"Sample {sid!r} is missing from sample_to_group when computing sample_ambient_log_scale."
                )
            key = _coerce_row_key(sample_to_group[key])
        if key not in idx_map:
            raise AmbientProfileError(
                f"AmbientProfile.index is missing key {key!r} (for sample {sid!r}) when computing "
                "sample_ambient_log_scale."
            )
        if key not in n_emp_map or n_emp_map[key] <= 0:
            raise AmbientProfileError(
                f"AmbientProfile.n_empty_droplets is missing a positive entry for key {key!r} "
                f"(for sample {sid!r}); refusing to default n_empty_droplets to 1."
            )
        mean_emp = float(row_totals[idx_map[key]]) / n_emp_map[key]
        log_scales[s_i] = float(np.log(max(mean_emp, 1e-3)))
    return log_scales


def _rates_by_batch(
    batch_rates: np.ndarray,
    sample_batch: Sequence[int] | None,
    samples: Sequence[str],
    has_protein: np.ndarray,
    modal_share: Sequence[float] | None = None,
) -> np.ndarray:
    """One ambient row per reference sample: the row of the batch holding most of its cells."""
    batch = np.full(len(samples), -1) if sample_batch is None else np.asarray(sample_batch, dtype=int)
    unknown = [s for s, b, ok in zip(samples, batch, has_protein, strict=True) if ok and b < 0]
    if unknown:
        raise AmbientProfileError(
            f"The batch of reference sample(s) {unknown} is unknown, so their ambient profile cannot be chosen. "
            "Load the reference with training data that holds them and pass the loaded model to load_query_data()."
        )
    if modal_share is not None and len(modal_share) == len(samples):
        split = [
            f"{s} ({share:.0%})"
            for s, share, ok in zip(samples, np.asarray(modal_share, dtype=float), has_protein, strict=True)
            if ok and np.isfinite(share) and share < 1.0
        ]
        if split:
            warnings.warn(
                f"Reference sample(s) {split[:5]}{' ...' if len(split) > 5 else ''} have cells in more than one "
                "batch (share of cells in the main batch shown). The query model gives each reference sample the "
                "ambient profile of its main batch, so their other cells decode with another ambient profile than "
                "in the reference model.",
                UserWarning,
                stacklevel=4,
            )
    return np.asarray(batch_rates, dtype=np.float32)[np.maximum(batch, 0)]


def _pad_profile_to_reference(
    profile: AmbientProfile, ref_prot_names: Sequence[str], measured: np.ndarray
) -> AmbientProfile:
    """Project and zero-pad a query profile onto the reference protein axis.

    Every protein a query sample measures must be present in ``profile``. Extra proteins
    outside ``ref_prot_names`` (a superset query panel) are dropped and each row is
    renormalized over the shared reference proteins before zero-padding unmeasured
    reference proteins.
    """
    own = set(profile.feature_names)
    lacking = [p for p in ref_prot_names if p not in own]
    extra = sorted(own - set(ref_prot_names))
    if not lacking and not extra:
        return profile.align_to_features(ref_prot_names)
    needed = [p for p, m in zip(ref_prot_names, measured, strict=True) if m and p not in own]
    if needed:
        raise FeatureMismatchError(
            f"The query ambient_profile must cover every protein the query measures: missing measured {needed}."
        )
    shared = [p for p in ref_prot_names if p in own]
    if not shared:
        raise FeatureMismatchError("The query ambient_profile shares no proteins with the reference protein axis.")

    def pad(values: np.ndarray | None, fill: float) -> np.ndarray | None:
        if values is None:
            return None
        values = np.asarray(values, dtype=np.float64)
        out = np.full((*values.shape[:-1], len(ref_prot_names)), fill, dtype=np.float64)
        for j, name in enumerate(ref_prot_names):
            if name in own:
                out[..., j] = values[..., profile.feature_names.index(name)]
        return out

    padded_prof = pad(profile.profile, 0.0)
    assert padded_prof is not None
    row_sums = padded_prof.sum(axis=-1, keepdims=True)
    if not np.all(row_sums > 0.0):
        raise AmbientProfileError(
            "Query ambient_profile has zero total probability mass over the shared reference proteins."
        )
    padded_prof = padded_prof / row_sums

    return AmbientProfile(
        feature_names=list(ref_prot_names),
        profile=padded_prof,
        log1p_mean=pad(profile.log1p_mean, 0.0),
        log1p_sd=pad(profile.log1p_sd, 1.0),
        dsb_log_mean=pad(profile.dsb_log_mean, 0.0),
        dsb_log_sd=pad(profile.dsb_log_sd, 1.0),
        n_cell_free=profile.n_cell_free,
        settings={
            **profile.settings,
            **({"padded_to_reference": lacking} if lacking else {}),
            **({"dropped_extra_query_proteins": extra} if extra else {}),
        },
        droplet_counts=pad(profile.droplet_counts, 0.0),
        index=profile.index,
        index_key=profile.index_key,
        n_empty_droplets=None if profile.n_empty_droplets is None else dict(profile.n_empty_droplets),
    )


def _resolve_query_group_column(
    query_obs: pd.DataFrame,
    index_key: str,
    profile_index: Sequence[Any] | None,
    replaced_cols: set[str],
) -> str:
    """Resolve the query obs column holding group labels, preferring ``f"{index_key}_query"`` when overwritten."""
    q_col = f"{index_key}_query"
    has_col = index_key in query_obs.columns
    has_q_col = q_col in query_obs.columns
    if has_q_col and not has_col:
        return q_col
    if not has_q_col:
        return index_key
    idx_set = {_coerce_row_key(k) for k in (profile_index or ())}
    q_vals = {_coerce_row_key(v) for v in pd.unique(query_obs[q_col].dropna())}
    orig_vals = {_coerce_row_key(v) for v in pd.unique(query_obs[index_key].dropna())}
    q_matches_all = bool(q_vals) and q_vals <= idx_set
    orig_matches_all = bool(orig_vals) and orig_vals <= idx_set
    if index_key in replaced_cols:
        # prepare_query_* saved replaced batch/panel/label values in f"{col}_query" before writing ref_order[0].
        if orig_matches_all and not (q_vals & idx_set):
            return index_key
        return q_col
    if q_matches_all and not orig_matches_all:
        return q_col
    return index_key


def _reference_record(reference_model: str | Path | HDProVI) -> dict[str, Any]:
    """Everything query mapping needs from a reference, read from its saved form.

    A loaded model is saved to a temporary folder first, so a model and its folder cannot differ.
    """
    from hdprovi._scvi_compat import _load_saved_files
    from hdprovi.model._hdprovi import HDProVI
    from hdprovi.model._migration import (
        HUB_SIDECAR_ATTR,
        REF_U_FILENAME,
        _parse_checkpoint_version,
        read_rna_ambient_sidecar,
        read_v2_sidecars,
        unpack_hub_sidecar_bundle,
    )

    if isinstance(reference_model, HDProVI):
        with tempfile.TemporaryDirectory() as folder:
            reference_model.save(folder, overwrite=True)
            return _reference_record(folder)

    _check_unprefixed_folder(reference_model)
    meta, ambient, mask = read_v2_sidecars(reference_model)
    rna_ambient = read_rna_ambient_sidecar(reference_model)
    attrs, _, state, _ = _load_saved_files(str(reference_model), False, map_location="cpu")
    if meta is None and isinstance(attrs, dict) and HUB_SIDECAR_ATTR in attrs:
        meta, emb_amb, emb_mask, emb_rna = unpack_hub_sidecar_bundle(attrs.get(HUB_SIDECAR_ATTR))
        if ambient is None:
            ambient = emb_amb
        if mask is None:
            mask = emb_mask
        if rna_ambient is None:
            rna_ambient = emb_rna
    meta = meta or {}
    if not attrs.get("is_trained_", True):
        raise RuntimeError("Query mapping onto an untrained model is not possible; train the reference first.")
    registry = attrs["registry_"]
    init_params = attrs["init_params_"]
    non_kwargs = init_params["non_kwargs"]
    fields = registry["field_registries"]
    sample_key = non_kwargs.get("sample_key") or registry["setup_args"].get("sample_key", "sample")
    raw_sample_mapping = list(fields[REGISTRY_KEYS.SAMPLE_KEY]["state_registry"]["categorical_mapping"])
    samples = [str(s) for s in raw_sample_mapping]
    sample_canon = {_coerce_row_key(s) for s in raw_sample_mapping}
    proteins = [str(p) for p in fields[REGISTRY_KEYS.PROTEIN_EXP_KEY]["state_registry"]["column_names"]]
    noise_model = meta.get("protein_noise_model", non_kwargs.get("protein_noise_model", "totalvi"))
    # A query model records its reference's setting; for a reference, TOTALVI derives it from the registry.
    ref_override = (init_params.get("kwargs") or {}).get("model_kwargs", {}).get("override_missing_proteins")
    ref_override = non_kwargs.get("override_missing_proteins", ref_override)
    use_adversarial = attrs.get("use_adversarial_classifier_")
    if use_adversarial is None:
        use_adversarial = "protein_batch_mask" in fields[REGISTRY_KEYS.PROTEIN_EXP_KEY]["state_registry"]
        use_adversarial = use_adversarial and not ref_override
    mask = np.ones((len(samples), len(proteins)), dtype=bool) if mask is None else mask

    # One ambient row and log burden scale per reference sample, as the reference model uses them.
    rates = np.full((len(samples), len(proteins)), 1.0 / max(len(proteins), 1), dtype=np.float32)
    log_scale = np.zeros(len(samples), dtype=np.float32)
    if noise_model != "totalvi":
        saved = np.atleast_2d(state["ambient_profile"].numpy().astype(np.float32))
        given = non_kwargs.get("ambient_profile")
        given = ambient if given is None else given
        if given is None:
            raise AmbientProfileError(
                f"Reference model uses protein_noise_model={noise_model!r} but carries no ambient_profile "
                "in init_params_ or ambient_profile.json sidecar."
            )
        batch_key_ref = registry.get("setup_args", {}).get("batch_key")
        is_batch_shaped = (
            isinstance(given, Mapping)
            or given.index_key is None
            or (
                given.index_key in ("batch", batch_key_ref)
                and given.index_key != sample_key
                and (
                    given.settings.get("per_batch") is not None
                    or attrs.get("ambient_log_scale_by_sample_") is None
                    or saved.shape[0] != len(samples)
                )
            )
            or saved.shape[0] != len(samples)
        )
        if is_batch_shaped:
            # Preserve any non-zero batch_ambient_log_scale onto reference sample rows so query mapping
            # retains the exact KL prior center & RNA-only fallback scale of the reference.
            raw_b_scale = attrs.get("ambient_log_scale_by_batch_")
            if raw_b_scale is None and "batch_ambient_log_scale" in state:
                raw_b_scale = state["batch_ambient_log_scale"].detach().cpu().numpy()
            b_scale_arr = np.asarray(raw_b_scale, dtype=np.float32).reshape(-1) if raw_b_scale is not None else None
            if saved.shape[0] == 1:
                rates = np.tile(saved, (len(samples), 1))
                if b_scale_arr is not None and b_scale_arr.size == 1 and np.isfinite(b_scale_arr[0]):
                    log_scale = np.full(len(samples), float(b_scale_arr[0]), dtype=np.float32)
            else:
                rates = _rates_by_batch(
                    saved,
                    attrs.get("sample_modal_batch_"),
                    samples,
                    mask.any(axis=1),
                    attrs.get("sample_modal_batch_share_"),
                )
                modal_b_raw = attrs.get("sample_modal_batch_")
                if (
                    b_scale_arr is not None
                    and b_scale_arr.size == saved.shape[0]
                    and np.all(np.isfinite(b_scale_arr))
                    and modal_b_raw is not None
                    and len(modal_b_raw) == len(samples)
                ):
                    modal_b_ref = np.asarray(modal_b_raw, dtype=int)
                    log_scale = b_scale_arr[np.maximum(modal_b_ref, 0)].astype(np.float32, copy=True)
                    log_scale[~mask.any(axis=1)] = 0.0
        else:
            rates = saved
            scale = attrs.get("ambient_log_scale_by_sample_")
            if scale is None and given.index_key in ("sample", sample_key):
                scale = _recompute_sample_log_scales(given.align_to_features(proteins), samples, mask.any(axis=1))
                scale = log_scale if scale is None else scale
            if scale is None and given.droplet_counts is None:
                scale = log_scale
            if scale is None or not np.all(np.isfinite(scale)):
                raise AmbientProfileError(
                    f"The ambient scale of some samples of this {given.index_key!r}-indexed reference is unknown. "
                    "Load the reference with training data that holds every sample and pass the loaded model to "
                    "load_query_data()."
                )
            log_scale = np.asarray(scale, dtype=np.float32)

    batch_order = [str(b) for b in fields[REGISTRY_KEYS.BATCH_KEY]["state_registry"]["categorical_mapping"]]
    n_batches = max(len(batch_order), 1)
    counts = attrs.get("n_train_cells_per_sample_")
    n_train_cells = (
        np.asarray(counts, dtype=np.int64).copy()
        if counts is not None and len(counts) == len(samples)
        else np.ones(len(samples), dtype=np.int64)
    )
    n_obs_batch: np.ndarray | None = None
    saved_nb = attrs.get("n_obs_per_batch_")
    if saved_nb is not None:
        arr = np.asarray(saved_nb, dtype=np.float32).reshape(-1)
        if arr.shape == (n_batches,):
            n_obs_batch = arr.copy()
    if n_obs_batch is None and "n_obs_per_batch" in state:
        arr = state["n_obs_per_batch"].detach().cpu().numpy().astype(np.float32).reshape(-1)
        if arr.shape == (n_batches,):
            n_obs_batch = arr.copy()
    modal_batch = attrs.get("sample_modal_batch_")
    if n_obs_batch is None and modal_batch is not None and len(modal_batch) == len(samples):
        agg = np.zeros(n_batches, dtype=np.float32)
        for s_i, b_code in enumerate(modal_batch):
            if b_code is not None and 0 <= int(b_code) < n_batches:
                agg[int(b_code)] += float(n_train_cells[s_i])
        if agg.sum() > 0:
            n_obs_batch = agg
    n_obs_batch_protein: np.ndarray | None = None
    saved_nbp = attrs.get("n_obs_per_batch_protein_")
    if saved_nbp is not None:
        arr_bp = np.asarray(saved_nbp, dtype=np.float32)
        if arr_bp.shape == (n_batches, len(proteins)):
            n_obs_batch_protein = arr_bp.copy()
    if n_obs_batch_protein is None and "n_obs_per_batch_protein" in state:
        arr_bp = state["n_obs_per_batch_protein"].detach().cpu().numpy().astype(np.float32)
        if arr_bp.shape == (n_batches, len(proteins)):
            n_obs_batch_protein = arr_bp.copy()
    batch_protein_mask = (
        state["_batch_protein_mask"].detach().cpu().numpy().astype(bool).copy()
        if "_batch_protein_mask" in state
        else None
    )
    ckpt_ver = meta.get("checkpoint_version")
    is_pre_v3_ckpt = ckpt_ver is None or _parse_checkpoint_version(ckpt_ver)[0] < 3
    saved_init_keys = (
        set(init_params.get("non_kwargs", {}))
        | set(init_params.get("kwargs", {}))
        | set((init_params.get("kwargs") or {}).get("model_kwargs", {}))
    )
    missing_v3_defaults = (
        frozenset(
            k
            for k in (
                "scale_global_priors_by_n_obs",
                "efficiency_prior_mode",
                "fore_scale_min_margin",
                "nuisance_ortho_reg",
            )
            if k not in saved_init_keys
        )
        if is_pre_v3_ckpt
        else frozenset()
    )
    ref_u_path = Path(reference_model) / REF_U_FILENAME
    qu_block_indices = [
        int(parts[3])
        for k in state
        if k.startswith("qu.output_nn.resnet_blocks.") and len(parts := k.split(".")) > 4 and parts[3].isdigit()
    ]
    qu_n_layers = (
        max(qu_block_indices) + 1 if qu_block_indices else (0 if "qu.output_nn.fc_mean.weight" in state else 2)
    )
    return {
        "registry": registry,
        "init_params": init_params,
        "state": state,
        "sample_key": sample_key,
        "sample_order": samples,
        "sample_canon": sample_canon,
        "batch_order": batch_order,
        "sample_modal_batch": modal_batch,
        "sample_modal_batch_share": attrs.get("sample_modal_batch_share_"),
        "protein_names": proteins,
        "gene_names": [str(g) for g in fields[REGISTRY_KEYS.X_KEY]["state_registry"]["column_names"]],
        "isotype_names": meta.get("isotype_names", non_kwargs.get("isotype_names")),
        "noise_model": noise_model,
        "protein_mask": mask.astype(bool),
        "ambient_rates": rates,
        "ambient_log_scale": log_scale,
        "rna_ambient_profile": rna_ambient,
        "qu_n_layers": int(qu_n_layers),
        "use_mask_channels": bool(
            (
                non_kwargs.get("qu_kwargs")
                or (init_params.get("kwargs") or {}).get("model_kwargs", {}).get("qu_kwargs")
                or {}
            ).get("use_protein_mask_channels", False)
        ),
        "u_posterior": np.load(ref_u_path, allow_pickle=False) if ref_u_path.exists() else None,
        "use_adversarial": bool(use_adversarial),
        "override_missing_proteins": ref_override,
        "n_train_cells": n_train_cells,
        "n_obs_per_batch": n_obs_batch,
        "n_obs_per_batch_protein": n_obs_batch_protein,
        "batch_protein_mask": batch_protein_mask,
        "missing_v3_defaults": missing_v3_defaults,
    }


def load_query_data(
    cls: type[HDProVI],
    adata: AnnData | Any,
    reference_model: str | Path | HDProVI,
    *,
    ambient_profile: AmbientProfile | None = None,
    rna_ambient_profile: RnaAmbientProfile | None = None,
    measured_proteins_by_sample: Mapping[Any, Sequence[str]] | None = None,
    unfrozen: bool = False,
    accelerator: str = "auto",
    device: str | int = "auto",
) -> HDProVI:
    """Load a query ``AnnData`` or ``MuData`` onto a reference ``HDProVI`` via surgical Arches mapping.

    Supports full-panel CITE-seq, partial-panel CITE-seq, and RNA-only query datasets.
    Expands and registers row-freezing hooks on **both** ``EncoderXU_TotalVI.sample_embed``
    and ``EncoderUZ.embedding`` so reference rows ``[:S_ref]`` and frozen reference weights
    remain bit-identical before and after query training. BatchNorm running statistics of
    frozen parts stay fixed too.

    Query batch, panel, label and categorical covariate values are coded with the reference
    categories (``2``, ``2.0`` and ``"2"`` match). A missing or unknown batch or panel is
    decoded as the first reference one, with a warning; an unknown covariate level raises.
    Call :func:`prepare_query_anndata` or :func:`prepare_query_mudata` first, so the
    prepared object carries these columns for later calls such as
    :meth:`~hdprovi.HDProVI.get_query_ood_diagnostics`.

    Without ``measured_proteins_by_sample``, a query sample with no nonzero protein count is
    RNA-only. The prepared measured-protein list applies to the other samples; without one,
    each sample's proteins with any nonzero count are measured. A partial-panel query's
    ``ambient_profile`` may cover only the measured proteins; the others get a zero rate.

    Parameters
    ----------
    cls
        Model class (:class:`~hdprovi.HDProVI`).
    adata
        Query ``AnnData`` or ``MuData`` aligned to the reference genes and proteins.
    reference_model
        Trained reference :class:`~hdprovi.HDProVI` instance or checkpoint folder path.
    ambient_profile
        Optional protein :class:`~hdprovi.AmbientProfile` for query CITE-seq samples.
    rna_ambient_profile
        Optional :class:`~hdprovi.RnaAmbientProfile` for query samples when the reference
        has RNA ambient modeling enabled.
    measured_proteins_by_sample
        Optional explicit mapping from query sample ID to measured reference protein names.
    unfrozen
        When ``True``, fine-tune every parameter instead of freezing reference weights.
    accelerator
        Device type (``"auto"``, ``"cpu"``, or ``"gpu"``).
    device
        Device index, or ``"auto"``.
    """
    from hdprovi.model._hdprovi import _LOADING_CHECKPOINT, _LOADING_MISSING_V3_DEFAULTS

    if ambient_profile is not None and not isinstance(ambient_profile, AmbientProfile):
        raise TypeError(f"ambient_profile must be an AmbientProfile or None; got {type(ambient_profile)}.")
    if rna_ambient_profile is not None:
        from hdprovi.preprocessing._rna_ambient import RnaAmbientProfile

        if not isinstance(rna_ambient_profile, RnaAmbientProfile):
            raise TypeError(
                f"rna_ambient_profile must be an RnaAmbientProfile or None; got {type(rna_ambient_profile)}."
            )

    # 1. Read the reference; the caller's model is never touched
    ref = _reference_record(reference_model)
    ref_registry, ref_init_params, ref_state = ref["registry"], ref["init_params"], ref["state"]
    ref_sample_key, ref_sample_order = ref["sample_key"], ref["sample_order"]
    ref_prot_names, ref_gene_names = ref["protein_names"], ref["gene_names"]
    ref_noise_model, ref_sp_mask = ref["noise_model"], ref["protein_mask"]
    ref_amb_rates, ref_amb_log_scale = ref["ambient_rates"], ref["ambient_log_scale"]
    ref_rna_ambient = ref["rna_ambient_profile"]

    # 2. Validate query RNA & protein feature alignment BEFORE mutating anything
    is_mudata = hasattr(adata, "mod")
    setup_args = dict(ref_registry["setup_args"])
    modalities = dict(setup_args.get("modalities") or {})
    ref_is_mudata = ref_registry.get("setup_method_name") == "setup_mudata" or bool(setup_args.get("modalities"))
    if is_mudata != ref_is_mudata:
        if ref_is_mudata:
            raise TypeError(
                "Reference model was registered with MuData; pass a prepared MuData from prepare_query_mudata()."
            )
        raise TypeError(
            "Reference model was registered with AnnData; pass a prepared AnnData from prepare_query_anndata()."
        )
    if is_mudata:
        r_mod = modalities.get("rna_layer") or "rna"
        p_mod = modalities.get("protein_layer") or "prot"
        if r_mod not in adata.mod or p_mod not in adata.mod:
            raise FeatureMismatchError(
                f"Query MuData lacks required modalities ({r_mod!r}, {p_mod!r}); call prepare_query_mudata()."
            )
        for mod_name in dict.fromkeys([r_mod, p_mod, *(m for m in modalities.values() if m is not None)]):
            if mod_name in adata.mod and not adata.mod[mod_name].obs_names.equals(adata.obs_names):
                raise ValueError(
                    f"Query MuData modality {mod_name!r} obs_names do not match adata.obs_names in exact order; "
                    "align modalities or call prepare_query_mudata()."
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
        if int(p_mat.shape[1]) != len(ref_prot_names):
            raise FeatureMismatchError(
                f"Query adata.obsm[{prot_key!r}] has {p_mat.shape[1]} protein columns; expected "
                f"{len(ref_prot_names)} matching reference. Call prepare_query_anndata() first."
            )
        if isinstance(p_mat, pd.DataFrame) and [str(c) for c in p_mat.columns] != ref_prot_names:
            raise FeatureMismatchError(
                "Query protein columns do not match reference; call prepare_query_anndata() first."
            )
        names_key = setup_args.get("protein_names_uns_key")
        if not isinstance(p_mat, pd.DataFrame) and names_key is not None and names_key in adata.uns:
            if [str(p) for p in adata.uns[names_key]] != ref_prot_names:
                raise FeatureMismatchError(
                    f"Query adata.uns[{names_key!r}] does not name the reference proteins in reference order; "
                    "call prepare_query_anndata() first."
                )
        query_obs = adata.obs.copy()

    if ref_sample_key not in query_obs.columns:
        raise KeyError(f"Query metadata lacks sample_key={ref_sample_key!r}.")
    if query_obs[ref_sample_key].isna().any():
        raise ValueError(f"Query metadata sample_key={ref_sample_key!r} contains missing values.")

    # 3. Validate query sample IDs (canonicalize with _coerce_row_key; reject intra-query & ref collisions!)
    raw_query_samples = query_obs[ref_sample_key]
    raw_unique = list(pd.unique(raw_query_samples))
    canon_by_raw: dict[str, list[Any]] = {}
    for rv in raw_unique:
        canon_by_raw.setdefault(_coerce_row_key(rv), []).append(rv)
    intra_collisions = {k: vs for k, vs in canon_by_raw.items() if len(vs) > 1}
    if intra_collisions:
        raise ValueError(
            f"Query metadata sample_key={ref_sample_key!r} contains distinct sample IDs that collide after "
            f"canonicalization: {intra_collisions}."
        )
    query_sample_vals = pd.Series(
        [_coerce_row_key(v) for v in raw_query_samples.to_numpy()],
        index=query_obs.index,
        dtype=object,
    )
    unique_query_samples = list(dict.fromkeys(query_sample_vals.tolist()))
    ref_canon_set = set(ref["sample_canon"]) | set(ref_sample_order)
    colliding = sorted(s for s in unique_query_samples if s in ref_canon_set or _coerce_row_key(s) in ref_canon_set)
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
    s_str_arr = query_sample_vals.to_numpy()
    detected = np.zeros((len(new_query_samples), n_prots), dtype=bool)
    if measured_proteins_by_sample is None:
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
        for q_i, sid in enumerate(new_query_samples):
            rows = s_str_arr == sid
            if rows.any():
                detected[q_i] = p_arr[rows].sum(axis=0) > 0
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
        # One list for the whole query: a sample with no protein count at all is RNA-only, as in the reference.
        listed = np.isin(ref_prot_names, [str(p) for p in adata.uns["_hdprovi_query_measured_proteins"]])
        for q_i in range(len(new_query_samples)):
            if detected[q_i].any():
                combined_mask[n_ref_samples + q_i] = listed
    else:
        combined_mask[n_ref_samples:] = detected

    # 5. Build combined ambient buffers & combined sample-indexed AmbientProfile BEFORE registration
    combined_amb_rates = np.full((n_total_samples, n_prots), 1.0 / max(n_prots, 1), dtype=np.float32)
    combined_amb_rates[:n_ref_samples] = ref_amb_rates
    combined_amb_log_scale = np.zeros(n_total_samples, dtype=np.float32)
    combined_amb_log_scale[:n_ref_samples] = ref_amb_log_scale
    replaced_cols = {
        col for arg in ("batch_key", "panel_key", "labels_key") if (col := setup_args.get(arg)) is not None
    }

    citeseq_new_samples = [
        sid for idx_q, sid in enumerate(new_query_samples, start=n_ref_samples) if combined_mask[idx_q].any()
    ]
    if ambient_profile is not None and (ref_noise_model == "totalvi" or not citeseq_new_samples):
        reason = (
            "the reference model uses protein_noise_model='totalvi'"
            if ref_noise_model == "totalvi"
            else "all query samples are RNA-only (no measured proteins)"
        )
        warnings.warn(
            f"Ignoring ambient_profile because {reason}.",
            UserWarning,
            stacklevel=3,
        )
    if ref_noise_model != "totalvi" and citeseq_new_samples:
        if ambient_profile is None:
            raise AmbientProfileError(
                f"Query CITE-seq samples {citeseq_new_samples} require `ambient_profile` under "
                f"reference protein_noise_model={ref_noise_model!r}. (RNA-only queries do not.)"
            )
        measured_any = combined_mask[n_ref_samples:].any(axis=0)
        aligned_q_amb = _pad_profile_to_reference(ambient_profile, ref_prot_names, measured_any)
        # A pooled or per-batch reference has no per-sample scale; adding one would inflate query ambient.
        ref_uses_scale = bool(np.any(ref_amb_log_scale))
        if ref_uses_scale and (
            aligned_q_amb.droplet_counts is None
            or (aligned_q_amb.index_key is not None and aligned_q_amb.n_empty_droplets is None)
        ):
            warnings.warn(
                "The reference uses per-sample ambient burden scaling (sample_ambient_log_scale != 0), "
                "but the query ambient_profile has droplet_counts=None (or missing n_empty_droplets); "
                "query sample_ambient_log_scale is left at 0.0 (unscaled), which may mis-calibrate query "
                "ambient burden. Estimate the query ambient_profile from raw droplets so droplet_counts "
                "is populated.",
                UserWarning,
                stacklevel=3,
            )
        if aligned_q_amb.index_key is not None:
            # "sample" names the model's sample key unless the query has its own "sample" column.
            sample_indexed = aligned_q_amb.index_key == ref_sample_key or (
                aligned_q_amb.index_key == "sample" and "sample" not in query_obs.columns
            )
            if sample_indexed:
                q_keys = [_coerce_row_key(s) for s in citeseq_new_samples]
                q_rates = aligned_q_amb.align_to_samples(q_keys).astype(np.float32)
                sample_to_group = None
            else:
                group_col = _resolve_query_group_column(
                    query_obs, aligned_q_amb.index_key, aligned_q_amb.index, replaced_cols
                )
                if group_col not in query_obs.columns:
                    raise AmbientProfileError(
                        f"Query AmbientProfile.index_key={aligned_q_amb.index_key!r} is absent from query obs."
                    )
                _, q_info = validate_sample_metadata(
                    query_obs,
                    sample_key=ref_sample_key,
                    covariate_keys=[group_col],
                )
                q_info_map = {_coerce_row_key(k): _coerce_row_key(q_info.loc[k, group_col]) for k in q_info.index}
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
    # Batch, panel, labels and categorical covariates take the reference codes, never the query's own.
    coded = _reference_coded_columns(query_obs, ref_registry, stacklevel=4)
    coded[("sample_key", ref_sample_key)] = sample_cat

    ref_unstained_key = setup_args.get("unstained_key")
    has_query_unstained = ref_unstained_key is not None and ref_unstained_key in query_obs.columns
    ref_donor_key = setup_args.get("donor_key")
    has_query_donor = ref_donor_key is not None and ref_donor_key in query_obs.columns

    if is_mudata:
        for (arg_name, col), values in coded.items():
            _, t_mod = _resolve_mudata_obs_target(work_adata, modalities, arg_name, col, r_mod)
            if t_mod is None:
                work_adata.obs[col] = values
            else:
                work_adata.mod[t_mod].obs[col] = values
        # Copy uncoded auxiliary reference columns (unstained/donor/size_factor/continuous covs) into target obs.
        aux_cols: list[tuple[str, str]] = []
        for arg_name in ("unstained_key", "donor_key", "size_factor_key"):
            col = setup_args.get(arg_name)
            if col is not None and col in query_obs.columns:
                aux_cols.append((arg_name, col))
        for col in setup_args.get("continuous_covariate_keys") or ():
            if col in query_obs.columns:
                aux_cols.append(("continuous_covariate_keys", col))
        for arg_name, col in aux_cols:
            t_obs, _ = _resolve_mudata_obs_target(work_adata, modalities, arg_name, col, r_mod)
            if col not in t_obs.columns:
                t_obs[col] = query_obs[col].reindex(work_adata.obs_names)

        q_modalities = dict(setup_args.get("modalities") or {})
        if not has_query_unstained:
            q_modalities.pop("unstained_key", None)
        if not has_query_donor:
            q_modalities.pop("donor_key", None)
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
            donor_key=ref_donor_key if has_query_donor else None,
            unstained_key=ref_unstained_key if has_query_unstained else None,
            modalities=q_modalities,
        )
    else:
        for (_, col), values in coded.items():
            work_adata.obs[col] = values
        cls.setup_anndata(
            work_adata,
            layer=setup_args.get("layer"),
            protein_expression_obsm_key=setup_args.get("protein_expression_obsm_key"),
            protein_names_uns_key=setup_args.get("protein_names_uns_key"),
            sample_key=ref_sample_key,
            batch_key=batch_key,
            panel_key=setup_args.get("panel_key"),
            labels_key=setup_args.get("labels_key"),
            size_factor_key=setup_args.get("size_factor_key"),
            categorical_covariate_keys=setup_args.get("categorical_covariate_keys"),
            continuous_covariate_keys=setup_args.get("continuous_covariate_keys"),
            donor_key=ref_donor_key if has_query_donor else None,
            unstained_key=ref_unstained_key if has_query_unstained else None,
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
            index_key=ref_sample_key,
            n_empty_droplets=n_empty_map,
        )

    # 7b. Preserve reference RNA ambient profile (combining opt-in query profile or padding sample-indexed rows)
    combined_rna_ambient_profile = None
    rna_ambient_promoted = False
    ref_rna_prof_rows: np.ndarray | None = None
    ref_rna_log_tot_rows: np.ndarray | None = None
    ref_rna_log_lib_rows: np.ndarray | None = None
    if ref_rna_ambient is None:
        if rna_ambient_profile is not None:
            warnings.warn(
                "Ignoring rna_ambient_profile because the reference model was trained without RNA ambient modeling.",
                UserWarning,
                stacklevel=3,
            )
    else:
        ref_rna_by_sample = (not ref_rna_ambient.is_pooled) and (
            ref_rna_ambient.index_key == ref_sample_key or ref_rna_ambient.index_key not in {"batch", batch_key}
        )
        need_sample_combined = "rna_profile" in ref_state and (
            rna_ambient_profile is not None
            or (ref_rna_by_sample and ref_state["rna_profile"].shape[0] == n_ref_samples)
        )
        if need_sample_combined:
            from hdprovi.preprocessing._rna_ambient import RnaAmbientProfile

            saved_rna_prof = ref_state["rna_profile"].numpy().astype(np.float64)
            saved_rna_log_tot = ref_state["rna_log_total"].numpy().reshape(-1).astype(np.float64)
            saved_rna_log_lib = ref_state["rna_log_lib_med"].numpy().reshape(-1).astype(np.float64)
            ref_idx_map = {_coerce_row_key(k): i for i, k in enumerate(ref_rna_ambient.index or ())}
            ref_n_emp_raw = {_coerce_row_key(k): int(v) for k, v in ref_rna_ambient.n_empty_droplets.items()}
            mean_emp = float(np.mean(ref_rna_ambient.empty_median))
            mean_mass = float(np.mean(ref_rna_ambient.mass_in_genes))

            if ref_rna_by_sample and saved_rna_prof.shape[0] == n_ref_samples:
                ref_rna_prof_rows = saved_rna_prof
                ref_rna_log_tot_rows = saved_rna_log_tot
                ref_rna_log_lib_rows = saved_rna_log_lib
                strict_sample_keys = ref_rna_ambient.index_key in {"sample", ref_sample_key}
                mean_ref_n_emp = (
                    max(int(round(float(np.mean(list(ref_n_emp_raw.values()))))), 0) if ref_n_emp_raw else 0
                )
                ref_emp_list: list[float] = []
                ref_mass_list: list[float] = []
                ref_n_emp_map: dict[str, int] = {}
                for sid in ref_sample_order:
                    sk = _coerce_row_key(sid)
                    if strict_sample_keys:
                        if sk not in ref_idx_map:
                            raise AmbientProfileError(f"Reference RnaAmbientProfile.index is missing sample {sid!r}.")
                        if sk not in ref_n_emp_raw or ref_n_emp_raw[sk] < 0:
                            raise AmbientProfileError(
                                f"Reference RnaAmbientProfile.n_empty_droplets is missing entry for sample {sid!r}."
                            )
                        ref_emp_list.append(float(ref_rna_ambient.empty_median[ref_idx_map[sk]]))
                        ref_mass_list.append(float(ref_rna_ambient.mass_in_genes[ref_idx_map[sk]]))
                        ref_n_emp_map[sk] = ref_n_emp_raw[sk]
                    else:
                        ref_emp_list.append(
                            float(ref_rna_ambient.empty_median[ref_idx_map[sk]]) if sk in ref_idx_map else mean_emp
                        )
                        ref_mass_list.append(
                            float(ref_rna_ambient.mass_in_genes[ref_idx_map[sk]]) if sk in ref_idx_map else mean_mass
                        )
                        ref_n_emp_map[sk] = ref_n_emp_raw[sk] if sk in ref_n_emp_raw else mean_ref_n_emp
                ref_emp = np.array(ref_emp_list, dtype=np.float64)
                ref_mass = np.array(ref_mass_list, dtype=np.float64)
            elif saved_rna_prof.shape[0] == 1:
                ref_rna_prof_rows = np.repeat(saved_rna_prof, n_ref_samples, axis=0)
                ref_rna_log_tot_rows = np.repeat(saved_rna_log_tot, n_ref_samples)
                ref_rna_log_lib_rows = np.repeat(saved_rna_log_lib, n_ref_samples)
                ref_emp = np.full(n_ref_samples, float(ref_rna_ambient.empty_median[0]), dtype=np.float64)
                ref_mass = np.full(n_ref_samples, float(ref_rna_ambient.mass_in_genes[0]), dtype=np.float64)
                if not ref_n_emp_raw:
                    raise AmbientProfileError("Pooled reference RnaAmbientProfile.n_empty_droplets is empty.")
                pooled_n_emp = next(iter(ref_n_emp_raw.values()))
                ref_n_emp_map = {_coerce_row_key(sid): int(pooled_n_emp) for sid in ref_sample_order}
            else:
                ref_rna_prof_rows = _rates_by_batch(
                    saved_rna_prof,
                    ref["sample_modal_batch"],
                    ref_sample_order,
                    np.ones(n_ref_samples, dtype=bool),
                    ref["sample_modal_batch_share"],
                ).astype(np.float64)
                modal_b = np.maximum(np.asarray(ref["sample_modal_batch"], dtype=int), 0)
                ref_rna_log_tot_rows = saved_rna_log_tot[modal_b]
                ref_rna_log_lib_rows = saved_rna_log_lib[modal_b]
                batch_order = ref["batch_order"]
                ref_emp_list = []
                ref_mass_list = []
                ref_n_emp_map = {}
                for sid, b in zip(ref_sample_order, modal_b, strict=True):
                    if b >= len(batch_order):
                        raise AmbientProfileError(
                            f"Reference sample {sid!r} modal batch index {b} exceeds batch_order length {len(batch_order)}."
                        )
                    bk = _coerce_row_key(batch_order[b])
                    if bk not in ref_idx_map:
                        raise AmbientProfileError(
                            f"Reference RnaAmbientProfile.index is missing batch {bk!r} (for sample {sid!r})."
                        )
                    if bk not in ref_n_emp_raw or ref_n_emp_raw[bk] < 0:
                        raise AmbientProfileError(
                            f"Reference RnaAmbientProfile.n_empty_droplets is missing batch {bk!r} (for sample {sid!r})."
                        )
                    ref_emp_list.append(float(ref_rna_ambient.empty_median[ref_idx_map[bk]]))
                    ref_mass_list.append(float(ref_rna_ambient.mass_in_genes[ref_idx_map[bk]]))
                    ref_n_emp_map[_coerce_row_key(sid)] = ref_n_emp_raw[bk]
                ref_emp = np.array(ref_emp_list, dtype=np.float64)
                ref_mass = np.array(ref_mass_list, dtype=np.float64)

            n_q_s = len(new_query_samples)
            if rna_ambient_profile is not None:
                rna_ad = adata.mod[r_mod] if is_mudata else adata
                q_gene_ids: list[str] | None = None
                if rna_ambient_profile.gene_ids is not None:
                    if "gene_ids" in rna_ad.var.columns:
                        cand_ids = [str(g) for g in rna_ad.var["gene_ids"]]
                        if len(cand_ids) == len(ref_gene_names) and len(set(cand_ids)) == len(cand_ids):
                            q_gene_ids = cand_ids
                    elif ref_rna_ambient.gene_ids is not None and len(ref_rna_ambient.gene_ids) == len(ref_gene_names):
                        q_gene_ids = list(ref_rna_ambient.gene_ids)
                aligned_q_rna = rna_ambient_profile.project_to_genes(ref_gene_names, gene_ids=q_gene_ids)
                q_idx_map = {_coerce_row_key(k): i for i, k in enumerate(aligned_q_rna.index or ())}
                q_n_emp_raw = {_coerce_row_key(k): int(v) for k, v in aligned_q_rna.n_empty_droplets.items()}
                if aligned_q_rna.is_pooled:
                    q_rna_prof = np.repeat(aligned_q_rna.profile[None, :], n_q_s, axis=0)
                    q_rna_log_tot = np.repeat(aligned_q_rna.log_ambient_total, n_q_s)
                    q_emp = np.full(n_q_s, float(aligned_q_rna.empty_median[0]), dtype=np.float64)
                    q_mass = np.full(n_q_s, float(aligned_q_rna.mass_in_genes[0]), dtype=np.float64)
                    if not q_n_emp_raw:
                        raise AmbientProfileError("Pooled query RnaAmbientProfile.n_empty_droplets is empty.")
                    q_n_emp = next(iter(q_n_emp_raw.values()))
                    q_n_emp_map = {_coerce_row_key(sid): int(q_n_emp) for sid in new_query_samples}
                else:
                    q_sample_indexed = aligned_q_rna.index_key == ref_sample_key or (
                        aligned_q_rna.index_key == "sample" and "sample" not in query_obs.columns
                    )
                    if q_sample_indexed:
                        q_rna_prof, q_rna_log_tot = aligned_q_rna.align_to_groups(new_query_samples)
                        q_group_keys = [_coerce_row_key(sid) for sid in new_query_samples]
                    else:
                        target_key = aligned_q_rna.index_key or ""
                        if (
                            target_key == "batch"
                            and "batch" not in query_obs.columns
                            and "batch_query" not in query_obs.columns
                            and batch_key is not None
                        ):
                            target_key = batch_key
                        group_col = _resolve_query_group_column(
                            query_obs, target_key, aligned_q_rna.index, replaced_cols
                        )
                        if group_col not in query_obs.columns:
                            raise AmbientProfileError(
                                f"Query RnaAmbientProfile.index_key={aligned_q_rna.index_key!r} is absent from query obs."
                            )
                        _, q_info = validate_sample_metadata(
                            query_obs,
                            sample_key=ref_sample_key,
                            covariate_keys=[group_col],
                        )
                        q_info_map = {
                            _coerce_row_key(k): _coerce_row_key(q_info.loc[k, group_col]) for k in q_info.index
                        }
                        q_group_map = {_coerce_row_key(s): q_info_map[_coerce_row_key(s)] for s in new_query_samples}
                        q_rna_prof, q_rna_log_tot = aligned_q_rna.align_to_groups(
                            new_query_samples, group_map=q_group_map
                        )
                        q_group_keys = [q_group_map[_coerce_row_key(sid)] for sid in new_query_samples]
                    for sid, gk in zip(new_query_samples, q_group_keys, strict=True):
                        if gk not in q_idx_map:
                            raise AmbientProfileError(
                                f"Query RnaAmbientProfile.index is missing group key {gk!r} (for sample {sid!r})."
                            )
                        if gk not in q_n_emp_raw or q_n_emp_raw[gk] < 0:
                            raise AmbientProfileError(
                                f"Query RnaAmbientProfile.n_empty_droplets is missing entry for {gk!r} (sample {sid!r})."
                            )
                    q_emp = np.array(
                        [float(aligned_q_rna.empty_median[q_idx_map[gk]]) for gk in q_group_keys],
                        dtype=np.float64,
                    )
                    q_mass = np.array(
                        [float(aligned_q_rna.mass_in_genes[q_idx_map[gk]]) for gk in q_group_keys],
                        dtype=np.float64,
                    )
                    q_n_emp_map = {
                        _coerce_row_key(sid): q_n_emp_raw[gk]
                        for sid, gk in zip(new_query_samples, q_group_keys, strict=True)
                    }
            else:
                warnings.warn(
                    f"No query rna_ambient_profile was supplied for sample-indexed RNA ambient reference; "
                    f"falling back to the mean reference RNA ambient profile for query sample(s) {new_query_samples}. "
                    "Pass rna_ambient_profile=... estimated from query empty droplets for calibrated decontamination.",
                    UserWarning,
                    stacklevel=3,
                )
                mean_prof = ref_rna_prof_rows.mean(axis=0, keepdims=True)
                mean_prof = mean_prof / np.maximum(mean_prof.sum(axis=1, keepdims=True), 1e-12)
                q_rna_prof = np.repeat(mean_prof, n_q_s, axis=0)
                mean_log_tot = float(np.mean(ref_rna_log_tot_rows))
                q_rna_log_tot = np.full(n_q_s, mean_log_tot, dtype=np.float64)
                q_emp = np.full(n_q_s, mean_emp, dtype=np.float64)
                q_mass = np.full(n_q_s, mean_mass, dtype=np.float64)
                q_n_emp_map = {_coerce_row_key(sid): 0 for sid in new_query_samples}

            combined_rna_prof = np.vstack([ref_rna_prof_rows, q_rna_prof])
            combined_rna_log_tot = np.concatenate([ref_rna_log_tot_rows, q_rna_log_tot])
            combined_emp = np.concatenate([ref_emp, q_emp])
            combined_mass = np.concatenate([ref_mass, q_mass])
            combined_n_emp = {**ref_n_emp_map, **q_n_emp_map}
            rna_gene_ids = (
                ref_rna_ambient.gene_ids
                if ref_rna_ambient.gene_ids is not None and len(ref_rna_ambient.gene_ids) == len(ref_gene_names)
                else None
            )
            combined_rna_ambient_profile = RnaAmbientProfile(
                gene_names=list(ref_gene_names),
                profile=combined_rna_prof,
                log_ambient_total=combined_rna_log_tot,
                empty_median=combined_emp,
                n_empty_droplets=combined_n_emp,
                mass_in_genes=combined_mass,
                gene_ids=rna_gene_ids,
                index=tuple(combined_samples),
                index_key=ref_sample_key,
                settings={**ref_rna_ambient.settings, "source": "query_combined_sample_indexed"},
            )
            rna_ambient_promoted = True
        else:
            combined_rna_ambient_profile = ref_rna_ambient

    # 8. Instantiate query model with reference architecture + expanded sample count, then load ref weights
    non_kwargs = dict(ref_init_params.get("non_kwargs", {}))
    model_kwargs = dict(ref_init_params.get("kwargs", {}).get("model_kwargs", {}))
    for drop_k in ("ambient_profile", "measured_proteins_by_sample", "rna_ambient_profile"):
        non_kwargs.pop(drop_k, None)
        model_kwargs.pop(drop_k, None)

    qu_kw = dict(non_kwargs.pop("qu_kwargs", None) or model_kwargs.get("qu_kwargs") or {})
    qu_kw["use_protein_mask_channels"] = ref["use_mask_channels"]
    qu_kw["n_layers"] = ref["qu_n_layers"]
    model_kwargs["qu_kwargs"] = qu_kw
    non_kwargs["protein_noise_model"] = ref_noise_model
    non_kwargs["isotype_names"] = ref["isotype_names"]
    non_kwargs["ambient_profile"] = combined_ambient_profile
    if combined_rna_ambient_profile is not None:
        non_kwargs["rna_ambient_profile"] = combined_rna_ambient_profile
    non_kwargs["measured_proteins_by_sample"] = {
        sid: [ref_prot_names[j] for j in np.flatnonzero(combined_mask[i])] for i, sid in enumerate(combined_samples)
    }
    non_kwargs.pop("override_missing_proteins", None)
    model_kwargs["override_missing_proteins"] = True
    for dup_k in set(non_kwargs) & set(model_kwargs):
        model_kwargs.pop(dup_k, None)

    token = _LOADING_CHECKPOINT.set(True)
    v3_token = _LOADING_MISSING_V3_DEFAULTS.set(ref["missing_v3_defaults"])
    try:
        query_model = cls(work_adata, **non_kwargs, **model_kwargs)
    finally:
        _LOADING_MISSING_V3_DEFAULTS.reset(v3_token)
        _LOADING_CHECKPOINT.reset(token)

    # 9. Load reference state dict (surgically copying [:S_ref] into all expanded sample tables).
    # Layout invariant: rows [0..n_ref_samples-1] belong to frozen reference donors and rows
    # [n_ref_samples..n_total_samples-1] hold trainable query donors; later gradient hooks and
    # save()-time restoration pin the [:n_ref_samples] slice so query updates never drift reference OOD.
    q_state = query_model.module.state_dict()
    sample_table_keys = {
        "qu.sample_embed.weight",
        "qu.cond_norm1.gamma_embedding.weight",
        "qu.cond_norm1.beta_embedding.weight",
        "qu.cond_norm2.gamma_embedding.weight",
        "qu.cond_norm2.beta_embedding.weight",
        "qz.embedding.weight",
        "n_obs_per_sample",
        "rna_profile",
        "rna_log_total",
        "rna_log_lib_med",
    }
    skip_buffers = {
        "ambient_profile",
        "sample_ambient_rates",
        "sample_ambient_log_scale",
        "sample_protein_mask",
        "pyro_param_store",
        "_batch_protein_mask",
        "n_obs_per_batch",
        "n_obs_per_batch_protein",
    }
    if rna_ambient_promoted:
        skip_buffers.update({"rna_profile", "rna_log_total", "rna_log_lib_med"})
    dropped_keys = [key for key in ref_state if key not in q_state and key not in skip_buffers]
    if dropped_keys:
        raise RuntimeError(
            f"Query model architecture mismatch: {len(dropped_keys)} reference state_dict key(s) "
            f"missing from query model and would be silently dropped: {dropped_keys[:10]}."
        )
    for key, ref_tensor in ref_state.items():
        if key in skip_buffers:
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
    query_model.module.load_state_dict(q_state, strict=True)

    # Restore exact reference n_obs_per_batch, n_obs_per_batch_protein, and _batch_protein_mask buffers
    if ref["n_obs_per_batch"] is not None:
        ref_nb = torch.as_tensor(ref["n_obs_per_batch"], dtype=torch.float32, device=query_model.device)
        query_model.module.register_buffer("n_obs_per_batch", ref_nb, persistent=True)
        query_model.n_obs_per_batch_ = ref_nb.detach().cpu().tolist()
    if ref["n_obs_per_batch_protein"] is not None:
        ref_nbp = torch.as_tensor(ref["n_obs_per_batch_protein"], dtype=torch.float32, device=query_model.device)
        query_model.module.register_buffer("n_obs_per_batch_protein", ref_nbp, persistent=True)
        query_model.n_obs_per_batch_protein_ = ref_nbp.detach().cpu().tolist()
    if ref["batch_protein_mask"] is not None:
        query_model.module.register_buffer(
            "_batch_protein_mask",
            torch.as_tensor(ref["batch_protein_mask"], dtype=torch.bool, device=query_model.device),
            persistent=True,
        )
    elif (
        ref_sp_mask.all()
        and "protein_batch_mask"
        not in ref_registry["field_registries"][REGISTRY_KEYS.PROTEIN_EXP_KEY]["state_registry"]
    ):
        query_model.module.register_buffer("_batch_protein_mask", None, persistent=True)
        query_model.module.register_buffer("n_obs_per_batch_protein", None, persistent=True)
        query_model.n_obs_per_batch_protein_ = None
    # Restore reference override_missing_proteins in init_params_ (temporarily forced True above).
    q_init_mk = query_model.init_params_.setdefault("kwargs", {}).setdefault("model_kwargs", {})
    if ref["override_missing_proteins"] is None:
        q_init_mk.pop("override_missing_proteins", None)
    else:
        q_init_mk["override_missing_proteins"] = ref["override_missing_proteins"]
    if (
        rna_ambient_promoted
        and ref_rna_prof_rows is not None
        and ref_rna_log_tot_rows is not None
        and ref_rna_log_lib_rows is not None
    ):
        with torch.no_grad():
            query_model.module.rna_profile[:n_ref_samples].copy_(
                torch.as_tensor(ref_rna_prof_rows, dtype=torch.float32, device=query_model.device)
            )
            query_model.module.rna_log_total[:n_ref_samples, 0].copy_(
                torch.as_tensor(ref_rna_log_tot_rows, dtype=torch.float32, device=query_model.device)
            )
            query_model.module.rna_log_lib_med[:n_ref_samples, 0].copy_(
                torch.as_tensor(ref_rna_log_lib_rows, dtype=torch.float32, device=query_model.device)
            )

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
    freeze_all = not bool(unfrozen)
    surgery_cfg = {
        "n_ref_samples": n_ref_samples,
        "freeze_encoder": freeze_all,
        "freeze_decoder": freeze_all,
        "freeze_reference_samples": freeze_all,
        "freeze_nuisance": freeze_all,
    }
    query_model.module.configure_query_surgery(**surgery_cfg)
    query_model._is_query_model = True
    query_model._n_ref_samples = n_ref_samples
    query_model._query_surgery_config = surgery_cfg
    query_model._ref_train_cells_per_sample = ref["n_train_cells"]
    query_model._ref_sample_names = ref_sample_order
    query_model._query_sample_names = new_query_samples
    query_model._ref_u_posterior_loc = ref["u_posterior"]
    # Preserve reference sample modal batch, modal batch share, and training cell counts on [:n_ref_samples].
    if ref["sample_modal_batch"] is not None and len(ref["sample_modal_batch"]) == n_ref_samples:
        query_model.sample_modal_batch_[:n_ref_samples] = [int(b) for b in ref["sample_modal_batch"]]
    if ref["sample_modal_batch_share"] is not None and len(ref["sample_modal_batch_share"]) == n_ref_samples:
        query_model.sample_modal_batch_share_[:n_ref_samples] = [float(s) for s in ref["sample_modal_batch_share"]]
    n_train_init = np.zeros(n_total_samples, dtype=np.int64)
    n_train_init[:n_ref_samples] = np.asarray(ref["n_train_cells"], dtype=np.int64)
    query_model.n_train_cells_per_sample_ = n_train_init
    if query_model.ambient_log_scale_by_sample_ is not None:
        query_model.ambient_log_scale_by_sample_ = query_model.module.sample_ambient_log_scale.tolist()
    query_model._use_adversarial_classifier = ref["use_adversarial"]
    query_model.use_adversarial_classifier_ = ref["use_adversarial"]
    query_model.is_trained_ = False

    if accelerator != "auto" or device != "auto":
        from hdprovi._scvi_compat import parse_device_args

        devices_arg: str | int | list[int] = device
        if isinstance(device, int) and not isinstance(device, bool):
            use_gpu_index = accelerator in {"gpu", "cuda"} or (accelerator == "auto" and torch.cuda.is_available())
            if use_gpu_index:
                if device < 0:
                    raise ValueError(f"GPU device index must be >= 0, got {device}.")
                devices_arg = [device]
            else:
                devices_arg = 1
        _, _, target_device = parse_device_args(
            accelerator=accelerator,
            devices=devices_arg,
            return_device="torch",
            validate_single_device=True,
        )
        query_model.to_device(target_device)

    return query_model
