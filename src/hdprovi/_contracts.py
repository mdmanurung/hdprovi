"""Fail-closed data and configuration contracts for HDProVI."""

from __future__ import annotations

import math
import re
import warnings
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy import sparse

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Any

    from anndata import AnnData


_VALID_U_PRIORS = frozenset({"standard", "mog"})


def validate_u_prior(u_prior: str) -> str:
    """Validate the ``u_prior`` enum (``'standard'`` or ``'mog'``)."""
    if u_prior not in _VALID_U_PRIORS:
        raise ValueError("u_prior must be exactly one of {'standard', 'mog'}.")
    return u_prior


def _as_dense_block(value: Any, *, dtype: Any = None) -> np.ndarray:
    """Coerce sparse matrices, pandas frames/series, or array-likes into a dense ndarray."""
    if sparse.issparse(value):
        arr = value.toarray()
        return np.asarray(arr) if dtype is None else np.asarray(arr, dtype=dtype)
    if isinstance(value, (pd.DataFrame, pd.Series)):
        return value.to_numpy() if dtype is None else value.to_numpy(dtype=dtype)
    if hasattr(value, "toarray"):
        arr = value.toarray()
        return np.asarray(arr) if dtype is None else np.asarray(arr, dtype=dtype)
    return np.asarray(value) if dtype is None else np.asarray(value, dtype=dtype)


def _iter_matrix_values(matrix: Any, *, chunk_size: int = 1024):
    if sparse.issparse(matrix):
        yield np.asarray(matrix.data)
        return
    if isinstance(matrix, pd.DataFrame):
        for start in range(0, matrix.shape[0], chunk_size):
            yield matrix.iloc[start : start + chunk_size].to_numpy()
        return

    shape = getattr(matrix, "shape", None)
    if shape is None or len(shape) != 2:
        raise ValueError("Count input must be a two-dimensional matrix.")
    for start in range(0, int(shape[0]), chunk_size):
        block = matrix[start : start + chunk_size]
        yield _as_dense_block(block)


def coerce_sparray_to_spmatrix(matrix: Any) -> Any:
    """Convert ``scipy.sparse.sparray`` to a compatible ``spmatrix`` for scvi-tools, else return unchanged."""
    if not (sparse.issparse(matrix) and not sparse.isspmatrix(matrix)):
        return matrix
    if isinstance(matrix, sparse.csc_array):
        return sparse.csc_matrix(matrix)
    return sparse.csr_matrix(matrix)


_HTO_PATTERN = re.compile(r"(?i)(?:^|[^a-z0-9])(hto[\-_0-9]*|hashtag|hash[\-_]?tag)(?:$|[^a-z0-9])")


def warn_if_hto_proteins(protein_names: Sequence[Any] | None) -> None:
    """Emit a non-blocking warning if protein names look like hashtag oligos (HTOs)."""
    if protein_names is None:
        return
    hits = [str(p) for p in protein_names if _HTO_PATTERN.search(str(p))]
    if hits:
        preview = ", ".join(repr(h) for h in hits[:5])
        suffix = f" (+{len(hits) - 5} more)" if len(hits) > 5 else ""
        warnings.warn(
            f"Registered protein axis contains hashtag-like feature(s) ({preview}{suffix}). "
            "Separate sample-demultiplexing HTOs from the surface-protein panel before fitting HDProVI "
            "(see docs/scope.md).",
            UserWarning,
            stacklevel=3,
        )


def validate_count_matrix(matrix: Any, *, name: str, chunk_size: int = 1024) -> None:
    """Exhaustively require finite, non-negative, integer-like count values."""
    shape = getattr(matrix, "shape", None)
    if shape is None or len(shape) != 2:
        raise ValueError(f"{name} must be a two-dimensional count matrix.")

    offset = 0
    for raw in _iter_matrix_values(matrix, chunk_size=chunk_size):
        values = np.asarray(raw).reshape(-1)
        if values.size == 0:
            continue
        if np.issubdtype(values.dtype, np.complexfloating):
            raise ValueError(f"{name} must contain real-valued raw counts, not complex values.")
        if values.dtype.kind not in {"b", "i", "u", "f"}:
            raise ValueError(f"{name} must use a real numeric dtype for raw counts; got {values.dtype}.")
        try:
            numeric = values.astype(np.float64, copy=False)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must contain numeric raw counts.") from exc

        finite = np.isfinite(numeric)
        if not finite.all():
            local = int(np.flatnonzero(~finite)[0])
            raise ValueError(f"{name} contains a non-finite value at scanned offset {offset + local}.")
        non_negative = numeric >= 0.0
        if not non_negative.all():
            local = int(np.flatnonzero(~non_negative)[0])
            raise ValueError(f"{name} contains a negative value at scanned offset {offset + local}.")
        integer_like = np.isclose(numeric, np.rint(numeric), rtol=0.0, atol=1e-8)
        if not integer_like.all():
            local = int(np.flatnonzero(~integer_like)[0])
            raise ValueError(f"{name} contains a non-integer-like value at scanned offset {offset + local}.")
        offset += values.size


def validate_anndata_counts(
    adata: AnnData,
    *,
    layer: str | None,
    protein_expression_obsm_key: str,
) -> None:
    """Validate RNA and protein counts before setup mutates ``adata``."""
    if layer is None:
        rna = adata.X
        rna_name = "adata.X RNA"
    else:
        if layer not in adata.layers:
            raise KeyError(f"RNA count layer {layer!r} is absent from adata.layers.")
        rna = adata.layers[layer]
        rna_name = f"adata.layers[{layer!r}] RNA"
    if protein_expression_obsm_key not in adata.obsm:
        raise KeyError(f"Protein count matrix {protein_expression_obsm_key!r} is absent from adata.obsm.")
    validate_count_matrix(rna, name=rna_name)
    validate_count_matrix(
        adata.obsm[protein_expression_obsm_key],
        name=f"adata.obsm[{protein_expression_obsm_key!r}] protein",
    )


def take_matrix_rows(matrix: Any, indices: Sequence[int] | np.ndarray) -> np.ndarray:
    """Return dense rows with DataFrame/sparse/backed parity and stable order."""
    rows = np.asarray(indices, dtype=np.int64).reshape(-1)
    if isinstance(matrix, pd.DataFrame):
        return matrix.iloc[rows].to_numpy()
    if sparse.issparse(matrix):
        if not sparse.isspmatrix_csr(matrix) and not sparse.isspmatrix_csc(matrix):
            matrix = matrix.tocsr()
        return matrix[rows].toarray()
    if rows.size == 0:
        shape = getattr(matrix, "shape", None)
        n_cols = int(shape[1]) if shape is not None and len(shape) == 2 else 0
        return np.empty((0, n_cols), dtype=getattr(matrix, "dtype", np.float64))
    try:
        value = matrix[rows]
    except (TypeError, ValueError, IndexError):
        # Backed h5py datasets require strictly increasing unique indices (no duplicates or unsorted rows).
        unique_rows, inverse = np.unique(rows, return_inverse=True)
        unique_value = _as_dense_block(matrix[unique_rows])
        return np.asarray(unique_value)[inverse]
    return _as_dense_block(value)


def authoritative_protein_names(
    adata: AnnData,
    *,
    protein_expression_obsm_key: str,
    protein_names_uns_key: str | None,
    required: bool,
    require_strings: bool = True,
) -> np.ndarray | None:
    """Resolve and validate an authoritative protein axis for one AnnData.

    ``require_strings=False`` accepts non-string labels (for example the integer columns of
    ``pd.DataFrame(array)``) and still checks emptiness, uniqueness and agreement.
    """
    matrix = adata.obsm[protein_expression_obsm_key]
    width = int(matrix.shape[1])

    def _validated_names(values: Any, *, source: str) -> np.ndarray:
        names = np.asarray(values, dtype=object)
        if names.ndim != 1:
            raise ValueError(f"{source} must be a one-dimensional sequence of protein names.")
        if names.size == 0 or width == 0:
            raise ValueError("The authoritative protein axis must not be empty.")
        if names.size != width:
            raise ValueError(f"{source} has {names.size} entries but the matrix has {width} columns.")
        normalized: list[Any] = []
        for value in names.tolist():
            # Check the scalar type before any missingness predicate: pd.isna on
            # a list-like value returns an array whose truth value is ambiguous.
            if require_strings:
                if not isinstance(value, str) or not value.strip():
                    raise ValueError("Protein names must be non-empty strings.")
            else:
                if value is None or (isinstance(value, (float, np.floating)) and np.isnan(value)):
                    raise ValueError("Protein names must not contain missing (None/NaN) values.")
                if isinstance(value, str) and not value.strip():
                    raise ValueError("Protein names must not contain empty or whitespace-only strings.")
                if not isinstance(value, (list, tuple, dict, set, np.ndarray, pd.Series, pd.Index)):
                    if bool(pd.isna(value)):
                        raise ValueError("Protein names must not contain missing values.")
            normalized.append(value)
        if len(set(normalized)) != len(normalized):
            raise ValueError("Protein names must be unique.")
        str_names = [str(v) for v in normalized]
        if len(set(str_names)) != len(str_names):
            raise ValueError(
                "Protein names must remain unique after string conversion (for example 1 and '1' collide)."
            )
        return np.asarray(normalized, dtype=object)

    dataframe_names = None
    if isinstance(matrix, pd.DataFrame):
        dataframe_names = _validated_names(
            matrix.columns,
            source=f"adata.obsm[{protein_expression_obsm_key!r}] DataFrame columns",
        )

    uns_names = None
    if protein_names_uns_key is not None:
        if protein_names_uns_key not in adata.uns:
            raise KeyError(f"Protein-name authority {protein_names_uns_key!r} is absent from adata.uns.")
        uns_names = _validated_names(
            adata.uns[protein_names_uns_key],
            source=f"adata.uns[{protein_names_uns_key!r}]",
        )

    if dataframe_names is not None and uns_names is not None:
        if not np.array_equal(dataframe_names, uns_names):
            raise ValueError(
                "Protein names in DataFrame columns and protein_names_uns_key must agree exactly in name and order."
            )
        return dataframe_names
    if dataframe_names is not None:
        return dataframe_names
    if uns_names is not None:
        return uns_names
    if required:
        raise ValueError(
            "Multi-file protein inputs require authoritative names from DataFrame "
            "columns or protein_names_uns_key; equal width is insufficient."
        )
    return None


def warn_if_samples_share_donors(obs: pd.DataFrame, *, sample_key: str, samples: Sequence[Any]) -> None:
    """Warn when a donor-like ``obs`` column shows repeated donors but no ``donor_key`` was given."""
    subset = obs.loc[obs[sample_key].astype(str).isin({str(s) for s in samples})]
    n_samples = subset[sample_key].nunique()
    for column in obs.columns:
        words = set(re.split(r"[^a-z]+", str(column).lower()))
        if column == sample_key or not words & {"donor", "patient", "subject", "individual", "participant"}:
            continue
        per_sample = subset.groupby(sample_key, observed=True)[column].nunique()
        n_donors = subset[column].nunique()
        # one donor per sample, fewer donors than samples, and more than a two-level flag such as "patient"
        if bool((per_sample == 1).all()) and 2 < n_donors < n_samples:
            warnings.warn(
                f"obs[{column!r}] has {n_donors} values over {n_samples} samples, so some donors may have several "
                f"samples. The permutations treat every sample as an independent donor. Pass donor_key={column!r} "
                "if this column names the donors.",
                UserWarning,
                stacklevel=3,
            )
            return


def validate_sample_metadata(
    obs: pd.DataFrame,
    *,
    sample_key: str,
    covariate_keys: Sequence[str] = (),
    donor_key: str | None = None,
    sample_subset: Sequence[Any] | None = None,
    authoritative_order: Sequence[Any] | None = None,
) -> tuple[list[Any], pd.DataFrame]:
    """Validate sample mappings and return samples in the declared subset order.

    Null and constancy checks run on the cells of the selected samples only, so a sample
    left out by ``sample_subset`` (for example an unstained control without covariates)
    does not block the analysis.
    """
    requested_columns = [sample_key, *covariate_keys]
    if donor_key is not None:
        requested_columns.append(donor_key)
    requested_columns = list(dict.fromkeys(requested_columns))
    missing = [key for key in requested_columns if key not in obs.columns]
    if missing:
        raise KeyError(f"Missing required sample metadata columns: {missing}.")

    missing_mask = obs[sample_key].isna()
    if bool(missing_mask.any()):
        raise ValueError(
            f"Sample metadata column {sample_key!r} contains null values at {int(missing_mask.sum())} cells."
        )

    observed = list(pd.unique(obs[sample_key]))
    authority = list(authoritative_order) if authoritative_order is not None else observed
    if len(authority) != len(set(authority)):
        raise ValueError("The authoritative sample order contains duplicates.")
    unknown_observed = [value for value in observed if value not in set(authority)]
    missing_observed = [value for value in authority if value not in set(observed)]
    if unknown_observed or missing_observed:
        raise ValueError(
            "Observed samples do not match the authoritative registered sample order: "
            f"unknown={unknown_observed}, absent={missing_observed}."
        )

    if sample_subset is None:
        selected = authority
    else:
        if isinstance(sample_subset, (str, bytes)):
            raise TypeError("sample_subset must be a non-string sequence of sample names.")
        selected = list(sample_subset)
        if not selected:
            raise ValueError("sample_subset must not be empty.")
        if len(selected) != len(set(selected)):
            raise ValueError("sample_subset must not contain duplicate sample names.")
        unknown = [value for value in selected if value not in set(authority)]
        if unknown:
            raise ValueError(f"sample_subset contains unknown sample names: {unknown}.")

    if sample_subset is not None:
        obs = obs[obs[sample_key].isin(selected)]
    for key in requested_columns[1:]:
        missing_mask = obs[key].isna()
        if bool(missing_mask.any()):
            raise ValueError(f"Sample metadata column {key!r} contains null values at {int(missing_mask.sum())} cells.")

    mapping_keys = list(dict.fromkeys([*covariate_keys, *([donor_key] if donor_key else [])]))
    for key in mapping_keys:
        counts = obs.groupby(sample_key, observed=True, dropna=False)[key].nunique(dropna=False)
        bad = counts[counts != 1]
        if len(bad):
            raise ValueError(
                f"Sample metadata {key!r} is not constant within {sample_key!r}; "
                "each sample must map to exactly one non-null value. "
                f"invalid samples: {bad.index.tolist()}."
            )

    info = obs[requested_columns].drop_duplicates().set_index(sample_key)
    if info.index.has_duplicates:
        duplicated = info.index[info.index.duplicated()].unique().tolist()
        raise ValueError(f"Ambiguous sample metadata mappings for samples: {duplicated}.")
    return selected, info.loc[selected]


def _multinomial_permutations(counts: Sequence[int]) -> int:
    """Return ``sum(counts)! / prod(c!)`` for non-negative integer group sizes."""
    total = int(sum(counts))
    denom = 1
    for count in counts:
        denom *= math.factorial(int(count))
    return math.factorial(total) // denom


def check_design(
    adata: AnnData | pd.DataFrame,
    *,
    sample_key: str,
    covariate_keys: str | Sequence[str],
    donor_key: str | None = None,
    batch_key: str | None = None,
    sample_subset: Sequence[Any] | None = None,
) -> pd.DataFrame:
    """Audit sample-level study design, donor nesting, batch aliasing, and permutation size.

    Parameters
    ----------
    adata
        ``AnnData`` whose ``obs`` table is inspected, or a ``DataFrame`` of cell metadata.
    sample_key
        Column identifying biological samples.
    covariate_keys
        One or more sample-level covariate columns to audit.
    donor_key
        Optional column identifying biological donors when donors contribute multiple
        samples (for example, longitudinal timepoints). Passing ``sample_key`` treats
        every sample as its own donor.
    batch_key
        Optional technical batch or capture-lane column checked for perfect confounding
        (aliasing) with each covariate. Passing ``sample_key`` (one lane per sample) is
        allowed.
    sample_subset
        Optional subset of samples to restrict the audit to. Samples outside it are not
        checked for null or non-constant covariates.

    Returns
    -------
    pandas.DataFrame
        One row per covariate with columns ``covariate``, ``design``
        (``"unblocked"``, ``"between_donor"``, ``"within_donor_paired"``, or ``"mixed"``),
        ``n_samples``, ``n_donors``, ``n_levels``, ``min_samples_per_level``,
        ``min_donors_per_level``, ``batch_aliased``, and ``n_permutations``.
    """
    if isinstance(adata, pd.DataFrame):
        obs = adata
    elif hasattr(adata, "mod"):
        obs = adata.obs.copy()
        for mod_obj in adata.mod.values():
            for col in mod_obj.obs.columns:
                if col not in obs.columns:
                    obs[col] = mod_obj.obs[col].reindex(obs.index)
    else:
        obs = adata.obs
    cov_list = [covariate_keys] if isinstance(covariate_keys, str) else list(covariate_keys)
    if not cov_list:
        raise ValueError("covariate_keys must contain at least one column name.")
    # set_index(sample_key) removes the sample column, so a donor, batch, or covariate key
    # that names it reads a copy instead.
    cov_aliases: dict[str, str] = {}
    if sample_key in (donor_key, batch_key) or sample_key in cov_list:
        alias = f"{sample_key}__as_key"
        while alias in obs.columns:
            alias = f"{alias}_"
        obs = obs.assign(**{alias: obs[sample_key]})
        donor_key = alias if donor_key == sample_key else donor_key
        batch_key = alias if batch_key == sample_key else batch_key
        if sample_key in cov_list:
            cov_aliases[sample_key] = alias

    resolved_covs = [cov_aliases.get(cov, cov) for cov in cov_list]
    validate_keys = list(dict.fromkeys([*resolved_covs, *([batch_key] if batch_key is not None else [])]))
    _, info = validate_sample_metadata(
        obs,
        sample_key=sample_key,
        covariate_keys=validate_keys,
        donor_key=donor_key,
        sample_subset=sample_subset,
    )

    n_samples = int(len(info))
    n_donors = int(info[donor_key].nunique()) if donor_key is not None else n_samples
    n_batches = int(info[batch_key].nunique()) if batch_key is not None else 0

    rows: list[dict[str, Any]] = []
    for cov in cov_list:
        cov_col = cov_aliases.get(cov, cov)
        level_sample_counts = info.groupby(cov_col, observed=True).size()
        n_levels = int(len(level_sample_counts))
        min_samples_per_level = int(level_sample_counts.min()) if n_levels > 0 else 0

        if donor_key is None:
            design = "unblocked"
            min_donors_per_level = min_samples_per_level
            n_permutations = _multinomial_permutations(level_sample_counts.tolist()) if n_levels >= 2 else 0
        else:
            per_donor_cov = info.groupby(donor_key, observed=True)[cov_col].nunique(dropna=False)
            per_donor_size = info.groupby(donor_key, observed=True).size()
            level_donor_counts = info.groupby(cov_col, observed=True)[donor_key].nunique(dropna=False)
            min_donors_per_level = int(level_donor_counts.min()) if n_levels > 0 else 0

            if bool((per_donor_cov == 1).all()):
                design = "between_donor"
                n_permutations = _multinomial_permutations(level_donor_counts.tolist()) if n_levels >= 2 else 0
            elif n_levels >= 2 and bool((per_donor_cov == n_levels).all()) and bool((per_donor_size == n_levels).all()):
                design = "within_donor_paired"
                n_permutations = math.factorial(n_levels) ** n_donors
            else:
                design = "mixed"
                n_permutations = 0

        if batch_key is None or n_levels < 2 or n_batches < 2:
            batch_aliased = False
        elif batch_key == cov_col:
            batch_aliased = True
        else:
            # Exact connected-component rank check on the level x batch bipartite incidence graph:
            # an additive two-way model is rank-deficient (rank < n_levels + n_batches - 1) iff
            # the bipartite incidence graph has > 1 connected component (catches block/partial aliasing).
            ct = pd.crosstab(info[cov_col], info[batch_key]).to_numpy() > 0
            n_l, n_b = ct.shape
            adj = np.zeros((n_l + n_b, n_l + n_b), dtype=np.int8)
            adj[:n_l, n_l:] = ct
            adj[n_l:, :n_l] = ct.T
            n_comp, _ = sparse.csgraph.connected_components(adj, directed=False)
            batch_aliased = bool(n_comp > 1)

        rows.append(
            {
                "covariate": cov,
                "design": design,
                "n_samples": n_samples,
                "n_donors": n_donors,
                "n_levels": n_levels,
                "min_samples_per_level": min_samples_per_level,
                "min_donors_per_level": min_donors_per_level,
                "batch_aliased": batch_aliased,
                "n_permutations": n_permutations,
            }
        )

    return pd.DataFrame(rows)
