"""Ambient ADT calibration from cell-free droplets.

The default estimator follows scAR's ``setup_anndata`` (Novartis/scar): non-cell
droplets with at least ``min_raw_counts`` total counts are iteratively scored under a
multinomial with the current ambient profile over the full feature axis (RNA + ADT),
retaining droplets with joint log-probability >= ``log(prob) * n_features``.

An optional ``method="umi_window"`` estimator selects non-cell droplets within an
explicit total-UMI window, and :func:`estimate_adt_ambient_per_sample` builds a
sample- or lane-indexed :class:`~hdprovi.AmbientProfile` with optional empirical Bayes
Dirichlet shrinkage toward the cohort mean.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
import scipy.sparse as sp

from hdprovi._exceptions import AmbientProfileError, FeatureMismatchError
from hdprovi.preprocessing._digest import feature_digest

MIN_CELL_FREE_DROPLETS = 50
DSB_PSEUDOCOUNT = 10.0
_STAT_CHUNK_ROWS = 8192


@dataclass(frozen=True)
class LaneAmbientInput:
    """Unfiltered droplet inputs for estimating ambient ADT rates in one capture lane or sample.

    Parameters
    ----------
    raw_counts
        Unfiltered droplets x features count matrix (dense or scipy sparse).
    raw_barcodes
        Unique barcode identifiers corresponding to the rows of ``raw_counts``.
    cell_barcodes
        Barcodes called as cells; strictly excluded from empty droplets.
    feature_names
        Ordered feature names corresponding to columns of ``raw_counts``.
    adt_features
        Optional subset of ``feature_names`` to profile; defaults to ``feature_names``.
    gene_ids
        Optional stable gene identifiers aligned with ``feature_names`` (forwarded when
        reusing this input for RNA ambient estimation).
    """

    raw_counts: Any
    raw_barcodes: Sequence[str] | np.ndarray
    cell_barcodes: Sequence[str] | np.ndarray
    feature_names: Sequence[str]
    adt_features: Sequence[str] | None = None
    gene_ids: Sequence[str] | None = None


def _coerce_row_key(value: Any) -> str:
    """Canonical string key for sample/lane/batch identifiers (1 and 1.0 agree)."""
    if value is None or value is pd.NA or value is pd.NaT:
        raise AmbientProfileError(f"Row/group key must not be missing; got {value!r}.")
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, (bool, np.bool_)):
        fval = float(value)
        if not np.isfinite(fval):
            raise AmbientProfileError(f"Row/group key must be finite; got {value!r}.")
        if fval.is_integer():
            return str(int(fval))
    return str(value)


def _to_builtin(value: Any) -> Any:
    """Turn numpy scalars and arrays inside dicts, lists and tuples into Python types, for JSON."""
    if isinstance(value, Mapping):
        return {_to_builtin(k): _to_builtin(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_builtin(v) for v in value]
    if isinstance(value, (np.generic, np.ndarray)):
        return value.tolist()
    return value


@dataclass(frozen=True)
class AmbientProfile:
    """Immutable pooled or sample/lane-indexed ambient ADT calibration with provenance.

    Parameters
    ----------
    feature_names
        Ordered protein names the statistics refer to.
    profile
        Ambient composition, shape ``(P,)`` for a pooled profile or ``(K, P)`` for an
        indexed multi-row profile. Each row sums to one.
    log1p_mean, log1p_sd
        Per-protein mean and SD of ``log1p`` counts over cell-free droplets.
    dsb_log_mean, dsb_log_sd
        Per-protein mean and SD of ``log(x + 10)`` over cell-free droplets.
    n_cell_free
        Total number of droplets called cell-free in the final selection.
    settings
        Algorithm settings, for provenance.
    droplet_counts
        Summed ADT counts over the cell-free droplets, shape ``(P,)`` or ``(K, P)``.
    index
        Ordered row identifiers (sample or lane IDs) when indexed; ``None`` for a
        single pooled profile.
    index_key
        Name of the metadata axis indexing rows (e.g. ``"sample"``, ``"lane"``,
        ``"batch"``), or ``None`` for a pooled profile.
    n_empty_droplets
        Per-row empty-droplet count mapping. Defaults to ``{"pooled": n_cell_free}``
        for pooled profiles.
    """

    feature_names: list[str]
    profile: np.ndarray
    log1p_mean: np.ndarray
    log1p_sd: np.ndarray
    dsb_log_mean: np.ndarray
    dsb_log_sd: np.ndarray
    n_cell_free: int
    settings: dict[str, Any] = field(default_factory=dict)
    droplet_counts: np.ndarray | None = None
    index: tuple[str, ...] | None = None
    index_key: str | None = None
    n_empty_droplets: dict[str, int] | None = None

    def __post_init__(self) -> None:
        if isinstance(self.feature_names, (str, bytes)):
            raise AmbientProfileError("AmbientProfile feature_names must be a sequence of names, not a bare string.")
        names = [str(n) for n in self.feature_names]
        if not names or len(set(names)) != len(names):
            raise AmbientProfileError("AmbientProfile feature_names must be non-empty and unique.")
        object.__setattr__(self, "feature_names", names)

        prof = np.array(self.profile, dtype=np.float64, copy=True)
        if prof.ndim not in (1, 2) or (prof.ndim == 2 and prof.shape[0] < 1) or prof.shape[-1] != len(names):
            raise AmbientProfileError(
                f"AmbientProfile.profile has shape {prof.shape}; expected ({len(names)},) or (K, {len(names)}) with K >= 1."
            )
        if not np.all(np.isfinite(prof)) or prof.min() < 0.0:
            raise AmbientProfileError("AmbientProfile.profile must be finite and non-negative.")
        row_sums = prof.sum(axis=-1, keepdims=True)
        if np.any(row_sums <= 0.0):
            raise AmbientProfileError("AmbientProfile.profile requires a positive sum for every row.")
        if not np.allclose(row_sums, 1.0, rtol=0.0, atol=1e-12):
            prof = prof / row_sums
        object.__setattr__(self, "profile", prof)
        for attr_name in ("log1p_mean", "log1p_sd", "dsb_log_mean", "dsb_log_sd"):
            arr = np.array(getattr(self, attr_name), dtype=np.float64, copy=True)
            if arr.shape != prof.shape:
                raise AmbientProfileError(
                    f"AmbientProfile.{attr_name} has shape {arr.shape}; expected {prof.shape} matching profile."
                )
            if not np.all(np.isfinite(arr)):
                raise AmbientProfileError(f"AmbientProfile.{attr_name} must be finite.")
            if attr_name.endswith("_sd") and arr.min() < 0.0:
                raise AmbientProfileError(f"AmbientProfile.{attr_name} must be non-negative.")
            object.__setattr__(self, attr_name, arr)
        if isinstance(self.n_cell_free, (bool, np.bool_)) or not isinstance(self.n_cell_free, (int, np.integer)):
            raise AmbientProfileError(
                f"AmbientProfile.n_cell_free must be a non-negative integer; got {self.n_cell_free!r}."
            )
        if int(self.n_cell_free) < 0:
            raise AmbientProfileError(f"AmbientProfile.n_cell_free must be >= 0; got {self.n_cell_free!r}.")
        object.__setattr__(self, "n_cell_free", int(self.n_cell_free))
        object.__setattr__(self, "settings", dict(self.settings))
        if self.droplet_counts is not None:
            dc = np.array(self.droplet_counts, dtype=np.float64, copy=True)
            if dc.shape != prof.shape:
                raise AmbientProfileError(
                    f"AmbientProfile.droplet_counts has shape {dc.shape}; expected {prof.shape} matching profile."
                )
            if not np.all(np.isfinite(dc)) or dc.min() < 0.0:
                raise AmbientProfileError("AmbientProfile.droplet_counts must be finite and non-negative.")
            object.__setattr__(self, "droplet_counts", dc)

        if self.index is not None:
            if isinstance(self.index, (str, bytes)):
                raise AmbientProfileError("AmbientProfile.index must be a sequence of labels, not a bare string.")
            idx = tuple(_coerce_row_key(k) for k in self.index)
            if len(set(idx)) != len(idx):
                raise AmbientProfileError("AmbientProfile index labels must be unique.")
            expected_rows = 1 if prof.ndim == 1 else prof.shape[0]
            if len(idx) != expected_rows:
                raise AmbientProfileError(f"AmbientProfile index has {len(idx)} entries, expected {expected_rows}.")
            object.__setattr__(self, "index", idx)
        elif prof.ndim == 2:
            inferred = tuple(str(i) for i in range(prof.shape[0]))
            object.__setattr__(self, "index", inferred)

        if self.n_empty_droplets is None:
            if self.index is None:
                object.__setattr__(self, "n_empty_droplets", {"pooled": int(self.n_cell_free)})
            elif prof.ndim == 1:
                object.__setattr__(self, "n_empty_droplets", {self.index[0]: int(self.n_cell_free)})
        else:
            coerced_empty: dict[str, int] = {}
            for k, v in self.n_empty_droplets.items():
                if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or int(v) < 0:
                    raise AmbientProfileError(
                        f"AmbientProfile.n_empty_droplets[{k!r}] must be a non-negative integer; got {v!r}."
                    )
                coerced_empty[_coerce_row_key(k)] = int(v)
            object.__setattr__(self, "n_empty_droplets", coerced_empty)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AmbientProfile):
            return NotImplemented
        return self.to_dict() == other.to_dict()

    @property
    def digest(self) -> str:
        """SHA-256 digest of ``feature_names`` in exact order."""
        return feature_digest(self.feature_names)

    @property
    def feature_digest(self) -> str:
        """SHA-256 digest of ``feature_names`` in exact order."""
        return feature_digest(self.feature_names)

    @property
    def is_pooled(self) -> bool:
        """Whether this profile represents a single pooled ambient composition."""
        return self.index is None and self.index_key is None and self.profile.ndim == 1

    @property
    def rates(self) -> pd.DataFrame:
        """Ambient composition as a ``DataFrame`` indexed by sample/lane (or ``'pooled'``)."""
        if self.profile.ndim == 1:
            row_index = list(self.index) if self.index is not None else ["pooled"]
            data = self.profile[None, :]
        else:
            row_index = list(self.index) if self.index is not None else [str(i) for i in range(self.profile.shape[0])]
            data = self.profile
        return pd.DataFrame(data.copy(), index=row_index, columns=list(self.feature_names))

    def align_to_features(self, names: Sequence[Any]) -> AmbientProfile:
        """Return a copy reordered to ``names``; raises :class:`~hdprovi.FeatureMismatchError` on mismatch.

        Parameters
        ----------
        names
            Ordered target protein names to align this profile to.
        """
        if isinstance(names, (str, bytes)):
            raise TypeError("names must be a sequence of protein names, not a bare string.")
        target = [str(n) for n in names]
        if len(set(target)) != len(target):
            seen: set[str] = set()
            dups = sorted({n for n in target if n in seen or seen.add(n)})
            raise FeatureMismatchError(
                f"Target protein names contain duplicate entries {dups}; ambient profile features must be unique."
            )
        own = list(self.feature_names)
        if sorted(target) != sorted(own):
            raise FeatureMismatchError(
                "Ambient profile features do not match the registered protein axis: "
                f"missing {sorted(set(target) - set(own))}, extra {sorted(set(own) - set(target))}."
            )
        order = np.array([own.index(n) for n in target], dtype=np.int64)
        return AmbientProfile(
            feature_names=target,
            profile=self.profile[..., order],
            log1p_mean=self.log1p_mean[..., order],
            log1p_sd=self.log1p_sd[..., order],
            dsb_log_mean=self.dsb_log_mean[..., order],
            dsb_log_sd=self.dsb_log_sd[..., order],
            n_cell_free=self.n_cell_free,
            settings=dict(self.settings),
            droplet_counts=None if self.droplet_counts is None else self.droplet_counts[..., order],
            index=self.index,
            index_key=self.index_key,
            n_empty_droplets=None if self.n_empty_droplets is None else dict(self.n_empty_droplets),
        )

    def align_to_samples(
        self,
        sample_names: Sequence[Any],
        *,
        sample_to_group: Mapping[Any, Any] | None = None,
        allow_pooled_broadcast: bool = False,
    ) -> np.ndarray:
        """Align ambient rates to an ordered sequence of registered sample names.

        Enforces strict no-silent-broadcast: a pooled profile is refused for multi-sample
        cohorts unless ``allow_pooled_broadcast=True`` is explicitly passed. When
        ``index_key`` indexes capture lanes or batches rather than samples directly,
        supply ``sample_to_group`` (mapping each sample ID to its lane/batch ID).

        Parameters
        ----------
        sample_names
            Ordered registered sample identifiers to align rows to.
        sample_to_group
            Optional mapping from each sample ID to its lane or batch key in ``self.index``.
        allow_pooled_broadcast
            If ``True``, allow broadcasting a single pooled profile across multiple samples.
        """
        ordered_samples = [_coerce_row_key(s) for s in sample_names]
        if not ordered_samples:
            raise AmbientProfileError("sample_names must not be empty.")

        if self.is_pooled:
            if len(ordered_samples) > 1 and not allow_pooled_broadcast:
                raise AmbientProfileError(
                    "Refusing to silently broadcast a single pooled AmbientProfile across "
                    f"{len(ordered_samples)} samples. Estimate per-sample/per-lane profiles via "
                    "estimate_adt_ambient_per_sample(), or pass allow_pooled_broadcast=True explicitly."
                )
            return np.repeat(self.profile[None, :], len(ordered_samples), axis=0)

        rates_df = self.rates
        available = set(rates_df.index)

        if sample_to_group is not None:
            group_map = {_coerce_row_key(k): _coerce_row_key(v) for k, v in sample_to_group.items()}
            missing_samples = [s for s in ordered_samples if s not in group_map]
            if missing_samples:
                raise AmbientProfileError(
                    f"sample_to_group is missing mappings for registered samples: {missing_samples}."
                )
            target_keys = [group_map[s] for s in ordered_samples]
        else:
            target_keys = ordered_samples

        missing_groups = sorted({k for k in target_keys if k not in available})
        if missing_groups:
            raise AmbientProfileError(
                f"No ambient profile rows for {self.index_key or 'group'} keys {missing_groups}; "
                f"available keys: {sorted(available)}."
            )
        return rates_df.loc[target_keys].to_numpy(dtype=np.float64, copy=True)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this profile to a JSON-compatible dictionary."""
        profile_dict = {
            "version": "2.0",
            "feature_names": list(self.feature_names),
            "feature_digest": self.feature_digest,
            "profile": self.profile.tolist(),
            "log1p_mean": self.log1p_mean.tolist(),
            "log1p_sd": self.log1p_sd.tolist(),
            "dsb_log_mean": self.dsb_log_mean.tolist(),
            "dsb_log_sd": self.dsb_log_sd.tolist(),
            "n_cell_free": int(self.n_cell_free),
            "settings": dict(self.settings),
            "droplet_counts": None if self.droplet_counts is None else self.droplet_counts.tolist(),
            "index": None if self.index is None else list(self.index),
            "index_key": self.index_key,
            "n_empty_droplets": None if self.n_empty_droplets is None else dict(self.n_empty_droplets),
        }
        return _to_builtin(profile_dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AmbientProfile:
        """Reconstruct an :class:`~hdprovi.AmbientProfile` from :meth:`to_dict` output.

        Parameters
        ----------
        data
            Serialized dictionary produced by :meth:`to_dict`.
        """
        feature_names = [str(n) for n in data["feature_names"]]
        stored_digest = data.get("feature_digest")
        if stored_digest is not None and stored_digest != feature_digest(feature_names):
            raise FeatureMismatchError(
                "Stored AmbientProfile feature_digest does not match feature_names; file may be corrupted."
            )
        droplet_counts = data.get("droplet_counts")
        index_val = data.get("index")
        return cls(
            feature_names=feature_names,
            profile=np.asarray(data["profile"], dtype=np.float64),
            log1p_mean=np.asarray(data["log1p_mean"], dtype=np.float64),
            log1p_sd=np.asarray(data["log1p_sd"], dtype=np.float64),
            dsb_log_mean=np.asarray(data["dsb_log_mean"], dtype=np.float64),
            dsb_log_sd=np.asarray(data["dsb_log_sd"], dtype=np.float64),
            n_cell_free=int(data["n_cell_free"]),
            settings=dict(data.get("settings", {})),
            droplet_counts=None if droplet_counts is None else np.asarray(droplet_counts, dtype=np.float64),
            index=None if index_val is None else tuple(str(k) for k in index_val),
            index_key=data.get("index_key"),
            n_empty_droplets=data.get("n_empty_droplets"),
        )


def _log_stats(counts: sp.csr_matrix, pseudocount: float) -> tuple[np.ndarray, np.ndarray]:
    """Column mean and ddof=1 SD of ``log(counts + pseudocount)`` in exact O(nnz) sparse form."""
    if not counts.has_canonical_format:
        counts = counts.copy()
        counts.sum_duplicates()
    n, p = counts.shape
    c0 = float(np.log(pseudocount))
    if n == 0:
        return np.full(p, np.nan, dtype=np.float64), np.full(p, np.nan, dtype=np.float64)
    # Shift by c0 = log(pseudocount): log(x + c) - log(c) = log1p(x / c), identically 0.0 when x == 0.
    nz_mask = counts.data != 0.0
    nz_cols = counts.indices[nz_mask]
    nz_d = np.log1p(counts.data[nz_mask].astype(np.float64, copy=False) / float(pseudocount))
    nnz_per_col = np.bincount(nz_cols, minlength=p)
    d_mean = np.bincount(nz_cols, weights=nz_d, minlength=p) / float(n)
    mean = c0 + d_mean
    if n <= 1:
        return mean, np.zeros(p, dtype=np.float64)

    # Exact cancellation-free sum of squared deviations: nonzero entries + (n - nnz_j) zero entries.
    sq_dev = (nz_d - d_mean[nz_cols]) ** 2
    ss = np.bincount(nz_cols, weights=sq_dev, minlength=p) + (n - nnz_per_col) * (d_mean**2)
    # Clamp all-zero and constant-nonzero columns to exact 0.0 (no 1e-15 floating-point dust).
    is_const = nnz_per_col == 0
    if nz_cols.size:
        full_cols = nnz_per_col == n
        if full_cols.any():
            col_min = np.full(p, np.inf, dtype=np.float64)
            col_max = np.full(p, -np.inf, dtype=np.float64)
            np.minimum.at(col_min, nz_cols, nz_d)
            np.maximum.at(col_max, nz_cols, nz_d)
            is_const = is_const | (full_cols & (col_min == col_max))
    var = np.where(is_const | (ss <= 0.0), 0.0, ss / float(n - 1))
    return mean, np.sqrt(var)


def estimate_adt_ambient(
    raw_counts: Any,
    raw_barcodes: Sequence[str] | np.ndarray,
    cell_barcodes: Sequence[str] | np.ndarray,
    feature_names: Sequence[str],
    adt_features: Sequence[str] | None = None,
    *,
    method: Literal["scar", "umi_window"] = "scar",
    umi_bounds: tuple[int, int] | None = None,
    max_adt_umi: int | float | None = None,
    min_empty_droplets: int = MIN_CELL_FREE_DROPLETS,
) -> AmbientProfile:
    """Estimate a pooled ambient ADT profile from unfiltered droplets.

    Under the default ``method="scar"``, droplets with at least 2 total counts are
    selected on every feature of ``raw_counts`` (RNA and ADT) using 3 iterations of
    scAR's multinomial cutoff ``log(0.995) * n_features``. Under ``method="umi_window"``,
    non-cell droplets with total counts in ``umi_bounds`` are used directly.

    Parameters
    ----------
    raw_counts
        Unfiltered droplets x features count matrix (dense or scipy sparse).
    raw_barcodes
        Barcodes of the rows of ``raw_counts``.
    cell_barcodes
        Barcodes called as cells; never used as cell-free droplets.
    feature_names
        Names of the columns of ``raw_counts``.
    adt_features
        The ADT features to profile; ``None`` uses every column.
    method
        Droplet selection strategy: ``"scar"`` (default) or ``"umi_window"``.
    umi_bounds
        ``(low, high)`` inclusive total-UMI bounds for ``method="umi_window"``
        (also acts as an optional pre-filter when provided with ``method="scar"``).
    min_empty_droplets
        Minimum required number of selected empty droplets.
    max_adt_umi
        Drop empty droplets with more ADT counts than this. ``None`` keeps them, with a warning when some are
        extreme.

    Returns
    -------
    :class:`~hdprovi.AmbientProfile`
        Pooled ambient composition and log statistics of the cell-free droplets, over ``adt_features``.
    """
    prob = 0.995
    min_raw_counts = 2
    iterations = 3
    if method not in {"scar", "umi_window"}:
        raise AmbientProfileError(f"method must be 'scar' or 'umi_window'; got {method!r}.")
    raw_barcodes_arr = np.asarray(raw_barcodes).astype(str)
    if raw_barcodes_arr.ndim != 1 or len(set(raw_barcodes_arr)) != raw_barcodes_arr.size:
        raise AmbientProfileError("raw_barcodes must be 1D and unique.")
    feature_list = [str(n) for n in feature_names]
    if not feature_list or len(set(feature_list)) != len(feature_list):
        raise AmbientProfileError("feature_names must be non-empty and unique.")
    adt_list = feature_list if adt_features is None else [str(n) for n in adt_features]
    if not adt_list or len(set(adt_list)) != len(adt_list):
        raise AmbientProfileError("adt_features must be non-empty and unique.")
    missing = sorted(set(adt_list) - set(feature_list))
    if missing:
        raise FeatureMismatchError(f"adt_features not in feature_names: {missing}.")
    if sp.issparse(raw_counts):
        raw_csr = sp.csr_matrix(raw_counts)
    else:
        raw_arr = np.asarray(raw_counts)
        if np.issubdtype(raw_arr.dtype, np.bool_) or not (
            np.issubdtype(raw_arr.dtype, np.integer) or np.issubdtype(raw_arr.dtype, np.floating)
        ):
            raise AmbientProfileError("raw_counts must be finite non-negative integer counts.")
        if raw_arr.dtype == np.float16:
            raw_arr = raw_arr.astype(np.float64, copy=False)
        raw_csr = sp.csr_matrix(raw_arr)
    if raw_csr.shape != (raw_barcodes_arr.size, len(feature_list)):
        raise AmbientProfileError(
            f"raw_counts has shape {raw_csr.shape}; expected ({raw_barcodes_arr.size}, {len(feature_list)})."
        )
    if np.issubdtype(raw_csr.dtype, np.bool_) or not (
        np.issubdtype(raw_csr.dtype, np.integer) or np.issubdtype(raw_csr.dtype, np.floating)
    ):
        raise AmbientProfileError("raw_counts must be finite non-negative integer counts.")
    # Validate entries before canonicalizing duplicates so negative/fractional duplicates cannot cancel out.
    data = raw_csr.data
    if np.issubdtype(data.dtype, np.integer):
        if data.size and int(data.min()) < 0:
            raise AmbientProfileError("raw_counts must be finite non-negative integer counts.")
    elif data.size:
        chunk_sz = 262_144
        for start in range(0, data.size, chunk_sz):
            chunk = np.asarray(data[start : start + chunk_sz], dtype=np.float64)
            if (
                not np.all(np.isfinite(chunk))
                or chunk.min() < 0.0
                or not np.allclose(chunk, np.rint(chunk), rtol=0.0, atol=1e-8)
            ):
                raise AmbientProfileError("raw_counts must be finite non-negative integer counts.")
    if not raw_csr.has_canonical_format:
        raw_csr = raw_csr.astype(np.float64, copy=True) if raw_csr.dtype == np.float16 else raw_csr.copy()
        raw_csr.sum_duplicates()
        if raw_csr.data.size and not np.all(np.isfinite(raw_csr.data)):
            raise AmbientProfileError("raw_counts must be finite non-negative integer counts.")
    if (
        isinstance(min_empty_droplets, (bool, np.bool_))
        or not isinstance(min_empty_droplets, (int, np.integer))
        or int(min_empty_droplets) < 2
    ):
        raise AmbientProfileError(f"min_empty_droplets must be an integer >= 2; got {min_empty_droplets!r}.")
    min_empty_droplets = int(min_empty_droplets)
    if max_adt_umi is not None and (
        isinstance(max_adt_umi, (bool, np.bool_))
        or not isinstance(max_adt_umi, (int, float, np.integer, np.floating))
        or not np.isfinite(max_adt_umi)
        or max_adt_umi <= 0
    ):
        raise AmbientProfileError(f"max_adt_umi must be finite and > 0 when provided; got {max_adt_umi!r}.")

    cell_barcodes_arr = np.asarray(cell_barcodes).astype(str)
    if cell_barcodes_arr.ndim != 1 or cell_barcodes_arr.size == 0:
        raise AmbientProfileError("cell_barcodes is empty; pass the barcodes called as cells.")
    is_cell = np.isin(raw_barcodes_arr, cell_barcodes_arr)
    n_absent = len(set(cell_barcodes_arr) - set(raw_barcodes_arr))
    if n_absent:
        raise AmbientProfileError(
            f"{n_absent} of {len(set(cell_barcodes_arr))} cell_barcodes are not in raw_barcodes; "
            "pass only the cells that are rows of raw_counts."
        )

    totals_all = np.asarray(raw_csr.sum(axis=1, dtype=np.float64)).ravel()
    if umi_bounds is not None:
        if isinstance(umi_bounds, (str, bytes)) or len(umi_bounds) != 2:
            raise AmbientProfileError(f"umi_bounds must be a (low, high) pair; got {umi_bounds!r}.")
        low, high = umi_bounds
        if (
            isinstance(low, (bool, np.bool_))
            or isinstance(high, (bool, np.bool_))
            or not isinstance(low, (int, float, np.integer, np.floating))
            or not isinstance(high, (int, float, np.integer, np.floating))
            or not (np.isfinite(low) and np.isfinite(high))
            or float(low) < 0.0
            or float(high) < float(low)
        ):
            raise AmbientProfileError(f"Invalid umi_bounds={umi_bounds!r}; require finite 0 <= low <= high.")
        low_f, high_f = float(low), float(high)
        if method == "scar":
            keep = (totals_all >= min_raw_counts) & (totals_all >= low_f) & (totals_all <= high_f)
        else:
            keep = (totals_all >= low_f) & (totals_all <= high_f)
    else:
        if method == "umi_window":
            warnings.warn(
                "method='umi_window' called without umi_bounds; retaining all non-cell droplets with "
                "total UMI >= 1. Pass umi_bounds=(low, high) explicitly to bound the empty-droplet window.",
                UserWarning,
                stacklevel=2,
            )
            keep = totals_all >= 1.0
        else:
            keep = totals_all >= min_raw_counts

    candidates = raw_csr[keep & ~is_cell].tocsr().astype(np.float64, copy=False)
    if candidates.shape[0] < min_empty_droplets:
        if method == "umi_window":
            crit = f"umi_bounds={umi_bounds}" if umi_bounds is not None else "total UMI >= 1"
        else:
            crit = (
                f"min_raw_counts={min_raw_counts} and umi_bounds={umi_bounds}"
                if umi_bounds is not None
                else f"min_raw_counts={min_raw_counts}"
            )
        raise AmbientProfileError(
            f"Only {candidates.shape[0]} non-cell droplets pass {crit}; at least {min_empty_droplets} are needed."
        )

    cols = [feature_list.index(n) for n in adt_list]
    if method == "scar":
        from scipy.special import gammaln

        # Initialize strictly from non-cell candidate droplets (never cell barcodes).
        pooled = np.asarray(candidates.sum(axis=0, dtype=np.float64)).ravel()
        pooled_total = float(pooled.sum())
        if pooled_total <= 0.0:
            raise AmbientProfileError("No positive counts found across retained droplets for scAR ambient estimation.")
        active_cols = pooled > 0.0
        n_active = int(active_cols.sum())
        eps_smooth = 1e-3 / float(n_active)
        profile_all = np.zeros_like(pooled)
        profile_all[active_cols] = (pooled[active_cols] + eps_smooth) / (pooled_total + 1e-3)
        # When non-ADT transcriptome features carry counts, honor scAR's whole-transcriptome
        # feature count; if only ADT features are active (e.g. ADT-only padded with all-zero
        # columns), count only active columns so zero-column padding cannot defeat the cutoff.
        non_adt_mask = np.ones(raw_csr.shape[1], dtype=bool)
        non_adt_mask[cols] = False
        n_cutoff_features = raw_csr.shape[1] if bool((active_cols & non_adt_mask).any()) else n_active
        threshold = np.log(prob) * n_cutoff_features
        totals = np.asarray(candidates.sum(axis=1, dtype=np.float64)).ravel()
        gammaln_mat = sp.csr_matrix(
            (gammaln(candidates.data + 1.0), candidates.indices, candidates.indptr),
            shape=candidates.shape,
        )
        log_coef = gammaln(totals + 1.0) - np.asarray(gammaln_mat.sum(axis=1, dtype=np.float64)).ravel()
        selected = np.ones(candidates.shape[0], dtype=bool)
        for _ in range(iterations):
            log_p_vec = np.zeros_like(profile_all)
            log_p_vec[active_cols] = np.log(np.clip(profile_all[active_cols], 1e-300, None))
            log_prob = log_coef + candidates @ log_p_vec
            selected = log_prob >= threshold
            if selected.sum() < min_empty_droplets:
                raise AmbientProfileError(
                    f"Only {int(selected.sum())} cell-free droplets pass scAR's multinomial cutoff over "
                    f"{n_cutoff_features} features; at least {min_empty_droplets} are needed. "
                    "scAR's cutoff assumes droplets scored over the whole transcriptome; pass "
                    "method='umi_window' (with umi_bounds=...) when scoring an ADT-only matrix."
                )
            summed = np.asarray(candidates[selected].sum(axis=0, dtype=np.float64)).ravel()
            summed_total = float(summed.sum())
            if summed_total <= 0.0:
                raise AmbientProfileError("Selected cell-free droplets carry zero total counts.")
            profile_all = np.zeros_like(summed)
            profile_all[active_cols] = (summed[active_cols] + eps_smooth) / (summed_total + 1e-3)
        method_label = "scar_iterative_pooled"
    else:
        selected = np.ones(candidates.shape[0], dtype=bool)
        method_label = "umi_window_pooled"

    cell_free = candidates[selected][:, cols]
    adt_droplet_totals = np.asarray(cell_free.sum(axis=1)).ravel()
    if max_adt_umi is not None:
        keep_adt = adt_droplet_totals <= float(max_adt_umi)
        if int(keep_adt.sum()) < min_empty_droplets:
            raise AmbientProfileError(
                f"Only {int(keep_adt.sum())} cell-free droplets remain after max_adt_umi={max_adt_umi}; "
                f"at least {min_empty_droplets} are needed."
            )
        cell_free = cell_free[keep_adt]
        adt_droplet_totals = adt_droplet_totals[keep_adt]
    adt_sum = np.asarray(cell_free.sum(axis=0)).ravel()
    if adt_sum.sum() <= 0:
        raise AmbientProfileError("Cell-free droplets carry no ADT counts.")
    n_selected = int(cell_free.shape[0])
    mean_adt_umi = float(adt_droplet_totals.mean())
    median_adt_umi = float(np.median(adt_droplet_totals))
    p99_adt_umi = float(np.percentile(adt_droplet_totals, 99))
    max_adt_umi_obs = float(adt_droplet_totals.max())
    selected_fraction = float(n_selected / max(int(candidates.shape[0]), 1))
    if max_adt_umi is None and max_adt_umi_obs > max(500.0, 20.0 * max(median_adt_umi, 1.0)):
        warnings.warn(
            f"Selected cell-free droplets include high-UMI ADT outliers (max={max_adt_umi_obs:.0f} vs "
            f"median={median_adt_umi:.1f} ADT UMI across {n_selected} droplets), which may indicate antibody "
            "aggregates or cell fragments. Pass max_adt_umi=... or umi_bounds=... to filter upper-tail droplets.",
            UserWarning,
            stacklevel=2,
        )
    profile = adt_sum / adt_sum.sum()
    absent = [n for n, total in zip(adt_list, adt_sum, strict=True) if total == 0]
    if absent:
        warnings.warn(
            f"No ADT counts in any cell-free droplet for {absent}; their ambient statistics are not estimable.",
            UserWarning,
            stacklevel=2,
        )
    l1_mean, l1_sd = _log_stats(cell_free, 1.0)
    dsb_mean, dsb_sd = _log_stats(cell_free, DSB_PSEUDOCOUNT)
    stats = (profile, l1_mean, l1_sd, dsb_mean, dsb_sd)
    if not all(np.all(np.isfinite(x)) for x in stats):
        raise AmbientProfileError("Ambient statistics are not finite.")
    return AmbientProfile(
        feature_names=list(adt_list),
        profile=profile,
        log1p_mean=l1_mean,
        log1p_sd=l1_sd,
        dsb_log_mean=dsb_mean,
        dsb_log_sd=dsb_sd,
        n_cell_free=n_selected,
        settings={
            "method": method_label,
            "prob": prob,
            "min_raw_counts": min_raw_counts,
            "iterations": iterations,
            "umi_bounds": list(umi_bounds) if umi_bounds is not None else None,
            "max_adt_umi": float(max_adt_umi) if max_adt_umi is not None else None,
            "n_selection_features": int(raw_csr.shape[1]),
            "n_candidates": int(candidates.shape[0]),
            "qc": {
                "mean_adt_umi": mean_adt_umi,
                "median_adt_umi": median_adt_umi,
                "p99_adt_umi": p99_adt_umi,
                "max_adt_umi": max_adt_umi_obs,
                "selected_fraction": selected_fraction,
            },
        },
        droplet_counts=adt_sum,
        index=None,
        index_key=None,
        n_empty_droplets={"pooled": n_selected},
    )


def _pool_lane_log_stats(
    means: np.ndarray,
    sds: np.ndarray,
    counts: np.ndarray,
    *,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Combine per-lane sample means and SDs via exact droplet-count pooling or mixture weights."""
    if weights is not None:
        w = np.asarray(weights, dtype=np.float64).reshape(-1)
        w_sum = float(w.sum())
        w_norm = (w / w_sum)[:, None] if w_sum > 0.0 else np.full((means.shape[0], 1), 1.0 / means.shape[0])
        pooled_mean = (w_norm * means).sum(axis=0)
        within_var = (w_norm * (sds**2)).sum(axis=0)
        between_var = (w_norm * ((means - pooled_mean[None, :]) ** 2)).sum(axis=0)
        pooled_sd = np.sqrt(np.maximum(within_var + between_var, 0.0))
        return pooled_mean, pooled_sd
    total_n = float(counts.sum())
    w_cnt = counts[:, None]
    pooled_mean = (w_cnt * means).sum(axis=0) / total_n
    within_ss = (np.maximum(w_cnt - 1.0, 0.0) * (sds**2)).sum(axis=0)
    between_ss = (w_cnt * ((means - pooled_mean[None, :]) ** 2)).sum(axis=0)
    pooled_sd = np.sqrt(np.maximum((within_ss + between_ss) / max(total_n - 1.0, 1.0), 0.0))
    return pooled_mean, pooled_sd


def compute_lane_rna_profiles(
    adata: Any,
    index_key: str,
    *,
    layer: str | None = None,
    rna_modality: str = "rna",
) -> pd.DataFrame:
    """Compute per-lane ``log1p`` mean RNA profiles from an ``AnnData`` or ``MuData``.

    Scverse-native helper for :func:`estimate_adt_ambient_per_sample` with
    ``missing_lane_fallback="rna_weighted"``.

    Parameters
    ----------
    adata
        ``AnnData`` or ``MuData`` holding RNA counts and lane metadata ``index_key``.
    index_key
        Column in ``adata.obs`` (or the RNA modality's ``.obs`` for ``MuData``)
        identifying capture lanes or samples.
    layer
        Optional layer holding raw RNA counts; ``None`` uses ``.X``.
    rna_modality
        Modality name in ``mdata.mod`` when ``adata`` is a ``MuData``.

    Returns
    -------
    :class:`pandas.DataFrame`
        ``(n_lanes, n_genes)`` DataFrame of ``log1p`` mean RNA expression indexed by lane ID.
    """
    if hasattr(adata, "mod"):
        if rna_modality not in adata.mod:
            raise KeyError(f"Modality {rna_modality!r} is absent from mdata.mod ({list(adata.mod)}).")
        rna_ad = adata.mod[rna_modality]
        if index_key in adata.obs.columns:
            lane_series = adata.obs[index_key].reindex(rna_ad.obs_names)
        elif index_key in rna_ad.obs.columns:
            lane_series = rna_ad.obs[index_key]
        else:
            raise KeyError(f"index_key={index_key!r} is absent from mdata.obs and mdata[{rna_modality!r}].obs.")
    else:
        rna_ad = adata
        if index_key not in rna_ad.obs.columns:
            raise KeyError(f"index_key={index_key!r} is absent from adata.obs.")
        lane_series = rna_ad.obs[index_key]

    if lane_series.isna().any():
        raise ValueError(f"index_key={index_key!r} contains missing values.")
    if int(rna_ad.n_obs) == 0:
        return pd.DataFrame(
            np.empty((0, int(rna_ad.n_vars)), dtype=np.float64),
            index=pd.Index([], name=index_key, dtype=str),
            columns=list(rna_ad.var_names),
        )

    mat = rna_ad.X if layer is None else rna_ad.layers[layer]
    is_sp = sp.issparse(mat)
    if is_sp:
        mat_csr = mat.tocsr()
        if mat_csr.data.size and (not np.all(np.isfinite(mat_csr.data)) or float(mat_csr.data.min()) < 0.0):
            raise ValueError("RNA count matrix must contain finite non-negative values.")
    else:
        mat_arr = np.asarray(mat, dtype=np.float64)
        if mat_arr.size and (not np.all(np.isfinite(mat_arr)) or float(mat_arr.min()) < 0.0):
            raise ValueError("RNA count matrix must contain finite non-negative values.")

    keys = [_coerce_row_key(v) for v in lane_series.to_numpy()]
    uniq_keys = list(dict.fromkeys(keys))
    key_arr = np.asarray(keys, dtype=object)
    rows: list[np.ndarray] = []
    for lk in uniq_keys:
        idx = np.flatnonzero(key_arr == lk)
        if is_sp:
            mean_vec = np.asarray(mat_csr[idx].mean(axis=0), dtype=np.float64).ravel()
        else:
            mean_vec = mat_arr[idx].mean(axis=0).ravel()
        tot = float(mean_vec.sum())
        if tot > 1e-12:
            mean_vec = mean_vec * (1e4 / tot)
        rows.append(np.log1p(mean_vec))
    return pd.DataFrame(np.vstack(rows), index=pd.Index(uniq_keys, name=index_key), columns=list(rna_ad.var_names))


def _rna_weighted_fallback_profile(
    mk: str,
    avail_keys: list[str],
    avail_profiles: np.ndarray,
    avail_droplet_counts: np.ndarray,
    avail_ns: np.ndarray,
    pooled_profile: np.ndarray,
    pooled_droplet_counts: np.ndarray,
    pooled_n_empty: int,
    rna_map: dict[str, np.ndarray],
    temperature: float,
) -> tuple[np.ndarray, np.ndarray, int, np.ndarray | None]:
    """Interpolate a missing lane's soup profile via softmax cosine RNA similarity (0.9 weighted + 0.1 pooled)."""
    v_m = rna_map[mk]
    n_m = float(np.linalg.norm(v_m))
    v_a = np.stack([rna_map[k] for k in avail_keys], axis=0)
    n_a = np.linalg.norm(v_a, axis=1)
    if n_m <= 1e-12 or np.all(n_a <= 1e-12):
        return pooled_profile.copy(), pooled_droplet_counts.copy(), int(pooled_n_empty), None
    sims = (v_a @ v_m) / np.maximum(n_a * n_m, 1e-12)
    logits = (sims - float(np.max(sims))) / float(temperature)
    w = np.exp(logits)
    w = w / np.maximum(w.sum(), 1e-12)
    w_prof = w @ avail_profiles
    w_prof = w_prof / np.maximum(w_prof.sum(), 1e-12)
    blended = 0.9 * w_prof + 0.1 * pooled_profile
    blended = blended / np.maximum(blended.sum(), 1e-12)
    # Preserve per-droplet mean UMI scale (avoid mixing 1-lane average with L-lane sum).
    avail_umi = avail_droplet_counts.sum(axis=1) / np.maximum(avail_ns, 1.0)
    pooled_umi = float(pooled_droplet_counts.sum()) / max(float(pooled_n_empty), 1.0)
    mean_umi = 0.9 * float(w @ avail_umi) + 0.1 * pooled_umi
    eff_n = max(int(round(0.9 * float(w @ avail_ns) + 0.1 * (float(pooled_n_empty) / max(len(avail_keys), 1)))), 1)
    blended_cnt = float(eff_n) * mean_umi * blended
    pool_w = avail_ns / max(float(avail_ns.sum()), 1.0)
    w_blend = 0.9 * w + 0.1 * pool_w
    return blended, blended_cnt, eff_n, w_blend


def estimate_adt_ambient_per_sample(
    lanes: Mapping[Any, LaneAmbientInput | Mapping[str, Any] | None],
    *,
    adt_features: Sequence[str] | None = None,
    index_key: str = "sample",
    method: Literal["scar", "umi_window"] = "scar",
    umi_bounds: tuple[int, int] | None = None,
    max_adt_umi: int | float | None = None,
    shrinkage: Literal["none", "empirical_bayes"] = "none",
    min_empty_droplets: int = MIN_CELL_FREE_DROPLETS,
    missing_lane_fallback: Literal["error", "pooled", "rna_weighted"] = "error",
    lane_rna_profiles: Mapping[Any, np.ndarray] | pd.DataFrame | None = None,
) -> AmbientProfile:
    """Estimate a sample- or lane-indexed ambient ADT profile across multiple capture lanes.

    Parameters
    ----------
    lanes
        Mapping from sample or capture-lane ID to :class:`~hdprovi.LaneAmbientInput` (or dict with
        ``raw_counts``/``raw_X``, ``raw_barcodes``, ``cell_barcodes``, ``feature_names``,
        and optional ``adt_features``). Entries may be ``None`` (or have ``raw_counts=None``)
        when raw droplet files are missing for a lane, handled according to
        ``missing_lane_fallback``.
    adt_features
        Ordered ADT feature names shared across all lanes. If ``None``, inferred from the
        first available lane's ``adt_features`` or ``feature_names``.
    index_key
        Name of the metadata axis indexing the returned profile (e.g. ``"sample"`` or ``"lane"``).
    method, umi_bounds, min_empty_droplets
        Passed through to :func:`estimate_adt_ambient` for each lane.
    shrinkage
        ``"none"`` (default) keeps raw per-lane compositions; ``"empirical_bayes"``
        shrinks each lane's composition toward the pooled cohort composition with
        Dirichlet prior strength ``50.0``.
    max_adt_umi
        Passed to :func:`estimate_adt_ambient` for each lane.
    missing_lane_fallback
        How to handle lanes with missing raw droplet inputs (``None`` entry or
        ``raw_counts=None``). ``"error"`` (default, fail-closed) raises
        :class:`~hdprovi.AmbientProfileError`; ``"pooled"`` fills missing lanes with
        the pooled empty-droplet profile across available lanes; ``"rna_weighted"``
        weights available lanes by softmax cosine similarity of ``lane_rna_profiles``
        (temperature ``0.01``, blended ``0.9 * weighted + 0.1 * pooled``) and emits a
        :class:`UserWarning`.
    lane_rna_profiles
        Per-lane RNA summary vectors (from :func:`compute_lane_rna_profiles`) required
        when ``missing_lane_fallback="rna_weighted"``.

    Returns
    -------
    :class:`~hdprovi.AmbientProfile`
        Multi-row indexed ambient profile with ``index_key=index_key``.
    """
    prob = 0.995
    min_raw_counts = 2
    iterations = 3
    eb_prior_strength = 50.0
    rna_weight_temperature = 0.01
    if not lanes:
        raise AmbientProfileError("lanes must contain at least one sample or capture lane.")
    if shrinkage not in {"none", "empirical_bayes"}:
        raise AmbientProfileError(f"shrinkage must be 'none' or 'empirical_bayes'; got {shrinkage!r}.")
    if missing_lane_fallback not in {"error", "pooled", "rna_weighted"}:
        raise AmbientProfileError(
            f"missing_lane_fallback must be 'error', 'pooled', or 'rna_weighted'; got {missing_lane_fallback!r}."
        )

    lane_keys: list[str] = []
    seen_keys: set[str] = set()
    missing_keys: list[str] = []
    per_lane: dict[str, AmbientProfile] = {}
    explicit_adt = adt_features is not None
    canonical_adt: list[str] | None = None if adt_features is None else [str(n) for n in adt_features]

    for raw_key, spec in lanes.items():
        key = _coerce_row_key(raw_key)
        if key in seen_keys:
            raise AmbientProfileError(f"Lane/sample keys collide as strings: {key!r}.")
        seen_keys.add(key)
        lane_keys.append(key)

        if spec is None:
            missing_keys.append(key)
            continue
        if isinstance(spec, LaneAmbientInput):
            if spec.raw_counts is None:
                missing_keys.append(key)
                continue
            raw_counts = spec.raw_counts
            raw_barcodes = spec.raw_barcodes
            cell_barcodes = spec.cell_barcodes
            feature_names = spec.feature_names
            spec_adt = spec.adt_features
        elif isinstance(spec, Mapping):
            raw_counts = spec["raw_counts"] if "raw_counts" in spec else spec.get("raw_X")
            if raw_counts is None:
                missing_keys.append(key)
                continue
            raw_barcodes = spec["raw_barcodes"]
            cell_barcodes = spec["cell_barcodes"]
            feature_names = spec["feature_names"]
            spec_adt = spec.get("adt_features")
        else:
            raise TypeError(
                f"Each entry in lanes must be a LaneAmbientInput or mapping; got {type(spec).__name__} for {key!r}."
            )

        if spec_adt is not None:
            lane_adt: list[str] | None = [str(n) for n in spec_adt]
            if canonical_adt is not None and (
                len(set(lane_adt)) != len(lane_adt) or sorted(lane_adt) != sorted(canonical_adt)
            ):
                raise FeatureMismatchError(
                    f"Lane {key!r} declared adt_features do not match canonical ADT features: "
                    f"missing {sorted(set(canonical_adt) - set(lane_adt))}, "
                    f"extra {sorted(set(lane_adt) - set(canonical_adt))}."
                )
        else:
            lane_adt = canonical_adt if explicit_adt else None

        prof = estimate_adt_ambient(
            raw_counts=raw_counts,
            raw_barcodes=raw_barcodes,
            cell_barcodes=cell_barcodes,
            feature_names=feature_names,
            adt_features=lane_adt,
            method=method,
            umi_bounds=umi_bounds,
            max_adt_umi=max_adt_umi,
            min_empty_droplets=min_empty_droplets,
        )
        if canonical_adt is None:
            canonical_adt = list(prof.feature_names)
        else:
            prof = prof.align_to_features(canonical_adt)
        per_lane[key] = prof

    if missing_keys:
        if missing_lane_fallback == "error":
            raise AmbientProfileError(
                f"Missing raw droplet inputs for {index_key} {missing_keys}; provide raw droplet counts "
                "for every lane or pass missing_lane_fallback='pooled' or 'rna_weighted' explicitly."
            )
        if not per_lane:
            raise AmbientProfileError(
                f"Cannot apply missing_lane_fallback={missing_lane_fallback!r} for {index_key} {missing_keys}: "
                "no available lanes have raw droplet counts."
            )
        if missing_lane_fallback == "rna_weighted":
            if lane_rna_profiles is None:
                raise AmbientProfileError(
                    "missing_lane_fallback='rna_weighted' requires lane_rna_profiles covering "
                    "available and missing lanes (use compute_lane_rna_profiles())."
                )

    if canonical_adt is None or not per_lane:
        raise AmbientProfileError("No available lanes with raw droplet counts to estimate ambient ADT profiles.")
    avail_keys = [k for k in lane_keys if k in per_lane]
    avail_parts = [per_lane[k] for k in avail_keys]
    avail_droplet_counts = np.stack([np.asarray(p.droplet_counts, dtype=np.float64) for p in avail_parts], axis=0)
    pooled_droplet_counts = avail_droplet_counts.sum(axis=0)
    pooled_profile = pooled_droplet_counts / pooled_droplet_counts.sum()
    pooled_n_empty = sum(p.n_cell_free for p in avail_parts)

    # Apply EB shrinkage to available lanes BEFORE interpolating missing lanes so RNA-weighted
    # fallback borrows shrunk neighbor estimates consistently.
    avail_prof_mat = np.stack([p.profile for p in avail_parts], axis=0)
    if shrinkage == "empirical_bayes":
        alpha = float(eb_prior_strength)
        avail_totals = avail_droplet_counts.sum(axis=1, keepdims=True)
        avail_prof_mat = (avail_droplet_counts + alpha * pooled_profile[None, :]) / (avail_totals + alpha)
        avail_prof_mat = avail_prof_mat / avail_prof_mat.sum(axis=1, keepdims=True)
        for i_k, k in enumerate(avail_keys):
            p = per_lane[k]
            per_lane[k] = AmbientProfile(
                feature_names=p.feature_names,
                profile=avail_prof_mat[i_k],
                log1p_mean=p.log1p_mean,
                log1p_sd=p.log1p_sd,
                dsb_log_mean=p.dsb_log_mean,
                dsb_log_sd=p.dsb_log_sd,
                n_cell_free=p.n_cell_free,
                droplet_counts=p.droplet_counts,
            )

    if missing_keys:
        avail_ns = np.asarray([p.n_cell_free for p in avail_parts], dtype=np.float64)
        avail_l1_means = np.stack([p.log1p_mean for p in avail_parts], axis=0)
        avail_l1_sds = np.stack([p.log1p_sd for p in avail_parts], axis=0)
        avail_dsb_means = np.stack([p.dsb_log_mean for p in avail_parts], axis=0)
        avail_dsb_sds = np.stack([p.dsb_log_sd for p in avail_parts], axis=0)
        pooled_l1_mean, pooled_l1_sd = _pool_lane_log_stats(avail_l1_means, avail_l1_sds, avail_ns)
        pooled_dsb_mean, pooled_dsb_sd = _pool_lane_log_stats(avail_dsb_means, avail_dsb_sds, avail_ns)
        if missing_lane_fallback == "rna_weighted":
            rna_map: dict[str, np.ndarray] = {}
            if isinstance(lane_rna_profiles, pd.DataFrame):
                arr_all = lane_rna_profiles.to_numpy(dtype=np.float64)
                for row_i, raw_k in enumerate(lane_rna_profiles.index):
                    ck = _coerce_row_key(raw_k)
                    if ck in rna_map:
                        raise AmbientProfileError(f"lane_rna_profiles has duplicate {index_key} key {ck!r}.")
                    rna_map[ck] = arr_all[row_i].ravel()
            else:
                for raw_k, v in lane_rna_profiles.items():  # type: ignore[union-attr]
                    ck = _coerce_row_key(raw_k)
                    if ck in rna_map:
                        raise AmbientProfileError(f"lane_rna_profiles has duplicate {index_key} key {ck!r}.")
                    rna_map[ck] = np.asarray(v, dtype=np.float64).ravel()
            needed = set(avail_keys) | set(missing_keys)
            absent_rna = sorted(needed - set(rna_map.keys()))
            if absent_rna:
                raise AmbientProfileError(
                    f"lane_rna_profiles is missing {index_key} entries required for 'rna_weighted': {absent_rna}."
                )
            ref_dim = len(rna_map[avail_keys[0]])
            for rk in sorted(needed):
                vec = rna_map[rk]
                if vec.ndim != 1 or len(vec) != ref_dim:
                    raise AmbientProfileError(
                        f"lane_rna_profiles vector for {rk!r} has length {len(vec)}; expected {ref_dim}."
                    )
                if not np.all(np.isfinite(vec)):
                    raise AmbientProfileError(f"lane_rna_profiles vector for {rk!r} contains non-finite values.")
            for mk in missing_keys:
                w_prof, w_cnt, w_n, w_blend = _rna_weighted_fallback_profile(
                    mk,
                    avail_keys,
                    avail_prof_mat,
                    avail_droplet_counts,
                    avail_ns,
                    pooled_profile,
                    pooled_droplet_counts,
                    pooled_n_empty,
                    rna_map,
                    float(rna_weight_temperature),
                )
                if w_blend is not None:
                    w_l1_mean, w_l1_sd = _pool_lane_log_stats(avail_l1_means, avail_l1_sds, avail_ns, weights=w_blend)
                    w_dsb_mean, w_dsb_sd = _pool_lane_log_stats(
                        avail_dsb_means, avail_dsb_sds, avail_ns, weights=w_blend
                    )
                else:
                    w_l1_mean, w_l1_sd = pooled_l1_mean, pooled_l1_sd
                    w_dsb_mean, w_dsb_sd = pooled_dsb_mean, pooled_dsb_sd
                per_lane[mk] = AmbientProfile(
                    feature_names=canonical_adt,
                    profile=w_prof,
                    log1p_mean=w_l1_mean,
                    log1p_sd=w_l1_sd,
                    dsb_log_mean=w_dsb_mean,
                    dsb_log_sd=w_dsb_sd,
                    n_cell_free=w_n,
                    droplet_counts=w_cnt,
                )
            warnings.warn(
                f"Missing raw droplet inputs for {index_key} {missing_keys}; falling back to RNA-weighted "
                "empty-droplet interpolation across available lanes (missing_lane_fallback='rna_weighted').",
                UserWarning,
                stacklevel=2,
            )
        else:
            fallback_prof = AmbientProfile(
                feature_names=canonical_adt,
                profile=pooled_profile,
                log1p_mean=pooled_l1_mean,
                log1p_sd=pooled_l1_sd,
                dsb_log_mean=pooled_dsb_mean,
                dsb_log_sd=pooled_dsb_sd,
                n_cell_free=pooled_n_empty,
                droplet_counts=pooled_droplet_counts,
            )
            for mk in missing_keys:
                per_lane[mk] = fallback_prof
            warnings.warn(
                f"Missing raw droplet inputs for {index_key} {missing_keys}; falling back to the pooled "
                "empty-droplet profile across available lanes (missing_lane_fallback='pooled').",
                UserWarning,
                stacklevel=2,
            )

    parts = [per_lane[k] for k in lane_keys]
    profiles = np.stack([p.profile for p in parts], axis=0)
    droplet_counts = np.stack([np.asarray(p.droplet_counts, dtype=np.float64) for p in parts], axis=0)

    return AmbientProfile(
        feature_names=canonical_adt,
        profile=profiles,
        log1p_mean=np.stack([p.log1p_mean for p in parts], axis=0),
        log1p_sd=np.stack([p.log1p_sd for p in parts], axis=0),
        dsb_log_mean=np.stack([p.dsb_log_mean for p in parts], axis=0),
        dsb_log_sd=np.stack([p.dsb_log_sd for p in parts], axis=0),
        n_cell_free=pooled_n_empty,
        settings={
            "method": f"{method}_per_{index_key}",
            "prob": prob,
            "min_raw_counts": min_raw_counts,
            "iterations": iterations,
            "umi_bounds": list(umi_bounds) if umi_bounds is not None else None,
            "shrinkage": shrinkage,
            "eb_prior_strength": float(eb_prior_strength) if shrinkage == "empirical_bayes" else None,
            "missing_lane_fallback": missing_lane_fallback,
            "fallback_lanes": list(missing_keys),
        },
        droplet_counts=droplet_counts,
        index=tuple(lane_keys),
        index_key=index_key,
        n_empty_droplets={k: per_lane[k].n_cell_free for k in lane_keys},
    )


__all__ = [
    "DSB_PSEUDOCOUNT",
    "MIN_CELL_FREE_DROPLETS",
    "AmbientProfile",
    "LaneAmbientInput",
    "compute_lane_rna_profiles",
    "estimate_adt_ambient",
    "estimate_adt_ambient_per_sample",
    "feature_digest",
]
