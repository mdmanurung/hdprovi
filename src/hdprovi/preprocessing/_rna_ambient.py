"""Whole-transcriptome ambient RNA estimation and projection for HDProVI.

Estimates the ambient RNA soup composition and per-cell burden prior from cell-free
droplets on the full transcriptome (all ~30k+ genes) and projects both onto any
model gene subset (such as 4k HVGs or ~15k–22k expressed genes) while preserving
the exact whole-transcriptome soup scale.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD

from hdprovi._exceptions import AmbientProfileError, FeatureMismatchError
from hdprovi.preprocessing._ambient import MIN_CELL_FREE_DROPLETS, LaneAmbientInput, _coerce_row_key, _to_builtin
from hdprovi.preprocessing._digest import feature_digest

MIN_AMBIENT_SHARE = 5e-4  # ignore genes too rare in empty droplets to divide reliably
MIN_MAX_CLUSTER_MEAN = 0.5  # gene must be genuinely expressed in at least one cluster
OFF_TARGET_FRAC = 0.05  # lowest cluster mean must be <= 5% of peak cluster mean
MIN_CLUSTER_SIZE = 50  # preferred minimum cells per cluster for stable means
FALLBACK_CLUSTER_SIZE = 25  # fallback if fewer than two clusters reach MIN_CLUSTER_SIZE
MAX_CELL_FRAC = 0.25  # cap estimated ambient burden at 25% of median cell UMI total
DEFAULT_RNA_MIN_EMPTY_COUNTS = 10
DEFAULT_RNA_BURDEN_QUANTILE = 0.15


def _log1p_cp10k(x: np.ndarray | sp.spmatrix) -> np.ndarray | sp.csr_matrix:
    """Scale each cell to 10,000 counts and apply log1p without mutating input."""
    if sp.issparse(x):
        csr = x.tocsr().astype(np.float32, copy=True)
        totals = np.asarray(csr.sum(axis=1)).ravel()
        scale = np.where(totals > 0, 1e4 / np.maximum(totals, 1.0), 0.0).astype(np.float32)
        csr.data *= np.repeat(scale, np.diff(csr.indptr))
        np.log1p(csr.data, out=csr.data)
        return csr
    arr = np.asarray(x, dtype=np.float32)
    totals = arr.sum(axis=1, keepdims=True)
    scale = np.where(totals > 0, 1e4 / np.maximum(totals, 1.0), 0.0).astype(np.float32)
    return np.log1p(arr * scale)


@dataclass(frozen=True)
class RnaAmbientProfile:
    """Immutable pooled or multi-lane/sample ambient RNA calibration with provenance.

    Estimating on the whole transcriptome (~30k+ genes) captures 100% of the ambient
    soup mass; calling :meth:`project_to_genes` (or passing this object directly to
    :class:`~hdprovi.HDProVI` or :meth:`~hdprovi.HDProVI.fit_whole_transcriptome_decoder`)
    projects both the composition ``profile`` and expected burden ``exp(log_ambient_total)``
    cleanly onto any target gene subset.

    Parameters
    ----------
    gene_names
        Ordered unique gene names corresponding to the columns of ``profile``.
    profile
        Ambient RNA composition, shape ``(G,)`` for a pooled profile or ``(K, G)``
        for an indexed multi-row profile. Each row is non-negative and sums to one.
    log_ambient_total
        Natural log of the estimated per-cell ambient RNA UMI burden on ``gene_names``,
        shape ``(1,)`` (pooled) or ``(K,)`` (indexed).
    empty_median
        Median total RNA UMI count across selected empty droplets on ``gene_names``,
        shape ``(1,)`` (pooled) or ``(K,)`` (indexed).
    n_empty_droplets
        Per-row count of empty droplets used to estimate ``profile``.
    mass_in_genes
        Fraction of whole-transcriptome ambient soup mass captured by ``gene_names``,
        shape ``(1,)`` or ``(K,)``. Equals ``1.0`` when unprojected.
    gene_ids
        Optional unique stable gene identifiers (e.g., Ensembl IDs) aligned 1:1 with
        ``gene_names`` to support cross-annotation gene matching.
    index
        Ordered row identifiers (batch, lane, or sample IDs) when indexed; ``None``
        for a pooled profile.
    index_key
        Metadata axis indexing rows (e.g., ``"batch"``, ``"lane"``, ``"sample"``),
        or ``None`` for a pooled profile.
    settings
        Estimation settings and diagnostic summaries for provenance.
    """

    gene_names: list[str]
    profile: np.ndarray
    log_ambient_total: np.ndarray
    empty_median: np.ndarray
    n_empty_droplets: dict[str, int]
    mass_in_genes: np.ndarray | None = None
    gene_ids: list[str] | None = None
    index: tuple[str, ...] | None = None
    index_key: str | None = None
    settings: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        names = [str(g) for g in self.gene_names]
        if not names or len(set(names)) != len(names):
            raise AmbientProfileError("RnaAmbientProfile gene_names must be non-empty and unique.")
        object.__setattr__(self, "gene_names", names)

        if self.gene_ids is not None:
            ids = [str(g) for g in self.gene_ids]
            if len(ids) != len(names) or len(set(ids)) != len(ids):
                raise AmbientProfileError("RnaAmbientProfile gene_ids must be unique and match gene_names in length.")
            object.__setattr__(self, "gene_ids", ids)

        prof = np.asarray(self.profile, dtype=np.float64)
        if prof.ndim not in (1, 2) or prof.shape[-1] != len(names):
            raise AmbientProfileError(
                f"RnaAmbientProfile.profile has shape {prof.shape}; expected ({len(names)},) or (K, {len(names)})."
            )
        if not np.all(np.isfinite(prof)) or prof.min() < 0.0:
            raise AmbientProfileError("RnaAmbientProfile.profile must be finite and non-negative.")
        row_sums = prof.sum(axis=-1, keepdims=True)
        if np.any(row_sums <= 0.0):
            raise AmbientProfileError("RnaAmbientProfile.profile requires a positive sum for every row.")
        prof = prof / row_sums
        object.__setattr__(self, "profile", prof)

        n_rows = 1 if prof.ndim == 1 else prof.shape[0]
        log_tot = np.asarray(self.log_ambient_total, dtype=np.float64).reshape(-1)
        if log_tot.shape != (n_rows,) or not np.all(np.isfinite(log_tot)):
            raise AmbientProfileError(
                f"RnaAmbientProfile.log_ambient_total must be finite with shape ({n_rows},); got {log_tot.shape}."
            )
        object.__setattr__(self, "log_ambient_total", log_tot)

        emp_med = np.asarray(self.empty_median, dtype=np.float64).reshape(-1)
        if emp_med.shape != (n_rows,) or not np.all(np.isfinite(emp_med)) or np.any(emp_med < 0.0):
            raise AmbientProfileError(
                f"RnaAmbientProfile.empty_median must be finite and >= 0 with shape ({n_rows},); got {emp_med.shape}."
            )
        object.__setattr__(self, "empty_median", emp_med)

        if self.mass_in_genes is None:
            mass = np.ones(n_rows, dtype=np.float64)
        else:
            mass = np.asarray(self.mass_in_genes, dtype=np.float64).reshape(-1)
            if (
                mass.shape != (n_rows,)
                or not np.all(np.isfinite(mass))
                or np.any(mass <= 0.0)
                or np.any(mass > 1.0 + 1e-6)
            ):
                raise AmbientProfileError(
                    f"RnaAmbientProfile.mass_in_genes must lie in (0, 1] with shape ({n_rows},); got {mass.shape}."
                )
            mass = np.clip(mass, 1e-12, 1.0)
        object.__setattr__(self, "mass_in_genes", mass)

        if self.index is not None:
            idx = tuple(_coerce_row_key(k) for k in self.index)
            if len(set(idx)) != len(idx) or len(idx) != n_rows:
                raise AmbientProfileError(f"RnaAmbientProfile.index must hold {n_rows} unique labels; got {len(idx)}.")
            object.__setattr__(self, "index", idx)
        elif prof.ndim == 2:
            object.__setattr__(self, "index", tuple(str(i) for i in range(n_rows)))

        object.__setattr__(
            self,
            "n_empty_droplets",
            {_coerce_row_key(k): int(v) for k, v in self.n_empty_droplets.items()},
        )
        object.__setattr__(self, "settings", dict(self.settings))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RnaAmbientProfile):
            return NotImplemented
        return (
            self.gene_names == other.gene_names
            and self.gene_ids == other.gene_ids
            and self.index == other.index
            and self.index_key == other.index_key
            and self.n_empty_droplets == other.n_empty_droplets
            and self.settings == other.settings
            and self.profile.shape == other.profile.shape
            and np.allclose(self.profile, other.profile, rtol=1e-12, atol=1e-12)
            and np.allclose(self.log_ambient_total, other.log_ambient_total, rtol=1e-12, atol=1e-12)
            and np.allclose(self.empty_median, other.empty_median, rtol=1e-12, atol=1e-12)
            and np.allclose(self.mass_in_genes, other.mass_in_genes, rtol=1e-12, atol=1e-12)
        )

    @property
    def digest(self) -> str:
        """SHA-256 digest of ``gene_names`` in exact order."""
        return feature_digest(self.gene_names)

    @property
    def feature_digest(self) -> str:
        """SHA-256 digest of ``gene_names`` in exact order."""
        return feature_digest(self.gene_names)

    @property
    def is_pooled(self) -> bool:
        """Whether this profile represents a single pooled RNA ambient composition."""
        return self.index_key is None and self.profile.ndim == 1

    @property
    def rates(self) -> pd.DataFrame:
        """Ambient RNA composition as a ``DataFrame`` indexed by group (or ``'pooled'``)."""
        if self.profile.ndim == 1:
            row_index = list(self.index) if self.index is not None else ["pooled"]
            data = self.profile[None, :]
        else:
            row_index = list(self.index) if self.index is not None else [str(i) for i in range(self.profile.shape[0])]
            data = self.profile
        return pd.DataFrame(data.copy(), index=row_index, columns=list(self.gene_names))

    def project_to_genes(
        self,
        gene_names: Sequence[Any],
        *,
        gene_ids: Sequence[Any] | None = None,
    ) -> RnaAmbientProfile:
        """Project this RNA ambient profile onto a target gene subset or order.

        Renormalizes the composition across ``gene_names`` and scales the expected
        per-cell ambient burden ``exp(log_ambient_total)`` by the fraction of soup
        mass retained in the subset (clamped below at the projected empty-droplet
        median floor). Matches by ``gene_ids`` when both ``self.gene_ids`` and
        ``gene_ids`` are supplied; otherwise matches by ``gene_names``.

        Parameters
        ----------
        gene_names
            Ordered target gene names (must be unique and present in this profile).
        gene_ids
            Optional ordered stable gene identifiers (e.g., Ensembl IDs) aligned with
            ``gene_names``.

        Returns
        -------
        :class:`~hdprovi.RnaAmbientProfile`
            Projected RNA ambient profile aligned to ``gene_names``.
        """
        target_names = [str(g) for g in gene_names]
        if not target_names or len(set(target_names)) != len(target_names):
            raise FeatureMismatchError("Target gene_names must be non-empty and unique.")

        use_ids = gene_ids is not None and self.gene_ids is not None
        if not use_ids and target_names == self.gene_names:
            return self
        if use_ids and [str(g) for g in gene_ids] == self.gene_ids and target_names == self.gene_names:
            return self
        if use_ids:
            target_ids = [str(g) for g in gene_ids]
            if len(target_ids) != len(target_names) or len(set(target_ids)) != len(target_ids):
                raise FeatureMismatchError("Target gene_ids must be unique and match gene_names in length.")
            pos = pd.Index(self.gene_ids).get_indexer(target_ids)
            missing = [target_ids[i] for i, p in enumerate(pos) if p < 0]
            if missing:
                preview = missing[:10]
                raise FeatureMismatchError(
                    f"RnaAmbientProfile is missing {len(missing)} target gene_ids (first {len(preview)}: {preview})."
                )
            out_ids: list[str] | None = target_ids
        else:
            pos = pd.Index(self.gene_names).get_indexer(target_names)
            missing = [target_names[i] for i, p in enumerate(pos) if p < 0]
            if missing:
                preview = missing[:10]
                raise FeatureMismatchError(
                    f"RnaAmbientProfile is missing {len(missing)} target genes (first {len(preview)}: {preview})."
                )
            out_ids = None if self.gene_ids is None else [self.gene_ids[int(p)] for p in pos]

        prof_2d = np.atleast_2d(self.profile)
        sub_raw = prof_2d[:, pos]
        mass_sub = sub_raw.sum(axis=1)
        if np.any(mass_sub <= 0.0):
            raise AmbientProfileError("Projected gene subset carries zero ambient RNA mass in at least one row.")
        sub_prof = sub_raw / mass_sub[:, None]
        # Exact identity when projecting onto a permutation of all stored genes
        if len(pos) == len(self.gene_names):
            mass_sub = np.ones_like(mass_sub)
        c_orig = np.exp(self.log_ambient_total)
        emp_sub = np.maximum(self.empty_median * mass_sub, 1e-6)
        c_sub = np.maximum(c_orig * mass_sub, emp_sub)
        new_mass = np.clip(self.mass_in_genes * mass_sub, 1e-12, 1.0)
        return RnaAmbientProfile(
            gene_names=target_names,
            profile=sub_prof[0] if self.profile.ndim == 1 else sub_prof,
            log_ambient_total=np.log(np.maximum(c_sub, 1e-6)),
            empty_median=emp_sub,
            n_empty_droplets=dict(self.n_empty_droplets),
            mass_in_genes=new_mass,
            gene_ids=out_ids,
            index=self.index,
            index_key=self.index_key,
            settings={**self.settings, "projected_n_genes": len(target_names)},
        )

    def align_to_groups(
        self,
        group_names: Sequence[Any],
        *,
        group_map: Mapping[Any, Any] | None = None,
        allow_pooled_broadcast: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Align profile rows and ``log_ambient_total`` to ordered group names.

        Parameters
        ----------
        group_names
            Ordered target group identifiers (batches or samples).
        group_map
            Optional mapping from each entry in ``group_names`` to a row key in ``self.index``.
        allow_pooled_broadcast
            When ``True``, broadcasts a pooled profile across multiple groups.

        Returns
        -------
        tuple[numpy.ndarray, numpy.ndarray]
            ``(profile_rows, log_ambient_total_rows)`` with shapes ``(K, G)`` and ``(K,)``.
        """
        ordered = [_coerce_row_key(g) for g in group_names]
        if not ordered:
            raise AmbientProfileError("group_names must not be empty.")
        if self.is_pooled:
            if len(ordered) > 1 and not allow_pooled_broadcast:
                raise AmbientProfileError(
                    "Refusing to silently broadcast a single pooled RnaAmbientProfile across "
                    f"{len(ordered)} groups. Estimate per-lane/batch profiles via "
                    "estimate_rna_ambient_per_sample(), or pass allow_pooled_broadcast=True explicitly."
                )
            return (
                np.repeat(self.profile[None, :], len(ordered), axis=0),
                np.repeat(self.log_ambient_total, len(ordered)),
            )

        prof_2d = np.atleast_2d(self.profile)
        idx_map = {_coerce_row_key(k): i for i, k in enumerate(self.index or ())}
        if group_map is not None:
            gmap = {_coerce_row_key(k): _coerce_row_key(v) for k, v in group_map.items()}
            missing_src = [g for g in ordered if g not in gmap]
            if missing_src:
                raise AmbientProfileError(f"group_map is missing entries for {missing_src}.")
            targets = [gmap[g] for g in ordered]
        else:
            targets = ordered
        missing_rows = sorted({t for t in targets if t not in idx_map})
        if missing_rows:
            raise AmbientProfileError(
                f"RnaAmbientProfile is missing {self.index_key or 'group'} rows {missing_rows}; "
                f"available: {sorted(idx_map)}."
            )
        row_idx = [idx_map[t] for t in targets]
        return prof_2d[row_idx].copy(), self.log_ambient_total[row_idx].copy()

    def to_dict(self) -> dict[str, Any]:
        """Serialize this profile to a JSON-compatible dictionary."""
        payload = {
            "version": "1.0",
            "gene_names": list(self.gene_names),
            "gene_feature_digest": self.feature_digest,
            "gene_ids": None if self.gene_ids is None else list(self.gene_ids),
            "profile": self.profile.tolist(),
            "log_ambient_total": self.log_ambient_total.tolist(),
            "empty_median": self.empty_median.tolist(),
            "mass_in_genes": self.mass_in_genes.tolist(),
            "n_empty_droplets": dict(self.n_empty_droplets),
            "index": None if self.index is None else list(self.index),
            "index_key": self.index_key,
            "settings": dict(self.settings),
        }
        return _to_builtin(payload)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RnaAmbientProfile:
        """Reconstruct an :class:`~hdprovi.RnaAmbientProfile` from :meth:`to_dict` output.

        Parameters
        ----------
        data
            Serialized dictionary produced by :meth:`to_dict`.
        """
        gene_names = [str(g) for g in data["gene_names"]]
        stored_digest = data.get("gene_feature_digest")
        if stored_digest is not None and stored_digest != feature_digest(gene_names):
            raise FeatureMismatchError(
                "Stored RnaAmbientProfile gene_feature_digest does not match gene_names; file may be corrupted."
            )
        index_val = data.get("index")
        mass_val = data.get("mass_in_genes")
        gene_ids_val = data.get("gene_ids")
        return cls(
            gene_names=gene_names,
            profile=np.asarray(data["profile"], dtype=np.float64),
            log_ambient_total=np.asarray(data["log_ambient_total"], dtype=np.float64),
            empty_median=np.asarray(data["empty_median"], dtype=np.float64),
            n_empty_droplets={str(k): int(v) for k, v in data["n_empty_droplets"].items()},
            mass_in_genes=None if mass_val is None else np.asarray(mass_val, dtype=np.float64),
            gene_ids=None if gene_ids_val is None else [str(g) for g in gene_ids_val],
            index=None if index_val is None else tuple(str(k) for k in index_val),
            index_key=data.get("index_key"),
            settings=dict(data.get("settings", {})),
        )


def estimate_rna_ambient_level(
    x: np.ndarray | sp.spmatrix,
    a_batch: np.ndarray,
    empty_median: float,
    *,
    n_clusters: int = 12,
    quantile: float = DEFAULT_RNA_BURDEN_QUANTILE,
    seed: int = 42,
) -> dict[str, float | int]:
    """Estimate per-cell ambient RNA UMI burden from the unsupervised min-cluster lower envelope.

    Clusters cells on ``log1p(CP10k)`` via truncated SVD + ``MiniBatchKMeans``, selects
    marker-like genes whose lowest cluster mean is at most 5% of their peak cluster mean
    and whose empty-droplet share is at least ``5e-4``, and evaluates the lower quantile
    of ``min_cluster_mean / a_batch`` (clamped between ``empty_median`` and 25% of median
    cell total UMI).

    Parameters
    ----------
    x
        Cell-by-gene raw RNA count matrix (dense or scipy sparse).
    a_batch
        Non-negative 1D ambient RNA composition aligned to the columns of ``x``.
    empty_median
        Median total UMI count of empty droplets over the same genes as ``x`` (lower floor).
    n_clusters
        Target number of unsupervised cell clusters for the lower-envelope scan.
    quantile
        Lower quantile in ``(0, 1)`` of ``min_cluster_mean / a_batch`` returned as
        ``c_selected`` (default ``0.15``).
    seed
        Random seed for ``TruncatedSVD`` and ``MiniBatchKMeans``.

    Returns
    -------
    dict[str, float | int]
        Dictionary containing ``c_q10``, ``c_q15``, ``c_q20``, ``c_q25``, ``c_q50``,
        ``c_cell`` (q10 floor-clamped), ``c_cell_q15``, ``c_cell_q20``, ``c_selected``,
        ``median_cell_total``, ``empty_median``, and ``n_genes`` (number of qualifying
        marker genes used).
    """
    a = np.asarray(a_batch, dtype=np.float64)
    if a.ndim != 1 or a.shape[0] != x.shape[1]:
        raise AmbientProfileError(f"a_batch shape {a.shape} does not match x columns {x.shape[1]}.")
    if not np.all(np.isfinite(a)) or a.min() < 0.0:
        raise AmbientProfileError("a_batch must be finite and non-negative.")
    a_sum = float(a.sum())
    if a_sum <= 0.0:
        raise AmbientProfileError("a_batch must have positive sum.")
    a = a / a_sum

    if isinstance(quantile, bool) or not np.isfinite(quantile) or not (0.0 < float(quantile) < 1.0):
        raise AmbientProfileError(f"quantile must lie in (0, 1); got {quantile!r}.")
    if isinstance(n_clusters, bool) or int(n_clusters) < 2:
        raise AmbientProfileError(f"n_clusters must be an integer >= 2; got {n_clusters!r}.")
    empty_med = float(empty_median)
    if not np.isfinite(empty_med) or empty_med < 0.0:
        raise AmbientProfileError(f"empty_median must be finite and >= 0; got {empty_median!r}.")

    n_cells, n_genes = x.shape
    cell_totals = np.asarray(x.sum(axis=1)).ravel().astype(np.float64)
    median_cell_total = float(np.median(cell_totals)) if n_cells else 0.0

    def _fallback() -> dict[str, float | int]:
        return {
            "c_q10": float("nan"),
            "c_q15": float("nan"),
            "c_q20": float("nan"),
            "c_q25": float("nan"),
            "c_q50": float("nan"),
            "c_cell": empty_med,
            "c_cell_q15": empty_med,
            "c_cell_q20": empty_med,
            "c_selected": empty_med,
            "median_cell_total": median_cell_total,
            "empty_median": empty_med,
            "n_genes": 0,
        }

    if n_cells < 2 * FALLBACK_CLUSTER_SIZE or n_genes < 2:
        return _fallback()

    k_use = min(int(n_clusters), max(2, n_cells // MIN_CLUSTER_SIZE))
    n_pcs = min(20, n_cells - 1, n_genes - 1)
    x_norm = _log1p_cp10k(x)
    pcs = TruncatedSVD(n_components=n_pcs, random_state=int(seed)).fit_transform(x_norm)
    labels = MiniBatchKMeans(n_clusters=k_use, random_state=int(seed), n_init=3).fit_predict(pcs)

    sizes = np.array([(labels == k).sum() for k in range(k_use)])
    valid_k = np.flatnonzero(sizes >= MIN_CLUSTER_SIZE)
    if valid_k.size < 2:
        valid_k = np.flatnonzero(sizes >= FALLBACK_CLUSTER_SIZE)
    if valid_k.size < 2 and k_use > 2:
        labels = MiniBatchKMeans(n_clusters=2, random_state=int(seed), n_init=3).fit_predict(pcs)
        sizes = np.array([(labels == k).sum() for k in range(2)])
        valid_k = np.flatnonzero(sizes >= FALLBACK_CLUSTER_SIZE)
    if valid_k.size < 2:
        return _fallback()

    x_csr = x.tocsr() if sp.issparse(x) else np.asarray(x, dtype=np.float64)
    cluster_means = np.stack([np.asarray(x_csr[labels == k].mean(axis=0)).ravel() for k in valid_k])
    mx = cluster_means.max(axis=0)
    mn = cluster_means.min(axis=0)
    qual_genes = np.flatnonzero((a >= MIN_AMBIENT_SHARE) & (mx >= MIN_MAX_CLUSTER_MEAN) & (mn <= OFF_TARGET_FRAC * mx))
    if qual_genes.size == 0:
        warnings.warn(
            "estimate_rna_ambient_level found 0 qualifying lineage-marker genes for the min-cluster "
            f"lower envelope; falling back to empty_median={empty_med:.2f} as the ambient RNA burden prior.",
            UserWarning,
            stacklevel=2,
        )
        return _fallback()

    ratios = mn[qual_genes] / a[qual_genes]
    c_q10 = float(np.quantile(ratios, 0.10))
    c_q15 = float(np.quantile(ratios, 0.15))
    c_q20 = float(np.quantile(ratios, 0.20))
    c_q25 = float(np.quantile(ratios, 0.25))
    c_q50 = float(np.quantile(ratios, 0.50))
    c_qsel = float(np.quantile(ratios, float(quantile)))
    cap = max(MAX_CELL_FRAC * median_cell_total, empty_med)
    return {
        "c_q10": c_q10,
        "c_q15": c_q15,
        "c_q20": c_q20,
        "c_q25": c_q25,
        "c_q50": c_q50,
        "c_cell": float(np.clip(max(c_q10, empty_med), empty_med, cap)),
        "c_cell_q15": float(np.clip(max(c_q15, empty_med), empty_med, cap)),
        "c_cell_q20": float(np.clip(max(c_q20, empty_med), empty_med, cap)),
        "c_selected": float(np.clip(max(c_qsel, empty_med), empty_med, cap)),
        "median_cell_total": median_cell_total,
        "empty_median": empty_med,
        "n_genes": int(ratios.size),
    }


def estimate_rna_ambient(
    raw_counts: Any,
    raw_barcodes: Sequence[str] | np.ndarray,
    cell_barcodes: Sequence[str] | np.ndarray,
    gene_names: Sequence[str],
    *,
    gene_ids: Sequence[str] | None = None,
    model_genes: Sequence[str] | None = None,
    model_gene_ids: Sequence[str] | None = None,
    min_empty_counts: int = DEFAULT_RNA_MIN_EMPTY_COUNTS,
    max_empty_counts: int | None = None,
    min_empty_droplets: int = MIN_CELL_FREE_DROPLETS,
) -> RnaAmbientProfile:
    """Estimate a whole-transcriptome ambient RNA profile from unfiltered droplets.

    Filters droplets with fewer than ``min_empty_counts`` UMIs *before* any column
    indexing (avoiding slow column slicing on raw 10x matrices with millions of empty
    barcodes), computes the whole-transcriptome ambient composition and q15 burden
    prior across all genes, and optionally projects both onto ``model_genes``.

    Parameters
    ----------
    raw_counts
        Unfiltered droplets x genes raw RNA count matrix (dense or scipy sparse).
    raw_barcodes
        Unique barcode identifiers matching the rows of ``raw_counts``.
    cell_barcodes
        Barcodes called as cells; excluded from empty droplets and used for the
        unsupervised min-cluster burden anchor.
    gene_names
        Unique ordered gene names matching the columns of ``raw_counts``.
    gene_ids
        Optional unique stable gene identifiers (e.g., Ensembl IDs) aligned 1:1
        with ``gene_names``.
    model_genes
        Optional subset of gene names to project the estimated whole-transcriptome
        profile onto. ``None`` returns the full whole-transcriptome profile (which
        can later be passed directly to :class:`~hdprovi.HDProVI` and
        :meth:`~hdprovi.HDProVI.fit_whole_transcriptome_decoder`).
    model_gene_ids
        Optional stable gene identifiers aligned with ``model_genes``; matched
        against ``gene_ids`` when both are provided.
    min_empty_counts
        Minimum total RNA UMI count for a non-cell droplet to be retained as empty
        (default ``10``).
    max_empty_counts
        Upper total RNA UMI bound for empty droplets. ``None`` defaults to
        ``max(int(median_cell_umi / 10), min_empty_counts)``.
    min_empty_droplets
        Minimum number of empty droplets required (default ``50``).

    Returns
    -------
    :class:`~hdprovi.RnaAmbientProfile`
        Pooled whole-transcriptome (or projected) ambient RNA profile and burden prior.
    """
    quantile = DEFAULT_RNA_BURDEN_QUANTILE
    n_clusters = 12
    seed = 42
    raw_bc = np.asarray(raw_barcodes).astype(str)
    if raw_bc.ndim != 1 or len(set(raw_bc)) != raw_bc.size:
        raise AmbientProfileError("raw_barcodes must be 1D and unique.")
    g_names = [str(g) for g in gene_names]
    if not g_names or len(set(g_names)) != len(g_names):
        raise AmbientProfileError("gene_names must be non-empty and unique.")
    g_ids: list[str] | None = None
    if gene_ids is not None:
        g_ids = [str(g) for g in gene_ids]
        if len(g_ids) != len(g_names) or len(set(g_ids)) != len(g_ids):
            raise AmbientProfileError("gene_ids must be unique and match gene_names in length.")

    if isinstance(min_empty_counts, bool) or int(min_empty_counts) < 1:
        raise AmbientProfileError(f"min_empty_counts must be an integer >= 1; got {min_empty_counts!r}.")
    if max_empty_counts is not None and (
        isinstance(max_empty_counts, bool) or int(max_empty_counts) < int(min_empty_counts)
    ):
        raise AmbientProfileError(
            f"max_empty_counts must be >= min_empty_counts ({min_empty_counts}); got {max_empty_counts!r}."
        )
    if isinstance(min_empty_droplets, bool) or int(min_empty_droplets) < 2:
        raise AmbientProfileError(f"min_empty_droplets must be >= 2; got {min_empty_droplets!r}.")

    cell_bc = np.asarray(cell_barcodes).astype(str)
    if cell_bc.size == 0:
        raise AmbientProfileError("cell_barcodes is empty; pass the barcodes called as cells.")
    cell_set = set(cell_bc)
    n_absent = len(cell_set - set(raw_bc))
    if n_absent:
        raise AmbientProfileError(
            f"{n_absent} of {len(cell_set)} cell_barcodes are not in raw_barcodes; "
            "pass only barcodes present in raw_counts."
        )

    # Row-filter BEFORE float64 conversion & validation to avoid ~1.5 GB spikes on large raw 10x matrices.
    if sp.issparse(raw_counts):
        raw_csr = raw_counts.tocsr(copy=False)
        if raw_csr.shape != (raw_bc.size, len(g_names)):
            raise AmbientProfileError(
                f"raw_counts has shape {raw_csr.shape}; expected ({raw_bc.size}, {len(g_names)})."
            )
        if np.issubdtype(raw_csr.dtype, np.bool_):
            raise AmbientProfileError("raw_counts must be finite, non-negative integer counts.")
        # Validate values in bounded chunks (<= 2 MB peak) before row-summing so invalid low-count rows cannot slip by.
        raw_data = raw_csr.data
        if np.issubdtype(raw_data.dtype, np.integer):
            if raw_data.size and int(raw_data.min()) < 0:
                raise AmbientProfileError("raw_counts must be finite, non-negative integer counts.")
        elif raw_data.size:
            chunk_sz = 262_144
            for start in range(0, raw_data.size, chunk_sz):
                chunk = np.asarray(raw_data[start : start + chunk_sz], dtype=np.float64)
                if (
                    not np.all(np.isfinite(chunk))
                    or chunk.min() < 0.0
                    or not np.allclose(chunk, np.rint(chunk), rtol=0.0, atol=1e-8)
                ):
                    raise AmbientProfileError("raw_counts must be finite, non-negative integer counts.")
        tot_all = np.asarray(raw_csr.sum(axis=1)).ravel()
        is_cell_all = np.isin(raw_bc, cell_bc)
        keep_rows = is_cell_all | (tot_all >= int(min_empty_counts))
        kept_counts = raw_csr[keep_rows].tocsr().astype(np.float64, copy=False)
    else:
        raw_arr = np.asarray(raw_counts)
        if raw_arr.shape != (raw_bc.size, len(g_names)):
            raise AmbientProfileError(
                f"raw_counts has shape {raw_arr.shape}; expected ({raw_bc.size}, {len(g_names)})."
            )
        if np.issubdtype(raw_arr.dtype, np.bool_):
            raise AmbientProfileError("raw_counts must be finite, non-negative integer counts.")
        if np.issubdtype(raw_arr.dtype, np.integer):
            if raw_arr.size and int(raw_arr.min()) < 0:
                raise AmbientProfileError("raw_counts must be finite, non-negative integer counts.")
        elif raw_arr.size:
            flat = raw_arr.reshape(-1)
            chunk_sz = 262_144
            for start in range(0, flat.size, chunk_sz):
                chunk = np.asarray(flat[start : start + chunk_sz], dtype=np.float64)
                if (
                    not np.all(np.isfinite(chunk))
                    or chunk.min() < 0.0
                    or not np.allclose(chunk, np.rint(chunk), rtol=0.0, atol=1e-8)
                ):
                    raise AmbientProfileError("raw_counts must be finite, non-negative integer counts.")
        tot_all = np.asarray(raw_arr.sum(axis=1)).ravel()
        is_cell_all = np.isin(raw_bc, cell_bc)
        keep_rows = is_cell_all | (tot_all >= int(min_empty_counts))
        kept_counts = sp.csr_matrix(np.asarray(raw_arr[keep_rows], dtype=np.float64))

    tot_kept = np.asarray(tot_all[keep_rows], dtype=np.float64)
    is_cell_kept = is_cell_all[keep_rows]

    cell_totals = tot_kept[is_cell_kept]
    med_cell = float(np.median(cell_totals)) if cell_totals.size else 0.0
    high = int(max_empty_counts) if max_empty_counts is not None else max(int(med_cell / 10.0), int(min_empty_counts))
    empty_mask = (~is_cell_kept) & (tot_kept >= int(min_empty_counts)) & (tot_kept <= high)
    n_empty = int(empty_mask.sum())
    if n_empty < int(min_empty_droplets):
        raise AmbientProfileError(
            f"Only {n_empty} empty droplets found in [{min_empty_counts}, {high}] UMIs; "
            f"at least {min_empty_droplets} are required. Adjust min_empty_counts/max_empty_counts."
        )

    empty_x = kept_counts[empty_mask].tocsr()
    cell_x = kept_counts[is_cell_kept].tocsr()
    empty_sums = np.asarray(empty_x.sum(axis=0)).ravel().astype(np.float64)
    if empty_sums.sum() <= 0.0:
        raise AmbientProfileError("Selected empty droplets carry zero total RNA counts.")
    a_full = (empty_sums + 1e-8) / (empty_sums.sum() + 1e-8 * empty_sums.size)
    empty_med_full = float(np.median(np.asarray(empty_x.sum(axis=1)).ravel()))

    level_est = estimate_rna_ambient_level(
        cell_x,
        a_full,
        empty_med_full,
        n_clusters=n_clusters,
        quantile=quantile,
        seed=seed,
    )
    c_wt_full = max(float(level_est["c_selected"]), 1e-6)
    base_settings: dict[str, Any] = {
        "method": "whole_transcriptome_min_cluster",
        "min_empty_counts": int(min_empty_counts),
        "max_empty_counts": int(high),
        "quantile": float(quantile),
        "n_clusters": int(n_clusters),
        "seed": int(seed),
        "n_genes_wt": len(g_names),
        "n_qualifying_genes": int(level_est["n_genes"]),
        "c_wt_full": float(c_wt_full),
        "empty_median_full": float(empty_med_full),
        "median_cell_total": float(level_est["median_cell_total"]),
    }

    if model_genes is None:
        return RnaAmbientProfile(
            gene_names=g_names,
            profile=a_full,
            log_ambient_total=np.array([np.log(c_wt_full)], dtype=np.float64),
            empty_median=np.array([empty_med_full], dtype=np.float64),
            n_empty_droplets={"pooled": n_empty},
            mass_in_genes=np.array([1.0], dtype=np.float64),
            gene_ids=g_ids,
            index=None,
            index_key=None,
            settings=base_settings,
        )

    target_names = [str(g) for g in model_genes]
    if not target_names or len(set(target_names)) != len(target_names):
        raise FeatureMismatchError("model_genes must be non-empty and unique.")
    if model_gene_ids is not None and g_ids is not None:
        target_ids = [str(g) for g in model_gene_ids]
        if len(target_ids) != len(target_names) or len(set(target_ids)) != len(target_ids):
            raise FeatureMismatchError("model_gene_ids must be unique and match model_genes in length.")
        pos = pd.Index(g_ids).get_indexer(target_ids)
        missing = [target_ids[i] for i, p in enumerate(pos) if p < 0]
        if missing:
            raise FeatureMismatchError(
                f"{len(missing)} model_gene_ids are absent from raw gene_ids (first 10: {missing[:10]})."
            )
        out_ids: list[str] | None = target_ids
    else:
        pos = pd.Index(g_names).get_indexer(target_names)
        missing = [target_names[i] for i, p in enumerate(pos) if p < 0]
        if missing:
            raise FeatureMismatchError(
                f"{len(missing)} model_genes are absent from raw gene_names (first 10: {missing[:10]})."
            )
        out_ids = None if g_ids is None else [g_ids[int(p)] for p in pos]

    mass_in_model = float(a_full[pos].sum())
    if mass_in_model <= 0.0:
        raise AmbientProfileError("model_genes carry zero ambient RNA mass in empty droplets.")
    a_model = a_full[pos] / mass_in_model
    empty_med_model = float(np.median(np.asarray(empty_x[:, pos].sum(axis=1)).ravel()))
    c_model = max(c_wt_full * mass_in_model, max(empty_med_model, 1e-6))
    return RnaAmbientProfile(
        gene_names=target_names,
        profile=a_model,
        log_ambient_total=np.array([np.log(c_model)], dtype=np.float64),
        empty_median=np.array([empty_med_model], dtype=np.float64),
        n_empty_droplets={"pooled": n_empty},
        mass_in_genes=np.array([min(mass_in_model, 1.0)], dtype=np.float64),
        gene_ids=out_ids,
        index=None,
        index_key=None,
        settings={**base_settings, "projected_n_genes": len(target_names)},
    )


def estimate_rna_ambient_per_sample(
    lanes: Mapping[Any, LaneAmbientInput | RnaAmbientProfile | Mapping[str, Any] | None],
    *,
    index_key: str = "batch",
    model_genes: Sequence[str] | None = None,
    model_gene_ids: Sequence[str] | None = None,
    min_empty_counts: int = DEFAULT_RNA_MIN_EMPTY_COUNTS,
    max_empty_counts: int | None = None,
    min_empty_droplets: int = MIN_CELL_FREE_DROPLETS,
    missing_lane_fallback: Literal["error", "pooled"] = "error",
) -> RnaAmbientProfile:
    """Estimate a batch-, lane-, or sample-indexed ambient RNA profile across capture lanes.

    Supports lanes with slightly different annotation releases by intersecting shared
    ``gene_ids`` (when provided across all lanes) or shared ``gene_names``, while
    keeping exact whole-transcriptome soup mass scaling per lane. When a lane is passed
    as a combined RNA+ADT :class:`~hdprovi.LaneAmbientInput` with ``adt_features`` set,
    those ADT columns are automatically excluded before estimating the RNA soup.

    Parameters
    ----------
    lanes
        Mapping from batch, lane, or sample ID to either an already-estimated
        :class:`~hdprovi.RnaAmbientProfile`, a :class:`~hdprovi.LaneAmbientInput`,
        a dict holding ``raw_counts`` (or ``raw_X``), ``raw_barcodes``,
        ``cell_barcodes``, ``gene_names`` (or ``feature_names``), and optional ``gene_ids``
        / ``adt_features``, or ``None`` when raw droplets are unavailable for a lane
        (handled according to ``missing_lane_fallback``).
    index_key
        Metadata axis indexing rows of the returned profile (default ``"batch"``;
        can also be ``"sample"`` or ``"lane"``).
    model_genes
        Optional subset of gene names to project every lane onto.
    model_gene_ids
        Optional stable gene identifiers aligned with ``model_genes``.
    min_empty_counts, max_empty_counts, min_empty_droplets
        Forwarded to :func:`estimate_rna_ambient` for each lane.
    missing_lane_fallback
        How to handle lanes with missing raw droplet inputs (``None`` entry or
        ``raw_counts=None``). ``"error"`` (default, fail-closed) raises
        :class:`~hdprovi.AmbientProfileError`; ``"pooled"`` fills missing lanes with
        the empty-droplet-weighted pooled profile across available lanes and emits a
        :class:`UserWarning`.

    Returns
    -------
    :class:`~hdprovi.RnaAmbientProfile`
        Multi-row indexed ambient RNA profile with ``index_key=index_key``.
    """
    quantile = DEFAULT_RNA_BURDEN_QUANTILE
    if not lanes:
        raise AmbientProfileError("lanes must contain at least one batch, lane, or sample.")
    if missing_lane_fallback not in {"error", "pooled"}:
        raise AmbientProfileError(f"missing_lane_fallback must be 'error' or 'pooled'; got {missing_lane_fallback!r}.")

    lane_keys: list[str] = []
    seen_keys: set[str] = set()
    missing_keys: list[str] = []
    per_lane: dict[str, RnaAmbientProfile] = {}

    for raw_key, spec in lanes.items():
        key = _coerce_row_key(raw_key)
        if key in seen_keys:
            raise AmbientProfileError(f"Lane keys collide as strings: {key!r}.")
        seen_keys.add(key)
        lane_keys.append(key)

        if spec is None:
            missing_keys.append(key)
            continue

        if isinstance(spec, RnaAmbientProfile):
            if not spec.is_pooled:
                raise AmbientProfileError(f"Lane {key!r} received a multi-row RnaAmbientProfile; pass pooled profiles.")
            per_lane[key] = spec
            continue

        adt_to_exclude: Sequence[str] | None = None
        if isinstance(spec, LaneAmbientInput):
            if spec.raw_counts is None:
                missing_keys.append(key)
                continue
            raw_counts = spec.raw_counts
            raw_barcodes = spec.raw_barcodes
            cell_barcodes = spec.cell_barcodes
            g_names = [str(f) for f in spec.feature_names]
            g_ids = None if spec.gene_ids is None else [str(g) for g in spec.gene_ids]
            adt_to_exclude = spec.adt_features
        elif isinstance(spec, Mapping):
            raw_counts = spec["raw_counts"] if "raw_counts" in spec else spec.get("raw_X")
            if raw_counts is None:
                missing_keys.append(key)
                continue
            raw_barcodes = spec["raw_barcodes"]
            cell_barcodes = spec["cell_barcodes"]
            has_explicit_genes = "gene_names" in spec
            g_names = [str(f) for f in (spec["gene_names"] if has_explicit_genes else spec["feature_names"])]
            raw_g_ids = spec.get("gene_ids")
            g_ids = None if raw_g_ids is None else [str(g) for g in raw_g_ids]
            if not has_explicit_genes:
                adt_to_exclude = spec.get("adt_features")
        else:
            raise TypeError(
                f"Each entry in lanes must be a RnaAmbientProfile, LaneAmbientInput, or mapping; "
                f"got {type(spec).__name__} for {key!r}."
            )

        if adt_to_exclude is not None:
            adt_set = {str(f) for f in adt_to_exclude}
            keep_idx = [i for i, name in enumerate(g_names) if name not in adt_set]
            if not keep_idx:
                raise AmbientProfileError(f"Lane {key!r} has no RNA features remaining after excluding adt_features.")
            if len(keep_idx) < len(g_names):
                if sp.issparse(raw_counts):
                    raw_counts = raw_counts.tocsc()[:, keep_idx].tocsr()
                else:
                    raw_counts = np.asarray(raw_counts)[:, keep_idx]
                g_names = [g_names[i] for i in keep_idx]
                if g_ids is not None:
                    g_ids = [g_ids[i] for i in keep_idx]

        per_lane[key] = estimate_rna_ambient(
            raw_counts=raw_counts,
            raw_barcodes=raw_barcodes,
            cell_barcodes=cell_barcodes,
            gene_names=g_names,
            gene_ids=g_ids,
            model_genes=model_genes,
            model_gene_ids=model_gene_ids,
            min_empty_counts=min_empty_counts,
            max_empty_counts=max_empty_counts,
            min_empty_droplets=min_empty_droplets,
        )

    if missing_keys:
        if missing_lane_fallback == "error":
            raise AmbientProfileError(
                f"Missing raw droplet inputs for {index_key} {missing_keys}; provide raw droplet counts "
                "for every lane or pass missing_lane_fallback='pooled' explicitly."
            )
        if not per_lane:
            raise AmbientProfileError(
                f"Cannot apply missing_lane_fallback='pooled' for {index_key} {missing_keys}: "
                "no available lanes have raw droplet counts."
            )

    # Align available lanes to a common gene axis (by gene_ids when all carry gene_ids, else gene_names).
    avail_keys = [k for k in lane_keys if k in per_lane]
    first = per_lane[avail_keys[0]]
    all_have_ids = all(p.gene_ids is not None for p in per_lane.values())
    if model_genes is not None:
        shared_names = [str(g) for g in model_genes]
        shared_ids = None if model_gene_ids is None else [str(g) for g in model_gene_ids]
        aligned_avail = {k: per_lane[k].project_to_genes(shared_names, gene_ids=shared_ids) for k in avail_keys}
    elif all_have_ids:
        common_ids = set.intersection(*(set(p.gene_ids or ()) for p in per_lane.values()))
        if not common_ids:
            raise FeatureMismatchError("Lanes share no common gene_ids.")
        keep = [i for i, gid in enumerate(first.gene_ids or ()) if gid in common_ids]
        shared_ids = [first.gene_ids[i] for i in keep]  # type: ignore[index]
        shared_names = [first.gene_names[i] for i in keep]
        if len(shared_ids) < len(first.gene_ids or ()):
            warnings.warn(
                f"Intersected {len(shared_ids)} shared gene_ids across {len(avail_keys)} lanes "
                f"(lane {avail_keys[0]!r} had {len(first.gene_ids or ())}).",
                UserWarning,
                stacklevel=2,
            )
        aligned_avail = {k: per_lane[k].project_to_genes(shared_names, gene_ids=shared_ids) for k in avail_keys}
    else:
        common_names = set.intersection(*(set(p.gene_names) for p in per_lane.values()))
        if not common_names:
            raise FeatureMismatchError("Lanes share no common gene_names.")
        shared_names = [g for g in first.gene_names if g in common_names]
        if len(shared_names) < len(first.gene_names):
            warnings.warn(
                f"Intersected {len(shared_names)} shared gene_names across {len(avail_keys)} lanes "
                f"(lane {avail_keys[0]!r} had {len(first.gene_names)}).",
                UserWarning,
                stacklevel=2,
            )
        aligned_avail = {k: per_lane[k].project_to_genes(shared_names) for k in avail_keys}
        first_al = aligned_avail[avail_keys[0]]
        shared_ids = first_al.gene_ids if all(p.gene_ids == first_al.gene_ids for p in aligned_avail.values()) else None

    if missing_keys:
        avail_ns = np.array([int(sum(per_lane[k].n_empty_droplets.values())) for k in avail_keys], dtype=np.float64)
        weights = avail_ns / max(float(avail_ns.sum()), 1.0)
        avail_profs = np.stack(
            [np.asarray(aligned_avail[k].profile, dtype=np.float64).reshape(-1) for k in avail_keys], axis=0
        )
        pooled_prof = weights @ avail_profs
        pooled_prof = pooled_prof / float(pooled_prof.sum())
        pooled_log_tot = float(weights @ np.array([float(aligned_avail[k].log_ambient_total[0]) for k in avail_keys]))
        pooled_emp = float(weights @ np.array([float(aligned_avail[k].empty_median[0]) for k in avail_keys]))
        pooled_mass = float(weights @ np.array([float(aligned_avail[k].mass_in_genes[0]) for k in avail_keys]))
        pooled_n_empty = int(round(float(avail_ns.sum())))
        pooled_lane = RnaAmbientProfile(
            gene_names=shared_names,
            profile=pooled_prof,
            log_ambient_total=np.array([pooled_log_tot], dtype=np.float64),
            empty_median=np.array([pooled_emp], dtype=np.float64),
            n_empty_droplets={"pooled": pooled_n_empty},
            mass_in_genes=np.array([min(pooled_mass, 1.0)], dtype=np.float64),
            gene_ids=shared_ids,
            index=None,
            index_key=None,
            settings={"method": "pooled_fallback"},
        )
        for mk in missing_keys:
            aligned_avail[mk] = pooled_lane
        warnings.warn(
            f"Filled missing ambient RNA profiles for {index_key} {missing_keys} using the pooled "
            f"empty-droplet profile across {len(avail_keys)} available lane(s).",
            UserWarning,
            stacklevel=2,
        )

    aligned = [aligned_avail[k] for k in lane_keys]
    stacked_prof = np.stack([np.asarray(p.profile, dtype=np.float64).reshape(-1) for p in aligned], axis=0)
    stacked_log_tot = np.array([float(p.log_ambient_total[0]) for p in aligned], dtype=np.float64)
    stacked_emp = np.array([float(p.empty_median[0]) for p in aligned], dtype=np.float64)
    stacked_mass = np.array([float(p.mass_in_genes[0]) for p in aligned], dtype=np.float64)
    n_emp_map = {k: (int(sum(per_lane[k].n_empty_droplets.values())) if k in per_lane else 0) for k in lane_keys}

    settings_out: dict[str, Any] = {
        "method": "whole_transcriptome_per_lane",
        "index_key": str(index_key),
        "n_lanes": len(lane_keys),
        "quantile": float(quantile),
        "min_empty_counts": int(min_empty_counts),
    }
    if missing_keys:
        settings_out["missing_lane_fallback"] = missing_lane_fallback
        settings_out["fallback_lanes"] = list(missing_keys)

    return RnaAmbientProfile(
        gene_names=shared_names,
        profile=stacked_prof,
        log_ambient_total=stacked_log_tot,
        empty_median=stacked_emp,
        n_empty_droplets=n_emp_map,
        mass_in_genes=stacked_mass,
        gene_ids=shared_ids,
        index=tuple(lane_keys),
        index_key=str(index_key),
        settings=settings_out,
    )


__all__ = [
    "DEFAULT_RNA_BURDEN_QUANTILE",
    "DEFAULT_RNA_MIN_EMPTY_COUNTS",
    "RnaAmbientProfile",
    "estimate_rna_ambient",
    "estimate_rna_ambient_level",
    "estimate_rna_ambient_per_sample",
]
