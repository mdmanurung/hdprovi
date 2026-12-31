"""Sparsity-preserving single-cell RNA normalization and pooling-deconvolution size factors.

Implements pure-Python, zero-preserving (``O(nnz)``) sparse count normalizations designed
for HDProVI's sparsity-preserving batch-corrected RNA (``get_batch_corrected_counts(mode="ratio")``)
and post-fit whole-transcriptome readouts (``WholeTranscriptomeDecoder.predict()``):

* :func:`compute_scran_size_factors` — Lun, Bach & Marioni (2016) ``scran`` ring-pooling
  deconvolution size factors with pre-clustering, ``max_cluster_size`` splitting, L2-damped
  sparse least squares, and cell-weighted cross-cluster median-of-ratios rescaling.
* :func:`normalize_sparse_counts` — exact zero-preserving ``"scran_logcounts"``,
  ``"pf_log1p_pf"`` (Booeshaghi et al. 2022 / ``scclr``), and ``"log1p_cp10k"``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import lsqr
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD

from hdprovi._contracts import (
    coerce_sparray_to_spmatrix as _coerce_sparray_to_spmatrix,
)

SPARSE_NORMALIZATION_METHODS: tuple[str, ...] = ("scran_logcounts", "pf_log1p_pf", "log1p_cp10k")


def _validate_nonneg_csr(
    counts: sp.spmatrix | np.ndarray,
    *,
    dtype: np.dtype[Any] | type[np.floating[Any]] = np.float32,
    name: str = "counts",
) -> sp.csr_matrix:
    """Validate a 2D finite non-negative matrix and return a fresh CSR copy."""
    mat = _coerce_sparray_to_spmatrix(counts)
    if sp.issparse(mat):
        if mat.ndim != 2:
            raise ValueError(f"{name} must be 2D; got shape {mat.shape}.")
        csr = mat.tocsr().astype(dtype, copy=True)
        if csr.nnz > 0:
            if not np.isfinite(csr.data).all():
                raise ValueError(f"{name} contains NaN or infinite values.")
            if float(csr.data.min()) < 0.0:
                raise ValueError(f"{name} must be non-negative; found minimum {float(csr.data.min()):.4g}.")
        csr.eliminate_zeros()
        return csr
    arr = np.asarray(counts)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2D; got shape {arr.shape}.")
    arr_f = np.asarray(arr, dtype=dtype)
    if arr_f.size > 0:
        if not np.isfinite(arr_f).all():
            raise ValueError(f"{name} contains NaN or infinite values.")
        if float(arr_f.min()) < 0.0:
            raise ValueError(f"{name} must be non-negative; found minimum {float(arr_f.min()):.4g}.")
    csr = sp.csr_matrix(arr_f, dtype=dtype)
    csr.eliminate_zeros()
    return csr


def _row_scale_csr(csr: sp.csr_matrix, scale: np.ndarray) -> sp.csr_matrix:
    """Multiply each row ``i`` of CSR matrix ``csr`` by ``scale[i]`` in ``O(nnz)`` without mutating ``csr``."""
    out = csr.tocsr().astype(np.float32, copy=True)
    if out.nnz == 0:
        return out
    row_nnz = np.diff(out.indptr)
    out.data *= np.repeat(np.asarray(scale, dtype=np.float32), row_nnz)
    out.eliminate_zeros()
    return out


def _normalize_log1p_cp10k_csr(csr: sp.csr_matrix, target_sum: float = 1e4) -> sp.csr_matrix:
    """Exact ``O(nnz)`` sparse ``log1p(target_sum * X / lib)``."""
    if csr.shape[0] == 0 or csr.nnz == 0:
        return csr.astype(np.float32, copy=True)
    lib = np.asarray(csr.sum(axis=1), dtype=np.float64).ravel()
    scale = np.where(lib > 0.0, float(target_sum) / np.maximum(lib, 1e-12), 0.0)
    out = _row_scale_csr(csr, scale)
    np.log1p(out.data, out=out.data)
    return out


def _normalize_pf_log1p_pf_csr(csr: sp.csr_matrix) -> sp.csr_matrix:
    """Exact ``O(nnz)`` sparse PFlog1pPF (Booeshaghi et al. 2022 / ``scclr``)."""
    if csr.shape[0] == 0 or csr.nnz == 0:
        return csr.astype(np.float32, copy=True)
    lib1 = np.asarray(csr.sum(axis=1), dtype=np.float64).ravel()
    pos1 = lib1 > 0.0
    if not pos1.any():
        return csr.astype(np.float32, copy=True)
    mean_lib1 = float(np.mean(lib1[pos1]))
    scale1 = np.where(pos1, mean_lib1 / np.maximum(lib1, 1e-12), 0.0)
    out = _row_scale_csr(csr, scale1)
    np.log1p(out.data, out=out.data)

    lib2 = np.asarray(out.sum(axis=1), dtype=np.float64).ravel()
    pos2 = lib2 > 0.0
    if pos2.any():
        mean_lib2 = float(np.mean(lib2[pos2]))
        scale2 = np.where(pos2, mean_lib2 / np.maximum(lib2, 1e-12), 0.0)
        out = _row_scale_csr(out, scale2)
    return out


def compute_scran_size_factors(
    counts: sp.spmatrix | np.ndarray,
    *,
    clusters: Sequence[Any] | np.ndarray | None = None,
    min_mean: float = 0.1,
    min_cluster_size: int = 100,
    max_cluster_size: int = 3000,
    sizes: Sequence[int] = (21, 41, 61, 81, 101),
    ridge_damp: float = 1e-2,
    scale: Literal["unit", "count"] = "unit",
    random_state: int = 0,
) -> np.ndarray:
    """Compute Lun, Bach & Marioni (2016) ``scran`` pooling-deconvolution size factors.

    Pre-clusters cells (or uses supplied ``clusters``), orders cells within each cluster on
    a library-size ring, pools overlapping windows of lengths ``sizes``, solves the sparse
    deconvolution linear system with light L2 shrinkage toward library-size scaling, and
    rescales clusters onto a common reference via cell-weighted median-of-ratios.

    .. note::
        Use these size factors for post-hoc sparsity-preserving normalization
        (:func:`normalize_sparse_counts` with ``method="scran_logcounts"``, or
        ``normalization="scran_logcounts"`` in :meth:`~hdprovi.HDProVI.get_batch_corrected_counts`
        and :meth:`~hdprovi.WholeTranscriptomeDecoder.predict`). Do **not** pass scran size
        factors into :meth:`~hdprovi.HDProVI.setup_anndata` ``size_factor_key`` for default
        HDProVI training: because HDProVI's Negative Binomial decoder uses simplex ``softmax``
        gene scales, replacing observed library sizes with compositional size factors degrades
        training ELBO and cell-type separation.

    Parameters
    ----------
    counts
        Non-negative ``(n_cells, n_genes)`` count matrix (dense array or scipy sparse matrix).
        Never mutated.
    clusters
        Optional cell cluster labels of length ``n_cells`` (e.g., coarse cell types or
        Leiden clusters) to pool within. When ``None`` (default), quick clusters are computed
        internally via ``TruncatedSVD`` + ``MiniBatchKMeans`` on ``log1p_cp10k``.
    min_mean
        Minimum average count across cells for a gene to enter the pooling deconvolution
        (default ``0.1``, matching ``scran::calculateSumFactors``). Falls back to the top
        expressed genes if fewer than 50 genes pass.
    min_cluster_size
        Target minimum cells per automatic pre-cluster when ``clusters=None`` (default ``100``).
    max_cluster_size
        Maximum cells solved in a single linear system (default ``3000``, matching Bioconductor
        ``scran``). Larger clusters are split into library-size-interleaved sub-clusters to
        bound peak memory and runtime.
    sizes
        Sliding ring-window pool sizes (default ``(21, 41, 61, 81, 101)``). Automatically
        adapted for smaller clusters.
    ridge_damp
        Light L2 damping shrinking cell ratios ``sf_i / lib_i`` toward ``1.0`` for numerical
        stability on sparse clusters (default ``1e-2``).
    scale
        Output scaling: ``"unit"`` (default) normalizes positive-cell size factors to have
        mean ``1.0`` (matching ``scran::calculateSumFactors``); ``"count"`` multiplies by the
        mean positive-cell library size.
    random_state
        Random seed used only for internal pre-clustering when ``clusters=None``.

    Returns
    -------
    numpy.ndarray
        Strictly positive ``float64`` size-factor vector of shape ``(n_cells,)``.
    """
    if isinstance(min_mean, bool) or not np.isfinite(min_mean) or float(min_mean) < 0.0:
        raise ValueError(f"min_mean must be finite and >= 0; got {min_mean!r}.")
    if isinstance(min_cluster_size, bool) or int(min_cluster_size) < 1:
        raise ValueError(f"min_cluster_size must be an integer >= 1; got {min_cluster_size!r}.")
    if isinstance(max_cluster_size, bool) or int(max_cluster_size) < 15:
        raise ValueError(f"max_cluster_size must be an integer >= 15; got {max_cluster_size!r}.")
    if isinstance(ridge_damp, bool) or not np.isfinite(ridge_damp) or float(ridge_damp) < 0.0:
        raise ValueError(f"ridge_damp must be finite and >= 0; got {ridge_damp!r}.")
    if scale not in {"unit", "count"}:
        raise ValueError(f"scale must be 'unit' or 'count'; got {scale!r}.")
    sizes_clean = tuple(sorted({int(w) for w in sizes if not isinstance(w, bool) and int(w) >= 2}))
    if not sizes_clean:
        raise ValueError("sizes must contain at least one integer >= 2.")

    csr = _validate_nonneg_csr(counts, dtype=np.float64, name="counts")
    n_cells, n_genes = csr.shape
    if n_cells == 0:
        return np.zeros(0, dtype=np.float64)

    lib = np.asarray(csr.sum(axis=1), dtype=np.float64).ravel()
    pos_cells = lib > 0.0
    if not pos_cells.any():
        return np.ones(n_cells, dtype=np.float64)

    mean_lib = float(np.mean(lib[pos_cells]))
    lib_sf = np.where(pos_cells, lib / max(mean_lib, 1e-12), 1.0)
    if n_cells < 20 or n_genes < 2:
        sf_small = lib_sf / max(float(np.mean(lib_sf[pos_cells])), 1e-12)
        if not pos_cells.all():
            sf_small[~pos_cells] = float(np.min(sf_small[pos_cells]))
        return sf_small * mean_lib if scale == "count" else sf_small

    # 1. Resolve pre-clusters
    if clusters is None:
        k_clust = int(np.clip(n_cells // max(int(min_cluster_size), 25), 1, 20))
        if k_clust <= 1:
            cl_arr = np.zeros(n_cells, dtype=np.int64)
        else:
            log_x = _normalize_log1p_cp10k_csr(csr)
            n_comp = min(20, n_genes - 1, n_cells - 1)
            if n_comp >= 2:
                svd = TruncatedSVD(n_components=n_comp, random_state=int(random_state))
                pcs = svd.fit_transform(log_x)
                km = MiniBatchKMeans(
                    n_clusters=k_clust,
                    random_state=int(random_state),
                    batch_size=min(2048, n_cells),
                    n_init=3,
                )
                cl_arr = km.fit_predict(pcs).astype(np.int64)
            else:
                cl_arr = np.zeros(n_cells, dtype=np.int64)
    else:
        cl_raw = np.asarray(clusters)
        if cl_raw.shape != (n_cells,):
            raise ValueError(f"clusters has shape {cl_raw.shape}; expected ({n_cells},).")
        if cl_raw.dtype.kind in {"f", "O"}:
            # Reject NaN / None labels explicitly
            has_na = any(v is None or (isinstance(v, (float, np.floating)) and np.isnan(v)) for v in cl_raw)
            if has_na:
                raise ValueError("clusters must not contain NaN or None values.")
        _, cl_arr = np.unique(cl_raw.astype(str), return_inverse=True)

    # 2. Gene selection (mean >= min_mean)
    gene_means = np.asarray(csr.mean(axis=0), dtype=np.float64).ravel()
    gene_keep = gene_means >= float(min_mean)
    if int(gene_keep.sum()) < min(50, n_genes):
        top_k = min(max(50, n_genes // 4), n_genes)
        gene_keep = np.zeros(n_genes, dtype=bool)
        gene_keep[np.argsort(gene_means)[-top_k:]] = True
    csr_g = csr[:, gene_keep].tocsr()

    # 3. Split any oversized cluster into library-size-interleaved sub-clusters <= max_cluster_size
    subclusters: list[np.ndarray] = []
    max_sz = int(max_cluster_size)
    for c in np.unique(cl_arr):
        idx_c = np.flatnonzero((cl_arr == c) & pos_cells)
        if idx_c.size == 0:
            continue
        if idx_c.size <= max_sz:
            subclusters.append(idx_c)
        else:
            n_chunks = int(math.ceil(idx_c.size / max_sz))
            order_c = idx_c[np.argsort(lib[idx_c], kind="mergesort")]
            for chunk_i in range(n_chunks):
                subclusters.append(order_c[chunk_i::n_chunks])

    inv_lib = np.where(pos_cells, 1.0 / np.maximum(lib, 1e-12), 0.0)
    sf_out = lib_sf.copy()
    cluster_profiles: list[np.ndarray] = []
    cluster_indices: list[np.ndarray] = []

    for idx_c in subclusters:
        n_c = int(idx_c.size)
        cluster_indices.append(idx_c)
        if n_c < 15:
            sf_c = lib[idx_c] / max(float(np.mean(lib[idx_c])), 1e-12)
            sf_out[idx_c] = sf_c
            inv_sc = 1.0 / np.maximum(sf_c, 1e-12)
            cluster_profiles.append(np.asarray(csr_g[idx_c].T.dot(inv_sc)).ravel() / float(n_c))
            continue

        # Library-size ring ordering (odd ascending, even descending)
        order_lib = np.argsort(lib[idx_c], kind="mergesort")
        ring_ord = np.concatenate([order_lib[0::2], order_lib[1::2][::-1]])
        ring_cells = idx_c[ring_ord]

        u_ring = csr_g[ring_cells].multiply(inv_lib[ring_cells][:, None]).tocsr()
        ref_c = np.asarray(u_ring.mean(axis=0), dtype=np.float64).ravel()
        ref_pos = ref_c > 0.0
        if int(ref_pos.sum()) < 5:
            sf_c = lib[idx_c] / max(float(np.mean(lib[idx_c])), 1e-12)
            sf_out[idx_c] = sf_c
            inv_sc = 1.0 / np.maximum(sf_c, 1e-12)
            cluster_profiles.append(np.asarray(csr_g[idx_c].T.dot(inv_sc)).ravel() / float(n_c))
            continue

        u_dense = u_ring[:, ref_pos].toarray().astype(np.float64, copy=False)
        ref_v = ref_c[ref_pos]
        u_dbl = np.vstack([u_dense, u_dense])
        csum = np.vstack([np.zeros((1, u_dense.shape[1]), dtype=np.float64), np.cumsum(u_dbl, axis=0)])

        valid_sizes = [w for w in sizes_clean if w < n_c]
        if not valid_sizes:
            valid_sizes = sorted({max(3, n_c // 4), max(5, n_c // 2)})
            valid_sizes = [w for w in valid_sizes if w < n_c]
        if not valid_sizes:
            valid_sizes = [max(2, n_c - 1)]

        n_eq = len(valid_sizes) * n_c
        b_list: list[np.ndarray] = []
        w_list: list[np.ndarray] = []
        rows_a: list[np.ndarray] = []
        cols_a: list[np.ndarray] = []
        eq_offset = 0

        for w in valid_sizes:
            starts = np.arange(n_c, dtype=np.int64)
            pools = csum[starts + w] - csum[starts]
            ratios = pools / ref_v[None, :]
            b_list.append(np.median(ratios, axis=1))
            w_list.append(np.full(n_c, float(w), dtype=np.float64))

            r_idx = np.repeat(np.arange(eq_offset, eq_offset + n_c, dtype=np.int64), w)
            c_idx = (starts[:, None] + np.arange(w, dtype=np.int64)[None, :]) % n_c
            rows_a.append(r_idx)
            cols_a.append(c_idx.ravel())
            eq_offset += n_c

        r_all = np.concatenate(rows_a)
        c_all = np.concatenate(cols_a)
        a_mat = sp.csr_matrix(
            (np.ones(r_all.size, dtype=np.float64), (r_all, c_all)),
            shape=(n_eq, n_c),
        )
        b_vec = np.concatenate(b_list)
        w_vec = np.concatenate(w_list)

        # Solve shifted system A @ (theta - 1) = b - w so L2 damping shrinks toward library size.
        sol = lsqr(
            a_mat,
            b_vec - w_vec,
            damp=float(ridge_damp) * math.sqrt(len(valid_sizes)),
            atol=1e-6,
            btol=1e-6,
        )
        theta = 1.0 + sol[0]

        if np.any(theta <= 0.05):
            pos_th = theta[theta > 0.05]
            floor_th = 0.1 * float(np.median(pos_th)) if pos_th.size else 0.1
            theta = np.maximum(theta, max(floor_th, 0.05))

        sf_ring = theta * lib[ring_cells]
        sf_ring = sf_ring / max(float(np.mean(sf_ring)), 1e-12)
        sf_out[ring_cells] = sf_ring

        inv_sf_ring = 1.0 / np.maximum(sf_ring, 1e-12)
        cluster_profiles.append(np.asarray(csr_g[ring_cells].T.dot(inv_sf_ring)).ravel() / float(n_c))

    # 4. Cross-cluster rescaling against cell-weighted pooled reference profile
    if len(cluster_profiles) > 1:
        c_weights = np.array([float(idx.size) for idx in cluster_indices], dtype=np.float64)
        c_weights = c_weights / np.sum(c_weights)
        prof_mat = np.vstack(cluster_profiles)
        global_ref = np.average(prof_mat, axis=0, weights=c_weights)
        pos_ref = global_ref > 0.0
        min_ref_expr = max(0.05, float(np.quantile(global_ref[pos_ref], 0.25))) if pos_ref.any() else 0.0
        for idx_c, prof_c in zip(cluster_indices, cluster_profiles, strict=True):
            both = (prof_c > 0.0) & (global_ref >= min_ref_expr)
            if int(both.sum()) < 10:
                both = (prof_c > 0.0) & pos_ref
            if int(both.sum()) >= 5:
                scale_c = float(np.median(prof_c[both] / global_ref[both]))
                if np.isfinite(scale_c) and 0.05 < scale_c < 20.0:
                    sf_out[idx_c] *= scale_c

    # 5. Normalize positive-cell mean to 1.0 (or mean_lib for scale="count")
    mean_sf = float(np.mean(sf_out[pos_cells]))
    sf_out = sf_out / max(mean_sf, 1e-12)
    if not pos_cells.all():
        sf_out[~pos_cells] = float(np.min(sf_out[pos_cells]))
    if scale == "count":
        sf_out = sf_out * mean_lib
    return sf_out


def normalize_sparse_counts(
    counts: sp.spmatrix | np.ndarray,
    *,
    method: Literal["scran_logcounts", "pf_log1p_pf", "log1p_cp10k"] = "scran_logcounts",
    target_sum: float = 1e4,
    size_factors: Sequence[float] | np.ndarray | None = None,
    clusters: Sequence[Any] | np.ndarray | None = None,
    min_mean: float = 0.1,
    random_state: int = 0,
) -> sp.csr_matrix:
    """Apply an exact zero-preserving (``O(nnz)``) sparse normalization to RNA counts.

    Every exact zero in ``counts`` remains exact ``0.0`` in the returned
    :class:`scipy.sparse.csr_matrix` (``nnz(out) <= nnz(counts)``; never densifies).

    Tradeoffs verified across simulated asymmetric-composition and real human PBMC cohorts:

    * ``"scran_logcounts"`` (default): ``log1p(X / sf)`` using pooling-deconvolution size
      factors (:func:`compute_scran_size_factors`). Best for suppressing PC1 library-size
      confounding while preserving unbiased gene magnitudes across heterogeneous cell types.
    * ``"pf_log1p_pf"``: Booeshaghi et al. (2022) / ``scclr`` proportional fitting ->
      ``log1p`` -> proportional fitting. Instant ``O(nnz)`` runtime with strong embedding
      and kNN separation, but double row-sum rescaling can distort null housekeeping fold
      changes when one cell type undergoes a strong transcriptional burst.
    * ``"log1p_cp10k"``: standard ``log1p(target_sum * X / lib)`` baseline.

    Parameters
    ----------
    counts
        Non-negative ``(n_cells, n_genes)`` count matrix (dense array or scipy sparse matrix).
        Never mutated.
    method
        Sparse normalization method: ``"scran_logcounts"`` (default), ``"pf_log1p_pf"``,
        or ``"log1p_cp10k"``.
    target_sum
        Target library sum for ``method="log1p_cp10k"`` (default ``1e4``). Ignored by
        ``"scran_logcounts"`` and ``"pf_log1p_pf"``.
    size_factors
        Optional strictly positive per-cell size factors of length ``n_cells`` for
        ``method="scran_logcounts"`` (e.g., precomputed on the full transcriptome before
        normalizing a gene subset). Ignored by other methods.
    clusters
        Optional cell cluster labels passed to :func:`compute_scran_size_factors` when
        ``method="scran_logcounts"`` and ``size_factors=None``.
    min_mean
        Minimum average gene count passed to :func:`compute_scran_size_factors` when
        ``method="scran_logcounts"`` and ``size_factors=None``.
    random_state
        Random seed forwarded to :func:`compute_scran_size_factors` when pre-clustering is
        needed.

    Returns
    -------
    scipy.sparse.csr_matrix
        ``float32`` normalized sparse matrix with exact zero preservation.
    """
    if method not in SPARSE_NORMALIZATION_METHODS:
        raise ValueError(f"method must be one of {SPARSE_NORMALIZATION_METHODS}; got {method!r}.")
    if isinstance(target_sum, bool) or not np.isfinite(target_sum) or float(target_sum) <= 0.0:
        raise ValueError(f"target_sum must be finite and > 0; got {target_sum!r}.")

    csr = _validate_nonneg_csr(counts, dtype=np.float32, name="counts")
    if csr.shape[0] == 0 or csr.nnz == 0:
        return csr

    if method == "log1p_cp10k":
        return _normalize_log1p_cp10k_csr(csr, target_sum=float(target_sum))
    if method == "pf_log1p_pf":
        return _normalize_pf_log1p_pf_csr(csr)

    # method == "scran_logcounts"
    if size_factors is None:
        sf = compute_scran_size_factors(
            csr,
            clusters=clusters,
            min_mean=min_mean,
            scale="unit",
            random_state=random_state,
        )
    else:
        sf = np.asarray(size_factors, dtype=np.float64).ravel()
        if sf.shape != (csr.shape[0],):
            raise ValueError(f"size_factors has shape {sf.shape}; expected ({csr.shape[0]},).")
        if not np.isfinite(sf).all() or float(sf.min()) <= 0.0:
            raise ValueError("size_factors must be finite and strictly positive.")
    inv_sf = 1.0 / np.maximum(sf, 1e-12)
    out = _row_scale_csr(csr, inv_sf)
    np.log1p(out.data, out=out.data)
    return out
