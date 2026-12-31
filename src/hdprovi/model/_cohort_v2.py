"""Replicate-honest cohort & longitudinal statistics: donor-aware permutations, PERMANOVA/PERMDISP, divergence decomposition, and null-floor audit."""

from __future__ import annotations

import hashlib
import itertools
import math
import warnings
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
import xarray as xr
from scipy.spatial import procrustes
from scipy.stats import false_discovery_control, spearmanr
from scvi import settings

from hdprovi._contracts import check_design, validate_sample_metadata, warn_if_samples_share_donors

if TYPE_CHECKING:
    from collections.abc import Sequence

# Largest ratio of median cells per sample between groups at which the null held (300 vs 450 cells, 4 of 100).
MAX_GROUP_CELL_RATIO = 1.5


def _multiset_permutations(counts: list[int], levels: list[Any], dtype: Any) -> list[np.ndarray]:
    """Enumerate all distinct multiset permutations in O(n_total * n) without duplicate work."""
    n = sum(counts)
    out: list[np.ndarray] = []

    def _recurse(remaining_pos: tuple[int, ...], level_i: int, buf: np.ndarray) -> None:
        if level_i == len(levels) - 1:
            buf[list(remaining_pos)] = levels[level_i]
            out.append(buf.copy())
            return
        c = counts[level_i]
        lv = levels[level_i]
        for chosen in itertools.combinations(remaining_pos, c):
            buf[list(chosen)] = lv
            chosen_set = set(chosen)
            rest = tuple(p for p in remaining_pos if p not in chosen_set)
            _recurse(rest, level_i + 1, buf)

    _recurse(tuple(range(n)), 0, np.empty(n, dtype=dtype))
    return out


def generate_design_permutations(
    labels: np.ndarray,
    *,
    donor_ids: np.ndarray | None = None,
    strata: np.ndarray | None = None,
    max_exact: int = 10000,
    n_permutations: int = 9999,
    rng: np.random.Generator | None = None,
) -> tuple[list[np.ndarray], bool, str]:
    """Generate design-respecting permuted label vectors for DA and PERMANOVA/PERMDISP.

    Supports four study designs:

    - ``"unblocked"`` (no ``donor_ids``, no ``strata``): free sample-label permutations.
    - ``"stratified"`` (no ``donor_ids``, with ``strata``): sample permutations restricted within each stratum.
    - ``"between_donor"`` (``donor_ids`` given, label constant within every donor): whole-donor
      block permutations (optionally restricted within donor-constant ``strata``).
    - ``"within_donor_paired"`` (``donor_ids`` given, each donor has all levels once): within-donor
      paired permutations (exact sign-flips / swaps for 2 levels).

    Raises ``ValueError`` for mixed designs where some donors vary and others do not.

    Parameters
    ----------
    labels
        1D array of group labels, one per sample.
    donor_ids
        Optional 1D array of biological donor identifiers aligned with ``labels``.
    strata
        Optional 1D array of stratification block labels (e.g. site or batch).
    max_exact
        Maximum number of distinct permutations to enumerate exhaustively before
        falling back to Monte Carlo sampling.
    n_permutations
        Number of Monte Carlo permutations to draw when exact enumeration exceeds ``max_exact``.
    rng
        Optional NumPy random generator; defaults to ``np.random.default_rng(0)``.
    """
    lbl = np.asarray(labels)
    n = lbl.size
    if n < 2:
        raise ValueError("At least 2 samples are required for permutation testing.")
    unique_levels = sorted(set(lbl.tolist()), key=str)
    n_levels = len(unique_levels)
    if n_levels < 2:
        raise ValueError("At least 2 distinct group levels are required.")

    gen = np.random.default_rng(0) if rng is None else rng

    if donor_ids is None:
        if strata is None:
            design = "unblocked"
            counts = [int(np.sum(lbl == lv)) for lv in unique_levels]
            denom = 1
            for c in counts:
                denom *= math.factorial(c)
            n_total = math.factorial(n) // denom
            if n_total <= max_exact:
                return _multiset_permutations(counts, unique_levels, lbl.dtype), True, design
            return [lbl[gen.permutation(n)] for _ in range(n_permutations)], False, design

        # Stratified sample permutations (no donor blocking)
        design = "stratified"
        st = np.asarray(strata)
        if st.shape != (n,):
            raise ValueError("strata must have the same length as labels.")
        strata_groups = [np.flatnonzero(st == sv) for sv in pd.unique(st)]
        n_total = 1
        stratum_info: list[tuple[np.ndarray, list[int], list[Any]]] = []
        for idx in strata_groups:
            s_lbl = lbl[idx]
            s_levels = sorted(set(s_lbl.tolist()), key=str)
            s_counts = [int(np.sum(s_lbl == lv)) for lv in s_levels]
            denom = 1
            for c in s_counts:
                denom *= math.factorial(c)
            n_total *= math.factorial(int(idx.size)) // denom
            stratum_info.append((idx, s_counts, s_levels))
        if n_total <= 1:
            raise ValueError(
                "labels are completely confounded with strata (only 1 distinct stratified permutation exists)."
            )
        if n_total <= max_exact:
            per_stratum_perms = [_multiset_permutations(sc, sl, lbl.dtype) for _, sc, sl in stratum_info]
            perms: list[np.ndarray] = []
            for combo in itertools.product(*per_stratum_perms):
                p = lbl.copy()
                for (idx, _, _), sub_p in zip(stratum_info, combo, strict=True):
                    p[idx] = sub_p
                perms.append(p)
            return perms, True, design
        perms = []
        for _ in range(n_permutations):
            p = lbl.copy()
            for idx in strata_groups:
                p[idx] = p[idx[gen.permutation(idx.size)]]
            perms.append(p)
        return perms, False, design

    # Donor-aware designs
    donors = np.asarray(donor_ids)
    if donors.shape != (n,):
        raise ValueError("donor_ids must have the same length as labels.")

    donor_order = list(pd.unique(donors))
    donor_rows = {d: np.flatnonzero(donors == d) for d in donor_order}
    per_donor_nlevels = [len(set(lbl[donor_rows[d]].tolist())) for d in donor_order]
    per_donor_sizes = [int(donor_rows[d].size) for d in donor_order]

    # Case 1: Between-donor (each donor has a single constant label)
    if all(k == 1 for k in per_donor_nlevels):
        design = "between_donor"
        donor_labels = np.asarray([lbl[donor_rows[d][0]] for d in donor_order], dtype=lbl.dtype)
        donor_strata: np.ndarray | None = None
        if strata is not None:
            st = np.asarray(strata)
            if st.shape != (n,):
                raise ValueError("strata must have the same length as labels.")
            for d in donor_order:
                if len(set(st[donor_rows[d]].tolist())) != 1:
                    raise ValueError(
                        f"strata must be constant within each donor for between-donor permutations (donor {d!r})."
                    )
            donor_strata = np.asarray([st[donor_rows[d][0]] for d in donor_order])

        d_perms, exact, _ = generate_design_permutations(
            donor_labels,
            donor_ids=None,
            strata=donor_strata,
            max_exact=max_exact,
            n_permutations=n_permutations,
            rng=gen,
        )
        # Broadcast each permuted donor label back to all samples belonging to that donor
        expanded: list[np.ndarray] = []
        for dp in d_perms:
            p = np.empty_like(lbl)
            for d_i, d in enumerate(donor_order):
                p[donor_rows[d]] = dp[d_i]
            expanded.append(p)
        return expanded, exact, design

    # Case 2: Within-donor paired (every donor has all n_levels exactly once)
    if all(k == n_levels for k in per_donor_nlevels) and all(sz == n_levels for sz in per_donor_sizes):
        design = "within_donor_paired"
        if strata is not None:
            st = np.asarray(strata)
            if st.shape != (n,):
                raise ValueError("strata must have the same length as labels.")
            for d in donor_order:
                if len(set(st[donor_rows[d]].tolist())) != 1:
                    raise ValueError(
                        f"strata varies within donor {d!r}; within-donor paired permutations "
                        "cannot preserve differing within-donor strata."
                    )
        n_donors = len(donor_order)
        total_perms = math.factorial(n_levels) ** n_donors
        if total_perms <= max_exact:
            per_donor_choices = [list(itertools.permutations(lbl[donor_rows[d]].tolist())) for d in donor_order]
            perms = []
            for combo in itertools.product(*per_donor_choices):
                p = np.empty_like(lbl)
                for d_i, d in enumerate(donor_order):
                    p[donor_rows[d]] = combo[d_i]
                perms.append(p)
            return perms, True, design

        perms = []
        for _ in range(n_permutations):
            p = lbl.copy()
            for d in donor_order:
                rows = donor_rows[d]
                p[rows] = p[rows[gen.permutation(rows.size)]]
            perms.append(p)
        return perms, False, design

    raise ValueError(
        "Mixed between-donor and within-donor covariate design cannot be cleanly permuted. "
        "Inspect the design with check_design() and subset to a pure between-donor or paired cohort."
    )


def _permanova_f_and_r2(dist_sq: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Compute Anderson (2001) PERMANOVA pseudo-F and R^2 from squared distance matrix."""
    n = dist_sq.shape[0]
    levels, inv = np.unique(labels, return_inverse=True)
    k = int(levels.size)
    if k < 2 or n <= k:
        return float("nan"), float("nan")
    ss_total = float(dist_sq.sum()) / (2.0 * n)
    if ss_total <= 1e-15:
        return 0.0, 0.0
    ss_within = 0.0
    for g in range(k):
        idx = np.flatnonzero(inv == g)
        if idx.size > 1:
            sub = dist_sq[np.ix_(idx, idx)]
            ss_within += float(sub.sum()) / (2.0 * idx.size)
    ss_between = max(ss_total - ss_within, 0.0)
    r2 = ss_between / ss_total
    if ss_within <= 1e-15:
        return float("inf"), r2
    f_stat = (ss_between / (k - 1)) / (ss_within / (n - k))
    return float(f_stat), float(r2)


def _permanova_wd_star(dist_sq: np.ndarray, labels: np.ndarray) -> float:
    """Compute Hamidi et al. (2019) / Alekseyenko (2014) heteroscedastic W_d* statistic."""
    levels, inv = np.unique(labels, return_inverse=True)
    k = int(levels.size)
    if k < 2:
        return float("nan")
    sizes = np.empty(k, dtype=np.float64)
    within_d2 = np.empty(k, dtype=np.float64)
    sigma2 = np.empty(k, dtype=np.float64)
    idx_list: list[np.ndarray] = []
    for g in range(k):
        idx = np.flatnonzero(inv == g)
        if idx.size < 2:
            return float("nan")
        idx_list.append(idx)
        n_g = float(idx.size)
        sizes[g] = n_g
        sub = dist_sq[np.ix_(idx, idx)]
        s_off = float(sub.sum())
        # Mean within-group squared distance over all n_g^2 pairs (including zero diagonal)
        # satisfies d_ij - 0.5*(d_ii + d_jj) == ||bar_x_i - bar_x_j||^2 exactly.
        within_d2[g] = s_off / (n_g * n_g)
        s2_g = s_off / (2.0 * n_g * (n_g - 1.0))
        if not np.isfinite(s2_g) or s2_g <= 1e-12:
            return float("nan")
        sigma2[g] = s2_g
    w = sizes / sigma2
    w_sum = float(w.sum())
    if not np.isfinite(w_sum) or w_sum <= 1e-15:
        return float("nan")
    num = 0.0
    for i in range(k):
        idx_i = idx_list[i]
        for j in range(i + 1, k):
            idx_j = idx_list[j]
            d_ij = float(dist_sq[np.ix_(idx_i, idx_j)].mean())
            delta2_ij = max(d_ij - 0.5 * (within_d2[i] + within_d2[j]), 0.0)
            num += w[i] * w[j] * delta2_ij
    # Welch (1951) / Hamidi et al. (2019) degrees-of-freedom denominator correction (1.0 for k == 2).
    denom = 1.0 + (2.0 * (k - 2) / (k * k - 1)) * float(np.sum(((1.0 - w / w_sum) ** 2) / (sizes - 1.0)))
    return float(num / ((k - 1) * w_sum * denom))


def _permdisp_f(pcoa_coords: np.ndarray, labels: np.ndarray) -> float:
    """Anderson (2006) PERMDISP 1-way ANOVA F-statistic on distances to group centroids."""
    n = pcoa_coords.shape[0]
    levels, inv = np.unique(labels, return_inverse=True)
    k = int(levels.size)
    if k < 2 or n <= k:
        return float("nan")
    dists = np.empty(n, dtype=np.float64)
    group_means = np.empty(k, dtype=np.float64)
    group_sizes = np.empty(k, dtype=np.float64)
    for g in range(k):
        idx = np.flatnonzero(inv == g)
        pts = pcoa_coords[idx]
        centroid = pts.mean(axis=0, keepdims=True)
        d_g = np.linalg.norm(pts - centroid, axis=1)
        dists[idx] = d_g
        group_means[g] = float(d_g.mean())
        group_sizes[g] = float(idx.size)
    grand_mean = float(dists.mean())
    ss_between = float(np.sum(group_sizes * (group_means - grand_mean) ** 2))
    ss_within = float(np.sum((dists - group_means[inv]) ** 2))
    if ss_within <= 1e-15:
        return 0.0 if ss_between <= 1e-15 else float("inf")
    return float((ss_between / (k - 1)) / (ss_within / (n - k)))


def _pcoa_positive_axes(dist_sq: np.ndarray) -> np.ndarray:
    """Return all positive-eigenvalue principal coordinates sorted descending (PC1 first)."""
    n = dist_sq.shape[0]
    h = np.eye(n, dtype=np.float64) - np.ones((n, n), dtype=np.float64) / n
    g = -0.5 * h @ dist_sq @ h
    eigval, eigvec = np.linalg.eigh((g + g.T) / 2.0)
    order = np.argsort(eigval)[::-1]
    eigval = eigval[order]
    eigvec = eigvec[:, order]
    keep = eigval > 1e-12
    if not keep.any():
        return np.zeros((n, 1), dtype=np.float64)
    return eigvec[:, keep] * np.sqrt(eigval[keep])


def sample_group_test(
    divergence: xr.DataArray | pd.DataFrame | np.ndarray,
    obs: pd.DataFrame,
    *,
    sample_key: str,
    group_key: str,
    samples: Sequence[Any] | None = None,
    donor_key: str | None = None,
    strata_key: str | None = None,
    batch_key: str | None = None,
    min_samples_per_group: int = 8,
    n_permutations: int = 9999,
    pairwise: bool = True,
    random_state: int | None = 0,
) -> dict[str, Any]:
    """Donor-aware PERMANOVA + PERMDISP + confounder checks on a sample divergence matrix.

    Uses exact enumeration when total permutations are at most 10,000, else
    ``n_permutations`` Monte Carlo draws. Uses the heteroscedastic ``Wd_star`` statistic
    unconditionally whenever group sizes are unbalanced (avoiding Zimmerman pre-testing
    inflation) and classical pseudo-F when group sizes are balanced, while reporting
    PERMDISP as a dispersion diagnostic warning.

    Parameters
    ----------
    divergence
        Symmetric ``(n_samples, n_samples)`` sample distance/divergence matrix
        (``xarray.DataArray``, ``DataFrame``, or ``ndarray``).
    obs
        Cell- or sample-level metadata DataFrame containing ``sample_key`` and ``group_key``.
    sample_key
        Sample identifier column in ``obs``.
    group_key
        Sample-level grouping covariate to test.
    samples
        Explicit sample order when ``divergence`` is a plain ``ndarray``.
    donor_key
        Optional donor column for between-donor block or within-donor paired permutations.
    strata_key
        Optional stratification column restricting permutations within strata.
    batch_key
        Optional technical batch column checked for perfect confounding (aliasing).
    min_samples_per_group
        Minimum samples (or donors for between-donor designs) required per group (default 8).
    n_permutations
        Number of random permutations when exact enumeration exceeds 10,000.
    pairwise
        When ``group_key`` has ``> 2`` levels, compute BH-adjusted pairwise PERMANOVA contrasts.
    random_state
        Random seed for Monte Carlo permutations.

    Returns
    -------
    dict
        Keys ``permanova``, ``permdisp``, ``pairwise`` (DataFrame), ``design`` (DataFrame),
        and ``confounders`` (dict).
    """
    max_exact = 10000
    statistic = "auto"
    if isinstance(n_permutations, bool) or not isinstance(n_permutations, (int, np.integer)) or int(n_permutations) < 1:
        raise ValueError(f"n_permutations must be an integer >= 1; got {n_permutations!r}.")
    n_permutations = int(n_permutations)

    n_cells_vec: np.ndarray | None = None
    if isinstance(divergence, xr.DataArray):
        mat = np.asarray(divergence.values, dtype=np.float64)
        if divergence.ndim != 2:
            raise ValueError("divergence must be a square 2D (n_samples, n_samples) matrix.")
        row_names = [str(s) for s in divergence.coords[divergence.dims[0]].values]
        col_names = [str(s) for s in divergence.coords[divergence.dims[1]].values]
        if row_names != col_names:
            raise ValueError("divergence row and column sample labels must match in the same order.")
        sample_names = row_names
        if "n_cells" in divergence.coords:
            n_cells_vec = np.asarray(divergence.coords["n_cells"].values, dtype=np.float64)
    elif isinstance(divergence, pd.DataFrame):
        mat = divergence.to_numpy(dtype=np.float64)
        row_names = [str(s) for s in divergence.index]
        col_names = [str(s) for s in divergence.columns]
        if row_names != col_names:
            raise ValueError("divergence DataFrame index and columns must match in the same order.")
        sample_names = row_names
    else:
        mat = np.asarray(divergence, dtype=np.float64)
        if samples is None:
            raise ValueError("samples must be provided when divergence is a plain ndarray.")
        sample_names = [str(s) for s in samples]

    if mat.ndim != 2 or mat.shape[0] != mat.shape[1] or mat.shape[0] != len(sample_names):
        raise ValueError("divergence must be a square (n_samples, n_samples) matrix matching sample names.")
    if len(set(sample_names)) != len(sample_names):
        raise ValueError("divergence sample labels must be unique.")
    if not np.isfinite(mat).all():
        raise ValueError("divergence contains NaN or inf values; drop unusable samples first.")
    if (mat < 0.0).any():
        raise ValueError(
            "divergence contains negative entries; clamp negative divergence estimates to 0 before sample_group_test()."
        )

    # Symmetrize & zero diagonal defensively
    mat = 0.5 * (mat + mat.T)
    np.fill_diagonal(mat, 0.0)
    dist_sq = mat**2

    if sample_key not in obs.columns:
        raise KeyError(f"sample_key={sample_key!r} is absent from obs.")
    if obs[sample_key].isna().any():
        raise ValueError(f"sample_key={sample_key!r} contains missing values.")
    obs_str = obs.copy()
    obs_str[sample_key] = obs_str[sample_key].astype(str)
    cov_cols = list(dict.fromkeys(c for c in (group_key, strata_key, batch_key) if c is not None and c != sample_key))
    _, info = validate_sample_metadata(
        obs_str,
        sample_key=sample_key,
        covariate_keys=cov_cols,
        donor_key=None if donor_key == sample_key else donor_key,
        sample_subset=sample_names,
    )
    design_df = check_design(
        obs_str,
        sample_key=sample_key,
        covariate_keys=[group_key],
        donor_key=donor_key,
        batch_key=batch_key,
        sample_subset=sample_names,
    )
    design_row = design_df.iloc[0]
    design_type = str(design_row["design"])
    if design_type == "mixed":
        raise ValueError("Mixed between/within-donor design is unsupported by sample_group_test().")

    min_unit = (
        int(design_row["min_donors_per_level"]) if donor_key is not None else int(design_row["min_samples_per_level"])
    )
    if min_unit < min_samples_per_group:
        raise ValueError(
            f"Underpowered design for {group_key!r}: min units per level={min_unit} < "
            f"min_samples_per_group={min_samples_per_group}."
        )

    def _info_col(col: str) -> np.ndarray:
        if col == sample_key:
            return info.index.astype(str).to_numpy()
        return info[col].astype(str).to_numpy()

    labels = _info_col(group_key)
    donor_arr = _info_col(donor_key) if donor_key is not None else None
    strata_arr = _info_col(strata_key) if strata_key is not None else None
    seed = random_state if random_state is not None else settings.seed
    rng = np.random.default_rng(seed)

    perms, exact, resolved_design = generate_design_permutations(
        labels,
        donor_ids=donor_arr,
        strata=strata_arr,
        max_exact=max_exact,
        n_permutations=n_permutations,
        rng=rng,
    )

    if statistic not in {"auto", "F", "Wd_star"}:
        raise ValueError(f"statistic must be 'auto', 'F', or 'Wd_star'; got {statistic!r}.")

    def _perm_pvalue(obs_val: float, perm_vals: list[float], *, is_exact: bool) -> float:
        if np.isnan(obs_val) or np.isneginf(obs_val):
            return float("nan")
        valid_vals = [v for v in perm_vals if not np.isnan(v)]
        if not valid_vals:
            return float("nan")
        if np.isposinf(obs_val):
            exceed = sum(np.isposinf(v) for v in valid_vals)
        else:
            exceed = sum(v >= obs_val - 1e-12 for v in valid_vals)
        n_v = len(valid_vals)
        return exceed / n_v if is_exact else (1 + exceed) / (1 + n_v)

    f_obs, r2_obs = _permanova_f_and_r2(dist_sq, labels)
    wd_obs = _permanova_wd_star(dist_sq, labels)

    pcoa = _pcoa_positive_axes(dist_sq)
    f_disp_obs = _permdisp_f(pcoa, labels)
    if np.isnan(f_disp_obs):
        p_disp = float("nan")
    else:
        # Anderson (2006) PERMDISP: permute centroid-centered residuals so location shifts do not inflate F_perm
        pcoa_res = pcoa.copy()
        for lv in np.unique(labels):
            lv_idx = np.flatnonzero(labels == lv)
            pcoa_res[lv_idx] = pcoa[lv_idx] - pcoa[lv_idx].mean(axis=0, keepdims=True)
        disp_perms = [_permdisp_f(pcoa_res, p) for p in perms]
        p_disp = _perm_pvalue(f_disp_obs, disp_perms, is_exact=exact)

    group_sizes = [int((labels == lv).sum()) for lv in np.unique(labels)]
    unbalanced = len(set(group_sizes)) > 1
    # Standard PERMANOVA F loses type-I error control when unequal group sizes coincide with
    # heteroscedastic dispersions; fall back to Welch-style Wd* (Alekseyenko 2014) automatically.
    if statistic == "Wd_star":
        stat_used = "Wd_star"
    elif statistic == "auto" and unbalanced and np.isfinite(wd_obs):
        stat_used = "Wd_star"
    else:
        stat_used = "F"

    if stat_used == "Wd_star":
        if np.isnan(wd_obs):
            p_perm = float("nan")
        else:
            wd_perms = [_permanova_wd_star(dist_sq, p) for p in perms]
            p_perm = _perm_pvalue(wd_obs, wd_perms, is_exact=exact)
    else:
        if np.isnan(f_obs):
            p_perm = float("nan")
        else:
            f_perms = [_permanova_f_and_r2(dist_sq, p)[0] for p in perms]
            p_perm = _perm_pvalue(f_obs, f_perms, is_exact=exact)

    if donor_key is None:
        warn_if_samples_share_donors(obs_str, sample_key=sample_key, samples=sample_names)

    # kNN divergences shift with the number of cells, so a group that differs in cells looks different. Same
    # distribution, 8 vs 8 samples: 4% of nulls rejected at 300 vs 450 cells, 55-58% at 100 vs 1000.
    if n_cells_vec is not None:
        medians = [float(np.median(n_cells_vec[labels == lv])) for lv in np.unique(labels)]
        cell_ratio = max(medians) / max(min(medians), 1.0)
        if cell_ratio > MAX_GROUP_CELL_RATIO:
            warnings.warn(
                f"Median cells per sample differ {cell_ratio:.1f}-fold between groups of {group_key!r}. Sample "
                "divergences depend on cell number, so the PERMANOVA p-value can be too small. Recompute the "
                "divergence with max_cells_per_sample set to the size of the smallest sample.",
                UserWarning,
                stacklevel=2,
            )

    # Pairwise BH contrasts when > 2 levels
    levels = sorted(set(labels.tolist()))
    pair_rows: list[dict[str, Any]] = []
    if pairwise and len(levels) > 2:
        for lv_a, lv_b in itertools.combinations(levels, 2):
            mask_ab = np.isin(labels, [lv_a, lv_b])
            d_ab = dist_sq[np.ix_(mask_ab, mask_ab)]
            lbl_ab = labels[mask_ab]
            don_ab = donor_arr[mask_ab] if donor_arr is not None else None
            str_ab = strata_arr[mask_ab] if strata_arr is not None else None
            f_ab, r2_ab = _permanova_f_and_r2(d_ab, lbl_ab)
            wd_ab = _permanova_wd_star(d_ab, lbl_ab)
            pair_stat = "F"
            if statistic == "Wd_star":
                pair_stat = "Wd_star"
            elif statistic == "auto" and np.isfinite(wd_ab):
                sz_ab = [int((lbl_ab == lv).sum()) for lv in (lv_a, lv_b)]
                if sz_ab[0] != sz_ab[1]:
                    pair_stat = "Wd_star"
            try:
                perms_ab, exact_ab, _ = generate_design_permutations(
                    lbl_ab,
                    donor_ids=don_ab,
                    strata=str_ab,
                    max_exact=max_exact,
                    n_permutations=n_permutations,
                    rng=rng,
                )
            except ValueError as exc:
                warnings.warn(
                    f"Pairwise contrast ({lv_a!r} vs {lv_b!r}) cannot be permuted ({exc}); setting pvalue=NaN.",
                    UserWarning,
                    stacklevel=2,
                )
                pair_rows.append(
                    {
                        "group_a": lv_a,
                        "group_b": lv_b,
                        "F": f_ab,
                        "wd_star": wd_ab,
                        "statistic_used": pair_stat,
                        "R2": r2_ab,
                        "pvalue": float("nan"),
                        "n_permutations": 0,
                        "exact": False,
                    }
                )
                continue
            if pair_stat == "Wd_star":
                if not np.isfinite(wd_ab):
                    p_ab = float("nan")
                else:
                    wd_ab_perms = [_permanova_wd_star(d_ab, p) for p in perms_ab]
                    p_ab = _perm_pvalue(wd_ab, wd_ab_perms, is_exact=exact_ab)
            else:
                if not np.isfinite(f_ab):
                    p_ab = float("nan")
                else:
                    f_ab_perms = [_permanova_f_and_r2(d_ab, p)[0] for p in perms_ab]
                    p_ab = _perm_pvalue(f_ab, f_ab_perms, is_exact=exact_ab)
            pair_rows.append(
                {
                    "group_a": lv_a,
                    "group_b": lv_b,
                    "F": f_ab,
                    "wd_star": wd_ab,
                    "statistic_used": pair_stat,
                    "R2": r2_ab,
                    "pvalue": p_ab,
                    "n_permutations": len(perms_ab),
                    "exact": exact_ab,
                }
            )
        pair_df = pd.DataFrame(pair_rows)
        pvals_arr = pair_df["pvalue"].to_numpy(dtype=np.float64)
        padj_arr = np.full(len(pvals_arr), np.nan, dtype=np.float64)
        fin_p = np.isfinite(pvals_arr)
        if fin_p.any():
            padj_arr[fin_p] = false_discovery_control(pvals_arr[fin_p], method="bh")
        pair_df["padj"] = padj_arr
    else:
        pair_df = pd.DataFrame(
            columns=[
                "group_a",
                "group_b",
                "F",
                "wd_star",
                "statistic_used",
                "R2",
                "pvalue",
                "padj",
                "n_permutations",
                "exact",
            ]
        )

    # Confounder checks: batch aliasing + n_cells correlation with PC1
    batch_aliased = bool(design_row["batch_aliased"])
    n_cells_pc1_rho = float("nan")
    n_cells_pc1_p = float("nan")
    if n_cells_vec is not None and pcoa.shape[1] >= 1 and np.std(n_cells_vec) > 1e-12:
        sr = spearmanr(n_cells_vec, pcoa[:, 0])
        n_cells_pc1_rho = float(sr.statistic)
        n_cells_pc1_p = float(sr.pvalue)
    if batch_aliased:
        warnings.warn(
            f"group_key={group_key!r} is perfectly aliased with batch_key={batch_key!r}; "
            "PERMANOVA cannot separate group effects from batch effects.",
            UserWarning,
            stacklevel=2,
        )
    if np.isfinite(p_disp) and p_disp < 0.05:
        if stat_used == "Wd_star":
            warnings.warn(
                f"PERMDISP p={p_disp:.3g}: groups differ in spread; Wd_star was used to control "
                "heteroscedastic imbalance, but inspect location vs. dispersion differences.",
                UserWarning,
                stacklevel=2,
            )
        else:
            # PERMANOVA is anticonservative when the smaller group has the larger spread
            # (unbalanced heteroscedastic designs inflate type-I error substantially).
            warnings.warn(
                f"PERMDISP p={p_disp:.3g}: groups differ in spread, so the PERMANOVA p-value "
                "mixes location and dispersion and can be too small when the smaller group is more spread out.",
                UserWarning,
                stacklevel=2,
            )

    return {
        "permanova": {
            "F": f_obs,
            "wd_star": wd_obs,
            "statistic_used": stat_used,
            "R2": r2_obs,
            "pvalue": float(p_perm),
            "n_permutations": len(perms),
            "exact": exact,
            "design": resolved_design,
            "n_samples": len(sample_names),
            "n_levels": len(levels),
        },
        "permdisp": {
            "F": f_disp_obs,
            "pvalue": float(p_disp),
            "dispersion_warning": bool(np.isfinite(p_disp) and p_disp < 0.05),
        },
        "pairwise": pair_df,
        "design": design_df,
        "confounders": {
            "batch_aliased": batch_aliased,
            "n_cells_pc1_spearman": n_cells_pc1_rho,
            "n_cells_pc1_pvalue": n_cells_pc1_p,
        },
    }


def procrustes_mds_stability(
    embedding: np.ndarray,
    sample_ids: np.ndarray,
    *,
    samples: list[Any],
    base_coords: np.ndarray,
    n_boot: int = 20,
    n_components: int = 2,
    density_estimator: Literal["knn", "gmm"] = "knn",
    dist_metric: Literal["KL", "JS"] = "KL",
    k: int = 50,
    random_state: int = 0,
    **div_kwargs: Any,
) -> dict[str, Any]:
    """Cell-resampling Procrustes stability of the classical MDS sample embedding.

    ``sample_displacement_sd`` is the per-sample root-mean-square spread of the aligned
    bootstrap configurations. :func:`scipy.spatial.procrustes` centres both configurations
    and scales each to unit Frobenius norm, so this spread is in that unit-norm scale, not in
    the units of ``base_coords``: compare it between samples of one call only. Multiply by
    the Frobenius norm of the centred ``base_coords`` for an approximate MDS-unit value.

    Parameters
    ----------
    embedding
        2D cell embedding matrix ``(n_cells, n_dim)``.
    sample_ids
        1D array of sample identifiers aligned with rows of ``embedding``.
    samples
        Ordered list of sample identifiers matching rows of ``base_coords``.
    base_coords
        Reference classical MDS coordinates ``(n_samples, n_dim)`` to align against.
    n_boot
        Number of cell-resampling replicates (must be ``>= 2``).
    n_components
        Retained for API compatibility; target dimensionality is taken from ``base_coords.shape[1]``.
    density_estimator
        Density estimator passed to ``sample_divergence`` (``"knn"`` or ``"gmm"``).
    dist_metric
        Divergence metric (``"KL"`` or ``"JS"``).
    k
        Number of nearest neighbors when ``density_estimator="knn"``.
    random_state
        Base seed for deterministic cell resampling.
    **div_kwargs
        Additional keyword arguments forwarded to ``sample_divergence``.
    """
    from ._cohort import classical_mds, sample_divergence

    if n_boot < 2:
        raise ValueError("n_bootstrap must be >= 2.")
    rng = np.random.default_rng(random_state)
    emb = np.asarray(embedding, dtype=np.float64)
    sids = np.asarray(sample_ids)
    n_samples = len(samples)
    rows_by_sample = {s: np.flatnonzero(sids == s) for s in samples}

    n_dim = base_coords.shape[1]
    base_centered = base_coords - base_coords.mean(axis=0, keepdims=True)
    if n_dim == 0 or float(np.linalg.norm(base_centered)) <= 1e-12:
        return {
            "procrustes_correlation_mean": float("nan"),
            "procrustes_correlation_min": float("nan"),
            "procrustes_disparity_mean": float("nan"),
            "sample_displacement_sd": pd.Series(np.nan, index=samples, name="displacement_sd"),
            "n_boot_succeeded": 0,
        }

    unresamplable: set[Any] = set()
    high_frac_samples: list[Any] = []
    if density_estimator == "knn":
        for s in samples:
            n_s = int(rows_by_sample[s].size)
            if n_s <= int(k) + 1:
                unresamplable.add(s)
            else:
                sub_n_s = min(n_s - 1, max(int(round(0.8 * n_s)), int(k) + 1))
                if sub_n_s / float(n_s) > 0.9:
                    high_frac_samples.append(s)
        if unresamplable:
            warnings.warn(
                f"procrustes_mds_stability cannot subsample sample(s) {sorted(unresamplable, key=str)} "
                f"without replacement while keeping > k={k} cells (n_cells <= k + 1); "
                "their displacement_sd is set to NaN.",
                UserWarning,
                stacklevel=2,
            )
            if len(unresamplable) == len(samples):
                return {
                    "procrustes_correlation_mean": float("nan"),
                    "procrustes_correlation_min": float("nan"),
                    "procrustes_disparity_mean": float("nan"),
                    "sample_displacement_sd": pd.Series(np.nan, index=samples, name="displacement_sd"),
                    "n_boot_succeeded": 0,
                }
        if high_frac_samples:
            warnings.warn(
                f"procrustes_mds_stability subsamples >90% of cells for small sample(s) "
                f"{[str(s) for s in high_frac_samples]} to maintain > k={k} cells; lower k for tighter stability checks.",
                UserWarning,
                stacklevel=2,
            )

    disparities: list[float] = []
    correlations: list[float] = []
    aligned_boots: list[np.ndarray] = []

    for b in range(n_boot):
        if density_estimator == "knn":
            # Subsample without replacement for k-NN so duplicate points never create zero-distance log(0) = -inf;
            # keep sub_n strictly < n_s whenever n_s >= k + 2 so replicates never have artificial 0 variance.
            sub_parts: list[np.ndarray] = []
            for s in samples:
                rows_s = rows_by_sample[s]
                n_s = int(rows_s.size)
                if s in unresamplable:
                    sub_parts.append(rows_s)
                else:
                    sub_n = min(n_s - 1, max(int(round(0.8 * n_s)), int(k) + 1))
                    sub_parts.append(rng.choice(rows_s, size=sub_n, replace=False))
            boot_idx = np.concatenate(sub_parts)
        else:
            boot_idx = np.concatenate(
                [rng.choice(rows_by_sample[s], size=rows_by_sample[s].size, replace=True) for s in samples]
            )
        div_b, _ = sample_divergence(
            emb[boot_idx],
            sids[boot_idx],
            samples=samples,
            density_estimator=density_estimator,
            dist_metric=dist_metric,
            k=k,
            random_state=random_state + 1000 + b,
            **div_kwargs,
        )
        if not np.isfinite(div_b).all():
            continue
        coords_b, _, _ = classical_mds(div_b, n_components=n_dim)
        if coords_b.shape[1] == 0:
            continue
        if coords_b.shape[1] < n_dim:
            pad = np.zeros((n_samples, n_dim - coords_b.shape[1]), dtype=np.float64)
            coords_b = np.hstack([coords_b, pad])
        if float(np.linalg.norm(coords_b - coords_b.mean(axis=0, keepdims=True))) <= 1e-12:
            continue
        mtx1, mtx2, disp = procrustes(base_coords, coords_b)
        disparities.append(float(disp))
        correlations.append(float(np.sqrt(max(1.0 - disp, 0.0))))
        aligned_boots.append(mtx2)

    if not aligned_boots:
        return {
            "procrustes_correlation_mean": float("nan"),
            "procrustes_correlation_min": float("nan"),
            "procrustes_disparity_mean": float("nan"),
            "sample_displacement_sd": pd.Series(np.nan, index=samples, name="displacement_sd"),
            "n_boot_succeeded": 0,
        }

    stack = np.stack(aligned_boots, axis=0)  # (B, S, D)
    n_ok = stack.shape[0]
    if n_ok > 1:
        mean_cfg = stack.mean(axis=0, keepdims=True)
        disp_per_sample = np.sqrt(np.sum((stack - mean_cfg) ** 2, axis=(0, 2)) / float(n_ok - 1))
    else:
        disp_per_sample = np.full(n_samples, np.nan, dtype=np.float64)
    if unresamplable:
        for i, s in enumerate(samples):
            if s in unresamplable:
                disp_per_sample[i] = np.nan
    return {
        "procrustes_correlation_mean": float(np.mean(correlations)),
        "procrustes_correlation_min": float(np.min(correlations)),
        "procrustes_disparity_mean": float(np.mean(disparities)),
        "sample_displacement_sd": pd.Series(disp_per_sample, index=samples, name="displacement_sd"),
        "n_boot_succeeded": n_ok,
    }


def _gaussian_kl(x: np.ndarray, y: np.ndarray, *, reg: float = 1e-4) -> float:
    """Closed-form multivariate Gaussian KL(N(mu_x, Sigma_x) || N(mu_y, Sigma_y)) with ridge reg."""
    d = x.shape[1]
    mu_x = x.mean(axis=0)
    mu_y = y.mean(axis=0)
    cov_x = np.cov(x, rowvar=False) if x.shape[0] > 1 else np.zeros((d, d))
    cov_y = np.cov(y, rowvar=False) if y.shape[0] > 1 else np.zeros((d, d))
    cov_x = np.atleast_2d(cov_x) + reg * np.eye(d)
    cov_y = np.atleast_2d(cov_y) + reg * np.eye(d)
    sign_x, logdet_x = np.linalg.slogdet(cov_x)
    sign_y, logdet_y = np.linalg.slogdet(cov_y)
    if sign_x <= 0 or sign_y <= 0:
        warnings.warn(
            "A within-type covariance is singular after the ridge; its Gaussian KL is NaN. Raise ridge.",
            UserWarning,
            stacklevel=2,
        )
        return float("nan")
    inv_y = np.linalg.inv(cov_y)
    diff = mu_y - mu_x
    val = 0.5 * (np.trace(inv_y @ cov_x) + float(diff @ inv_y @ diff) - d + (logdet_y - logdet_x))
    return float(max(val, 0.0))


def decompose_sample_divergence(
    embedding: np.ndarray,
    sample_ids: np.ndarray,
    cell_types: np.ndarray,
    *,
    samples: Sequence[Any] | None = None,
    k: int = 20,
    random_state: int = 0,
) -> xr.Dataset:
    """Joint ``(z, c)`` chain-rule kNN KL upper bound decomposed into composition vs within-type state shift.

    By the KL chain rule, ``KL(p_s(z, c) || p_t(z, c)) = KL(p_s(c) || p_t(c)) + E_{c~p_s}[KL(p_s(z|c) || p_t(z|c))]``
    is an upper bound on the marginal sample divergence ``KL(p_s(z) || p_t(z))`` (differing by
    ``E_z[KL(p_s(c|z) || p_t(c|z))] >= 0``, so it equals the marginal sample KL only when cell
    types have disjoint support in ``z``).

    For each sample pair ``(s, t)``:

    - ``composition``: symmetric KL between cell-type proportion vectors ``pi_s`` and ``pi_t``.
    - ``cell_state``: proportion-weighted sum of within-cell-type conditional kNN KL divergences
      ``sum_c pi_s(c) KL(p_s(z|c) || p_t(z|c)) + sum_c pi_t(c) KL(p_t(z|c) || p_s(z|c))`` across
      cell types with at least ``k + 1`` cells in both samples, size-matched to
      ``m = min(n_s(c), n_t(c))`` with the exact Wang et al. (2009) leave-one-out correction
      ``+ log(m / (m - 1))``, summed without extrapolating onto dropped rare types (covered
      probability mass is reported in ``covered_mass``), and clamped only after combining both
      directions.
    - ``total``: ``composition + cell_state`` (the joint ``(z, c)`` symmetric KL upper bound).
    - ``state_fraction``: ``cell_state / total`` (NaN on zero diagonal).

    Parameters
    ----------
    embedding
        Cells x dimensions array.
    sample_ids
        Sample of each cell.
    cell_types
        Cell type of each cell.
    samples
        Samples to compare, in output order. ``None`` uses all, sorted.
    k
        Number of nearest neighbours (integer >= 1; requires at least ``k + 1`` cells per cell type and sample).
    random_state
        Seed for deterministic size-matching subsamples when ``n_s(c) != n_t(c)`` (keyed by sorted
        ``(s, t, cell_type)`` names so results are invariant to ``samples`` ordering).
    """
    from ._cohort import _kth_cdist_pair, _kth_cdist_self, _single_blas_thread

    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or int(k) < 1:
        raise ValueError(f"k must be an integer >= 1; got {k!r}.")
    k = int(k)
    method = "knn"
    eps = 1e-6

    emb = np.asarray(embedding, dtype=np.float64)
    raw_sids = np.asarray(sample_ids)
    raw_cts = np.asarray(cell_types)
    if pd.isna(raw_sids).any():
        raise ValueError("sample_ids contains missing values.")
    if pd.isna(raw_cts).any():
        raise ValueError("cell_types contains missing values.")
    sids = raw_sids.astype(str)
    cts = raw_cts.astype(str)
    if emb.ndim != 2 or sids.shape != (emb.shape[0],) or cts.shape != (emb.shape[0],):
        raise ValueError("embedding, sample_ids, and cell_types must align along axis 0.")

    sample_list = [str(s) for s in samples] if samples is not None else sorted(set(sids.tolist()))
    in_selected = np.isin(sids, sample_list)
    type_list = sorted(set(cts[in_selected].tolist()))
    n_s = len(sample_list)
    n_c = len(type_list)
    d = int(emb.shape[1])
    min_n = k + 1

    # Cell-type proportions per sample + per-(sample, type) point clouds
    props = np.zeros((n_s, n_c), dtype=np.float64)
    clouds: dict[tuple[int, int], np.ndarray] = {}
    for i, s in enumerate(sample_list):
        m_s = sids == s
        total_s = int(m_s.sum())
        if total_s == 0:
            raise ValueError(f"Sample {s!r} has zero cells in decompose_sample_divergence().")
        for c_i, ct in enumerate(type_list):
            pts = emb[m_s & (cts == ct)]
            clouds[(i, c_i)] = pts
            props[i, c_i] = pts.shape[0] / total_s

    # Smooth proportions slightly so zero entries stay finite in KL
    props_smooth = (props + eps) / (props.sum(axis=1, keepdims=True) + eps * n_c)

    d_comp = np.zeros((n_s, n_s), dtype=np.float64)
    d_state = np.zeros((n_s, n_s), dtype=np.float64)
    covered_mass = np.ones((n_s, n_s), dtype=np.float64)
    any_skipped = False
    seed_int = int(random_state)

    def _pair_type_rng(s_a: str, s_b: str, ct: str) -> np.random.Generator:
        lo_s, hi_s = (s_a, s_b) if s_a <= s_b else (s_b, s_a)
        digest = hashlib.sha256(f"{seed_int}\0{lo_s}\0{hi_s}\0{ct}".encode()).digest()
        words = [int.from_bytes(digest[b : b + 4], "little") for b in range(0, 16, 4)]
        return np.random.default_rng(np.random.SeedSequence([seed_int & 0xFFFFFFFF, *words]))

    with _single_blas_thread():
        # Precompute within-cloud k-th distances once per usable (sample, cell_type).
        log_rho_full: dict[tuple[int, int], np.ndarray] = {
            key: np.log(np.maximum(_kth_cdist_self(pts, k, self_match=True), 1e-300))
            for key, pts in clouds.items()
            if pts.shape[0] >= min_n
        }

        for i in range(n_s):
            for j in range(i):
                kl_comp_ij = float(np.sum(props_smooth[i] * np.log(props_smooth[i] / props_smooth[j])))
                kl_comp_ji = float(np.sum(props_smooth[j] * np.log(props_smooth[j] / props_smooth[i])))
                d_comp[i, j] = d_comp[j, i] = max(kl_comp_ij + kl_comp_ji, 0.0)

                state_ij = 0.0
                state_ji = 0.0
                mass_i = 0.0
                mass_j = 0.0
                n_eval = 0
                for c_i in range(n_c):
                    x_i = clouds[(i, c_i)]
                    x_j = clouds[(j, c_i)]
                    n_i = x_i.shape[0]
                    n_j = x_j.shape[0]
                    if n_i < min_n or n_j < min_n:
                        if n_i > 0 or n_j > 0:
                            any_skipped = True
                        continue
                    if n_i == n_j:
                        x_i_use = x_i
                        x_j_use = x_j
                        log_rho_i = log_rho_full[(i, c_i)]
                        log_rho_j = log_rho_full[(j, c_i)]
                    elif n_i > n_j:
                        sub_rng = _pair_type_rng(sample_list[i], sample_list[j], type_list[c_i])
                        x_i_use = x_i[sub_rng.choice(n_i, size=n_j, replace=False)]
                        x_j_use = x_j
                        log_rho_i = np.log(np.maximum(_kth_cdist_self(x_i_use, k, self_match=True), 1e-300))
                        log_rho_j = log_rho_full[(j, c_i)]
                    else:
                        sub_rng = _pair_type_rng(sample_list[i], sample_list[j], type_list[c_i])
                        x_i_use = x_i
                        x_j_use = x_j[sub_rng.choice(n_j, size=n_i, replace=False)]
                        log_rho_i = log_rho_full[(i, c_i)]
                        log_rho_j = np.log(np.maximum(_kth_cdist_self(x_j_use, k, self_match=True), 1e-300))

                    m = int(x_i_use.shape[0])
                    loo_bias = float(np.log(m / (m - 1))) if m > 1 else 0.0
                    nu_ij, nu_ji = _kth_cdist_pair(x_i_use, x_j_use, k)
                    # Unclamped Wang et al. (2009) leave-one-out directed kNN KL on size-matched
                    # clouds (m - 1 within-sample vs m cross-sample neighbours); clamp only after summing.
                    kl_ij = float(d * np.mean(np.log(np.maximum(nu_ij, 1e-300)) - log_rho_i) + loo_bias)
                    kl_ji = float(d * np.mean(np.log(np.maximum(nu_ji, 1e-300)) - log_rho_j) + loo_bias)
                    state_ij += props[i, c_i] * kl_ij
                    state_ji += props[j, c_i] * kl_ji
                    mass_i += props[i, c_i]
                    mass_j += props[j, c_i]
                    n_eval += 1
                cov_m = 0.5 * (mass_i + mass_j)
                covered_mass[i, j] = covered_mass[j, i] = cov_m
                if n_eval == 0:
                    d_state[i, j] = d_state[j, i] = np.nan
                else:
                    # Do not divide by mass_i / mass_j: state_ij is already weighted by props[i, c_i];
                    # dividing would extrapolate abundant cell types onto dropped rare types.
                    d_state[i, j] = d_state[j, i] = max(state_ij + state_ji, 0.0)

    if any_skipped:
        warnings.warn(
            f"Some cell types had fewer than {min_n} cells in at least one "
            "sample and were skipped during cell_state estimation; inspect 'covered_mass'.",
            UserWarning,
            stacklevel=2,
        )

    d_total = d_comp + d_state
    with np.errstate(divide="ignore", invalid="ignore"):
        state_frac = np.where(np.isfinite(d_total) & (d_total > 1e-12), d_state / d_total, np.nan)

    return xr.Dataset(
        {
            "composition": (("sample_x", "sample_y"), d_comp),
            "cell_state": (("sample_x", "sample_y"), d_state),
            "total": (("sample_x", "sample_y"), d_total),
            "state_fraction": (("sample_x", "sample_y"), state_frac),
            "covered_mass": (("sample_x", "sample_y"), covered_mass),
            "proportions": (("sample_x", "cell_type"), props),
        },
        coords={"sample_x": sample_list, "sample_y": sample_list, "cell_type": type_list},
        attrs={"method": method, "n_cell_types": n_c, "k": int(k), "eps": float(eps)},
    )


def audit_sample_effects(
    embedding: np.ndarray,
    sample_ids: np.ndarray,
    *,
    samples: Sequence[Any] | None = None,
    k: int = 20,
    n_splits: int = 5,
    dist_metric: Literal["KL", "JS"] = "KL",
    random_state: int = 0,
) -> dict[str, Any]:
    """Half-sample split null-floor audit comparing within-sample noise vs between-sample divergence.

    Splits each eligible sample randomly into two equal halves of common size
    ``min(n_s // 2)`` across ``n_splits`` replicates. The within-sample noise floor
    measures the finite-sample estimation fluctuation scale ``|D_raw(s_A, s_B)|`` of the
    kNN estimator under the null (preventing median-of-clamped-zeros collapse to ``0``
    and ``1e-6`` SNR blowup under ``dist_metric="KL"``), while between-sample divergence
    is strictly clamped at ``max(D(s_A, t_A), 0)`` so negative finite-sample fluctuations
    never fabricate between-sample signal.

    Parameters
    ----------
    embedding
        Cells x dimensions array.
    sample_ids
        Sample of each cell.
    samples
        Samples to compare, in output order. ``None`` uses all, sorted.
    k
        Number of nearest neighbours (integer >= 1).
    n_splits
        Number of random half splits (integer >= 1).
    dist_metric
        ``"KL"`` (symmetric) or ``"JS"``.
    random_state
        Seed of the splits.
    """
    from ._cohort import _knn_js, _knn_kl, _single_blas_thread, sample_divergence

    density_estimator: Literal["knn"] = "knn"
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or int(k) < 1:
        raise ValueError(f"k must be an integer >= 1; got {k!r}.")
    if isinstance(n_splits, bool) or not isinstance(n_splits, (int, np.integer)) or int(n_splits) < 1:
        raise ValueError(f"n_splits must be an integer >= 1; got {n_splits!r}.")
    k = int(k)
    n_splits = int(n_splits)

    emb = np.asarray(embedding, dtype=np.float64)
    raw_sids = np.asarray(sample_ids)
    if pd.isna(raw_sids).any():
        raise ValueError("sample_ids contains missing values.")
    sids = raw_sids.astype(str)
    if emb.ndim != 2 or sids.shape != (emb.shape[0],):
        raise ValueError("embedding must be 2D and aligned with sample_ids along axis 0.")
    sample_list = [str(s) for s in samples] if samples is not None else sorted(set(sids.tolist()))
    rng = np.random.default_rng(random_state)

    sample_counts = {s: int(np.sum(sids == s)) for s in sample_list}
    min_req = 2 * (k + 1)
    eligible = [s for s in sample_list if sample_counts[s] >= min_req]
    if len(eligible) >= 2:
        k_eff = k
    else:
        sorted_counts = sorted(sample_counts.values())
        ref_count = sorted_counts[-2] if len(sorted_counts) >= 2 else (sorted_counts[0] if sorted_counts else 0)
        k_eff = min(k, max(int(ref_count // 2) - 1, 1))
        eligible = [s for s in sample_list if sample_counts[s] >= 2 * (k_eff + 1)]
        if k_eff != k:
            warnings.warn(
                f"audit_sample_effects reduced k from {k} to k_used={k_eff} because fewer than 2 samples "
                f"had at least {min_req} cells.",
                UserWarning,
                stacklevel=2,
            )

    eligible_set = set(eligible)
    skipped_samples = [s for s in sample_list if s not in eligible_set]
    if skipped_samples:
        warnings.warn(
            f"audit_sample_effects skipped {len(skipped_samples)} sample(s) with fewer than "
            f"{2 * (k_eff + 1)} cells (k={k_eff}): {skipped_samples}.",
            UserWarning,
            stacklevel=2,
        )

    per_sample_floors: dict[str, list[float]] = {s: [] for s in sample_list}
    per_sample_between: dict[str, list[float]] = {s: [] for s in sample_list}
    all_between_vals: list[float] = []
    common_half = min((sample_counts[s] // 2 for s in eligible), default=0)

    for sp in range(n_splits):
        half_a_embs: list[np.ndarray] = []
        half_a_ids: list[str] = []
        active_samples: list[str] = []
        for s in eligible:
            rows = np.flatnonzero(sids == s)
            perm = rng.permutation(rows)
            a_emb = emb[perm[:common_half]]
            b_emb = emb[perm[common_half : 2 * common_half]]
            with _single_blas_thread():
                if dist_metric == "KL":
                    raw_within = _knn_kl(a_emb, b_emb, k_eff) + _knn_kl(b_emb, a_emb, k_eff)
                else:
                    raw_within = _knn_js(a_emb, b_emb, k_eff)
            if np.isfinite(raw_within):
                per_sample_floors[s].append(abs(float(raw_within)))
            half_a_embs.append(a_emb)
            half_a_ids.extend([s] * common_half)
            active_samples.append(s)

        if len(active_samples) >= 2:
            div_half, _ = sample_divergence(
                np.vstack(half_a_embs),
                np.asarray(half_a_ids, dtype=object),
                samples=active_samples,
                density_estimator=density_estimator,
                dist_metric=dist_metric,
                k=k_eff,
                random_state=random_state + 100 * sp + 1,
            )
            for i, s in enumerate(active_samples):
                for j in range(len(active_samples)):
                    if i != j and np.isfinite(div_half[i, j]):
                        val = max(float(div_half[i, j]), 0.0)
                        per_sample_between[s].append(val)
                        if j > i:
                            all_between_vals.append(val)

    rows_summary = []
    all_floors: list[float] = []
    for s in sample_list:
        fl = float(np.median(per_sample_floors[s])) if per_sample_floors[s] else float("nan")
        if np.isfinite(fl):
            all_floors.append(fl)
        med_between = float(np.median(per_sample_between[s])) if per_sample_between[s] else float("nan")
        if np.isfinite(fl) and np.isfinite(med_between):
            snr_s = 0.0 if med_between <= 0.0 else med_between / max(fl, 1e-6)
        else:
            snr_s = float("nan")
        rows_summary.append(
            {
                "sample": s,
                "n_cells": sample_counts[s],
                "skipped": s not in eligible_set,
                "within_sample_floor": fl,
                "median_between_sample": med_between,
                "signal_to_noise": snr_s,
            }
        )

    floor_med = float(np.median(all_floors)) if all_floors else float("nan")
    between_med = float(np.median(all_between_vals)) if all_between_vals else float("nan")
    if np.isfinite(floor_med) and np.isfinite(between_med):
        snr = 0.0 if between_med <= 0.0 else between_med / max(floor_med, 1e-6)
    else:
        snr = float("nan")

    return {
        "within_sample_floor_median": floor_med,
        "between_sample_median": between_med,
        "signal_to_noise_ratio": snr,
        "per_sample": pd.DataFrame(rows_summary).set_index("sample"),
        "k_used": k_eff,
        "skipped_samples": skipped_samples,
    }
