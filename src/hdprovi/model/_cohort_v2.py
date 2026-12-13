"""Replicate-honest cohort & longitudinal statistics: donor-aware permutations, PERMANOVA/PERMDISP, divergence decomposition, and null-floor audit."""

from __future__ import annotations

import itertools
import math
import warnings
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
import xarray as xr
from scipy.spatial import procrustes
from scipy.stats import false_discovery_control, spearmanr

from hdprovi._contracts import check_design, validate_sample_metadata

if TYPE_CHECKING:
    from collections.abc import Sequence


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
            if n_levels == 2:
                lv_a, lv_b = unique_levels[0], unique_levels[1]
                n_a = int(np.sum(lbl == lv_a))
                n_comb = math.comb(n, n_a)
                if n_comb <= max_exact:
                    perms: list[np.ndarray] = []
                    for comb_idx in itertools.combinations(range(n), n_a):
                        p = np.full(n, lv_b, dtype=lbl.dtype)
                        p[list(comb_idx)] = lv_a
                        perms.append(p)
                    return perms, True, design
            else:
                counts = [int(np.sum(lbl == lv)) for lv in unique_levels]
                denom = 1
                for c in counts:
                    denom *= math.factorial(c)
                n_total = math.factorial(n) // denom
                if n_total <= max_exact:
                    seen: set[tuple[Any, ...]] = set()
                    perms = []
                    for tup in itertools.permutations(lbl.tolist()):
                        if tup not in seen:
                            seen.add(tup)
                            perms.append(np.asarray(tup, dtype=lbl.dtype))
                    return perms, True, design
            return [lbl[gen.permutation(n)] for _ in range(n_permutations)], False, design

        # Stratified sample permutations (no donor blocking)
        design = "stratified"
        st = np.asarray(strata)
        if st.shape != (n,):
            raise ValueError("strata must have the same length as labels.")
        strata_groups = [np.flatnonzero(st == sv) for sv in pd.unique(st)]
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
    """Return all positive-eigenvalue principal coordinates of a squared distance matrix."""
    n = dist_sq.shape[0]
    h = np.eye(n, dtype=np.float64) - np.ones((n, n), dtype=np.float64) / n
    g = -0.5 * h @ dist_sq @ h
    eigval, eigvec = np.linalg.eigh((g + g.T) / 2.0)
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
    max_exact: int = 10000,
    n_permutations: int = 9999,
    pairwise: bool = True,
    random_state: int | None = 0,
) -> dict[str, Any]:
    """Donor-aware PERMANOVA + PERMDISP + confounder checks on a sample divergence matrix.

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
    max_exact
        Enumerate all exact permutations when total permutations ``<= max_exact``.
    n_permutations
        Number of random permutations when exact enumeration exceeds ``max_exact``.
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
    n_cells_vec: np.ndarray | None = None
    if isinstance(divergence, xr.DataArray):
        mat = np.asarray(divergence.values, dtype=np.float64)
        sample_names = [str(s) for s in divergence.coords[divergence.dims[0]].values]
        if "n_cells" in divergence.coords:
            n_cells_vec = np.asarray(divergence.coords["n_cells"].values, dtype=np.float64)
    elif isinstance(divergence, pd.DataFrame):
        mat = divergence.to_numpy(dtype=np.float64)
        sample_names = [str(s) for s in divergence.index]
    else:
        mat = np.asarray(divergence, dtype=np.float64)
        if samples is None:
            raise ValueError("samples must be provided when divergence is a plain ndarray.")
        sample_names = [str(s) for s in samples]

    if mat.ndim != 2 or mat.shape[0] != mat.shape[1] or mat.shape[0] != len(sample_names):
        raise ValueError("divergence must be a square (n_samples, n_samples) matrix matching sample names.")
    if not np.isfinite(mat).all():
        raise ValueError("divergence contains NaN or inf values; drop unusable samples first.")

    # Symmetrize & zero diagonal defensively
    mat = 0.5 * (mat + mat.T)
    np.fill_diagonal(mat, 0.0)
    dist_sq = mat**2

    obs_str = obs.copy()
    obs_str[sample_key] = obs_str[sample_key].astype(str)
    cov_cols = [c for c in [group_key, strata_key, batch_key] if c is not None]
    _, info = validate_sample_metadata(
        obs_str,
        sample_key=sample_key,
        covariate_keys=cov_cols,
        donor_key=donor_key,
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

    labels = info[group_key].astype(str).to_numpy()
    donor_arr = info[donor_key].astype(str).to_numpy() if donor_key is not None else None
    strata_arr = info[strata_key].astype(str).to_numpy() if strata_key is not None else None
    rng = np.random.default_rng(random_state)

    perms, exact, resolved_design = generate_design_permutations(
        labels,
        donor_ids=donor_arr,
        strata=strata_arr,
        max_exact=max_exact,
        n_permutations=n_permutations,
        rng=rng,
    )

    f_obs, r2_obs = _permanova_f_and_r2(dist_sq, labels)
    exceed_perm = sum(_permanova_f_and_r2(dist_sq, p)[0] >= f_obs - 1e-12 for p in perms)
    p_perm = exceed_perm / len(perms) if exact else (1 + exceed_perm) / (1 + len(perms))

    pcoa = _pcoa_positive_axes(dist_sq)
    f_disp_obs = _permdisp_f(pcoa, labels)
    exceed_disp = sum(_permdisp_f(pcoa, p) >= f_disp_obs - 1e-12 for p in perms)
    p_disp = exceed_disp / len(perms) if exact else (1 + exceed_disp) / (1 + len(perms))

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
            perms_ab, exact_ab, _ = generate_design_permutations(
                lbl_ab,
                donor_ids=don_ab,
                strata=str_ab,
                max_exact=max_exact,
                n_permutations=n_permutations,
                rng=rng,
            )
            f_ab, r2_ab = _permanova_f_and_r2(d_ab, lbl_ab)
            exc_ab = sum(_permanova_f_and_r2(d_ab, p)[0] >= f_ab - 1e-12 for p in perms_ab)
            p_ab = exc_ab / len(perms_ab) if exact_ab else (1 + exc_ab) / (1 + len(perms_ab))
            pair_rows.append(
                {
                    "group_a": lv_a,
                    "group_b": lv_b,
                    "F": f_ab,
                    "R2": r2_ab,
                    "pvalue": p_ab,
                    "n_permutations": len(perms_ab),
                    "exact": exact_ab,
                }
            )
        pair_df = pd.DataFrame(pair_rows)
        pair_df["padj"] = false_discovery_control(pair_df["pvalue"].to_numpy(dtype=np.float64), method="bh")
    else:
        pair_df = pd.DataFrame(columns=["group_a", "group_b", "F", "R2", "pvalue", "padj", "n_permutations", "exact"])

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

    return {
        "permanova": {
            "F": f_obs,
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
            "dispersion_warning": bool(p_disp < 0.05),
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
    dens: Literal["GMM", "KNN"] = "KNN",
    dist_metric: Literal["KL", "JS"] = "KL",
    k: int = 50,
    random_state: int = 0,
    **div_kwargs: Any,
) -> dict[str, Any]:
    """Cell-resampling Procrustes stability of the classical MDS sample embedding."""
    from ._cohort import classical_mds, sample_divergence

    if n_boot < 2:
        raise ValueError("stability_n_boot must be >= 2.")
    rng = np.random.default_rng(random_state)
    emb = np.asarray(embedding, dtype=np.float64)
    sids = np.asarray(sample_ids)
    n_samples = len(samples)
    rows_by_sample = {s: np.flatnonzero(sids == s) for s in samples}

    n_dim = base_coords.shape[1]
    disparities: list[float] = []
    correlations: list[float] = []
    aligned_boots: list[np.ndarray] = []

    for b in range(n_boot):
        boot_idx = np.concatenate(
            [rng.choice(rows_by_sample[s], size=rows_by_sample[s].size, replace=True) for s in samples]
        )
        div_b, _ = sample_divergence(
            emb[boot_idx],
            sids[boot_idx],
            samples=samples,
            dens=dens,
            dist_metric=dist_metric,
            k=k,
            random_state=random_state + 1000 + b,
            **div_kwargs,
        )
        if not np.isfinite(div_b).all():
            continue
        coords_b, _, _ = classical_mds(div_b, n_components=n_dim)
        if coords_b.shape[1] < n_dim:
            pad = np.zeros((n_samples, n_dim - coords_b.shape[1]), dtype=np.float64)
            coords_b = np.hstack([coords_b, pad])
        mtx1, mtx2, disp = procrustes(base_coords, coords_b)
        disparities.append(float(disp))
        correlations.append(float(np.sqrt(max(1.0 - disp, 0.0))))
        aligned_boots.append(mtx2)

    if not aligned_boots:
        return {
            "procrustes_correlation_mean": float("nan"),
            "procrustes_correlation_min": float("nan"),
            "procrustes_disparity_mean": float("nan"),
            "sample_displacement_sd": pd.Series(np.nan, index=samples),
            "n_boot_succeeded": 0,
        }

    stack = np.stack(aligned_boots, axis=0)  # (B, S, D)
    mean_cfg = stack.mean(axis=0, keepdims=True)
    disp_per_sample = np.sqrt(np.mean(np.sum((stack - mean_cfg) ** 2, axis=-1), axis=0))
    return {
        "procrustes_correlation_mean": float(np.mean(correlations)),
        "procrustes_correlation_min": float(np.min(correlations)),
        "procrustes_disparity_mean": float(np.mean(disparities)),
        "sample_displacement_sd": pd.Series(disp_per_sample, index=samples, name="displacement_sd"),
        "n_boot_succeeded": len(aligned_boots),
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
    inv_y = np.linalg.inv(cov_y)
    diff = mu_y - mu_x
    sign_x, logdet_x = np.linalg.slogdet(cov_x)
    sign_y, logdet_y = np.linalg.slogdet(cov_y)
    if sign_x <= 0 or sign_y <= 0:
        return 0.0
    val = 0.5 * (np.trace(inv_y @ cov_x) + float(diff @ inv_y @ diff) - d + (logdet_y - logdet_x))
    return float(max(val, 0.0))


def decompose_sample_divergence(
    embedding: np.ndarray,
    sample_ids: np.ndarray,
    cell_types: np.ndarray,
    *,
    samples: Sequence[Any] | None = None,
    method: Literal["gaussian", "knn"] = "gaussian",
    k: int = 20,
    min_cells_per_type: int = 5,
    eps: float = 1e-6,
) -> xr.Dataset:
    """Chain-rule decomposition of symmetric sample KL into composition vs within-type state shift.

    For each sample pair ``(s, t)``:

    - ``composition``: symmetric KL between cell-type proportion vectors ``pi_s`` and ``pi_t``.
    - ``cell_state``: proportion-weighted sum of within-cell-type conditional KL divergences
      ``sum_c pi_s(c) KL(p_s(z|c) || p_t(z|c)) + sum_c pi_t(c) KL(p_t(z|c) || p_s(z|c))``.
    - ``total``: ``composition + cell_state``.
    - ``state_fraction``: ``cell_state / total`` (NaN on zero diagonal).
    """
    from ._cohort import _knn_kl

    emb = np.asarray(embedding, dtype=np.float64)
    sids = np.asarray(sample_ids).astype(str)
    cts = np.asarray(cell_types).astype(str)
    if emb.ndim != 2 or sids.shape != (emb.shape[0],) or cts.shape != (emb.shape[0],):
        raise ValueError("embedding, sample_ids, and cell_types must align along axis 0.")
    if method not in {"gaussian", "knn"}:
        raise ValueError(f"method must be 'gaussian' or 'knn'; got {method!r}.")

    sample_list = [str(s) for s in samples] if samples is not None else sorted(set(sids.tolist()))
    type_list = sorted(set(cts.tolist()))
    n_s = len(sample_list)
    n_c = len(type_list)

    # Cell-type proportions per sample + per-(sample, type) point clouds
    props = np.zeros((n_s, n_c), dtype=np.float64)
    clouds: dict[tuple[int, int], np.ndarray] = {}
    for i, s in enumerate(sample_list):
        m_s = sids == s
        total_s = int(m_s.sum())
        for c_i, ct in enumerate(type_list):
            pts = emb[m_s & (cts == ct)]
            clouds[(i, c_i)] = pts
            props[i, c_i] = pts.shape[0] / max(total_s, 1)

    # Smooth proportions slightly so zero entries stay finite in KL
    props_smooth = (props + eps) / (props.sum(axis=1, keepdims=True) + eps * n_c)

    d_comp = np.zeros((n_s, n_s), dtype=np.float64)
    d_state = np.zeros((n_s, n_s), dtype=np.float64)

    for i in range(n_s):
        for j in range(i):
            kl_comp_ij = float(np.sum(props_smooth[i] * np.log(props_smooth[i] / props_smooth[j])))
            kl_comp_ji = float(np.sum(props_smooth[j] * np.log(props_smooth[j] / props_smooth[i])))
            d_comp[i, j] = d_comp[j, i] = max(kl_comp_ij + kl_comp_ji, 0.0)

            state_ij = 0.0
            state_ji = 0.0
            for c_i in range(n_c):
                x_i = clouds[(i, c_i)]
                x_j = clouds[(j, c_i)]
                min_n = k + 1 if method == "knn" else min_cells_per_type
                if x_i.shape[0] < min_n or x_j.shape[0] < min_n:
                    continue
                if method == "gaussian":
                    kl_ij = _gaussian_kl(x_i, x_j)
                    kl_ji = _gaussian_kl(x_j, x_i)
                else:
                    kl_ij = max(_knn_kl(x_i, x_j, k), 0.0)
                    kl_ji = max(_knn_kl(x_j, x_i, k), 0.0)
                state_ij += props[i, c_i] * kl_ij
                state_ji += props[j, c_i] * kl_ji
            d_state[i, j] = d_state[j, i] = max(state_ij + state_ji, 0.0)

    d_total = d_comp + d_state
    with np.errstate(divide="ignore", invalid="ignore"):
        state_frac = np.where(d_total > 1e-12, d_state / d_total, np.nan)

    return xr.Dataset(
        {
            "composition": (("sample_x", "sample_y"), d_comp),
            "cell_state": (("sample_x", "sample_y"), d_state),
            "total": (("sample_x", "sample_y"), d_total),
            "state_fraction": (("sample_x", "sample_y"), state_frac),
            "proportions": (("sample_x", "cell_type"), props),
        },
        coords={"sample_x": sample_list, "sample_y": sample_list, "cell_type": type_list},
        attrs={"method": method, "n_cell_types": n_c},
    )


def audit_sample_effects(
    embedding: np.ndarray,
    sample_ids: np.ndarray,
    *,
    samples: Sequence[Any] | None = None,
    k: int = 20,
    n_splits: int = 5,
    dens: Literal["KNN", "GMM"] = "KNN",
    dist_metric: Literal["KL", "JS"] = "KL",
    random_state: int = 0,
) -> dict[str, Any]:
    """Half-sample split null-floor audit comparing within-sample noise vs between-sample divergence.

    Splits each sample randomly into two equal halves across ``n_splits`` replicates to
    measure the finite-sample sampling-noise floor ``D(s_A, s_B)`` and compares it to
    between-sample divergence ``D(s, t)``.
    """
    from ._cohort import sample_divergence

    emb = np.asarray(embedding, dtype=np.float64)
    sids = np.asarray(sample_ids).astype(str)
    sample_list = [str(s) for s in samples] if samples is not None else sorted(set(sids.tolist()))
    rng = np.random.default_rng(random_state)

    # Full between-sample divergence
    k_eff = min(k, max(int(min(np.sum(sids == s) for s in sample_list) // 2) - 1, 2))
    div_full, _ = sample_divergence(
        emb, sids, samples=sample_list, dens=dens, dist_metric=dist_metric, k=k_eff, random_state=random_state
    )
    tri_idx = np.triu_indices(len(sample_list), k=1)
    between_vals = div_full[tri_idx]
    between_vals = between_vals[np.isfinite(between_vals)]

    per_sample_floors: dict[str, list[float]] = {s: [] for s in sample_list}
    for sp in range(n_splits):
        for s in sample_list:
            rows = np.flatnonzero(sids == s)
            if rows.size < 2 * (k_eff + 1):
                continue
            perm = rng.permutation(rows)
            half = rows.size // 2
            sub_emb = np.vstack([emb[perm[:half]], emb[perm[half : 2 * half]]])
            sub_ids = np.array(["A"] * half + ["B"] * half, dtype=object)
            d_ab, _ = sample_divergence(
                sub_emb,
                sub_ids,
                samples=["A", "B"],
                dens=dens,
                dist_metric=dist_metric,
                k=k_eff,
                random_state=random_state + 100 * sp,
            )
            if np.isfinite(d_ab[0, 1]):
                per_sample_floors[s].append(float(d_ab[0, 1]))

    rows_summary = []
    all_floors: list[float] = []
    for i, s in enumerate(sample_list):
        fl = float(np.median(per_sample_floors[s])) if per_sample_floors[s] else float("nan")
        if np.isfinite(fl):
            all_floors.append(fl)
        other_vals = [div_full[i, j] for j in range(len(sample_list)) if j != i and np.isfinite(div_full[i, j])]
        med_between = float(np.median(other_vals)) if other_vals else float("nan")
        rows_summary.append(
            {
                "sample": s,
                "n_cells": int(np.sum(sids == s)),
                "within_sample_floor": fl,
                "median_between_sample": med_between,
                "signal_to_noise": med_between / max(fl, 1e-6) if np.isfinite(fl) else float("nan"),
            }
        )

    floor_med = float(np.median(all_floors)) if all_floors else float("nan")
    between_med = float(np.median(between_vals)) if between_vals.size else float("nan")
    snr = between_med / max(floor_med, 1e-6) if (np.isfinite(floor_med) and np.isfinite(between_med)) else float("nan")

    return {
        "within_sample_floor_median": floor_med,
        "between_sample_median": between_med,
        "signal_to_noise_ratio": snr,
        "per_sample": pd.DataFrame(rows_summary).set_index("sample"),
        "k_used": k_eff,
    }
