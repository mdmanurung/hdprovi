"""Training-seed aggregation for HDProVI counterfactual datasets."""

from __future__ import annotations

import numbers
import warnings
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import spearmanr

if TYPE_CHECKING:
    from collections.abc import Mapping


# Attributes that define the estimand. A mismatch means the seeds did not estimate the
# same quantity. ``random_state`` and storage details legitimately differ and are not listed.
_ESTIMAND_ATTRS = (
    "inference_mode",
    "batch_policy",
    "panel_policy",
    "library_policy",
    "observed_library_estimand",
    "specified_batch",
    "density",
    "group_density",
    "self_exclusion",
    "specified_panel",
    "group_key",
    "contrast",
    "donor_key",
    "group_assignment",
    "donor_assignment",
    "specified_library_size",
    "marginal_reference",
    "reference_cells",
    "max_reference_cells_per_sample",
    "protein_noise_model",
    "library_size",
    "transform_batch",
    "ambient_clean",
    "impute_unmeasured",
    "whole_transcriptome",
)

# Settings added to result attrs after results were already being saved. A result that
# lacks one cannot be checked against a result that has it, so the pair is reported as
# unverifiable instead of as a mismatch.
_LATER_SETTING_ATTRS = frozenset(_ESTIMAND_ATTRS[_ESTIMAND_ATTRS.index("specified_panel") :])

# Outputs that depend on a setting, and the attribute that records it. Results written
# before the attribute existed lack it, so their settings cannot be compared.
_SETTING_FOR_OUTPUT = (
    ("group_log_density", "group_key"),
    ("group_log_density", "group_assignment"),
    ("log_ratio", "contrast"),
    ("log_ratio", "group_assignment"),
    ("donor_log_ratio", "donor_key"),
    ("donor_log_ratio", "donor_assignment"),
)


# Raw latent-density variables: each seed's latent space has its own scale and orientation.
_DENSITY_VARIABLES = ("log_density", "group_log_density")


def _attr_values_equal(a: Any, b: Any) -> bool:
    """Array- and NaN-safe equality for dataset estimand attributes."""
    if a is b:
        return True
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a_arr = np.asarray(a)
        b_arr = np.asarray(b)
        if a_arr.shape != b_arr.shape:
            return False
        if np.issubdtype(a_arr.dtype, np.floating) and np.issubdtype(b_arr.dtype, np.floating):
            return bool(np.array_equal(a_arr, b_arr, equal_nan=True))
        if a_arr.dtype == object or b_arr.dtype == object:
            return all(_attr_values_equal(x, y) for x, y in zip(a_arr.flat, b_arr.flat, strict=True))
        return bool(np.array_equal(a_arr, b_arr))
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return (
            type(a) is type(b) and len(a) == len(b) and all(_attr_values_equal(x, y) for x, y in zip(a, b, strict=True))
        )
    if isinstance(a, (float, np.floating)) and isinstance(b, (float, np.floating)):
        if np.isnan(a) and np.isnan(b):
            return True
    try:
        eq = a == b
        if isinstance(eq, (bool, np.bool_)):
            return bool(eq)
        return bool(np.all(eq))
    except (ValueError, TypeError):
        return False


def combine_hdprovi_seed_results(
    results: Mapping[int, xr.Dataset],
) -> xr.Dataset:
    """Combine seed-specific datasets without pooling uncertainty sources.

    For each float variable with a ``draw`` dimension the result holds the within-seed
    posterior mean and SD, and the between-seed mean and SD of the within-seed means
    (``ddof=1``). ``<name>_between_seed_sd`` includes posterior-draw noise: with ``D`` draws
    per seed, each within-seed mean carries a variance of about ``var_within / D`` that
    is not training variation. ``<name>_between_seed_sd_draw_corrected`` removes it:
    ``sqrt(max(var_between - mean_over_seeds(var_within) / D, 0))``. The correction assumes
    independent draws across seeds: pass a distinct ``random_state`` per seed (for example
    the training seed itself) when calling
    :meth:`~hdprovi.HDProVI.sample_counterfactual_expression`; leaving the default
    ``random_state=0`` across seeds shares Philox draw noise and sets
    ``<name>_between_seed_sd_draw_corrected`` to ``NaN`` (with a warning). Results with no
    ``random_state`` attribute are taken as independent.

    Accepts :class:`xarray.Dataset` outputs that retain a ``draw`` dimension (such as
    :meth:`~hdprovi.HDProVI.sample_counterfactual_expression`). Note that
    :meth:`~hdprovi.HDProVI.differential_expression` returns ``dict[str, pandas.DataFrame]``
    summary tables rather than draw-level ``xarray.Dataset`` objects and cannot be passed
    directly here; compare per-seed DE tables directly or use
    :func:`summarize_protein_seed_stability` for per-protein noise decomposition stability.

    Raw latent densities (``log_density``, ``group_log_density``) have no between-seed
    summary: every seed has its own latent scale. Ratios and feature-space variables do.
    A seed with NaN in some but not all draws of an entry raises ``ValueError``.
    Keys of ``results`` may be Python or numpy integers.

    Parameters
    ----------
    results
        Datasets by training seed, each an :class:`xarray.Dataset` with a ``draw`` dimension.

    Returns
    -------
    :class:`xarray.Dataset`
        Within-seed and between-seed summaries of every float variable that has a ``draw`` dimension.
    """
    if not results:
        raise ValueError("results must be a non-empty mapping.")
    if any(isinstance(seed, bool) or not isinstance(seed, numbers.Integral) for seed in results):
        raise TypeError("Every results key must be an integer training seed.")
    if any(not isinstance(dataset, xr.Dataset) for dataset in results.values()):
        raise TypeError("Every results value must be an xarray.Dataset.")

    seeds = sorted(int(seed) for seed in results)
    datasets = [results[seed] for seed in seeds]
    template = datasets[0]
    if "draw" not in template.dims:
        raise ValueError("Every seed result must retain a draw dimension.")
    if len(seeds) < 2:
        warnings.warn(
            "Only one training seed was given, so every between-seed SD is NaN.",
            UserWarning,
            stacklevel=2,
        )
    if template.sizes["draw"] < 2:
        warnings.warn(
            "Each seed result has fewer than 2 draws, so every within-seed SD is NaN.",
            UserWarning,
            stacklevel=2,
        )
    for i, first in enumerate(datasets):
        for j in range(i + 1, len(datasets)):
            if first.equals(datasets[j]):
                warnings.warn(
                    f"Seed results for training seeds {seeds[i]} and {seeds[j]} are "
                    "identical. The same model under two keys gives a between-seed SD of 0, "
                    "which is not a measure of training variation.",
                    UserWarning,
                    stacklevel=2,
                )
    unverified = sorted(
        {
            setting
            for dataset in datasets
            for output, setting in _SETTING_FOR_OUTPUT
            if output in dataset.data_vars and setting not in dataset.attrs
        }
        | {key for key in _LATER_SETTING_ATTRS if len({key in dataset.attrs for dataset in datasets}) > 1}
        | {key for key in ("context_table_sha256",) if len({key in dataset.attrs for dataset in datasets}) > 1}
        | {
            "specified_panel"
            for dataset in datasets
            if dataset.attrs.get("panel_policy") == "specified" and "specified_panel" not in dataset.attrs
        }
    )
    if unverified:
        warnings.warn(
            f"Seed results lack the {unverified} attribute(s), so those settings cannot be "
            "compared across seeds. Regenerate them with the current package to check.",
            UserWarning,
            stacklevel=2,
        )
    for dataset in datasets[1:]:
        if set(dataset.data_vars) != set(template.data_vars):
            raise ValueError("Seed results must contain identical data variables.")
        if {name: variable.dims for name, variable in dataset.data_vars.items()} != {
            name: variable.dims for name, variable in template.data_vars.items()
        }:
            raise ValueError("Seed result variable dimensions must match exactly.")
        if not _attr_values_equal(dataset.attrs.get("schema_version"), template.attrs.get("schema_version")):
            raise ValueError("Seed result schema_version attributes must match.")
        try:
            xr.align(template, dataset, join="exact", copy=False)
        except ValueError as error:
            raise ValueError("Seed result coordinates must match exactly.") from error

    # Compare every estimand attribute across ALL seeds (for _LATER_SETTING_ATTRS, across all
    # seeds that record the key so a legacy template lacking it cannot hide a mismatch).
    mismatched: list[str] = []
    for key in _ESTIMAND_ATTRS:
        if key in _LATER_SETTING_ATTRS:
            present_vals = [d.attrs[key] for d in datasets if key in d.attrs]
            if len(present_vals) >= 2 and any(not _attr_values_equal(v, present_vals[0]) for v in present_vals[1:]):
                mismatched.append(key)
        else:
            ref_val = template.attrs.get(key)
            if any(not _attr_values_equal(d.attrs.get(key), ref_val) for d in datasets[1:]):
                mismatched.append(key)
    if mismatched:
        raise ValueError(
            f"Seed results define different estimands (attributes {mismatched}); they cannot share one between-seed SD."
        )
    # Compare every seed that records a hash, so a template without one cannot hide a mismatch.
    present_hashes = {d.attrs["context_table_sha256"] for d in datasets if "context_table_sha256" in d.attrs}
    if template.attrs.get("observed_library_estimand") != "posterior_lognormal_mean" and len(present_hashes) > 1:
        raise ValueError(
            "Seed results were built from different context tables (context_table_sha256 differs), "
            "so they do not share one between-seed SD."
        )

    combined = xr.concat(
        datasets,
        dim=xr.IndexVariable("training_seed", seeds),
        data_vars="all",
        coords="minimal",
        compat="equals",
        join="exact",
        combine_attrs="drop",
    )
    additions = {}
    # Counterfactual noise is keyed by random_state, cell name and draw: equal random_state means shared draw noise.
    random_states = [dataset.attrs.get("random_state") for dataset in datasets]
    shared_stream = any(state is not None and random_states.count(state) > 1 for state in random_states)
    if shared_stream:
        warnings.warn(
            "Some seed results share one random_state, so their posterior draws share noise. "
            "The draw-corrected between-seed SD is NaN; use the ordinary between-seed SD, "
            "or draw each seed with its own random_state.",
            UserWarning,
            stacklevel=2,
        )
    skipped_latent: list[str] = []
    skipped_density: list[str] = []
    partial_variables: list[str] = []
    for variable_name, variable in combined.data_vars.items():
        if "draw" not in variable.dims or not np.issubdtype(
            variable.dtype,
            np.floating,
        ):
            continue
        within_mean_name = f"{variable_name}_within_seed_posterior_mean"
        within_sd_name = f"{variable_name}_within_seed_posterior_sd"
        between_mean_name = f"{variable_name}_between_seed_mean"
        between_sd_name = f"{variable_name}_between_seed_sd"
        corrected_sd_name = f"{variable_name}_between_seed_sd_draw_corrected"
        conflicts = {
            within_mean_name,
            within_sd_name,
            between_mean_name,
            between_sd_name,
            corrected_sd_name,
        } & set(combined.data_vars)
        if conflicts:
            raise ValueError(f"Seed summary variable name conflict(s): {sorted(conflicts)}.")
        # An entry missing in every draw of a seed is a legitimate NaN; a partial NaN would
        # silently change the number of draws behind that seed's mean.
        n_nan = variable.isnull().sum("draw")
        n_partial_draws = int(((n_nan > 0) & (n_nan < variable.sizes["draw"])).sum())
        if n_partial_draws:
            raise ValueError(
                f"{variable_name} has NaN in some but not all draws for {n_partial_draws} seed-entry "
                "combination(s); drop or fill them before combining seeds."
            )
        within_mean = variable.mean("draw")
        additions[within_mean_name] = within_mean
        additions[within_sd_name] = variable.std("draw", ddof=1)
        # Latent axes of independently trained seeds are not aligned (any rotation
        # or sign flip fits equally well), so a between-seed mean/SD of latent
        # coordinates has no meaning; summarise only feature-space variables.
        if {"latent_dim", "latent_u_dim"} & set(variable.dims):
            skipped_latent.append(str(variable_name))
            continue
        # Raw latent densities live on each seed's own latent scale, so they do not average.
        if variable_name in _DENSITY_VARIABLES:
            skipped_density.append(str(variable_name))
            continue
        additions[between_mean_name] = within_mean.mean("training_seed")
        additions[between_sd_name] = within_mean.std("training_seed", ddof=1)
        # Each within-seed mean carries draw noise of variance var_within / D; compute in float64
        # to avoid float32 catastrophic cancellation before subtracting and flooring at 0.
        var_f64 = variable.astype(np.float64)
        within_mean_f64 = var_f64.mean("draw")
        var_between = within_mean_f64.var("training_seed", ddof=1)
        var_within = var_f64.var("draw", ddof=1).mean("training_seed")
        corrected: xr.DataArray = np.sqrt((var_between - var_within / float(variable.sizes["draw"])).clip(min=0.0))  # type: ignore[assignment]
        # With one shared draw stream the seeds' draw noise is correlated, so the subtraction is not valid.
        additions[corrected_sd_name] = corrected.where(not shared_stream)
        if "protein" in within_mean.dims and len(seeds) >= 2:
            prot_coords = within_mean.coords["protein"].values
            rhos = np.full(len(prot_coords), np.nan, dtype=np.float64)
            for p_idx in range(len(prot_coords)):
                slices = [
                    np.asarray(within_mean.isel(training_seed=s_i, protein=p_idx).values, dtype=np.float64).ravel()
                    for s_i in range(len(seeds))
                ]
                pair_r: list[float] = []
                for i in range(len(slices)):
                    for j in range(i + 1, len(slices)):
                        valid = np.isfinite(slices[i]) & np.isfinite(slices[j])
                        if valid.sum() >= 3 and np.std(slices[i][valid]) > 1e-12 and np.std(slices[j][valid]) > 1e-12:
                            pair_r.append(float(spearmanr(slices[i][valid], slices[j][valid]).statistic))
                if pair_r:
                    rhos[p_idx] = float(np.median(pair_r))
            spearman_name = f"{variable_name}_protein_median_spearman"
            if spearman_name not in combined.data_vars and spearman_name not in additions:
                additions[spearman_name] = xr.DataArray(
                    rhos,
                    dims=("protein",),
                    coords={"protein": prot_coords},
                )
            if (
                variable_name in ("foreground_probability", "protein_foreground_probability")
                and "fg_prob_sd" not in combined.data_vars
            ):
                other_dims = tuple(d for d in additions[between_sd_name].dims if d != "protein")
                additions["fg_prob_sd"] = (
                    additions[between_sd_name].mean(other_dims) if other_dims else additions[between_sd_name]
                )
        n_partial = int((within_mean.isnull().any("training_seed") & within_mean.notnull().any("training_seed")).sum())
        if n_partial:
            partial_variables.append(f"{variable_name} ({n_partial})")

    if partial_variables:
        warnings.warn(
            "Some entries are NaN in only some seeds; their between-seed mean and SD use the "
            f"remaining seeds (variable and entry count): {', '.join(partial_variables)}.",
            UserWarning,
            stacklevel=2,
        )
    combined = combined.assign(additions)
    combined.attrs = dict(template.attrs)
    if "in_support" in combined.data_vars:
        in_sup = np.asarray(combined["in_support"].to_numpy(), dtype=np.float64)
        fin_sup = in_sup[np.isfinite(in_sup)]
        combined.attrs["support_fraction"] = float(fin_sup.mean()) if fin_sup.size else float("nan")
    combined.attrs["uncertainty_separation"] = (
        "within-seed posterior draws and between-seed training variation are reported separately and never pooled"
    )
    # Model-estimated library sizes make the context table differ per seed by design.
    hashes = [dataset.attrs.get("context_table_sha256") for dataset in datasets]
    if template.attrs.get("observed_library_estimand") == "posterior_lognormal_mean" and any(hashes):
        combined.attrs["context_table_sha256"] = ",".join(dict.fromkeys(h for h in hashes if h))
    combined.attrs["training_seed_order"] = ",".join(map(str, seeds))
    combined.attrs["between_seed_skipped_latent_variables"] = ",".join(skipped_latent)
    combined.attrs["between_seed_skipped_density_variables"] = ",".join(skipped_density)
    combined.attrs["between_seed_sd_note"] = (
        "<name>_between_seed_sd includes posterior-draw noise; <name>_between_seed_sd_draw_corrected "
        "subtracts mean_over_seeds(within-seed draw variance) / n_draws from the between-seed variance, floored at 0; "
        "it is NaN when seeds share one random_state"
    )
    return combined


def _check_same_cells(index: pd.Index, ref_index: pd.Index, seed: Any, ref_seed: Any) -> None:
    """Raise unless ``index`` holds the cells of ``ref_index``, in any order."""
    if index.equals(ref_index):
        return
    if len(index) != len(ref_index) or not index.isin(ref_index).all() or not ref_index.isin(index).all():
        raise ValueError(
            f"Seed {seed!r} covers other cells than seed {ref_seed!r} "
            f"({int((~index.isin(ref_index)).sum())} not in {ref_seed!r}, "
            f"{int((~ref_index.isin(index)).sum())} missing); decompose the same cells for every seed."
        )


def summarize_protein_seed_stability(
    decompositions_by_seed: Mapping[Any, Mapping[str, pd.DataFrame]],
    *,
    component: str = "native_posterior",
) -> pd.DataFrame:
    """Compute per-protein median pairwise Spearman and foreground-probability SD across seeds.

    Parameters
    ----------
    decompositions_by_seed
        Mapping of training seed to the output of :meth:`~hdprovi.HDProVI.get_protein_noise_decomposition`, on
        the same cells.
    component
        Which table of that output to compare.
    """
    if len(decompositions_by_seed) < 2:
        raise ValueError("summarize_protein_seed_stability requires at least two training seeds.")
    raw_keys = list(decompositions_by_seed.keys())
    if any(isinstance(k, (bool, np.bool_)) for k in raw_keys):
        raise TypeError("Seed keys must not be booleans.")
    try:
        seeds = sorted(raw_keys)
    except TypeError:
        seeds = sorted(raw_keys, key=str)

    resolved_comp = component
    if resolved_comp == "native_posterior" and any("native_posterior" not in decompositions_by_seed[s] for s in seeds):
        if all("native" in decompositions_by_seed[s] for s in seeds):
            warnings.warn(
                "Component 'native_posterior' is absent in one or more seed decompositions; falling back to 'native'.",
                UserWarning,
                stacklevel=2,
            )
            resolved_comp = "native"

    def _require_unique_axes(df: pd.DataFrame, seed: Any, table_name: str) -> None:
        if not df.index.is_unique:
            raise ValueError(f"Seed {seed!r} table {table_name!r} has duplicate cell names in its index.")
        if not df.columns.is_unique:
            raise ValueError(f"Seed {seed!r} table {table_name!r} has duplicate protein names in its columns.")

    first_df = decompositions_by_seed[seeds[0]][resolved_comp]
    _require_unique_axes(first_df, seeds[0], resolved_comp)
    ref_index = first_df.index
    prots = list(first_df.columns)
    if not prots:
        empty = pd.DataFrame(columns=["median_spearman", "fg_prob_sd"])
        empty.index.name = "protein"
        return empty

    aligned_comp: dict[Any, pd.DataFrame] = {seeds[0]: first_df}
    for s in seeds[1:]:
        df_s = decompositions_by_seed[s][resolved_comp]
        _require_unique_axes(df_s, s, resolved_comp)
        if set(df_s.columns) != set(prots):
            raise ValueError(f"Seed {s!r} columns do not match seed {seeds[0]!r}.")
        _check_same_cells(df_s.index, ref_index, s, seeds[0])
        aligned_comp[s] = df_s if df_s.index.equals(ref_index) else df_s.reindex(ref_index)

    has_fg = all("foreground_probability" in decompositions_by_seed[s] for s in seeds)
    aligned_fg: dict[Any, pd.DataFrame] = {}
    if has_fg:
        first_fg = decompositions_by_seed[seeds[0]]["foreground_probability"]
        _require_unique_axes(first_fg, seeds[0], "foreground_probability")
        fg_cols_ref = set(first_fg.columns)
        for s in seeds:
            fg_s = decompositions_by_seed[s]["foreground_probability"]
            _require_unique_axes(fg_s, s, "foreground_probability")
            if set(fg_s.columns) != fg_cols_ref:
                raise ValueError(f"Seed {s!r} 'foreground_probability' columns do not match seed {seeds[0]!r}.")
            _check_same_cells(fg_s.index, ref_index, s, seeds[0])
            aligned_fg[s] = fg_s if fg_s.index.equals(ref_index) else fg_s.reindex(ref_index)

    rows = []
    for prot in prots:
        vecs = [aligned_comp[s][prot].to_numpy(dtype=np.float64) for s in seeds]
        pair_r: list[float] = []
        for i in range(len(vecs)):
            for j in range(i + 1, len(vecs)):
                valid = np.isfinite(vecs[i]) & np.isfinite(vecs[j])
                if valid.sum() >= 3 and np.std(vecs[i][valid]) > 1e-12 and np.std(vecs[j][valid]) > 1e-12:
                    pair_r.append(float(spearmanr(vecs[i][valid], vecs[j][valid]).statistic))
        med_rho = float(np.median(pair_r)) if pair_r else float("nan")
        fg_sd = float("nan")
        if has_fg and all(prot in aligned_fg[s].columns for s in seeds):
            fg_stack = np.stack([aligned_fg[s][prot].to_numpy(dtype=np.float64) for s in seeds], axis=0)
            valid_cols = np.isfinite(fg_stack).sum(axis=0) >= 2
            if valid_cols.any():
                fg_sd = float(np.nanmean(np.nanstd(fg_stack[:, valid_cols], axis=0, ddof=1)))
        rows.append({"protein": prot, "median_spearman": med_rho, "fg_prob_sd": fg_sd})
    return pd.DataFrame(rows).set_index("protein")
