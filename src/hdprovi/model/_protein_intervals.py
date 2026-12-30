"""Per-cell intervals for decontaminated (native) protein counts, pooled across training seeds."""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
import torch
from scvi import REGISTRY_KEYS

from hdprovi.module._components import _move_tensors_to_device

from ._cohort import _as_indices, _loader_order

if TYPE_CHECKING:
    from anndata import AnnData

    from ._hdprovi import HDProVI

#: Draws per seed below which upper/lower quantile tails become noisy (especially at 95% coverage).
MIN_INTERVAL_DRAWS = 100


def _check_quantiles(quantiles: Sequence[float]) -> tuple[float, ...]:
    qs = tuple(float(q) for q in quantiles)
    if not qs or any(not (0.0 < q < 1.0) for q in qs):
        raise ValueError(f"quantiles must lie strictly between 0 and 1; got {quantiles!r}.")
    return qs


@torch.inference_mode()
def _native_count_draws_from_generative(
    module,
    tensors: dict,
    gen_out: dict,
    n_draws: int,
    generator: torch.Generator,
    *,
    native_posterior_mode: Literal["prior_mean", "gamma_poisson"] = "gamma_poisson",
    outlier_bg_prob: float = 0.01,
    estimand: Literal["count", "rate"] = "count",
) -> torch.Tensor:
    """Sample native-count or native-rate draws from pre-evaluated generative outputs."""
    py_ = gen_out["py_"]
    eff = gen_out["per_batch_efficiency"]
    y = tensors[REGISTRY_KEYS.PROTEIN_EXP_KEY].float()
    mu_bg = eff * py_["rate_back"]
    mu_fg_raw = eff * py_["rate_fore"]
    mu_fg = mu_fg_raw.clamp_min(1e-8)
    pos = module._bayes_posterior_positivity(
        y,
        mu_bg,
        mu_fg_raw,
        None,
        py_["r"],
        mixing_logits=py_["mixing"],
        outlier_bg_prob=outlier_bg_prob,
    )
    # Identify flat/unidentifiable biological proteins (mu_fg <= mu_bg + 1e-7) that are not
    # known isotypes or unstained controls; preserve NaN on those entries rather than coercing to 0.
    flat = mu_fg_raw <= (mu_bg + 1e-7)
    is_iso = getattr(module, "isotype_mask", None)
    if is_iso is not None:
        flat = flat & (~is_iso.to(device=flat.device, dtype=torch.bool))
    unst = tensors.get("unstained_mask")
    if unst is not None:
        unst_b = (unst.reshape(-1) > 0.5).to(device=flat.device)
        flat = flat & (~(unst_b.view(1, -1, 1) if flat.ndim == 3 else unst_b.view(-1, 1)))
    pos = torch.nan_to_num(pos, nan=0.0).clamp(0.0, 1.0)
    # Native share of the foreground mean, from the same draw in every noise model:
    # ambient_isotype (A + N + S) - (A + N); ambient and totalvi rate_back * (f - 1).
    rate_fore = py_["rate_fore"].clamp_min(1e-8)
    share = ((py_["rate_fore"] - py_["rate_back"]) / rate_fore).clamp(0.0, 1.0)
    if pos.ndim == 2:  # n_draws == 1 drops the draw axis
        pos, share, mu_fg, flat = pos.unsqueeze(0), share.unsqueeze(0), mu_fg.unsqueeze(0), flat.unsqueeze(0)
    pos, share, flat = (
        pos.expand(n_draws, *y.shape),
        share.expand(n_draws, *y.shape),
        flat.expand(n_draws, *y.shape),
    )
    # Sample on CPU with an explicit generator so results do not depend on the device.
    pos, share, flat_cpu = pos.float().cpu(), share.float().cpu(), flat.cpu()
    counts = y.cpu().round().clamp_min(0.0).expand_as(pos)
    fg = torch.rand(pos.shape, generator=generator) < pos
    if native_posterior_mode == "gamma_poisson":
        theta_cpu = py_["r"].clamp_min(1e-8).expand_as(mu_fg).expand(n_draws, *y.shape).float().cpu()
        seed = int(torch.randint(0, 2**31 - 1, (1,), generator=generator).item())
        rng = np.random.default_rng(seed)
        share_np = share.numpy().astype(np.float64)
        theta_np = theta_cpu.numpy().astype(np.float64)
        p_np = np.where(share_np <= 1e-7, 0.0, np.where(share_np >= 1.0 - 1e-7, 1.0, share_np))
        interior = (share_np > 1e-7) & (share_np < 1.0 - 1e-7)
        if interior.any():
            a_b = np.maximum(theta_np[interior] * share_np[interior], 1e-7)
            b_b = np.maximum(theta_np[interior] * (1.0 - share_np[interior]), 1e-7)
            p_np[interior] = np.clip(rng.beta(a_b, b_b), 0.0, 1.0)
        p_draw = torch.from_numpy(p_np.astype(np.float32))
        if estimand == "rate":
            mu_fg_cpu = mu_fg.expand(n_draws, *y.shape).float().cpu()
            y_safe = y.cpu().clamp_min(0.0).expand_as(pos)
            shape = (theta_cpu + y_safe).numpy()
            inv_scale = (theta_cpu / mu_fg_cpu + 1.0).numpy()
            fg_rate = torch.from_numpy(rng.gamma(shape, scale=1.0 / inv_scale).astype(np.float32))
            native = p_draw * fg_rate
        else:
            native = torch.binomial(counts, p_draw, generator=generator)
    elif estimand == "rate":
        mu_nat = (eff * (py_["rate_fore"] - py_["rate_back"]).clamp_min(0.0)).float().cpu()
        if mu_nat.ndim == 2:
            mu_nat = mu_nat.unsqueeze(0)
        native = mu_nat.expand(n_draws, *y.shape)
    else:
        native = torch.binomial(counts, share, generator=generator)
    draws = torch.where(fg, native, torch.zeros_like(native))
    if flat_cpu.any():
        draws = torch.where(flat_cpu, torch.full_like(draws, float("nan")), draws)
    return draws


@torch.inference_mode()
def _native_count_draws(
    module,
    tensors: dict,
    n_draws: int,
    generator: torch.Generator,
    *,
    native_posterior_mode: Literal["prior_mean", "gamma_poisson"] = "gamma_poisson",
    outlier_bg_prob: float = 0.01,
    estimand: Literal["count", "rate"] = "count",
) -> torch.Tensor:
    """Native-count or native-rate draws ``(n_draws, cells, proteins)`` given observed counts.

    Per draw: ``foreground ~ Bernoulli(P(fg | y))``; if foreground:

    - ``estimand="count"`` (default): splits the observed integer count ``y`` with
      ``Binomial(y, share)`` under ``"prior_mean"`` or exact shared-dispersion
      ``BetaBinomial(y, theta * share, theta * (1 - share))`` under ``"gamma_poisson"``.
    - ``estimand="rate"``: draws the continuous native rate ``p * Gamma(theta + y, theta / mu_fg + 1)``
      with ``p ~ Beta(theta * share, theta * (1 - share))`` under ``"gamma_poisson"``, or the
      prior foreground native mean under ``"prior_mean"``.

    Otherwise the draw is 0. Each draw also redraws the latent variables, so the spread covers
    the per-cell posterior of one fit.
    """
    if native_posterior_mode not in {"prior_mean", "gamma_poisson"}:
        raise ValueError(
            f"native_posterior_mode must be 'prior_mean' or 'gamma_poisson'; got {native_posterior_mode!r}."
        )
    if estimand not in {"count", "rate"}:
        raise ValueError(f"estimand must be 'count' or 'rate'; got {estimand!r}.")
    if not (0.0 <= float(outlier_bg_prob) < 0.5):
        raise ValueError(f"outlier_bg_prob must lie in [0, 0.5); got {outlier_bg_prob!r}.")
    tensors = _move_tensors_to_device(tensors, module.device)
    # Strip unstained_mask during predictive-interval evaluation so unstained calibration
    # controls receive blind predictive intervals rather than forced [0, 0] training labels.
    if "unstained_mask" in tensors:
        tensors = {**tensors, "unstained_mask": torch.zeros_like(tensors["unstained_mask"])}
    inf_out = module.inference(**module._get_inference_input(tensors), n_samples=n_draws)
    with module._skip_rna_decoder():
        gen_out = module.generative(**module._get_generative_input(tensors, inf_out))
    return _native_count_draws_from_generative(
        module,
        tensors,
        gen_out,
        n_draws,
        generator,
        native_posterior_mode=native_posterior_mode,
        outlier_bg_prob=outlier_bg_prob,
        estimand=estimand,
    )


def protein_native_intervals(
    models: HDProVI | Sequence[HDProVI],
    adata: AnnData | None = None,
    indices=None,
    *,
    quantiles: Sequence[float] = (0.025, 0.5, 0.975),
    n_draws: int = MIN_INTERVAL_DRAWS,
    batch_size: int = 256,
    drop_isotypes: bool = True,
    random_state: int = 0,
    estimand: Literal["count", "rate"] = "count",
) -> dict[str, pd.DataFrame]:
    """Quantiles of native protein counts per cell, pooled across training seeds.

    Each model contributes ``n_draws`` draws per cell under the conjugate Gamma-Poisson
    foreground posterior with a 1% heavy-tailed aggregate-contaminant mixture weight.
    The draws of all models are pooled with equal weight before taking quantiles, so the
    interval includes the disagreement between training seeds. Within one fit the posterior
    is far narrower than the error of the native/ambient split, so pass several seeds (3 at
    least, 5 recommended).

    Intervals are not calibrated until checked against control cells with known native = 0
    (:func:`calibrate_protein_intervals`). They cannot correct a bias shared by all seeds.

    Parameters
    ----------
    models
        One trained :class:`~hdprovi.HDProVI` or several fits of the same data and setup that differ
        only in their training seed.
    adata
        Data to evaluate; defaults to the first model's training data. Every model must accept it.
    indices
        Cells to evaluate, as positions in ``adata``. ``None`` uses all cells.
    quantiles
        Quantile levels in (0, 1). The default gives a 95% interval and the median.
    n_draws
        Draws per model and cell. Fewer than 100 makes the 2.5% and 97.5% tails noisy.
    batch_size
        Cells per minibatch. Memory is ``n_models * n_draws * batch_size * n_proteins`` floats.
    drop_isotypes
        Drop isotype controls from the protein columns.
    random_state
        Seed for the latent draws and the count splits.
    estimand
        ``"count"`` (default) returns discrete realized native-count intervals bounded in ``[0, y]``
        compatible with :func:`calibrate_protein_intervals`. ``"rate"`` returns continuous
        underlying native-rate intervals and is rejected by integer-offset
        :func:`calibrate_protein_intervals`.

    Returns
    -------
    dict of DataFrames (cells x proteins)
        ``"q<level>"`` for each quantile (for example ``"q0.025"``), ``"mean"`` (mean discrete
        realized native count given the observed count; it differs from ``native_posterior``,
        which is the continuous conjugate Gamma-Poisson posterior mean rate rather than discrete
        count splits bounded in ``[0, y]``), and
        ``"between_seed_share"``: the share of the pooled draw variance that comes from differences
        between seed means (0 with one model; 1 when ``n_draws=1``, where within-seed variance is
        not defined). Unmeasured or flat/unidentifiable proteins are ``NaN``.
    """
    models = [models] if hasattr(models, "module") else list(models)
    if not models:
        raise ValueError("protein_native_intervals needs at least one model.")
    qs = _check_quantiles(quantiles)
    if isinstance(n_draws, bool) or not isinstance(n_draws, (int, np.integer)) or n_draws < 1:
        raise ValueError(f"n_draws must be an integer >= 1; got {n_draws!r}.")
    if estimand not in {"count", "rate"}:
        raise ValueError(f"estimand must be 'count' or 'rate'; got {estimand!r}.")
    native_posterior_mode: Literal["gamma_poisson"] = "gamma_poisson"
    outlier_bg_prob = 0.01
    for m in models:
        m._check_if_trained(warn=False)
    first = models[0]
    adata = first._validate_anndata(adata)
    indices = _as_indices(adata, indices)
    names = np.asarray(first.adata_manager.get_state_registry(REGISTRY_KEYS.PROTEIN_EXP_KEY).column_names)
    first_mode = getattr(first.module, "protein_noise_model", "totalvi")
    first_iso = tuple(str(x) for x in (getattr(first, "isotype_names", None) or ()))
    available = first._protein_available(adata, indices)

    def _avail_equal(a: np.ndarray | None, b: np.ndarray | None) -> bool:
        if a is None and b is None:
            return True
        if a is None:
            return bool(b.all())
        if b is None:
            return bool(a.all())
        return bool(np.array_equal(a, b))

    for m in models[1:]:
        m._validate_anndata(adata)
        other = np.asarray(m.adata_manager.get_state_registry(REGISTRY_KEYS.PROTEIN_EXP_KEY).column_names)
        if other.shape != names.shape or not (other.astype(str) == names.astype(str)).all():
            raise ValueError("All models must share the same protein panel in the same order.")
        other_mode = getattr(m.module, "protein_noise_model", "totalvi")
        if other_mode != first_mode:
            raise ValueError(
                f"All models must share the same protein_noise_model; got {first_mode!r} vs {other_mode!r}."
            )
        other_iso = tuple(str(x) for x in (getattr(m, "isotype_names", None) or ()))
        if other_iso != first_iso:
            raise ValueError(
                f"All models must share the same isotype_names; got {list(first_iso)!r} vs {list(other_iso)!r}."
            )
        if not _avail_equal(available, m._protein_available(adata, indices)):
            raise ValueError(
                "All models must share identical protein availability masks (_protein_available) on adata."
            )
    keep = np.ones(names.size, dtype=bool)
    if drop_isotypes and getattr(first, "isotype_names", None):
        keep = ~np.isin(names.astype(str), first.isotype_names)

    # Warn if any evaluated cell carries unstained_mask=True (we strip it during evaluation to prevent
    # forced [0, 0] leakage, while reminding the caller that training controls are in-sample).
    first_mgr = first.get_anndata_manager(adata, required=True)
    if "unstained_mask" in first_mgr.data_registry:
        u_all = np.asarray(first_mgr.get_from_registry("unstained_mask"), dtype=np.float32).reshape(-1) > 0.5
        n_unst = int(u_all[indices].sum())
        if n_unst > 0:
            warnings.warn(
                f"{n_unst} evaluated cell(s) have unstained_mask=True; stripping unstained_mask during "
                "protein_native_intervals() so control cells receive blind predictive intervals rather than "
                "forced [0, 0]. Prefer held-out unstained controls not used during training for calibration.",
                UserWarning,
                stacklevel=2,
            )

    loader_indices, inverse = _loader_order(adata, indices)
    loaders = [m._make_data_loader(adata=adata, indices=loader_indices, batch_size=batch_size) for m in models]
    generator = torch.Generator().manual_seed(int(random_state))

    states = [m.module.training for m in models]
    for m in models:
        m.module.eval()
    parts: dict[str, list[np.ndarray]] = {}
    # Latent draws use the global generators: seed them inside fork_rng so the caller's state is kept.
    cuda_ids = sorted({m.module.device.index or 0 for m in models if m.module.device.type == "cuda"})
    try:
        with torch.random.fork_rng(devices=cuda_ids):
            torch.manual_seed(int(random_state))
            for batches in zip(*loaders, strict=True):
                per_model = [
                    _native_count_draws(
                        m.module,
                        t,
                        int(n_draws),
                        generator,
                        native_posterior_mode=native_posterior_mode,
                        outlier_bg_prob=outlier_bg_prob,
                        estimand=estimand,
                    )
                    for m, t in zip(models, batches, strict=True)
                ]
                # numpy quantiles: torch.quantile refuses inputs above 2**24 elements
                pooled = torch.cat(per_model, dim=0).numpy()
                if np.isnan(pooled).any():
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        q_vals = np.nanquantile(pooled, qs, axis=0)
                        mean_val = np.nanmean(pooled, axis=0)
                        total_var = np.nanvar(pooled, axis=0)
                        if len(models) > 1:
                            between = np.nanvar(np.stack([np.nanmean(d.numpy(), axis=0) for d in per_model]), axis=0)
                            share_val = np.divide(between, total_var, out=np.zeros_like(total_var), where=total_var > 0)
                            share_val = np.where(np.isfinite(total_var), share_val, np.nan)
                        else:
                            share_val = np.where(np.isfinite(total_var), 0.0, np.nan)
                    values = dict(zip((f"q{q:g}" for q in qs), q_vals, strict=True))
                    values["mean"] = mean_val
                    values["between_seed_share"] = share_val
                else:
                    values = dict(zip((f"q{q:g}" for q in qs), np.quantile(pooled, qs, axis=0), strict=True))
                    values["mean"] = pooled.mean(axis=0)
                    total_var = pooled.var(axis=0)
                    if len(models) > 1:
                        between = np.stack([d.numpy().mean(axis=0) for d in per_model]).var(axis=0)
                        values["between_seed_share"] = np.divide(
                            between, total_var, out=np.zeros_like(total_var), where=total_var > 0
                        )
                    else:
                        values["between_seed_share"] = np.zeros_like(total_var)
                for key, v in values.items():
                    parts.setdefault(key, []).append(np.asarray(v, dtype=np.float32))
    finally:
        for m, was_training in zip(models, states, strict=True):
            m.module.train(was_training)

    index = adata.obs_names[indices]
    out = {}
    for key, chunks in parts.items():
        arr = np.concatenate(chunks)
        if inverse is not None:
            arr = arr[inverse]
        if available is not None:
            arr = np.where(available, arr, np.nan)
        df = pd.DataFrame(arr[:, keep], index=index, columns=names[keep])
        df.attrs["estimand"] = estimand
        out[key] = df
    return out


def calibrate_protein_intervals(
    intervals: dict[str, pd.DataFrame],
    controls: Sequence | pd.Index | np.ndarray | pd.DataFrame,
    *,
    lower: str = "q0.025",
    upper: str = "q0.975",
    target: float = 0.95,
    tolerance: float = 0.02,
    min_protein_coverage: float = 0.90,
    max_offset: int | None = None,
    per_protein: bool = False,
    observed_counts: Any | None = None,
) -> dict:
    """Calibrate native-count intervals on control cells whose true native count is 0.

    Control cells carry no antibody against the panel, for example unstained cells processed with
    the stained ones and kept out of training. A held-out isotype is not a usable control: in the
    Mulè pilot it was always covered while CD18 in the same cells was covered in 23% of cells.

    With ``per_protein=False`` (default), the smallest integer ``offset`` at which a share
    ``target`` of pooled control entries has a lower bound at or below 0 is chosen and added to
    every protein. With ``per_protein=True``, each protein receives its own finite-sample
    split-conformal integer offset ``offset_p`` (the ``ceil((n_p + 1) * target)`` order statistic
    of control lower bounds, rounded up to an integer), eliminating protein-specific under-coverage
    on pan-positive markers without inflating already-calibrated proteins. Bounds are widened on
    both sides (lower clipped at 0), and when ``observed_counts`` is supplied both bounds are
    clamped into the physically valid ``[0, y]`` count interval.

    Parameters
    ----------
    intervals
        Output of :func:`protein_native_intervals` or
        :meth:`~hdprovi.HDProVI.get_protein_noise_decomposition` with ``quantiles``.
    controls
        Either cell names (index labels of the interval DataFrames) of control cells, where every
        protein has native = 0, or a boolean DataFrame (cells x proteins, aligned by name) marking
        single control entries, for example a protein known to be absent from the sample.
    lower, upper
        Keys of the interval bounds.
    target
        Coverage the control entries must reach.
    tolerance
        Coverage tolerance for ``pooled_within_tolerance``: two-sided ``target +/- tolerance``
        when ``per_protein=False``, and one-sided ``>= target - tolerance`` when
        ``per_protein=True`` (since discrete per-protein offsets naturally achieve coverage
        at or above ``target``).
    min_protein_coverage
        Proteins whose control coverage stays below this are labelled ``"uncalibrated"``.
    max_offset
        Largest offset tried. Defaults to ``20`` when ``per_protein=False`` and ``None``
        (unbounded) when ``per_protein=True`` so high-abundance pan-positive markers are not
        artificially clipped.
    per_protein
        When ``True``, calibrate an independent finite-sample split-conformal integer offset per
        protein instead of a single pooled scalar offset.
    observed_counts
        Optional observed raw protein counts (``DataFrame`` aligned by cell/protein names or
        array matching the interval shape). When supplied, adjusted bounds are clamped to
        ``[0, y]`` (preserving ``NaN`` on unmeasured entries).

    Returns
    -------
    dict
        ``"offset"`` (scalar ``int`` or ``None`` when ``per_protein=False``; nullable ``Int64``
        ``Series`` indexed by protein when ``per_protein=True``), ``"pooled_coverage"``,
        ``"pooled_within_tolerance"`` (bool), ``"proteins"`` (DataFrame with ``coverage`` and
        ``status`` per protein, plus ``offset`` when ``per_protein=True``: ``"calibrated"``,
        ``"uncalibrated"`` or ``"no controls"``), and ``"lower"`` / ``"upper"`` (adjusted bounds
        for all cells; uncalibrated proteins keep their values but are listed in ``"proteins"``).
    """
    # Auto-detect get_protein_noise_decomposition(..., quantiles=...) keys ("native_count_q...")
    if lower not in intervals and f"native_count_{lower}" in intervals:
        lower = f"native_count_{lower}"
    if upper not in intervals and f"native_count_{upper}" in intervals:
        upper = f"native_count_{upper}"
    for key in (lower, upper):
        if key not in intervals:
            raise KeyError(f"intervals has no {key!r}; available: {sorted(intervals)}.")
    for key in (lower, upper):
        est = intervals[key].attrs.get("estimand")
        if est not in (None, "count"):
            raise ValueError(
                "calibrate_protein_intervals calibrates discrete count intervals (estimand='count') with integer "
                f"count offsets; got {key!r} with estimand={est!r}. Recompute with estimand='count' and "
                "size_factor=None."
            )
    if not (0.0 < target < 1.0):
        raise ValueError(f"target must lie strictly between 0 and 1; got {target!r}.")
    if max_offset is not None and (
        isinstance(max_offset, bool) or not isinstance(max_offset, (int, np.integer)) or int(max_offset) < 0
    ):
        raise ValueError(f"max_offset must be None or a non-negative integer; got {max_offset!r}.")
    resolved_max_offset: int | None = (20 if not per_protein else None) if max_offset is None else int(max_offset)

    lo, hi = intervals[lower], intervals[upper]
    if not lo.index.is_unique or not hi.index.is_unique:
        raise ValueError("The intervals have duplicate cell names; make obs_names unique first.")
    if not lo.columns.is_unique or not hi.columns.is_unique:
        raise ValueError("The intervals have duplicate protein names; make protein columns unique first.")
    if not (lo.index.equals(hi.index) and lo.columns.equals(hi.columns)):
        if set(lo.index) != set(hi.index) or set(lo.columns) != set(hi.columns):
            raise ValueError("lower and upper interval DataFrames must contain the same cells and proteins.")
        hi = hi.reindex(index=lo.index, columns=lo.columns)
    lo_vals = lo.to_numpy(dtype=float)
    hi_vals = hi.to_numpy(dtype=float)
    both_fin = np.isfinite(lo_vals) & np.isfinite(hi_vals)
    if bool((lo_vals[both_fin] > hi_vals[both_fin] + 1e-9).any()):
        raise ValueError("lower interval bounds exceed upper interval bounds on one or more entries.")

    if isinstance(controls, pd.DataFrame):
        if not all(pd.api.types.is_bool_dtype(dt) for dt in controls.dtypes):
            raise TypeError("DataFrame controls must have boolean dtype on all columns (e.g. controls.astype(bool)).")
        mask = controls.reindex(index=lo.index, columns=lo.columns)
        if mask.isna().to_numpy().any():
            raise KeyError("controls must cover every cell and protein of the intervals (one name-aligned bool table).")
        mask = mask.to_numpy(bool)
    else:
        names = pd.Index(controls)
        missing = names.difference(lo.index)
        if len(missing):
            raise KeyError(f"{len(missing)} control cells are not in the intervals, e.g. {list(missing[:3])}.")
        mask = np.zeros(lo.shape, dtype=bool)
        mask[lo.index.get_indexer(names)] = True

    obs_cap: np.ndarray | None = None
    if observed_counts is not None:
        if isinstance(observed_counts, pd.DataFrame):
            obs_df = observed_counts.reindex(index=lo.index, columns=lo.columns)
            obs_arr = obs_df.to_numpy(dtype=float)
            finite_iv = np.isfinite(lo_vals) | np.isfinite(hi_vals)
            if (finite_iv & ~np.isfinite(obs_arr)).any():
                raise KeyError("observed_counts must cover every measured cell and protein of the intervals.")
        else:
            obs_arr = np.asarray(observed_counts, dtype=float)
            if obs_arr.shape != lo.shape:
                raise ValueError(f"observed_counts shape {obs_arr.shape} does not match interval shape {lo.shape}.")
            finite_iv = np.isfinite(lo_vals) | np.isfinite(hi_vals)
            if (finite_iv & ~np.isfinite(obs_arr)).any():
                raise ValueError("observed_counts contains non-finite values on measured entries.")
        finite_obs = obs_arr[np.isfinite(obs_arr)]
        if finite_obs.size and (finite_obs < 0.0).any():
            raise ValueError("observed_counts must be non-negative.")
        obs_cap = np.where(np.isfinite(obs_arr), obs_arr, np.inf)

    ctrl_lo = np.where(mask, lo_vals, np.nan)
    ctrl_hi = np.where(mask, hi_vals, np.nan)
    measured = np.isfinite(ctrl_lo)
    if not measured.any():
        raise ValueError("controls select no measured entry.")
    # Guard against forced-zero [0, 0] control intervals (e.g. unstained_mask label leakage from decomposition).
    ctrl_hi_meas = ctrl_hi[measured]
    if (
        np.isfinite(ctrl_hi_meas).all()
        and bool((ctrl_lo[measured] == 0.0).all())
        and bool((ctrl_hi_meas == 0.0).all())
        and (obs_cap is None or bool((obs_cap[measured] > 0.0).any()))
    ):
        raise ValueError(
            "All control entries have collapsed [0, 0] intervals (lower == 0 and upper == 0), indicating "
            "unstained_mask label leakage rather than blind predictive intervals. Compute intervals with "
            "protein_native_intervals() (which strips unstained_mask) on held-out control cells."
        )

    if per_protein:
        if observed_counts is None:
            warnings.warn(
                "calibrate_protein_intervals(..., per_protein=True) called without observed_counts: "
                "adjusted upper bounds (hi + offset_p) are uncapped and may exceed observed counts y, "
                "and split-conformal coverage is evaluated on N=0 (native=0) controls only. "
                "Pass observed_counts to clamp adjusted bounds to [0, y].",
                UserWarning,
                stacklevel=2,
            )
        n_prots = lo.shape[1]
        offsets_list: list[Any] = []
        used_vec = np.zeros(n_prots, dtype=np.float64)
        per_protein_cov = np.full(n_prots, np.nan, dtype=np.float64)
        status_list: list[str] = []
        any_uncalibrated = False
        insufficient_prots: list[tuple[str, int]] = []
        min_req_controls = int(math.ceil(float(target) / (1.0 - float(target))))
        for j in range(n_prots):
            m_j = measured[:, j]
            n_p = int(m_j.sum())
            if n_p == 0:
                offsets_list.append(pd.NA)
                status_list.append("no controls")
                continue
            s_j = np.sort(ctrl_lo[m_j, j])
            # Exact finite-sample split-conformal rank: ceil((n_p + 1) * target) must not exceed n_p.
            k_rank = int(math.ceil((n_p + 1) * float(target)))
            if k_rank > n_p:
                offsets_list.append(pd.NA)
                used_vec[j] = 0.0
                any_uncalibrated = True
                per_protein_cov[j] = float(np.mean(s_j <= 0.0))
                status_list.append("uncalibrated")
                insufficient_prots.append((str(lo.columns[j]), n_p))
                continue
            q_val = float(s_j[k_rank - 1])
            a_p = max(0, int(math.ceil(q_val)))
            if resolved_max_offset is not None and a_p > resolved_max_offset:
                offsets_list.append(pd.NA)
                used_vec[j] = 0.0
                any_uncalibrated = True
                per_protein_cov[j] = float(np.mean(s_j <= 0.0))
                status_list.append("uncalibrated")
            else:
                offsets_list.append(a_p)
                used_vec[j] = float(a_p)
                cov_j = float(np.mean((s_j - a_p) <= 0.0))
                per_protein_cov[j] = cov_j
                status_list.append("calibrated" if cov_j >= min_protein_coverage else "uncalibrated")
        if insufficient_prots:
            shown = ", ".join(f"{p!r} (n={n})" for p, n in insufficient_prots[:5])
            more = f" and {len(insufficient_prots) - 5} more" if len(insufficient_prots) > 5 else ""
            warnings.warn(
                f"Split-conformal calibration at target={target:g} requires at least {min_req_controls} "
                f"control cells per protein (ceil((n+1)*target) <= n); marked uncalibrated for {shown}{more}.",
                UserWarning,
                stacklevel=2,
            )
        covered = np.where(measured, (ctrl_lo - used_vec[None, :]) <= 0.0, np.nan)
        pooled = float(np.nanmean(covered))
        offset_out: Any = pd.Series(offsets_list, index=lo.columns, dtype="Int64")
        proteins = pd.DataFrame(
            {"offset": offset_out, "coverage": per_protein_cov, "status": status_list},
            index=lo.columns,
        )
        within_tol = (not any_uncalibrated) and (pooled >= target - tolerance)
        used_shift = pd.Series(used_vec, index=lo.columns)
        adj_lo = lo.sub(used_shift, axis=1).clip(lower=0.0)
        adj_hi = hi.add(used_shift, axis=1)
    else:
        # Truth is 0 on controls and upper bounds are >= 0, so coverage depends on the lower bound only.
        offset: int | None = None
        cap = (
            int(resolved_max_offset)
            if resolved_max_offset is not None
            else max(0, int(math.ceil(float(np.nanmax(ctrl_lo)))))
        )
        for a in range(cap + 1):
            covered = (ctrl_lo - a) <= 0
            if covered[measured].mean() >= target:
                offset = a
                break
        used = 0 if offset is None else offset
        covered = np.where(measured, (ctrl_lo - used) <= 0, np.nan)
        pooled = float(np.nanmean(covered))
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # proteins without control entries give NaN
            per_protein_cov = np.nanmean(covered, axis=0)
        status = np.where(
            np.isnan(per_protein_cov),
            "no controls",
            np.where(per_protein_cov >= min_protein_coverage, "calibrated", "uncalibrated"),
        )
        if offset is None:
            status[status == "calibrated"] = "uncalibrated"
        offset_out = offset
        proteins = pd.DataFrame({"coverage": per_protein_cov, "status": status}, index=lo.columns)
        if offset is None:
            within_tol = False
        elif offset == 0 and not bool((status == "uncalibrated").any()):
            # Already calibrated at offset=0 with every controlled protein calibrated: allow conservative coverage.
            within_tol = pooled >= target - tolerance
        else:
            within_tol = abs(pooled - target) <= tolerance
        adj_lo = (lo - used).clip(lower=0.0)
        adj_hi = hi + used

    if obs_cap is not None:
        lo_arr = adj_lo.to_numpy(dtype=float)
        hi_arr = adj_hi.to_numpy(dtype=float)
        adj_lo = pd.DataFrame(
            np.where(np.isfinite(lo_arr), np.minimum(lo_arr, obs_cap), np.nan),
            index=lo.index,
            columns=lo.columns,
        )
        adj_hi = pd.DataFrame(
            np.where(np.isfinite(hi_arr), np.minimum(hi_arr, obs_cap), np.nan),
            index=hi.index,
            columns=hi.columns,
        )

    return {
        "offset": offset_out,
        "pooled_coverage": pooled,
        "pooled_within_tolerance": within_tol,
        "proteins": proteins,
        "lower": adj_lo,
        "upper": adj_hi,
    }
