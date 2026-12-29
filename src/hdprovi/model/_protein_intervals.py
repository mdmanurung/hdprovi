"""Per-cell intervals for decontaminated (native) protein counts, pooled across training seeds.

Design and evidence: ``experiments/2026-12-22-protein-uncertainty/pilot/NOTES.md`` in the repository.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd
import torch
from scvi import REGISTRY_KEYS

from ._cohort import _as_indices, _loader_order

if TYPE_CHECKING:
    from anndata import AnnData

    from ._hdprovi import HDProVI

#: Draws per seed below which interval tails are noisy (pilot: 25 draws lost 4-9 points of coverage at 95%).
MIN_INTERVAL_DRAWS = 100


def _check_quantiles(quantiles: Sequence[float]) -> tuple[float, ...]:
    qs = tuple(float(q) for q in quantiles)
    if not qs or any(not (0.0 < q < 1.0) for q in qs):
        raise ValueError(f"quantiles must lie strictly between 0 and 1; got {quantiles!r}.")
    return qs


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
    tensors = {k: v.to(module.device) if isinstance(v, torch.Tensor) else v for k, v in tensors.items()}
    inf_out = module.inference(**module._get_inference_input(tensors), n_samples=n_draws)
    gen_out = module.generative(**module._get_generative_input(tensors, inf_out))
    py_ = gen_out["py_"]
    eff = gen_out["per_batch_efficiency"]
    y = tensors[REGISTRY_KEYS.PROTEIN_EXP_KEY].float()
    mu_fg = (eff * py_["rate_fore"]).clamp_min(1e-8)
    pos = module._bayes_posterior_positivity(
        y,
        eff * py_["rate_back"],
        eff * py_["rate_fore"],
        None,
        py_["r"],
        mixing_logits=py_["mixing"],
        outlier_bg_prob=outlier_bg_prob,
    )
    pos = torch.nan_to_num(pos, nan=0.0).clamp(0.0, 1.0)
    # Native share of the foreground mean, from the same draw in every noise model:
    # ambient_isotype (A + N + S) - (A + N); ambient and totalvi rate_back * (f - 1).
    rate_fore = py_["rate_fore"].clamp_min(1e-8)
    share = ((py_["rate_fore"] - py_["rate_back"]) / rate_fore).clamp(0.0, 1.0)
    if pos.ndim == 2:  # n_draws == 1 drops the draw axis
        pos, share, mu_fg = pos.unsqueeze(0), share.unsqueeze(0), mu_fg.unsqueeze(0)
    pos, share = pos.expand(n_draws, *y.shape), share.expand(n_draws, *y.shape)
    # Sample on CPU with an explicit generator so results do not depend on the device.
    pos, share = pos.float().cpu(), share.float().cpu()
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
            g1 = rng.gamma(a_b, scale=1.0)
            g2 = rng.gamma(b_b, scale=1.0)
            tot = g1 + g2
            p_int = np.divide(g1, tot, out=share_np[interior].copy(), where=tot > 0.0)
            p_np[interior] = np.clip(p_int, 0.0, 1.0)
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
    return torch.where(fg, native, torch.zeros_like(native))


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
    native_posterior_mode: Literal["prior_mean", "gamma_poisson"] = "gamma_poisson",
    outlier_bg_prob: float = 0.01,
    estimand: Literal["count", "rate"] = "count",
) -> dict[str, pd.DataFrame]:
    """Quantiles of native protein counts per cell, pooled across training seeds.

    Each model contributes ``n_draws`` draws per cell (see ``_native_count_draws``). The draws of
    all models are pooled with equal weight before taking quantiles, so the interval includes the
    disagreement between training seeds. Within one fit the posterior is far narrower than the
    error of the native/ambient split, so pass several seeds (3 at least, 5 recommended).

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
    native_posterior_mode
        ``"gamma_poisson"`` (default) uses the exact shared-dispersion
        ``BetaBinomial(y, theta * share, theta * (1 - share))`` count split for ``estimand="count"``,
        or ``p * Gamma(theta + y, theta / mu_fg + 1)`` with
        ``p ~ Beta(theta * share, theta * (1 - share))`` for ``estimand="rate"``. ``"prior_mean"``
        uses ``Binomial(y, share)`` for ``estimand="count"`` or the prior foreground native mean for
        ``estimand="rate"``.
    outlier_bg_prob
        Probability weight in ``[0, 0.5)`` for a heavy-tailed aggregate-contaminant component
        mixed into the background likelihood of ``P(fg | y)`` (default ``0.01``).
    estimand
        ``"count"`` (default) returns discrete realized native-count intervals bounded in ``[0, y]``
        compatible with :func:`calibrate_protein_intervals`. ``"rate"`` returns continuous
        underlying native-rate intervals and is rejected by integer-offset
        :func:`calibrate_protein_intervals`.

    Returns
    -------
    dict of DataFrames (cells x proteins)
        ``"q<level>"`` for each quantile (for example ``"q0.025"``), ``"mean"`` (mean native count
        given the observed count; it differs from ``native_posterior``, which is
        P(fg | y) x the model's native mean and does not split the observed count), and
        ``"between_seed_share"``: the share of the pooled draw variance that comes from differences
        between seed means (0 with one model; 1 when ``n_draws=1``, where within-seed variance is
        not defined). Unmeasured proteins are ``NaN``.
    """
    models = [models] if hasattr(models, "module") else list(models)
    if not models:
        raise ValueError("protein_native_intervals needs at least one model.")
    qs = _check_quantiles(quantiles)
    if isinstance(n_draws, bool) or not isinstance(n_draws, (int, np.integer)) or n_draws < 1:
        raise ValueError(f"n_draws must be an integer >= 1; got {n_draws!r}.")
    if native_posterior_mode not in {"prior_mean", "gamma_poisson"}:
        raise ValueError(
            f"native_posterior_mode must be 'prior_mean' or 'gamma_poisson'; got {native_posterior_mode!r}."
        )
    if estimand not in {"count", "rate"}:
        raise ValueError(f"estimand must be 'count' or 'rate'; got {estimand!r}.")
    if not (0.0 <= float(outlier_bg_prob) < 0.5):
        raise ValueError(f"outlier_bg_prob must lie in [0, 0.5); got {outlier_bg_prob!r}.")
    for m in models:
        m._check_if_trained(warn=False)
    first = models[0]
    adata = first._validate_anndata(adata)
    names = np.asarray(first.adata_manager.get_state_registry(REGISTRY_KEYS.PROTEIN_EXP_KEY).column_names)
    for m in models[1:]:
        m._validate_anndata(adata)
        other = np.asarray(m.adata_manager.get_state_registry(REGISTRY_KEYS.PROTEIN_EXP_KEY).column_names)
        if other.shape != names.shape or not (other.astype(str) == names.astype(str)).all():
            raise ValueError("All models must share the same protein panel in the same order.")
    keep = np.ones(names.size, dtype=bool)
    if drop_isotypes and getattr(first, "isotype_names", None):
        keep = ~np.isin(names.astype(str), first.isotype_names)

    indices = _as_indices(adata, indices)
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

    available = first._protein_available(adata, indices)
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
    max_offset: int = 20,
) -> dict:
    """Calibrate native-count intervals on control cells whose true native count is 0.

    Control cells carry no antibody against the panel, for example unstained cells processed with
    the stained ones and kept out of training. A held-out isotype is not a usable control: in the
    Mulè pilot it was always covered while CD18 in the same cells was covered in 23% of cells.

    The smallest integer ``offset`` at which a share ``target`` of control entries has a lower bound
    at or below 0 is chosen. Bounds are then widened by ``offset`` on both sides (lower clipped at 0).
    In simulations this carried 95% coverage over to cells with real signal. It cannot fix a bias
    specific to one protein, so each protein is checked on its own.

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
        Pooled control coverage must lie within ``target +/- tolerance`` after the offset.
    min_protein_coverage
        Proteins whose control coverage stays below this are labelled ``"uncalibrated"``.
    max_offset
        Largest offset tried.

    Returns
    -------
    dict
        ``"offset"`` (int or ``None`` if no offset up to ``max_offset`` reaches ``target``),
        ``"pooled_coverage"``, ``"pooled_within_tolerance"`` (bool), ``"proteins"`` (DataFrame with
        ``coverage`` and ``status`` per protein: ``"calibrated"``, ``"uncalibrated"`` or
        ``"no controls"``), and ``"lower"`` / ``"upper"`` (adjusted bounds for
        all cells; uncalibrated proteins keep their values but are listed in ``"proteins"``).
    """
    for key in (lower, upper):
        if key not in intervals:
            raise KeyError(f"intervals has no {key!r}; available: {sorted(intervals)}.")
    if intervals[lower].attrs.get("estimand") == "rate" or intervals[upper].attrs.get("estimand") == "rate":
        raise ValueError(
            "calibrate_protein_intervals calibrates discrete count intervals (estimand='count') with integer "
            "count offsets; recompute protein_native_intervals(..., estimand='count')."
        )
    if not (0.0 < target < 1.0):
        raise ValueError(f"target must lie strictly between 0 and 1; got {target!r}.")
    lo, hi = intervals[lower], intervals[upper]
    if not lo.index.is_unique:
        raise ValueError("The intervals have duplicate cell names; make obs_names unique first.")
    if isinstance(controls, pd.DataFrame):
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
    ctrl_lo = np.where(mask, lo.to_numpy(float), np.nan)
    measured = np.isfinite(ctrl_lo)
    if not measured.any():
        raise ValueError("controls select no measured entry.")

    # Truth is 0 on controls and upper bounds are >= 0, so coverage depends on the lower bound only.
    offset = None
    for a in range(int(max_offset) + 1):
        covered = (ctrl_lo - a) <= 0
        if covered[measured].mean() >= target:
            offset = a
            break
    used = 0 if offset is None else offset
    covered = np.where(measured, (ctrl_lo - used) <= 0, np.nan)
    pooled = float(np.nanmean(covered))
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # proteins without control entries give NaN
        per_protein = np.nanmean(covered, axis=0)
    status = np.where(
        np.isnan(per_protein),
        "no controls",
        np.where(per_protein >= min_protein_coverage, "calibrated", "uncalibrated"),
    )
    if offset is None:
        status[status == "calibrated"] = "uncalibrated"
    proteins = pd.DataFrame({"coverage": per_protein, "status": status}, index=lo.columns)
    return {
        "offset": offset,
        "pooled_coverage": pooled,
        "pooled_within_tolerance": offset is not None and abs(pooled - target) <= tolerance,
        "proteins": proteins,
        "lower": (lo - used).clip(lower=0.0),
        "upper": hi + used,
    }
