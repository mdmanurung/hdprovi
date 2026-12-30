"""Hyperparameter search for HDProVI through scvi-tools autotune."""

from __future__ import annotations

import importlib.util
import warnings
from typing import TYPE_CHECKING

import numpy as np

from .model._hdprovi import HDProVI, _reference_schedule

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from typing import Any, Literal

    from anndata import AnnData
    from mudata import MuData

    from .preprocessing._ambient import AmbientProfile
    from .preprocessing._rna_ambient import RnaAmbientProfile

GUARD_METRICS = ("residual_active_units", "residual_share")


def _resolve_kl_warmup_epochs(train_params: Mapping[str, Any]) -> int | None:
    """Resolve scalar KL warm-up epoch length from ``train_params`` when statically known."""
    n_ep_kw = train_params.get("n_epochs_kl_warmup")
    if isinstance(n_ep_kw, (int, np.integer)) and not isinstance(n_ep_kw, bool):
        return int(n_ep_kw) if int(n_ep_kw) > 0 else None
    if n_ep_kw is not None or train_params.get("n_steps_kl_warmup") is not None:
        return None
    max_ep = train_params.get("max_epochs")
    if max_ep is not None and not (isinstance(max_ep, (int, np.integer)) and not isinstance(max_ep, bool)):
        return None
    _, warmup = _reference_schedule(None if max_ep is None else int(max_ep), None, None)
    return warmup


def run_autotune(
    adata: AnnData | MuData,
    metrics: str | list[str],
    mode: Literal["min", "max"],
    search_space: dict[str, dict[str, Any]],
    num_samples: int,
    *,
    protein_noise_model: str | None = None,
    ambient_profile: AmbientProfile | Mapping[Any, AmbientProfile] | None = None,
    rna_ambient_profile: RnaAmbientProfile | None = None,
    isotype_names: Sequence[str] | None = None,
    measured_proteins_by_sample: Mapping[Any, Sequence[str]] | None = None,
    **kwargs,
) -> Any:  # scvi.autotune.AutotuneExperiment; not imported for typing, it needs ray
    """Run a hyperparameter sweep of :class:`~hdprovi.HDProVI`.

    A thin wrapper of :func:`scvi.autotune.run_autotune` with ``model_cls=HDProVI``.
    Supports both :class:`~anndata.AnnData` (via :meth:`~hdprovi.HDProVI.setup_anndata`)
    and :class:`~mudata.MuData` (via :meth:`~hdprovi.HDProVI.setup_mudata`), and forwards
    ``sample_key``, per-sample/lane ``ambient_profile``, ``rna_ambient_profile``,
    ``isotype_names``, and ``measured_proteins_by_sample`` into
    ``search_space["model_params"]``.

    When the primary metric is a logged Lightning metric (ending in ``_validation`` or
    ``_train``), it also reports ``residual_active_units`` and ``residual_share`` for the
    same stage to flag trials whose donor residual ``eps`` may have collapsed.

    A scib-metrics target goes through scvi-tools' own scib callback, scoring the
    donor-invariant cell-state representation ``u`` (emitted as ``"z"`` in the autotune
    payload), with two upstream limits: it passes a zero ``X`` to the scib benchmarker,
    so pass ``solver="randomized"`` (ARPACK fails on it), and the reported score pools
    the latent of every epoch.

    Needs the optional extra: ``pip install "hdprovi[autotune]"``.

    Parameters
    ----------
    adata
        ``AnnData`` or ``MuData`` set up with ``setup_anndata`` / ``setup_mudata``.
    metrics
        Metric or metrics to track; the first is optimised.
    mode
        ``"min"`` or ``"max"`` for the first metric.
    search_space
        ``{"model_params": {...}, "train_params": {...}}`` as in scvi-tools.
    num_samples
        Number of configurations to sample.
    protein_noise_model
        Optional fixed ``protein_noise_model`` forwarded into ``model_params``.
    ambient_profile
        Optional :class:`~hdprovi.AmbientProfile` (per-sample, per-lane, or 1D) forwarded
        into ``model_params`` so every Ray worker receives the exact empty-droplet prior.
    rna_ambient_profile
        Optional :class:`~hdprovi.RnaAmbientProfile` forwarded into ``model_params`` so
        every Ray worker activates the same RNA ambient mixture prior.
    isotype_names
        Optional isotype control feature names forwarded into ``model_params``.
    measured_proteins_by_sample
        Optional sample-level protein panel mapping forwarded into ``model_params``.
    **kwargs
        Passed to :func:`scvi.autotune.run_autotune` (scheduler, searcher, seed,
        resources, logging_dir and the rest), with its defaults.

    Returns
    -------
    The :class:`~scvi.autotune.AutotuneExperiment`; its ``result_grid`` holds the trials.
    """
    import scvi.autotune

    if (
        hasattr(adata, "mod")
        and importlib.util.find_spec("muon") is None
        and getattr(scvi.autotune.run_autotune, "__module__", "").startswith("scvi.autotune")
    ):
        raise ImportError(
            "MuData hyperparameter tuning via scvi.autotune requires 'muon' "
            "(scvi.autotune.AutotuneExperiment imports muon for MuData inputs). "
            "Install it with `pip install muon` or pass an AnnData object."
        )

    manager = HDProVI._get_most_recent_anndata_manager(adata, required=True)
    sample_key = manager.registry["setup_args"]["sample_key"]
    model_params = dict(search_space.get("model_params", {}))
    if model_params.setdefault("sample_key", sample_key) != sample_key:
        raise ValueError(
            f"model_params sample_key={model_params['sample_key']!r} differs from the "
            f"sample_key registered in setup_anndata/setup_mudata ({sample_key!r})."
        )

    for key, val in (
        ("protein_noise_model", protein_noise_model),
        ("ambient_profile", ambient_profile),
        ("rna_ambient_profile", rna_ambient_profile),
        ("isotype_names", None if isotype_names is None else list(isotype_names)),
        (
            "measured_proteins_by_sample",
            None
            if measured_proteins_by_sample is None
            else {str(k): [str(p) for p in v] for k, v in measured_proteins_by_sample.items()},
        ),
    ):
        if val is not None:
            if key in model_params and model_params[key] != val:
                raise ValueError(f"Conflicting values for {key!r} in run_autotune() kwarg and search_space.")
            model_params[key] = val

    search_space = {**search_space, "model_params": model_params}

    scheduler = kwargs.get("scheduler", "asha")
    if scheduler == "asha":
        sched_kw = kwargs.get("scheduler_kwargs") or {}
        grace_period = sched_kw.get("grace_period", 1)
        max_t = sched_kw.get("max_t", 100)
        train_params = search_space.get("train_params") or {}
        kl_warmup = _resolve_kl_warmup_epochs(train_params)
        gp_num = (
            float(grace_period)
            if isinstance(grace_period, (int, float, np.integer, np.floating)) and not isinstance(grace_period, bool)
            else None
        )
        max_t_num = (
            float(max_t)
            if isinstance(max_t, (int, float, np.integer, np.floating)) and not isinstance(max_t, bool)
            else None
        )
        if gp_num is not None and max_t_num is not None and gp_num >= max_t_num:
            warnings.warn(
                f"ASHA scheduler grace_period={grace_period} is >= max_t={max_t} (scvi-tools defaults "
                "max_t=100): ASHA requires grace_period < max_t (or performs no early pruning). "
                "Increase max_t in scheduler_kwargs (e.g. matching max_epochs) or pass scheduler='fifo'.",
                UserWarning,
                stacklevel=2,
            )
        if kl_warmup is not None and gp_num is not None and gp_num < float(kl_warmup):
            if max_t_num is not None and float(kl_warmup) >= max_t_num:
                max_ep = train_params.get("max_epochs")
                suggested_max_t = (
                    int(max_ep)
                    if isinstance(max_ep, (int, np.integer))
                    and not isinstance(max_ep, bool)
                    and int(max_ep) > kl_warmup
                    else max(int(kl_warmup) + 50, int(max_t_num) + 1)
                )
                hint = (
                    f"Pass scheduler_kwargs={{'grace_period': {kl_warmup}, 'max_t': {suggested_max_t}}} "
                    "or scheduler='fifo'."
                )
            else:
                hint = f"Pass scheduler_kwargs={{'grace_period': {kl_warmup}}} or scheduler='fifo'."
            warnings.warn(
                f"ASHA scheduler grace_period={grace_period} is smaller than KL warm-up ({kl_warmup} epochs): "
                "trials may be pruned while kl_weight < 1.0 before the u/eps priors finish warming up. "
                f"{hint}",
                UserWarning,
                stacklevel=2,
            )

    metrics = [metrics] if isinstance(metrics, str) else list(metrics)
    if not metrics:
        raise ValueError("metrics must contain at least one metric name.")
    stage = next((s for s in ("validation", "train") if metrics[0].endswith(f"_{s}")), None)
    if stage is not None:
        metrics += [f"{g}_{stage}" for g in GUARD_METRICS if f"{g}_{stage}" not in metrics]

    return scvi.autotune.run_autotune(HDProVI, adata, metrics, mode, search_space, num_samples, **kwargs)
