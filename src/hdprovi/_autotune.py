"""Hyperparameter search for HDProVI through scvi-tools autotune."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .model._hdprovi import HDProVI

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from typing import Any, Literal

    from anndata import AnnData
    from mudata import MuData

    from .preprocessing._ambient import AmbientProfile

GUARD_METRICS = ("residual_active_units", "residual_share")


def run_autotune(
    adata: AnnData | MuData,
    metrics: str | list[str],
    mode: Literal["min", "max"],
    search_space: dict[str, dict[str, Any]],
    num_samples: int,
    *,
    protein_noise_model: str | None = None,
    ambient_profile: AmbientProfile | Mapping[Any, AmbientProfile] | None = None,
    isotype_names: Sequence[str] | None = None,
    measured_proteins_by_sample: Mapping[Any, Sequence[str]] | None = None,
    **kwargs,
) -> Any:  # scvi.autotune.AutotuneExperiment; not imported for typing, it needs ray
    """Run a hyperparameter sweep of :class:`~hdprovi.HDProVI`.

    A thin wrapper of :func:`scvi.autotune.run_autotune` with ``model_cls=HDProVI``.
    Supports both :class:`~anndata.AnnData` (via :meth:`~hdprovi.HDProVI.setup_anndata`)
    and :class:`~mudata.MuData` (via :meth:`~hdprovi.HDProVI.setup_mudata`), and forwards
    ``sample_key``, per-sample/lane ``ambient_profile``, ``isotype_names``, and
    ``measured_proteins_by_sample`` into ``search_space["model_params"]``.

    When the primary metric is a logged Lightning metric (ending in ``_validation`` or
    ``_train``), it also reports ``residual_active_units`` and ``residual_share`` for the
    same stage to flag trials whose donor residual ``eps`` may have collapsed.

    A scib-metrics target goes through scvi-tools' own scib callback, with two upstream
    limits: it passes a zero ``X`` to the scib benchmarker, so pass ``solver="randomized"``
    (ARPACK fails on it), and the reported score pools the latent of every epoch.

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

    metrics = [metrics] if isinstance(metrics, str) else list(metrics)
    if not metrics:
        raise ValueError("metrics must contain at least one metric name.")
    stage = next((s for s in ("validation", "train") if metrics[0].endswith(f"_{s}")), None)
    if stage is not None:
        metrics += [f"{g}_{stage}" for g in GUARD_METRICS if f"{g}_{stage}" not in metrics]

    return scvi.autotune.run_autotune(HDProVI, adata, metrics, mode, search_space, num_samples, **kwargs)
