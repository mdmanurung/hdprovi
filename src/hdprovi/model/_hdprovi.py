"""HDProVI — TotalVI with per-donor hierarchical latent space."""

from __future__ import annotations

import hashlib
import inspect
import logging
import math
import warnings
import weakref
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import torch
import xarray as xr
from scvi import REGISTRY_KEYS, settings
from scvi.data import AnnDataManager, fields
from scvi.data._utils import _check_if_view
from scvi.model._totalvi import TOTALVI
from scvi.model._utils import _get_var_names_from_manager, get_max_epochs_heuristic
from scvi.model.base._save_load import _load_saved_files
from scvi.module._constants import MODULE_KEYS
from scvi.utils import setup_anndata_dsp
from tqdm import tqdm

from hdprovi._contracts import (
    authoritative_protein_names,
    ordered_indices_sha256,
    resolve_u_prior,
    resolve_u_prior_supervision,
    take_matrix_rows,
    validate_anndata_counts,
    validate_count_matrix,
    validate_sample_metadata,
)
from hdprovi._contracts import validate_count_matrix as _validate_count_matrix
from hdprovi._exceptions import (
    AmbientProfileError,
    CheckpointMigrationError,
    FeatureMismatchError,
    MaskConfigurationError,
)
from hdprovi.module._hdprovae import HDProVAE
from hdprovi.preprocessing._ambient import AmbientProfile, _coerce_row_key
from hdprovi.preprocessing._digest import feature_digest

from ._arches import (
    _match_categories,
)
from ._arches import (
    load_query_data as _load_query_data,
)
from ._arches import (
    prepare_query_anndata as _prepare_query_anndata,
)
from ._arches import (
    prepare_query_mudata as _prepare_query_mudata,
)
from ._cohort import (
    _as_indices,
    _differential_expression,
    _loader_order,
    _restore_request_order,
    classical_mds,
    sample_divergence,
)
from ._cohort import (
    differential_abundance as _differential_abundance,
)
from ._cohort import (
    differential_abundance_test as _da_test,
)
from ._cohort import (
    get_aggregated_posterior as _get_aggregated_posterior,
)
from ._cohort import (
    get_outlier_cell_sample_pairs as _get_outlier_cell_sample_pairs,
)
from ._cohort_v2 import (
    audit_sample_effects as _audit_sample_effects,
)
from ._cohort_v2 import (
    decompose_sample_divergence as _decompose_sample_divergence,
)
from ._cohort_v2 import (
    procrustes_mds_stability as _procrustes_mds_stability,
)
from ._cohort_v2 import (
    sample_group_test as _sample_group_test,
)
from ._counterfactual import _refuse_untrained_targets
from ._counterfactual import (
    get_counterfactual_expression as _get_counterfactual_expression,
)
from ._counterfactual import get_counterfactual_latent as _get_counterfactual_latent
from ._counterfactual import local_sample_enrichment as _local_sample_enrichment
from ._devicedata import DataSplitter
from ._migration import (
    _LEGACY_MODEL_NAMES,
    REF_U_FILENAME,
    _legacy_module_aliases,
    _removed_options_message,
    _unknown_init_options,
    read_v2_sidecars,
    write_v2_sidecars,
)
from ._migration import (
    convert_legacy_save as _convert_legacy_save,
)
from ._pseudobulk import export_pseudobulk as _export_pseudobulk
from ._trainingplan import HDProVITrainingPlan, _BufferedSimpleLogger
from ._v2_counterfactual import (
    attribute_sample_shifts as _attribute_sample_shifts,
)
from ._v2_counterfactual import (
    donor_bootstrapped_differential_expression as _donor_bootstrapped_de,
)
from ._v2_counterfactual import (
    get_sample_covariate_effects as _get_sample_covariate_effects,
)
from ._v2_counterfactual import (
    local_sample_distances_in_feature_space as _local_sample_distances_feature_space,
)
from ._v2_counterfactual import (
    sample_counterfactual_expression as _sample_counterfactual_expression,
)

if TYPE_CHECKING:
    from typing import Literal

    import numpy.typing as npt
    from anndata import AnnData
    from mudata import MuData

    from hdprovi.diagnostics._report import DiagnosticReport

logger = logging.getLogger(__name__)

# Defaults taken from released MrVI (scvi.external.mrvi: DEFAULT_QZ_ATTENTION_KWARGS and
# Adam eps=1e-8, weight_decay=1e-8), plus MrVI's two-layer u encoder (encoder_n_layers=2),
# lr=2e-3 and no plateau schedule (candidate p05, user 2026-11-18).
# True only while ``load`` rebuilds the model in this thread; see the empty-donor check in __init__.
_LOADING_CHECKPOINT: ContextVar[bool] = ContextVar("hdprovi_loading_checkpoint", default=False)
_LOADING_V2_MASK: ContextVar[np.ndarray | None] = ContextVar("hdprovi_loading_v2_mask", default=None)
_LOADING_V2_AMBIENT: ContextVar[AmbientProfile | None] = ContextVar("hdprovi_loading_v2_ambient", default=None)


DEFAULT_QZ_KWARGS: dict = {"stop_gradients_mlp": True, "dropout_rate": 0.03}
DEFAULT_QU_KWARGS: dict = {"n_layers": 2}
DEFAULT_PLAN_KWARGS: dict = {"eps": 1e-8, "weight_decay": 1e-8}
# The schedule every published benchmark fit used (experiments/figures/common/runners.py).
DEFAULT_MAX_EPOCHS = 150
DEFAULT_KL_WARMUP_EPOCHS = 100
# The smallest benchmark data set has 5,527 cells. In simulations of 480 to 4,000 cells the default schedule missed
# the donor effects in 3 of 24 fits, 400 epochs in 0 of 24 (experiments/2026-12-22-small-cohort-schedule/NOTES.md).
MIN_CELLS_DEFAULT_SCHEDULE = 5000


@contextmanager
def _eval_mode(module):
    """Run ``module`` in eval mode and restore the caller's training flag, so BatchNorm stats stay put."""
    was_training = module.training
    module.eval()
    try:
        yield
    finally:
        module.train(was_training)


def _reference_schedule(
    max_epochs: int | None, n_epochs_kl_warmup: int | None, n_steps_kl_warmup: int | None
) -> tuple[int, int | None]:
    """Fill in the benchmarked epochs and KL warm-up where the caller gave none."""
    epochs = DEFAULT_MAX_EPOCHS if max_epochs is None else int(max_epochs)
    if n_epochs_kl_warmup is None and n_steps_kl_warmup is None:
        # None for a one-epoch fit: the plan reads a warm-up of 0 epochs as "use steps".
        n_epochs_kl_warmup = min(DEFAULT_KL_WARMUP_EPOCHS, 2 * epochs // 3) or None
    return epochs, n_epochs_kl_warmup


def _check_numeric_obs(obs: pd.DataFrame, size_factor_key: str | None, continuous_keys: Sequence[str] | None) -> None:
    """Raise if a size factor is not finite and positive, or a continuous covariate is not finite."""
    columns = [(size_factor_key, "size_factor_key", True)] if size_factor_key is not None else []
    columns += [(key, "continuous_covariate_keys", False) for key in (continuous_keys or [])]
    for col, arg, positive in columns:
        if col not in obs.columns:
            continue
        values = pd.to_numeric(obs[col], errors="coerce").to_numpy(dtype=np.float64)
        bad = ~np.isfinite(values) | ((values <= 0) if positive else False)
        if bad.any():
            need = "finite and > 0" if positive else "finite"
            raise ValueError(
                f"obs[{col!r}] ({arg}) must be {need} in every cell; {int(bad.sum())} cell(s) are not "
                f"(for example {obs[col].to_numpy()[bad][:3].tolist()}). Fix or drop them before setup."
            )


def _checked_ref_u(ref_u: np.ndarray, *, n_latent_u: int, n_cells: int | None, path: Path) -> np.ndarray | None:
    """The stored reference u, or None with a warning when its shape or values cannot be this model's."""
    problem = None
    if ref_u.ndim != 2 or ref_u.shape[1] != n_latent_u:
        problem = f"shape {ref_u.shape} does not have n_latent_u={n_latent_u} columns"
    elif n_cells is not None and ref_u.shape[0] != n_cells:
        problem = f"{ref_u.shape[0]} rows do not match the {n_cells} training cells"
    elif not np.all(np.isfinite(ref_u)):
        problem = "it holds non-finite values"
    if problem is None:
        return ref_u
    warnings.warn(
        f"{path.name} was ignored: {problem}. get_query_ood_diagnostics needs the reference u; load the model "
        "with its training data to compute it again.",
        UserWarning,
        stacklevel=3,
    )
    return None


def _cells_digest(adata, totals: np.ndarray | None = None) -> str:
    """Digest of the cells of ``adata``, whatever their order.

    With ``totals`` (each cell's RNA plus protein count) it is prefixed ``v2:`` and also tells apart the same
    cell names holding other counts; without them it is the names-only digest of earlier 2.0 builds.
    """
    names = list(map(str, adata.obs_names))
    if totals is None:
        return hashlib.sha256("\x1f".join(sorted(names)).encode("utf-8")).hexdigest()
    keys = sorted(f"{n}\x1e{int(round(float(t)))}" for n, t in zip(names, totals, strict=True))
    return "v2:" + hashlib.sha256("\x1f".join(keys).encode("utf-8")).hexdigest()


def _row_totals(matrix) -> np.ndarray:
    """Per-row sum of a dense, sparse, DataFrame or backed count matrix."""
    if isinstance(matrix, pd.DataFrame):
        return matrix.to_numpy(dtype=np.float64).sum(axis=1)
    if isinstance(matrix, np.ndarray) or hasattr(matrix, "tocsr"):
        return np.asarray(matrix.sum(axis=1), dtype=np.float64).reshape(-1)
    n = int(matrix.shape[0])
    blocks = [np.asarray(take_matrix_rows(matrix, np.arange(i, min(i + 4096, n)))) for i in range(0, n, 4096)]
    return np.concatenate([b.sum(axis=1) for b in blocks]) if blocks else np.zeros(0)


class HDProVI(TOTALVI):
    """TotalVI with an MrVI-style hierarchical donor latent space.

    Grafts MrVI's per-sample attention residual onto TotalVI, enabling cell-
    and donor-level variability to be **jointly modelled** rather than treating
    donor identity as a nuisance covariate.

    * A mode-selectable u-encoder (:class:`~._components.EncoderXU_TotalVI`)
      produces the base ``u``. The backward-compatible default is
      sample-conditioned; ``u_encoder_mode="sample_blind"`` bypasses biological
      sample conditioning while retaining registered technical covariates.
    * A donor-specific residual ``eps`` is computed via
      :class:`~._components.EncoderUZ` (attention over a per-donor embedding
      table), giving ``z = z_base + eps``.
    * The decoder is **unchanged**; ``z`` drops in with the same shape as
      TotalVI's ``z``.

    ``hierarchy_mode="centered_v2"`` evaluates every registered sample residual
    and subtracts their equal-sample mean before factual gathering or public
    counterfactual decoding. These outputs are registered-sample model
    transformations, not causal interventions.

    Parameters
    ----------
    adata
        AnnData registered via :meth:`~HDProVI.setup_anndata`.
    sample_key
        Key in ``adata.obs`` identifying the donor/sample for each cell.
    n_latent
        Dimensionality of ``z``, the decoder input. Default ``30`` (released MrVI).
    n_latent_u
        Dimensionality of ``u``. Default ``10`` (released MrVI): ``u`` is projected to
        ``n_latent`` by a linear layer inside :class:`~._components.EncoderUZ`. ``None``
        makes ``u`` and ``z`` isomorphic (``n_latent_u = n_latent``, no projection),
        the setting used by checkpoints saved with ``n_latent_u=None``.
    n_latent_sample
        Dimension of the per-donor embedding in :class:`~._components.EncoderUZ`.
    z_u_prior
        Whether the ``eps`` residual has a prior term in the KL. Required by
        ``hierarchy_mode="centered_v2"``.
    z_u_prior_scale
        Log-scale of the prior on ``eps`` (the donor residual).
        ``0.0`` → ``p(eps) = N(0, 1)``. The loss clamps the log-scale at ``-4.0`` from
        below (``pz_scale.clamp(min=-4.0)``), so a value under ``-4`` acts as ``-4``, and a
        learnable scale receives no gradient once it is below ``-4``.
    learn_z_u_prior_scale
        Whether ``pz_scale`` is a learnable parameter. With ``use_map=True`` the
        ``eps`` term is ``-log p(eps)`` at a point, which can be negative, so
        :meth:`get_elbo` values are comparable only within one configuration (same
        ``use_map``, ``hierarchy_mode``, prior scales and KL weights). With
        ``use_map=True`` the optimizer also shrinks ``pz_scale`` and ``eps`` together
        until the ``-4`` clamp stops the scale, which removes most of the donor residual
        (one synthetic run: ``eps`` RMS 0.003 against 0.085 by default after 600 epochs);
        a warning says so. Upstream MrVI has the same option.
    u_prior
        Resolved prior enum: exactly ``"standard"``, ``"mog"``, or ``"vamp"``.
        New calls default to ``"mog"``.
    u_prior_mixture
        Deprecated checkpoint-migration input. Only the exact combinations in
        the 0.2 migration table are accepted; new calls should leave it ``None``.
    u_prior_supervision
        Resolved supervision mode. Omitted/``None`` with zero weight resolves
        to ``"none"``. ``"labels"`` is explicit opt-in and requires registered
        labels plus a finite positive weight.
    u_prior_label_weight
        Label-conditioned mixture-logit weight. Defaults to ``0.0``.
    u_prior_init_seed
        Deterministic seed for training-only Vamp data initialization.
    hierarchy_mode
        ``"legacy"`` preserves historical numerics. ``"centered_v2"`` opts
        into full-registered-universe residual centering and requires
        ``use_map=True`` and ``z_u_prior=True``.
    u_encoder_mode
        ``"sample_conditioned"`` preserves the historical encoder.
        ``"sample_blind"`` bypasses conditional-normalization affine embeddings
        and the explicit sample embedding without changing checkpoint topology.
    kl_u_weight
        Static scalar weight applied to ``KL(q_u ‖ p_u)`` before the global
        ``kl_weight`` annealing.  Default ``1.0`` preserves prior behaviour.
    u_prior_scale
        Log-scale of the ``u`` prior. ``0.0`` gives a unit-scale prior.
    u_prior_mixture_k
        Number of mixture components when ``u_prior="mog"`` (default ``20``).
    use_map
        If ``True`` (default), ``eps`` is a deterministic (MAP) output of
        :class:`~._components.EncoderUZ`; if ``False`` it is sampled from a learned
        Normal. ``hierarchy_mode="centered_v2"`` requires ``True``.
    scale_observations
        Legacy MrVI option, default ``False``. If ``True``, each cell's loss is divided
        by the number of cells of its sample. This shrinks gradients by about that
        count, so it trains properly only with a small Adam ``eps``; the
        :meth:`train` default ``eps=1e-8`` is chosen for this. ``centered_v2``
        uses its own normalised sample weights.
    qz_kwargs
        Keyword arguments for :class:`~._components.EncoderUZ`, merged over
        ``DEFAULT_QZ_KWARGS`` (``stop_gradients_mlp=True``, ``dropout_rate=0.03``, the
        values of upstream MrVI's ``DEFAULT_QZ_ATTENTION_KWARGS``). Keys you pass win.
    qu_kwargs
        Keyword arguments for :class:`~._components.EncoderXU_TotalVI`, merged over
        ``DEFAULT_QU_KWARGS`` (``n_layers=2``, as upstream MrVI's ``encoder_n_layers``).
        Keys you pass win. Checkpoints saved before this default load with their
        one-layer ``qu``.
    spec_defaults
        ``None`` (default) applies the ``qz_kwargs`` and ``qu_kwargs`` defaults above.
        ``False`` skips both: it rebuilds the ``qz`` made before ``spec_defaults``
        existed (no stop-gradient or dropout) and the one-layer ``qu``. The resolved
        value is saved with the model; checkpoints that lack it load with ``False``.
    kl_z_weight
        Static scalar weight applied to ``KL(q_z ‖ p_z)`` before the global
        ``kl_weight`` annealing.  Default ``1.0`` preserves prior behaviour.
    residual_prior_mode
        ``centered_v2`` residual prior. ``"raw_mean"`` (default) averages
        ``-log p(eps)`` over every registered sample's raw residual, which makes a
        sample-private residual about ``S - 1`` times cheaper than in ``legacy``.
        ``"factual"`` scores only the cell's centered factual residual, as upstream MrVI
        scores its ``eps``. It changes training; it is opt-in and unvalidated on real data.
        It requires ``hierarchy_mode="centered_v2"``. Checkpoints without it load with
        ``"raw_mean"``.
    anneal_protein_likelihood
        ``True`` (default, upstream TOTALVI) multiplies the protein likelihood by
        ``kl_weight`` during warm-up, so it gives no gradient at ``kl_weight=0``.
        ``False`` anneals only the KL terms, as the TOTALVI paper describes. It changes
        training; it is opt-in. Checkpoints without it load with ``True``.
    protein_likelihood_weight
        **EXPERIMENTAL.** ``1.0`` (default) leaves training unchanged. A value ``w > 0`` multiplies the
        protein reconstruction term and the protein background terms (the background KL, the efficiency
        prior and the mixing regulariser in ``kl_div_back_pro``) by ``w``. Both stay annealed with
        ``kl_weight`` during warm-up, as ``anneal_protein_likelihood`` sets. This departs from scvi-tools,
        which scales the reconstruction only (``pro_recons_weight``). With ``w != 1`` the training
        objective is a tempered likelihood and no longer an ELBO. The reported ``elbo_validation``,
        ``get_elbo`` and the reconstruction and KL components stay unweighted, and early stopping
        keeps monitoring ``elbo_validation``, so it does not track the weighted objective. Under
        ``protein_noise_model="ambient"`` or ``"ambient_isotype"`` the weight also scales the nuisance KL
        terms (``qc``, ``qh``), because they sit in ``kl_div_back_pro``; under ``"totalvi"`` those terms are 0.
        The weight is saved in ``init_params_``. Do not also pass
        a different ``pro_recons_weight`` in ``plan_kwargs``: that raises ``ValueError``. Checkpoints without
        it load with ``1.0``.
    init_prior_from_data
        If ``True`` and ``u_prior="vamp"``, run k-means on a random subsample
        (≤10 000 cells) of the raw encoder input from the frozen training split
        only. The seed and ordered training-index digest are persisted before
        optimization. Non-Vamp use raises. Without it the pseudo-inputs start as
        ``0.01 * randn``, so all Vamp components start nearly identical.
    freeze_prior_after_init
        If ``True`` and ``u_prior="vamp"``, freeze the VampPrior pseudo-input
        parameters after data-driven initialisation so they do not drift during
        training.  Its effect on
        differential abundance is not shown.
    use_batch_norm
        Where to apply batch normalisation (``"encoder"``, ``"decoder"``,
        ``"both"``, ``"none"``).  Defaults to ``"none"``; layer normalisation
        is preferred for sample-level models to avoid confounding donor effects
        with batch statistics.
    use_layer_norm
        Where to apply layer normalisation.  Defaults to ``"both"``.
    protein_noise_model
        Protein likelihood. ``"ambient_isotype"`` (default) needs ``ambient_profile`` and
        ``isotype_names``; without them the constructor raises :class:`ValueError`. Pass ``"totalvi"`` to fit
        the stock totalVI mixture without empty droplets or isotype controls. ``"ambient"`` adds a free-ambient term ``A = c * a`` (``a`` the ambient
        composition, ``c`` a per-cell burden) to both mixture means. ``"ambient_isotype"``
        replaces the decoded background with ``A`` plus a nonspecific term driven by the
        isotype controls, fits the isotype controls with background only, and drops the
        totalVI background prior. Both ambient modes need ``ambient_profile`` (and center the
        log-ambient burden prior on empty-droplet UMI totals when ``droplet_counts`` are available);
        ``"ambient_isotype"`` also needs ``isotype_names``. On the Mulè PBMC cohort it removed
        95.3% of the counts of an isotype that was not declared as one. It removed 75.6% of the counts of
        unstained cells it had trained on, but 5.6% when they were kept out of training (5 seeds each).
    protein_background_source
        ``"z"`` (default) decodes the protein background from ``z``. ``"z_base"`` decodes
        it from ``z_base(u)``, so a sample counterfactual does not move it.
    ambient_profile
        An :class:`~hdprovi.AmbientProfile` from
        :func:`~hdprovi.preprocessing.estimate_adt_ambient`, or a dict of one profile per
        registered batch. Required by every opt-in protein setting.
    isotype_names
        Names of the isotype-control features on the protein axis. Required by
        ``protein_noise_model="ambient_isotype"``; their outputs are ``NaN`` or dropped
        (see the user guide).
    ambient_burden_prior
        ``(loc, scale)`` of the normal prior on the log free-ambient burden ``log c``. ``None``
        (default) uses ``(0.0, 2.0)``. A narrow prior such as ``(0.0, 0.25)`` with ``droplet_counts``
        and ``ambient_efficiency="observed"`` stops ambient drifting into native protein on long
        fits of a simulated cohort, but it removed no background on dissociated tumour data and
        weakened a real donor RNA effect, so it is opt-in (see the known limits in the changelog).
    ambient_efficiency
        How the learned per-batch protein efficiency acts on the ambient term. ``"scaled"`` (default)
        multiplies ambient by the efficiency; there the efficiency and the burden can trade off and
        native protein can absorb ambient, more so with more training. ``"observed"`` (opt-in) keeps ambient in
        observed counts, the scale of the empty-droplet anchor, so the efficiency rescales only the
        cell-bound terms. Checkpoints saved without this option load as ``"scaled"``.
    n_nuisance
        Dimension of the per-cell nonspecific-binding latent in
        ``protein_noise_model="ambient_isotype"``.
    background_mixing_reg
        Weight of totalVI's background-mixing pull in the opt-in modes.
    **model_kwargs
        Additional keyword arguments forwarded to :class:`~hdprovi.HDProVAE`
        (and transitively to :class:`~scvi.module._totalvae.TOTALVAE`).

    Notes
    -----
    ``latent_distribution`` is **forced** to ``"normal"``.  Under ``"ln"``,
    the additive u→z hierarchy is mathematically invalid.

    Three separate categorical axes are kept distinct:
    * ``sample_key`` → :class:`~._components.EncoderUZ` embedding table.
    * ``batch_key``  → decoder ``cat_list``.
    * ``panel_key``  → protein background prior.

    The protein background prior follows scvi-tools: ``empirical_protein_background_prior``
    defaults to ``None``, which turns it on above 10 proteins. It is computed once at
    construction from all registered cells, including any you hold out later. For
    held-out evaluation, pass ``empirical_protein_background_prior=False`` or construct
    the model on the training cells only. The inherited initializer SD shrinks with the
    number of sampled cells, as ``sqrt(sum(s_i^2)) / n``.

    See Also
    --------
    :class:`~hdprovi.HDProVAE`
    """

    _module_cls = HDProVAE
    #: Counterfactual methods raise for target donors with no training cells. Set to ``True`` to compute counterfactuals for target donors that had no training cells.
    allow_untrained_samples: bool = False
    _training_plan_cls = HDProVITrainingPlan
    _data_splitter_cls = DataSplitter

    def __init__(
        self,
        adata: AnnData,
        sample_key: str,
        n_latent: int = 30,
        n_latent_sample: int = 16,
        n_latent_u: int | None = 10,
        z_u_prior: bool = True,
        z_u_prior_scale: float = 0.0,
        u_prior_scale: float = 0.0,
        u_prior_mixture: bool | None = None,
        u_prior_mixture_k: int = 20,
        u_prior_label_weight: float = 0.0,
        u_prior: str = "mog",
        u_prior_supervision: Literal["none", "labels"] | None = None,
        u_prior_init_seed: int = 0,
        learn_z_u_prior_scale: bool = False,
        qz_kwargs: dict | None = None,
        qu_kwargs: dict | None = None,
        use_map: bool = True,
        hierarchy_mode: Literal["legacy", "centered_v2"] = "legacy",
        u_encoder_mode: Literal["sample_conditioned", "sample_blind"] = "sample_conditioned",
        scale_observations: bool = False,
        kl_u_weight: float = 1.0,
        kl_z_weight: float = 1.0,
        residual_prior_mode: Literal["raw_mean", "factual"] = "raw_mean",
        anneal_protein_likelihood: bool = True,
        protein_likelihood_weight: float = 1.0,
        init_prior_from_data: bool = False,
        freeze_prior_after_init: bool = False,
        use_batch_norm: Literal["encoder", "decoder", "none", "both"] = "none",
        use_layer_norm: Literal["encoder", "decoder", "none", "both"] = "both",
        spec_defaults: bool | None = None,
        protein_noise_model: Literal["ambient_isotype", "totalvi", "ambient"] = "ambient_isotype",
        protein_background_source: Literal["z", "z_base"] = "z",
        ambient_profile: AmbientProfile | None = None,
        isotype_names: list[str] | None = None,
        ambient_burden_prior: tuple[float, float] | None = None,
        n_nuisance: int = 1,
        background_mixing_reg: float = 1e-3,
        nonspecific_nonnegative: bool = False,
        nonspecific_isotype_reg: float = 0.0,
        ambient_efficiency: Literal["observed", "scaled"] | None = None,
        protein_dropout_rate: float = 0.15,
        measured_proteins_by_sample: Mapping[Any, Sequence[str]] | None = None,
        scale_global_priors_by_n_obs: bool = False,
        **model_kwargs,
    ) -> None:
        # MrVI-matching encoder defaults. New models save the resolved True/False, so
        # ``None`` during ``load`` means a checkpoint that predates the flag: rebuild the old
        # architecture. Outside ``load``, ``None`` means "on".
        if spec_defaults is None:
            spec_defaults = not _LOADING_CHECKPOINT.get()
        spec_defaults = bool(spec_defaults)
        if _LOADING_CHECKPOINT.get() and protein_noise_model == "ambient_isotype" and ambient_profile is None:
            # A checkpoint from before the argument existed: it was fitted with the totalVI likelihood.
            protein_noise_model = "totalvi"
        if spec_defaults:
            qz_kwargs = {**DEFAULT_QZ_KWARGS, **(qz_kwargs or {})}
            # New models save the resolved qu_kwargs. During load, take the saved value as is:
            # checkpoints from before the two-layer default saved None (one layer).
            if not _LOADING_CHECKPOINT.get():
                qu_kwargs = {**DEFAULT_QU_KWARGS, **(qu_kwargs or {})}
        resolved_u_prior, resolved_u_prior_mixture = resolve_u_prior(
            u_prior,
            u_prior_mixture,
        )
        manager = self._get_most_recent_anndata_manager(adata, required=True)
        loaded_v2_mask = _LOADING_V2_MASK.get()
        if loaded_v2_mask is not None:
            n_reg_s = len(manager.get_state_registry(REGISTRY_KEYS.SAMPLE_KEY).categorical_mapping)
            n_reg_p = len(manager.get_state_registry(REGISTRY_KEYS.PROTEIN_EXP_KEY).column_names)
            if loaded_v2_mask.shape == (n_reg_s, n_reg_p):
                resolved_sample_mask = np.asarray(loaded_v2_mask, dtype=bool).copy()
            else:
                resolved_sample_mask = self._resolve_sample_protein_mask(
                    manager,
                    measured_proteins_by_sample=measured_proteins_by_sample,
                    override_missing_proteins=bool(model_kwargs.get("override_missing_proteins", False)),
                )
        else:
            resolved_sample_mask = self._resolve_sample_protein_mask(
                manager,
                measured_proteins_by_sample=measured_proteins_by_sample,
                override_missing_proteins=bool(model_kwargs.get("override_missing_proteins", False)),
            )
        if measured_proteins_by_sample is not None:
            model_kwargs.setdefault("override_missing_proteins", True)
        if protein_noise_model == "ambient_isotype":
            # TotalVI's GMM protein background prior is unused in ambient_isotype and crashes on sparse matrices.
            model_kwargs.setdefault("empirical_protein_background_prior", False)
        loaded_v2_ambient = _LOADING_V2_AMBIENT.get()
        if loaded_v2_ambient is not None and ambient_profile is None and protein_noise_model != "totalvi":
            ambient_profile = loaded_v2_ambient
        if not resolved_sample_mask.all() and not _LOADING_CHECKPOINT.get():
            qu_kwargs = {**(qu_kwargs or {})}
            qu_kwargs.setdefault("use_protein_mask_channels", True)
        has_registered_labels = manager.registry["setup_args"].get("labels_key") is not None
        resolved_supervision, resolved_label_weight = resolve_u_prior_supervision(
            u_prior_supervision,
            u_prior_label_weight,
            has_registered_labels=has_registered_labels,
            legacy_checkpoint_hint=u_prior_mixture is not None,
            resolved_prior=resolved_u_prior,
        )
        resolved_u_prior_mixture_k = int(u_prior_mixture_k)
        registered_n_labels = int(manager.summary_stats.get("n_labels", 0))
        if u_prior_mixture is not None and resolved_u_prior == "vamp" and registered_n_labels > 1:
            # Historical labelled Vamp checkpoints used one global mixture
            # with K equal to the registered label count. Preserve both K and
            # the unconditioned (one-dimensional) categorical weights.
            resolved_u_prior_mixture_k = registered_n_labels
        if not isinstance(u_prior_init_seed, int) or isinstance(u_prior_init_seed, bool):
            raise TypeError("u_prior_init_seed must be an integer.")
        if init_prior_from_data and resolved_u_prior != "vamp":
            raise ValueError("init_prior_from_data=True requires u_prior='vamp'.")
        if freeze_prior_after_init and (resolved_u_prior != "vamp" or not init_prior_from_data):
            raise ValueError("freeze_prior_after_init=True requires data-initialized u_prior='vamp'.")
        if hierarchy_mode not in {"legacy", "centered_v2"}:
            raise ValueError("hierarchy_mode must be one of {'legacy', 'centered_v2'}.")
        if learn_z_u_prior_scale and use_map:
            warnings.warn(
                "learn_z_u_prior_scale=True with use_map=True shrinks pz_scale and eps "
                "together until the -4 clamp, which removes most of the donor residual. "
                "Keep the default fixed scale unless you mean to.",
                UserWarning,
                stacklevel=2,
            )
        if residual_prior_mode == "factual" and hierarchy_mode != "centered_v2":
            raise ValueError("residual_prior_mode='factual' requires hierarchy_mode='centered_v2'.")
        if u_encoder_mode not in {"sample_conditioned", "sample_blind"}:
            raise ValueError("u_encoder_mode must be one of {'sample_conditioned', 'sample_blind'}.")
        if hierarchy_mode == "centered_v2" and not use_map:
            raise ValueError("hierarchy_mode='centered_v2' requires use_map=True.")
        if hierarchy_mode == "centered_v2" and not z_u_prior:
            raise ValueError("hierarchy_mode='centered_v2' requires z_u_prior=True.")
        if model_kwargs.get("latent_distribution", "normal") != "normal":
            raise ValueError(
                "HDProVI requires latent_distribution='normal'. "
                "Under 'ln' (softmax normalisation), the additive u→z "
                "hierarchy is mathematically invalid."
            )
        model_kwargs["latent_distribution"] = "normal"
        if model_kwargs.get("gene_dispersion", "gene") == "gene-label":
            raise ValueError(
                "gene_dispersion='gene-label' is not supported: TOTALVI builds the "
                "model but training fails because the label tensor is not passed to "
                "the generative step. Use 'gene' or 'gene-batch'."
            )
        if model_kwargs.get("gene_dispersion", "gene") == "gene-cell":
            raise ValueError(
                "gene_dispersion='gene-cell' is not supported: TOTALVI has no gene-cell branch and "
                "the first forward pass fails with UnboundLocalError. Use 'gene' or 'gene-batch'."
            )
        if model_kwargs.get("protein_dispersion", "protein") == "protein-cell":
            raise ValueError(
                "protein_dispersion='protein-cell' is not supported: TOTALVI has no protein-cell branch "
                "and the first forward pass fails with UnboundLocalError. Use 'protein' or 'protein-batch'."
            )
        if model_kwargs.get("protein_dispersion", "protein") == "protein-label":
            raise ValueError(
                "protein_dispersion='protein-label' is not supported: TOTALVI builds "
                "the model but the first forward pass fails because no label tensor "
                "reaches inference. Use 'protein' or 'protein-batch'."
            )
        for axis, supported in (("gene", ("gene", "gene-batch")), ("protein", ("protein", "protein-batch"))):
            value = model_kwargs.get(f"{axis}_dispersion", axis)
            if value not in supported:
                raise ValueError(f"{axis}_dispersion must be one of {supported}; got {value!r}.")

        # Call TOTALVI.__init__. n_sample / n_latent_sample / z_u_prior_scale /
        # learn_z_u_prior_scale are explicit kwargs here but are absent from
        # TOTALVI's signature — Python routes them into **model_kwargs so they
        # reach HDProVAE.__init__ as explicit parameters (not via **kwargs
        # pass-through: HDProVAE names them explicitly in its own __init__).
        # HDProVAE always builds with n_sample=0 until _setup_hierarchy below
        # so that summary_stats.n_sample (populated by super()) is the source of truth.
        super().__init__(
            adata,
            n_latent=n_latent,
            n_latent_u=n_latent_u,
            z_u_prior=z_u_prior,
            u_prior_scale=u_prior_scale,
            u_prior_mixture=resolved_u_prior_mixture,
            u_prior_mixture_k=resolved_u_prior_mixture_k,
            u_prior_label_weight=resolved_label_weight,
            u_prior=resolved_u_prior,
            u_prior_supervision=resolved_supervision,
            qz_kwargs=qz_kwargs,
            qu_kwargs=qu_kwargs,
            hierarchy_mode=hierarchy_mode,
            u_encoder_mode=u_encoder_mode,
            kl_u_weight=kl_u_weight,
            kl_z_weight=kl_z_weight,
            residual_prior_mode=residual_prior_mode,
            anneal_protein_likelihood=anneal_protein_likelihood,
            protein_likelihood_weight=protein_likelihood_weight,
            use_batch_norm=use_batch_norm,
            use_layer_norm=use_layer_norm,
            protein_dropout_rate=protein_dropout_rate,
            scale_global_priors_by_n_obs=scale_global_priors_by_n_obs,
            **model_kwargs,
        )

        # At this point self.summary_stats is populated from the registry.
        n_sample = self.summary_stats.n_sample

        sample_codes = (
            np.asarray(self.adata_manager.get_from_registry(REGISTRY_KEYS.SAMPLE_KEY)).reshape(-1).astype(int)
        )
        counts = pd.Series(sample_codes).value_counts().reindex(range(n_sample), fill_value=0).sort_index()
        missing = counts[counts == 0].index.tolist()
        self._empty_sample_positions = missing
        # A checkpoint load rebuilds the model on the AnnData passed to ``load``, which
        # may hold a subset of the training donors. The weights come from the checkpoint,
        # so an empty donor is allowed there. A fresh model with scale_observations=True
        # fails here because a donor weight would divide by zero cells. Other fresh models
        # fail in ``train``.
        if missing and scale_observations and not _LOADING_CHECKPOINT.get():
            raise ValueError(
                f"Donors at index positions {missing} have no cells in the registered "
                "AnnData, and scale_observations=True weights each cell by its donor's "
                "cell count. Filter these donors from the data before setup_anndata, or "
                "set scale_observations=False."
            )
        n_obs_per_sample = torch.tensor(counts.values, dtype=torch.float32)
        batch_codes = np.asarray(self.adata_manager.get_from_registry(REGISTRY_KEYS.BATCH_KEY)).reshape(-1).astype(int)
        n_batch = max(int(self.module.n_batch), 1)
        batch_counts = pd.Series(batch_codes).value_counts().reindex(range(n_batch), fill_value=0).sort_index()
        n_obs_per_batch = torch.tensor(batch_counts.values, dtype=torch.float32)

        self.module._setup_hierarchy(
            n_sample=n_sample,
            n_latent_sample=n_latent_sample,
            z_u_prior_scale=z_u_prior_scale,
            learn_z_u_prior_scale=learn_z_u_prior_scale,
            use_map=use_map,
            hierarchy_mode=hierarchy_mode,
            u_encoder_mode=u_encoder_mode,
            scale_observations=scale_observations,
            n_obs_per_sample=n_obs_per_sample,
            n_obs_per_batch=n_obs_per_batch,
            n_labels=self.summary_stats.get("n_labels", 0),
            prior_centroids=None,
            freeze_prior_after_init=False,
        )

        # None means "scaled", for new fits and for checkpoints saved before this option existed.
        resolved_ambient_efficiency = ambient_efficiency or "scaled"
        self._configure_protein_noise(
            protein_noise_model=protein_noise_model,
            protein_background_source=protein_background_source,
            ambient_profile=ambient_profile,
            isotype_names=isotype_names,
            ambient_burden_prior=ambient_burden_prior,
            n_nuisance=n_nuisance,
            background_mixing_reg=background_mixing_reg,
            nonspecific_nonnegative=nonspecific_nonnegative,
            nonspecific_isotype_reg=nonspecific_isotype_reg,
            ambient_efficiency=resolved_ambient_efficiency,
            sample_key=sample_key,
            sample_protein_mask=resolved_sample_mask,
        )
        registered_sample_key = self.adata_manager.registry.get("setup_args", {}).get("sample_key")
        if registered_sample_key is not None and registered_sample_key != sample_key:
            raise ValueError(
                f"sample_key={sample_key!r} differs from the sample_key registered in "
                f"setup_anndata ({registered_sample_key!r}). Training uses the registered "
                "column, while DA and aggregated posteriors would group by the argument."
            )

        # Sample-level metadata for coordinate labelling
        self._sample_key = sample_key
        self.sample_key = sample_key
        self.hierarchy_mode = hierarchy_mode
        self.u_encoder_mode = u_encoder_mode
        self.resolved_u_prior = resolved_u_prior
        self.u_prior_supervision = resolved_supervision
        self.u_prior_label_weight = resolved_label_weight
        self.u_prior_init_seed = u_prior_init_seed
        self._init_prior_from_data = bool(init_prior_from_data)
        self._freeze_prior_after_init = bool(freeze_prior_after_init)
        self.vamp_training_indices_sha256_ = None
        # Training cells per donor in ``sample_order``; set by train(), None when unknown.
        self.n_train_cells_per_sample_ = None
        # Reference cells' u, and the digest of the cells it belongs to. Set by train() and load().
        self._ref_u_posterior_loc = None
        self.training_cells_sha256_ = None
        self.vamp_initialization_seed_ = u_prior_init_seed if init_prior_from_data else None
        self.sample_order = self.adata_manager.get_state_registry(REGISTRY_KEYS.SAMPLE_KEY).categorical_mapping
        # What query mapping needs from the training data, saved with the checkpoint: the batch of each sample
        # and the log ambient burden scale the model uses for it (None: one profile row per batch, no scale).
        self.sample_modal_batch_ = self._modal_batch_by_sample()
        self.sample_modal_batch_share_ = self._modal_batch_share_by_sample()
        scale = None
        if getattr(self.module, "ambient_indexing", "batch") == "sample":
            scale = self.module.sample_ambient_log_scale.tolist()
            if not self._profile_is_sample_indexed(self._ambient_profile.index_key, sample_key):
                # looked up through obs, so unknown (NaN) for a sample without cells here
                scale = [v if b >= 0 else float("nan") for v, b in zip(scale, self.sample_modal_batch_, strict=True)]
        self.ambient_log_scale_by_sample_ = self._ambient_log_scale_at_init = scale
        batch_scale = None
        if (
            not _LOADING_CHECKPOINT.get()
            and getattr(self.module, "ambient_indexing", "batch") == "batch"
            and hasattr(self.module, "batch_ambient_log_scale")
        ):
            batch_scale = self.module.batch_ambient_log_scale.tolist()
        self.ambient_log_scale_by_batch_ = batch_scale
        self.label_order = self.adata_manager.get_state_registry(REGISTRY_KEYS.LABELS_KEY).categorical_mapping
        # One row per registered sample, in ``sample_order`` (the embedding row order),
        # as in MrVI. ``drop_duplicates`` alone follows the order of first appearance.
        self.update_sample_info(self.adata)

        # Overwrite init_params_ from TOTALVI with HDProVI's full local scope
        self.init_params_ = self._get_init_params(locals())
        self.init_params_["non_kwargs"].update(
            {
                "ambient_efficiency": resolved_ambient_efficiency,
                # Save the prior resolved from the anchor: on load the profile is attached after
                # construction, so None would resolve without the anchor.
                "ambient_burden_prior": (
                    (self.module.ambient_burden_prior_loc, self.module.ambient_burden_prior_scale)
                    if hasattr(self.module, "ambient_burden_prior_scale")
                    else ambient_burden_prior
                ),
                "u_prior": resolved_u_prior,
                "u_prior_mixture": None,
                "u_prior_supervision": resolved_supervision,
                "u_prior_label_weight": resolved_label_weight,
                "u_prior_mixture_k": resolved_u_prior_mixture_k,
                "u_prior_init_seed": u_prior_init_seed,
                "measured_proteins_by_sample": (
                    None
                    if measured_proteins_by_sample is None
                    else {str(k): [str(p) for p in v] for k, v in measured_proteins_by_sample.items()}
                ),
            }
        )
        self._refresh_model_summary()

    def _modal_batch_by_sample(self) -> list[int]:
        """The batch holding most cells of each sample in ``self.adata`` (-1: no cells)."""
        samples = np.asarray(self.adata_manager.get_from_registry(REGISTRY_KEYS.SAMPLE_KEY), dtype=int).ravel()
        batches = np.asarray(self.adata_manager.get_from_registry(REGISTRY_KEYS.BATCH_KEY), dtype=int).ravel()
        return [
            int(np.bincount(batches[samples == s]).argmax()) if np.any(samples == s) else -1
            for s in range(self.summary_stats.n_sample)
        ]

    def _modal_batch_share_by_sample(self) -> list[float]:
        """Share of each sample's cells in its modal batch (NaN: no cells); below 1 the sample spans batches."""
        samples = np.asarray(self.adata_manager.get_from_registry(REGISTRY_KEYS.SAMPLE_KEY), dtype=int).ravel()
        batches = np.asarray(self.adata_manager.get_from_registry(REGISTRY_KEYS.BATCH_KEY), dtype=int).ravel()
        return [
            float(np.bincount(batches[samples == s]).max() / np.sum(samples == s))
            if np.any(samples == s)
            else float("nan")
            for s in range(self.summary_stats.n_sample)
        ]

    def _profile_is_sample_indexed(self, index_key: str | None, sample_key: str | None) -> bool:
        """Whether a profile's rows are the model's samples.

        ``index_key="sample"`` names the model's sample key, unless obs has its own ``sample`` column
        and another sample key: then the rows are looked up through that column. A checkpoint keeps
        the reading it was saved with.
        """
        if index_key is None:
            return False
        if sample_key is not None and index_key == sample_key:
            return True
        if index_key != "sample":
            return False
        return _LOADING_CHECKPOINT.get() or "sample" not in self._get_obs_df(self.adata).columns

    def _training_cells_digest(self) -> str:
        """Digest of the registered cells, their names and total counts."""
        totals = _row_totals(self.adata_manager.get_from_registry(REGISTRY_KEYS.X_KEY))
        totals = totals + _row_totals(self.adata_manager.get_from_registry(REGISTRY_KEYS.PROTEIN_EXP_KEY))
        return _cells_digest(self.adata, totals)

    def _encode_reference_u(self) -> np.ndarray:
        """``u`` of the training cells, without moving the caller's random state."""
        numpy_state = np.random.get_state()
        with torch.random.fork_rng(devices=[self.device] if self.device.type == "cuda" else []):
            u = self.get_latent_representation(self.adata, give_mean=True, give_z=False)
        np.random.set_state(numpy_state)
        return np.asarray(u, dtype=np.float32)

    def _u_encoder_state(self) -> dict[str, torch.Tensor]:
        """Copy of the weights that give a reference cell its ``u`` (query-sample rows left out)."""
        n_ref = self._n_ref_samples if getattr(self, "_is_query_model", False) else None
        state = {}
        for name, value in self.module.qu.state_dict().items():
            per_sample = "sample_embed" in name or "_embedding" in name
            state[name] = (value[:n_ref] if per_sample else value).detach().cpu().clone()
        return state

    def _refresh_model_summary(self) -> None:
        """Render the resolved scientific semantics, including checkpoint metadata."""
        self._model_summary_string = (
            "HDProVI Model\n"
            f"  hierarchy_mode: {self.hierarchy_mode}, "
            f"u_encoder_mode: {self.u_encoder_mode}\n"
            f"  n_latent: {self.module.n_latent}, "
            f"n_latent_u: {self.module.n_latent_u}, "
            f"n_latent_sample: {self.module._n_latent_sample}\n"
            f"  n_sample: {self.summary_stats.n_sample}, "
            f"z_u_prior: {self.module.z_u_prior}\n"
            f"  u_prior: {self.resolved_u_prior}, "
            f"u_prior_mixture_k: {self.module.resolved_u_prior_mixture_k}\n"
            f"  u_prior_supervision: {self.u_prior_supervision}, "
            f"u_prior_label_weight: {self.u_prior_label_weight}\n"
            f"  vamp_initialization_seed: {self.vamp_initialization_seed_}, "
            "vamp_training_indices_sha256: "
            f"{self.vamp_training_indices_sha256_}"
        )

    def _initialize_vamp_from_training_indices(self, train_indices) -> None:
        """Initialize Vamp pseudo-inputs from the frozen training split only."""
        if not self._init_prior_from_data:
            return

        from sklearn.cluster import KMeans

        ordered_indices = np.asarray(train_indices, dtype=np.int64).reshape(-1)
        if ordered_indices.size == 0:
            raise ValueError("Cannot initialize VampPrior from an empty training split.")
        if len(np.unique(ordered_indices)) != ordered_indices.size:
            raise ValueError("VampPrior training indices must be unique.")
        if (ordered_indices < 0).any() or (ordered_indices >= self.adata.n_obs).any():
            raise ValueError("VampPrior training indices are out of AnnData bounds.")

        digest = ordered_indices_sha256(ordered_indices)
        if self.vamp_training_indices_sha256_ is not None:
            if self.vamp_training_indices_sha256_ != digest:
                raise RuntimeError(
                    "VampPrior was already initialized from a different training "
                    "boundary; continuing would silently change checkpoint semantics."
                )
            if self._freeze_prior_after_init:
                self.module.u_vamp_pseudo.requires_grad_(False)
            return

        rng = np.random.default_rng(self.u_prior_init_seed)
        selected = rng.choice(
            ordered_indices,
            min(ordered_indices.size, 10_000),
            replace=False,
        )
        n_components = self.module.resolved_u_prior_mixture_k
        if selected.size < n_components:
            raise ValueError(
                "The frozen training split has fewer cells than VampPrior components: "
                f"{selected.size} < {n_components}."
            )

        genes = take_matrix_rows(
            self.adata_manager.get_from_registry(REGISTRY_KEYS.X_KEY),
            selected,
        ).astype(np.float32, copy=False)
        if self.module.n_input_proteins:
            proteins = take_matrix_rows(
                self.adata_manager.get_from_registry(REGISTRY_KEYS.PROTEIN_EXP_KEY),
                selected,
            ).astype(np.float32, copy=False)
            combined = np.hstack([genes, proteins])
        else:
            combined = genes

        kmeans = KMeans(
            n_clusters=n_components,
            random_state=self.u_prior_init_seed,
            n_init="auto",
        )
        kmeans.fit(combined)
        centroids = torch.as_tensor(kmeans.cluster_centers_, dtype=torch.float32)
        safe = centroids.clamp(min=1e-6, max=20.0)
        pseudo = torch.where(
            centroids > 20.0,
            centroids,
            torch.log(torch.expm1(safe)),
        )
        if not torch.isfinite(pseudo).all():
            raise RuntimeError("Training-only VampPrior initialization produced non-finite values.")
        with torch.no_grad():
            self.module.u_vamp_pseudo.copy_(
                pseudo.to(
                    device=self.module.u_vamp_pseudo.device,
                    dtype=self.module.u_vamp_pseudo.dtype,
                )
            )
        if self._freeze_prior_after_init:
            self.module.u_vamp_pseudo.requires_grad_(False)

        self.vamp_training_indices_sha256_ = digest
        self.vamp_initialization_seed_ = self.u_prior_init_seed
        self._refresh_model_summary()

    def _resolve_donor_key(self, donor_key: str | None) -> str | None:
        """``donor_key`` as passed, else the one registered in ``setup_anndata``/``setup_mudata``."""
        if donor_key is not None:
            return donor_key
        return self.adata_manager.registry.get("setup_args", {}).get("donor_key")

    def update_sample_info(self, adata: AnnData | MuData | None = None) -> pd.DataFrame:
        """Refresh ``self.sample_info`` from ``adata`` in canonical ``sample_order`` (MrVI convention).

        Parameters
        ----------
        adata
            AnnData or MuData to use. Defaults to the object the model was set up with.
        """
        target = self.adata if adata is None else adata
        obs_df = self._get_obs_df(target)
        sample_key = self.sample_key
        order_map = {s: i for i, s in enumerate(self.sample_order)}
        str_order_map = {str(s): i for i, s in enumerate(self.sample_order)}

        def order_of(values: pd.Series) -> pd.Series:
            # A categorical column maps to a categorical, which sorts by category position.
            values = values.astype(object)
            return values.map(order_map).astype(float).fillna(values.astype(str).map(str_order_map))

        self.sample_info = (
            obs_df[[sample_key]]
            .drop_duplicates()
            .assign(_order=lambda d: order_of(d[sample_key]))
            .sort_values("_order")
            .drop(columns="_order")
            .reset_index(drop=True)
        )
        return self.sample_info

    @classmethod
    def prepare_query_anndata(
        cls,
        adata: AnnData,
        reference_model: str | Path | HDProVI,
        *,
        inplace: bool = False,
    ) -> AnnData:
        """Align a query ``AnnData`` (CITE-seq or RNA-only) to a trained reference ``HDProVI``.

        Genes and proteins are aligned by name, and sample, batch, panel, label and covariate
        columns are coded with the reference categories; see
        :func:`hdprovi.model._arches.prepare_query_anndata` for the rules and warnings.

        Parameters
        ----------
        adata
            The query cells.
        reference_model
            The trained reference: a model or the folder it was saved in.
        inplace
            Replace the contents of ``adata`` with the aligned data. By default a new object is returned.
        """
        return _prepare_query_anndata(adata, reference_model, inplace=inplace)

    @classmethod
    def prepare_query_mudata(
        cls,
        mdata: MuData,
        reference_model: str | Path | HDProVI,
        *,
        rna_mod: str | None = None,
        prot_mod: str | None = None,
    ) -> MuData:
        """Align a query ``MuData`` (full/partial CITE-seq or RNA-only) to a trained reference ``HDProVI``.

        ``rna_mod`` and ``prot_mod`` name the query's modalities; the result uses the reference's
        names. See :func:`hdprovi.model._arches.prepare_query_mudata`.

        Parameters
        ----------
        mdata
            The query cells.
        reference_model
            The trained reference: a model or the folder it was saved in.
        rna_mod
            Name of the query's RNA modality. ``None`` uses the reference's name.
        prot_mod
            Name of the query's protein modality. ``None`` uses the reference's name.
        """
        return _prepare_query_mudata(mdata, reference_model, rna_mod=rna_mod, prot_mod=prot_mod)

    @classmethod
    def load_query_data(
        cls,
        adata: AnnData | MuData,
        reference_model: str | Path | HDProVI,
        *,
        ambient_profile: AmbientProfile | None = None,
        measured_proteins_by_sample: Mapping[Any, Sequence[str]] | None = None,
        unfrozen: bool = False,
        freeze_encoder: bool = True,
        freeze_decoder: bool = True,
        freeze_reference_samples: bool = True,
        freeze_nuisance: bool = True,
        accelerator: str = "auto",
        device: str | int = "auto",
    ) -> HDProVI:
        """Map a query ``AnnData`` or ``MuData`` (CITE-seq or RNA-only) onto a reference ``HDProVI``.

        See :func:`hdprovi.model._arches.load_query_data` for how batches, covariates, measured
        proteins and a partial-panel ``ambient_profile`` are handled.

        Parameters
        ----------
        adata
            The query cells, aligned with :meth:`prepare_query_anndata` or :meth:`prepare_query_mudata`.
        reference_model
            The trained reference: a model or the folder it was saved in.
        ambient_profile
            Ambient profile of the query samples. It may cover only the measured proteins.
        measured_proteins_by_sample
            Measured proteins of each query sample. ``None`` infers them from nonzero counts.
        unfrozen
            Train every weight. It turns off the four ``freeze_`` arguments.
        freeze_encoder
            Keep the encoder of ``u`` and its prior fixed.
        freeze_decoder
            Keep the decoder, the dispersions and the network from ``u`` to ``z`` fixed.
        freeze_reference_samples
            Keep the embeddings of the reference samples fixed.
        freeze_nuisance
            Keep the weights of the ambient and nonspecific binding terms fixed.
        accelerator
            Device type, for example ``"cpu"`` or ``"gpu"``.
        device
            Device index, or ``"auto"``.
        """
        return _load_query_data(
            cls,
            adata,
            reference_model,
            ambient_profile=ambient_profile,
            measured_proteins_by_sample=measured_proteins_by_sample,
            unfrozen=unfrozen,
            freeze_encoder=freeze_encoder,
            freeze_decoder=freeze_decoder,
            freeze_reference_samples=freeze_reference_samples,
            freeze_nuisance=freeze_nuisance,
            accelerator=accelerator,
            device=device,
        )

    @classmethod
    def convert_legacy_save(
        cls,
        legacy_dir: str | Path,
        output_dir: str | Path,
        *,
        prefix: str | None = None,
        ambient_profile: AmbientProfile | None = None,
        sample_protein_mask: np.ndarray | None = None,
        overwrite: bool = False,
    ) -> Path:
        """Migrate a ``v1.0`` or pre-rename ``MrTotalVI`` checkpoint folder to ``v2.0`` format.

        See :func:`hdprovi.model._migration.convert_legacy_save`: ``ambient_profile`` only fills a
        checkpoint without one, and options removed in 1.0.0 raise.

        Parameters
        ----------
        legacy_dir
            Folder of the old checkpoint.
        output_dir
            Folder to write the converted checkpoint to.
        prefix
            File name prefix the checkpoint was saved with.
        ambient_profile
            Profile for a checkpoint that holds none.
        sample_protein_mask
            Boolean samples x proteins array of measured proteins, for a checkpoint that holds none.
        overwrite
            Allow writing into an ``output_dir`` that is not empty.
        """
        return _convert_legacy_save(
            legacy_dir,
            output_dir,
            prefix=prefix,
            ambient_profile=ambient_profile,
            sample_protein_mask=sample_protein_mask,
            overwrite=overwrite,
        )

    def get_query_ood_diagnostics(
        self,
        adata: AnnData | MuData | None = None,
        *,
        k: int = 15,
        quantile: float = 0.95,
        severe_ratio: float = 1.5,
        batch_size: int = 256,
    ) -> pd.DataFrame:
        """Score query cells for out-of-distribution shift against reference ``u`` space.

        Computes kNN distance from each query cell in ``u`` to the reference ``u`` manifold
        (when available from :meth:`load_query_data`), flags cells exceeding the reference
        ``quantile`` threshold as ``is_ood``, and adds ``distance_ratio``
        (``knn_distance_to_ref / ref_threshold``) plus ``support_tier`` (``"in_support"``,
        ``"moderate_shift"``, ``"severe_ood"``) to distinguish mild cross-study protocol shift
        from true out-of-distribution cells.

        Parameters
        ----------
        adata
            The query cells. Defaults to the object the model was set up with.
        k
            Number of nearest neighbours.
        quantile
            Quantile of the reference cells' own distances above which a query cell is flagged.
        severe_ratio
            ``distance_ratio`` above which a cell is ``"severe_ood"``. It must exceed 1.
        batch_size
            Cells per minibatch. It changes speed and memory only.
        """
        from sklearn.neighbors import NearestNeighbors

        if isinstance(k, bool) or int(k) < 1:
            raise ValueError(f"k must be a positive integer; got {k!r}.")
        if isinstance(quantile, bool) or not np.isfinite(quantile) or not (0.0 < float(quantile) < 1.0):
            raise ValueError(f"quantile must lie strictly in (0, 1); got {quantile!r}.")
        if isinstance(severe_ratio, bool) or not np.isfinite(severe_ratio) or float(severe_ratio) <= 1.0:
            raise ValueError(f"severe_ratio must be finite and > 1.0; got {severe_ratio!r}.")

        self._check_if_trained(warn=False)
        target = self._validate_anndata(adata)
        u_query = self.get_latent_representation(target, give_mean=True, give_z=False, batch_size=batch_size)
        ref_u = self._ref_u_posterior_loc
        if ref_u is None:
            raise ValueError(
                "The reference cells' u is unknown, so query cells cannot be compared with the reference. It is "
                "kept by train(), and by load() when the data are the training cells. A folder saved by 1.0.0 or an "
                "early 2.0.0 build does not record those cells: load its own saved AnnData (save_anndata=True) or "
                "train the reference again. A checkpoint written during training holds no u either: load it with "
                "the training data."
            )
        if ref_u.shape[0] < 2:
            raise ValueError(
                f"Reference u has {ref_u.shape[0]} cell(s); at least 2 reference cells are required for kNN OOD thresholds."
            )
        k_eff = min(int(k), max(ref_u.shape[0] - 1, 1))
        nn = NearestNeighbors(n_neighbors=k_eff + 1, metric="euclidean").fit(ref_u)
        ref_dists = nn.kneighbors(ref_u, return_distance=True)[0][:, 1:].mean(axis=1)
        threshold = float(np.quantile(ref_dists, float(quantile)))
        q_dists = nn.kneighbors(u_query, n_neighbors=k_eff, return_distance=True)[0].mean(axis=1)
        dist_ratio = q_dists / max(threshold, 1e-12)
        tiers = np.where(
            dist_ratio <= 1.0,
            "in_support",
            np.where(dist_ratio <= float(severe_ratio), "moderate_shift", "severe_ood"),
        )
        return pd.DataFrame(
            {
                "knn_distance_to_ref": q_dists,
                "ref_threshold": threshold,
                "distance_ratio": dist_ratio,
                "is_ood": q_dists > threshold,
                "support_tier": tiers,
            },
            index=target.obs_names,
        )

    @classmethod
    def setup_mudata(
        cls,
        mdata: MuData,
        sample_key: str | None = None,
        rna_layer: str | None = None,
        protein_layer: str | None = None,
        labels_key: str | None = None,
        batch_key: str | None = None,
        panel_key: str | None = None,
        size_factor_key: str | None = None,
        categorical_covariate_keys: list[str] | None = None,
        continuous_covariate_keys: list[str] | None = None,
        modalities: dict[str, str] | None = None,
        donor_key: str | None = None,
        **kwargs,
    ) -> None:
        """Register a :class:`~mudata.MuData` object for HDProVI training.

        Mirrors :meth:`scvi.model.TOTALVI.setup_mudata` while registering ``sample_key``
        and cell indices for hierarchical sample modeling and partial-panel/RNA-only masking.

        Parameters
        ----------
        mdata
            ``MuData`` containing RNA and protein modalities.
        sample_key
            Column in ``mdata.obs`` (or the modality specified by ``modalities["sample_key"]``
            / RNA modality) identifying the biological donor/sample for each cell.
        rna_layer
            Optional RNA count layer key; ``None`` uses ``.X`` of the RNA modality.
        protein_layer
            Optional protein count layer key; ``None`` uses ``.X`` of the protein modality.
        labels_key, batch_key, panel_key, size_factor_key
            Optional cell metadata columns.
        categorical_covariate_keys, continuous_covariate_keys
            Optional lists of technical covariate columns.
        donor_key
            Optional donor column, used as the default ``donor_key`` of the sample-level tests.
        modalities
            Mapping containing at least ``{"rna_layer": <rna_mod>, "protein_layer": <prot_mod>}``,
            and optionally modality names for ``sample_key``, ``batch_key``, ``labels_key``, etc.
        """
        if mdata is None or not hasattr(mdata, "mod"):
            raise TypeError("setup_mudata requires a MuData object; use setup_anndata for AnnData.")
        if sample_key is None:
            raise ValueError("setup_mudata requires sample_key.")
        if modalities is None:
            raise ValueError("modalities must specify at least 'rna_layer' and 'protein_layer'.")
        if "rna_layer" not in modalities or "protein_layer" not in modalities:
            raise ValueError("modalities must contain both 'rna_layer' and 'protein_layer' keys.")

        rna_mod_name = modalities["rna_layer"]
        prot_mod_name = modalities["protein_layer"]
        for mod_name in (rna_mod_name, prot_mod_name):
            if mod_name not in mdata.mod:
                raise KeyError(f"Modality {mod_name!r} is absent from mdata.mod ({list(mdata.mod)}).")

        rna_adata = mdata.mod[rna_mod_name]
        prot_adata = mdata.mod[prot_mod_name]
        if not rna_adata.obs_names.equals(mdata.obs_names):
            raise ValueError(
                f"MuData modality {rna_mod_name!r} obs_names do not match mdata.obs_names in exact order; "
                "align and reindex modalities to mdata.obs_names before calling setup_mudata()."
            )
        if not prot_adata.obs_names.equals(mdata.obs_names):
            raise ValueError(
                f"MuData modality {prot_mod_name!r} obs_names do not match mdata.obs_names in exact order; "
                "align/reindex (and zero-pad RNA-only cells in the protein modality) before calling setup_mudata()."
            )
        for mod_key, mod_name in modalities.items():
            if mod_name is not None and mod_name in mdata.mod:
                if not mdata.mod[mod_name].obs_names.equals(mdata.obs_names):
                    raise ValueError(
                        f"MuData modality {mod_name!r} (for {mod_key!r}) obs_names do not match mdata.obs_names "
                        "in exact order; align modalities before calling setup_mudata()."
                    )
        rna_mat = rna_adata.X if rna_layer is None else rna_adata.layers[rna_layer]
        prot_mat = prot_adata.X if protein_layer is None else prot_adata.layers[protein_layer]
        validate_count_matrix(rna_mat, name=f"mdata[{rna_mod_name!r}] RNA")
        validate_count_matrix(prot_mat, name=f"mdata[{prot_mod_name!r}] protein")

        def _resolve_obs_mod(arg_name: str, col_name: str | list[str] | None) -> str | None:
            if col_name is None:
                return None
            if arg_name in modalities:
                return modalities[arg_name]
            cols = [col_name] if isinstance(col_name, str) else list(col_name)
            if all(c in mdata.obs.columns for c in cols):
                return None
            if all(c in rna_adata.obs.columns for c in cols):
                return rna_mod_name
            if all(c in prot_adata.obs.columns for c in cols):
                return prot_mod_name
            raise KeyError(
                f"Columns {cols} for {arg_name!r} were not found in mdata.obs, "
                f"mdata[{rna_mod_name!r}].obs, or mdata[{prot_mod_name!r}].obs."
            )

        resolved_modalities = dict(modalities)
        resolved_modalities.setdefault("sample_key", _resolve_obs_mod("sample_key", sample_key))
        resolved_modalities.setdefault("batch_key", _resolve_obs_mod("batch_key", batch_key))
        resolved_modalities.setdefault("labels_key", _resolve_obs_mod("labels_key", labels_key))
        resolved_modalities.setdefault("panel_key", _resolve_obs_mod("panel_key", panel_key))
        resolved_modalities.setdefault("size_factor_key", _resolve_obs_mod("size_factor_key", size_factor_key))
        resolved_modalities.setdefault(
            "categorical_covariate_keys",
            _resolve_obs_mod("categorical_covariate_keys", categorical_covariate_keys),
        )
        resolved_modalities.setdefault(
            "continuous_covariate_keys",
            _resolve_obs_mod("continuous_covariate_keys", continuous_covariate_keys),
        )
        # Keep modalities dict clean for scvi's _create_modalities_attr_dict
        modalities = {k: v for k, v in resolved_modalities.items() if v is not None}
        for arg_name, keys in (
            ("size_factor_key", size_factor_key),
            ("continuous_covariate_keys", continuous_covariate_keys),
        ):
            if keys is not None:
                mod_name = modalities.get(arg_name)
                obs = mdata.mod[mod_name].obs if mod_name is not None else mdata.obs
                if arg_name == "size_factor_key":
                    _check_numeric_obs(obs, keys, None)
                else:
                    _check_numeric_obs(obs, None, keys)

        mdata.obs["_indices"] = np.arange(mdata.n_obs).astype(int)
        setup_method_args = cls._get_setup_method_args(
            cls=cls,
            mdata=mdata,
            rna_layer=rna_layer,
            protein_layer=protein_layer,
            sample_key=sample_key,
            batch_key=batch_key,
            labels_key=labels_key,
            size_factor_key=size_factor_key,
            categorical_covariate_keys=categorical_covariate_keys,
            continuous_covariate_keys=continuous_covariate_keys,
            panel_key=panel_key,
            modalities=modalities,
            donor_key=donor_key,
        )
        mod_attr = cls._create_modalities_attr_dict(modalities, setup_method_args)

        if panel_key is not None:
            batch_field = fields.MuDataCategoricalObsField(
                "panel",
                panel_key,
                mod_key=resolved_modalities.get("panel_key"),
            )
        else:
            batch_field = fields.MuDataCategoricalObsField(
                REGISTRY_KEYS.BATCH_KEY,
                batch_key,
                mod_key=mod_attr.batch_key,
            )

        mudata_fields = [
            fields.MuDataLayerField(
                REGISTRY_KEYS.X_KEY,
                rna_layer,
                mod_key=mod_attr.rna_layer,
                is_count_data=True,
                mod_required=True,
            ),
            fields.MuDataCategoricalObsField(
                REGISTRY_KEYS.LABELS_KEY,
                labels_key,
                mod_key=resolved_modalities.get("labels_key"),
            ),
            fields.MuDataCategoricalObsField(
                REGISTRY_KEYS.BATCH_KEY,
                batch_key,
                mod_key=mod_attr.batch_key,
            ),
            fields.MuDataNumericalObsField(
                REGISTRY_KEYS.SIZE_FACTOR_KEY,
                size_factor_key,
                mod_key=mod_attr.size_factor_key,
                required=False,
            ),
            fields.MuDataCategoricalJointObsField(
                REGISTRY_KEYS.CAT_COVS_KEY,
                categorical_covariate_keys,
                mod_key=mod_attr.categorical_covariate_keys,
            ),
            fields.MuDataNumericalJointObsField(
                REGISTRY_KEYS.CONT_COVS_KEY,
                continuous_covariate_keys,
                mod_key=mod_attr.continuous_covariate_keys,
            ),
            fields.MuDataProteinLayerField(
                REGISTRY_KEYS.PROTEIN_EXP_KEY,
                protein_layer,
                mod_key=mod_attr.protein_layer,
                use_batch_mask=True,
                batch_field=batch_field,
                is_count_data=True,
                mod_required=True,
            ),
            fields.MuDataCategoricalObsField(
                REGISTRY_KEYS.SAMPLE_KEY,
                sample_key,
                mod_key=resolved_modalities.get("sample_key"),
            ),
            fields.MuDataNumericalObsField(
                REGISTRY_KEYS.INDICES_KEY,
                "_indices",
                mod_key=None,
            ),
        ]
        if panel_key is not None:
            mudata_fields.insert(0, batch_field)

        adata_manager = AnnDataManager(fields=mudata_fields, setup_method_args=setup_method_args)
        adata_manager.register_fields(mdata, **kwargs)
        cls.register_manager(adata_manager)

    def get_likelihood_parameters(self, *args, **kwargs):
        """Not supported: the inherited method does not describe this likelihood.

        Use :meth:`get_protein_noise_decomposition` for protein, :meth:`get_normalized_expression` for RNA and
        protein means, or :meth:`posterior_predictive_sample` for draws.
        """
        raise NotImplementedError(
            "HDProVI does not support get_likelihood_parameters. Use get_protein_noise_decomposition, "
            "get_normalized_expression or posterior_predictive_sample."
        )

    def minify_adata(self, *args, **kwargs):
        """Not supported: minified AnnData needs latent keys HDProVI does not store."""
        raise NotImplementedError(
            "HDProVI does not support minify_adata: the minified-data path needs "
            "the TOTALVI latent posterior keys, which HDProVI does not store. "
            "See docs/user_guide.md (ArchesMixin / scArches surgery)."
        )

    def save(
        self,
        dir_path,
        prefix: str | None = None,
        overwrite: bool = False,
        save_anndata: bool = False,
        **anndata_write_kwargs,
    ) -> None:
        """Save the model checkpoint plus v2.0 metadata, ambient profile, and protein mask sidecars.

        With ``save_anndata=False`` an ``adata.h5ad`` or ``mdata.h5mu`` left in the folder by an
        earlier save is removed, so a later :meth:`load` cannot attach it to these weights.

        Parameters
        ----------
        dir_path
            Folder to save to.
        prefix
            Prefix for the file names.
        overwrite
            Replace an existing folder.
        save_anndata
            Also save the data.
        """
        protein_names = [
            str(n) for n in self.adata_manager.get_state_registry(REGISTRY_KEYS.PROTEIN_EXP_KEY).column_names
        ]
        gene_names = [str(n) for n in _get_var_names_from_manager(self.adata_manager)]
        # scvi writes the gene names of the AnnData as it is now, so it must still hold the registered genes.
        rna = self.adata
        if hasattr(rna, "mod"):
            rna = rna.mod[self.adata_manager.registry["setup_args"]["modalities"]["rna_layer"]]
        if rna is not None:
            # New names for the same genes are fine; fewer genes or another order would not fit the weights.
            names, registered = [str(n) for n in rna.var_names], set(gene_names)
            if len(names) != len(gene_names) or any(
                n != g and n in registered for n, g in zip(names, gene_names, strict=True)
            ):
                raise ValueError(
                    "Genes of the training data were removed or reordered in place since setup, so the folder "
                    "could not be loaded again; nothing was saved."
                )
        query_surgery_meta: dict[str, Any] | None = None
        if getattr(self, "_is_query_model", False):
            cfg = dict(getattr(self, "_query_surgery_config", {}) or {})
            if "n_ref_samples" not in cfg:
                cfg["n_ref_samples"] = int(getattr(self, "_n_ref_samples", 0))
            ref_counts = getattr(self, "_ref_train_cells_per_sample", None)
            query_surgery_meta = {
                "config": cfg,
                "ref_sample_names": list(getattr(self, "_ref_sample_names", [])),
                "query_sample_names": list(getattr(self, "_query_sample_names", [])),
                "ref_train_cells_per_sample": (
                    None if ref_counts is None else [int(c) for c in np.asarray(ref_counts).reshape(-1)]
                ),
            }
        sidecars = {
            "protein_names": protein_names,
            "gene_names": gene_names,
            "sample_names": [str(s) for s in self.sample_order],
            "protein_noise_model": getattr(self.module, "protein_noise_model", "totalvi"),
            "isotype_names": getattr(self, "isotype_names", None),
            "ambient_profile": getattr(self, "_ambient_profile", None),
            "sample_protein_mask": self.module.sample_protein_mask.detach().cpu().numpy().astype(bool),
            "query_surgery": query_surgery_meta,
        }
        super().save(
            dir_path,
            prefix=prefix,
            overwrite=overwrite,
            save_anndata=save_anndata,
            **anndata_write_kwargs,
        )
        if not save_anndata:
            # A data file left by another model in a reused folder would be loaded with these weights.
            for name in ("adata.h5ad", "mdata.h5mu"):
                (Path(dir_path) / f"{prefix or ''}{name}").unlink(missing_ok=True)
        # Reference cells' u, for get_query_ood_diagnostics after a reload or a saved-folder mapping.
        ref_u_path = Path(dir_path) / f"{prefix or ''}{REF_U_FILENAME}"
        if self._ref_u_posterior_loc is None:
            ref_u_path.unlink(missing_ok=True)
        else:
            np.save(ref_u_path, self._ref_u_posterior_loc, allow_pickle=False)
        write_v2_sidecars(dir_path, prefix=prefix, **sidecars)

    @classmethod
    def load(
        cls,
        dir_path,
        *args,
        hierarchy_mode_override: Literal["legacy", "centered_v2"] | None = None,
        u_encoder_mode_override: Literal["sample_conditioned", "sample_blind"] | None = None,
        allow_semantic_override: bool = False,
        **kwargs,
    ):
        """Load a checkpoint with explicit, auditable mode overrides.

        Missing mode metadata is handled by the constructor defaults. A
        differing override requires ``allow_semantic_override=True`` because it
        changes model meaning without changing tensor topology. Checkpoints saved
        as MrTotalVI (before the rename) or HDProVI v1.0 load unchanged. Pre-release
        builds (for example 1.0.0rc1) that stored options 1.0.0 removed raise
        :class:`~hdprovi.CheckpointMigrationError`. A stored reference ``u`` whose shape
        does not fit the model is ignored with a warning.

        Parameters
        ----------
        dir_path
            Folder of the saved model.
        hierarchy_mode_override
            Replaces the saved ``hierarchy_mode``. Needs ``allow_semantic_override=True``.
        u_encoder_mode_override
            Replaces the saved ``u_encoder_mode``. Needs ``allow_semantic_override=True``.
        allow_semantic_override
            Allow an override that differs from the saved mode.
        **kwargs
            Passed to :meth:`scvi.model.base.BaseModelClass.load`, for example ``adata`` and
            ``accelerator``.

        Returns
        -------
        :class:`~hdprovi.HDProVI`
            The loaded model.
        """
        if hierarchy_mode_override not in {None, "legacy", "centered_v2"}:
            raise ValueError("hierarchy_mode_override must be one of {None, 'legacy', 'centered_v2'}.")
        if u_encoder_mode_override not in {
            None,
            "sample_conditioned",
            "sample_blind",
        }:
            raise ValueError("u_encoder_mode_override must be one of {None, 'sample_conditioned', 'sample_blind'}.")

        # scvi-tools only warns on a gene mismatch and re-registers the passed adata, so the
        # trained names come from the checkpoint itself.
        bound_call = inspect.signature(TOTALVI.load).bind_partial(dir_path, *args, **kwargs)
        bound = bound_call.arguments
        query = bound.get("adata")
        prefix = bound.get("prefix")
        v2_meta, v2_ambient, v2_mask = read_v2_sidecars(dir_path, prefix=prefix)
        if query is not None:
            with _legacy_module_aliases():
                attr_dict, trained_names, _, _ = _load_saved_files(
                    dir_path,
                    False,
                    prefix=prefix,
                    map_location="cpu",
                    backup_url=bound.get("backup_url"),
                )
            saved_setup_args = (
                attr_dict.get("registry_", {}).get("setup_args", {}) if isinstance(attr_dict, dict) else {}
            )
            if hasattr(query, "mod"):
                if v2_meta is not None:
                    expected_genes = [str(n) for n in v2_meta.get("gene_names", [])]
                    expected_proteins = [str(n) for n in v2_meta["protein_names"]]
                    expected_digest = v2_meta.get("protein_feature_digest") or feature_digest(expected_proteins)
                    saved_mods = saved_setup_args.get("modalities") or {}
                    rna_mod_name = saved_mods.get("rna_layer")
                    prot_mod_name = saved_mods.get("protein_layer")
                    if rna_mod_name in query.mod:
                        rna_vars = [str(v) for v in query.mod[rna_mod_name].var_names]
                        matched_rna = rna_vars == expected_genes
                    else:
                        matched_rna = any(
                            [str(v) for v in mod.var_names] == expected_genes for mod in query.mod.values()
                        )
                    if expected_genes and not matched_rna:
                        raise FeatureMismatchError(
                            "MuData RNA modality var_names do not match the genes the checkpoint was trained on."
                        )
                    if prot_mod_name in query.mod:
                        prot_vars = [str(v) for v in query.mod[prot_mod_name].var_names]
                        matched_prot = prot_vars == expected_proteins and feature_digest(prot_vars) == expected_digest
                    else:
                        matched_prot = any(
                            [str(v) for v in mod.var_names] == expected_proteins
                            and feature_digest([str(v) for v in mod.var_names]) == expected_digest
                            for mod in query.mod.values()
                        )
                    if not matched_prot:
                        raise FeatureMismatchError(
                            "MuData protein modality var_names or order do not match the saved v2.0 checkpoint "
                            f"(expected digest {expected_digest[:12]}...)."
                        )
            else:
                if trained_names is not None and list(query.var_names) != list(trained_names):
                    raise FeatureMismatchError(
                        "adata.var_names do not match the genes the checkpoint was trained on; "
                        "subset and reorder the genes to the trained order."
                    )
                if v2_meta is not None:
                    expected_proteins = [str(n) for n in v2_meta["protein_names"]]
                    expected_digest = v2_meta.get("protein_feature_digest") or feature_digest(expected_proteins)
                    query_proteins: list[str] | None = None
                    prot_obsm_key = saved_setup_args.get("protein_expression_obsm_key")
                    if hasattr(query, "obsm") and prot_obsm_key is not None and prot_obsm_key in query.obsm:
                        mat = query.obsm[prot_obsm_key]
                        if isinstance(mat, pd.DataFrame):
                            query_proteins = [str(c) for c in mat.columns]
                    if query_proteins is not None and (
                        query_proteins != expected_proteins or feature_digest(query_proteins) != expected_digest
                    ):
                        raise FeatureMismatchError(
                            "Protein feature names or order do not match the saved v2.0 checkpoint "
                            f"(expected digest {expected_digest[:12]}...)."
                        )

        token = _LOADING_CHECKPOINT.set(True)
        mask_token = _LOADING_V2_MASK.set(v2_mask)
        amb_token = _LOADING_V2_AMBIENT.set(v2_ambient)
        try:
            allowed = list(bound.get("allowed_classes_names_list") or [])
            bound_call.arguments["allowed_classes_names_list"] = allowed + [
                name for name in _LEGACY_MODEL_NAMES if name not in allowed
            ]
            with _legacy_module_aliases():
                try:
                    model = super().load(*bound_call.args, **bound_call.kwargs)
                except TypeError as exc:
                    attr_dict, _, _, _ = _load_saved_files(dir_path, False, prefix=prefix, map_location="cpu")
                    removed = _unknown_init_options(attr_dict.get("init_params_"))
                    if removed:
                        raise CheckpointMigrationError(_removed_options_message(removed)) from exc
                    raise
        finally:
            _LOADING_V2_AMBIENT.reset(amb_token)
            _LOADING_V2_MASK.reset(mask_token)
            _LOADING_CHECKPOINT.reset(token)
        model._check_feature_names(model.adata)
        if v2_ambient is not None:
            model._ambient_profile = v2_ambient
        if v2_mask is not None:
            model.module.register_buffer(
                "sample_protein_mask",
                torch.as_tensor(v2_mask, dtype=torch.bool, device=model.device),
                persistent=False,
            )
        if v2_meta is not None:
            model.module.feature_digest = str(
                v2_meta.get("protein_feature_digest") or feature_digest(v2_meta["protein_names"])
            )
            q_meta = v2_meta.get("query_surgery")
            if isinstance(q_meta, dict) and isinstance(q_meta.get("config"), dict):
                q_cfg = dict(q_meta["config"])
                model.module.configure_query_surgery(**q_cfg)
                model._is_query_model = True
                model._n_ref_samples = int(q_cfg.get("n_ref_samples", 0))
                model._query_surgery_config = q_cfg
                model._ref_sample_names = list(q_meta.get("ref_sample_names") or [])
                model._query_sample_names = list(q_meta.get("query_sample_names") or [])
                ref_cnts = q_meta.get("ref_train_cells_per_sample")
                if ref_cnts is not None:
                    model._ref_train_cells_per_sample = np.asarray(ref_cnts, dtype=np.int64)
        loaded_hierarchy_mode = model.hierarchy_mode
        loaded_u_encoder_mode = model.u_encoder_mode
        resolved_hierarchy_mode = loaded_hierarchy_mode if hierarchy_mode_override is None else hierarchy_mode_override
        resolved_u_encoder_mode = loaded_u_encoder_mode if u_encoder_mode_override is None else u_encoder_mode_override
        changed = resolved_hierarchy_mode != loaded_hierarchy_mode or resolved_u_encoder_mode != loaded_u_encoder_mode
        if changed and not allow_semantic_override:
            raise ValueError(
                "A differing HDProVI mode override changes checkpoint semantics. "
                "Pass allow_semantic_override=True to make the change explicit."
            )
        if resolved_hierarchy_mode == "centered_v2" and not model.module._use_map:
            raise ValueError("hierarchy_mode='centered_v2' requires use_map=True.")
        if resolved_hierarchy_mode == "centered_v2" and not model.module.z_u_prior:
            raise ValueError("hierarchy_mode='centered_v2' requires z_u_prior=True.")
        if changed:
            warnings.warn(
                "Applying an explicit HDProVI semantic override while loading: "
                f"hierarchy_mode {loaded_hierarchy_mode!r} -> "
                f"{resolved_hierarchy_mode!r}; u_encoder_mode "
                f"{loaded_u_encoder_mode!r} -> {resolved_u_encoder_mode!r}.",
                UserWarning,
                stacklevel=2,
            )

        model.loaded_hierarchy_mode = loaded_hierarchy_mode
        model.loaded_u_encoder_mode = loaded_u_encoder_mode
        model.resolved_hierarchy_mode = resolved_hierarchy_mode
        model.resolved_u_encoder_mode = resolved_u_encoder_mode
        model.hierarchy_mode = resolved_hierarchy_mode
        model.u_encoder_mode = resolved_u_encoder_mode
        model.module.hierarchy_mode = resolved_hierarchy_mode
        model.module.u_encoder_mode = resolved_u_encoder_mode
        model.module.qu.u_encoder_mode = resolved_u_encoder_mode
        if model._freeze_prior_after_init and model.vamp_training_indices_sha256_ is not None:
            model.module.u_vamp_pseudo.requires_grad_(False)
        model.init_params_["non_kwargs"]["hierarchy_mode"] = resolved_hierarchy_mode
        model.init_params_["non_kwargs"]["u_encoder_mode"] = resolved_u_encoder_mode
        # residual_prior_mode="factual" exists only for centered_v2, and legacy never reads
        # it; keep it only where the constructor accepts it, so the model saves and reloads.
        if (
            resolved_hierarchy_mode != "centered_v2"
            and getattr(model.module, "residual_prior_mode", "raw_mean") != "raw_mean"
        ):
            warnings.warn(
                "residual_prior_mode='factual' applies only to centered_v2; the legacy "
                "override resets it to 'raw_mean'.",
                UserWarning,
                stacklevel=2,
            )
            model.module.residual_prior_mode = "raw_mean"
            for group in model.init_params_.values():
                if isinstance(group, dict) and "residual_prior_mode" in group:
                    group["residual_prior_mode"] = "raw_mean"
        model._refresh_model_summary()

        # A value taken from the training data is saved. One that was unknown is filled from the data attached now.
        model.sample_modal_batch_ = [
            saved if saved >= 0 else now
            for saved, now in zip(model.sample_modal_batch_, model._modal_batch_by_sample(), strict=True)
        ]
        model.sample_modal_batch_share_ = [
            saved if np.isfinite(saved) else now
            for saved, now in zip(
                getattr(model, "sample_modal_batch_share_", None) or model._modal_batch_share_by_sample(),
                model._modal_batch_share_by_sample(),
                strict=True,
            )
        ]
        if model.module.ambient_indexing == "sample":
            scale = np.asarray(model.ambient_log_scale_by_sample_, dtype=np.float64)
            scale = np.where(np.isfinite(scale), scale, np.asarray(model._ambient_log_scale_at_init))
            model.ambient_log_scale_by_sample_ = scale.tolist()
            buffer = model.module.sample_ambient_log_scale
            buffer.copy_(torch.as_tensor(np.nan_to_num(scale), dtype=buffer.dtype))
            model.module.sample_ambient_rates.copy_(model.module.ambient_profile)
        elif getattr(model.module, "ambient_indexing", "batch") == "batch":
            b_scale = getattr(model, "ambient_log_scale_by_batch_", None)
            if b_scale is not None and hasattr(model.module, "batch_ambient_log_scale"):
                buf = model.module.batch_ambient_log_scale
                arr = np.asarray(b_scale, dtype=np.float64)
                if arr.shape == tuple(buf.shape) and np.all(np.isfinite(arr)):
                    buf.copy_(torch.as_tensor(arr, dtype=buf.dtype))

        # A folder that does not record its training cells can only vouch for the AnnData saved inside it.
        digest = model._training_cells_digest()
        trained_on = model.training_cells_sha256_
        if trained_on is None:
            same_cells = query is None
        elif str(trained_on).startswith("v2:"):
            same_cells = digest == trained_on
        else:  # names-only digest of an earlier 2.0 build
            same_cells = _cells_digest(model.adata) == trained_on
        if same_cells:
            model.training_cells_sha256_ = digest
        elif trained_on is None:
            # Saved with the model, so that no later load takes these cells for the training cells.
            model.training_cells_sha256_ = "unverified"
        # A u stored by another encoder mode does not belong to this model.
        if u_encoder_mode_override is None or u_encoder_mode_override == loaded_u_encoder_mode:
            ref_u_path = Path(dir_path) / f"{prefix or ''}{REF_U_FILENAME}"
            if ref_u_path.exists():
                model._ref_u_posterior_loc = _checked_ref_u(
                    np.load(ref_u_path, allow_pickle=False),
                    n_latent_u=int(model.module.n_latent_u),
                    n_cells=model.adata.n_obs if same_cells and not getattr(model, "_is_query_model", False) else None,
                    path=ref_u_path,
                )
            elif same_cells and model.is_trained_ and not getattr(model, "_is_query_model", False):
                model._ref_u_posterior_loc = model._encode_reference_u()
        return model

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(
        self,
        max_epochs: int | None = None,
        lr: float = 2e-3,
        accelerator: str = "auto",
        devices: int | list[int] | str = "auto",
        train_size: float | None = None,
        validation_size: float | None = None,
        shuffle_set_split: bool = True,
        batch_size: int = 256,
        early_stopping: bool = True,
        early_stopping_after_kl_warmup: bool = True,
        check_val_every_n_epoch: int | None = None,
        reduce_lr_on_plateau: bool = False,
        n_steps_kl_warmup: int | None = None,
        n_epochs_kl_warmup: int | None = None,
        adversarial_classifier: bool | None = None,
        device_cache: bool = True,
        datasplitter_kwargs: dict | None = None,
        plan_kwargs: dict | None = None,
        external_indexing: list[np.ndarray] | None = None,
        **kwargs,
    ) -> None:
        """Train HDProVI after freezing any data-derived prior boundary.

        Adam ``eps=1e-8`` and ``weight_decay=1e-8`` follow released MrVI (TOTALVI: 0.01
        and 1e-6); set them through ``plan_kwargs`` (keys you pass there win). ``lr=2e-3``
        and no plateau schedule also follow MrVI (TOTALVI: ``lr=4e-3`` with a schedule);
        both are arguments of this method and overwrite the same keys in ``plan_kwargs``.
        Early stopping, batch size and clipping keep their TOTALVI defaults.

        ``max_epochs=None`` trains 150 epochs with a KL warm-up of 100 epochs, the schedule
        the package was benchmarked with (5,000 to 122,192 cells). With another
        ``max_epochs`` the warm-up takes two thirds of it, at most 100 epochs. Pass
        ``n_epochs_kl_warmup`` or ``n_steps_kl_warmup`` to set it yourself. Query models
        keep the scvi-tools schedule (epochs from the number of cells, warm-up over
        ``0.75 * n_obs`` steps).

        Early stopping monitors ``elbo_validation`` (the scvi-tools default), which is
        cell-weighted: its reconstruction and KL terms are plain per-cell sums. With
        ``scale_observations=True`` the training loss weights cells by donor, so
        ``elbo_validation`` is not the quantity being minimised. The training plan then also
        logs ``donor_balanced_loss_train`` and ``donor_balanced_loss_validation``, equal to
        the weighted loss the module trains on. They are for monitoring only and do not
        change the loss, the monitor or when training stops.

        Data-initialized Vamp pseudo-inputs are resolved from the exact training
        indices before the first optimizer step. Pass ``accelerator='cpu'``
        explicitly to suppress the no-GPU warning.

        Parameters
        ----------
        max_epochs
            Passes over the training cells. ``None`` gives 150; see above.
        lr
            Learning rate.
        accelerator
            Device type: ``"auto"``, ``"cpu"`` or ``"gpu"``.
        devices
            Devices to use, as in the Lightning trainer.
        train_size
            Share of cells to train on. ``None`` uses the scvi-tools default of 0.9.
        validation_size
            Share of cells held out for validation. ``None`` takes the rest.
        shuffle_set_split
            Shuffle cells before the split into training and validation cells.
        batch_size
            Cells per minibatch.
        early_stopping
            Stop when ``elbo_validation`` no longer improves.
        early_stopping_after_kl_warmup
            Do not stop before the KL warm-up ends.
        check_val_every_n_epoch
            Epochs between validation checks. ``None`` uses the scvi-tools rule.
        reduce_lr_on_plateau
            Lower the learning rate when the validation loss stalls.
        n_steps_kl_warmup
            KL warm-up length in minibatches. Used when ``n_epochs_kl_warmup`` is ``None``.
        n_epochs_kl_warmup
            KL warm-up length in epochs. It wins over ``n_steps_kl_warmup``.
        adversarial_classifier
            Train a classifier that mixes batches in the latent space. ``None`` keeps the model's own setting.
        device_cache
            When ``True`` (default), cache the registered dataset tensors on the CUDA device
            during training when free VRAM permits. Set ``False`` on shared or memory-constrained
            GPUs to stream minibatches from host memory instead.
        datasplitter_kwargs
            Extra arguments of :class:`scvi.dataloaders.DataSplitter`.
        plan_kwargs
            Extra arguments of the training plan. Arguments of this method win.
        external_indexing
            Cell positions of the training, validation and test sets, to set the split yourself.
        """
        empty_trainable = self._empty_sample_positions
        if getattr(self, "_is_query_model", False):
            n_ref = int(getattr(self, "_n_ref_samples", 0))
            empty_trainable = [p for p in empty_trainable if p >= n_ref]
        if empty_trainable:
            raise ValueError(
                f"Donors at index positions {empty_trainable} have no cells "
                "in the AnnData of this model, so their embeddings cannot be trained. "
                "Train on an AnnData that holds every registered donor. A loaded model may "
                "still be used for inference on a subset."
            )
        if accelerator == "auto":
            if torch.cuda.is_available():
                accelerator = "gpu"
            else:
                warnings.warn(
                    "No CUDA device found — HDProVI will train on CPU. "
                    "Pass accelerator='cpu' to suppress this warning, or "
                    "run on a GPU node.",
                    UserWarning,
                    stacklevel=2,
                )

        if not getattr(self, "_is_query_model", False):
            if max_epochs is None and self.adata.n_obs < MIN_CELLS_DEFAULT_SCHEDULE:
                warnings.warn(
                    f"The default schedule was tested on data sets above {MIN_CELLS_DEFAULT_SCHEDULE} cells; this one "
                    f"has {self.adata.n_obs}. With few cells some fits miss donor effects. Fit several seeds and compare with "
                    f"train(max_epochs=400, n_steps_kl_warmup={int(0.75 * self.adata.n_obs)}), which missed fewer in "
                    "simulations but leaves more background in the native counts.",
                    UserWarning,
                    stacklevel=2,
                )
            max_epochs, n_epochs_kl_warmup = _reference_schedule(max_epochs, n_epochs_kl_warmup, n_steps_kl_warmup)

        self._warn_inherited_training_schedule(
            max_epochs=max_epochs,
            train_size=train_size,
            batch_size=batch_size,
            n_steps_kl_warmup=n_steps_kl_warmup,
            n_epochs_kl_warmup=n_epochs_kl_warmup,
            adversarial_classifier=adversarial_classifier,
        )

        # TOTALVI.train() overwrites these plan_kwargs keys with its own arguments
        # (scvi/model/_totalvi.py:321-329). Keep that precedence, but say so.
        effective = {
            "lr": lr,
            "adversarial_classifier": (
                self._use_adversarial_classifier if adversarial_classifier is None else adversarial_classifier
            ),
            "reduce_lr_on_plateau": reduce_lr_on_plateau,
            "n_epochs_kl_warmup": n_epochs_kl_warmup,
            "n_steps_kl_warmup": (int(0.75 * self.adata.n_obs) if n_steps_kl_warmup is None else n_steps_kl_warmup),
        }
        ignored = {
            key: (value, effective[key])
            for key, value in (plan_kwargs or {}).items()
            if key in effective and value != effective[key]
        }
        if ignored:
            details = ", ".join(f"{key}={given!r} (used {used!r})" for key, (given, used) in ignored.items())
            warnings.warn(
                f"plan_kwargs values ignored, train() arguments win: {details}. Pass these to train() directly.",
                UserWarning,
                stacklevel=2,
            )

        plan_kwargs = {**DEFAULT_PLAN_KWARGS, **(plan_kwargs or {})}
        w_pro = self.module.protein_likelihood_weight
        if w_pro != 1.0 and "pro_recons_weight" in plan_kwargs:
            if plan_kwargs["pro_recons_weight"] != w_pro:
                raise ValueError(
                    f"plan_kwargs pro_recons_weight={plan_kwargs['pro_recons_weight']!r} conflicts with "
                    f"protein_likelihood_weight={w_pro!r}. Set the weight once, on the model."
                )
            # Equal values: the module already applies the weight, so do not apply it twice.
            plan_kwargs = {k: v for k, v in plan_kwargs.items() if k != "pro_recons_weight"}

        # Distribution argument checks only raise, never change a value, and on a GPU each
        # one waits for the device. Skip them while fitting and restore the setting after.
        validate_args = torch.distributions.Distribution._validate_args
        torch.distributions.Distribution.set_default_validate_args(False)
        # scvi's default logger writes each logged value into a pandas DataFrame as it comes;
        # this one builds the same history once, when it is read. A logger, a log directory
        # or a strategy given by the caller keeps scvi's own choice.
        if not any(key in kwargs for key in ("logger", "log_save_dir", "strategy")):
            kwargs["logger"] = _BufferedSimpleLogger()
        # Gate early stopping behind KL warm-up completion so training never halts while
        # kl_weight < 1.0 (unless the caller explicitly set min_epochs or max_epochs is smaller).
        if early_stopping and early_stopping_after_kl_warmup and "min_epochs" not in kwargs:
            if n_epochs_kl_warmup is not None and int(n_epochs_kl_warmup) > 0:
                kl_warmup_epochs = int(n_epochs_kl_warmup)
            else:
                eff_bs = max(int(batch_size or settings.batch_size), 1)
                eff_train_frac = 0.9 if train_size is None else float(train_size)
                n_train_est = max(int(round(self.adata.n_obs * eff_train_frac)), 1)
                steps_per_epoch = max(math.ceil(n_train_est / eff_bs), 1)
                kl_warmup_epochs = math.ceil(int(effective["n_steps_kl_warmup"]) / steps_per_epoch)
            if max_epochs is not None:
                kl_warmup_epochs = min(kl_warmup_epochs, int(max_epochs))
            if kl_warmup_epochs > 1:
                kwargs["min_epochs"] = kl_warmup_epochs
        # What a fit that raises, or one that leaves the u encoder as it was, gives back. The stored u is set
        # aside first, so a checkpoint written during the fit never holds the old one.
        is_query = getattr(self, "_is_query_model", False)
        u_encoder = self._u_encoder_state()
        previous_u, previous_cells = self._ref_u_posterior_loc, self.training_cells_sha256_
        previous_vamp = self.vamp_training_indices_sha256_
        previous_pseudo = self.module.u_vamp_pseudo.detach().clone() if self._init_prior_from_data else None
        was_training = self.module.training
        self._ref_u_posterior_loc = None
        self.training_cells_sha256_ = None if is_query else self._training_cells_digest()

        def u_encoder_unchanged() -> bool:
            return all(torch.equal(value, u_encoder[name]) for name, value in self._u_encoder_state().items())

        try:
            # scvi-tools leaves the module in eval mode after a fit and after load, and
            # Lightning >= 2.6 no longer switches it back at fit start. A second train() call
            # would then run without dropout and skip the u-invariance penalty.
            self.module.train()
            resolved_datasplitter_kwargs = dict(datasplitter_kwargs or {})
            if issubclass(self._data_splitter_cls, DataSplitter):
                resolved_datasplitter_kwargs["device_cache"] = bool(device_cache)
            resolved_external_indexing = external_indexing
            if self._init_prior_from_data:
                splitter = self._data_splitter_cls(
                    self.adata_manager,
                    train_size=train_size,
                    validation_size=validation_size,
                    shuffle_set_split=shuffle_set_split,
                    batch_size=batch_size or settings.batch_size,
                    external_indexing=external_indexing,
                    **resolved_datasplitter_kwargs,
                )
                splitter.setup()
                resolved_external_indexing = [
                    np.asarray(splitter.train_idx, dtype=np.int64),
                    np.asarray(splitter.val_idx, dtype=np.int64),
                    np.asarray(splitter.test_idx, dtype=np.int64),
                ]
                self._initialize_vamp_from_training_indices(splitter.train_idx)
            result = super().train(
                max_epochs=max_epochs,
                lr=lr,
                accelerator=accelerator,
                devices=devices,
                train_size=train_size,
                validation_size=validation_size,
                shuffle_set_split=shuffle_set_split,
                batch_size=batch_size,
                early_stopping=early_stopping,
                check_val_every_n_epoch=check_val_every_n_epoch,
                reduce_lr_on_plateau=reduce_lr_on_plateau,
                n_steps_kl_warmup=n_steps_kl_warmup,
                n_epochs_kl_warmup=n_epochs_kl_warmup,
                adversarial_classifier=adversarial_classifier,
                datasplitter_kwargs=resolved_datasplitter_kwargs or None,
                plan_kwargs=plan_kwargs,
                external_indexing=resolved_external_indexing,
                **kwargs,
            )
        except BaseException:
            if previous_vamp is None and self._init_prior_from_data:
                self.vamp_training_indices_sha256_ = None
                with torch.no_grad():
                    self.module.u_vamp_pseudo.copy_(previous_pseudo)
                self._refresh_model_summary()
            if u_encoder_unchanged():
                self._ref_u_posterior_loc, self.training_cells_sha256_ = previous_u, previous_cells
                self.module.train(was_training)
            raise
        finally:
            torch.distributions.Distribution.set_default_validate_args(validate_args)
        self.module.restore_frozen_reference_rows()
        self._record_train_cells_per_sample()
        if not is_query and self.is_trained_:
            if all(bool(torch.isfinite(p).all()) for p in self.module.parameters()):
                self._ref_u_posterior_loc = self._encode_reference_u()
            else:
                warnings.warn(
                    "The fit diverged: some weights are not finite, so the reference u was not computed. "
                    "Lower lr and train a new model.",
                    UserWarning,
                    stacklevel=2,
                )
        elif u_encoder_unchanged():  # a query model holds no reference cells to encode again
            self._ref_u_posterior_loc = previous_u
        return result

    def _record_train_cells_per_sample(self) -> None:
        """Count training cells per donor from the resolved split and warn on empty donors."""
        train_indices = getattr(self, "train_indices_", None)
        if train_indices is None:
            self.n_train_cells_per_sample_ = None
            return
        sample_codes = np.asarray(
            self.adata_manager.get_from_registry(REGISTRY_KEYS.SAMPLE_KEY),
            dtype=np.int64,
        ).reshape(-1)
        self.n_train_cells_per_sample_ = np.bincount(
            sample_codes[np.asarray(train_indices, dtype=np.int64)],
            minlength=len(self.sample_order),
        )
        if getattr(self, "_is_query_model", False):
            n_ref = int(getattr(self, "_n_ref_samples", 0))
            if n_ref > 0:
                ref_counts = getattr(self, "_ref_train_cells_per_sample", None)
                if ref_counts is not None and len(ref_counts) == n_ref:
                    self.n_train_cells_per_sample_[:n_ref] = np.asarray(ref_counts, dtype=np.int64)
                else:
                    self.n_train_cells_per_sample_[:n_ref] = np.maximum(self.n_train_cells_per_sample_[:n_ref], 1)
        untrained = np.asarray(self.sample_order)[self.n_train_cells_per_sample_ == 0]
        if untrained.size:
            warnings.warn(
                f"Donors {untrained.tolist()} have no training cells, so their observed "
                "response never entered the likelihood. Counterfactual outputs for these "
                "targets are not backed by training data; see train_support.",
                UserWarning,
                stacklevel=3,
            )

    def _warn_inherited_training_schedule(
        self,
        *,
        max_epochs: int | None,
        train_size: float | None,
        batch_size: int | None,
        n_steps_kl_warmup: int | None,
        n_epochs_kl_warmup: int | None,
        adversarial_classifier: bool | None,
    ) -> None:
        """Warn about two TOTALVI training defaults that act on the u/z hierarchy."""
        use_adversary = self._use_adversarial_classifier if adversarial_classifier is None else adversarial_classifier
        if use_adversary:
            warnings.warn(
                "The TOTALVI adversarial batch classifier is on and acts on z = u + eps, "
                "not on u alone (TOTALVI turns it on when a protein is missing "
                "in some batch). It "
                "can penalise donor information carried by eps when donors are nested "
                "in batches. Pass adversarial_classifier=False to turn it off.",
                UserWarning,
                stacklevel=3,
            )

        n_obs = self.adata.n_obs
        if max_epochs is None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                epochs = get_max_epochs_heuristic(n_obs)
        else:
            epochs = max_epochs
        steps_per_epoch = int(np.ceil(n_obs * (train_size or 0.9) / (batch_size or settings.batch_size)))
        # The plan tests truthiness, so n_epochs_kl_warmup=0 falls back to steps. The
        # epoch schedule reaches 1 at epoch index n_epochs_kl_warmup, and the last
        # epoch index is max_epochs - 1.
        if n_epochs_kl_warmup:
            needed = n_epochs_kl_warmup * steps_per_epoch
            available = (epochs - 1) * steps_per_epoch
        else:
            needed = n_steps_kl_warmup if n_steps_kl_warmup is not None else int(0.75 * n_obs)
            available = epochs * steps_per_epoch
        if needed > available:
            warnings.warn(
                f"KL warm-up needs about {needed} steps but training provides about "
                f"{available} (max_epochs={epochs}), so kl_weight stops near "
                f"{available / needed:.2f} instead of 1. This down-weights the u and eps "
                "priors. Pass max_epochs, n_steps_kl_warmup or n_epochs_kl_warmup to "
                "make the schedule finish. The estimate ignores early stopping, "
                "external_indexing and validation_size.",
                UserWarning,
                stacklevel=3,
            )

    # ------------------------------------------------------------------
    # Data registration
    # ------------------------------------------------------------------

    @classmethod
    @setup_anndata_dsp.dedent
    def setup_anndata(
        cls,
        adata: AnnData,
        protein_expression_obsm_key: str,
        sample_key: str,
        labels_key: str | None = None,
        protein_names_uns_key: str | None = None,
        batch_key: str | None = None,
        panel_key: str | None = None,
        layer: str | None = None,
        size_factor_key: str | None = None,
        categorical_covariate_keys: list[str] | None = None,
        continuous_covariate_keys: list[str] | None = None,
        donor_key: str | None = None,
        **kwargs,
    ):
        """%(summary)s.

        Parameters
        ----------
        %(param_adata)s
        protein_expression_obsm_key
            Key in ``adata.obsm`` for raw, finite, non-negative, integer-like
            protein counts. Every value is validated before registration.
        sample_key
            Key in ``adata.obs`` identifying the donor/sample for each cell.
            Each unique value becomes one row in the per-sample embedding table.
        labels_key
            Optional label metadata. Registration alone never changes the
            objective; label supervision requires explicit constructor opt-in.
        protein_names_uns_key
            Key in ``adata.uns`` for protein names.
        %(param_batch_key)s
        panel_key
            Key in ``adata.obs`` for the panel used to measure proteins.
        donor_key
            Optional key in ``adata.obs`` of the donor behind each sample. Sample-level tests
            (:meth:`differential_abundance_test`, :meth:`sample_group_test`) use it as their
            ``donor_key`` when none is passed.
        %(param_layer)s
        %(param_size_factor_key)s
        %(param_cat_cov_keys)s
        %(param_cont_cov_keys)s

        Returns
        -------
        %(returns)s
        """
        validate_anndata_counts(
            adata,
            layer=layer,
            protein_expression_obsm_key=protein_expression_obsm_key,
        )
        # Pure check: a DataFrame/uns conflict or duplicate names raise. Non-string labels
        # stay allowed here, as before; paths that need strings check them later.
        authoritative_protein_names(
            adata,
            protein_expression_obsm_key=protein_expression_obsm_key,
            protein_names_uns_key=protein_names_uns_key,
            required=False,
            require_strings=False,
        )
        _check_numeric_obs(adata.obs, size_factor_key, continuous_covariate_keys)
        if donor_key is not None and donor_key not in adata.obs:
            raise KeyError(f"donor_key={donor_key!r} is not a column of adata.obs.")
        # Add integer index column required by compute_local_statistics
        adata.obs["_indices"] = np.arange(adata.n_obs).astype(int)

        setup_method_args = cls._get_setup_method_args(**locals())

        # The panel field mirrors TOTALVI: insert at position 0 when panel_key provided
        if panel_key is not None:
            batch_field = fields.CategoricalObsField("panel", panel_key)
        else:
            batch_field = fields.CategoricalObsField(REGISTRY_KEYS.BATCH_KEY, batch_key)

        anndata_fields = [
            fields.LayerField(REGISTRY_KEYS.X_KEY, layer, is_count_data=True),
            fields.CategoricalObsField(REGISTRY_KEYS.LABELS_KEY, labels_key),
            fields.CategoricalObsField(REGISTRY_KEYS.BATCH_KEY, batch_key),
            fields.NumericalObsField(REGISTRY_KEYS.SIZE_FACTOR_KEY, size_factor_key, required=False),
            fields.CategoricalJointObsField(REGISTRY_KEYS.CAT_COVS_KEY, categorical_covariate_keys),
            fields.NumericalJointObsField(REGISTRY_KEYS.CONT_COVS_KEY, continuous_covariate_keys),
            fields.ProteinObsmField(
                REGISTRY_KEYS.PROTEIN_EXP_KEY,
                protein_expression_obsm_key,
                use_batch_mask=True,
                batch_field=batch_field,
                colnames_uns_key=protein_names_uns_key,
                is_count_data=True,
            ),
            # HDProVI-specific: donor/sample axis
            fields.CategoricalObsField(REGISTRY_KEYS.SAMPLE_KEY, sample_key),
            # Cell indices for batched counterfactual inference
            fields.NumericalObsField(REGISTRY_KEYS.INDICES_KEY, "_indices"),
        ]
        if panel_key is not None:
            # Mirrors TOTALVI: panel field also registered at position 0
            anndata_fields.insert(0, fields.CategoricalObsField("panel", panel_key))

        adata_manager = AnnDataManager(fields=anndata_fields, setup_method_args=setup_method_args)
        adata_manager.register_fields(adata, **kwargs)
        cls.register_manager(adata_manager)

    # ------------------------------------------------------------------
    # u-space statistical APIs
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # ADR-0011: ambient- and isotype-aware protein noise model
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_sample_protein_mask(
        manager: AnnDataManager,
        *,
        measured_proteins_by_sample: Mapping[Any, Sequence[str]] | None,
        override_missing_proteins: bool = False,
    ) -> np.ndarray:
        """Resolve ``(n_samples, n_proteins)`` boolean measurement mask from registry or explicit map."""
        prot_names = [str(n) for n in manager.get_state_registry(REGISTRY_KEYS.PROTEIN_EXP_KEY).column_names]
        sample_order = [str(s) for s in manager.get_state_registry(REGISTRY_KEYS.SAMPLE_KEY).categorical_mapping]
        n_samples = len(sample_order)
        n_proteins = len(prot_names)

        if measured_proteins_by_sample is not None:
            by_sample = {str(k): [str(p) for p in v] for k, v in measured_proteins_by_sample.items()}
            unknown_samples = sorted(set(by_sample) - set(sample_order))
            if unknown_samples:
                raise MaskConfigurationError(
                    f"measured_proteins_by_sample contains unknown sample(s): {unknown_samples}."
                )
            missing_samples = sorted(set(sample_order) - set(by_sample))
            if missing_samples:
                raise MaskConfigurationError(
                    f"measured_proteins_by_sample is missing registered sample(s): {missing_samples}."
                )
            prot_to_idx = {p: i for i, p in enumerate(prot_names)}
            mask = np.zeros((n_samples, n_proteins), dtype=bool)
            for s_idx, sid in enumerate(sample_order):
                listed = by_sample[sid]
                unknown_prots = sorted(set(listed) - set(prot_to_idx))
                if unknown_prots:
                    raise MaskConfigurationError(
                        f"measured_proteins_by_sample[{sid!r}] contains unknown protein(s): {unknown_prots}."
                    )
                for p in listed:
                    mask[s_idx, prot_to_idx[p]] = True
            return mask

        if override_missing_proteins:
            return np.ones((n_samples, n_proteins), dtype=bool)

        prot_mat = manager.get_from_registry(REGISTRY_KEYS.PROTEIN_EXP_KEY)
        sample_codes = np.asarray(manager.get_from_registry(REGISTRY_KEYS.SAMPLE_KEY)).reshape(-1).astype(int)
        if hasattr(prot_mat, "toarray"):
            prot_arr = np.asarray(prot_mat.toarray(), dtype=np.float64)
        elif isinstance(prot_mat, pd.DataFrame):
            prot_arr = prot_mat.to_numpy(dtype=np.float64)
        else:
            prot_arr = np.asarray(prot_mat, dtype=np.float64)

        mask = np.ones((n_samples, n_proteins), dtype=bool)
        for s_idx in range(n_samples):
            rows = sample_codes == s_idx
            if rows.any():
                mask[s_idx] = prot_arr[rows].sum(axis=0) > 0
        if not mask.all():
            n_rna_only = int((~mask.any(axis=1)).sum())
            n_partial = int((mask.any(axis=1) & ~mask.all(axis=1)).sum())
            logger.info(
                "Auto-inferred sample_protein_mask: %d RNA-only sample(s) and %d partial-panel sample(s) "
                "across %d registered samples. Pass override_missing_proteins=True to disable auto-inference.",
                n_rna_only,
                n_partial,
                n_samples,
            )
        return mask

    def _get_obs_df(self, adata=None) -> pd.DataFrame:
        """Return an obs DataFrame containing ``sample_key`` and covariates for AnnData or MuData."""
        target = self.adata if adata is None else adata
        if not hasattr(target, "mod"):
            return target.obs
        obs = target.obs.copy()
        setup_args = self.adata_manager.registry.get("setup_args", {})
        modalities = setup_args.get("modalities") or {}
        # Explicitly registered modality columns take precedence over stale top-level mdata.obs copies.
        for arg_name in ("sample_key", "batch_key", "labels_key", "panel_key", "size_factor_key"):
            col_name = setup_args.get(arg_name)
            mod_name = modalities.get(arg_name)
            if col_name is not None and mod_name in target.mod and col_name in target.mod[mod_name].obs.columns:
                obs[col_name] = target.mod[mod_name].obs[col_name].reindex(obs.index)
        for arg_name in ("categorical_covariate_keys", "continuous_covariate_keys"):
            col_names = setup_args.get(arg_name) or ()
            mod_name = modalities.get(arg_name)
            if mod_name in target.mod:
                mod_obs = target.mod[mod_name].obs
                for col_name in col_names:
                    if col_name in mod_obs.columns:
                        obs[col_name] = mod_obs[col_name].reindex(obs.index)
        rna_mod = modalities.get("rna_layer")
        candidate_mods = [m for m in [modalities.get("sample_key"), rna_mod, *target.mod.keys()] if m in target.mod]
        for mod_name in dict.fromkeys(candidate_mods):
            mod_obs = target.mod[mod_name].obs
            for col in mod_obs.columns:
                if col not in obs.columns:
                    obs[col] = mod_obs[col].reindex(obs.index)
        return obs

    def _configure_protein_noise(
        self,
        protein_noise_model,
        protein_background_source,
        ambient_profile,
        isotype_names,
        ambient_burden_prior,
        n_nuisance,
        background_mixing_reg=1e-3,
        nonspecific_nonnegative=False,
        nonspecific_isotype_reg=0.0,
        *,
        ambient_efficiency="scaled",
        sample_key: str | None = None,
        sample_protein_mask: np.ndarray | None = None,
    ) -> None:
        names = [str(n) for n in self.adata_manager.get_state_registry(REGISTRY_KEYS.PROTEIN_EXP_KEY).column_names]
        sample_order = [
            str(s) for s in self.adata_manager.get_state_registry(REGISTRY_KEYS.SAMPLE_KEY).categorical_mapping
        ]
        # Profile rows are keyed like _coerce_row_key, so a float id 1.0 finds the row "1".
        sample_row_keys = [
            _coerce_row_key(s)
            for s in self.adata_manager.get_state_registry(REGISTRY_KEYS.SAMPLE_KEY).categorical_mapping
        ]
        prot_digest = feature_digest(names)
        if sample_protein_mask is None:
            sample_protein_mask = np.ones((len(sample_order), len(names)), dtype=bool)
        if protein_noise_model != "totalvi" and ambient_profile is None:
            raise ValueError(
                f"protein_noise_model={protein_noise_model!r} needs `ambient_profile` (from estimate_adt_ambient) "
                "and, for 'ambient_isotype', `isotype_names`. Pass protein_noise_model='totalvi' to fit without them."
            )

        sample_ambient_rates: np.ndarray | None = None
        sample_ambient_log_scale: np.ndarray | None = None
        if isinstance(ambient_profile, dict):
            # One profile per registered batch (ADR-0011 C4 alternative), stacked in
            # the batch registry order.
            # Batch categories may be numeric; match profile keys by their string form,
            # with whole-number floats written as ints so 1, 1.0 and np.int64(1) agree.
            def batch_name(value) -> str:
                if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, (bool, np.bool_)):
                    if float(value).is_integer():
                        return str(int(value))
                return str(value)

            batches = [
                batch_name(b)
                for b in self.adata_manager.get_state_registry(REGISTRY_KEYS.BATCH_KEY).categorical_mapping
            ]
            by_name = {batch_name(k): v for k, v in ambient_profile.items()}
            if len(by_name) != len(ambient_profile):
                raise ValueError("ambient_profile has keys that collide as strings (for example 1 and '1').")
            not_profiles = sorted(k for k, v in by_name.items() if not isinstance(v, AmbientProfile))
            if not_profiles:
                raise TypeError(f"ambient_profile values must be AmbientProfile objects; check batches {not_profiles}.")
            unknown = sorted(set(by_name) - set(batches))
            if unknown:
                raise ValueError(f"ambient_profile has keys that match no registered batch: {unknown}.")
            missing = sorted(set(batches) - set(by_name))
            if missing:
                raise ValueError(f"No ambient profile for batches {missing}.")
            parts = [by_name[b].aligned(names) for b in batches]
            stacked = AmbientProfile(
                feature_names=names,
                profile=np.stack([p.profile for p in parts]),
                log1p_mean=np.stack([p.log1p_mean for p in parts]),
                log1p_sd=np.stack([p.log1p_sd for p in parts]),
                dsb_log_mean=np.stack([p.dsb_log_mean for p in parts]),
                dsb_log_sd=np.stack([p.dsb_log_sd for p in parts]),
                n_cell_free=sum(p.n_cell_free for p in parts),
                settings={"per_batch": batches},
                droplet_counts=(
                    None
                    if any(p.droplet_counts is None for p in parts)
                    else np.stack([p.droplet_counts for p in parts])
                ),
                index=tuple(batches),
                index_key="batch",
                n_empty_droplets={b: by_name[b].n_cell_free for b in batches},
            )
            profile = stacked
        elif ambient_profile is not None:
            if not isinstance(ambient_profile, AmbientProfile):
                raise TypeError(f"ambient_profile must be an AmbientProfile or dict; got {type(ambient_profile)}.")
            profile = ambient_profile.align_to_features(names)
            if profile.index_key is None and profile.profile.ndim == 2:
                raise AmbientProfileError(
                    "Multi-row AmbientProfile requires a non-None index_key (e.g. 'sample' or 'lane')."
                )
            if profile.index_key is not None:
                # Dual sample- or lane-indexed AmbientProfile; RNA-only samples do not require empty droplets.
                has_prot_sample = sample_protein_mask.any(axis=1)
                citeseq_samples = [s for s, ok in zip(sample_row_keys, has_prot_sample, strict=True) if ok]
                if self._profile_is_sample_indexed(profile.index_key, sample_key):
                    if len(citeseq_samples) == len(sample_row_keys):
                        sample_ambient_rates = profile.align_to_samples(sample_row_keys)
                    else:
                        sample_ambient_rates = np.full(
                            (len(sample_row_keys), len(names)), 1.0 / len(names), dtype=np.float64
                        )
                        if citeseq_samples:
                            aligned_cite = profile.align_to_samples(citeseq_samples)
                            cite_idx = [i for i, ok in enumerate(has_prot_sample) if ok]
                            sample_ambient_rates[cite_idx] = aligned_cite
                    if profile.droplet_counts is not None and profile.n_empty_droplets is not None and profile.index:
                        idx_map = {_coerce_row_key(k): i for i, k in enumerate(profile.index)}
                        row_totals = np.atleast_2d(np.asarray(profile.droplet_counts, dtype=np.float64)).sum(axis=-1)
                        log_scales = np.zeros(len(sample_row_keys), dtype=np.float64)
                        for s_i, (sid, ok) in enumerate(zip(sample_row_keys, has_prot_sample, strict=True)):
                            sid_k = _coerce_row_key(sid)
                            if ok and sid_k in idx_map:
                                n_emp = max(int(profile.n_empty_droplets.get(sid_k, 1)), 1)
                                mean_emp = float(row_totals[idx_map[sid_k]]) / n_emp
                                log_scales[s_i] = float(np.log(max(mean_emp, 1e-3)))
                        sample_ambient_log_scale = log_scales
                else:
                    obs_df = self._get_obs_df(self.adata)
                    if sample_key is None or profile.index_key not in obs_df.columns:
                        raise AmbientProfileError(
                            f"AmbientProfile.index_key={profile.index_key!r} is absent from obs columns."
                        )
                    _, info = validate_sample_metadata(
                        obs_df,
                        sample_key=sample_key,
                        covariate_keys=[profile.index_key],
                    )
                    info_by_key = {_coerce_row_key(k): info.loc[k, profile.index_key] for k in info.index}
                    present_citeseq = [
                        s for s in citeseq_samples if _coerce_row_key(s) in info_by_key or not _LOADING_CHECKPOINT.get()
                    ]
                    missing_in_obs = [s for s in present_citeseq if _coerce_row_key(s) not in info_by_key]
                    if missing_in_obs:
                        raise AmbientProfileError(
                            f"Registered sample(s) {missing_in_obs} are missing from obs[{sample_key!r}] "
                            f"when resolving AmbientProfile.index_key={profile.index_key!r}."
                        )
                    sample_to_group = {
                        _coerce_row_key(s): _coerce_row_key(info_by_key[_coerce_row_key(s)]) for s in present_citeseq
                    }
                    sample_ambient_rates = np.full(
                        (len(sample_row_keys), len(names)), 1.0 / len(names), dtype=np.float64
                    )
                    if present_citeseq:
                        present_keys = [_coerce_row_key(s) for s in present_citeseq]
                        aligned_cite = profile.align_to_samples(present_keys, sample_to_group=sample_to_group)
                        present_set = set(present_citeseq)
                        cite_idx = [i for i, s in enumerate(sample_row_keys) if s in present_set]
                        sample_ambient_rates[cite_idx] = aligned_cite
                    if profile.droplet_counts is not None and profile.n_empty_droplets is not None and profile.index:
                        idx_map = {_coerce_row_key(k): i for i, k in enumerate(profile.index)}
                        row_totals = np.atleast_2d(np.asarray(profile.droplet_counts, dtype=np.float64)).sum(axis=-1)
                        log_scales = np.zeros(len(sample_row_keys), dtype=np.float64)
                        for s_i, (sid, ok) in enumerate(zip(sample_row_keys, has_prot_sample, strict=True)):
                            sid_k = _coerce_row_key(sid)
                            if ok and sid_k in sample_to_group:
                                grp_k = sample_to_group[sid_k]
                                if grp_k in idx_map:
                                    n_emp = max(int(profile.n_empty_droplets.get(grp_k, 1)), 1)
                                    mean_emp = float(row_totals[idx_map[grp_k]]) / n_emp
                                    log_scales[s_i] = float(np.log(max(mean_emp, 1e-3)))
                        sample_ambient_log_scale = log_scales
        else:
            profile = None
        if profile is not None:
            for stat in ("profile", "log1p_mean", "log1p_sd", "dsb_log_mean", "dsb_log_sd"):
                if not np.all(np.isfinite(getattr(profile, stat))):
                    raise ValueError(f"ambient_profile.{stat} must be finite.")
        isotype_mask = None
        if isotype_names is not None:
            if isinstance(isotype_names, str):
                raise TypeError(
                    f"isotype_names must be a list of protein names, not a string; pass [{isotype_names!r}]."
                )
            unknown = sorted(set(map(str, isotype_names)) - set(names))
            if unknown:
                raise ValueError(f"Isotype names not on the protein axis: {unknown}.")
            isotype_mask = np.isin(names, [str(n) for n in isotype_names])
        batch_ambient_log_scale: np.ndarray | None = None
        if (
            not _LOADING_CHECKPOINT.get()
            and sample_ambient_rates is None
            and profile is not None
            and profile.droplet_counts is not None
        ):
            if profile.profile.ndim == 1:
                n_emp = max(int(profile.n_cell_free), 1)
                mean_emp = float(np.sum(profile.droplet_counts)) / n_emp
                batch_ambient_log_scale = np.array([float(np.log(max(mean_emp, 1e-3)))], dtype=np.float64)
            elif profile.index is not None and profile.n_empty_droplets is not None:
                row_totals = np.atleast_2d(np.asarray(profile.droplet_counts, dtype=np.float64)).sum(axis=-1)
                b_scales = np.zeros(len(profile.index), dtype=np.float64)
                for b_i, b_key in enumerate(profile.index):
                    n_emp = max(int(profile.n_empty_droplets.get(_coerce_row_key(b_key), 1)), 1)
                    mean_emp = float(row_totals[b_i]) / n_emp
                    b_scales[b_i] = float(np.log(max(mean_emp, 1e-3)))
                batch_ambient_log_scale = b_scales
        self._ambient_profile = profile
        # A narrow prior is opt-in: it stopped drift on a simulated cohort but cost real signal
        burden_prior = ambient_burden_prior if ambient_burden_prior is not None else (0.0, 2.0)
        self.module.configure_protein_noise(
            protein_noise_model=protein_noise_model,
            protein_background_source=protein_background_source,
            ambient_profile=None if profile is None else profile.profile,
            isotype_mask=isotype_mask,
            ambient_burden_prior=tuple(burden_prior),
            n_nuisance=n_nuisance,
            background_mixing_reg=background_mixing_reg,
            nonspecific_nonnegative=nonspecific_nonnegative,
            nonspecific_isotype_reg=nonspecific_isotype_reg,
            ambient_efficiency=ambient_efficiency,
            sample_ambient_rates=sample_ambient_rates,
            sample_ambient_log_scale=sample_ambient_log_scale,
            batch_ambient_log_scale=batch_ambient_log_scale,
            sample_protein_mask=sample_protein_mask,
            feature_digest=prot_digest,
        )
        self.isotype_names = (
            None if isotype_mask is None else [n for n, m in zip(names, isotype_mask, strict=True) if m]
        )
        # Resolve effective per-sample noise mode (graceful fallback: ambient_isotype -> ambient -> rna_only)
        sample_noise_modes: dict[str, str] = {}
        for s_idx, sid in enumerate(sample_order):
            row_mask = sample_protein_mask[s_idx]
            if not row_mask.any():
                sample_noise_modes[sid] = "rna_only"
            elif protein_noise_model == "ambient_isotype":
                if isotype_mask is not None and (row_mask & isotype_mask).any():
                    sample_noise_modes[sid] = "ambient_isotype"
                else:
                    sample_noise_modes[sid] = "ambient"
            else:
                sample_noise_modes[sid] = protein_noise_model
        self.sample_noise_modes_ = sample_noise_modes
        if protein_noise_model == "ambient_isotype":
            panels = self.module.protein_batch_mask or {}
            blind = sorted(
                code for code, measured in panels.items() if not np.asarray(measured, bool)[isotype_mask].any()
            )
            if blind:
                warnings.warn(
                    f"Panels {blind} (panel codes) measure no isotype control, so their nonspecific "
                    "binding h is inferred from target counts alone. Treat their native protein with care.",
                    UserWarning,
                    stacklevel=3,
                )

    def _isotype_nan(self, values, protein_list=None):
        """Set isotype control columns to NaN in ``ambient_isotype`` mode."""
        if self.module.protein_noise_model != "ambient_isotype" or not self.isotype_names or values is None:
            return values
        names = np.asarray(self.adata_manager.get_state_registry(REGISTRY_KEYS.PROTEIN_EXP_KEY).column_names)
        if protein_list is not None:
            names = names[np.isin(names, list(protein_list))]
        is_iso = np.isin(names.astype(str), self.isotype_names)
        if hasattr(values, "iloc"):
            values = values.astype(float)
            values.loc[:, is_iso] = np.nan
        else:
            values = np.array(values, dtype=float)
            # Sample stacks are (cells, proteins, samples); the protein axis is 1.
            values[:, is_iso] = np.nan
        return values

    def _protein_available(self, adata, indices) -> np.ndarray | None:
        """Measured proteins per requested cell, ``(cells, proteins)`` bool in request order.

        Combines both panel/batch-level masks (``module.protein_batch_mask``) and
        sample-level measurement masks (``module.sample_protein_mask``). Returns ``None``
        when every protein is measured in every cell.
        """
        idx = _as_indices(adata, indices)
        manager = self.get_anndata_manager(adata)
        available: np.ndarray | None = None

        table = self.module.protein_batch_mask
        if table is not None:
            codes = np.asarray(manager.get_from_registry(self.module.panel_key)).reshape(-1).astype(int)
            available = np.stack([table[str(code)] for code in codes[idx]]).astype(bool)

        sp_mask = getattr(self.module, "sample_protein_mask", None)
        if sp_mask is not None and not bool(sp_mask.all().item()):
            sample_codes = np.asarray(manager.get_from_registry(REGISTRY_KEYS.SAMPLE_KEY)).reshape(-1).astype(int)
            sp_np = sp_mask.detach().cpu().numpy().astype(bool)
            sample_avail = sp_np[sample_codes[idx]]
            available = sample_avail if available is None else (available & sample_avail)
        return available

    def _unavailable_nan(self, values, adata, indices, protein_list=None):
        """Set proteins not measured in a cell's panel to NaN (``values`` in request order)."""
        available = self._protein_available(adata, indices)
        if available is None or values is None:
            return values
        if protein_list is not None:
            names = np.asarray(self.adata_manager.get_state_registry(REGISTRY_KEYS.PROTEIN_EXP_KEY).column_names)
            available = available[:, np.isin(names, list(protein_list))]
        if hasattr(values, "iloc"):
            return values.astype(float).where(available)
        values = np.asarray(values, dtype=float)
        # Sample stacks are (cells, proteins, samples); the protein axis is 1.
        return np.where(available[..., None] if values.ndim == 3 else available, values, np.nan)

    @torch.inference_mode()
    def get_protein_noise_decomposition(
        self,
        adata: AnnData | MuData | None = None,
        indices: npt.ArrayLike | None = None,
        n_draws: int = 25,
        batch_size: int = 256,
        *,
        size_factor: Literal[None, "total_adt"] = None,
        impute_unmeasured: bool = False,
        drop_isotypes: bool = True,
        quantiles: Sequence[float] | None = None,
        random_state: int = 0,
        native_posterior_mode: Literal["prior_mean", "gamma_poisson"] = "prior_mean",
        outlier_bg_prob: float = 0.0,
    ) -> dict[str, pd.DataFrame]:
        """Expected protein components on the raw count scale plus Bayes posterior positivity.

        Returns DataFrames ``native``, ``ambient``, ``nonspecific``, ``observed``,
        ``foreground_probability``, and ``positive_probability`` (cells x proteins), each
        averaged over ``n_draws`` posterior draws. ``positive_probability`` is the exact
        Bayes posterior responsibility ``P(fg | y, z, c, h)`` given observed counts ``y``.
        Isotype controls are dropped from the protein columns unless ``drop_isotypes=False``. Unmeasured proteins are
        ``NaN`` when ``impute_unmeasured=False`` (and ``positive_probability`` is always
        ``NaN`` on unmeasured or flat proteins).

        With ``quantiles`` (levels in (0, 1)), the result also holds ``native_count_q<level>``:
        quantiles of per-cell native counts drawn by splitting the observed count, from this
        fit only (see :func:`hdprovi.protein_native_intervals`, which pools training seeds).
        One fit's interval is much narrower than the error of the native/ambient split, so use
        several seeds and :func:`hdprovi.calibrate_protein_intervals` before reading it as an
        uncertainty. Use ``n_draws >= 100`` for 95% intervals. ``random_state`` seeds the draws
        of the intervals only.

        Parameters
        ----------
        adata
            AnnData or MuData to use. Defaults to the object the model was set up with.
        indices
            Positions of the cells to use. Defaults to all cells.
        n_draws
            Posterior draws averaged per cell.
        batch_size
            Cells per minibatch. It changes speed and memory only.
        size_factor
            ``"total_adt"`` divides the count outputs by each cell's protein total over the median total.
        impute_unmeasured
            Return the model's prediction for proteins a sample did not measure. By default they are ``NaN``.
        drop_isotypes
            Leave out the isotype controls.
        quantiles
            Levels in (0, 1) for per-cell intervals of native counts.
        random_state
            Seed of the interval draws.
        native_posterior_mode
            ``"prior_mean"`` (default) uses ``P(fg | y) * native_mean``. ``"gamma_poisson"``
            uses the conjugate Gamma-Poisson foreground posterior conditioned on ``y``.
        outlier_bg_prob
            Probability weight in ``[0, 0.5)`` for a heavy-tailed aggregate-contaminant
            component mixed into the background likelihood of ``positive_probability``.
        """
        self._check_if_trained(warn=False)
        if isinstance(n_draws, bool) or not isinstance(n_draws, (int, np.integer)) or n_draws < 1:
            raise ValueError(f"n_draws must be an integer >= 1; got {n_draws!r}.")
        if size_factor not in (None, "total_adt"):
            raise ValueError(f"size_factor must be None or 'total_adt'; got {size_factor!r}.")
        if quantiles is not None:
            from ._protein_intervals import MIN_INTERVAL_DRAWS

            if n_draws < MIN_INTERVAL_DRAWS:
                warnings.warn(
                    f"n_draws={n_draws} gives noisy interval tails; use n_draws >= {MIN_INTERVAL_DRAWS} for 95% intervals.",
                    UserWarning,
                    stacklevel=2,
                )
        result = self._protein_decomposition(
            adata,
            indices,
            n_draws,
            batch_size,
            size_factor=size_factor,
            impute_unmeasured=impute_unmeasured,
            drop_isotypes=drop_isotypes,
            native_posterior_mode=native_posterior_mode,
            outlier_bg_prob=outlier_bg_prob,
        )
        if quantiles is not None:
            from ._protein_intervals import protein_native_intervals

            intervals = protein_native_intervals(
                self,
                adata,
                indices,
                quantiles=quantiles,
                n_draws=n_draws,
                batch_size=batch_size,
                drop_isotypes=drop_isotypes,
                random_state=random_state,
                native_posterior_mode=native_posterior_mode,
                outlier_bg_prob=outlier_bg_prob,
            )
            factor = None
            if size_factor == "total_adt":
                adata_v = self._validate_anndata(adata)
                factor = self._protein_size_factor(adata_v)[_as_indices(adata_v, indices)]
            for key, frame in intervals.items():
                if key.startswith("q"):
                    result[f"native_count_{key}"] = frame if factor is None else frame.div(factor, axis=0)
        return result

    @torch.inference_mode()
    def gate_proteins(
        self,
        adata: AnnData | MuData | None = None,
        *,
        indices: npt.ArrayLike | None = None,
        threshold: float = 0.5,
        min_native_counts: float = 0.0,
        min_fold_over_background: float | None = None,
        n_draws: int = 25,
        batch_size: int = 256,
        native_posterior_mode: Literal["prior_mean", "gamma_poisson"] = "prior_mean",
        outlier_bg_prob: float = 0.0,
    ) -> pd.DataFrame:
        """Call binary protein positivity from Bayes posterior ``positive_probability >= threshold``.

        Optionally compounds the posterior probability check with biological effect-size guards
        (``min_native_counts`` on ``native_posterior`` and/or ``min_fold_over_background`` on
        ``(native_posterior + background) / background``) to suppress off-lineage and unstained
        trace-excess false positives. Returns a ``DataFrame`` with pandas nullable ``"boolean"``
        dtype so unmeasured or flat proteins remain ``pd.NA``.

        Parameters
        ----------
        adata
            AnnData or MuData to use. Defaults to the object the model was set up with.
        indices
            Positions of the cells to use. Defaults to all cells.
        threshold
            Smallest ``positive_probability`` at which a cell is called positive.
        min_native_counts
            A positive call also needs at least this many native counts.
        min_fold_over_background
            A positive call also needs this ratio of native plus background to background. ``None`` skips the
            rule.
        n_draws
            Posterior draws averaged per cell.
        batch_size
            Cells per minibatch. It changes speed and memory only.
        native_posterior_mode
            ``"prior_mean"`` (default) uses ``P(fg | y) * native_mean``. ``"gamma_poisson"``
            uses the conjugate Gamma-Poisson foreground posterior conditioned on ``y``.
        outlier_bg_prob
            Probability weight in ``[0, 0.5)`` for a heavy-tailed aggregate-contaminant
            component mixed into the background likelihood of ``positive_probability``.
        """
        if isinstance(threshold, bool) or not np.isfinite(threshold) or not (0.0 <= float(threshold) <= 1.0):
            raise ValueError(f"threshold must lie in [0, 1]; got {threshold!r}.")
        if isinstance(min_native_counts, bool) or not np.isfinite(min_native_counts) or float(min_native_counts) < 0.0:
            raise ValueError(f"min_native_counts must be finite and >= 0; got {min_native_counts!r}.")
        if min_fold_over_background is not None and (
            isinstance(min_fold_over_background, bool)
            or not np.isfinite(min_fold_over_background)
            or float(min_fold_over_background) <= 0.0
        ):
            raise ValueError(
                f"min_fold_over_background must be finite and > 0 when set; got {min_fold_over_background!r}."
            )
        decomp = self.get_protein_noise_decomposition(
            adata=adata,
            indices=indices,
            n_draws=n_draws,
            batch_size=batch_size,
            native_posterior_mode=native_posterior_mode,
            outlier_bg_prob=outlier_bg_prob,
        )
        pos_prob = decomp["positive_probability"]
        arr = pos_prob.to_numpy(dtype=np.float64)
        valid = np.isfinite(arr)
        passed = arr >= float(threshold)
        nat_df = decomp.get("native_posterior", decomp["native"])
        nat_arr = nat_df[pos_prob.columns].to_numpy(dtype=np.float64)
        if float(min_native_counts) > 0.0:
            passed = passed & (nat_arr >= float(min_native_counts))
        if min_fold_over_background is not None:
            bg_arr = decomp["ambient"][pos_prob.columns].to_numpy(dtype=np.float64) + decomp["nonspecific"][
                pos_prob.columns
            ].to_numpy(dtype=np.float64)
            fold = (nat_arr + bg_arr) / np.maximum(bg_arr, 1e-6)
            passed = passed & (fold >= float(min_fold_over_background))
        cols = {}
        for j, col in enumerate(pos_prob.columns):
            col_vals = [bool(passed[i, j]) if valid[i, j] else pd.NA for i in range(arr.shape[0])]
            cols[col] = pd.array(col_vals, dtype="boolean")
        return pd.DataFrame(cols, index=pos_prob.index)

    def run_diagnostics(
        self,
        adata: AnnData | MuData | None = None,
        *,
        cell_type_key: str | None = None,
        marker_pairs: Mapping[str, str] | None = None,
        seed_results: Mapping[Any, Any] | Sequence[Any] | None = None,
        thresholds: Any | None = None,
        n_draws: int = 10,
        batch_size: int = 256,
        include_ppc: bool = True,
    ) -> DiagnosticReport:
        """Run the unified HDProVI v2.0 diagnostic suite and return a :class:`~hdprovi.DiagnosticReport`.

        Parameters
        ----------
        adata
            AnnData or MuData to use. Defaults to the object the model was set up with.
        cell_type_key
            Column of ``adata.obs`` with cell types, for the per-type checks.
        marker_pairs
            Mapping of protein name to gene name for the RNA agreement check.
        seed_results
            Results of several training seeds, for the stability check.
        thresholds
            Limits for the flags. ``None`` uses the defaults of
            :class:`~hdprovi.DiagnosticThresholds`.
        n_draws
            Posterior draws averaged per cell.
        batch_size
            Cells per minibatch. It changes speed and memory only.
        include_ppc
            Compare simulated donor averages with the data.
        """
        from hdprovi.diagnostics import run_diagnostics as _run_diagnostics

        self._check_if_trained(warn=False)
        return _run_diagnostics(
            self,
            adata=adata,
            cell_type_key=cell_type_key,
            marker_pairs=marker_pairs,
            seed_results=seed_results,
            thresholds=thresholds,
            n_draws=n_draws,
            batch_size=batch_size,
            include_ppc=include_ppc,
        )

    def add_decontamination_diff(
        self,
        adata: AnnData | MuData | None = None,
        *,
        threshold: float = 0.5,
        min_native_counts: float = 0.0,
        min_fold_over_background: float | None = None,
        raw_min_count: float = 1.0,
        inplace: bool = True,
        key_prefix: str = "hdprovi_",
        n_draws: int = 10,
        batch_size: int = 256,
    ) -> pd.DataFrame:
        """Compute per-cell pre/post decontamination diffs and optionally store them in ``adata.obs``.

        Analogous to ``scCustomize::Add_CellBender_Diff`` with explicit ambient vs.
        nonspecific attribution and partial-panel/RNA-only masking.

        Parameters
        ----------
        adata
            AnnData or MuData to use. Defaults to the object the model was set up with.
        threshold
            Smallest ``positive_probability`` at which a cell is called positive.
        min_native_counts
            A positive call also needs at least this many native counts.
        min_fold_over_background
            A positive call also needs this ratio of native plus background to background. ``None`` skips the
            rule.
        raw_min_count
            Smallest raw count at which a protein counts as detected before denoising.
        inplace
            Write the columns into ``adata.obs``.
        key_prefix
            Prefix of those column names.
        n_draws
            Posterior draws averaged per cell.
        batch_size
            Cells per minibatch. It changes speed and memory only.
        """
        from hdprovi.diagnostics import protein_cell_diff

        self._check_if_trained(warn=False)
        return protein_cell_diff(
            self,
            adata=adata,
            threshold=threshold,
            min_native_counts=min_native_counts,
            min_fold_over_background=min_fold_over_background,
            raw_min_count=raw_min_count,
            inplace=inplace,
            key_prefix=key_prefix,
            n_draws=n_draws,
            batch_size=batch_size,
        )

    def get_decontamination_diff(
        self,
        adata: AnnData | MuData | None = None,
        *,
        group_key: str | None = None,
        threshold: float = 0.5,
        min_native_counts: float = 0.0,
        min_fold_over_background: float | None = None,
        raw_min_count: float = 1.0,
        n_draws: int = 10,
        batch_size: int = 256,
    ) -> dict[str, pd.DataFrame]:
        """Return pre/post decontamination diff tables at cell, sample, and feature levels.

        Returns a dictionary with keys ``"cell_diff"``, ``"feature_diff"``, and
        ``"sample_summary"`` computed from a single posterior noise decomposition pass.

        Parameters
        ----------
        adata
            AnnData or MuData to use. Defaults to the object the model was set up with.
        group_key
            Column of ``adata.obs`` to split the per-protein table by.
        threshold
            Smallest ``positive_probability`` at which a cell is called positive.
        min_native_counts
            A positive call also needs at least this many native counts.
        min_fold_over_background
            A positive call also needs this ratio of native plus background to background. ``None`` skips the
            rule.
        raw_min_count
            Smallest raw count at which a protein counts as detected before denoising.
        n_draws
            Posterior draws averaged per cell.
        batch_size
            Cells per minibatch. It changes speed and memory only.
        """
        from hdprovi.diagnostics import protein_cell_diff, protein_feature_diff, summarize_cell_diff_by_sample

        self._check_if_trained(warn=False)
        target = self.adata if adata is None else adata
        decomp = self.get_protein_noise_decomposition(
            target, n_draws=n_draws, batch_size=batch_size, impute_unmeasured=False
        )
        cell_df = protein_cell_diff(
            self,
            target,
            decomp=decomp,
            threshold=threshold,
            min_native_counts=min_native_counts,
            min_fold_over_background=min_fold_over_background,
            raw_min_count=raw_min_count,
            inplace=False,
            n_draws=n_draws,
            batch_size=batch_size,
        )
        feat_df = protein_feature_diff(
            self,
            target,
            decomp=decomp,
            group_key=group_key,
            threshold=threshold,
            min_native_counts=min_native_counts,
            min_fold_over_background=min_fold_over_background,
            raw_min_count=raw_min_count,
            n_draws=n_draws,
            batch_size=batch_size,
        )
        sample_df = summarize_cell_diff_by_sample(self, cell_df, target)
        return {
            "cell_diff": cell_df,
            "feature_diff": feat_df,
            "sample_summary": sample_df,
        }

    @torch.inference_mode()
    def _protein_decomposition(
        self,
        adata,
        indices,
        n_draws,
        batch_size,
        drop_isotypes=True,
        size_factor=None,
        impute_unmeasured=False,
        native_posterior_mode: str = "prior_mean",
        outlier_bg_prob: float = 0.0,
    ) -> dict[str, pd.DataFrame]:
        """Body of :meth:`get_protein_noise_decomposition`, without the trained-model check."""
        adata = self._validate_anndata(adata)
        indices = _as_indices(adata, indices)
        # Backed AnnData loads each cell once in ascending order; ``inverse`` maps the
        # loaded rows back to the request order.
        loader_indices, inverse = _loader_order(adata, indices)
        names = np.asarray(self.adata_manager.get_state_registry(REGISTRY_KEYS.PROTEIN_EXP_KEY).column_names)
        keep = np.ones(names.size, dtype=bool)
        if drop_isotypes and getattr(self, "isotype_names", None):
            # self.isotype_names holds str names; registry names keep their dtype.
            keep = ~np.isin(names.astype(str), self.isotype_names)
        loader = self._make_data_loader(adata=adata, indices=loader_indices, batch_size=batch_size)
        chunks: dict[str, list] = {}
        with _eval_mode(self.module):
            for tensors in loader:
                out = self.module.protein_components(
                    tensors,
                    n_samples=n_draws,
                    native_posterior_mode=native_posterior_mode,
                    outlier_bg_prob=outlier_bg_prob,
                )
                for key, value in out.items():
                    chunks.setdefault(key, []).append(value.cpu().numpy())
        index = adata.obs_names[indices]
        available = self._protein_available(adata, indices)
        result = {}
        for key, parts in chunks.items():
            values = np.concatenate(parts)
            if inverse is not None:
                values = values[inverse]
            if available is not None and (not impute_unmeasured or key in ("positive_probability", "native_posterior")):
                values = np.where(available, values, np.nan)
            result[key] = pd.DataFrame(values[:, keep], index=index, columns=names[keep])
        if size_factor == "total_adt":
            factor = self._protein_size_factor(adata)[indices]
            if (factor == 0).any():
                raise ValueError(
                    f"size_factor='total_adt': {int((factor == 0).sum())} requested cells have a raw protein total of 0."
                )
            for key in ("native", "native_posterior", "ambient", "nonspecific", "observed"):
                result[key] = result[key].div(factor, axis=0)
        return result

    def _protein_size_factor(self, adata) -> np.ndarray:
        """Per-cell raw protein total over its median across all cells, in ``adata`` order."""
        # The registered protein field, as the model trains on it; rows follow adata.obs_names.
        counts = self.get_anndata_manager(adata).get_from_registry(REGISTRY_KEYS.PROTEIN_EXP_KEY)
        if hasattr(counts, "toarray"):
            counts = np.asarray(counts.toarray(), dtype=float)
        elif isinstance(counts, pd.DataFrame):
            counts = counts.to_numpy(dtype=float)
        else:
            counts = np.asarray(counts, dtype=float)
        available = self._protein_available(adata, np.arange(adata.n_obs))
        if available is not None:
            counts = np.where(available, counts, 0.0)
        total = counts.sum(axis=1)
        # Zero totals stay in the median; only requested cells with a zero total raise.
        median = np.median(total)
        if median <= 0:
            raise ValueError('size_factor="total_adt" needs a positive median total ADT count; the median is 0.')
        return total / median

    def get_aggregated_posterior(
        self,
        adata: AnnData | MuData | None = None,
        sample: str | int | None = None,
        indices: npt.ArrayLike | None = None,
        batch_size: int = 256,
    ):
        """Compute the aggregated posterior mixture over ``u``.

        Parameters
        ----------
        adata
            AnnData to use. Defaults to the training data.
        sample
            Value of the sample key to keep. ``None`` uses the cells of every sample.
        indices
            Cells to use, as positions in ``adata``. ``None`` uses all cells. With
            ``sample``, only the positions of that sample's cells are kept, in the given
            order; a repeated position adds one component per occurrence.
        batch_size
            Minibatch size for the encoder pass.

        Returns
        -------
        ``torch.distributions.MixtureSameFamily``
            Equal-weight mixture of the Gaussian posteriors of ``u``, one component per cell.

        Raises
        ------
        ValueError
            If the selection holds no cells.
        IndexError
            If ``indices`` holds a position outside ``adata``.
        """
        return _get_aggregated_posterior(
            self,
            adata=adata,
            sample_key=self.sample_key,
            sample=sample,
            indices=indices,
            batch_size=batch_size,
        )

    def differential_abundance(
        self,
        adata: AnnData | MuData | None = None,
        sample_cov_keys: list[str] | None = None,
        sample_subset: list[str] | None = None,
        compute_log_enrichment: bool = False,
        omit_original_sample: bool = True,
        donor_key: str | None = None,
        batch_size: int = 128,
        n_draws: int = 1,
        density_estimator: Literal["posterior", "knn"] = "posterior",
        k: int = 50,
        max_components_per_sample: int | None = 2000,
    ) -> xr.Dataset:
        """Compute descriptive MrVI-style abundance scores over ``u``.

        Parameters
        ----------
        adata
            AnnData to compute DA on.  Defaults to the training data.
        sample_cov_keys
            Sample-level covariate column names for grouping.
        sample_subset
            Restrict to these sample names only.
        compute_log_enrichment
            If ``True``, also compute log enrichment vs. the complementary group.
        omit_original_sample
            Exclude a cell's own sample when computing the aggregated log-prob. With
            ``False`` each cell is scored leave-one-cell-out: its own component is removed
            from its own sample's density (a deliberate departure from upstream MrVI). A
            group with no reference sample for a cell scores NaN, with a warning.
        donor_key
            Column in ``adata.obs`` identifying the donor.  When set, per-donor
            log_probs are mean-centred before covariate aggregation, blocking the
            donor effect for repeated-measures designs.  Requires
            ``omit_original_sample=False`` and at least two analysed samples per
            donor; otherwise a ``ValueError`` is raised.  The returned
            ``log_probs`` stay uncentered; only the covariate aggregates use the
            centered scores.
        batch_size
            Dataloader batch size.
        n_draws
            MC draws from ``q(u|x)``; ``> 1`` scores ``log E_q[p(u)]``, a smoothed
            alternative to the plug-in ``log p(E[u])``, not a bias correction.
            Outputs from ``1`` and ``> 1`` sit on different scales; do not mix them.
            See :func:`~hdprovi._stats.differential_abundance`.
            Default ``1`` is deterministic.
        density_estimator
            ``"posterior"`` (default, unchanged MrVI aggregated posterior), ``"knn"``
            (neighbour-count density ratio in ``u``). ``"knn"`` is an opt-in
            calibration for the noise of per-cell posterior scales; see :func:`~hdprovi._stats.differential_abundance` for how each
            maps onto ``log_probs`` and the covariate outputs.
        k
            Neighbours per query cell for ``"knn"``.
        max_components_per_sample
            Largest number of cells per sample used as its reference. ``None`` uses all.

        Notes
        -----
        The scores are descriptive: they are not a test and carry no p-value. Under an
        equal-population null, ``"posterior"`` put about 60% of cells beyond a twofold
        density ratio, while ``"knn"`` puts almost none there. For inference, use a
        donor-level test such as donor pseudobulk with edgeR or miloR.
        """
        adata = self._validate_anndata(adata)
        obs = self._get_obs_df(adata)
        selected_samples, _ = validate_sample_metadata(
            obs,
            sample_key=self.sample_key,
            covariate_keys=list(sample_cov_keys or []),
            donor_key=donor_key,
            sample_subset=sample_subset,
            authoritative_order=self.sample_order,
        )
        warnings.warn(
            "differential_abundance() returns descriptive, non-inferential "
            "model scores. Use a separately validated replicate-aware method "
            "for biological abundance inference.",
            UserWarning,
            stacklevel=2,
        )
        result = _differential_abundance(
            self,
            adata=adata,
            sample_key=self.sample_key,
            sample_cov_keys=sample_cov_keys,
            sample_subset=sample_subset,
            compute_log_enrichment=compute_log_enrichment,
            omit_original_sample=omit_original_sample,
            donor_key=donor_key,
            batch_size=batch_size,
            n_draws=n_draws,
            validated_sample_order=selected_samples,
            density_estimator=density_estimator,
            k=k,
            max_components_per_sample=max_components_per_sample,
        )
        if density_estimator != "posterior":
            result.attrs["density_estimator"] = density_estimator
        result.attrs.update(
            {
                "interpretation": "descriptive_non_inferential",
                "biological_inference_supported": False,
                "sample_order_contract": "declared_subset_order",
            }
        )
        return result

    def differential_abundance_test(
        self,
        group_key: str,
        cell_type_key: str,
        adata: AnnData | MuData | None = None,
        *,
        density_estimator: Literal["knn"] = "knn",
        k: int = 50,
        sample_subset: list[str] | None = None,
        batch_size: int = 128,
        min_samples_per_group: int = 8,
        max_exact: int = 10000,
        n_permutations: int = 9999,
        donor_key: str | None = None,
        strata_key: str | None = None,
        random_state: int | None = 0,
    ) -> pd.DataFrame:
        """Donor-level permutation test of differential abundance per cell group.

        The per-cell score is the log-enrichment of one level of the two-level sample
        covariate ``group_key`` against the other, as in :meth:`differential_abundance`.
        The statistic of each cell group in ``cell_type_key`` (for example cell-type labels) is the
        mean score over its cells. Sample labels are permuted, never cells: every split when
        there are at most ``max_exact`` (an exact test), else ``n_permutations`` random splits
        with ``p = (1 + b) / (1 + n)``. The test is two-sided, and ``padj`` is
        Benjamini-Hochberg over the cell groups.

        Parameters
        ----------
        group_key
            Sample-level ``adata.obs`` column with exactly two levels.
        cell_type_key
            Cell-level ``adata.obs`` column defining the cell groups tested.
        adata
            AnnData object. Defaults to the object used to initialise the model.
        density_estimator
            ``"knn"``. ``"posterior"`` is refused: under an
            equal-population null it puts most cells beyond a twofold density ratio.
        k
            As in :meth:`differential_abundance`.
        sample_subset
            Restrict to these samples: they are the only reference samples, and only
            their cells enter the statistic and ``n_cells``.
        batch_size
            Dataloader batch size.
        min_samples_per_group
            Smallest number of samples allowed per level (default 8).
        max_exact
            Enumerate every split when there are at most this many.
        n_permutations
            Random splits otherwise.
        donor_key
            Column in ``adata.obs`` of the donor behind each sample; ``None`` uses the
            ``donor_key`` given to ``setup_anndata``. With donors that each have one level of
            ``group_key``, whole donors are permuted between levels (between-donor design). With
            donors that each have both levels (paired longitudinal design), the statistic of a
            cell group is the mean over donors of the donor's log-ratio, ``log p(level_a)`` minus
            ``log p(level_b)`` of the density of that group's cells, and the null flips the sign of
            each donor's log-ratio. Mixed designs raise an error.
        strata_key
            Column in ``adata.obs``, constant within each sample, inside which labels are permuted.
        random_state
            Seed of the random splits (default 0). ``None`` uses :attr:`scvi.settings.seed`.

        Returns
        -------
        :class:`~pandas.DataFrame` indexed by cell group, with ``statistic``, ``n_cells``,
        ``pvalue``, ``padj`` and the design (``group_a`` and ``group_b`` are the two levels of
        ``group_key``, samples per level, number of splits, ``exact``).
        """
        self._check_if_trained(warn=False)
        donor_key = self._resolve_donor_key(donor_key)
        adata = self._validate_anndata(adata)
        obs_df = self._get_obs_df(adata)
        if cell_type_key not in obs_df:
            raise KeyError(f"cell_type_key column {cell_type_key!r} is not in adata.obs.")
        cov_keys = [group_key, *([strata_key] if strata_key is not None else [])]
        selected_samples, _ = validate_sample_metadata(
            obs_df,
            sample_key=self.sample_key,
            covariate_keys=cov_keys,
            donor_key=donor_key,
            sample_subset=sample_subset,
            authoritative_order=self.sample_order,
        )
        result = _da_test(
            self,
            adata=adata,
            sample_key=self.sample_key,
            group_key=group_key,
            cell_type_key=cell_type_key,
            validated_sample_order=selected_samples,
            density_estimator=density_estimator,
            k=k,
            batch_size=batch_size,
            min_samples_per_group=min_samples_per_group,
            max_exact=max_exact,
            n_permutations=n_permutations,
            donor_key=donor_key,
            strata_key=strata_key,
            random_state=random_state,
        )
        result.attrs["density_estimator"] = density_estimator
        return result

    def get_outlier_cell_sample_pairs(
        self,
        adata: AnnData | MuData | None = None,
        subsample_size: int | None = 5_000,
        quantile_threshold: float = 0.05,
        admissibility_threshold: float = 0.0,
        batch_size: int = 256,
        random_state: int | None = 0,
        *,
        threshold_mode: Literal["global", "per_sample"] = "global",
        require_matched_modality: bool = False,
    ) -> xr.Dataset:
        """Compute admissible cell-sample pairs using aggregated posteriors over ``u``.

        ``random_state`` seeds the per-sample subsample. ``None`` uses
        :attr:`scvi.settings.seed` when set; otherwise the result is not reproducible.

        Parameters
        ----------
        adata
            AnnData to score. Defaults to the training data.
        subsample_size
            Cells per sample used to build its mixture. ``None`` uses every cell.
        quantile_threshold
            Quantile of the leave-one-out log densities that sets the threshold.
        admissibility_threshold
            A pair is admissible when its log ratio to the threshold exceeds this value.
        batch_size
            Minibatch size for the density evaluation.
        random_state
            Seed of the per-sample subsample.
        threshold_mode
            ``"global"`` (default) pools leave-one-out densities across all samples;
            ``"per_sample"`` sets one leave-one-out quantile threshold per target sample.
        require_matched_modality
            If ``True``, also requires the cell's sample and target sample to share the same
            protein measurement regime (``sample_noise_modes_``), preventing RNA-only or
            unstained control cells from being marked admissible to stained CITE-seq targets.

        Returns
        -------
        :class:`xarray.Dataset`
            Variables ``log_probs``, ``log_ratios`` and ``is_admissible`` over the dimensions
            ``cell_name`` and ``sample``.
        """
        return _get_outlier_cell_sample_pairs(
            self,
            adata=adata,
            sample_key=self.sample_key,
            subsample_size=subsample_size,
            quantile_threshold=quantile_threshold,
            admissibility_threshold=admissibility_threshold,
            batch_size=batch_size,
            random_state=random_state,
            threshold_mode=threshold_mode,
            require_matched_modality=require_matched_modality,
        )

    def get_counterfactual_latent(
        self,
        adata: AnnData | MuData | None = None,
        indices: npt.ArrayLike | None = None,
        *,
        target_samples=None,
        inference_mode="latent_mean",
        n_draws=1,
        quantiles=(0.025, 0.5, 0.975),
        reference_indices=None,
        support_quantile=0.05,
        admissibility_threshold=0.0,
        batch_size=256,
        target_chunk_size=None,
        random_state=0,
    ) -> xr.Dataset:
        """Return centered latent transformations for registered samples.

        A target donor with no training cells raises a ``ValueError`` unless
        ``model.allow_untrained_samples = True``; its outputs are not backed by training data.

        The returned dataset contains raw posterior draws for ``u``, ``z_base``,
        ``eps_raw``, ``eps_centered``, and ``z``, plus separate support and
        admissibility indicators. ``posterior_mc`` also adds posterior means and
        quantiles without dropping the ``draw`` dimension.

        Parameters
        ----------
        adata
            AnnData or MuData to use. Defaults to the object the model was set up with.
        indices
            Positions of the cells to use. Defaults to all cells.
        target_samples
            Names of the registered samples to predict for. Defaults to all.
        inference_mode
            ``"latent_mean"`` uses the posterior mean of ``u``. ``"posterior_mc"`` draws from its posterior.
        n_draws
            Number of posterior draws. ``inference_mode="latent_mean"`` needs 1.
        quantiles
            Quantiles reported over the draws with ``inference_mode="posterior_mc"``.
        reference_indices
            Cells that define each sample's support. Defaults to all cells.
        support_quantile
            Quantile of a sample's own support scores used as its cut-off.
        admissibility_threshold
            Margin a score must exceed that cut-off by.
        batch_size
            Cells per minibatch. It changes speed and memory only.
        target_chunk_size
            Target samples processed at once. ``None`` takes all. Smaller values use less memory.
        random_state
            Seed of the posterior draws.

        Notes
        -----
        This method requires ``hierarchy_mode="centered_v2"``. Centering always
        uses the full registered sample universe, even when ``target_samples``
        requests a subset. Targets cannot extrapolate to unregistered samples,
        and outputs are model transformations rather than causal interventions.
        Requests estimated above 512 MiB raise; subset cells, targets or
        features to stay below it.
        """
        return _get_counterfactual_latent(
            self,
            adata=adata,
            indices=indices,
            target_samples=target_samples,
            inference_mode=inference_mode,
            n_draws=n_draws,
            quantiles=quantiles,
            reference_indices=reference_indices,
            support_quantile=support_quantile,
            admissibility_threshold=admissibility_threshold,
            batch_size=batch_size,
            target_chunk_size=target_chunk_size,
            random_state=random_state,
            zarr_path=None,
            zarr_chunks=None,
        )

    def get_counterfactual_expression(
        self,
        adata: AnnData | MuData | None = None,
        indices: npt.ArrayLike | None = None,
        *,
        target_samples=None,
        gene_list=None,
        protein_list=None,
        inference_mode="latent_mean",
        n_draws=1,
        quantiles=(0.025, 0.5, 0.975),
        batch_policy="observed",
        specified_batch=None,
        panel_policy="observed",
        specified_panel=None,
        library_policy="observed",
        specified_library_size=None,
        marginal_reference_indices=None,
        batch_size=256,
        target_chunk_size=None,
        feature_chunk_size=None,
        random_state=0,
    ) -> xr.Dataset:
        """Return deterministic RNA and protein expectations by registered sample (v1 policy/Zarr API).

        For ambient-clean native protein counterfactual sampling under ``ambient_isotype``
        or ``ambient`` noise models, prefer :meth:`sample_counterfactual_expression`.

        A target donor with no training cells raises a ``ValueError`` unless
        ``model.allow_untrained_samples = True``; its outputs are not backed by training data.

        ``batch_policy``, ``panel_policy``, and ``library_policy`` make the
        decoder context explicit. ``observed`` holds the factual context fixed;
        ``specified`` requires registered labels or positive library sizes; and
        ``sample_balanced_marginal`` weights biological samples equally while
        retaining empirical joint technical contexts within each sample.

        Protein component means use decoder parameters analytically and never
        use the decoder's stochastic background-rate sample. Unavailable
        proteins are marked by ``protein_available=False`` and all associated
        protein estimands are ``NaN``.

        Parameters
        ----------
        adata
            AnnData or MuData to use. Defaults to the object the model was set up with.
        indices
            Positions of the cells to use. Defaults to all cells.
        target_samples
            Names of the registered samples to predict for. Defaults to all.
        gene_list
            Genes to return. Defaults to all.
        protein_list
            Proteins to return. Defaults to all.
        inference_mode
            ``"latent_mean"`` uses the posterior mean of ``u``. ``"posterior_mc"`` draws from its posterior.
        n_draws
            Number of posterior draws. ``inference_mode="latent_mean"`` needs 1.
        quantiles
            Quantiles reported over the draws with ``inference_mode="posterior_mc"``.
        batch_policy
            ``"observed"``, ``"specified"`` or ``"sample_balanced_marginal"``; see above.
        specified_batch
            Batch name for ``batch_policy="specified"``.
        panel_policy
            As ``batch_policy``, for the antibody panel.
        specified_panel
            Panel name for ``panel_policy="specified"``.
        library_policy
            As ``batch_policy``, for the RNA library size.
        specified_library_size
            One size, or one per cell, for ``library_policy="specified"``.
        marginal_reference_indices
            Cells whose contexts are averaged by the marginal policies. Defaults to all cells.
        batch_size
            Cells per minibatch. It changes speed and memory only.
        target_chunk_size
            Target samples processed at once. ``None`` takes all. Smaller values use less memory.
        feature_chunk_size
            Genes or proteins processed at once. ``None`` takes all.
        random_state
            Seed of the posterior draws.

        Notes
        -----
        This method requires ``hierarchy_mode="centered_v2"`` and is limited to
        registered target samples. It returns non-causal model transformations.
        Requests estimated above 512 MiB raise; subset cells, targets or
        features to stay below it.
        """
        return _get_counterfactual_expression(
            self,
            adata=adata,
            indices=indices,
            target_samples=target_samples,
            gene_list=gene_list,
            protein_list=protein_list,
            inference_mode=inference_mode,
            n_draws=n_draws,
            quantiles=quantiles,
            batch_policy=batch_policy,
            specified_batch=specified_batch,
            panel_policy=panel_policy,
            specified_panel=specified_panel,
            library_policy=library_policy,
            specified_library_size=specified_library_size,
            marginal_reference_indices=marginal_reference_indices,
            batch_size=batch_size,
            target_chunk_size=target_chunk_size,
            feature_chunk_size=feature_chunk_size,
            random_state=random_state,
            zarr_path=None,
            zarr_chunks=None,
        )

    def local_sample_enrichment(
        self,
        adata: AnnData | MuData | None = None,
        indices: npt.ArrayLike | None = None,
        *,
        target_samples=None,
        reference_adata=None,
        reference_indices=None,
        inference_mode="latent_mean",
        n_draws=1,
        quantiles=(0.025, 0.5, 0.975),
        group_key=None,
        contrast=None,
        donor_key=None,
        max_reference_cells_per_sample=None,
        batch_size=256,
        reference_chunk_size=None,
        random_state=0,
    ) -> xr.Dataset:
        """Return descriptive local densities over registered samples.

        A target donor with no training cells raises a ``ValueError`` unless
        ``model.allow_untrained_samples = True``; its outputs are not backed by training data.

        Each target density is an equal-component mixture of reference
        posteriors over ``u``. A query cell is removed only from its factual
        sample mixture. ``group_key`` aggregates sample densities with
        equal-sample ``logmeanexp``; ``contrast`` is numerator minus denominator;
        and ``donor_key`` requires exact numerator/denominator pairing.

        These outputs are descriptive and non-inferential. A factual singleton
        has zero retained references, ``finite_support=False``, and ``NaN``
        density. A ``NaN`` sample carries no weight in ``group_log_density``
        or in the donor mean and median; only a group or cell with no usable
        sample is ``NaN``.

        With ``max_reference_cells_per_sample`` the retained reference cells are fixed by
        a hash of the cell names; they do not follow ``random_state``.

        Parameters
        ----------
        adata
            AnnData or MuData to use. Defaults to the object the model was set up with.
        indices
            Positions of the cells to use. Defaults to all cells.
        target_samples
            Names of the registered samples to score. Defaults to all.
        reference_adata
            Data that hold the reference cells. Defaults to ``adata``.
        reference_indices
            Positions of the reference cells. Defaults to all.
        inference_mode
            ``"latent_mean"`` uses the posterior mean of ``u``. ``"posterior_mc"`` draws from its posterior.
        n_draws
            Number of posterior draws. ``inference_mode="latent_mean"`` needs 1.
        quantiles
            Quantiles reported over the draws with ``inference_mode="posterior_mc"``.
        group_key
            Sample-level column to average the densities by.
        contrast
            Two levels of ``group_key``: numerator, denominator.
        donor_key
            Column that pairs one numerator sample with one denominator sample per donor.
        max_reference_cells_per_sample
            Largest number of reference cells per sample. ``None`` uses all.
        batch_size
            Cells per minibatch. It changes speed and memory only.
        reference_chunk_size
            Reference cells processed at once. ``None`` uses ``batch_size``.
        random_state
            Seed of the posterior draws.
        """
        return _local_sample_enrichment(
            self,
            adata=adata,
            indices=indices,
            target_samples=target_samples,
            reference_adata=reference_adata,
            reference_indices=reference_indices,
            inference_mode=inference_mode,
            n_draws=n_draws,
            quantiles=quantiles,
            group_key=group_key,
            contrast=contrast,
            donor_key=donor_key,
            max_reference_cells_per_sample=max_reference_cells_per_sample,
            batch_size=batch_size,
            reference_chunk_size=reference_chunk_size,
            random_state=random_state,
        )

    def sample_counterfactual_expression(
        self,
        adata: AnnData | MuData | None = None,
        *,
        indices: npt.ArrayLike | None = None,
        target_samples: Sequence[Any] | None = None,
        n_draws: int = 10,
        library_size: float = 1e4,
        transform_batch: int | str = 0,
        batch_size: int = 256,
        max_gb: float = 2.0,
        random_state: int = 0,
        impute_unmeasured: bool = False,
    ) -> xr.Dataset:
        """Draw MC ambient-clean counterfactual RNA and native protein predictions (v2 primary API).

        Supports ``ambient_isotype``, ``ambient``, and ``totalvi`` noise models, masking
        unmeasured sample-protein entries to ``NaN`` unless ``impute_unmeasured=True``.
        For v1 policy-based deterministic expectations or Zarr streaming under ``totalvi``,
        see :meth:`get_counterfactual_expression`.

        Parameters
        ----------
        adata
            AnnData or MuData to use. Defaults to the object the model was set up with.
        indices
            Positions of the cells to use. Defaults to all cells.
        target_samples
            Names of the registered samples to predict for. Defaults to all.
        n_draws
            Posterior draws to return.
        library_size
            RNA total that decoded expression is scaled to.
        transform_batch
            Batch to decode in: an integer is a batch code, a string a batch name.
        batch_size
            Cells per minibatch. It changes speed and memory only.
        max_gb
            Raise before computing when the output would exceed this many GiB.
        random_state
            Seed of the random draws.
        impute_unmeasured
            Return the model's prediction for proteins a sample did not measure. By default they are ``NaN``.
        """
        return _sample_counterfactual_expression(
            self,
            adata=adata,
            indices=indices,
            target_samples=target_samples,
            n_draws=n_draws,
            library_size=library_size,
            transform_batch=transform_batch,
            batch_size=batch_size,
            max_gb=max_gb,
            random_state=random_state,
            impute_unmeasured=impute_unmeasured,
        )

    def attribute_sample_shifts(
        self,
        adata: AnnData | MuData | None = None,
        *,
        group1: str | Sequence[Any],
        group2: str | Sequence[Any],
        group_key: str | None = None,
        cell_type_key: str | None = None,
        marker_pairs: Mapping[str, str] | Sequence[tuple[str, str]] | None = None,
        indices: npt.ArrayLike | None = None,
        batch_size: int = 256,
        library_size: float = 1e4,
        transform_batch: int | str = 0,
        pseudocount: float | None = None,
        protein_pseudocount: float = 0.5,
        discordance_lfc_threshold: float = 0.5,
        impute_unmeasured: bool = False,
    ) -> dict[str, Any]:
        """Decompose group1-vs-group2 counterfactual shifts into RNA vs native protein.

        Parameters
        ----------
        adata
            AnnData or MuData to use. Defaults to the object the model was set up with.
        group1
            First donor group: a level of ``group_key``, or a list of sample names. Fold changes are ``group1``
            over ``group2``.
        group2
            Second donor group, given in the same way as ``group1``.
        group_key
            Column of ``adata.obs`` that holds the group of each sample. Not needed with lists of sample names.
        cell_type_key
            Column of ``adata.obs`` to report each cell type separately. ``None`` pools all cells.
        marker_pairs
            Pairs of protein and gene name to compare.
        indices
            Positions of the cells to use. Defaults to all cells.
        batch_size
            Cells per minibatch. It changes speed and memory only.
        library_size
            RNA total that decoded expression is scaled to.
        transform_batch
            Batch to decode in: an integer is a batch code, a string a batch name.
        pseudocount
            Added to RNA means before ``log2``. ``None`` uses ``0.5 * library_size / 1e4``.
        protein_pseudocount
            Added to native protein means before ``log2``, in counts.
        discordance_lfc_threshold
            Smallest protein change, and smallest gap to the RNA change, for a post-transcriptional call
            (``log2``).
        impute_unmeasured
            Return the model's prediction for proteins a sample did not measure. By default they are ``NaN``.
        """
        return _attribute_sample_shifts(
            self,
            adata=adata,
            group1=group1,
            group2=group2,
            group_key=group_key,
            cell_type_key=cell_type_key,
            marker_pairs=marker_pairs,
            indices=indices,
            batch_size=batch_size,
            library_size=library_size,
            transform_batch=transform_batch,
            pseudocount=pseudocount,
            protein_pseudocount=protein_pseudocount,
            discordance_lfc_threshold=discordance_lfc_threshold,
            impute_unmeasured=impute_unmeasured,
        )

    def get_sample_covariate_effects(
        self,
        adata: AnnData | MuData | None = None,
        *,
        sample_cov_keys: str | Sequence[str],
        sample_subset: Sequence[Any] | None = None,
        indices: npt.ArrayLike | None = None,
        ridge_alpha: float = 1e-2,
        include_features: bool = False,
        cell_type_key: str | None = None,
        batch_size: int = 256,
        library_size: float = 1e4,
        transform_batch: int | str = 0,
        pseudocount: float | None = None,
        protein_pseudocount: float = 0.5,
        impute_unmeasured: bool = False,
    ) -> xr.Dataset:
        """Closed-form ridge OLS (unpenalized intercept) of sample covariates onto ``eps`` and features.

        Parameters
        ----------
        adata
            AnnData or MuData to use. Defaults to the object the model was set up with.
        sample_cov_keys
            One or more sample-level columns of ``adata.obs``.
        sample_subset
            Names of the samples to fit. Defaults to all.
        indices
            Positions of the cells to use. Defaults to all cells.
        ridge_alpha
            Ridge penalty on every term but the intercept.
        include_features
            Also fit gene and protein expression.
        cell_type_key
            Column of ``adata.obs`` to average the gene and protein effects by.
        batch_size
            Cells per minibatch. It changes speed and memory only.
        library_size
            RNA total that decoded expression is scaled to.
        transform_batch
            Batch to decode in: an integer is a batch code, a string a batch name.
        pseudocount
            Added to RNA means before ``log2``. ``None`` uses ``0.5 * library_size / 1e4``.
        protein_pseudocount
            Added to native protein means before ``log2``, in counts.
        impute_unmeasured
            Return the model's prediction for proteins a sample did not measure. By default they are ``NaN``.
        """
        return _get_sample_covariate_effects(
            self,
            adata=adata,
            sample_cov_keys=sample_cov_keys,
            sample_subset=sample_subset,
            indices=indices,
            ridge_alpha=ridge_alpha,
            include_features=include_features,
            cell_type_key=cell_type_key,
            batch_size=batch_size,
            library_size=library_size,
            transform_batch=transform_batch,
            pseudocount=pseudocount,
            protein_pseudocount=protein_pseudocount,
            impute_unmeasured=impute_unmeasured,
        )

    @torch.inference_mode()
    def populate_adata(
        self,
        adata: AnnData | MuData | None = None,
        *,
        u_key: str = "X_hdprovi_u",
        z_key: str = "X_hdprovi_z",
        native_key: str = "native_posterior",
        pos_prob_key: str = "positive_probability",
        qc_key: str | None = "hdprovi_qc",
        n_draws: int = 25,
        batch_size: int = 256,
        drop_isotypes: bool = True,
        impute_unmeasured: bool = False,
        native_posterior_mode: Literal["prior_mean", "gamma_poisson"] = "prior_mean",
        outlier_bg_prob: float = 0.0,
        copy: bool = False,
    ) -> AnnData | MuData:
        """Write HDProVI latent embeddings and protein posteriors onto an AnnData or MuData object.

        Populates ``obsm[u_key]`` (sample-invariant ``u``), ``obsm[z_key]`` (sample-aware ``z``),
        ``obsm[native_key]`` (decontaminated ``native_posterior`` protein counts),
        ``obsm[pos_prob_key]`` (Bayes posterior ``positive_probability``), and optionally a
        compact QC summary dict in ``uns[qc_key]``.

        Parameters
        ----------
        adata
            AnnData or MuData to populate. Defaults to the object the model was set up with.
        u_key
            Key in ``obsm`` for the donor-invariant latent representation ``u``.
        z_key
            Key in ``obsm`` for the donor-aware latent representation ``z``.
        native_key
            Key in ``obsm`` for the ``native_posterior`` protein DataFrame.
        pos_prob_key
            Key in ``obsm`` for the ``positive_probability`` protein DataFrame.
        qc_key
            Key in ``uns`` for a JSON/h5ad-serializable QC summary dict. Pass ``None`` to skip.
        n_draws
            Posterior draws averaged per cell for protein decomposition.
        batch_size
            Cells per minibatch. It changes speed and memory only.
        drop_isotypes
            Leave out isotype controls from the written protein DataFrames.
        impute_unmeasured
            Return model predictions for proteins a sample did not measure. By default they are ``NaN``.
        native_posterior_mode
            ``"prior_mean"`` (default) uses ``P(fg | y) * native_mean``. ``"gamma_poisson"``
            uses the conjugate Gamma-Poisson foreground posterior conditioned on ``y``.
        outlier_bg_prob
            Probability weight in ``[0, 0.5)`` for a heavy-tailed aggregate-contaminant
            component mixed into the background likelihood of ``positive_probability``.
        copy
            When ``True``, write onto a copy of ``adata`` and return it instead of mutating in place.

        Returns
        -------
        AnnData or MuData
            The populated object (in-place unless ``copy=True``).
        """
        self._check_if_trained(warn=False)
        validated = self._validate_anndata(adata)
        target = validated.copy() if copy else validated
        u = self.get_latent_representation(validated, give_mean=True, give_z=False, batch_size=batch_size)
        z = self.get_latent_representation(validated, give_mean=True, give_z=True, batch_size=batch_size)
        decomp = self.get_protein_noise_decomposition(
            validated,
            n_draws=n_draws,
            batch_size=batch_size,
            impute_unmeasured=impute_unmeasured,
            drop_isotypes=drop_isotypes,
            native_posterior_mode=native_posterior_mode,
            outlier_bg_prob=outlier_bg_prob,
        )
        target.obsm[u_key] = u
        target.obsm[z_key] = z
        target.obsm[native_key] = decomp["native_posterior"]
        target.obsm[pos_prob_key] = decomp["positive_probability"]
        if qc_key is not None:
            pos_arr = decomp["positive_probability"].to_numpy(dtype=np.float64)
            amb_arr = decomp["ambient"].to_numpy(dtype=np.float64)
            obs_arr = decomp["observed"].to_numpy(dtype=np.float64)
            valid_pos = np.isfinite(pos_arr)
            mean_pos_frac = float(np.mean(pos_arr[valid_pos] >= 0.5)) if valid_pos.any() else float("nan")
            valid_amb = np.isfinite(amb_arr) & np.isfinite(obs_arr)
            mean_amb_frac = (
                float(np.sum(amb_arr[valid_amb]) / max(float(np.sum(obs_arr[valid_amb])), 1e-12))
                if valid_amb.any()
                else float("nan")
            )
            target.uns[qc_key] = {
                "protein_noise_model": str(getattr(self.module, "protein_noise_model", "totalvi")),
                "native_posterior_mode": str(native_posterior_mode),
                "outlier_bg_prob": float(outlier_bg_prob),
                "n_draws": int(n_draws),
                "n_obs": int(target.n_obs),
                "n_proteins": int(decomp["native_posterior"].shape[1]),
                "mean_positive_fraction": mean_pos_frac,
                "mean_ambient_fraction": mean_amb_frac,
                "keys": {
                    "u": u_key,
                    "z": z_key,
                    "native_posterior": native_key,
                    "positive_probability": pos_prob_key,
                },
            }
        return target

    def export_pseudobulk(
        self,
        adata: AnnData | MuData | None = None,
        *,
        cell_type_key: str,
        sample_key: str | None = None,
        min_cells: int = 10,
        protein_gate_threshold: float = 0.5,
        protein_key: Literal["native_posterior", "native"] = "native_posterior",
        n_draws: int = 10,
        batch_size: int = 256,
        as_mudata: bool = False,
    ) -> dict[str, Any]:
        """Export noise-aware sample-level pseudobulk objects per ``cell_type_key`` level.

        Parameters
        ----------
        adata
            AnnData or MuData to use. Defaults to the object the model was set up with.
        cell_type_key
            Column of ``adata.obs``. One object is returned per level.
        sample_key
            Column that identifies samples. Defaults to the model's own.
        min_cells
            Drop a sample from a cell type when it has fewer cells than this.
        protein_gate_threshold
            Smallest ``positive_probability`` for a positive cell.
        protein_key
            Which decomposition output to aggregate into ``protein_native`` and
            ``protein_native_mean``: ``"native_posterior"`` (default) or ``"native"``.
        n_draws
            Posterior draws for the noise decomposition.
        batch_size
            Cells per minibatch. It changes speed and memory only.
        as_mudata
            Return MuData objects with ``rna`` and ``protein`` modalities. By default the objects are AnnData.
        """
        return _export_pseudobulk(
            self,
            adata=adata,
            cell_type_key=cell_type_key,
            sample_key=sample_key,
            min_cells=min_cells,
            protein_gate_threshold=protein_gate_threshold,
            protein_key=protein_key,
            n_draws=n_draws,
            batch_size=batch_size,
            as_mudata=as_mudata,
        )

    def differential_expression(
        self,
        adata: AnnData | MuData | None = None,
        *,
        group1: str | Sequence[Any] | None = None,
        group2: str | Sequence[Any] | None = None,
        group_key: str | None = None,
        cell_type_key: str | None = None,
        cell_type: str | Sequence[str] | None = None,
        indices: npt.ArrayLike | None = None,
        n_bootstrap: int = 500,
        delta: float = 0.5,
        fdr_target: float = 0.05,
        exclude_switched_off: bool = True,
        switched_off_proteins: Sequence[str] | None = None,
        batch_size: int = 256,
        library_size: float = 1e4,
        transform_batch: int | str = 0,
        pseudocount: float | None = None,
        protein_pseudocount: float = 0.5,
        min_group_mean: float = 0.0,
        random_state: int = 0,
        use_vmap: bool = False,
        impute_unmeasured: bool = False,
        n_permutations: int = 0,
    ) -> dict[str, pd.DataFrame]:
        """Exploratory donor-bootstrapped counterfactual DE for RNA and native protein.

        Requires explicit donor groups ``group1`` and ``group2`` (>= 2 donors per group).
        Calling without donor groups refuses ungrouped cell-level DE; for frequentist
        count-based DE, use :meth:`export_pseudobulk` with donor-pseudobulk PyDESeq2,
        edgeR, or dreamlet.

        ``expected_fdr`` and ``is_de_fdr`` rank features by a per-feature donor bootstrap and
        do not control the false discovery rate: on 20 donors with no real difference the
        default calls named at least one gene in 17 of 100 random 10-vs-10 splits.
        ``n_permutations > 0`` adds donor-label permutation p-values with a
        Benjamini-Hochberg FDR (``permutation_pvalue``, ``permutation_fdr``,
        ``is_de_permutation``). See
        :func:`~hdprovi.model._v2_counterfactual.donor_bootstrapped_differential_expression`.

        Parameters
        ----------
        adata
            AnnData or MuData to use. Defaults to the object the model was set up with.
        group1
            First donor group: a level of ``group_key``, or a list of sample names. Fold changes are ``group1``
            over ``group2``.
        group2
            Second donor group, given in the same way as ``group1``.
        group_key
            Column of ``adata.obs`` that holds the group of each sample. Not needed with lists of sample names.
        cell_type_key
            Column of ``adata.obs`` with cell types. It needs ``cell_type``.
        cell_type
            Cell type or types to test in.
        indices
            Positions of the cells to use. Defaults to all cells.
        n_bootstrap
            Donor bootstrap replicates, at least 10.
        delta
            Smallest absolute ``log2`` fold change that counts as different.
        fdr_target
            Cut-off for ``is_de_fdr`` and ``is_de_permutation``.
        exclude_switched_off
            Leave out proteins the model switched off.
        switched_off_proteins
            Names of those proteins. ``None`` finds them with
            :func:`~hdprovi.diagnostics.check_protein_collapse`.
        batch_size
            Cells per minibatch. It changes speed and memory only.
        library_size
            RNA total that decoded expression is scaled to.
        transform_batch
            Batch to decode in: an integer is a batch code, a string a batch name.
        pseudocount
            Added to RNA means before ``log2``. ``None`` uses ``0.5 * library_size / 1e4``.
        protein_pseudocount
            Added to native protein means before ``log2``, in counts.
        min_group_mean
            Leave out genes whose mean is below this in both groups.
        random_state
            Seed of the bootstrap and the permutations.
        use_vmap
            Not supported: ``True`` raises.
        impute_unmeasured
            Return the model's prediction for proteins a sample did not measure. By default they are ``NaN``.
        n_permutations
            Donor-label permutations. ``0`` skips them.
        """
        if use_vmap:
            raise NotImplementedError("use_vmap=True is not implemented for HDProVI statistics.")
        if group1 is None or group2 is None:
            raise RuntimeError(
                "HDProVI.differential_expression() requires explicit donor groups (group1 and group2) "
                "for donor-bootstrapped counterfactual DE; ungrouped cell-level DE is disabled. "
                "For frequentist count-based DE, use export_pseudobulk() with donor-pseudobulk "
                "PyDESeq2, edgeR, or dreamlet."
            )
        return _donor_bootstrapped_de(
            self,
            adata=adata,
            group1=group1,
            group2=group2,
            group_key=group_key,
            cell_type_key=cell_type_key,
            cell_type=cell_type,
            indices=indices,
            n_bootstrap=n_bootstrap,
            delta=delta,
            fdr_target=fdr_target,
            exclude_switched_off=exclude_switched_off,
            switched_off_proteins=switched_off_proteins,
            batch_size=batch_size,
            library_size=library_size,
            transform_batch=transform_batch,
            pseudocount=pseudocount,
            protein_pseudocount=protein_pseudocount,
            min_group_mean=min_group_mean,
            random_state=random_state,
            impute_unmeasured=impute_unmeasured,
            n_permutations=n_permutations,
        )

    def _legacy_differential_expression_for_reproducibility(
        self,
        adata: AnnData | None = None,
        sample_cov_keys: list[str] | None = None,
        sample_subset: list[str] | None = None,
        indices: npt.ArrayLike | None = None,
        batch_size: int = 128,
        normalize_design_matrix: bool = True,
        mc_samples: int = 50,
        filter_inadmissible_samples: bool = False,
        store_lfc: bool = False,
        donor_key: str | None = None,
        delta: float | None = 0.3,
        lambd: float = 0.0,
        store_baseline: bool = False,
        eps_lfc: float = 1e-6,
        use_vmap: bool = False,
        **filter_samples_kwargs,
    ) -> xr.Dataset:
        """Run the historical non-inferential estimator for private reproduction.

        Fits a per-cell weighted least-squares linear model on the sample-
        specific residual ``eps_d = z_d - z_base`` (the donor latent shift),
        following Boyeau et al. (2023).

        Parameters
        ----------
        adata
            AnnData to compute DE on.  Defaults to the training data.
        sample_cov_keys
            Sample-level covariate column names in ``adata.obs``.
        sample_subset
            Restrict DE to these sample names only.
        indices
            Cell indices to process (default: all cells).
        batch_size
            Dataloader batch size.
        normalize_design_matrix
            Min-max normalize each covariate column to [0, 1].
        mc_samples
            Monte-Carlo draws from ``q(u)``; ``1`` uses the posterior mean.
        filter_inadmissible_samples
            Weight out outlier cell-sample pairs via aggregated-posterior
            admissibility scores (see :meth:`get_outlier_cell_sample_pairs`).
        store_lfc
            If ``True``, compute gene/protein log2-fold-changes (LFC) and store
            ``lfc``, ``lfc_std``, and optionally ``pde`` / ``baseline_expression``
            in the returned dataset.  Feature axis is split into ``gene`` and
            ``protein`` coordinates by this wrapper.
        donor_key
            Column in ``adata.obs`` identifying the donor.  Adds donor dummy
            columns as nuisance covariates (repeated-measures approximation).
        delta
            Effect-size threshold for PDE (``P(|lfc| >= delta)``).  Used only
            when ``store_lfc=True``.  Pass ``None`` to skip PDE.
        lambd
            L2 regularisation for ``X^T M X`` inversion.
        store_baseline
            When ``store_lfc=True``, also store the batch-marginalized baseline
            expression (null decode) as ``baseline_expression``.
        eps_lfc
            Small offset added before log2 to avoid log(0).  Default ``1e-6``.
        use_vmap
            ``True`` is unsupported and fails before validation or inference.
        **filter_samples_kwargs
            Forwarded to :meth:`get_outlier_cell_sample_pairs`.
        """
        if use_vmap:
            raise NotImplementedError("use_vmap=True is not implemented for HDProVI statistics.")
        if self.hierarchy_mode == "centered_v2":
            raise RuntimeError(
                "The historical differential-expression implementation is not available for centered_v2 models."
            )
        adata = self._validate_anndata(adata)
        obs = self._get_obs_df(adata)
        selected_samples, _ = validate_sample_metadata(
            obs,
            sample_key=self.sample_key,
            covariate_keys=list(sample_cov_keys or []),
            donor_key=donor_key,
            sample_subset=sample_subset,
            authoritative_order=self.sample_order,
        )
        ds = _differential_expression(
            self,
            adata=adata,
            sample_cov_keys=list(sample_cov_keys) if sample_cov_keys else [],
            sample_subset=sample_subset,
            indices=indices,
            batch_size=batch_size,
            normalize_design_matrix=normalize_design_matrix,
            mc_samples=mc_samples,
            filter_inadmissible_samples=filter_inadmissible_samples,
            store_lfc=store_lfc,
            donor_key=donor_key,
            delta=delta,
            lambd=lambd,
            store_baseline=store_baseline,
            eps_lfc=eps_lfc,
            use_vmap=use_vmap,
            validated_sample_order=selected_samples,
            **filter_samples_kwargs,
        )
        if store_lfc and "feature" in ds.coords:
            n_genes = self.summary_stats.n_vars
            ds = ds.assign_coords(feature=(["gene"] * n_genes + ["protein"] * (ds.sizes["feature"] - n_genes)))
        ds.attrs.update(
            {
                "interpretation": "historical_private_non_inferential",
                "biological_inference_supported": False,
            }
        )
        return ds

    # ------------------------------------------------------------------
    # Latent representation
    # ------------------------------------------------------------------

    def get_normalized_expression(
        self,
        adata=None,
        indices=None,
        n_samples_overall=None,
        transform_batch=None,
        gene_list=None,
        protein_list=None,
        library_size=1,
        impute_unmeasured: bool = False,
        **kwargs,
    ):
        """TOTALVI ``get_normalized_expression`` with the library scaling applied once.

        scvi-tools 1.5.2 (``scvi/model/_totalvi.py:540``) multiplies the running RNA sum by
        ``library_size`` inside the ``transform_batch`` loop, so two batches at
        ``library_size=1000`` gave row sums near 500500. This runs the upstream method at
        ``library_size=1``, where that loop is exact, and scales the RNA output once.
        Protein output and ``library_size`` of ``1`` or ``"latent"`` are unchanged, except
        that with ``protein_noise_model="ambient_isotype"`` isotype control columns of the
        protein output are ``NaN`` (their foreground probability is not identified), and
        that proteins not measured in a cell's batch or panel are ``NaN`` (as in
        :meth:`get_protein_noise_decomposition`).

        With ``protein_noise_model`` ``"ambient"`` or ``"ambient_isotype"`` the protein
        output is the ``native`` component of :meth:`get_protein_noise_decomposition` (raw
        count scale, mean over ``n_samples`` draws, an scvi-tools argument) unless ``include_protein_background=True``,
        which returns the count-scale total ``native + ambient + nonspecific`` (the ``observed``
        component, batch efficiency included). Both paths come from the decomposition, which does
        not support ``transform_batch``, ``scale_protein``, ``sample_protein_mixing`` or
        ``return_mean=False``; they raise ``NotImplementedError``. ``"totalvi"`` mode is unchanged.
        For backed AnnData, rows come back in the requested order (upstream returns them
        sorted but labels them in request order). See
        :meth:`scvi.model.TOTALVI.get_normalized_expression`.

        Parameters
        ----------
        adata
            AnnData or MuData to use. Defaults to the object the model was set up with.
        indices
            Positions of the cells to use. Defaults to all cells.
        n_samples_overall
            Cells drawn at random from ``indices``. ``None`` uses all.
        transform_batch
            Batch or batches to decode in. ``None`` uses each cell's own.
        gene_list
            Genes to return. Defaults to all.
        protein_list
            Proteins to return. Defaults to all.
        library_size
            RNA total to scale to, or ``"latent"``.
        impute_unmeasured
            Return the model's prediction for proteins a sample did not measure. By default they are ``NaN``.
        """
        resolved = self.adata if adata is None else adata
        if library_size is None:
            library_size = 1  # upstream multiplies by None and raises TypeError
        if n_samples_overall is not None:
            # Same draw as upstream (with replacement); done here so backed data loads the drawn rows.
            indices = np.random.choice(_as_indices(resolved, indices), n_samples_overall)
        native = self.module.protein_noise_model != "totalvi"
        component = "observed" if kwargs.get("include_protein_background", False) else "native"
        native_protein = None
        if native:
            unsupported = [
                name
                for name, used in (
                    ("transform_batch", transform_batch is not None),
                    ("scale_protein", bool(kwargs.get("scale_protein", False))),
                    ("sample_protein_mixing", bool(kwargs.get("sample_protein_mixing", False))),
                    ("return_mean=False", kwargs.get("return_mean", True) is False),
                )
                if used
            ]
            if unsupported:
                raise NotImplementedError(
                    f"With protein_noise_model={self.module.protein_noise_model!r} the protein output comes from "
                    f"get_protein_noise_decomposition, which does not support {unsupported}. Call "
                    "get_protein_noise_decomposition directly, or use protein_noise_model='totalvi'."
                )
            # Drawn first, so the draws match a get_protein_noise_decomposition call under the same seed.
            native_protein = self._native_protein(
                resolved,
                indices,
                protein_list,
                kwargs.get("n_samples", 1),
                kwargs.get("batch_size") or 256,
                component,
                impute_unmeasured=impute_unmeasured,
            )
        loader_indices, inverse = _loader_order(resolved, indices)
        request = dict(
            adata=adata,
            indices=loader_indices,
            transform_batch=transform_batch,
            gene_list=gene_list,
            protein_list=protein_list,
            **kwargs,
        )
        with _eval_mode(self.module):
            library_arg = library_size if isinstance(library_size, str) else 1
            # Upstream indexes the protein-name tuple with a list when it builds DataFrames, so a
            # protein subset is requested as arrays and labelled here.
            frame_subset = (
                protein_list is not None
                and not kwargs.get("return_numpy")
                and not (kwargs.get("n_samples", 1) > 1 and kwargs.get("return_mean", True) is False)
            )
            if frame_subset:
                rna, protein = super().get_normalized_expression(
                    library_size=library_arg, **{**request, "return_numpy": True}
                )
                rows = np.arange(resolved.n_obs) if loader_indices is None else loader_indices
                rows = resolved.obs_names[rows]
                manager = self.get_anndata_manager(resolved)
                genes = _get_var_names_from_manager(manager)
                if gene_list is not None:
                    genes = genes[[gene in gene_list for gene in genes]]
                proteins = np.asarray(self.protein_state_registry.column_names)
                proteins = proteins[[name in protein_list for name in proteins]]
                rna = pd.DataFrame(rna, columns=genes, index=rows)
                protein = pd.DataFrame(protein, columns=proteins, index=rows)
            else:
                rna, protein = super().get_normalized_expression(library_size=library_arg, **request)
            if library_arg == 1 and not isinstance(library_size, str) and library_size != 1:
                rna = rna * library_size
        if inverse is not None:
            names = np.asarray(resolved.obs_names)[_as_indices(resolved, indices)]
            rna = _restore_request_order(rna, inverse, names)
            protein = _restore_request_order(protein, inverse, names)
        if native_protein is not None:
            protein = native_protein.to_numpy() if kwargs.get("return_numpy") else native_protein
        protein = self._isotype_nan(protein, protein_list)
        if not impute_unmeasured:
            protein = self._unavailable_nan(protein, resolved, indices, protein_list)
        return rna, protein

    @torch.inference_mode()
    def get_rna_posterior(
        self,
        adata: AnnData | MuData | None = None,
        indices: npt.ArrayLike | None = None,
        gene_list: Sequence[str] | None = None,
        *,
        library_size: float | None = None,
        credible_mass: float = 0.9,
        n_draws: int = 25,
        batch_size: int = 256,
        random_state: int = 0,
        prior_conflict_alpha: float = 1e-4,
    ) -> dict[str, pd.DataFrame]:
        """True RNA rate of each gene in each cell, with a credible interval.

        :meth:`get_normalized_expression` returns the decoder's prediction, which does not use the
        cell's own count of the gene except through ``z``. This method combines the two. The RNA model
        is negative binomial, which is a Gamma prior on the true rate followed by Poisson counting, so
        the rate given the count ``x`` is ``Gamma(theta + x, theta / mean + 1)``. Genes with many counts
        follow the data and genes with few follow the model.

        The interval covers counting noise and the uncertainty of ``u``. It does not cover differences
        between training seeds, and ambient RNA counts as expression.

        .. warning::
            Do not use it for a gene that is very high in a few cells where the decoder expects almost
            none, such as the antibody genes of a single plasma cell clone. The posterior can then be far
            too low: in one test cell it gave 37 for a count of 6,739. Use the raw counts for such genes;
            the returned ``prior_conflict`` boolean table flags entries whose observed count falls in
            the extreme upper or lower tail of the decoder's Negative Binomial prior-predictive law.

        Parameters
        ----------
        adata
            AnnData or MuData to use. Defaults to the object the model was set up with.
        indices
            Positions of the cells to use. Defaults to all cells.
        gene_list
            Genes to return. Defaults to all, which is a dense cells x genes table per output.
        library_size
            ``None`` returns counts at the cell's own depth. A number divides by the cell's RNA total
            and multiplies by it, so cells can be compared.
        credible_mass
            Share of the posterior inside ``lower`` to ``upper``, with equal tails.
        n_draws
            Posterior draws of the latent state per cell.
        batch_size
            Cells per minibatch. It changes speed and memory only.
        random_state
            Seed of all draws. The global random state is left as it was.
        prior_conflict_alpha
            Two-sided Negative Binomial prior-predictive tail threshold in ``(0, 0.5)`` used to flag
            extreme clonal outliers in ``prior_conflict`` (flags entries with upper- or lower-tail
            probability ``< prior_conflict_alpha / 2``).

        Returns
        -------
        Dict of cells x genes DataFrames: ``mean``, ``lower`` and ``upper`` of the rate, ``log_mean``
        and ``log_sd``, the mean and SD of its natural log, and ``prior_conflict``, a boolean indicator
        flagging extreme prior-data conflicts where the conjugate Gamma posterior strongly shrinks
        the observed count.
        """
        self._check_if_trained(warn=False)
        if self.module.gene_likelihood != "nb":
            raise NotImplementedError(
                f"get_rna_posterior needs gene_likelihood='nb'; this model uses {self.module.gene_likelihood!r}."
            )
        if isinstance(n_draws, bool) or not isinstance(n_draws, (int, np.integer)) or n_draws < 1:
            raise ValueError(f"n_draws must be an integer >= 1; got {n_draws!r}.")
        if not 0.0 < credible_mass < 1.0:
            raise ValueError(f"credible_mass must lie in (0, 1); got {credible_mass!r}.")
        if library_size is not None and not (np.isfinite(library_size) and library_size > 0):
            raise ValueError(f"library_size must be None or finite and > 0; got {library_size!r}.")
        if (
            isinstance(prior_conflict_alpha, bool)
            or not np.isfinite(prior_conflict_alpha)
            or not (0.0 < float(prior_conflict_alpha) < 0.5)
        ):
            raise ValueError(f"prior_conflict_alpha must lie in (0, 0.5); got {prior_conflict_alpha!r}.")
        from scipy.stats import nbinom

        adata = self._validate_anndata(adata)
        indices = _as_indices(adata, indices)
        genes = np.asarray(_get_var_names_from_manager(self.get_anndata_manager(adata)))
        columns = np.arange(genes.size)
        if gene_list is not None:
            columns = pd.Index(genes).get_indexer(list(gene_list))
            missing = [g for g, c in zip(gene_list, columns, strict=True) if c < 0]
            if missing:
                raise ValueError(f"gene_list has genes the model does not hold: {missing}.")
        keep = torch.as_tensor(columns, device=self.device)
        tails = torch.tensor([(1 - credible_mass) / 2, (1 + credible_mass) / 2], device=self.device)
        rate_draws = -(-200 // n_draws)  # at least 200 rates per cell and gene for the interval
        half_alpha = float(prior_conflict_alpha) / 2.0

        loader_indices, inverse = _loader_order(adata, indices)
        chunks: dict[str, list] = {}
        devices = [self.device] if self.device.type == "cuda" else []
        with _eval_mode(self.module), torch.random.fork_rng(devices=devices):
            torch.manual_seed(random_state)
            for tensors in self._make_data_loader(adata=adata, indices=loader_indices, batch_size=batch_size):
                tensors = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in tensors.items()}
                # One draw keeps the draw axis, so the averages below see the same shape
                inference = self.module.inference(**self.module._get_inference_input(tensors), n_samples=n_draws)
                px_ = self.module.generative(**self.module._get_generative_input(tensors, inference))["px_"]
                x = tensors[REGISTRY_KEYS.X_KEY]
                x_keep = x[:, keep]
                prior_mean = px_["rate"][..., keep].clamp_min(1e-10)
                if prior_mean.ndim == 2:
                    prior_mean = prior_mean.unsqueeze(0)
                theta = px_["r"].expand(*px_["r"].shape[:-1], genes.size)[..., keep].expand_as(prior_mean)
                shape, inverse_scale = theta + x_keep, theta / prior_mean + 1
                per_count = torch.ones_like(x[:, :1])
                if library_size is not None:
                    per_count = library_size / x.sum(-1, keepdim=True).clamp_min(1.0)
                rates = torch.distributions.Gamma(shape, inverse_scale).sample((rate_draws,)).flatten(0, 1)
                bounds = torch.quantile(rates, tails, dim=0) * per_count
                log_rate = torch.digamma(shape) - inverse_scale.log()
                log_var = torch.polygamma(1, shape).mean(0) + log_rate.var(0, unbiased=False)
                mu_bar = prior_mean.mean(0).cpu().numpy().astype(np.float64)
                theta_bar = theta.mean(0).clamp_min(1e-8).cpu().numpy().astype(np.float64)
                x_np = np.floor(np.maximum(x_keep.cpu().numpy().astype(np.float64), 0.0))
                nb_p = np.clip(theta_bar / (theta_bar + mu_bar), 1e-15, 1.0 - 1e-15)
                p_upper = nbinom.sf(x_np - 1.0, theta_bar, nb_p)
                p_lower = nbinom.cdf(x_np, theta_bar, nb_p)
                conflict = (p_upper < half_alpha) | (p_lower < half_alpha)
                values = {
                    "mean": (shape / inverse_scale).mean(0) * per_count,
                    "lower": bounds[0],
                    "upper": bounds[1],
                    "log_mean": log_rate.mean(0) + per_count.log(),
                    "log_sd": log_var.sqrt(),
                }
                for key, value in values.items():
                    chunks.setdefault(key, []).append(value.cpu().numpy())
                chunks.setdefault("prior_conflict", []).append(conflict)
        frames = {}
        for key, parts in chunks.items():
            values = np.concatenate(parts)
            frames[key] = pd.DataFrame(
                values if inverse is None else values[inverse], index=adata.obs_names[indices], columns=genes[columns]
            )
        return frames

    def _native_protein(
        self, adata, indices, protein_list, n_draws, batch_size, component="native", *, impute_unmeasured: bool = False
    ):
        """One decomposition component (``native``, or ``observed`` = native + ambient + nonspecific) as a frame."""
        # Isotype columns stay; `_isotype_nan` blanks them in "ambient_isotype" mode only.
        native = self._protein_decomposition(
            adata,
            indices,
            n_draws,
            batch_size,
            drop_isotypes=False,
            impute_unmeasured=impute_unmeasured,
        )[component]
        names = np.asarray(self.adata_manager.get_state_registry(REGISTRY_KEYS.PROTEIN_EXP_KEY).column_names)
        if protein_list is not None:
            names = names[np.isin(names, list(protein_list))]
        return native.reindex(columns=names)

    def _in_request_order(self, method, adata, indices, **kwargs):
        """Run an inherited ``method`` loading each backed cell once, then restore request order."""
        resolved = self.adata if adata is None else adata
        loader_indices, inverse = _loader_order(resolved, indices)
        output = method(adata=adata, indices=loader_indices, **kwargs)
        if inverse is None:
            return output
        names = np.asarray(resolved.obs_names)[_as_indices(resolved, indices)]
        return _restore_request_order(output, inverse, names)

    def get_protein_foreground_probability(self, adata=None, indices=None, **kwargs):
        """TOTALVI ``get_protein_foreground_probability`` in request order; isotype columns are ``NaN``.

        Rows come back in the requested order on backed AnnData. With
        ``protein_noise_model="ambient_isotype"`` the loss is the same for any mixing logit of
        an isotype control, so its foreground probability is not identified. Those columns are
        ``NaN``, as in :meth:`get_protein_noise_decomposition`. Proteins not measured in a
        cell's batch or panel are ``NaN`` in every mode. Pass
        arguments after ``indices`` by keyword. See
        :meth:`scvi.model.TOTALVI.get_protein_foreground_probability`.

        Parameters
        ----------
        adata
            AnnData or MuData to use. Defaults to the object the model was set up with.
        indices
            Positions of the cells to use. Defaults to all cells.
        """
        resolved = self.adata if adata is None else adata
        protein_list = kwargs.get("protein_list")
        wants_frame = not kwargs.get("return_numpy")
        # Upstream indexes a tuple with a list when it builds a DataFrame for a protein subset,
        # so ask for arrays and label them here.
        with _eval_mode(self.module):  # upstream leaves dropout and BatchNorm as the caller set them
            out = self._in_request_order(
                super().get_protein_foreground_probability, adata, indices, **{**kwargs, "return_numpy": True}
            )
        if wants_frame and out.ndim == 2:
            names = np.asarray(self.protein_state_registry.column_names)
            if protein_list is not None:
                names = names[np.isin(names, list(protein_list))]
            rows = resolved.obs_names[_as_indices(resolved, indices)]
            out = pd.DataFrame(out, index=rows, columns=names)
        out = self._isotype_nan(out, protein_list)
        return self._unavailable_nan(out, resolved, indices, protein_list)

    def get_latent_library_size(self, adata=None, indices=None, **kwargs):
        """Library size of each cell, with rows in the requested order on backed data.

        With ``use_observed_lib_size=True`` (default) this is the observed RNA total,
        which is what the loss uses, and ``give_mean`` has no effect. (The inherited
        method returns the encoder's library posterior, which that model never trains.)
        Otherwise see :meth:`scvi.model.TOTALVI.get_latent_library_size`.

        Parameters
        ----------
        adata
            AnnData to use. Defaults to the training data.
        indices
            Cells to use, as positions in ``adata``. ``None`` uses all cells.
        **kwargs
            Passed to :meth:`scvi.model.TOTALVI.get_latent_library_size`.

        Returns
        -------
        :class:`numpy.ndarray`
            Library size of each requested cell, in request order.
        """
        if self.module.use_observed_lib_size:
            kwargs["give_mean"] = False
        return self._in_request_order(super().get_latent_library_size, adata, indices, **kwargs)

    @torch.inference_mode()
    def get_protein_background_mean(self, adata=None, indices=None, batch_size=None, n_draws: int = 25):
        """Protein background rate of each cell, averaged over ``n_draws`` posterior draws.

        The inherited method returns the rate of a single draw.

        Parameters
        ----------
        adata
            AnnData to use. Defaults to the training data.
        indices
            Cells to use, as positions in ``adata``. ``None`` uses all cells.
        batch_size
            Minibatch size. ``None`` uses the scvi-tools default.
        n_draws
            Number of posterior draws to average.

        Returns
        -------
        :class:`numpy.ndarray`
            Background rate of each cell and protein, shape ``(n_cells, n_proteins)``, in
            request order (also on backed AnnData).
        """
        if isinstance(n_draws, bool) or not isinstance(n_draws, (int, np.integer)) or n_draws < 1:
            raise ValueError(f"n_draws must be a positive integer; got {n_draws!r}.")
        adata = self._validate_anndata(adata)
        loader_indices, inverse = _loader_order(adata, indices)
        loader = self._make_data_loader(adata=adata, indices=loader_indices, batch_size=batch_size)
        means = []
        with _eval_mode(self.module):
            for tensors in loader:
                total = 0
                for _ in range(n_draws):
                    _, generative_outputs = self.module.forward(tensors, compute_loss=False)
                    total = total + generative_outputs["py_"]["rate_back"]
                means.append((total / n_draws).cpu().numpy())
        means = np.concatenate(means)
        return means if inverse is None else means[inverse]

    @torch.inference_mode()
    def _get_denoised_samples(
        self, adata=None, indices=None, n_samples=25, batch_size=64, rna_size_factor=1000, transform_batch=None
    ):
        """Denoised posterior predictive draws, shape ``(cells, features, n_samples)``.

        Two faults of the inherited helper are fixed: ``n_samples=1`` raised, and under
        the ambient models the protein draws kept ambient and nonspecific counts. They
        now draw the ``native`` part only.
        """
        # one draw gives 2-D tensors upstream, so draw at least two and cut
        draws = max(n_samples, 2)
        if self.module.protein_noise_model == "totalvi":
            upstream = super()._get_denoised_samples(
                adata=adata,
                indices=indices,
                n_samples=draws,
                batch_size=batch_size,
                rna_size_factor=rna_size_factor,
                transform_batch=transform_batch,
            )
            return upstream[:, :, :n_samples]

        adata = self._validate_anndata(adata)
        loader_indices, inverse = _loader_order(adata, indices)
        loader = self._make_data_loader(adata=adata, indices=loader_indices, batch_size=batch_size)
        chunks = []
        for tensors in loader:
            _, generative_outputs = self.module.forward(
                tensors,
                inference_kwargs={"n_samples": draws},
                generative_kwargs={"transform_batch": transform_batch},
                compute_loss=False,
            )
            px_, py_ = generative_outputs["px_"], generative_outputs["py_"]
            native = py_["native_mean"]
            rate = torch.cat((rna_size_factor * px_["scale"], native), dim=-1)
            dispersion = torch.cat((px_["r"].expand_as(px_["scale"]), py_["r"].expand_as(native)), dim=-1).expand_as(
                rate
            )
            # Gamma with mean `rate`; a rate of 0 (isotype controls) draws 0
            data = torch.distributions.Gamma(dispersion.cpu(), 1.0).sample() * (rate / dispersion).cpu()
            foreground = torch.distributions.Bernoulli(logits=-py_["mixing"]).sample().cpu()
            n_genes = px_["scale"].shape[-1]
            data[..., n_genes:] *= foreground
            chunks.append(np.transpose(data.numpy(), (1, 2, 0)))
        samples = np.concatenate(chunks, axis=0)[:, :, :n_samples]
        return samples if inverse is None else samples[inverse]

    def posterior_predictive_sample(self, adata=None, indices=None, **kwargs):
        """TOTALVI ``posterior_predictive_sample`` with rows in the requested order on backed data.

        Parameters
        ----------
        adata
            AnnData or MuData to use. Defaults to the object the model was set up with.
        indices
            Positions of the cells to use. Defaults to all cells.
        """
        return self._in_request_order(super().posterior_predictive_sample, adata, indices, **kwargs)

    @torch.inference_mode()
    def get_feature_correlation_matrix(
        self,
        adata=None,
        indices=None,
        n_draws: int = 10,
        batch_size: int = 64,
        library_size: int = 1000,
        transform_batch=None,
        correlation_type: Literal["spearman", "pearson"] = "spearman",
        log_transform: bool = False,
        silent: bool = True,
        max_gb: float | None = 4.0,
    ):
        """TOTALVI ``get_feature_correlation_matrix`` that samples from ``adata``.

        The scvi-tools 1.5.2 body (``scvi/model/_totalvi.py:1046-1131``) validates
        ``adata`` but calls ``_get_denoised_samples`` without it, so correlations always
        came from the training data. This copy passes ``adata`` through. With
        ``protein_noise_model="ambient_isotype"`` the isotype rows and columns are ``NaN``,
        because a control's mixing gate is not identified. The working memory grows with
        cells x ``n_draws`` x features; a call estimated above ``max_gb`` GiB raises before it
        allocates (``None`` turns the check off). See
        :meth:`scvi.model.TOTALVI.get_feature_correlation_matrix`.

        Parameters
        ----------
        adata
            AnnData or MuData to use. Defaults to the object the model was set up with.
        indices
            Positions of the cells to use. Defaults to all cells.
        n_draws
            Posterior draws per cell. The draws are pooled, not averaged.
        batch_size
            Cells per minibatch. It changes speed and memory only.
        library_size
            RNA total that decoded expression is scaled to.
        transform_batch
            Batch or batches to decode in. ``None`` uses each cell's own.
        correlation_type
            ``"spearman"`` or ``"pearson"``.
        log_transform
            Take logs of the denoised values first.
        silent
            Hide the progress bar.
        max_gb
            Raise when the estimated memory exceeds this many GiB. ``None`` turns the check off.
        """
        from collections.abc import Iterable

        import pandas as pd
        from scipy.stats import spearmanr
        from scvi.model._utils import (
            _get_batch_code_from_category,
            _get_var_names_from_manager,
        )
        from scvi.utils import track

        if correlation_type not in ("spearman", "pearson"):
            raise ValueError(f"correlation_type must be 'spearman' or 'pearson'; got {correlation_type!r}.")
        adata = self._validate_anndata(adata)
        adata_manager = self.get_anndata_manager(adata, required=True)
        if not isinstance(transform_batch, Iterable):
            transform_batch = [transform_batch]
        transform_batch = _get_batch_code_from_category(adata_manager, transform_batch)

        # Backed AnnData rejects repeated indices; load each cell once and expand back.
        loader_indices, inverse = _loader_order(adata, indices)
        n_cells = self._n_selected_cells(adata, indices)
        n_features = self.summary_stats.n_vars + self.summary_stats.n_proteins
        # Bytes per draw: the draws (4), their float64 copy (8) and, for Spearman, the ranks (8).
        self._check_output_size(
            float(n_cells) * n_draws * n_features * (20 if correlation_type == "spearman" else 12),
            max_gb,
            "The feature correlation matrix",
            "Pass a random subset of cells as indices, or a smaller n_draws.",
        )
        corr_mats = []
        for b in track(transform_batch, disable=silent):
            with _eval_mode(self.module):
                denoised_data = self._get_denoised_samples(
                    adata=adata,
                    n_samples=n_draws,
                    batch_size=batch_size,
                    rna_size_factor=library_size,
                    transform_batch=b,
                    indices=loader_indices,
                )
            if inverse is not None:
                denoised_data = denoised_data[inverse]
            # Stack the posterior samples as extra rows: (cells * samples, features).
            flattened = np.concatenate([denoised_data[:, :, i] for i in range(n_draws)], axis=0).astype(np.float64)
            if log_transform is True:
                # Upstream reads self.n_genes, which neither TOTALVI nor HDProVI defines.
                n_genes = self.summary_stats.n_vars
                flattened[:, :n_genes] = np.log(flattened[:, :n_genes] + 1e-8)
                flattened[:, n_genes:] = np.log1p(flattened[:, n_genes:])
            if correlation_type == "pearson":
                corr_matrix = np.corrcoef(flattened, rowvar=False)
            else:
                corr_matrix, _ = spearmanr(flattened, axis=0)
            corr_mats.append(corr_matrix)
        corr_matrix = np.mean(np.stack(corr_mats), axis=0)
        names = np.concatenate(
            [
                np.asarray(_get_var_names_from_manager(adata_manager)),
                self.protein_state_registry.column_names,
            ]
        )
        corr = pd.DataFrame(corr_matrix, index=names, columns=names)
        if self.module.protein_noise_model == "ambient_isotype" and self.isotype_names:
            # A control's sampled mixing gate is not identified, so its correlations are not either.
            is_iso = np.isin(np.asarray(names).astype(str), self.isotype_names)
            corr.iloc[is_iso, :] = np.nan
            corr.iloc[:, is_iso] = np.nan
        return corr

    def get_latent_representation(
        self,
        adata: AnnData | MuData | None = None,
        indices: npt.ArrayLike | None = None,
        give_mean: bool = True,
        batch_size: int | None = None,
        give_z: bool = False,
        **kwargs,
    ) -> npt.NDArray:
        """Compute the latent representation of the data.

        Parameters
        ----------
        adata
            AnnData object. Defaults to the object used to initialise the model.
        indices
            Indices of observations to use.
        give_mean
            If ``True``, uses the posterior mean of ``u`` as the query to
            :class:`~.EncoderUZ`.  When ``give_z=True`` and ``give_mean=True``,
            returns ``z_mean = z_base(u_mean) + eps(u_mean, d)``.
        batch_size
            Minibatch size.
        give_z
            If ``False`` (default, as in upstream MrVI), returns ``u``, the
            representation for cell maps and clustering. If ``True``, returns the
            sample-aware ``z = z_base + eps`` using the cell's actual donor index;
            ``z`` separates donors strongly and is meant for per-cell sample comparisons.
            Under the legacy default encoder, ``u`` is sample-conditioned; it
            is sample-blind only when explicitly configured as such.

        Returns
        -------
        If ``give_z=True``, an array of shape ``(n_obs, n_latent)``.
        If ``give_z=False``, an array of shape ``(n_obs, n_latent_u)``.

        Notes
        -----
        This method does **not** delegate to
        :meth:`super().get_latent_representation` for the ``give_z=True`` path.
        The base class returns ``qz.loc`` when ``give_mean=True``, and ``qz`` is
        the distribution over ``u`` — silently discarding the donor residual.
        Both paths are implemented manually to avoid this silent wrong-output bug.
        """
        if kwargs:
            raise TypeError(
                "HDProVI.get_latent_representation() got unsupported keyword "
                f"arguments {sorted(kwargs)}; mc_samples, return_dist and dataloader "
                "from the base class are not implemented."
            )
        self._check_if_trained(warn=False)
        adata = self._validate_anndata(adata)
        loader_indices, inverse = _loader_order(adata, indices)
        scdl = self._make_data_loader(adata=adata, indices=loader_indices, batch_size=batch_size)

        was_training = self.module.training
        self.module.eval()
        results = []
        try:
            for tensors in scdl:
                inf_inputs = self.module._get_inference_input(tensors)
                with torch.inference_mode():
                    out = self.module.inference(**inf_inputs)

                if not give_z:
                    # Return u (sample-conditioned base, posterior mean or sample)
                    rep = out["qz"].loc if give_mean else out["u"]
                else:
                    # give_z=True: return z = z_base + eps using real sample_index.
                    # When give_mean=False, out[Z_KEY] is already z_base + eps from
                    # the reparameterised sample.  When give_mean=True we re-run qz
                    # with u_mean so the returned z uses the posterior mean of u.
                    if give_mean:
                        sample_index = inf_inputs["sample_index"]
                        u_mean = out["qz"].loc
                        with torch.inference_mode():
                            if self.hierarchy_mode == "centered_v2":
                                _, _, _, z_all = self.module._all_sample_residuals(u_mean)
                                rep = self.module._gather_sample(
                                    z_all,
                                    sample_index,
                                )
                            else:
                                z_base, eps, _ = self.module.qz(
                                    u_mean,
                                    sample_index,
                                    deterministic=True,
                                )
                                rep = z_base + eps
                    else:
                        rep = out[MODULE_KEYS.Z_KEY]

                results.append(rep.detach().cpu().numpy())
        finally:
            self.module.train(was_training)
        latent = np.concatenate(results, axis=0)
        return latent if inverse is None else latent[inverse]

    # ------------------------------------------------------------------
    # Counterfactual representations (internal)
    # ------------------------------------------------------------------

    def _iter_cf_representations(
        self,
        adata: AnnData,
        indices: npt.ArrayLike | None,
        batch_size: int,
        give_mean: bool = True,
    ):
        """Yield ``(reps, cell_positions)`` per minibatch of counterfactual ``z``.

        For each cell, runs the encoder once to get ``qz``, then loops over
        all ``n_sample`` donors.  For each donor ``d``:

        .. code-block::

            cf_sample = d * ones(n_cells)
            z_base, eps = module.qz(u, cf_sample)
            z[cell, d, :] = z_base + eps

        ``reps`` has shape ``(n_cells_in_minibatch, n_sample, n_latent)`` and
        ``cell_positions`` holds the row positions of those cells in ``adata``.
        ``give_mean=True`` uses ``qz.loc`` (posterior mean of the encoder) as ``u``;
        otherwise the sampled ``u`` from inference.
        """
        scdl = self._make_data_loader(adata=adata, indices=indices, batch_size=batch_size)
        n_sample = self.summary_stats.n_sample

        was_training = self.module.training
        self.module.eval()
        try:
            with torch.inference_mode():
                for tensors in tqdm(scdl, desc="Counterfactual representations"):
                    cell_idx = tensors[REGISTRY_KEYS.INDICES_KEY].long().flatten()

                    # Full TotalVI + HDProVI encoder pass
                    inf_inputs = self.module._get_inference_input(tensors)
                    base_out = self.module.inference(**inf_inputs)

                    # u: sample-conditioned base (conditioned on real donor)
                    if give_mean:
                        u = base_out["qz"].loc  # posterior mean of qu: (batch, n_latent)
                    else:
                        u = base_out["u"]  # reparameterised sample from qu

                    n_cells = u.shape[0]
                    dev = u.device

                    if self.hierarchy_mode == "centered_v2":
                        _, _, _, z_all = self.module._all_sample_residuals(u)
                        batch_reps = z_all.detach().cpu().numpy()
                    else:
                        # Preserve the legacy counterfactual path exactly.
                        cf_zs = []
                        for d in range(n_sample):
                            cf_sample = torch.full(
                                (n_cells, 1),
                                d,
                                dtype=torch.long,
                                device=dev,
                            )
                            z_base, eps, _ = self.module.qz(u, cf_sample, deterministic=give_mean)
                            cf_zs.append((z_base + eps).detach().cpu())

                        batch_reps = torch.stack(cf_zs, dim=0).permute(1, 0, 2).numpy()
                    yield batch_reps, cell_idx.numpy()
        finally:
            self.module.train(was_training)

    def _n_selected_cells(self, adata: AnnData, indices: npt.ArrayLike | None) -> int:
        """Number of cells ``indices`` selects (all cells when ``None``)."""
        if indices is None:
            return adata.n_obs
        return len(np.arange(adata.n_obs)[np.asarray(indices)])

    @staticmethod
    def _check_output_size(n_bytes: float, max_gb: float | None, what: str, hint: str) -> None:
        """Raise before allocating an output larger than ``max_gb`` GiB."""
        if max_gb is not None and n_bytes > max_gb * 2**30:
            raise ValueError(
                f"{what} would need {n_bytes / 2**30:.1f} GiB, above max_gb={max_gb}. "
                f"{hint} Pass max_gb=None to allow it."
            )

    def _compute_cf_representations(
        self,
        adata: AnnData,
        indices: npt.ArrayLike | None,
        batch_size: int,
        give_mean: bool = True,
    ) -> tuple[npt.NDArray, list[str]]:
        """Counterfactual ``z`` for every cell x donor combination.

        Returns ``(reps, cell_names)`` with ``reps`` of shape ``(n_cells, n_sample,
        n_latent)``; see :meth:`_iter_cf_representations`.
        """
        # Backed AnnData loads each cell once in ascending order; ``inverse`` maps the
        # loaded rows back to the request order.
        loader_indices, inverse = _loader_order(adata, indices)
        all_reps = []
        all_positions = []
        for batch_reps, cell_positions in self._iter_cf_representations(
            adata, loader_indices, batch_size, give_mean=give_mean
        ):
            all_positions.append(cell_positions)
            all_reps.append(batch_reps)
        reps = np.concatenate(all_reps, axis=0)
        positions = np.concatenate(all_positions)
        if inverse is not None:
            reps, positions = reps[inverse], positions[inverse]
        return reps, adata.obs_names[positions].tolist()

    # ------------------------------------------------------------------
    # Public counterfactual API
    # ------------------------------------------------------------------

    def _validate_anndata(self, adata=None, copy_if_view: bool = True):
        """Validate ``adata`` after resetting its row positions in ``obs["_indices"]``.

        ``_indices`` is written once in ``setup_anndata``. A subset, reordered or
        concatenated copy keeps the parent's positions, which then index the wrong
        rows of ``adata.obs_names`` when cell names are attached to outputs.
        """
        if adata is not None and adata is not self.adata:
            # Same in-place view handling as the base class (raises if a view and
            # copy_if_view=False), so the caller's object is registered once.
            _check_if_view(adata, copy_if_view=copy_if_view)
            adata.obs["_indices"] = np.arange(adata.n_obs).astype(int)
            self._check_feature_names(adata)
            self._check_transfer_counts(adata)
            if self.get_anndata_manager(adata, required=False) is None:
                self._code_registered_ids(adata)
        else:
            if hasattr(self.adata, "mod"):
                self._check_modality_rows(self.adata)  # reordered in place after setup
            self._check_registered_protein_axis(self.adata)
        return super()._validate_anndata(adata, copy_if_view=copy_if_view)

    def _check_transfer_counts(self, adata) -> None:
        """Raise if the RNA or protein matrix of new data is not raw counts, as setup requires.

        A copy of registered data shares its scvi-tools registration, so every new matrix object is
        scanned once; later calls with the same object skip the scan.
        """
        setup_args = self.adata_manager.registry["setup_args"]
        checked = self.__dict__.setdefault("_count_checked_matrices", {})

        def validate_count_matrix(matrix, *, name):
            ref = checked.get(id(matrix))
            if ref is not None and ref() is matrix:
                return
            _validate_count_matrix(matrix, name=name)
            for key in [k for k, r in checked.items() if r() is None]:
                del checked[key]
            try:
                checked[id(matrix)] = weakref.ref(matrix)
            except TypeError:  # not weak-referenceable: scanned on every call
                pass

        if hasattr(adata, "mod"):
            modalities = setup_args.get("modalities") or {}
            for mod_arg, layer_arg, what in (
                ("rna_layer", "rna_layer", "RNA"),
                ("protein_layer", "protein_layer", "protein"),
            ):
                mod_name, layer = modalities.get(mod_arg), setup_args.get(layer_arg)
                if mod_name in adata.mod and (layer is None or layer in adata.mod[mod_name].layers):
                    mod = adata.mod[mod_name]
                    validate_count_matrix(
                        mod.X if layer is None else mod.layers[layer], name=f"mdata[{mod_name!r}] {what}"
                    )
            return
        layer = setup_args.get("layer")
        if layer is None or layer in adata.layers:
            name = "adata.X RNA" if layer is None else f"adata.layers[{layer!r}] RNA"
            validate_count_matrix(adata.X if layer is None else adata.layers[layer], name=name)
        key = setup_args.get("protein_expression_obsm_key")
        if key is not None and key in adata.obsm:
            validate_count_matrix(adata.obsm[key], name=f"adata.obsm[{key!r}] protein")

    def _code_registered_ids(self, adata) -> None:
        """Write sample and batch ids that match the registry only as strings (``5`` for ``"5"``) in registry form.

        A query model registers sample and batch ids as strings, so new data with numeric ids would fail.
        The column of ``adata`` is converted in place, with a warning; unknown ids are left for scvi-tools to refuse.
        """
        setup_args = self.adata_manager.registry["setup_args"]
        modalities = setup_args.get("modalities") or {}
        for arg_name, field in (("sample_key", REGISTRY_KEYS.SAMPLE_KEY), ("batch_key", REGISTRY_KEYS.BATCH_KEY)):
            col = setup_args.get(arg_name)
            if col is None:
                continue
            obs = adata.obs
            if hasattr(adata, "mod") and modalities.get(arg_name) in adata.mod:
                obs = adata.mod[modalities[arg_name]].obs
            if col not in obs.columns:
                continue
            mapping = list(self.adata_manager.get_state_registry(field).categorical_mapping)
            known = set(mapping)
            if all(v in known for v in pd.unique(obs[col].dropna())):
                continue
            matched, unseen, _ = _match_categories(obs[col], mapping)
            if unseen:
                continue
            present = {m for m in matched if m is not None}
            obs[col] = pd.Categorical(matched, categories=[c for c in mapping if c in present])
            warnings.warn(
                f"obs[{col!r}] holds ids the model registered in another form (for example {mapping[0]!r}); the "
                "column was converted in place to the registered form.",
                UserWarning,
                stacklevel=4,
            )

    def _check_registered_protein_axis(self, adata) -> None:
        """Raise if the protein columns of the training data were reordered in place after setup.

        The loader reads proteins by position, so a reordered axis would apply the isotype mask,
        ambient rates and output labels to the wrong proteins. Renamed proteins are accepted.
        """
        registered = [str(p) for p in self.adata_manager.get_state_registry(REGISTRY_KEYS.PROTEIN_EXP_KEY).column_names]
        setup_args = self.adata_manager.registry["setup_args"]
        if hasattr(adata, "mod"):
            prot_mod = (setup_args.get("modalities") or {}).get("protein_layer")
            current = list(adata.mod[prot_mod].var_names) if prot_mod in adata.mod else None
            where = f"mdata[{prot_mod!r}].var_names"
        else:
            key = setup_args.get("protein_expression_obsm_key")
            matrix = adata.obsm[key] if (key is not None and key in adata.obsm) else None
            names_key = setup_args.get("protein_names_uns_key")
            if isinstance(matrix, pd.DataFrame):
                current, where = list(matrix.columns), f"adata.obsm[{key!r}] columns"
            elif names_key is not None and names_key in adata.uns:
                current, where = list(adata.uns[names_key]), f"adata.uns[{names_key!r}]"
            else:
                current = None
        if current is None:
            return
        current = [str(p) for p in current]
        known = set(registered)
        if len(current) != len(registered) or any(
            c != r and c in known for c, r in zip(current, registered, strict=True)
        ):
            raise FeatureMismatchError(
                f"{where} no longer match the registered protein names and order: the proteins were reordered, "
                "added or removed in place after setup. Restore the registered order."
            )

    def _check_modality_rows(self, mdata) -> None:
        """Raise if a registered modality holds other cells, or another row order, than the MuData."""
        for mod_name in (self.adata_manager.registry["setup_args"].get("modalities") or {}).values():
            if mod_name in mdata.mod and not mdata.mod[mod_name].obs_names.equals(mdata.obs_names):
                raise ValueError(
                    f"MuData modality {mod_name!r} obs_names do not match mdata.obs_names in exact order; "
                    "align and reindex modalities to mdata.obs_names."
                )

    def _check_feature_names(self, adata) -> None:
        """Raise if RNA or protein names differ from the registered names and order.

        The decoder reads features by position, so an equal-width permutation gives a
        wrong latent without an error; scvi-tools only warns about RNA names on load.
        """
        setup_args = self.adata_manager.registry["setup_args"]
        registered_rna = self.adata_manager.get_state_registry(REGISTRY_KEYS.X_KEY).get("column_names")
        if hasattr(adata, "mod"):
            modalities = setup_args.get("modalities") or {}
            self._check_modality_rows(adata)
            rna_mod = modalities.get("rna_layer")
            prot_mod = modalities.get("protein_layer")
            if rna_mod in adata.mod and registered_rna is not None:
                if list(adata.mod[rna_mod].var_names) != list(registered_rna):
                    raise FeatureMismatchError(
                        f"mdata[{rna_mod!r}].var_names do not match the registered RNA names and order."
                    )
            if prot_mod in adata.mod:
                registered_prot = list(
                    self.adata_manager.get_state_registry(REGISTRY_KEYS.PROTEIN_EXP_KEY).column_names
                )
                if list(adata.mod[prot_mod].var_names) != registered_prot:
                    raise FeatureMismatchError(
                        f"mdata[{prot_mod!r}].var_names do not match the registered protein names and order."
                    )
            return

        if registered_rna is not None and list(adata.var_names) != list(registered_rna):
            raise FeatureMismatchError(
                "adata.var_names do not match the registered RNA names and order; "
                "subset and reorder the genes to the registry."
            )
        key = setup_args.get("protein_expression_obsm_key")
        matrix = adata.obsm[key] if (key is not None and key in adata.obsm) else None
        if isinstance(matrix, pd.DataFrame):
            registered = list(self.adata_manager.get_state_registry(REGISTRY_KEYS.PROTEIN_EXP_KEY).column_names)
            if list(matrix.columns) != registered:
                raise FeatureMismatchError(
                    f"adata.obsm['{key}'] columns do not match the registered protein names "
                    "and order; reorder the protein matrix to the registry."
                )
        self._check_protein_names(adata)

    def _check_protein_names(self, adata) -> None:
        """Raise if ``adata.uns`` protein names differ from the registered order.

        scvi-tools compares protein names only for a DataFrame in obsm. With a numpy
        matrix the names live in ``uns``, and a reordered axis would be read against the
        registered order without an error, on transfer and on ``load``.
        """
        names_key = self.adata_manager.registry["setup_args"].get("protein_names_uns_key")
        if names_key is None:
            return
        if names_key not in adata.uns:
            warnings.warn(
                f"adata.uns['{names_key}'] is missing, so the protein axis order cannot be "
                "checked against the registry (ad.concat drops uns by default).",
                UserWarning,
                stacklevel=3,
            )
            return
        registered = list(self.adata_manager.get_state_registry(REGISTRY_KEYS.PROTEIN_EXP_KEY).column_names)
        if list(adata.uns[names_key]) != registered:
            raise FeatureMismatchError(
                f"adata.uns['{names_key}'] does not match the registered protein names "
                "and order; reorder the protein matrix to the registry."
            )

    def _admissibility_rows(self, admissibility, cell_names) -> np.ndarray:
        """Boolean ``(n_cell, n_sample)`` support rows, aligned by cell and sample name."""
        if not isinstance(admissibility, xr.DataArray) or set(admissibility.dims) != {
            "cell_name",
            "sample",
        }:
            raise ValueError("admissibility must be an xarray.DataArray over (cell_name, sample).")
        if admissibility.dtype != bool:
            raise ValueError("admissibility must be boolean.")
        for dim in ("cell_name", "sample"):
            if admissibility.indexes[dim].has_duplicates:
                raise ValueError(f"admissibility has duplicate {dim} labels.")
        missing_cells = np.setdiff1d(np.asarray(cell_names), admissibility["cell_name"].values)
        missing_samples = np.setdiff1d(np.asarray(self.sample_order), admissibility["sample"].values)
        if missing_cells.size or missing_samples.size:
            raise ValueError(
                "admissibility must cover every requested cell and registered sample; "
                f"missing {missing_cells.size} cell(s) and samples {missing_samples.tolist()}."
            )
        return (
            admissibility.sel(cell_name=list(cell_names), sample=list(self.sample_order))
            .transpose("cell_name", "sample")
            .values
        )

    def get_local_sample_representation(
        self,
        adata: AnnData | MuData | None = None,
        indices: npt.ArrayLike | None = None,
        batch_size: int = 256,
        give_mean: bool = True,
        max_gb: float | None = 4.0,
        *,
        admissibility: xr.DataArray | None = None,
    ) -> xr.DataArray:
        """Compute the local per-donor latent representation.

        For each cell, returns a ``(n_sample, n_latent)`` matrix of
        counterfactual ``z`` values — one per registered donor.

        Parameters
        ----------
        adata
            AnnData object. Defaults to the object used to initialise the model.
        indices
            Indices of observations to use.
        batch_size
            Minibatch size.
        give_mean
            If ``True``, uses the posterior mean of the encoder as ``u``.
        max_gb
            Raise before encoding when the output would exceed this many GiB
            (``n_cell * n_sample * n_latent`` float32). ``None`` disables the check.
            Pass fewer ``indices`` or use :meth:`get_local_sample_distances` with
            ``cell_type_key`` to stay under it.
        admissibility
            Optional boolean ``(cell_name, sample)`` support mask, for example
            ``get_outlier_cell_sample_pairs()["is_admissible"]``. A cell's
            representation for a sample it has no support in is set to NaN. ``None``
            (default) masks nothing, as upstream MrVI.

        Returns
        -------
        :class:`~xarray.DataArray` of shape ``(n_cell, n_sample, n_latent)``.
        """
        self._check_if_trained(warn=False)
        _refuse_untrained_targets(self, np.arange(len(self.sample_order)))
        adata = self._validate_anndata(adata)
        self._check_output_size(
            4 * self._n_selected_cells(adata, indices) * self.summary_stats.n_sample * self.module.n_latent,
            max_gb,
            "The local sample representation",
            "Pass fewer indices.",
        )

        reps, cell_names = self._compute_cf_representations(adata, indices, batch_size, give_mean=give_mean)
        if admissibility is not None:
            reps = reps.copy()
            reps[~self._admissibility_rows(admissibility, cell_names)] = np.nan
        return xr.DataArray(
            reps,
            dims=["cell_name", "sample", "latent_dim"],
            coords={
                "cell_name": cell_names,
                "sample": self.sample_order,
            },
            name="sample_representations",
        )

    def get_local_sample_distances(
        self,
        adata: AnnData | MuData | None = None,
        indices: npt.ArrayLike | None = None,
        batch_size: int = 256,
        give_mean: bool = True,
        norm: Literal["l2", "l1"] = "l2",
        cell_type_key: str | list[str] | None = None,
        keep_cell: bool = True,
        max_gb: float | None = 4.0,
        *,
        space: Literal["latent", "rna", "protein_native"] = "latent",
        library_size: float = 1e4,
        transform_batch: int | str = 0,
        admissibility: xr.DataArray | None = None,
        impute_unmeasured: bool = False,
    ) -> xr.DataArray | xr.Dataset:
        """Compute cell-specific pairwise donor distance matrices.

        For each cell, computes a symmetric ``(n_sample, n_sample)`` distance
        matrix over the counterfactual donor representations. Distances are
        computed per minibatch, so the ``(n_cell, n_sample, n_latent)``
        representation is never held in memory.

        Parameters
        ----------
        adata
            AnnData object. Defaults to the object used to initialise the model.
        indices
            Indices of observations to use.
        batch_size
            Minibatch size.
        give_mean
            If ``True``, uses the posterior mean of the encoder as ``u``.
        norm
            ``"l2"`` (Euclidean) or ``"l1"`` (Manhattan).
        cell_type_key
            One or more columns of ``adata.obs``, as in
            :meth:`scvi.external.MRVI.get_local_sample_distances`. For each column the
            result holds the mean distance matrix over the cells of each group, as
            ``<column>_distances``.
        keep_cell
            With ``cell_type_key``, also keep the per-cell matrices (variable ``"cell"``).
            ``False`` keeps only the group means, which needs memory for one
            ``(n_sample, n_sample)`` matrix per group. It must be ``True`` without
            ``cell_type_key``.
        max_gb
            Raise before encoding when the per-cell output (``n_cell * n_sample^2``
            float32) would exceed this many GiB. ``None`` disables the check. Use
            ``cell_type_key`` with ``keep_cell=False``, or fewer ``indices``, to stay under it.
        admissibility
            Optional boolean ``(cell_name, sample)`` support mask, for example
            ``get_outlier_cell_sample_pairs()["is_admissible"]``. A cell's distance
            between two samples is NaN unless it has support in both. Group means then
            average each sample pair over the cells with support in that pair, and a
            ``<column>_n_cells`` variable holds those counts. ``None`` (default) masks
            nothing, as upstream MrVI.
        space
            Where to measure distance: ``"latent"``, ``"rna"`` or ``"protein_native"``.
        library_size
            RNA total that decoded expression is scaled to.
        transform_batch
            Batch to decode in: an integer is a batch code, a string a batch name.
        impute_unmeasured
            Return the model's prediction for proteins a sample did not measure. By default they are ``NaN``.

        Returns
        -------
        :class:`~xarray.DataArray` of shape ``(n_cell, n_sample, n_sample)`` without
        ``cell_type_key``. With ``cell_type_key``, an :class:`~xarray.Dataset` with ``"cell"`` (if
        ``keep_cell``) and one ``<column>_distances`` variable of shape ``(<column>, sample_x, sample_y)`` per column.
        """
        self._check_if_trained(warn=False)
        _refuse_untrained_targets(self, np.arange(len(self.sample_order)))
        if space not in ("latent", "rna", "protein_native"):
            raise ValueError(f"Unsupported space {space!r}; choose 'latent', 'rna', or 'protein_native'.")
        if space != "latent":
            return _local_sample_distances_feature_space(
                self,
                adata=adata,
                space=space,
                indices=indices,
                batch_size=batch_size,
                give_mean=give_mean,
                norm=norm,
                cell_type_key=cell_type_key,
                keep_cell=keep_cell,
                admissibility=admissibility,
                max_gb=max_gb,
                library_size=library_size,
                transform_batch=transform_batch,
                impute_unmeasured=impute_unmeasured,
            )
        adata = self._validate_anndata(adata)
        if norm not in ("l2", "l1"):
            raise ValueError(f"Unsupported norm '{norm}'. Choose 'l2' or 'l1'.")
        p = 2.0 if norm == "l2" else 1.0
        group_keys = [cell_type_key] if isinstance(cell_type_key, str) else list(cell_type_key or [])
        obs_df = self._get_obs_df(adata)  # a MuData column may sit in a modality's obs
        for key in group_keys:
            if key not in obs_df:
                raise KeyError(f"cell_type_key column {key!r} is not in adata.obs.")
            if obs_df[key].isna().any():
                raise ValueError(f"cell_type_key column {key!r} has missing labels; fill or drop them first.")
        if not keep_cell and not group_keys:
            raise ValueError("keep_cell=False needs cell_type_key; there would be no output.")

        n_sample = self.summary_stats.n_sample
        n_cells = self._n_selected_cells(adata, indices)
        if keep_cell:
            self._check_output_size(
                4 * n_cells * n_sample * n_sample,
                max_gb,
                "The per-cell distance matrices",
                "Pass cell_type_key with keep_cell=False for group means, or fewer indices.",
            )
        # Backed AnnData loads each cell once in ascending order; ``inverse`` maps the
        # loaded rows back to the request order, and a repeated cell counts once per
        # request in the group means, as it does for in-memory data.
        loader_indices, inverse = _loader_order(adata, indices)
        weight = None if inverse is None else np.bincount(inverse)
        if keep_cell:
            n_loaded = n_cells if inverse is None else weight.size
            dists = np.empty((n_loaded, n_sample, n_sample), dtype=np.float32)
        positions_seen: list[np.ndarray] = []
        sums = {key: {} for key in group_keys}  # key -> group -> [sum matrix, n cells]
        start = 0
        for batch_reps, positions in self._iter_cf_representations(
            adata, loader_indices, batch_size, give_mean=give_mean
        ):
            chunk = torch.as_tensor(batch_reps, dtype=torch.float32)
            batch_d = torch.cdist(chunk, chunk, p=p, compute_mode="donot_use_mm_for_euclid_dist").numpy()
            batch_names = adata.obs_names[positions].tolist()
            positions_seen.append(positions)
            w = np.ones(len(positions)) if weight is None else weight[start : start + len(positions)]
            # A pair counts for a cell only where the cell has support in both samples.
            pair_ok = np.ones(batch_d.shape, dtype=bool)
            if admissibility is not None:
                support = self._admissibility_rows(admissibility, batch_names)
                pair_ok = support[:, :, None] & support[:, None, :]
                batch_d = np.where(pair_ok, batch_d, np.nan)
            if keep_cell:
                dists[start : start + len(positions)] = batch_d
            start += len(positions)
            for key in group_keys:
                labels = obs_df[key].to_numpy()[positions]
                for label in np.unique(labels):
                    in_group = labels == label
                    w_g = w[in_group][:, None, None]
                    total = (np.where(pair_ok[in_group], batch_d[in_group], 0.0) * w_g).sum(axis=0, dtype=np.float64)
                    count = (pair_ok[in_group] * w_g).sum(axis=0).astype(np.int64)
                    prior = sums[key].get(label, [0.0, 0])
                    sums[key][label] = [prior[0] + total, prior[1] + count]

        positions = np.concatenate(positions_seen)
        if inverse is not None:
            positions = positions[inverse]
            if keep_cell:
                dists = dists[inverse]
        cell_names = adata.obs_names[positions].tolist()
        coords = {"sample_x": self.sample_order, "sample_y": self.sample_order}
        if not group_keys:
            return xr.Dataset(
                {"cell": (["cell_name", "sample_x", "sample_y"], dists)},
                coords={"cell_name": cell_names, **coords},
            )
        data_vars = {}
        if keep_cell:
            data_vars["cell"] = (["cell_name", "sample_x", "sample_y"], dists)
        for key in group_keys:
            labels = list(sums[key])
            with np.errstate(invalid="ignore", divide="ignore"):
                means = np.stack([sums[key][g][0] / sums[key][g][1] for g in labels])
            data_vars[f"{key}_distances"] = ([key, "sample_x", "sample_y"], means.astype(np.float32))
            if admissibility is not None:
                counts = np.stack([sums[key][g][1] for g in labels]).astype(np.int64)
                data_vars[f"{key}_n_cells"] = ([key, "sample_x", "sample_y"], counts)
        group_coords = {key: list(sums[key]) for key in group_keys}
        if keep_cell:
            group_coords["cell_name"] = cell_names
        return xr.Dataset(data_vars, coords={**coords, **group_coords})

    def get_sample_divergence(
        self,
        adata: AnnData | MuData | None = None,
        indices: npt.ArrayLike | None = None,
        density_estimator: Literal["knn", "gmm"] = "knn",
        dist_metric: Literal["KL", "JS"] = "KL",
        n_draws: int = 10000,
        num_components: tuple[int, ...] = (5, 10, 15, 20),
        k: int = 50,
        random_state: int | None = 0,
        batch_size: int | None = None,
        gmm_model: Literal["full"] = "full",
        min_cells: int | None = None,
        max_cells_per_sample: int | None = None,
        latent: Literal["z", "u"] = "z",
    ) -> xr.DataArray:
        """GloScope divergence between the cell distributions of every pair of samples.

        Each sample is the distribution of its cells' posterior-mean ``z`` (the
        sample-aware latent of :meth:`get_latent_representation`), so the divergence
        reflects both cell-state composition and within-state sample shifts. This ports
        GloScope (Wang et al., Genome Biol 2024, doi:10.1186/s13059-024-03398-1); parity was
        checked against GloScope 1.4.0 and 2.0.1. ``density_estimator="knn"`` is the estimator with exact R
        parity (verified on Mule to 1e-13). ``density_estimator="gmm"`` does not match R GloScope. The
        mixture (``gmm_model="full"``) is scikit-learn ``GaussianMixture`` with full covariance
        (mclust ``VVV`` with k-means initialisation, not GloScope's ``VVE``). As in R, the Monte Carlo component
        counts follow the hard-classification shares of the sample's cells, and fresh draws
        are made for every sample pair and direction.

        Parameters
        ----------
        adata
            AnnData object. Defaults to the object used to initialise the model.
        indices
            Indices of observations to use.
        density_estimator
            ``"gmm"`` (R GloScope ``dens="GMM"``, its default) fits a full-covariance Gaussian
            mixture per sample. ``"knn"`` (R ``dens="KNN"``) uses k-nearest-neighbour
            estimators with no density fit.
        dist_metric
            ``"KL"`` (GloScope default): ``KL(p||q) + KL(q||p)``. ``"JS"``:
            Jensen-Shannon divergence.
        n_draws
            Monte Carlo draws per sample pair and direction (GMM only). GloScope default.
        num_components
            Candidate GMM component counts, chosen by BIC. GloScope default.
        k
            Neighbour rank for ``density_estimator="knn"``. GloScope default. Samples with ``k`` or
            fewer cells get NaN.
        random_state
            Seed of the GMM fits and Monte Carlo draws. ``None`` uses
            :attr:`scvi.settings.seed`. Each (pair, direction) draw has its own stream derived
            from the seed and the sorted-label rank of the samples, so results do not depend
            on the order of samples or on pair scheduling.
        batch_size
            Minibatch size for encoding.
        gmm_model
            Covariance model of the GMM. ``"full"`` (default): full covariances.
        min_cells
            Leave out samples with fewer cells than this, with a warning that names them. ``None``
            (default) keeps every sample; ``MIN_CELLS`` (500) is the size below which GloScope
            warns. With ``density_estimator="knn"`` a sample needs more than ``k`` cells whatever this is set to;
            a smaller one gets NaN.
        max_cells_per_sample
            Draw this many cells at random, without replacement, from every sample that has more.
            The k-NN estimators use neighbour distances, which grow when a sample has few cells, so
            samples of very different size are not on the same footing. The draw is seeded by
            ``random_state`` (``None`` uses :attr:`scvi.settings.seed`). ``None`` (default) uses
            every cell.
        latent
            ``"z"`` includes the donor effect. ``"u"`` is the shared cell state.

        Returns
        -------
        :class:`~xarray.DataArray` of shape ``(sample_x, sample_y)``, symmetric with a
        zero diagonal, in ``sample_order``. Samples with no cell in the selection, or fewer than
        ``min_cells``, are left out. The coordinate ``n_cells`` holds the number of cells each
        sample contributed, ``attrs["dropped"]`` lists the samples left out by ``min_cells``,
        and ``attrs["cell_indices"]`` and ``attrs["cell_names"]`` hold the positions in ``adata``
        and the names of the cells used, after ``min_cells`` and ``max_cells_per_sample``;
        :meth:`get_sample_embedding` resamples these cells for its stability bootstrap.
        """
        self._check_if_trained(warn=False)
        if latent not in ("z", "u"):
            raise ValueError(f"latent must be 'z' or 'u'; got {latent!r}.")
        adata = self._validate_anndata(adata)
        # A divergence depends only on each sample's set of cells, so sorted unique indices
        # keep the latent rows and obs rows aligned for backed data and drop repeats.
        if indices is not None:
            indices = np.asarray(indices)
            indices = np.unique(np.flatnonzero(indices) if indices.dtype == bool else indices)
        z = self.get_latent_representation(
            adata,
            indices=indices,
            give_mean=True,
            give_z=(latent == "z"),
            batch_size=batch_size,
        )
        obs_all = self._get_obs_df(adata)
        obs = obs_all if indices is None else obs_all.iloc[indices]
        sample_ids = obs[self.sample_key].to_numpy()
        positions = np.arange(adata.n_obs) if indices is None else indices
        counts = pd.Series(sample_ids).value_counts()
        dropped = []
        if min_cells is not None:
            dropped = [s for s in self.sample_order if s in counts.index and counts[s] < min_cells]
            if dropped:
                warnings.warn(
                    f"Samples with fewer than min_cells={min_cells} cells are left out: {dropped}.",
                    UserWarning,
                    stacklevel=2,
                )
                keep = ~np.isin(sample_ids, dropped)
                z, sample_ids, positions = z[keep], sample_ids[keep], positions[keep]
        if max_cells_per_sample is not None:
            seed = random_state if random_state is not None else settings.seed
            rng = np.random.default_rng(seed)
            keep = np.ones(len(sample_ids), dtype=bool)
            for name in pd.unique(sample_ids):
                rows = np.flatnonzero(sample_ids == name)
                if len(rows) > max_cells_per_sample:
                    keep[rows] = False
                    keep[rng.choice(rows, size=max_cells_per_sample, replace=False)] = True
            z, sample_ids, positions = z[keep], sample_ids[keep], positions[keep]
        present = set(sample_ids.tolist())
        samples = [s for s in self.sample_order if s in present]
        n_cells = pd.Series(sample_ids).value_counts()
        values, samples = sample_divergence(
            z,
            sample_ids,
            samples=samples,
            density_estimator=density_estimator,
            dist_metric=dist_metric,
            n_draws=n_draws,
            num_components=num_components,
            k=k,
            random_state=random_state,
            gmm_model=gmm_model,
        )
        return xr.DataArray(
            values,
            dims=["sample_x", "sample_y"],
            coords={
                "sample_x": samples,
                "sample_y": samples,
                "n_cells": ("sample_x", n_cells.reindex(samples).to_numpy()),
            },
            name="sample_divergence",
            attrs={
                "density_estimator": density_estimator,
                "dist_metric": dist_metric,
                "latent": latent,
                "k": int(k),
                "n_draws": int(n_draws),
                "num_components": list(num_components),
                "gmm_model": gmm_model,
                "max_cells_per_sample": max_cells_per_sample,
                "dropped": dropped,
                "cell_indices": np.asarray(positions, dtype=np.int64),
                "cell_names": np.asarray(adata.obs_names[positions], dtype=str),
            },
        )

    def get_sample_embedding(
        self,
        divergence: xr.DataArray | None = None,
        n_components: int = 2,
        *,
        n_bootstrap: int | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        """Sample-level embedding: classical MDS of the GloScope divergence matrix.

        Parameters
        ----------
        divergence
            Output of :meth:`get_sample_divergence`. ``None`` computes it with ``kwargs``.
        n_components
            Number of MDS axes.
        n_bootstrap
            Number of cell-resampling bootstraps for
            :func:`~hdprovi.model.procrustes_mds_stability`. Each one resamples the cells
            the divergence was computed on (``attrs["cell_indices"]``, after ``indices``,
            ``min_cells`` and ``max_cells_per_sample``). A divergence without that record
            raises a ``ValueError``. ``None`` (default) skips the bootstrap.
        **kwargs
            Passed to :meth:`get_sample_divergence` when ``divergence`` is ``None``.

        Returns
        -------
        :class:`~pandas.DataFrame` indexed by sample, one column per MDS axis
        (``MDS1``, ``MDS2``, ...) and, when the divergence carries it, ``n_cells``. Samples with a
        NaN divergence are left out, with a warning. In ``.attrs``: ``eigenvalues`` (kept axes),
        ``eigenvalues_all``, ``variance_share`` (each kept axis over the sum of the positive
        eigenvalues, so it is the share of the whole configuration, not of the kept axes),
        ``negative_share`` (negative eigenvalues over the positive sum; the divergence is not a
        metric, so it can be above zero) and ``dropped``. With ``n_bootstrap``, also
        ``attrs["procrustes_stability"]`` and a ``displacement_sd`` column. ``displacement_sd``
        is in the unit-Frobenius-norm scale of :func:`scipy.spatial.procrustes`, not in the
        units of the ``MDS`` columns; compare it between samples of one embedding only.
        A ``ValueError`` is raised when no sample is left.
        """
        if divergence is None:
            divergence = self.get_sample_divergence(**kwargs)
        elif kwargs:
            raise ValueError("Pass either divergence or get_sample_divergence arguments, not both.")
        # A sample too small for the estimator has a NaN row and column; leave it out, by name.
        unusable = np.isnan(divergence.values).all(axis=1)
        names = divergence["sample_x"].values
        dropped = list(divergence.attrs.get("dropped", [])) + names[unusable].tolist()
        if unusable.any():
            warnings.warn(
                f"Samples with a NaN divergence are left out of the embedding: {names[unusable].tolist()}.",
                UserWarning,
                stacklevel=2,
            )
            divergence = divergence.isel(sample_x=~unusable, sample_y=~unusable)
        if divergence.sizes["sample_x"] == 0:
            raise ValueError(
                f"No sample is left for the embedding; left out: {dropped}. Lower min_cells, "
                "or lower k for density_estimator='knn', so that samples keep enough cells."
            )
        coords, eigval, eigval_all = classical_mds(divergence.values, n_components)
        positive = eigval_all[eigval_all > 0].sum()
        frame = pd.DataFrame(
            coords,
            index=pd.Index(divergence["sample_x"].values, name="sample"),
            columns=[f"MDS{i + 1}" for i in range(coords.shape[1])],
        )
        frame.attrs["eigenvalues"] = eigval
        frame.attrs["eigenvalues_all"] = eigval_all
        frame.attrs["variance_share"] = eigval / positive
        frame.attrs["negative_share"] = float(-eigval_all[eigval_all < 0].sum() / positive)
        frame.attrs["dropped"] = dropped
        if "n_cells" in divergence.coords:
            frame["n_cells"] = divergence["n_cells"].values
        if n_bootstrap is not None:
            adata_stab = self._validate_anndata(kwargs.get("adata"))
            cell_idx = divergence.attrs.get("cell_indices")
            cell_names = divergence.attrs.get("cell_names")
            if cell_idx is None or cell_names is None:
                raise ValueError(
                    "n_bootstrap needs the cells behind the divergence, recorded in its attrs "
                    "'cell_indices' and 'cell_names' by get_sample_divergence(). Recompute the divergence, "
                    "or call get_sample_embedding(n_bootstrap=..., **get_sample_divergence_arguments)."
                )
            cell_idx = np.asarray(cell_idx, dtype=np.int64)
            if cell_idx.size and (
                cell_idx.max() >= adata_stab.n_obs
                or not np.array_equal(np.asarray(adata_stab.obs_names[cell_idx], dtype=str), np.asarray(cell_names))
            ):
                raise ValueError(
                    "The divergence was computed on another AnnData than the model's. Call "
                    "get_sample_embedding(adata=..., n_bootstrap=..., **get_sample_divergence_arguments)."
                )
            latent_kind = divergence.attrs.get("latent", kwargs.get("latent", "z"))
            emb = self.get_latent_representation(
                adata_stab,
                indices=cell_idx,
                give_mean=True,
                give_z=(latent_kind == "z"),
                batch_size=kwargs.get("batch_size"),
            )
            sids = self._get_obs_df(adata_stab)[self.sample_key].to_numpy()[cell_idx]
            stab_div_kwargs = {
                "n_draws": int(divergence.attrs.get("n_draws", kwargs.get("n_draws", 10000))),
                "num_components": divergence.attrs.get(
                    "num_components", kwargs.get("num_components", list(range(1, 10)))
                ),
                "gmm_model": divergence.attrs.get("gmm_model", kwargs.get("gmm_model", "full")),
            }
            stab = _procrustes_mds_stability(
                emb,
                sids,
                samples=list(frame.index),
                base_coords=coords,
                n_boot=int(n_bootstrap),
                n_components=coords.shape[1],
                density_estimator=divergence.attrs.get("density_estimator", kwargs.get("density_estimator", "knn")),
                dist_metric=divergence.attrs.get("dist_metric", kwargs.get("dist_metric", "KL")),
                k=int(divergence.attrs.get("k", kwargs.get("k", 50))),
                random_state=int(kwargs.get("random_state") or 0),
                **stab_div_kwargs,
            )
            frame.attrs["procrustes_stability"] = stab
            frame["displacement_sd"] = stab["sample_displacement_sd"].reindex(frame.index).to_numpy()
        return frame

    def sample_group_test(
        self,
        group_key: str,
        *,
        divergence: xr.DataArray | None = None,
        adata: AnnData | MuData | None = None,
        donor_key: str | None = None,
        strata_key: str | None = None,
        batch_key: str | None = None,
        min_samples_per_group: int = 8,
        max_exact: int = 10000,
        n_permutations: int = 9999,
        pairwise: bool = True,
        random_state: int | None = 0,
        **divergence_kwargs,
    ) -> dict[str, Any]:
        """Donor-aware PERMANOVA + PERMDISP + confounder audit on sample divergences.

        ``**divergence_kwargs`` go to :meth:`get_sample_divergence` when ``divergence`` is
        ``None``; with a ``divergence`` they raise a ``ValueError``, so a misspelled design
        argument is never dropped silently. ``donor_key=None`` uses the ``donor_key`` registered
        in ``setup_anndata``.

        Parameters
        ----------
        group_key
            Sample-level column that holds the groups to test.
        divergence
            Output of :meth:`get_sample_divergence`. ``None`` computes it.
        adata
            AnnData or MuData to use. Defaults to the object the model was set up with.
        donor_key
            Donor column, for repeated samples. ``None`` uses the registered one.
        strata_key
            Column within whose levels labels are permuted.
        batch_key
            Column checked for full confounding with ``group_key``.
        min_samples_per_group
            Smallest group size (donors in a between-donor design).
        max_exact
            Enumerate all permutations when there are at most this many.
        n_permutations
            Random permutations drawn otherwise.
        pairwise
            With more than two groups, also test each pair, with Benjamini-Hochberg adjustment.
        random_state
            Seed of the permutations.
        """
        if divergence is not None and divergence_kwargs:
            raise ValueError(
                f"Unknown or unused arguments with divergence=: {sorted(divergence_kwargs)}. "
                "Check the spelling of design arguments, or drop divergence= to compute it with them."
            )
        donor_key = self._resolve_donor_key(donor_key)
        target = self._validate_anndata(adata)
        if divergence is None:
            divergence = self.get_sample_divergence(adata=target, **divergence_kwargs)
        obs = self._get_obs_df(target)
        return _sample_group_test(
            divergence,
            obs,
            sample_key=self.sample_key,
            group_key=group_key,
            donor_key=donor_key,
            strata_key=strata_key,
            batch_key=batch_key,
            min_samples_per_group=min_samples_per_group,
            max_exact=max_exact,
            n_permutations=n_permutations,
            pairwise=pairwise,
            random_state=random_state,
        )

    def decompose_sample_divergence(
        self,
        cell_type_key: str,
        adata: AnnData | MuData | None = None,
        *,
        indices: npt.ArrayLike | None = None,
        latent: Literal["z", "u"] = "z",
        method: Literal["knn", "gaussian"] = "knn",
        k: int = 20,
        min_cells_per_type: int = 5,
        batch_size: int | None = None,
        ridge: float = 1e-4,
    ) -> xr.Dataset:
        """Chain-rule decomposition of sample KL into cell-type composition vs within-type state shift.

        See :func:`hdprovi.decompose_sample_divergence` for the outputs. With
        ``method="gaussian"``, ``ridge`` is added to each within-type covariance. When the
        latent's within-type variances lie below it, as they often do in ``z``, the ridge sets
        the absolute size of ``cell_state`` (roughly tenfold smaller per tenfold larger
        ridge on one public cohort), while the ranking of sample pairs is stable. Compare
        ``cell_state`` and ``state_fraction`` only at one ridge, and do not read the size of
        ``cell_state`` against ``composition`` as a ratio of effects. ``method="knn"`` does
        not use the ridge.

        Parameters
        ----------
        cell_type_key
            Column of ``adata.obs`` with cell types.
        adata
            AnnData or MuData to use. Defaults to the object the model was set up with.
        indices
            Positions of the cells to use. Defaults to all cells.
        latent
            ``"z"`` includes the donor effect. ``"u"`` is the shared cell state.
        method
            ``"knn"`` or ``"gaussian"``; see above.
        k
            Number of nearest neighbours.
        min_cells_per_type
            Smallest number of cells per sample and type for ``method="gaussian"``. ``"knn"`` needs ``k + 1``.
        batch_size
            Cells per minibatch. It changes speed and memory only.
        ridge
            Added to each covariance diagonal with ``method="gaussian"``.
        """
        self._check_if_trained(warn=False)
        if latent not in ("z", "u"):
            raise ValueError(f"latent must be 'z' or 'u'; got {latent!r}.")
        target = self._validate_anndata(adata)
        obs_all = self._get_obs_df(target)
        if cell_type_key not in obs_all.columns:
            raise KeyError(f"cell_type_key={cell_type_key!r} is absent from obs.")
        obs_sub = obs_all if indices is None else obs_all.iloc[indices]
        if obs_sub[self.sample_key].isna().any():
            raise ValueError(f"sample_key={self.sample_key!r} contains missing values.")
        if obs_sub[cell_type_key].isna().any():
            raise ValueError(f"cell_type_key={cell_type_key!r} contains missing values.")
        emb = self.get_latent_representation(
            target, indices=indices, give_mean=True, give_z=(latent == "z"), batch_size=batch_size
        )
        sids = obs_sub[self.sample_key].astype(str).to_numpy()
        cts = obs_sub[cell_type_key].astype(str).to_numpy()
        present = [str(s) for s in self.sample_order if str(s) in set(sids.tolist())]
        return _decompose_sample_divergence(
            emb,
            sids,
            cts,
            samples=present,
            method=method,
            k=k,
            min_cells_per_type=min_cells_per_type,
            ridge=ridge,
        )

    def audit_sample_effects(
        self,
        adata: AnnData | MuData | None = None,
        *,
        indices: npt.ArrayLike | None = None,
        latent: Literal["z", "u"] = "z",
        k: int = 20,
        n_splits: int = 5,
        density_estimator: Literal["knn", "gmm"] = "knn",
        dist_metric: Literal["KL", "JS"] = "KL",
        random_state: int = 0,
        batch_size: int | None = None,
    ) -> dict[str, Any]:
        """Half-sample split null-floor audit comparing within-sample noise vs between-sample divergence.

        Parameters
        ----------
        adata
            AnnData or MuData to use. Defaults to the object the model was set up with.
        indices
            Positions of the cells to use. Defaults to all cells.
        latent
            ``"z"`` includes the donor effect. ``"u"`` is the shared cell state.
        k
            Number of nearest neighbours.
        n_splits
            Number of random half splits.
        density_estimator
            Density estimator, as in :meth:`~hdprovi.HDProVI.get_sample_divergence`.
        dist_metric
            ``"KL"`` (symmetric) or ``"JS"``.
        random_state
            Seed of the splits.
        batch_size
            Cells per minibatch. It changes speed and memory only.
        """
        self._check_if_trained(warn=False)
        if latent not in ("z", "u"):
            raise ValueError(f"latent must be 'z' or 'u'; got {latent!r}.")
        target = self._validate_anndata(adata)
        obs_all = self._get_obs_df(target)
        obs_sub = obs_all if indices is None else obs_all.iloc[indices]
        if obs_sub[self.sample_key].isna().any():
            raise ValueError(f"sample_key={self.sample_key!r} contains missing values.")
        emb = self.get_latent_representation(
            target, indices=indices, give_mean=True, give_z=(latent == "z"), batch_size=batch_size
        )
        sids = obs_sub[self.sample_key].astype(str).to_numpy()
        present = [str(s) for s in self.sample_order if str(s) in set(sids.tolist())]
        return _audit_sample_effects(
            emb,
            sids,
            samples=present,
            k=k,
            n_splits=n_splits,
            density_estimator=density_estimator,
            dist_metric=dist_metric,
            random_state=random_state,
        )
