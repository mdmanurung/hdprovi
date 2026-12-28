"""HDProVI — TotalVI with per-donor hierarchical latent space."""

from __future__ import annotations

import hashlib
import inspect
import logging
import math
import warnings
from collections.abc import Mapping, Sequence
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import torch
from scvi import REGISTRY_KEYS, settings
from scvi.data import AnnDataManager, fields
from scvi.utils import setup_anndata_dsp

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
from hdprovi._exceptions import (
    AmbientProfileError,
    CheckpointMigrationError,
    FeatureMismatchError,
    MaskConfigurationError,
)
from hdprovi._scvi_compat import (
    TOTALVI,
    _check_if_view,
    _load_saved_files,
    get_max_epochs_heuristic,
)
from hdprovi.module._hdprovae import HDProVAE
from hdprovi.preprocessing._ambient import AmbientProfile, _coerce_row_key
from hdprovi.preprocessing._digest import feature_digest

from ._arches import (
    load_query_data as _load_query_data,
)
from ._cohort import (
    _differential_expression,  # noqa: F401
)
from ._cohort import (
    differential_abundance as _differential_abundance,  # noqa: F401
)
from ._cohort_mixin import _CohortMixin
from ._counterfactual_mixin import _CounterfactualMixin
from ._devicedata import DataSplitter
from ._diagnostics_mixin import _DiagnosticsMixin
from ._io_mixin import _IOMixin
from ._migration import (
    _LEGACY_MODEL_NAMES,
    REF_U_FILENAME,
    _legacy_module_aliases,
    _removed_options_message,
    _unknown_init_options,
    read_v2_sidecars,
)
from ._migration import (
    convert_legacy_save as _convert_legacy_save,
)
from ._trainingplan import HDProVITrainingPlan, _BufferedSimpleLogger

if TYPE_CHECKING:
    from typing import Literal

    from anndata import AnnData
    from mudata import MuData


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


def _validate_binary_obs_array(obs: pd.DataFrame, col_name: str) -> np.ndarray:
    """Validate that ``obs[col_name]`` is non-null bool or binary ``{0, 1}`` and return a float32 copy."""
    if col_name not in obs.columns:
        raise KeyError(f"unstained_key={col_name!r} is absent from obs.")
    col = obs[col_name]
    if col.isna().any():
        raise ValueError(f"unstained_key={col_name!r} contains missing values.")
    if pd.api.types.is_bool_dtype(col.dtype):
        return col.to_numpy(dtype=np.float32, copy=True)
    if pd.api.types.is_numeric_dtype(col.dtype):
        arr = col.to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(arr)) or not np.all((arr == 0.0) | (arr == 1.0)):
            raise ValueError(f"unstained_key={col_name!r} must be boolean or binary {{0, 1}}.")
        return arr.astype(np.float32)
    raise TypeError(f"unstained_key={col_name!r} must be boolean or numeric {{0, 1}}; got {col.dtype}.")


class _OptionalBinaryObsField(fields.NumericalObsField):
    """scvi-tools obs field for binary ``{0, 1}``/bool masks without mutating the source obs column.

    Writes validated ``float32`` values into ``_scvi_<registry_key>`` and fills zeros on
    ``transfer_field`` when the original column is absent from target/query objects.
    """

    ORIGINAL_ATTR_KEY = "original_key"

    def __init__(self, registry_key: str, attr_key: str) -> None:
        self._original_attr_key = attr_key
        super().__init__(registry_key, f"_scvi_{registry_key}", required=True)

    def validate_field(self, adata: AnnData) -> None:
        fields.BaseAnnDataField.validate_field(self, adata)
        _validate_binary_obs_array(adata.obs, self._original_attr_key)

    def register_field(self, adata: AnnData) -> dict[str, Any]:
        self.validate_field(adata)
        arr = _validate_binary_obs_array(adata.obs, self._original_attr_key)
        adata.obs[self.attr_key] = arr
        return {self.ORIGINAL_ATTR_KEY: self._original_attr_key}

    def transfer_field(self, state_registry: dict[str, Any], adata_target: AnnData, **kwargs) -> dict[str, Any]:
        fields.BaseAnnDataField.transfer_field(self, state_registry, adata_target, **kwargs)
        orig = state_registry.get(self.ORIGINAL_ATTR_KEY, self._original_attr_key)
        if orig is not None and orig in adata_target.obs.columns:
            arr = _validate_binary_obs_array(adata_target.obs, orig)
        else:
            arr = np.zeros(adata_target.n_obs, dtype=np.float32)
        adata_target.obs[self.attr_key] = arr
        return {self.ORIGINAL_ATTR_KEY: orig}


_MuDataOptionalBinaryObsField = fields.MuDataWrapper(_OptionalBinaryObsField)


class HDProVI(_DiagnosticsMixin, _CounterfactualMixin, _CohortMixin, _IOMixin, TOTALVI):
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
    nonspecific_nonnegative
        When ``True``, constrains nonspecific loadings ``Lambda`` to be non-negative via softplus.
    nonspecific_isotype_reg
        One-sided upper-bound shrinkage strength pulling target nonspecific intercepts and loadings
        toward the isotype-control mean.
    nuisance_ortho_reg
        Orthogonality regularization weight on row-normalized nonspecific loadings when ``n_nuisance > 1``
        (``None`` resolves to ``1e-2`` for new models with ``n_nuisance > 1``, ``0.0`` otherwise and on
        legacy checkpoints).
    protein_dropout_rate
        Probability in ``[0, 1)`` of masking protein inputs to ``qu`` during training to improve
        RNA-only query alignment (default ``0.15``).
    measured_proteins_by_sample
        Optional mapping from sample ID to measured protein names for partial-panel or RNA-only cohorts.
    scale_global_priors_by_n_obs
        When ``True``, scales batch-indexed protein efficiency and nonspecific intercept priors by
        per-batch cell counts ``N_{b(c)}`` and shared loadings by total cell count.
    rna_dispersion_floor
        Optional positive lower offset added smoothly to RNA NB dispersion ``theta`` (``floor + exp(px_r)``)
        across training and inference to resist clonal-spike variance collapse.
    efficiency_prior_mode
        ``"independent"`` (default) uses independent LogNormal(0, 1) batch-efficiency priors;
        ``"hierarchical"`` places a hierarchical Gaussian partial-pooling prior directly on
        ``log_per_batch_efficiency`` across batches.
    fore_scale_min_margin
        Optional non-negative lower margin added to ``fore_scale`` (and enforced as a minimum
        foreground-to-background separation in ``ambient_isotype`` mode).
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
        adata: AnnData | MuData,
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
        ambient_profile: AmbientProfile | Mapping[Any, AmbientProfile] | None = None,
        isotype_names: Sequence[str] | None = None,
        ambient_burden_prior: tuple[float, float] | None = None,
        n_nuisance: int = 1,
        background_mixing_reg: float = 1e-3,
        nonspecific_nonnegative: bool = False,
        nonspecific_isotype_reg: float = 0.0,
        ambient_efficiency: Literal["observed", "scaled"] | None = None,
        protein_dropout_rate: float = 0.15,
        measured_proteins_by_sample: Mapping[Any, Sequence[str]] | None = None,
        scale_global_priors_by_n_obs: bool = False,
        rna_dispersion_floor: float | None = None,
        efficiency_prior_mode: Literal["independent", "hierarchical"] = "independent",
        fore_scale_min_margin: float = 0.0,
        nuisance_ortho_reg: float | None = None,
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
            rna_dispersion_floor=rna_dispersion_floor,
            efficiency_prior_mode=efficiency_prior_mode,
            fore_scale_min_margin=fore_scale_min_margin,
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
        if nuisance_ortho_reg is None:
            resolved_nuisance_ortho_reg = 0.0 if _LOADING_CHECKPOINT.get() else (1e-2 if int(n_nuisance) > 1 else 0.0)
        else:
            if (
                isinstance(nuisance_ortho_reg, bool)
                or not np.isfinite(nuisance_ortho_reg)
                or float(nuisance_ortho_reg) < 0.0
            ):
                raise ValueError("nuisance_ortho_reg must be None or finite and >= 0.")
            resolved_nuisance_ortho_reg = float(nuisance_ortho_reg)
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
            nuisance_ortho_reg=resolved_nuisance_ortho_reg,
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
                "nuisance_ortho_reg": resolved_nuisance_ortho_reg,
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

    @staticmethod
    def _validate_unstained_column(obs: pd.DataFrame, unstained_key: str) -> None:
        _validate_binary_obs_array(obs, unstained_key)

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
        unstained_key: str | None = None,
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
        unstained_key
            Optional boolean or binary ``{0, 1}`` column marking known unstained or Fc-blocked
            control cells whose native protein signal is clamped to ``0``.
        modalities
            Mapping containing at least ``{"rna_layer": <rna_mod>, "protein_layer": <prot_mod>}``,
            and optionally modality names for ``sample_key``, ``batch_key``, ``labels_key``, etc.
        """
        if mdata is None or not hasattr(mdata, "mod"):
            raise TypeError("setup_mudata requires a MuData object; use setup_anndata for AnnData.")
        _check_if_view(mdata, copy_if_view=False)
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
        if unstained_key is not None:
            is_transfer = kwargs.get("source_registry") is not None
            try:
                resolved_modalities.setdefault("unstained_key", _resolve_obs_mod("unstained_key", unstained_key))
            except KeyError:
                if not is_transfer:
                    raise
                resolved_modalities.setdefault("unstained_key", None)
        # Keep modalities dict clean for scvi's _create_modalities_attr_dict
        modalities = {k: v for k, v in resolved_modalities.items() if v is not None}
        if unstained_key is not None and kwargs.get("source_registry") is None:
            u_mod = modalities.get("unstained_key")
            u_obs = mdata.mod[u_mod].obs if u_mod is not None else mdata.obs
            cls._validate_unstained_column(u_obs, unstained_key)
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
            unstained_key=unstained_key,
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
        if unstained_key is not None:
            mudata_fields.append(
                _MuDataOptionalBinaryObsField(
                    "unstained_mask",
                    unstained_key,
                    mod_key=resolved_modalities.get("unstained_key"),
                )
            )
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
        unstained_key: str | None = None,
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
        unstained_key
            Optional boolean or binary ``{0, 1}`` column in ``adata.obs`` marking known unstained
            or Fc-blocked control cells whose native protein signal is clamped to ``0``.
        %(param_layer)s
        %(param_size_factor_key)s
        %(param_cat_cov_keys)s
        %(param_cont_cov_keys)s

        Returns
        -------
        %(returns)s
        """
        _check_if_view(adata, copy_if_view=False)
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
        if unstained_key is not None and kwargs.get("source_registry") is None:
            cls._validate_unstained_column(adata.obs, unstained_key)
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
        if unstained_key is not None:
            anndata_fields.append(_OptionalBinaryObsField("unstained_mask", unstained_key))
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
        for arg_name in ("sample_key", "batch_key", "labels_key", "panel_key", "size_factor_key", "unstained_key"):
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
        nuisance_ortho_reg=None,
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
            nuisance_ortho_reg=nuisance_ortho_reg,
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

    # ------------------------------------------------------------------
    # Latent representation
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Counterfactual representations (internal)
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Public counterfactual API
    # ------------------------------------------------------------------
