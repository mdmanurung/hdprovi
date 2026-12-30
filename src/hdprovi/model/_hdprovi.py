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
    take_matrix_rows,
    validate_anndata_counts,
    validate_count_matrix,
    validate_sample_metadata,
    validate_u_prior,
)
from hdprovi._exceptions import (
    AmbientProfileError,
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
from hdprovi.preprocessing._rna_ambient import RnaAmbientProfile

from ._arches import (
    load_query_data as _load_query_data,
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
    LOCKED_INTERNAL_INIT_DEFAULTS,
    REF_U_FILENAME,
    extract_locked_init_params,
    read_rna_ambient_sidecar,
    read_v2_sidecars,
    strip_removed_v2_init_params,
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
_LOADING_RNA_AMBIENT: ContextVar[RnaAmbientProfile | None] = ContextVar("hdprovi_loading_rna_ambient", default=None)
_LOADING_MISSING_V3_DEFAULTS: ContextVar[frozenset[str]] = ContextVar(
    "hdprovi_loading_missing_v3_defaults", default=frozenset()
)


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

    * A sample-conditioned u-encoder (:class:`~._components.EncoderXU_TotalVI`)
      produces the base cell state ``u``.
    * A donor-specific residual ``eps`` is computed via
      :class:`~._components.EncoderUZ` (attention over a per-donor embedding
      table), giving ``z = z_base + eps``.
    * The decoder is **unchanged**; ``z`` drops in with the same shape as
      TotalVI's ``z``.

    Parameters
    ----------
    adata
        AnnData or MuData registered via :meth:`~HDProVI.setup_anndata` or :meth:`~HDProVI.setup_mudata`.
    sample_key
        Key in ``adata.obs`` identifying the donor/sample for each cell.
    n_latent
        Dimensionality of ``z``, the decoder input. Default ``30`` (released MrVI).
    n_latent_sample
        Dimension of the per-donor embedding in :class:`~._components.EncoderUZ`.
    n_latent_u
        Dimensionality of ``u``. Default ``10`` (released MrVI): ``u`` is projected to
        ``n_latent`` by a linear layer inside :class:`~._components.EncoderUZ`. ``None``
        makes ``u`` and ``z`` isomorphic (``n_latent_u = n_latent``, no projection).
    protein_noise_model
        Protein likelihood: ``"ambient_isotype"`` (default, requires ``ambient_profile`` and
        ``isotype_names``), ``"ambient"`` (requires ``ambient_profile``), or ``"totalvi"``
        (stock totalVI mixture without empty droplets or isotype controls).
    ambient_profile
        An :class:`~hdprovi.AmbientProfile` from
        :func:`~hdprovi.preprocessing.estimate_adt_ambient`, or a mapping of one profile per
        registered batch. Required by ``"ambient_isotype"`` and ``"ambient"``.
    isotype_names
        Names of the isotype-control features on the protein axis. Required by
        ``protein_noise_model="ambient_isotype"``.
    n_nuisance
        Dimension of the per-cell nonspecific-binding latent in
        ``protein_noise_model="ambient_isotype"``.
    measured_proteins_by_sample
        Optional mapping from sample ID to measured protein names for partial-panel or RNA-only cohorts.
    rna_dispersion_floor
        Optional positive lower offset added smoothly to RNA NB dispersion ``theta`` (``floor + exp(px_r)``)
        across training and inference to resist clonal-spike variance collapse.
    rna_ambient_profile
        Optional :class:`~hdprovi.RnaAmbientProfile` from
        :func:`~hdprovi.preprocessing.estimate_rna_ambient` or
        :func:`~hdprovi.preprocessing.estimate_rna_ambient_per_sample`. When supplied, activates
        the opt-in RT-coupled ambient RNA mixture model (automatically projecting a
        whole-transcriptome profile onto the registered model genes). ``None`` (default) leaves
        the RNA likelihood as plain Negative Binomial.
    **model_kwargs
        Additional keyword arguments forwarded to :class:`~hdprovi.HDProVAE`
        (and transitively to :class:`~scvi.module._totalvae.TOTALVAE`), such as
        ``gene_dispersion``, ``protein_dispersion``, or ``override_missing_proteins``.

    Notes
    -----
    ``latent_distribution`` is **forced** to ``"normal"``. Under ``"ln"``,
    the additive u->z hierarchy is mathematically invalid.

    Settled architectural and regularization hyperparameters are locked internally
    (MoG ``u`` prior with ``K=20``, MrVI encoder/layer-norm defaults, hierarchical
    cross-batch efficiency prior, ``1/N`` global prior scaling, ``fore_scale_min_margin=0.3``,
    ``background_mixing_reg=1e-3``, ``protein_dropout_rate=0.15``, ``ambient_burden_prior=(0, 2)``,
    ``rna_ambient_prior_sd=0.5``). Saved v2.x/v3.0 checkpoints continue to load with their
    recorded settings.

    Three separate categorical axes are kept distinct:
    * ``sample_key`` -> :class:`~._components.EncoderUZ` embedding table.
    * ``batch_key``  -> decoder ``cat_list``.
    * ``panel_key``  -> protein background prior.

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
        protein_noise_model: Literal["ambient_isotype", "totalvi", "ambient"] = "ambient_isotype",
        ambient_profile: AmbientProfile | Mapping[Any, AmbientProfile] | None = None,
        isotype_names: Sequence[str] | None = None,
        n_nuisance: int = 1,
        measured_proteins_by_sample: Mapping[Any, Sequence[str]] | None = None,
        rna_dispersion_floor: float | None = None,
        rna_ambient_profile: RnaAmbientProfile | None = None,
        **model_kwargs,
    ) -> None:
        loading = _LOADING_CHECKPOINT.get()
        locked = extract_locked_init_params(model_kwargs, loading_checkpoint=loading)
        u_prior = locked["u_prior"]
        u_prior_mixture_k = locked["u_prior_mixture_k"]
        qz_kwargs = locked["qz_kwargs"]
        qu_kwargs = locked["qu_kwargs"]
        use_batch_norm = locked["use_batch_norm"]
        use_layer_norm = locked["use_layer_norm"]
        ambient_burden_prior = locked["ambient_burden_prior"]
        background_mixing_reg = locked["background_mixing_reg"]
        nonspecific_nonnegative = locked["nonspecific_nonnegative"]
        nonspecific_isotype_reg = locked["nonspecific_isotype_reg"]
        protein_dropout_rate = locked["protein_dropout_rate"]
        scale_global_priors_by_n_obs = locked["scale_global_priors_by_n_obs"]
        efficiency_prior_mode = locked["efficiency_prior_mode"]
        fore_scale_min_margin = locked["fore_scale_min_margin"]
        nuisance_ortho_reg = locked["nuisance_ortho_reg"]
        rna_ambient_prior_sd = locked["rna_ambient_prior_sd"]

        resolved_u_prior = validate_u_prior(u_prior)
        strip_removed_v2_init_params(
            model_kwargs,
            loading_checkpoint=loading,
            u_prior=resolved_u_prior,
        )
        if loading:
            missing_v3 = _LOADING_MISSING_V3_DEFAULTS.get()
            if "scale_global_priors_by_n_obs" in missing_v3:
                scale_global_priors_by_n_obs = False
            if "efficiency_prior_mode" in missing_v3:
                efficiency_prior_mode = "independent"
            if "fore_scale_min_margin" in missing_v3:
                fore_scale_min_margin = 0.0
        if loading and protein_noise_model == "ambient_isotype" and ambient_profile is None:
            protein_noise_model = "totalvi"
        qz_kwargs = {**DEFAULT_QZ_KWARGS, **(qz_kwargs or {})}
        if not loading:
            qu_kwargs = {**DEFAULT_QU_KWARGS, **(qu_kwargs or {})}
        else:
            qu_kwargs = {**DEFAULT_QU_KWARGS, **(qu_kwargs or {})} if qu_kwargs is None else dict(qu_kwargs)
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
        loaded_rna_ambient = _LOADING_RNA_AMBIENT.get()
        if loaded_rna_ambient is not None and rna_ambient_profile is None:
            rna_ambient_profile = loaded_rna_ambient
        if not resolved_sample_mask.all() and not _LOADING_CHECKPOINT.get():
            qu_kwargs = {**(qu_kwargs or {})}
            qu_kwargs.setdefault("use_protein_mask_channels", True)
        resolved_u_prior_mixture_k = int(u_prior_mixture_k)
        if model_kwargs.get("latent_distribution", "normal") != "normal":
            raise ValueError(
                "HDProVI requires latent_distribution='normal'. "
                "Under 'ln' (softmax normalisation), the additive u->z "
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

        super().__init__(
            adata,
            n_latent=n_latent,
            n_latent_u=n_latent_u,
            u_prior=resolved_u_prior,
            u_prior_mixture_k=resolved_u_prior_mixture_k,
            qz_kwargs=qz_kwargs,
            qu_kwargs=qu_kwargs,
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
        self._empty_sample_positions = counts[counts == 0].index.tolist()
        n_obs_per_sample = torch.tensor(counts.values, dtype=torch.float32)
        batch_codes = np.asarray(self.adata_manager.get_from_registry(REGISTRY_KEYS.BATCH_KEY)).reshape(-1).astype(int)
        n_batch = max(int(self.module.n_batch), 1)
        batch_counts = pd.Series(batch_codes).value_counts().reindex(range(n_batch), fill_value=0).sort_index()
        n_obs_per_batch = torch.tensor(batch_counts.values, dtype=torch.float32)

        pbm = self.module.protein_batch_mask
        if resolved_sample_mask.all() and pbm is None:
            n_obs_per_batch_protein = None
        else:
            n_proteins = resolved_sample_mask.shape[1]
            n_obs_bp = np.zeros((n_batch, n_proteins), dtype=np.float32)
            panel_mat: np.ndarray | None = None
            if pbm is None:
                bs_counts = np.bincount(batch_codes * n_sample + sample_codes, minlength=n_batch * n_sample).reshape(
                    n_batch, n_sample
                )
                n_obs_bp = (bs_counts @ resolved_sample_mask.astype(np.float64)).astype(np.float32)
            else:
                panel_codes = (
                    np.asarray(self.adata_manager.get_from_registry(self.module.panel_key)).reshape(-1).astype(int)
                )
                n_panels = max(max(int(k) for k in pbm) + 1, int(getattr(self.module, "n_panel", 0)), 1)
                panel_mat = np.ones((n_panels, n_proteins), dtype=bool)
                for k, vals in pbm.items():
                    panel_mat[int(k)] = np.asarray(vals, dtype=bool).reshape(-1)
                for b in range(n_batch):
                    b_mask = batch_codes == b
                    if not b_mask.any():
                        continue
                    pairs, pair_counts = np.unique(
                        sample_codes[b_mask] * n_panels + panel_codes[b_mask], return_counts=True
                    )
                    s_u, p_u = divmod(pairs, n_panels)
                    pair_mask = resolved_sample_mask[s_u] & panel_mat[p_u]
                    n_obs_bp[b] = (pair_counts.astype(np.float64) @ pair_mask.astype(np.float64)).astype(np.float32)
            if loading:
                # When loading a checkpoint on a subset missing some batches, do not collapse absent batches.
                for b in range(n_batch):
                    if batch_counts.iloc[b] == 0:
                        if panel_mat is not None and self.module.panel_key == REGISTRY_KEYS.BATCH_KEY:
                            n_obs_bp[b] = panel_mat[b].astype(np.float32)
                        else:
                            n_obs_bp[b] = resolved_sample_mask.any(axis=0).astype(np.float32)
            n_obs_per_batch_protein = torch.tensor(n_obs_bp, dtype=torch.float32)

        self.module._setup_hierarchy(
            n_sample=n_sample,
            n_latent_sample=n_latent_sample,
            n_obs_per_sample=n_obs_per_sample,
            n_obs_per_batch=n_obs_per_batch,
            n_obs_per_batch_protein=n_obs_per_batch_protein,
        )

        if nuisance_ortho_reg is None:
            if loading and "nuisance_ortho_reg" in _LOADING_MISSING_V3_DEFAULTS.get():
                resolved_nuisance_ortho_reg = 0.0
            else:
                resolved_nuisance_ortho_reg = 1e-2 if int(n_nuisance) > 1 else 0.0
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
            ambient_profile=ambient_profile,
            isotype_names=isotype_names,
            ambient_burden_prior=ambient_burden_prior,
            n_nuisance=n_nuisance,
            background_mixing_reg=background_mixing_reg,
            nonspecific_nonnegative=nonspecific_nonnegative,
            nonspecific_isotype_reg=nonspecific_isotype_reg,
            nuisance_ortho_reg=resolved_nuisance_ortho_reg,
            sample_key=sample_key,
            sample_protein_mask=resolved_sample_mask,
        )
        self._configure_rna_ambient(
            rna_ambient_profile=rna_ambient_profile,
            rna_ambient_prior_sd=rna_ambient_prior_sd,
            sample_key=sample_key,
        )
        registered_sample_key = self.adata_manager.registry.get("setup_args", {}).get("sample_key")
        if registered_sample_key is not None and registered_sample_key != sample_key:
            raise ValueError(
                f"sample_key={sample_key!r} differs from the sample_key registered in "
                f"setup_anndata ({registered_sample_key!r}). Training uses the registered "
                "column, while DA and aggregated posteriors would group by the argument."
            )

        self._sample_key = sample_key
        self.sample_key = sample_key
        self.resolved_u_prior = resolved_u_prior
        self.n_train_cells_per_sample_ = None
        self._ref_u_posterior_loc = None
        self.training_cells_sha256_ = None
        self.sample_order = self.adata_manager.get_state_registry(REGISTRY_KEYS.SAMPLE_KEY).categorical_mapping
        self.sample_modal_batch_ = self._modal_batch_by_sample()
        self.sample_modal_batch_share_ = self._modal_batch_share_by_sample()
        self.n_obs_per_batch_ = n_obs_per_batch.tolist()
        scale = None
        if getattr(self.module, "ambient_indexing", "batch") == "sample":
            scale = self.module.sample_ambient_log_scale.tolist()
            if not self._profile_is_sample_indexed(self._ambient_profile.index_key, sample_key):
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
        self.update_sample_info(self.adata)

        self.init_params_ = self._get_init_params(locals())
        self.init_params_["non_kwargs"].update(
            {
                "rna_ambient_profile": None,
                "measured_proteins_by_sample": (
                    None
                    if measured_proteins_by_sample is None
                    else {str(k): [str(p) for p in v] for k, v in measured_proteins_by_sample.items()}
                ),
            }
        )
        # Persist resolved locked params that differ from defaults (or partial-panel mask channels)
        # so re-saving migrated checkpoints and partial-panel models round-trips with exact fidelity.
        resolved_locked_to_save: dict[str, Any] = {
            "u_prior": resolved_u_prior,
            "u_prior_mixture_k": resolved_u_prior_mixture_k,
            "use_batch_norm": use_batch_norm,
            "use_layer_norm": use_layer_norm,
            "ambient_burden_prior": (
                (self.module.ambient_burden_prior_loc, self.module.ambient_burden_prior_scale)
                if hasattr(self.module, "ambient_burden_prior_scale")
                else ambient_burden_prior
            ),
            "background_mixing_reg": background_mixing_reg,
            "nonspecific_nonnegative": nonspecific_nonnegative,
            "nonspecific_isotype_reg": nonspecific_isotype_reg,
            "protein_dropout_rate": protein_dropout_rate,
            "scale_global_priors_by_n_obs": scale_global_priors_by_n_obs,
            "efficiency_prior_mode": efficiency_prior_mode,
            "fore_scale_min_margin": fore_scale_min_margin,
            "nuisance_ortho_reg": resolved_nuisance_ortho_reg,
            "rna_ambient_prior_sd": float(rna_ambient_prior_sd),
        }
        saved_mk = dict(self.init_params_.get("kwargs", {}).get("model_kwargs", {}))
        if qu_kwargs != DEFAULT_QU_KWARGS:
            saved_mk["qu_kwargs"] = dict(qu_kwargs)
        if qz_kwargs != DEFAULT_QZ_KWARGS:
            saved_mk["qz_kwargs"] = dict(qz_kwargs)
        for lk, lv in resolved_locked_to_save.items():
            default_lv = LOCKED_INTERNAL_INIT_DEFAULTS[lk]
            if lk == "ambient_burden_prior" and lv == (0.0, 2.0):
                continue
            if lk == "nuisance_ortho_reg" and lv == (1e-2 if int(n_nuisance) > 1 else 0.0):
                continue
            if lv != default_lv:
                saved_mk[lk] = lv
        self.init_params_.setdefault("kwargs", {})["model_kwargs"] = saved_mk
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
        """Render the resolved scientific semantics."""
        self._model_summary_string = (
            "HDProVI Model\n"
            f"  n_latent: {self.module.n_latent}, "
            f"n_latent_u: {self.module.n_latent_u}, "
            f"n_latent_sample: {self.module._n_latent_sample}\n"
            f"  n_sample: {self.summary_stats.n_sample}, "
            f"protein_noise_model: {self.module.protein_noise_model}\n"
            f"  u_prior: {self.resolved_u_prior}, "
            f"u_prior_mixture_k: {self.module.resolved_u_prior_mixture_k}"
        )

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
        rna_ambient_profile: RnaAmbientProfile | None = None,
        measured_proteins_by_sample: Mapping[Any, Sequence[str]] | None = None,
        unfrozen: bool = False,
        accelerator: str = "auto",
        device: str | int = "auto",
    ) -> HDProVI:
        """Map a query ``AnnData`` or ``MuData`` (CITE-seq or RNA-only) onto a reference ``HDProVI``.

        By default performs surgical reference mapping (freezing the encoder, decoder,
        reference-sample embeddings, and nuisance weights so only new query sample
        embeddings adapt). Set ``unfrozen=True`` to fine-tune all weights under large
        domain shifts. See :func:`hdprovi.model._arches.load_query_data` for how batches,
        covariates, measured proteins and a partial-panel ``ambient_profile`` are handled.

        Parameters
        ----------
        adata
            The query cells, aligned with :meth:`prepare_query_anndata` or :meth:`prepare_query_mudata`.
        reference_model
            The trained reference: a model or the folder it was saved in.
        ambient_profile
            Ambient profile of the query samples. It may cover only the measured proteins.
        rna_ambient_profile
            Optional :class:`~hdprovi.RnaAmbientProfile` for the query samples when the reference
            has RNA ambient modeling enabled; projected to reference genes and combined with the
            reference RNA ambient profile.
        measured_proteins_by_sample
            Measured proteins of each query sample. ``None`` infers them from nonzero counts.
        unfrozen
            When ``True``, fine-tune every weight instead of freezing reference components.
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
            rna_ambient_profile=rna_ambient_profile,
            measured_proteins_by_sample=measured_proteins_by_sample,
            unfrozen=unfrozen,
            accelerator=accelerator,
            device=device,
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
        **kwargs,
    ):
        """Load a saved HDProVI checkpoint (v2.x default checkpoints load seamlessly).

        Parameters
        ----------
        dir_path
            Folder of the saved model.
        **kwargs
            Passed to :meth:`scvi.model.base.BaseModelClass.load`, for example ``adata`` and
            ``accelerator``.

        Returns
        -------
        :class:`~hdprovi.HDProVI`
            The loaded model.
        """
        bound_call = inspect.signature(TOTALVI.load).bind_partial(dir_path, *args, **kwargs)
        bound = bound_call.arguments
        query = bound.get("adata")
        prefix = bound.get("prefix")
        v2_meta, v2_ambient, v2_mask = read_v2_sidecars(dir_path, prefix=prefix)
        rna_ambient_sidecar = read_rna_ambient_sidecar(dir_path, prefix=prefix)
        attr_dict, trained_names, _, _ = _load_saved_files(
            dir_path,
            False,
            prefix=prefix,
            map_location="cpu",
            backup_url=bound.get("backup_url"),
        )
        is_pre_v3_ckpt = v2_meta is None or not str(v2_meta.get("checkpoint_version", "")).startswith("3.")
        saved_init = attr_dict.get("init_params_", {}) if isinstance(attr_dict, dict) else {}
        saved_init_keys = (
            set(saved_init.get("non_kwargs", {}))
            | set(saved_init.get("kwargs", {}))
            | set((saved_init.get("kwargs") or {}).get("model_kwargs", {}))
        )
        missing_v3_defaults = (
            frozenset(
                k
                for k in (
                    "scale_global_priors_by_n_obs",
                    "efficiency_prior_mode",
                    "fore_scale_min_margin",
                    "nuisance_ortho_reg",
                )
                if k not in saved_init_keys
            )
            if is_pre_v3_ckpt
            else frozenset()
        )
        if query is not None:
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
                            "MuData protein modality var_names or order do not match the saved checkpoint "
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
                            "Protein feature names or order do not match the saved checkpoint "
                            f"(expected digest {expected_digest[:12]}...)."
                        )

        token = _LOADING_CHECKPOINT.set(True)
        mask_token = _LOADING_V2_MASK.set(v2_mask)
        amb_token = _LOADING_V2_AMBIENT.set(v2_ambient)
        rna_amb_token = _LOADING_RNA_AMBIENT.set(rna_ambient_sidecar)
        v3_token = _LOADING_MISSING_V3_DEFAULTS.set(missing_v3_defaults)
        try:
            model = super().load(*bound_call.args, **bound_call.kwargs)
        finally:
            _LOADING_MISSING_V3_DEFAULTS.reset(v3_token)
            _LOADING_RNA_AMBIENT.reset(rna_amb_token)
            _LOADING_V2_AMBIENT.reset(amb_token)
            _LOADING_V2_MASK.reset(mask_token)
            _LOADING_CHECKPOINT.reset(token)
        model._check_feature_names(model.adata)
        if v2_ambient is not None:
            model._ambient_profile = v2_ambient
        if rna_ambient_sidecar is not None:
            model._rna_ambient_profile = rna_ambient_sidecar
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
        saved_n_obs_batch = getattr(model, "n_obs_per_batch_", None)
        if saved_n_obs_batch is not None:
            saved_nb = torch.as_tensor(saved_n_obs_batch, dtype=torch.float32, device=model.device)
            if saved_nb.ndim == 1 and int(saved_nb.shape[0]) == max(int(model.module.n_batch), 1):
                model.module.register_buffer("n_obs_per_batch", saved_nb, persistent=False)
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
        batch_size: int = 256,
        early_stopping: bool = True,
        n_steps_kl_warmup: int | None = None,
        n_epochs_kl_warmup: int | None = None,
        device_cache: bool = True,
        **kwargs,
    ) -> None:
        """Train HDProVI with the benchmarked schedule and CUDA device caching.

        Adam ``eps=1e-8`` and ``weight_decay=1e-8`` follow released MrVI, with
        ``lr=2e-3``, no learning-rate plateau schedule, and early stopping gated
        behind KL warm-up completion. Additional scvi-tools / Lightning trainer
        options (such as ``shuffle_set_split``, ``check_val_every_n_epoch``,
        ``external_indexing``, ``plan_kwargs``, ``datasplitter_kwargs``, or
        ``adversarial_classifier``) remain accepted via ``**kwargs``.

        ``max_epochs=None`` trains 150 epochs with a KL warm-up of 100 epochs, the schedule
        the package was benchmarked with (5,000 to 122,192 cells). With another
        ``max_epochs`` the warm-up takes two thirds of it, at most 100 epochs. Pass
        ``n_epochs_kl_warmup`` or ``n_steps_kl_warmup`` to set it yourself. Query models
        keep the scvi-tools schedule (epochs from the number of cells, warm-up over
        ``0.75 * n_obs`` steps).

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
        batch_size
            Cells per minibatch.
        early_stopping
            Stop when ``elbo_validation`` no longer improves (gated until KL warm-up ends).
        n_steps_kl_warmup
            KL warm-up length in minibatches. Used when ``n_epochs_kl_warmup`` is ``None``.
        n_epochs_kl_warmup
            KL warm-up length in epochs. It wins over ``n_steps_kl_warmup``.
        device_cache
            When ``True`` (default), cache the registered dataset tensors on the CUDA device
            during training when free VRAM permits. Set ``False`` on shared or memory-constrained
            GPUs to stream minibatches from host memory instead.
        **kwargs
            Additional keyword arguments forwarded to :meth:`scvi.model.TOTALVI.train`
            and the Lightning trainer.
        """
        locked_train = [k for k in ("early_stopping_after_kl_warmup", "reduce_lr_on_plateau") if k in kwargs]
        if locked_train:
            raise TypeError(
                f"HDProVI.train() got locked keyword argument(s) {locked_train}. "
                "Early stopping is always gated behind KL warm-up and plateau LR reduction is disabled."
            )
        shuffle_set_split = kwargs.pop("shuffle_set_split", True)
        check_val_every_n_epoch = kwargs.pop("check_val_every_n_epoch", None)
        adversarial_classifier = kwargs.pop("adversarial_classifier", None)
        datasplitter_kwargs = kwargs.pop("datasplitter_kwargs", None)
        plan_kwargs = kwargs.pop("plan_kwargs", None)
        external_indexing = kwargs.pop("external_indexing", None)
        early_stopping_after_kl_warmup = True
        reduce_lr_on_plateau = False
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

        # Distribution argument checks only raise, never change a value, and on a GPU each
        # one waits for the device. Skip them while fitting and restore the setting after.
        validate_args = torch.distributions.Distribution._validate_args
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
        is_query = getattr(self, "_is_query_model", False)
        u_encoder = self._u_encoder_state()
        previous_u, previous_cells = self._ref_u_posterior_loc, self.training_cells_sha256_
        was_training = self.module.training
        self._ref_u_posterior_loc = None
        self.training_cells_sha256_ = None if is_query else self._training_cells_digest()

        def u_encoder_unchanged() -> bool:
            return all(torch.equal(value, u_encoder[name]) for name, value in self._u_encoder_state().items())

        try:
            torch.distributions.Distribution.set_default_validate_args(False)
            self.module.train()
            resolved_datasplitter_kwargs = dict(datasplitter_kwargs or {})
            if issubclass(self._data_splitter_cls, DataSplitter):
                resolved_datasplitter_kwargs["device_cache"] = bool(device_cache)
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
                external_indexing=external_indexing,
                **kwargs,
            )
        except BaseException:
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
        sample_sizes = np.zeros(n_samples, dtype=int)
        for s_idx in range(n_samples):
            rows = sample_codes == s_idx
            sample_sizes[s_idx] = int(rows.sum())
            if rows.any():
                mask[s_idx] = prot_arr[rows].sum(axis=0) > 0
        if not mask.all():
            n_rna_only = int((~mask.any(axis=1)).sum())
            partial_flags = mask.any(axis=1) & ~mask.all(axis=1)
            n_partial = int(partial_flags.sum())
            logger.info(
                "Auto-inferred sample_protein_mask: %d RNA-only sample(s) and %d partial-panel sample(s) "
                "across %d registered samples. Pass override_missing_proteins=True to disable auto-inference.",
                n_rna_only,
                n_partial,
                n_samples,
            )
            tiny_partial = [
                f"{sample_order[i]} (n={sample_sizes[i]})"
                for i in range(n_samples)
                if partial_flags[i] and 0 < sample_sizes[i] < 20
            ]
            if tiny_partial:
                preview = ", ".join(tiny_partial[:5])
                suffix = f", ... (+{len(tiny_partial) - 5} more)" if len(tiny_partial) > 5 else ""
                warnings.warn(
                    f"{len(tiny_partial)} small sample(s) (<20 cells: {preview}{suffix}) had zero total counts on "
                    "some proteins and were auto-inferred as partial-panel (masked as NaN in native_posterior). "
                    "If all samples share the same full antibody panel (e.g., demultiplexing spillover captures), "
                    "pass override_missing_proteins=True or filter tiny captures before fitting.",
                    UserWarning,
                    stacklevel=3,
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
        ambient_profile,
        isotype_names,
        ambient_burden_prior,
        n_nuisance,
        background_mixing_reg=1e-3,
        nonspecific_nonnegative=False,
        nonspecific_isotype_reg=0.0,
        nuisance_ortho_reg=None,
        *,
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
            parts = [by_name[b].align_to_features(names) for b in batches]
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
                    try:
                        _, info = validate_sample_metadata(
                            obs_df,
                            sample_key=sample_key,
                            covariate_keys=[profile.index_key],
                        )
                    except ValueError as exc:
                        raise ValueError(
                            f"{exc} For multiplexed cohorts where biological donors span multiple "
                            f"{profile.index_key!r} values, register per-capture IDs (e.g., "
                            f"obs['sample_batch'] = donor + '__' + {profile.index_key}) as sample_key "
                            f"and pass donor_key={sample_key!r} to sample_group_test() and "
                            "differential_abundance_test()."
                        ) from exc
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
            ambient_profile=None if profile is None else profile.profile,
            isotype_mask=isotype_mask,
            ambient_burden_prior=tuple(burden_prior),
            n_nuisance=n_nuisance,
            background_mixing_reg=background_mixing_reg,
            nonspecific_nonnegative=nonspecific_nonnegative,
            nonspecific_isotype_reg=nonspecific_isotype_reg,
            nuisance_ortho_reg=nuisance_ortho_reg,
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
                code
                for code, measured in panels.items()
                if not np.asarray(measured, dtype=bool).reshape(-1)[isotype_mask].any()
            )
            if blind:
                warnings.warn(
                    f"Panels {blind} (panel codes) measure no isotype control, so their nonspecific "
                    "binding h is inferred from target counts alone. Treat their native protein with care.",
                    UserWarning,
                    stacklevel=3,
                )

    def _configure_rna_ambient(
        self,
        rna_ambient_profile: RnaAmbientProfile | None,
        rna_ambient_prior_sd: float,
        *,
        sample_key: str | None = None,
    ) -> None:
        """Align and attach an optional whole-transcriptome-anchored RNA ambient profile."""
        if rna_ambient_profile is None:
            self._rna_ambient_profile = None
            return
        if not isinstance(rna_ambient_profile, RnaAmbientProfile):
            raise TypeError(
                f"rna_ambient_profile must be an RnaAmbientProfile or None; got {type(rna_ambient_profile)}."
            )
        if (
            isinstance(rna_ambient_prior_sd, bool)
            or not np.isfinite(rna_ambient_prior_sd)
            or float(rna_ambient_prior_sd) <= 0.0
        ):
            raise ValueError(f"rna_ambient_prior_sd must be finite and > 0; got {rna_ambient_prior_sd!r}.")

        rna_adata = self.adata
        if hasattr(rna_adata, "mod"):
            rna_mod = self.adata_manager.registry["setup_args"]["modalities"]["rna_layer"]
            rna_adata = rna_adata.mod[rna_mod]
        gene_names = [str(g) for g in rna_adata.var_names]
        gene_ids: list[str] | None = None
        if rna_ambient_profile.gene_ids is not None and "gene_ids" in rna_adata.var.columns:
            cand_ids = [str(g) for g in rna_adata.var["gene_ids"]]
            if len(set(cand_ids)) == len(cand_ids):
                gene_ids = cand_ids

        aligned_profile = rna_ambient_profile.project_to_genes(gene_names, gene_ids=gene_ids)

        totals = _row_totals(self.adata_manager.get_from_registry(REGISTRY_KEYS.X_KEY))
        global_log_lib = float(np.log(max(float(np.median(totals)), 1.0))) if totals.size else 0.0
        batch_codes = np.asarray(self.adata_manager.get_from_registry(REGISTRY_KEYS.BATCH_KEY), dtype=int).ravel()
        sample_codes = np.asarray(self.adata_manager.get_from_registry(REGISTRY_KEYS.SAMPLE_KEY), dtype=int).ravel()
        batch_keys = [
            _coerce_row_key(b)
            for b in self.adata_manager.get_state_registry(REGISTRY_KEYS.BATCH_KEY).categorical_mapping
        ]
        sample_keys = [
            _coerce_row_key(s)
            for s in self.adata_manager.get_state_registry(REGISTRY_KEYS.SAMPLE_KEY).categorical_mapping
        ]
        registered_batch_key = self.adata_manager.registry.get("setup_args", {}).get("batch_key")

        if aligned_profile.is_pooled:
            rates = aligned_profile.profile[None, :]
            log_total = aligned_profile.log_ambient_total
            log_lib_med = np.array([global_log_lib], dtype=np.float64)
            by_sample = False
        elif self._profile_is_sample_indexed(aligned_profile.index_key, sample_key):
            rates, log_total = aligned_profile.align_to_groups(sample_keys)
            log_lib_med = np.array(
                [
                    float(np.log(max(float(np.median(totals[sample_codes == s_i])), 1.0)))
                    if np.any(sample_codes == s_i)
                    else global_log_lib
                    for s_i in range(len(sample_keys))
                ],
                dtype=np.float64,
            )
            by_sample = True
        elif aligned_profile.index_key in {"batch", registered_batch_key}:
            rates, log_total = aligned_profile.align_to_groups(batch_keys)
            log_lib_med = np.array(
                [
                    float(np.log(max(float(np.median(totals[batch_codes == b_i])), 1.0)))
                    if np.any(batch_codes == b_i)
                    else global_log_lib
                    for b_i in range(len(batch_keys))
                ],
                dtype=np.float64,
            )
            by_sample = False
        else:
            obs_df = self._get_obs_df(self.adata)
            if sample_key is None or aligned_profile.index_key not in obs_df.columns:
                raise AmbientProfileError(
                    f"RnaAmbientProfile.index_key={aligned_profile.index_key!r} is absent from obs columns."
                )
            _, info = validate_sample_metadata(
                obs_df,
                sample_key=sample_key,
                covariate_keys=[aligned_profile.index_key],
            )
            info_by_key = {
                _coerce_row_key(k): _coerce_row_key(info.loc[k, aligned_profile.index_key]) for k in info.index
            }
            if _LOADING_CHECKPOINT.get():
                default_grp = aligned_profile.index[0] if aligned_profile.index else ""
                group_map = {s: info_by_key.get(s, default_grp) for s in sample_keys}
            else:
                missing_s = [s for s in sample_keys if s not in info_by_key]
                if missing_s:
                    raise AmbientProfileError(
                        f"Registered sample(s) {missing_s} are missing from obs[{sample_key!r}] when resolving "
                        f"RnaAmbientProfile.index_key={aligned_profile.index_key!r}."
                    )
                group_map = {s: info_by_key[s] for s in sample_keys}
            rates, log_total = aligned_profile.align_to_groups(sample_keys, group_map=group_map)
            log_lib_med = np.array(
                [
                    float(np.log(max(float(np.median(totals[sample_codes == s_i])), 1.0)))
                    if np.any(sample_codes == s_i)
                    else global_log_lib
                    for s_i in range(len(sample_keys))
                ],
                dtype=np.float64,
            )
            by_sample = True

        self._rna_ambient_profile = aligned_profile
        self.module.configure_rna_ambient(
            profile=rates,
            log_total=log_total,
            log_lib_med=log_lib_med,
            prior_sd=float(rna_ambient_prior_sd),
            by_sample=by_sample,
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
