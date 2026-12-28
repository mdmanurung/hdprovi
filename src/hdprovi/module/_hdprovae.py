"""HDProVAE — TotalVI with MrVI-style hierarchical donor latent space."""

from __future__ import annotations

import contextlib
import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scvi import REGISTRY_KEYS
from scvi.distributions import NegativeBinomial, NegativeBinomialMixture, ZeroInflatedNegativeBinomial
from scvi.module.base import LossOutput, auto_move_data
from scvi.nn import DecoderTOTALVI, EncoderTOTALVI, FCLayers
from torch.distributions import Normal, kl_divergence
from torch.distributions.utils import _standard_normal

from hdprovi._scvi_compat import MODULE_KEYS, TOTALVAE, log_mixture_nb

from ._components import (
    AmbientNuisanceEncoder,
    EncoderUZ,
    EncoderXU_TotalVI,
    init_u_prior,
)
from ._components import (
    build_u_prior as _build_u_prior,
)
from ._components import (
    kl_u as _kl_u,
)

# Active-unit cut-off of Burda et al. (2016, ICLR): a latent dimension is active when the
# variance of its posterior mean across cells exceeds 0.01.
RESIDUAL_ACTIVE_THRESHOLD = 0.01


def residual_collapse_metrics(eps: torch.Tensor, z: torch.Tensor) -> dict[str, torch.Tensor]:
    """Minibatch collapse diagnostics of the donor residual ``eps``.

    Pass posterior means: the loss passes the mean of ``q(eps)`` when ``use_map=False``.

    ``residual_active_units`` counts the ``eps`` dimensions whose variance across the
    cells of the minibatch exceeds :data:`RESIDUAL_ACTIVE_THRESHOLD` (Burda et al. 2016).
    ``residual_share`` is ``mean ||eps||^2 / mean ||z||^2``. Both fall to 0 when the
    residual collapses and ``z`` carries no donor effect; the ELBO does not show this.
    Lightning averages them over the minibatches of an epoch.
    """
    with torch.no_grad():
        active = (eps.var(dim=0, unbiased=False) > RESIDUAL_ACTIVE_THRESHOLD).sum().to(eps.dtype)
        share = eps.pow(2).sum(-1).mean() / z.pow(2).sum(-1).mean().clamp_min(1e-12)
    return {"residual_active_units": active, "residual_share": share}


class _HDProDecoderTOTALVI(DecoderTOTALVI):
    """``DecoderTOTALVI`` that can skip outputs an ``ambient_isotype`` training step never reads.

    With ``skip_unread`` set by :meth:`HDProVAE.generative` and the decoder in training
    mode, ``forward`` runs the same layers in the same order while omitting the RNA
    zero-inflation head, ``py_["scale"]``, and the ``exp`` turning the background draw
    into ``rate_back``. The ``Normal(back_alpha, back_beta)`` draw is preserved so the
    random generator advances identically to the full forward.
    """

    skip_unread = False

    def forward(self, z: torch.Tensor, library_gene: torch.Tensor, *cat_list: int):
        if not (self.skip_unread and self.training):
            return super().forward(z, library_gene, *cat_list)
        px_ = {}
        py_ = {}
        px = self.px_decoder(z, *cat_list)
        px_cat_z = torch.cat([px, z], dim=-1)
        px_["scale"] = self.px_scale_activation(self.px_scale_decoder(px_cat_z, *cat_list))
        px_["rate"] = library_gene * px_["scale"]
        main = torch.cuda.current_stream(z.device) if z.is_cuda else None
        if main is not None and torch.cuda.is_current_stream_capturing():
            side = _side_stream(z.device)
            side.wait_stream(main)
            for operand in (z, *cat_list):
                if isinstance(operand, torch.Tensor):
                    operand.record_stream(side)
            with torch.cuda.stream(side):
                log_pro_back_mean = self._protein_heads(py_, z, *cat_list)
            main.wait_stream(side)
            for value in py_.values():
                value.record_stream(main)
        else:
            log_pro_back_mean = self._protein_heads(py_, z, *cat_list)
        return (px_, py_, log_pro_back_mean)

    def _protein_heads(self, py_: dict, z: torch.Tensor, *cat_list: int) -> torch.Tensor:
        """Fill ``py_`` with the lean protein outputs; return the background draw."""
        py_back = self.py_back_decoder(z, *cat_list)
        py_back_cat_z = torch.cat([py_back, z], dim=-1)
        py_["back_alpha"] = self.py_back_mean_log_alpha(py_back_cat_z, *cat_list)
        py_["back_beta"] = self.activation_function_bg(self.py_back_mean_log_beta(py_back_cat_z, *cat_list)) + 1e-8
        log_pro_back_mean = Normal(py_["back_alpha"], py_["back_beta"]).rsample()
        py_["rate_back"] = log_pro_back_mean
        py_fore = self.py_fore_decoder(z, *cat_list)
        py_fore_cat_z = torch.cat([py_fore, z], dim=-1)
        py_["fore_scale"] = self.py_fore_scale_decoder(py_fore_cat_z, *cat_list) + 1 + 1e-8
        py_["rate_fore"] = log_pro_back_mean
        p_mixing = self.sigmoid_decoder(z, *cat_list)
        p_mixing_cat_z = torch.cat([p_mixing, z], dim=-1)
        py_["mixing"] = self.py_background_decoder(p_mixing_cat_z, *cat_list)
        return log_pro_back_mean


_SIDE_STREAMS: dict[int, torch.cuda.Stream] = {}
_KL_STREAMS: dict[int, torch.cuda.Stream] = {}
_DEFERRED_STREAMS: dict[int, torch.cuda.Stream] = {}


def _side_stream(device: torch.device) -> torch.cuda.Stream:
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in _SIDE_STREAMS:
        _SIDE_STREAMS[index] = torch.cuda.Stream(index)
    return _SIDE_STREAMS[index]


def _kl_stream(device: torch.device) -> torch.cuda.Stream:
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in _KL_STREAMS:
        _KL_STREAMS[index] = torch.cuda.Stream(index)
    return _KL_STREAMS[index]


def _deferred_side_stream(device: torch.device) -> torch.cuda.Stream:
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in _DEFERRED_STREAMS:
        _DEFERRED_STREAMS[index] = torch.cuda.Stream(index)
    return _DEFERRED_STREAMS[index]


def _record_tensors(stream: torch.cuda.Stream, *containers: dict) -> None:
    """``record_stream(stream)`` on every tensor or distribution parameter in ``containers``."""
    for container in containers:
        for value in container.values():
            if isinstance(value, torch.Tensor):
                value.record_stream(stream)
            elif isinstance(value, torch.distributions.Distribution):
                for name in ("loc", "scale"):
                    param = getattr(value, name, None)
                    if isinstance(param, torch.Tensor):
                        param.record_stream(stream)


def _join(stream: torch.cuda.Stream, *values) -> None:
    """Make the current stream wait for ``stream`` and transfer tensor ownership."""
    main = torch.cuda.current_stream(stream.device)
    main.wait_stream(stream)
    for value in values:
        if isinstance(value, torch.Tensor):
            value.record_stream(main)


class HDProVAE(TOTALVAE):
    r"""TotalVI VAE with an MrVI-style u→z hierarchical latent space.

    Grafts MrVI's hierarchical design onto TotalVI as faithfully as the
    multimodal input allows. A mode-selectable u-encoder
    (:class:`~.EncoderXU_TotalVI`) replaces TotalVI's stock encoder for the
    base representation ``u``; a donor-specific residual ``eps`` is computed
    by attending over a per-sample embedding table via :class:`~.EncoderUZ`.
    The legacy default gives:

    .. math::
        u \sim q_u(x_{\text{rna}},\, x_{\text{prot}},\, d)
        \quad\text{(sample-conditioned)}

    .. math::
        z = z_{\text{base}}(u) + \varepsilon,\quad
        \varepsilon \sim \text{AttentionBlock}(u,\; e_d)

    The decoder input is ``z`` with ``n_latent`` dimensions, as in stock TotalVI, so
    the hierarchy itself needs no decoder changes. With ``n_latent_u=None`` (the module
    default) ``z_base = u``; the model default ``n_latent_u=10`` projects ``u`` to
    ``n_latent`` inside :class:`~._components.EncoderUZ`.

    Two-level KL loss:

    * ``kl_u = KL(q_u \\| p_u)`` — from the sample-conditioned u-encoder, where ``p_u``
      is by default a learned mixture-of-Gaussians prior (``u_prior="mog"``).
    * ``kl_z = -\\log p(\\varepsilon) = -\\log N(0, \\exp(\\text{pz\\_scale}))`` — eps residual.

    Parameters
    ----------
    n_input_genes
        Number of input genes.
    n_input_proteins
        Number of input proteins.
    n_sample
        Number of donors/samples.  Pass ``0`` as a placeholder; call
        :meth:`_setup_hierarchy` before training.
    n_latent_sample
        Dimension of the per-sample embedding in :class:`~.EncoderUZ`.
    z_u_prior_scale
        Log-scale of the prior on ``eps``.  ``0.0`` → ``p(eps) = N(0,1)``.
    learn_z_u_prior_scale
        If ``True``, ``pz_scale`` is a learnable :class:`~torch.nn.parameter.Parameter`;
        otherwise it is a fixed buffer (:meth:`~torch.nn.Module.register_buffer`).
    hierarchy_mode
        ``"legacy"`` preserves historical execution. ``"centered_v2"``
        centers raw residuals over the full registered sample universe.
    u_encoder_mode
        ``"sample_conditioned"`` preserves historical execution;
        ``"sample_blind"`` bypasses biological sample-conditioning parameters.
    **kwargs
        All remaining keyword arguments forwarded verbatim to
        :class:`~scvi.module._totalvae.TOTALVAE`.

    Notes
    -----
    ``latent_distribution`` is **forced** to ``"normal"``.  Under ``"ln"``
    (softmax normalisation), ``u`` is simplex-constrained and the additive
    residual hierarchy is mathematically invalid.
    """

    def __init__(
        self,
        n_input_genes: int,
        n_input_proteins: int,
        n_sample: int = 0,
        n_latent_sample: int = 16,
        z_u_prior_scale: float = 0.0,
        learn_z_u_prior_scale: bool = False,
        n_latent_u: int | None = None,
        z_u_prior: bool = True,
        u_prior_scale: float = 0.0,
        u_prior_mixture: bool = True,
        u_prior_mixture_k: int = 20,
        u_prior_label_weight: float = 0.0,
        u_prior: str = "mog",
        u_prior_supervision: str = "none",
        qz_kwargs: dict | None = None,
        qu_kwargs: dict | None = None,
        use_map: bool = True,
        hierarchy_mode: str = "legacy",
        u_encoder_mode: str = "sample_conditioned",
        scale_observations: bool = False,
        kl_u_weight: float = 1.0,
        kl_z_weight: float = 1.0,
        residual_prior_mode: str = "raw_mean",
        anneal_protein_likelihood: bool = True,
        protein_likelihood_weight: float = 1.0,
        u_invariance_weight: float = 0.0,
        u_invariance_mode: str = "counterfactual",
        protein_dropout_rate: float = 0.0,
        scale_global_priors_by_n_obs: bool = False,
        rna_dispersion_floor: float | None = None,
        efficiency_prior_mode: str = "independent",
        fore_scale_min_margin: float = 0.0,
        **kwargs,
    ) -> None:
        if kwargs.get("latent_distribution", "normal") != "normal":
            raise ValueError(
                "HDProVAE requires latent_distribution='normal'. "
                "Under 'ln' (softmax), u is simplex-constrained and the "
                "additive residual hierarchy is invalid."
            )
        kwargs["latent_distribution"] = "normal"
        if u_prior not in {"standard", "mog", "vamp"}:
            raise ValueError("u_prior must be exactly one of {'standard', 'mog', 'vamp'}.")
        if bool(u_prior_mixture) != (u_prior != "standard"):
            raise ValueError(
                "u_prior_mixture contradicts u_prior; pass the resolved prior enum "
                "through HDProVI instead of constructing a contradictory module."
            )
        if u_prior_supervision not in {"none", "labels"}:
            raise ValueError("u_prior_supervision must be one of {'none', 'labels'}.")
        if u_prior_supervision == "none" and float(u_prior_label_weight) != 0.0:
            raise ValueError("u_prior_supervision='none' requires u_prior_label_weight=0.0.")

        n_continuous_cov = kwargs.get("n_continuous_cov", 0)
        n_cats_per_cov = kwargs.get("n_cats_per_cov", None)
        # ``qu`` follows this module's own default (False). The parent TOTALVAE encoder
        # keeps TOTALVAE's default (True) unless the caller passed the flag, so it
        # is built for batch + covariates and must be fed them: ``self.encode_covariates``
        # stays the parent's value and ``qu`` reads ``self.qu_encode_covariates``.
        qu_encode_covariates = kwargs.get("encode_covariates", False)

        super().__init__(n_input_genes, n_input_proteins, **kwargs)
        # Same layers and parameters; only adds the skip of unread outputs (see generative).
        self.decoder.__class__ = _HDProDecoderTOTALVI
        if not (np.isfinite(protein_dropout_rate) and 0.0 <= float(protein_dropout_rate) < 1.0):
            raise ValueError("protein_dropout_rate must be finite and in [0, 1).")
        self.protein_dropout_rate = float(protein_dropout_rate)
        self._replay_encoder_in_eval = False
        self._deferred_joins: list[torch.cuda.Stream] | None = None
        self._all_proteins_measured = True

        # ADR-0011 protein noise model. The defaults reproduce stock totalVI; the
        # opt-in modes are configured by ``configure_protein_noise``.
        self.protein_noise_model = "totalvi"
        self.protein_background_source = "z"
        self.ambient_indexing = "batch"
        self.feature_digest = ""
        n_samp_buf = max(int(n_sample or 1), 1)
        self.register_buffer(
            "sample_ambient_rates",
            torch.zeros((n_samp_buf, n_input_proteins), dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "sample_ambient_log_scale",
            torch.zeros(n_samp_buf, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "sample_protein_mask",
            torch.ones((n_samp_buf, n_input_proteins), dtype=torch.bool),
            persistent=False,
        )
        self.register_buffer(
            "isotype_mask",
            torch.zeros(n_input_proteins, dtype=torch.bool),
            persistent=False,
        )
        self._frozen_reference_slices: list[tuple[torch.nn.Parameter, int, torch.Tensor]] = []
        self._query_surgery_handles: list[Any] = []
        # Store hyperparams so _setup_hierarchy can use them if called deferred
        self._n_sample = n_sample
        self._n_latent_sample = n_latent_sample
        self._z_u_prior_scale = z_u_prior_scale
        self._learn_z_u_prior_scale = learn_z_u_prior_scale
        self._n_latent_u_requested = n_latent_u
        self.z_u_prior = bool(z_u_prior)
        self.u_prior_scale_value = float(u_prior_scale)
        self.u_prior_mixture = bool(u_prior_mixture)
        self.u_prior_mixture_k = int(u_prior_mixture_k)
        self.u_prior_label_weight = float(u_prior_label_weight)
        self.u_prior_type = u_prior
        self.u_prior_supervision = u_prior_supervision
        self.qz_kwargs = qz_kwargs or {}
        self.qu_kwargs = qu_kwargs or {}
        self._use_map = use_map
        self.hierarchy_mode = hierarchy_mode
        self.u_encoder_mode = u_encoder_mode
        self._scale_observations = scale_observations
        self.scale_global_priors_by_n_obs = bool(scale_global_priors_by_n_obs)
        if rna_dispersion_floor is not None and (
            isinstance(rna_dispersion_floor, bool)
            or not np.isfinite(rna_dispersion_floor)
            or float(rna_dispersion_floor) <= 0.0
        ):
            raise ValueError(f"rna_dispersion_floor must be None or finite and > 0; got {rna_dispersion_floor!r}.")
        self.rna_dispersion_floor = None if rna_dispersion_floor is None else float(rna_dispersion_floor)
        if efficiency_prior_mode not in {"independent", "hierarchical"}:
            raise ValueError(
                f"efficiency_prior_mode must be 'independent' or 'hierarchical'; got {efficiency_prior_mode!r}."
            )
        self.efficiency_prior_mode = efficiency_prior_mode
        if (
            isinstance(fore_scale_min_margin, bool)
            or not np.isfinite(fore_scale_min_margin)
            or float(fore_scale_min_margin) < 0.0
        ):
            raise ValueError(f"fore_scale_min_margin must be finite and >= 0; got {fore_scale_min_margin!r}.")
        self.fore_scale_min_margin = float(fore_scale_min_margin)
        # Per-term KL weights: static scalars applied as kl_u_weight*kl_u + kl_z_weight*kl_z
        # before the global kl_weight annealing. Defaults (1.0, 1.0) reproduce prior behavior.
        # A separate per-term annealing schedule would require training-plan changes.
        self.kl_u_weight = float(kl_u_weight)
        self.kl_z_weight = float(kl_z_weight)
        # centered_v2 residual prior: "raw_mean" (ADR-0007) averages -log p over every
        # sample's raw residual; "factual" scores only the cell's centered factual eps,
        # as upstream MrVI does for its eps.
        if residual_prior_mode not in {"raw_mean", "factual"}:
            raise ValueError("residual_prior_mode must be one of {'raw_mean', 'factual'}.")
        self.residual_prior_mode = residual_prior_mode
        # True (upstream TOTALVI) scales the protein likelihood by kl_weight during
        # warm-up; False anneals only the KL terms, as the TOTALVI paper describes.
        self.anneal_protein_likelihood = bool(anneal_protein_likelihood)
        # Scales the protein reconstruction and the protein background terms (EXPERIMENTAL).
        self.protein_likelihood_weight = float(protein_likelihood_weight)
        if not (math.isfinite(self.protein_likelihood_weight) and self.protein_likelihood_weight > 0):
            raise ValueError(f"protein_likelihood_weight must be finite and > 0; got {protein_likelihood_weight!r}.")
        # Counterfactual u-invariance penalty (see u_invariance_penalty); 0 disables it.
        self.u_invariance_weight = float(u_invariance_weight)
        if self.u_invariance_weight < 0:
            raise ValueError("u_invariance_weight must be >= 0.")
        if u_invariance_mode not in {"counterfactual", "dropout_consistency"}:
            raise ValueError("u_invariance_mode must be 'counterfactual' or 'dropout_consistency'.")
        self.u_invariance_mode = u_invariance_mode
        if self.u_invariance_weight > 0 and (hierarchy_mode != "legacy" or u_encoder_mode != "sample_blind"):
            raise ValueError("u_invariance_weight > 0 needs hierarchy_mode='legacy' and u_encoder_mode='sample_blind'.")
        self.n_continuous_cov = int(n_continuous_cov)
        self.n_cats_per_cov = list(n_cats_per_cov or [])
        self.qu_encode_covariates = bool(qu_encode_covariates)
        if (
            u_prior == "vamp"
            and self.qu_encode_covariates
            and (self.n_continuous_cov > 0 or len(self.n_cats_per_cov) > 0)
        ):
            raise ValueError(
                "u_prior='vamp' cannot be combined with encode_covariates=True and "
                "registered categorical or continuous covariates: the VampPrior "
                "pseudo-inputs have no covariate values to feed qu. Use "
                "u_prior='mog' or 'standard', or encode_covariates=False."
            )

        if n_sample > 0:
            self._setup_hierarchy(
                n_sample,
                n_latent_sample,
                z_u_prior_scale,
                learn_z_u_prior_scale,
            )

    # ------------------------------------------------------------------
    # Hierarchy setup
    # ------------------------------------------------------------------

    def _setup_hierarchy(
        self,
        n_sample: int,
        n_latent_sample: int | None = None,
        z_u_prior_scale: float | None = None,
        learn_z_u_prior_scale: bool | None = None,
        use_map: bool | None = None,
        hierarchy_mode: str | None = None,
        u_encoder_mode: str | None = None,
        scale_observations: bool | None = None,
        n_obs_per_sample: torch.Tensor | None = None,
        n_obs_per_batch: torch.Tensor | None = None,
        n_labels: int | None = None,
        prior_centroids: torch.Tensor | None = None,
        freeze_prior_after_init: bool = False,
    ) -> None:
        """Build / replace the u→z hierarchy after the base TOTALVAE is initialised.

        Safe to call from :meth:`~HDProVI.__init__` after ``super().__init__``,
        e.g. once the registry summary stats are available.

        Parameters
        ----------
        n_sample
            Total number of donors registered in the AnnData.
        n_latent_sample, z_u_prior_scale, learn_z_u_prior_scale
            Override the values stored in ``__init__``; ``None`` → use stored value.
        use_map
            If ``False``, treat eps as stochastic (split attention output into mean and
            log-scale; reparameterise).  ``None`` → use value from ``__init__``.
        scale_observations
            If ``True``, weight each cell's ELBO contribution by
            ``1 / n_cells_in_that_sample`` so high-cell-count donors do not dominate.
            ``None`` → use value from ``__init__``.
        n_obs_per_sample
            Integer tensor of shape ``(n_sample,)`` with per-donor cell counts.
            Required (and used only) when ``scale_observations=True``.
        prior_centroids
            Optional ``(K, dim)`` tensor of cluster centroids for data-driven prior
            initialization. See :func:`init_u_prior` for semantics.
        freeze_prior_after_init
            Passed through to :func:`init_u_prior`. See its docstring for semantics.
        """
        if n_latent_sample is None:
            n_latent_sample = self._n_latent_sample
        else:
            self._n_latent_sample = int(n_latent_sample)
        if z_u_prior_scale is None:
            z_u_prior_scale = self._z_u_prior_scale
        if learn_z_u_prior_scale is None:
            learn_z_u_prior_scale = self._learn_z_u_prior_scale
        if use_map is None:
            use_map = self._use_map
        if hierarchy_mode is None:
            hierarchy_mode = self.hierarchy_mode
        if u_encoder_mode is None:
            u_encoder_mode = self.u_encoder_mode
        if scale_observations is None:
            scale_observations = self._scale_observations

        if hierarchy_mode not in {"legacy", "centered_v2"}:
            raise ValueError("hierarchy_mode must be one of {'legacy', 'centered_v2'}.")
        if u_encoder_mode not in {"sample_conditioned", "sample_blind"}:
            raise ValueError("u_encoder_mode must be one of {'sample_conditioned', 'sample_blind'}.")
        if hierarchy_mode == "centered_v2" and not use_map:
            raise ValueError("hierarchy_mode='centered_v2' requires use_map=True.")
        if hierarchy_mode == "centered_v2" and not self.z_u_prior:
            raise ValueError("hierarchy_mode='centered_v2' requires z_u_prior=True.")

        self._n_sample = n_sample
        self._n_latent_sample = n_latent_sample
        self._use_map = use_map
        self.hierarchy_mode = hierarchy_mode
        self.u_encoder_mode = u_encoder_mode
        if self.sample_ambient_rates.shape[0] != max(int(n_sample), 1):
            dev = self.sample_ambient_rates.device
            self.register_buffer(
                "sample_ambient_rates",
                torch.zeros((max(int(n_sample), 1), self.n_input_proteins), dtype=torch.float32, device=dev),
                persistent=False,
            )
            self.register_buffer(
                "sample_ambient_log_scale",
                torch.zeros(max(int(n_sample), 1), dtype=torch.float32, device=dev),
                persistent=False,
            )
            self.register_buffer(
                "sample_protein_mask",
                torch.ones((max(int(n_sample), 1), self.n_input_proteins), dtype=torch.bool, device=dev),
                persistent=False,
            )
        self._scale_observations = scale_observations
        if n_labels is not None:
            self.n_labels = int(n_labels)

        n_latent_u = self.n_latent if self._n_latent_u_requested is None else int(self._n_latent_u_requested)

        # Mode-selectable u-encoder: the legacy default is sample-conditioned.
        # Explicitly registered technical covariates remain available when
        # encode_covariates=True, including in sample-blind mode.
        self.qu = EncoderXU_TotalVI(
            n_input_genes=self.n_input_genes,
            n_input_proteins=self.n_input_proteins,
            n_latent=n_latent_u,
            n_sample=n_sample,
            u_encoder_mode=u_encoder_mode,
            n_batch=self.n_batch,
            n_continuous_cov=self.n_continuous_cov,
            n_cats_per_cov=self.n_cats_per_cov,
            encode_covariates=self.qu_encode_covariates,
            **self.qu_kwargs,
        )

        # Isomorphic dims (n_latent_u=None) → z_base = u, decoder unchanged
        self.qz = EncoderUZ(
            n_latent=self.n_latent,
            n_sample=n_sample,
            n_latent_u=None if n_latent_u == self.n_latent else n_latent_u,
            n_latent_sample=n_latent_sample,
            use_map=use_map,
            **self.qz_kwargs,
        )
        init_u_prior(
            self,
            n_latent_u=n_latent_u,
            n_labels=getattr(self, "n_labels", 0),
            u_prior_scale=self.u_prior_scale_value,
            u_prior_mixture=self.u_prior_mixture,
            u_prior_mixture_k=self.u_prior_mixture_k,
            u_prior_label_weight=self.u_prior_label_weight,
            u_prior_type=getattr(self, "u_prior_type", "mog"),
            u_prior_supervision=getattr(self, "u_prior_supervision", "none"),
            u_vamp_pseudo_dim=self.n_input_genes + self.n_input_proteins,
            prior_centroids=prior_centroids,
            freeze_prior_after_init=freeze_prior_after_init,
        )

        if learn_z_u_prior_scale:
            self.pz_scale = nn.Parameter(torch.full((self.n_latent,), float(z_u_prior_scale)))
        else:
            self.register_buffer(
                "pz_scale",
                torch.full((self.n_latent,), float(z_u_prior_scale)),
            )

        # Persistent per-sample cell counts restore observation reweighting.
        if (
            scale_observations or getattr(self, "scale_global_priors_by_n_obs", False)
        ) and n_obs_per_sample is not None:
            self.register_buffer("n_obs_per_sample", n_obs_per_sample.float(), persistent=True)
        else:
            self.n_obs_per_sample = None
        if n_obs_per_batch is not None:
            self.register_buffer("n_obs_per_batch", n_obs_per_batch.float(), persistent=False)
        else:
            self.n_obs_per_batch = None

    def _vamp_component_dist(self) -> Normal:
        """Run VampPrior pseudoinputs through qu to get K component distributions.

        Pseudoinputs are in raw (rna+protein) input space; Softplus constrains
        them to ≥ 0 so that log1p inside EncoderXU_TotalVI stays well-defined.
        Reference donor (index 0) is used — the learnable pseudoinputs absorb
        the manifold variation; sample conditioning is deliberately excluded
        from the prior.
        """
        K = self.resolved_u_prior_mixture_k
        pseudo = F.softplus(self.u_vamp_pseudo)  # (K, n_input_genes + n_input_proteins)
        x_p = pseudo[:, : self.n_input_genes]
        y_p = pseudo[:, self.n_input_genes :]
        sample_idx = torch.zeros(K, 1, device=pseudo.device, dtype=torch.long)
        batch_idx = torch.zeros(K, 1, device=pseudo.device, dtype=torch.long) if self.qu_encode_covariates else None
        return self.qu(x_p, y_p, sample_idx, batch_index=batch_idx)

    # ------------------------------------------------------------------
    # DataLoader → inference plumbing
    # ------------------------------------------------------------------

    def _get_inference_input(self, tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Extend TotalVI's inference input with the sample index.

        The ``SAMPLE_KEY`` tensor is added unconditionally; it is present in
        every DataLoader batch once :meth:`HDProVI.setup_anndata` has
        registered it.  Minified-mode inference is not supported for
        HDProVAE (the hierarchy requires the full encoder path).
        """
        base = super()._get_inference_input(tensors)
        base["sample_index"] = tensors[REGISTRY_KEYS.SAMPLE_KEY]
        return base

    def _all_sample_residuals(
        self,
        u: torch.Tensor,
        target_chunk_size: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate and center raw residuals over every registered sample."""
        n_sample = int(self._n_sample)
        if target_chunk_size is None:
            target_chunk_size = n_sample
        if isinstance(target_chunk_size, bool) or not isinstance(target_chunk_size, int) or target_chunk_size < 1:
            raise ValueError("target_chunk_size must be a positive integer or None.")

        sample_dim = 1 if u.ndim == 2 else 2
        raw_chunks: list[torch.Tensor] = []
        z_base: torch.Tensor | None = None
        for start in range(0, n_sample, target_chunk_size):
            stop = min(start + target_chunk_size, n_sample)
            targets = torch.arange(start, stop, device=u.device, dtype=torch.long)
            n_targets = targets.numel()
            if u.ndim == 2:
                n_cells, n_latent_u = u.shape
                expanded_u = (
                    u.unsqueeze(1).expand(n_cells, n_targets, n_latent_u).reshape(n_cells * n_targets, n_latent_u)
                )
                expanded_targets = targets.unsqueeze(0).expand(n_cells, n_targets).reshape(n_cells * n_targets, 1)
                chunk_z_base, chunk_raw, _ = self.qz(expanded_u, expanded_targets)
                chunk_z_base = chunk_z_base.reshape(n_cells, n_targets, self.n_latent)
                chunk_raw = chunk_raw.reshape(n_cells, n_targets, self.n_latent)
            elif u.ndim == 3:
                n_draws, n_cells, n_latent_u = u.shape
                expanded_u = (
                    u.unsqueeze(2)
                    .expand(n_draws, n_cells, n_targets, n_latent_u)
                    .reshape(n_draws, n_cells * n_targets, n_latent_u)
                )
                expanded_targets = targets.unsqueeze(0).expand(n_cells, n_targets).reshape(n_cells * n_targets, 1)
                chunk_z_base, chunk_raw, _ = self.qz(expanded_u, expanded_targets)
                chunk_z_base = chunk_z_base.reshape(n_draws, n_cells, n_targets, self.n_latent)
                chunk_raw = chunk_raw.reshape(n_draws, n_cells, n_targets, self.n_latent)
            else:
                raise ValueError("u must have shape (cell, latent) or (draw, cell, latent).")

            if z_base is None:
                z_base = chunk_z_base.select(sample_dim, 0)
            raw_chunks.append(chunk_raw)

        if z_base is None:  # pragma: no cover - construction rejects an empty registry
            raise RuntimeError("The registered sample universe is empty.")
        eps_raw = torch.cat(raw_chunks, dim=sample_dim)
        eps_centered = eps_raw - eps_raw.mean(dim=sample_dim, keepdim=True)
        z_all = z_base.unsqueeze(sample_dim) + eps_centered
        return z_base, eps_raw, eps_centered, z_all

    @staticmethod
    def _gather_sample(
        values: torch.Tensor,
        sample_index: torch.Tensor,
    ) -> torch.Tensor:
        """Gather one registered sample per cell from an all-sample tensor."""
        sample_index = sample_index.to(device=values.device, dtype=torch.int64).flatten()
        if values.ndim == 3:
            gather_index = sample_index[:, None, None].expand(-1, 1, values.shape[-1])
            return values.gather(1, gather_index).squeeze(1)
        gather_index = sample_index[None, :, None, None].expand(values.shape[0], -1, 1, values.shape[-1])
        return values.gather(2, gather_index).squeeze(2)

    # ------------------------------------------------------------------
    # Inference: u → (z_base, eps) → z
    # ------------------------------------------------------------------

    def register_buffer(self, name: str, tensor: torch.Tensor | None, persistent: bool = True) -> None:
        """Keep ``_all_proteins_measured`` cached in Python to avoid per-step ``.item()`` host syncs."""
        super().register_buffer(name, tensor, persistent=persistent)
        if name == "sample_protein_mask":
            self._all_proteins_measured = True if tensor is None else bool(tensor.all().item())

    def _totalvi_encoder_is_replayable(self) -> bool:
        """Whether a training pass of the TotalVI encoder only draws RNG without mutating stats."""
        allowed = (nn.Sequential, nn.Linear, nn.ReLU, nn.Dropout, nn.LayerNorm, nn.Softmax)
        encoder = self.encoder
        if type(encoder) is not EncoderTOTALVI:
            return False
        if type(encoder.encoder) is not FCLayers or type(encoder.l_gene_encoder) is not FCLayers:
            return False
        children = (encoder, encoder.encoder, encoder.l_gene_encoder)
        return all(m in children or type(m) in allowed for m in encoder.modules())

    def _observed_library_inference(
        self,
        x: torch.Tensor,
        batch_index: torch.Tensor | None,
        panel_index: torch.Tensor | None,
    ) -> dict[str, torch.Tensor | None]:
        """Fast training/validation inference for observed library size preserving exact RNG offsets."""
        n_cells = x.shape[0]
        encoder = self.encoder
        branches = (
            (encoder.encoder, encoder.z_mean_encoder),
            (encoder.l_gene_encoder, encoder.l_gene_mean_encoder),
        )
        deferred = self._deferred_stream(x)
        with torch.cuda.stream(deferred) if deferred is not None else contextlib.nullcontext():
            for fc_layers, head in branches:
                for layers in fc_layers.fc_layers:
                    weight = layers[0].weight
                    for layer in layers:
                        if isinstance(layer, nn.Dropout) and layer.training:
                            mask_input = torch.empty(
                                (n_cells, weight.shape[0]), dtype=weight.dtype, device=weight.device
                            )
                            F.dropout(mask_input, layer.p, True)
                _standard_normal((n_cells, head.out_features), dtype=head.weight.dtype, device=head.weight.device)

        library_gene = x.sum(1).unsqueeze(1)
        if self.protein_noise_model == "ambient_isotype":
            self.back_mean_prior = None
        elif self.n_panel > 0:
            py_back_alpha_prior = F.linear(
                F.one_hot(panel_index.squeeze(-1), self.n_panel).float(), self.background_pro_alpha
            )
            py_back_beta_prior = F.linear(
                F.one_hot(panel_index.squeeze(-1), self.n_panel).float(),
                torch.exp(self.background_pro_log_beta),
            )
            self.back_mean_prior = Normal(py_back_alpha_prior, py_back_beta_prior)
        else:
            py_back_alpha_prior = self.background_pro_alpha
            py_back_beta_prior = torch.exp(self.background_pro_log_beta)
            self.back_mean_prior = Normal(py_back_alpha_prior, py_back_beta_prior)
        return {
            MODULE_KEYS.Z_KEY: None,
            MODULE_KEYS.QZ_KEY: None,
            MODULE_KEYS.QL_KEY: None,
            "library_gene": library_gene,
            "untran_z": None,
            "untran_l": None,
            "back_mean_prior": self.back_mean_prior,
        }

    @auto_move_data
    def _regular_inference(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        batch_index: torch.Tensor | None = None,
        panel_index: torch.Tensor | None = None,
        label: torch.Tensor | None = None,
        n_samples: int = 1,
        cont_covs: torch.Tensor | None = None,
        cat_covs: torch.Tensor | None = None,
        sample_index: torch.Tensor | None = None,
        cf_sample: torch.Tensor | None = None,
        target_chunk_size: int | None = None,
    ) -> dict[str, torch.Tensor | dict]:
        """Compute inference quantities with the hierarchical u→z decomposition.

        Calls TotalVI's ``_regular_inference`` to obtain library size, protein
        background priors, and dispersion parameters (all of which are parallel
        to ``z`` and require no ``z`` dependency), then runs the configured
        u-encoder to replace TotalVI's ``qz`` and ``z``:

        .. code-block::

            qu = EncoderXU_TotalVI(x, y, real_sample)  # sample-conditioned Normal
            u  = qu.rsample()                           # batch or MC by batch
            z_base, eps = qz(u, cf_sample)              # attention over per-sample embed
            z  = z_base + eps                           # → decoder input

        ``QZ_KEY`` in the returned dict is replaced with ``qu``. Our ``loss()``
        override computes ``kl_u = KL(qu || p(u))`` with the configured ``u`` prior
        (standard, MoG or Vamp) and adds ``kl_z`` for ``eps``.

        Parameters
        ----------
        sample_index
            Integer donor index, shape ``(batch, 1)`` or ``(batch,)``.
            Used by ``qu``; always the **real** donor (never counterfactual).
        cf_sample
            Counterfactual donor override for ``eps`` only.  If not ``None``,
            replaces ``sample_index`` in the :class:`~.EncoderUZ` forward pass.
            ``qu`` always uses ``sample_index`` (real donor).
        """
        # Mask unmeasured protein entries before TotalVI's encoder pass so unmeasured
        # counts / NaNs never leak into ql / library_gene (use_observed_lib_size=False).
        cell_mask = self._cell_protein_mask(sample_index) if hasattr(self, "qz") else None
        y_safe = torch.where(cell_mask, y.clamp_min(0.0), torch.zeros_like(y)) if cell_mask is not None else y

        if (
            (self.training or self._replay_encoder_in_eval)
            and n_samples == 1
            and self.use_observed_lib_size
            and hasattr(self, "qz")
            and x.dim() == 2
            and self._totalvi_encoder_is_replayable()
        ):
            out = self._observed_library_inference(x, batch_index, panel_index)
        else:
            # TotalVI encoder pass — we keep ql, library_gene, back_mean_prior, dispersions.
            # Its qz and z are discarded and replaced below.
            out = super()._regular_inference(
                x,
                y_safe,
                batch_index=batch_index,
                panel_index=panel_index,
                label=label,
                n_samples=n_samples,
                cont_covs=cont_covs,
                cat_covs=cat_covs,
            )

        if not hasattr(self, "qz"):
            # Hierarchy not yet built (n_sample=0 placeholder). Return TotalVI outputs.
            return out

        # While a CUDA graph is captured, the nuisance encoder runs on a side stream beside
        # qu and qz, joined before its rsample draws so RNG offsets remain bit-identical.
        nuisance = None
        iso_idx = getattr(self, "isotype_index", None)
        main = torch.cuda.current_stream(y.device) if y.is_cuda else None
        forked = self.protein_noise_model != "totalvi" and main is not None and torch.cuda.is_current_stream_capturing()
        if forked:
            side = _side_stream(y.device)
            side.wait_stream(main)
            y.record_stream(side)
            if cell_mask is not None:
                cell_mask.record_stream(side)
            with torch.cuda.stream(side):
                nuisance = self.nuisance_encoder(y, iso_idx, protein_mask=cell_mask)

        # Pass technical covariates only when encode_covariates=True. Biological
        # sample conditioning is controlled separately by u_encoder_mode.
        y_qu = y_safe
        qu_protein_mask = cell_mask
        p_drop = float(getattr(self, "protein_dropout_rate", 0.0))
        if self.training and p_drop > 0.0:
            keep_prot = torch.rand((y_safe.shape[0], 1), device=y_safe.device, dtype=y_safe.dtype) >= p_drop
            y_qu = torch.where(keep_prot, y_safe, torch.zeros_like(y_safe))
            if qu_protein_mask is not None:
                qu_protein_mask = qu_protein_mask & keep_prot
        qu_batch_index = batch_index if self.qu_encode_covariates else None
        qu = self.qu(
            x,
            y_qu,
            sample_index,
            batch_index=qu_batch_index,
            cont_covs=cont_covs if self.qu_encode_covariates else None,
            cat_covs=cat_covs if self.qu_encode_covariates else None,
            protein_mask=qu_protein_mask,
        )  # Normal: params (batch, n_latent_u)
        if n_samples > 1:
            u = qu.rsample((n_samples,))  # (n_samples, batch, n_latent)
        else:
            u = qu.rsample()  # (batch, n_latent)

        # Replace TotalVI's qz with qu so base loss computes KL(qu, N(0,1)) as kl_u
        out[MODULE_KEYS.QZ_KEY] = qu
        out["qu"] = qu

        # eps residual: cf_sample enables counterfactual donor substitution
        sample_index_cf = sample_index if cf_sample is None else cf_sample
        if self.hierarchy_mode == "legacy":
            z_base, eps, eps_dist = self.qz(u, sample_index_cf)
            z = z_base + eps
        else:
            z_base, eps_raw_all, eps_centered_all, z_all = self._all_sample_residuals(
                u,
                target_chunk_size=target_chunk_size,
            )
            eps = self._gather_sample(eps_centered_all, sample_index_cf)
            z = self._gather_sample(z_all, sample_index_cf)
            eps_dist = None
            out["eps_raw_all"] = eps_raw_all
            out["eps_centered_all"] = eps_centered_all
            out["z_all"] = z_all

        out[MODULE_KEYS.Z_KEY] = z
        out["u"] = u
        out["z_base"] = z_base
        out["cell_protein_mask"] = cell_mask
        if self.protein_noise_model != "totalvi":
            if forked:
                qc, qh = nuisance
                main.wait_stream(side)
                for dist in (qc, qh):
                    if dist is not None:
                        dist.loc.record_stream(main)
                        dist.scale.record_stream(main)
            else:
                qc, qh = self.nuisance_encoder(y, iso_idx, protein_mask=cell_mask)
            out["qc"] = qc
            log_c_draw = qc.rsample((n_samples,)) if n_samples > 1 else qc.rsample()
            if cell_mask is not None:
                has_prot = cell_mask.any(dim=-1, keepdim=True)
                fallback_loc = torch.full_like(log_c_draw, self.ambient_burden_prior_loc)
                batch_log_scale = getattr(self, "batch_ambient_log_scale", None)
                if batch_log_scale is not None and getattr(self, "ambient_indexing", "batch") == "batch":
                    b_offset = self._context_rows(batch_log_scale.unsqueeze(-1), batch_index)
                    if fallback_loc.ndim > b_offset.ndim:
                        b_offset = b_offset.unsqueeze(0)
                    fallback_loc = fallback_loc + b_offset
                log_c_draw = torch.where(has_prot, log_c_draw, fallback_loc)
            out["log_c"] = log_c_draw
            out["qh"] = qh
            if qh is not None:
                h_draw = qh.rsample((n_samples,)) if n_samples > 1 else qh.rsample()
                if cell_mask is not None and iso_idx is not None:
                    has_iso = cell_mask[..., iso_idx].any(dim=-1, keepdim=True)
                    h_draw = torch.where(has_iso, h_draw, torch.zeros_like(h_draw))
                out["h"] = h_draw
        out["eps"] = eps
        out["eps_dist"] = eps_dist  # None when use_map=True
        return out

    def build_u_prior(
        self,
        u: torch.Tensor,
        label_index: torch.Tensor | None = None,
    ):
        """Build the configured prior over ``u``."""
        return _build_u_prior(self, u, label_index)

    def kl_u(
        self,
        qu: Normal,
        sampled_u: torch.Tensor,
        label_index: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute ``KL(q(u|x,s) || p(u))`` under the configured prior."""
        return _kl_u(self, qu, sampled_u, label_index)

    def _cell_protein_mask(self, sample_index: torch.Tensor | None) -> torch.Tensor | None:
        """Return ``(batch, P)`` boolean mask for cells when partial-panel/RNA-only masking is active."""
        if sample_index is None:
            return None
        mask_table = getattr(self, "sample_protein_mask", None)
        if mask_table is None:
            return None
        if self._all_proteins_measured and not getattr(self.qu, "use_protein_mask_channels", False):
            return None
        idx = sample_index.reshape(-1).to(torch.long)
        return mask_table[idx]

    def get_reconstruction_loss(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        px_dict: dict[str, torch.Tensor],
        py_dict: dict[str, torch.Tensor],
        pro_batch_mask_minibatch: torch.Tensor | None = None,
        per_batch_efficiency: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute gene and NaN-safe masked protein negative-binomial reconstruction losses."""
        px_ = px_dict
        py_ = py_dict
        skip_support_check = (not torch.distributions.Distribution._validate_args) and y.device.type != "mps"

        def protein_loss() -> torch.Tensor:
            if per_batch_efficiency is not None:
                mu1 = per_batch_efficiency * py_["rate_back"]
                mu2 = per_batch_efficiency * py_["rate_fore"]
            else:
                mu1 = py_["rate_back"]
                mu2 = py_["rate_fore"]

            py_conditional = NegativeBinomialMixture(
                mu1=mu1,
                mu2=mu2,
                theta1=py_["r"],
                mixture_logits=py_["mixing"],
            )

            def _neg_log_prob(y_in: torch.Tensor) -> torch.Tensor:
                if skip_support_check:
                    return -log_mixture_nb(
                        y_in,
                        py_conditional.mu1,
                        py_conditional.mu2,
                        py_conditional.theta1,
                        py_conditional.theta2,
                        py_conditional.mixture_logits,
                        eps=1e-08,
                        lgamma_fn=torch.lgamma,
                    )
                return -py_conditional.log_prob(y_in)

            if pro_batch_mask_minibatch is not None:
                mask_bool = pro_batch_mask_minibatch.bool()
                while mask_bool.ndim < y.ndim:
                    mask_bool = mask_bool.unsqueeze(0)
                y_in = torch.where(mask_bool, y.clamp_min(0.0), torch.zeros_like(y))
                reconst_loss_protein_full = _neg_log_prob(y_in)
                while mask_bool.ndim < reconst_loss_protein_full.ndim:
                    mask_bool = mask_bool.unsqueeze(0)
                temp_pro_loss_full = torch.where(
                    mask_bool,
                    reconst_loss_protein_full,
                    torch.zeros_like(reconst_loss_protein_full),
                )
                return temp_pro_loss_full.sum(dim=-1)
            return _neg_log_prob(y).sum(dim=-1)

        main = torch.cuda.current_stream(y.device) if y.is_cuda else None
        forked = skip_support_check and main is not None and torch.cuda.is_current_stream_capturing()
        if forked:
            side = _side_stream(y.device)
            side.wait_stream(main)
            for operand in (y, per_batch_efficiency, pro_batch_mask_minibatch, *py_.values()):
                if isinstance(operand, torch.Tensor):
                    operand.record_stream(side)
            with torch.cuda.stream(side):
                reconst_loss_protein = protein_loss()
        if self.gene_likelihood == "zinb":
            reconst_loss_gene = (
                -ZeroInflatedNegativeBinomial(
                    mu=px_["rate"],
                    theta=px_["r"],
                    zi_logits=px_["dropout"],
                )
                .log_prob(x)
                .sum(dim=-1)
            )
        else:
            reconst_loss_gene = -NegativeBinomial(mu=px_["rate"], theta=px_["r"]).log_prob(x).sum(dim=-1)
        if forked:
            main.wait_stream(side)
            reconst_loss_protein.record_stream(main)
        else:
            reconst_loss_protein = protein_loss()

        return reconst_loss_gene, reconst_loss_protein

    def _loss_with_mc_samples(
        self,
        tensors: dict[str, torch.Tensor],
        inference_outputs: dict[str, torch.Tensor | dict],
        generative_outputs: dict[str, torch.Tensor | dict],
        pro_recons_weight: float,
        kl_weight: float,
        kl_branch: tuple | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Compute per-cell TOTALVAE terms when hierarchy outputs carry MC samples or sample masks."""
        qz = inference_outputs[MODULE_KEYS.QZ_KEY]
        ql = inference_outputs[MODULE_KEYS.QL_KEY]
        px_ = generative_outputs["px_"]
        py_ = generative_outputs["py_"]
        per_batch_efficiency = generative_outputs["per_batch_efficiency"]

        x = tensors[REGISTRY_KEYS.X_KEY]
        batch_index = tensors[REGISTRY_KEYS.BATCH_KEY]
        panel_index = tensors[self.panel_key]
        y = tensors[REGISTRY_KEYS.PROTEIN_EXP_KEY]

        if self.protein_batch_mask is not None:
            pro_batch_mask_minibatch = torch.zeros_like(y, dtype=torch.bool)
            for b in torch.unique(panel_index):
                b_indices = (panel_index == b).reshape(-1)
                pro_batch_mask_minibatch[b_indices] = torch.tensor(
                    self.protein_batch_mask[str(int(b.item()))].astype(bool),
                    device=y.device,
                )
        else:
            pro_batch_mask_minibatch = None

        sample_index = tensors.get(REGISTRY_KEYS.SAMPLE_KEY)
        cell_sample_mask = self._cell_protein_mask(sample_index)
        if cell_sample_mask is not None:
            if pro_batch_mask_minibatch is None:
                pro_batch_mask_minibatch = cell_sample_mask
            else:
                pro_batch_mask_minibatch = pro_batch_mask_minibatch & cell_sample_mask

        reconst_loss_gene, reconst_loss_protein = self.get_reconstruction_loss(
            x,
            y,
            px_,
            py_,
            pro_batch_mask_minibatch,
            per_batch_efficiency,
        )

        if not self.use_observed_lib_size:
            n_batch = self.library_log_means.shape[1]
            local_library_log_means = F.linear(
                F.one_hot(batch_index.squeeze(-1), n_batch).float(),
                self.library_log_means,
            )
            local_library_log_vars = F.linear(
                F.one_hot(batch_index.squeeze(-1), n_batch).float(),
                self.library_log_vars,
            )
            kl_div_l_gene = kl_divergence(
                ql,
                Normal(local_library_log_means, torch.sqrt(local_library_log_vars)),
            ).sum(dim=1)
        else:
            kl_div_l_gene = qz.loc.new_zeros(qz.loc.shape[:1] + qz.loc.shape[2:])

        if self.protein_noise_model == "ambient_isotype":
            kl_div_back_pro_full = torch.zeros_like(py_["back_alpha"])
        else:
            kl_div_back_pro_full = kl_divergence(
                Normal(py_["back_alpha"], py_["back_beta"]),
                inference_outputs["back_mean_prior"],
            )
        log_efficiency = per_batch_efficiency.log()
        eff_prior_mode = getattr(self, "efficiency_prior_mode", "independent")
        scale_global = bool(getattr(self, "scale_global_priors_by_n_obs", False))
        reg = getattr(self, "background_mixing_reg", 1e-3)
        lkl_protein_expressed = -reg * torch.distributions.Bernoulli(logits=py_["mixing"]).log_prob(
            torch.ones_like(py_["mixing"])
        )
        if self.protein_noise_model == "ambient_isotype":
            lkl_protein_expressed = lkl_protein_expressed * self.target_mask
        unstained_mask = tensors.get("unstained_mask")
        if unstained_mask is not None:
            unst_b = unstained_mask.reshape(-1).bool()
            while unst_b.ndim < lkl_protein_expressed.ndim - 1:
                unst_b = unst_b.unsqueeze(0)
            unst_b = unst_b.unsqueeze(-1)
            lkl_protein_expressed = torch.where(unst_b, torch.zeros_like(lkl_protein_expressed), lkl_protein_expressed)

        mask_b: torch.Tensor | None = None
        if pro_batch_mask_minibatch is not None:
            mask_b = pro_batch_mask_minibatch.bool()
            while mask_b.ndim < kl_div_back_pro_full.ndim:
                mask_b = mask_b.unsqueeze(0)
            kl_div_back_pro_full = torch.where(mask_b, kl_div_back_pro_full, torch.zeros_like(kl_div_back_pro_full))
            if self.protein_noise_model != "totalvi" or not self._all_proteins_measured:
                lkl_protein_expressed = torch.where(
                    mask_b, lkl_protein_expressed, torch.zeros_like(lkl_protein_expressed)
                )

        if eff_prior_mode == "hierarchical" and self.n_batch > 1:
            # Hierarchical Gaussian prior directly on log e_{bp}:
            # log e_{bp} | mu_{e,p} ~ N(mu_{e,p}, sigma_w^2), mu_{e,p} ~ N(0, 1^2) -> marginal var(mu) = 1 + sigma_w^2 / B.
            # Drops the LogNormal Jacobian so prior MAP mode is log e_{bp}^* = 0 (e_{bp}^* = 1) for every B.
            sigma_w = 0.5
            mu_var = 1.0 + (sigma_w**2) / float(self.n_batch)
            mu_e = self.log_per_batch_efficiency.mean(dim=1, keepdim=True).T  # (1, P)
            while mu_e.ndim < log_efficiency.ndim:
                mu_e = mu_e.unsqueeze(0)
            dev_term = 0.5 * ((log_efficiency - mu_e) / sigma_w).square() + math.log(sigma_w * math.sqrt(2.0 * math.pi))
            mean_term = 0.5 * mu_e.square() / mu_var + 0.5 * math.log(2.0 * math.pi * mu_var)
            if scale_global:
                n_obs_b = self._batch_obs_counts(batch_index)
                if n_obs_b is not None:
                    denom = n_obs_b.unsqueeze(-1)
                    while denom.ndim < log_efficiency.ndim:
                        denom = denom.unsqueeze(0)
                    n_obs_total = (
                        self.n_obs_per_sample.sum().clamp_min(1.0)
                        if self.n_obs_per_sample is not None
                        else (
                            self.n_obs_per_batch.sum().clamp_min(1.0)
                            if getattr(self, "n_obs_per_batch", None) is not None
                            else n_obs_b.max().clamp_min(1.0)
                        )
                    )
                    lkl_back_pro_full = dev_term / denom + mean_term / n_obs_total
                else:
                    lkl_back_pro_full = dev_term + mean_term / float(self.n_batch)
            else:
                lkl_back_pro_full = dev_term + mean_term / float(self.n_batch)
            if mask_b is not None:
                lkl_back_pro_full = torch.where(mask_b, lkl_back_pro_full, torch.zeros_like(lkl_back_pro_full))
        else:
            # Closed-form -log LogNormal(0, 1).log_prob(efficiency), bit-identical without host tensor allocs.
            lkl_back_pro_full = log_efficiency + (log_efficiency**2 / 2 + math.log(math.sqrt(2 * math.pi)))
            if mask_b is not None:
                lkl_back_pro_full = torch.where(mask_b, lkl_back_pro_full, torch.zeros_like(lkl_back_pro_full))
            if scale_global:
                n_obs_b = self._batch_obs_counts(batch_index)
                if n_obs_b is not None:
                    denom = n_obs_b.unsqueeze(-1)
                    while denom.ndim < lkl_back_pro_full.ndim:
                        denom = denom.unsqueeze(0)
                    lkl_back_pro_full = lkl_back_pro_full / denom
        kl_div_back_pro = (
            kl_div_back_pro_full.sum(dim=-1) + lkl_back_pro_full.sum(dim=-1) + lkl_protein_expressed.sum(dim=-1)
        )

        if reconst_loss_gene.ndim > 1:
            reconst_loss_gene = reconst_loss_gene.mean(dim=0)
        if reconst_loss_protein.ndim > 1:
            reconst_loss_protein = reconst_loss_protein.mean(dim=0)
        if kl_div_back_pro.ndim > 1:
            kl_div_back_pro = kl_div_back_pro.mean(dim=0)
        if kl_branch is None:
            nuisance_kl = self._nuisance_kl(inference_outputs, batch_index=tensors[REGISTRY_KEYS.BATCH_KEY])
        else:
            stream, nuisance_kl = kl_branch
            _join(stream, nuisance_kl)
        kl_div_back_pro = (
            kl_div_back_pro + nuisance_kl + self._nonspecific_isotype_penalty(tensors[REGISTRY_KEYS.BATCH_KEY])
        )
        reconst_losses = {
            "reconst_loss_gene": reconst_loss_gene,
            "reconst_loss_protein": reconst_loss_protein,
        }
        kl_local = {
            "kl_div_l_gene": kl_div_l_gene,
            "kl_div_back_pro": kl_div_back_pro,
        }
        extra_metrics = (
            {
                "z": inference_outputs[MODULE_KEYS.Z_KEY],
                "batch": tensors[REGISTRY_KEYS.BATCH_KEY],
                "labels": tensors[REGISTRY_KEYS.LABELS_KEY],
            }
            if self.extra_payload_autotune
            else {}
        )
        return reconst_losses, kl_local, extra_metrics

    @torch.inference_mode()
    def sample(self, tensors, n_samples=1):
        """Sample counts from the generative model, with the protein efficiency applied.

        The loss fits protein counts with means ``per_batch_efficiency * rate_back`` and
        ``per_batch_efficiency * rate_fore``. The inherited TOTALVAE.sample drops the
        factor, so its protein samples sit on a different scale from the fitted
        distribution (stock TOTALVI shares this). This override uses the fitted means.
        """
        from scvi.distributions import NegativeBinomial, NegativeBinomialMixture, ZeroInflatedNegativeBinomial

        _, generative_outputs = self.forward(
            tensors,
            inference_kwargs={"n_samples": n_samples},
            compute_loss=False,
        )
        px_ = generative_outputs["px_"]
        py_ = generative_outputs["py_"]
        efficiency = generative_outputs["per_batch_efficiency"]
        if self.gene_likelihood == "zinb":
            rna_dist = ZeroInflatedNegativeBinomial(mu=px_["rate"], theta=px_["r"], zi_logits=px_["dropout"])
        else:
            rna_dist = NegativeBinomial(mu=px_["rate"], theta=px_["r"])
        protein_dist = NegativeBinomialMixture(
            mu1=efficiency * py_["rate_back"],
            mu2=efficiency * py_["rate_fore"],
            theta1=py_["r"],
            mixture_logits=py_["mixing"],
        )
        return rna_dist.sample().cpu(), protein_dist.sample().cpu()

    def marginal_ll(self, *args, **kwargs):
        """Not defined for HDProVAE.

        The inherited TOTALVAE estimator scores ``z = u + eps`` under N(0, I) and
        evaluates ``q(u | x)`` at ``z``. That ignores the MoG/Vamp prior on ``u``
        and the ``eps`` terms, so the value is not an importance-sampled
        ``log p(x, y)`` for this model.
        """
        raise NotImplementedError(
            "HDProVI does not implement get_marginal_ll: the inherited TOTALVI "
            "estimator uses a N(0, I) prior on z and omits the u prior and eps "
            "terms, so it is not a valid marginal likelihood for this model. Use "
            "get_elbo or get_reconstruction_error for model comparison."
        )

    # ------------------------------------------------------------------
    # Loss: two-level KL (kl_u + kl_z)
    # ------------------------------------------------------------------

    def loss(
        self,
        tensors: dict[str, torch.Tensor],
        inference_outputs: dict[str, torch.Tensor | dict],
        generative_outputs: dict[str, torch.Tensor | dict],
        pro_recons_weight: float = 1.0,
        kl_weight: float = 1.0,
    ) -> LossOutput:
        r"""Extend TotalVI's loss with the second-level KL for the sample residual.

        TotalVI's existing ``kl_div_z`` term is repurposed as ``kl_u =
        KL(q_u \| p_u)`` where ``p_u`` is the configured prior (default: a
        learned mixture-of-Gaussians, see :attr:`u_prior_mixture`).  This
        method adds:

        .. math::
            kl_z = -\log p(\varepsilon) = -\log N(0,\; \exp(\text{pz\_scale}))(\varepsilon)

        and folds it into both ``loss`` and ``kl_local["kl_div_z"]``.

        The ``LogNormal(0, 1)`` prior on the batch-protein efficiency is applied per cell, as
        in stock TotalVI. Each cell adds ``-log p(efficiency)`` for its batch, so the shared
        parameter's prior weight grows with the batch's cell count.
        """
        has_sample_mask = not self._all_proteins_measured
        use_custom_loss = (
            inference_outputs[MODULE_KEYS.Z_KEY].ndim > 2
            or self.protein_noise_model != "totalvi"
            or has_sample_mask
            or getattr(self, "efficiency_prior_mode", "independent") != "independent"
            or getattr(self, "scale_global_priors_by_n_obs", False)
            or "unstained_mask" in tensors
        )
        kl_forked = None
        if "eps" in inference_outputs and use_custom_loss:
            kl_side = self._capture_kl_stream(tensors[REGISTRY_KEYS.X_KEY])
            kl_branch = None
            if kl_side is not None:
                kl_side.wait_stream(torch.cuda.current_stream(kl_side.device))
                _record_tensors(kl_side, inference_outputs, tensors)
                with torch.cuda.stream(kl_side):
                    kl_forked = self._two_level_kl(tensors, inference_outputs)
                    nuisance_kl = self._nuisance_kl(inference_outputs, batch_index=tensors[REGISTRY_KEYS.BATCH_KEY])
                kl_branch = (kl_side, nuisance_kl)
            reconst_losses, kl_local, extra_metrics = self._loss_with_mc_samples(
                tensors,
                inference_outputs,
                generative_outputs,
                pro_recons_weight,
                kl_weight,
                kl_branch=kl_branch,
            )
        else:
            loss_out = super().loss(
                tensors,
                inference_outputs,
                generative_outputs,
                pro_recons_weight,
                kl_weight,
            )
            reconst_losses = loss_out.reconstruction_loss
            kl_local = loss_out.kl_local
            extra_metrics = loss_out.extra_metrics

        protein_weight = kl_weight if self.anneal_protein_likelihood else 1.0
        w_pro = self.protein_likelihood_weight
        if "eps" not in inference_outputs:
            # Hierarchy not built (n_sample=0 placeholder). The parent loss annealed the
            # protein term with kl_weight; add the rest back when it should not.
            if not self.anneal_protein_likelihood:
                loss_out.loss = loss_out.loss + (1 - kl_weight) * pro_recons_weight * (
                    loss_out.reconstruction_loss["reconst_loss_protein"].mean()
                )
            if w_pro != 1.0:
                loss_out.loss = loss_out.loss + (w_pro - 1.0) * (
                    protein_weight * pro_recons_weight * loss_out.reconstruction_loss["reconst_loss_protein"].mean()
                    + kl_weight * loss_out.kl_local["kl_div_back_pro"].mean()
                )
            return loss_out

        if kl_forked is None:
            kl_u, kl_z = self._two_level_kl(tensors, inference_outputs)
        else:
            kl_u, kl_z = kl_forked
            _join(kl_side, kl_u, kl_z)

        # Update kl_local: kl_div_z now = kl_u_weight*kl_u + kl_z_weight*kl_z
        kl_local = dict(kl_local)
        kl_local["kl_div_z"] = self.kl_u_weight * kl_u + self.kl_z_weight * kl_z
        if self._scale_observations and self.n_obs_per_sample is not None:
            sample_index = tensors[REGISTRY_KEYS.SAMPLE_KEY].to(torch.int64).flatten()
            prefactors = self.n_obs_per_sample[sample_index]  # (batch,)
            per_cell = (
                reconst_losses["reconst_loss_gene"]
                + protein_weight * pro_recons_weight * w_pro * reconst_losses["reconst_loss_protein"]
                + kl_weight * kl_local["kl_div_z"]
                + kl_local["kl_div_l_gene"]
                + kl_weight * w_pro * kl_local["kl_div_back_pro"]
            )
            if self.hierarchy_mode == "centered_v2":
                weights = self.n_obs_per_sample.sum() / (self._n_sample * prefactors)
                loss = (per_cell * weights).mean()
            else:
                loss = (per_cell / prefactors).mean()
        else:
            if self._scale_observations:
                import warnings

                warnings.warn(
                    "scale_observations=True but n_obs_per_sample is None "
                    "(buffer was not restored after load). "
                    "Call _setup_hierarchy(n_obs_per_sample=...) to restore weighting.",
                    UserWarning,
                    stacklevel=2,
                )
            loss = (
                reconst_losses["reconst_loss_gene"]
                + protein_weight * pro_recons_weight * w_pro * reconst_losses["reconst_loss_protein"]
                + kl_weight * kl_local["kl_div_z"]
                + kl_local["kl_div_l_gene"]
                + kl_weight * w_pro * kl_local["kl_div_back_pro"]
            ).mean()

        if self.u_invariance_weight > 0 and self.training:
            u_pen = self.u_invariance_penalty(tensors, inference_outputs)
            loss = loss + self.u_invariance_weight * u_pen
            extra_metrics["u_invariance"] = u_pen.detach()

        eps_dist = inference_outputs.get("eps_dist")
        if eps_dist is not None:
            eps = eps_dist.loc
            z = inference_outputs["z_base"] + eps
        else:
            eps, z = inference_outputs["eps"], inference_outputs[MODULE_KEYS.Z_KEY]
        if eps.ndim == 3:
            eps, z = eps[0], z[0]
        if eps.shape[0] >= 2:
            deferred = self._deferred_stream(eps)
            if deferred is None:
                extra_metrics.update(residual_collapse_metrics(eps, z))
            else:
                main = torch.cuda.current_stream(eps.device)
                eps.record_stream(deferred)
                z.record_stream(deferred)
                with torch.cuda.stream(deferred):
                    collapse = residual_collapse_metrics(eps, z)
                for value in collapse.values():
                    value.record_stream(main)
                extra_metrics.update(collapse)

        if self._scale_observations and self.n_obs_per_sample is not None:
            extra_metrics["donor_balanced_loss"] = loss.detach()
        return LossOutput(
            loss=loss,
            reconstruction_loss=reconst_losses,
            kl_local=kl_local,
            extra_metrics=extra_metrics,
        )

    def _deferred_stream(self, x: torch.Tensor) -> torch.cuda.Stream | None:
        """A side stream forked from the capture stream, joined by the training plan after backward."""
        joins = self._deferred_joins
        if joins is None or not x.is_cuda or not torch.cuda.is_current_stream_capturing():
            return None
        stream = _deferred_side_stream(x.device)
        stream.wait_stream(torch.cuda.current_stream(x.device))
        if stream not in joins:
            joins.append(stream)
        return stream

    def _capture_kl_stream(self, x: torch.Tensor) -> torch.cuda.Stream | None:
        """The KL branch's side stream while a CUDA graph is captured, else ``None``."""
        if x.is_cuda and getattr(self, "u_prior_type", "mog") != "vamp" and torch.cuda.is_current_stream_capturing():
            return _kl_stream(x.device)
        return None

    def _two_level_kl(
        self,
        tensors: dict[str, torch.Tensor],
        inference_outputs: dict[str, torch.Tensor | dict],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-cell ``(kl_u, kl_z)`` of :meth:`loss`."""
        label_index = tensors[REGISTRY_KEYS.LABELS_KEY]
        kl_u = self.kl_u(
            inference_outputs.get("qu", inference_outputs[MODULE_KEYS.QZ_KEY]),
            inference_outputs["u"],
            label_index,
        )

        if self.z_u_prior:
            eps_scale = torch.exp(self.pz_scale.clamp(min=-4.0))
            peps = Normal(eps_scale.new_zeros(()), eps_scale)
            if self.hierarchy_mode == "centered_v2" and self.residual_prior_mode == "factual":
                kl_z = -peps.log_prob(inference_outputs["eps"]).sum(dim=-1)
                if kl_z.ndim > 1:
                    kl_z = kl_z.mean(dim=0)
            elif self.hierarchy_mode == "centered_v2":
                eps_raw_all = inference_outputs["eps_raw_all"]
                sample_dim = 1 if eps_raw_all.ndim == 3 else 2
                kl_z = -peps.log_prob(eps_raw_all).sum(dim=-1).mean(dim=sample_dim)
                if kl_z.ndim > 1:
                    kl_z = kl_z.mean(dim=0)
            else:
                eps = inference_outputs["eps"]
                eps_dist = inference_outputs.get("eps_dist")
                if eps_dist is not None:
                    kl_z = kl_divergence(eps_dist, peps).sum(dim=-1)
                else:
                    kl_z = -peps.log_prob(eps).sum(dim=-1)
                if kl_z.ndim > 1:
                    kl_z = kl_z.mean(dim=0)
        else:
            kl_z = torch.zeros_like(kl_u)

        return kl_u, kl_z

    def u_invariance_penalty(
        self,
        tensors: dict[str, torch.Tensor],
        inference_outputs: dict[str, torch.Tensor | dict],
    ) -> torch.Tensor:
        r"""Counterfactual re-encoding penalty that makes ``u`` sample-invariant.

        Under the generative model ``x = f(z_base(u) + eps(u, s))``, ``u`` does not depend on the
        sample, so two decodes of the same ``u`` under different samples should map back to the
        same ``u``. For each cell, with ``s`` its own sample and ``s'`` drawn uniformly,

        .. math::
            P = \operatorname{mean}_i \lVert \mu_u(\bar x(u_i, s'_i)) - \mu_u(\bar x(u_i, s_i))\rVert^2

        where :math:`\bar x` are the deterministic RNA and protein means. Both decodes run
        without gradients, so only the (sample-blind) ``u`` encoder is trained by ``P``; ``eps``
        cannot shrink to satisfy it. Comparing two decoded means avoids a noisy-count versus
        denoised-mean input mismatch.
        """
        u = inference_outputs["u"]
        if u.ndim != 2:
            raise ValueError("u_invariance_penalty supports a single posterior draw only.")
        x = tensors[REGISTRY_KEYS.X_KEY]
        batch_index = tensors[REGISTRY_KEYS.BATCH_KEY]
        sample_index = tensors[REGISTRY_KEYS.SAMPLE_KEY].to(torch.int64)
        cont_covs = tensors.get(REGISTRY_KEYS.CONT_COVS_KEY)
        cat_covs = tensors.get(REGISTRY_KEYS.CAT_COVS_KEY)
        library = x.sum(dim=-1, keepdim=True)
        n_sample = int(self._n_sample)
        if self.u_invariance_mode == "dropout_consistency":
            # Ablation: same sample twice, decoder and eps net in train mode, so the penalty
            # is pure dropout-noise consistency (the behaviour of the first prototype).
            cf_sample = sample_index
            eval_decodes = False
        else:
            # Another sample for every cell (never the own one), deterministic decodes.
            offset = torch.randint(1, max(n_sample, 2), sample_index.shape, device=sample_index.device)
            cf_sample = (sample_index + offset) % n_sample
            eval_decodes = True
        u_detached = u.detach()
        nets = (self.decoder, self.qz)
        was_training = [net.training for net in nets]
        if eval_decodes:
            # Eval mode: no dropout masks and no BatchNorm running-stat updates.
            for net in nets:
                net.eval()
        try:
            decoded = []
            for s in (sample_index, cf_sample):
                with torch.no_grad():
                    z_base, eps, _ = self.qz(u_detached, s, deterministic=True)
                dec = self._deterministic_decoder_parameters(
                    z_base + eps, library, batch_index, cont_covs=cont_covs, cat_covs=cat_covs
                )
                # Clone out of inference mode so the encoder pass below can be differentiated.
                decoded.append((dec["rna_rate"].clone(), dec["protein_total_mean"].clone()))
        finally:
            for net, flag in zip(nets, was_training, strict=True):
                net.train(flag)
        qu_batch_index = batch_index if self.qu_encode_covariates else None
        means = [
            self.qu(
                rna,
                protein,
                sample_index,
                batch_index=qu_batch_index,
                cont_covs=cont_covs if self.qu_encode_covariates else None,
                cat_covs=cat_covs if self.qu_encode_covariates else None,
            ).loc
            for rna, protein in decoded
        ]
        return (means[1] - means[0]).square().sum(dim=-1).mean()

    # ------------------------------------------------------------------
    # ADR-0011: ambient- and isotype-aware protein noise model (opt-in)
    # ------------------------------------------------------------------

    def configure_protein_noise(
        self,
        protein_noise_model: str = "totalvi",
        protein_background_source: str = "z",
        ambient_profile: np.ndarray | None = None,
        isotype_mask: np.ndarray | None = None,
        ambient_burden_prior: tuple[float, float] = (0.0, 2.0),
        n_nuisance: int = 1,
        background_mixing_reg: float = 1e-3,
        nonspecific_nonnegative: bool = False,
        nonspecific_isotype_reg: float = 0.0,
        nuisance_ortho_reg: float | None = None,
        *,
        ambient_efficiency: str = "scaled",
        sample_ambient_rates: np.ndarray | None = None,
        sample_ambient_log_scale: np.ndarray | None = None,
        batch_ambient_log_scale: np.ndarray | None = None,
        sample_protein_mask: np.ndarray | None = None,
        feature_digest: str | None = None,
    ) -> None:
        """Switch on an opt-in protein noise model.

        ``"totalvi"`` keeps the stock mixture. ``"ambient"`` adds the free-ambient
        term ``A = c * a`` to both mixture means. ``"ambient_isotype"`` replaces the
        decoded background with ``A + N(h)``, fits isotype controls with background
        only, and drops the totalVI background prior. ``protein_background_source=
        "z_base"`` decodes the background from ``z_base(u)`` so a sample switch does
        not move it.
        """
        if protein_noise_model not in {"totalvi", "ambient", "ambient_isotype"}:
            raise ValueError("protein_noise_model must be 'totalvi', 'ambient' or 'ambient_isotype'.")
        if protein_background_source not in {"z", "z_base"}:
            raise ValueError("protein_background_source must be 'z' or 'z_base'.")
        non_default = protein_noise_model != "totalvi" or protein_background_source != "z"
        if non_default and self.u_invariance_weight > 0:
            raise ValueError("u_invariance_weight > 0 is only supported with the default protein model.")
        if protein_noise_model == "totalvi" and background_mixing_reg != 1e-3:
            raise ValueError("background_mixing_reg applies to the opt-in protein noise models only.")
        # A negative weight lets -reg * log(pi) fall without bound as pi -> 0.
        if not (np.isfinite(background_mixing_reg) and background_mixing_reg >= 0):
            raise ValueError("background_mixing_reg must be finite and >= 0.")
        if isinstance(n_nuisance, bool) or int(n_nuisance) != n_nuisance or n_nuisance < 1:
            raise ValueError("n_nuisance must be a positive whole number.")
        if not (np.isfinite(nonspecific_isotype_reg) and nonspecific_isotype_reg >= 0):
            raise ValueError("nonspecific_isotype_reg must be finite and >= 0.")
        if nuisance_ortho_reg is None:
            resolved_ortho = 1e-2 if int(n_nuisance) > 1 else 0.0
        else:
            if (
                isinstance(nuisance_ortho_reg, bool)
                or not np.isfinite(nuisance_ortho_reg)
                or float(nuisance_ortho_reg) < 0.0
            ):
                raise ValueError("nuisance_ortho_reg must be None or finite and >= 0.")
            resolved_ortho = float(nuisance_ortho_reg)
        self.background_mixing_reg = float(background_mixing_reg)
        self.nonspecific_nonnegative = bool(nonspecific_nonnegative)
        self.nonspecific_isotype_reg = float(nonspecific_isotype_reg)
        self.nuisance_ortho_reg = resolved_ortho
        if ambient_efficiency not in {"observed", "scaled"}:
            raise ValueError(f"ambient_efficiency must be 'observed' or 'scaled'; got {ambient_efficiency!r}.")
        self.ambient_efficiency = ambient_efficiency
        P = self.n_input_proteins
        self.protein_noise_model = protein_noise_model
        self.protein_background_source = protein_background_source
        if feature_digest is not None:
            self.feature_digest = str(feature_digest)

        n_samp = max(int(self._n_sample or 1), 1)
        if sample_protein_mask is not None:
            sp_mask = np.asarray(sample_protein_mask, dtype=bool)
            if sp_mask.shape != (n_samp, P):
                raise ValueError(f"sample_protein_mask has shape {sp_mask.shape}; expected ({n_samp}, {P}).")
            self.register_buffer("sample_protein_mask", torch.as_tensor(sp_mask, dtype=torch.bool), persistent=False)

        if isotype_mask is not None:
            iso_bool = np.asarray(isotype_mask, dtype=bool)
            if iso_bool.shape == (P,):
                self.register_buffer("isotype_mask", torch.as_tensor(iso_bool, dtype=torch.bool), persistent=False)

        if protein_noise_model != "totalvi":
            if sample_ambient_rates is not None:
                rates = np.asarray(sample_ambient_rates, dtype=np.float32)
                if rates.ndim != 2 or rates.shape != (n_samp, P) or not np.all(np.isfinite(rates)) or rates.min() < 0:
                    raise ValueError(
                        f"sample_ambient_rates must be finite, non-negative with shape ({n_samp}, {P}); "
                        f"got {rates.shape}."
                    )
                if not np.all(rates.sum(axis=1) > 0):
                    raise ValueError("sample_ambient_rates needs a positive row sum for every sample.")
                rates = rates / rates.sum(axis=1, keepdims=True)
                self.register_buffer("sample_ambient_rates", torch.as_tensor(rates), persistent=False)
                if sample_ambient_log_scale is not None:
                    log_sc = np.asarray(sample_ambient_log_scale, dtype=np.float32).reshape(-1)
                    if log_sc.shape != (n_samp,) or not np.all(np.isfinite(log_sc)):
                        raise ValueError(f"sample_ambient_log_scale must be finite with shape ({n_samp},).")
                    self.register_buffer("sample_ambient_log_scale", torch.as_tensor(log_sc), persistent=False)
                else:
                    self.register_buffer(
                        "sample_ambient_log_scale", torch.zeros(n_samp, dtype=torch.float32), persistent=False
                    )
                self.register_buffer("ambient_profile", torch.tensor(rates))  # a copy, not shared memory
                self.ambient_indexing = "sample"
            else:
                if ambient_profile is None:
                    raise ValueError(f"protein_noise_model={protein_noise_model!r} needs an ambient profile.")
                profile = np.atleast_2d(np.asarray(ambient_profile, dtype=np.float32))
                if profile.shape[1] != P or not np.all(np.isfinite(profile)) or profile.min() < 0:
                    raise ValueError("ambient_profile must be finite, non-negative, with one column per protein.")
                if profile.shape[0] not in {1, self.n_batch}:
                    raise ValueError("ambient_profile needs one pooled row or one row per batch.")
                if not np.all(profile.sum(axis=1) > 0):
                    raise ValueError(
                        "ambient_profile needs a positive row sum for every row; an all-zero row has no composition."
                    )
                profile = profile / profile.sum(axis=1, keepdims=True)
                self.register_buffer("ambient_profile", torch.as_tensor(profile))
                self.ambient_indexing = "batch"
                if batch_ambient_log_scale is not None:
                    b_log_sc = np.asarray(batch_ambient_log_scale, dtype=np.float32).reshape(-1)
                    if b_log_sc.shape != (profile.shape[0],) or not np.all(np.isfinite(b_log_sc)):
                        raise ValueError(
                            f"batch_ambient_log_scale must be finite with shape ({profile.shape[0]},); "
                            f"got {b_log_sc.shape}."
                        )
                    self.register_buffer("batch_ambient_log_scale", torch.as_tensor(b_log_sc), persistent=False)
                else:
                    self.register_buffer(
                        "batch_ambient_log_scale", torch.zeros(profile.shape[0], dtype=torch.float32), persistent=False
                    )
                if profile.shape[0] == 1:
                    expanded = np.repeat(profile, n_samp, axis=0)
                    self.register_buffer("sample_ambient_rates", torch.as_tensor(expanded), persistent=False)
            loc, scale = ambient_burden_prior
            if not (np.isfinite(loc) and np.isfinite(scale) and scale > 0):
                raise ValueError("ambient_burden_prior must be a finite (loc, scale) with scale > 0.")
            self.ambient_burden_prior_loc = float(loc)
            self.ambient_burden_prior_scale = float(scale)
            n_iso = 0
            target = np.ones(P, dtype=np.float32)
            if protein_noise_model == "ambient_isotype":
                mask = np.zeros(P, dtype=bool) if isotype_mask is None else np.asarray(isotype_mask, dtype=bool)
                if mask.shape != (P,) or not mask.any():
                    # C11: fail closed, never invent controls.
                    raise ValueError(
                        "protein_noise_model='ambient_isotype' needs at least one isotype control in isotype_names. "
                        "Pass protein_noise_model='totalvi' to fit without controls."
                    )
                n_iso = int(mask.sum())
                if int(n_nuisance) > 1 and n_iso < 4:
                    import warnings

                    warnings.warn(
                        f"n_nuisance={int(n_nuisance)} with only {n_iso} isotype control(s) is weakly identified; "
                        "provide >= 4 distinct isotype subclasses (e.g. IgG1/IgG2a/IgG2b/IgM) or use n_nuisance=1.",
                        UserWarning,
                        stacklevel=2,
                    )
                target = (~mask).astype(np.float32)
                self.register_buffer("isotype_index", torch.as_tensor(np.flatnonzero(mask), dtype=torch.long))
                self.register_buffer("isotype_mask", torch.as_tensor(mask, dtype=torch.bool), persistent=False)
                self.nuisance_eta = nn.Parameter(torch.zeros(max(self.n_batch, 1), P))
                init_lam = math.log(math.expm1(0.1)) if self.nonspecific_nonnegative else 0.1
                lam_init = torch.full((int(n_nuisance), P), init_lam, dtype=torch.float32)
                if int(n_nuisance) > 1:
                    # Break exact row symmetry so cosine orthogonality gradients are non-zero at step 0.
                    k_idx = torch.arange(1, int(n_nuisance) + 1, dtype=torch.float32).unsqueeze(1)
                    p_idx = (torch.arange(P, dtype=torch.float32) + 0.5).unsqueeze(0)
                    lam_init = lam_init + 0.05 * torch.cos(math.pi * k_idx * p_idx / max(float(P), 1.0))
                self.nuisance_lambda = nn.Parameter(lam_init)
            self.register_buffer("target_mask", torch.as_tensor(target))
            self.nuisance_encoder = AmbientNuisanceEncoder(P, n_isotypes=n_iso, n_nuisance=int(n_nuisance))

    def _effective_nuisance_lambda(self) -> torch.Tensor:
        if getattr(self, "nonspecific_nonnegative", False):
            return F.softplus(self.nuisance_lambda)
        return self.nuisance_lambda

    def _batch_obs_counts(self, batch_index: torch.Tensor) -> torch.Tensor | None:
        n_obs_batch = getattr(self, "n_obs_per_batch", None)
        if n_obs_batch is not None:
            b_idx = batch_index.reshape(-1).to(torch.long).clamp(0, n_obs_batch.shape[0] - 1)
            return n_obs_batch[b_idx].clamp_min(1.0)
        if self.n_obs_per_sample is not None:
            return self.n_obs_per_sample.sum().clamp_min(1.0).expand(batch_index.reshape(-1).shape[0])
        return None

    def _nonspecific_isotype_penalty(self, batch_index: torch.Tensor) -> torch.Tensor | float:
        if getattr(self, "protein_noise_model", "totalvi") != "ambient_isotype":
            return 0.0
        reg = float(getattr(self, "nonspecific_isotype_reg", 0.0))
        ortho_reg = float(getattr(self, "nuisance_ortho_reg", 0.0))
        total_pen: torch.Tensor | float = 0.0
        lam = self._effective_nuisance_lambda()
        if ortho_reg > 0.0 and lam.shape[0] > 1:
            row_norm = lam / lam.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            gram = row_norm @ row_norm.T
            off_diag = gram - torch.diag_embed(torch.diagonal(gram))
            # Unit-bounded cosine Gram penalty stays O(1) and is not divided by n_obs_total.
            ortho_pen = ortho_reg * off_diag.square().sum()
            total_pen = total_pen + ortho_pen
        if reg <= 0.0:
            return total_pen
        iso_idx = self.isotype_index
        target_mask = self.target_mask
        n_target = target_mask.sum().clamp_min(1.0)
        eta_b = self.nuisance_eta[batch_index.reshape(-1).to(torch.long)]
        eta_iso_mean = eta_b.index_select(-1, iso_idx).mean(dim=-1, keepdim=True).detach()
        # One-sided upper bound: prevents target nonspecific intercept from exceeding the
        # isotype background floor (stealing native signal) without pulling low-count markers up.
        eta_pen = ((F.relu(eta_b - eta_iso_mean) ** 2) * target_mask).sum(dim=-1) / n_target
        lam_iso_mean = lam.index_select(-1, iso_idx).mean(dim=-1, keepdim=True).detach()
        lam_pen = ((F.relu(lam - lam_iso_mean) ** 2) * target_mask).sum() / (n_target * lam.shape[0])
        if getattr(self, "scale_global_priors_by_n_obs", False):
            n_obs_b = self._batch_obs_counts(batch_index)
            if n_obs_b is not None:
                eta_pen = eta_pen / n_obs_b
            n_obs_total = (
                self.n_obs_per_sample.sum().clamp_min(1.0)
                if self.n_obs_per_sample is not None
                else (
                    self.n_obs_per_batch.sum().clamp_min(1.0)
                    if getattr(self, "n_obs_per_batch", None) is not None
                    else None
                )
            )
            if n_obs_total is not None:
                lam_pen = lam_pen / n_obs_total
        return total_pen + reg * (eta_pen + lam_pen)

    def _context_rows(self, table: torch.Tensor, batch_index: torch.Tensor | None) -> torch.Tensor:
        if table.shape[0] == 1 or batch_index is None:
            return table[0]
        return table[batch_index.reshape(-1).to(torch.long)]

    def ambient_composition(self) -> torch.Tensor:
        """Ambient composition table ``(rows, proteins)``: the fixed profile."""
        return self.ambient_profile

    def _nuisance_kl(self, inference_outputs, batch_index: torch.Tensor | None = None) -> torch.Tensor | float:
        if getattr(self, "protein_noise_model", "totalvi") == "totalvi":
            return 0.0
        qc = inference_outputs["qc"]
        prior_loc = torch.full_like(qc.loc, self.ambient_burden_prior_loc)
        batch_log_scale = getattr(self, "batch_ambient_log_scale", None)
        if batch_log_scale is not None and getattr(self, "ambient_indexing", "batch") == "batch":
            b_offset = self._context_rows(batch_log_scale.unsqueeze(-1), batch_index)
            prior_loc = prior_loc + b_offset
        prior_c = Normal(
            prior_loc,
            torch.full_like(qc.scale, self.ambient_burden_prior_scale),
        )
        kl = kl_divergence(qc, prior_c).sum(dim=-1)
        cell_mask = inference_outputs.get("cell_protein_mask")
        if cell_mask is not None:
            has_prot = cell_mask.any(dim=-1)
            kl = torch.where(has_prot, kl, torch.zeros_like(kl))
        qh = inference_outputs.get("qh")
        if qh is not None:
            kl_h = kl_divergence(qh, Normal(torch.zeros_like(qh.loc), torch.ones_like(qh.scale))).sum(dim=-1)
            iso_idx = getattr(self, "isotype_index", None)
            if cell_mask is not None and iso_idx is not None:
                has_iso = cell_mask[..., iso_idx].any(dim=-1)
                kl_h = torch.where(has_iso, kl_h, torch.zeros_like(kl_h))
            kl = kl + kl_h
        return kl

    def _require_default_protein_model(self, what: str) -> None:
        if (
            getattr(self, "protein_noise_model", "totalvi") != "totalvi"
            or getattr(self, "protein_background_source", "z") != "z"
        ):
            raise NotImplementedError(f"{what} is not implemented for the opt-in protein noise models yet.")

    def _get_generative_input(self, tensors, inference_outputs):
        base = super()._get_generative_input(tensors, inference_outputs)
        if "unstained_mask" in tensors:
            base["unstained_mask"] = tensors["unstained_mask"]
        if (
            getattr(self, "protein_background_source", "z") == "z_base"
            or getattr(self, "protein_noise_model", "totalvi") != "totalvi"
        ):
            base["z_base"] = inference_outputs.get("z_base")
            base["log_c"] = inference_outputs.get("log_c")
            base["h"] = inference_outputs.get("h")
            if REGISTRY_KEYS.SAMPLE_KEY in tensors:
                base["sample_index"] = tensors[REGISTRY_KEYS.SAMPLE_KEY]
        return base

    def _snapshot_background_bn(self):
        """Copy the BatchNorm buffers of the protein background decoder."""
        return [
            (m, {k: getattr(m, k).detach().clone() for k in ("running_mean", "running_var", "num_batches_tracked")})
            for m in self.decoder.py_back_decoder.modules()
            if isinstance(m, nn.modules.batchnorm._BatchNorm) and m.track_running_stats
        ]

    def _background_head(self, z_base, batch_index, cont_covs, cat_covs, transform_batch):
        """Protein background parameters at ``z_base``; runs only the background head.

        Mirrors ``TOTALVAE.generative`` and ``DecoderTOTALVI.forward`` for ``back_alpha``,
        ``back_beta`` and ``rate_back``, without running the RNA and other protein heads.
        """
        if cont_covs is None:
            decoder_input = z_base
        elif z_base.dim() != cont_covs.dim():
            decoder_input = torch.cat([z_base, cont_covs.unsqueeze(0).expand(z_base.size(0), -1, -1)], dim=-1)
        else:
            decoder_input = torch.cat([z_base, cont_covs], dim=-1)
        categorical_input = torch.split(cat_covs, 1, dim=1) if cat_covs is not None else ()
        if transform_batch is not None:
            batch_index = torch.ones_like(batch_index) * transform_batch
        dec = self.decoder
        cat_list = (batch_index, *categorical_input)
        back = dec.py_back_decoder(decoder_input, *cat_list)
        back_cat_z = torch.cat([back, decoder_input], dim=-1)
        alpha = dec.py_back_mean_log_alpha(back_cat_z, *cat_list)
        beta = dec.activation_function_bg(dec.py_back_mean_log_beta(back_cat_z, *cat_list)) + 1e-8
        rate_back = torch.exp(Normal(alpha, beta).rsample())
        return {"back_alpha": alpha, "back_beta": beta, "rate_back": rate_back}

    @auto_move_data
    def generative(
        self,
        z,
        library_gene,
        batch_index,
        label,
        cont_covs=None,
        cat_covs=None,
        size_factor=None,
        transform_batch=None,
        z_base=None,
        log_c=None,
        h=None,
        sample_index=None,
        unstained_mask=None,
    ):
        """TOTALVAE generative step, extended by the opt-in protein model."""
        mode = getattr(self, "protein_noise_model", "totalvi")
        source = getattr(self, "protein_background_source", "z")
        # With source "z_base" the z pass's background BatchNorm update is dropped, so that head
        # advances once, on z_base (see ``_background_head``).
        bn_state = self._snapshot_background_bn() if source == "z_base" and self.training else None
        # ambient_isotype replaces rate_back and rate_fore below, and an NB loss reads neither
        # the zero-inflation head nor py_["scale"], so a training step lets the decoder skip them.
        self.decoder.skip_unread = mode == "ambient_isotype" and self.gene_likelihood == "nb"
        try:
            out = super().generative(
                z, library_gene, batch_index, label, cont_covs, cat_covs, size_factor, transform_batch
            )
        finally:
            self.decoder.skip_unread = False
        if bn_state is not None:
            for bn, saved in bn_state:
                for name, value in saved.items():
                    getattr(bn, name).copy_(value)
        # Smooth dispersion floor: theta_g = floor + exp(px_r) > floor with non-zero gradient everywhere,
        # consistent across training loss, get_rna_posterior(), and posterior predictive sampling.
        rna_floor = getattr(self, "rna_dispersion_floor", None)
        if rna_floor is not None:
            out["px_"]["r"] = out["px_"]["r"] + rna_floor
        py_ = out["py_"]
        margin = float(getattr(self, "fore_scale_min_margin", 0.0))
        if margin > 0.0:
            py_["fore_scale"] = py_["fore_scale"] + margin
        if mode == "totalvi" and source == "z":
            if margin > 0.0 or unstained_mask is not None:
                eff = out["per_batch_efficiency"]
                py_["rate_fore"] = py_["rate_back"] * py_["fore_scale"]
                if unstained_mask is not None:
                    unst = unstained_mask.reshape(-1).bool()
                    unst = unst.view(1, -1, 1) if py_["rate_fore"].ndim == 3 else unst.view(-1, 1)
                    py_["rate_fore"] = torch.where(unst, py_["rate_back"], py_["rate_fore"])
                out["py_norm_"] = {**py_, "rate_back": eff * py_["rate_back"], "rate_fore": eff * py_["rate_fore"]}
            return out
        if source == "z_base":
            if z_base is None:
                raise NotImplementedError("protein_background_source='z_base' needs z_base from inference.")
            if z_base.ndim < z.ndim:
                z_base = z_base.expand_as(z)
            py_.update(self._background_head(z_base, batch_index, cont_covs, cat_covs, transform_batch))
        fore_scale = py_["fore_scale"]
        back_mean = torch.exp(py_["back_alpha"] + 0.5 * py_["back_beta"].square())
        b_idx = batch_index if transform_batch is None else torch.full_like(batch_index, int(transform_batch))
        zeros = torch.zeros_like(fore_scale)
        unst: torch.Tensor | None = None
        if unstained_mask is not None:
            unst_raw = unstained_mask.reshape(-1).bool()
            unst = unst_raw.view(1, -1, 1) if fore_scale.ndim == 3 else unst_raw.view(-1, 1)
        if mode == "totalvi":
            py_["rate_fore"] = py_["rate_back"] * fore_scale
            ambient, nonspecific, native = zeros, back_mean, back_mean * (fore_scale - 1.0)
            if unst is not None:
                native = torch.where(unst, zeros, native)
                py_["rate_fore"] = torch.where(unst, py_["rate_back"], py_["rate_fore"])
        else:
            if log_c is None:
                raise NotImplementedError(f"protein_noise_model={mode!r} needs the ambient burden from inference.")
            if getattr(self, "ambient_indexing", "batch") == "sample":
                amb_rows = self._context_rows(self.sample_ambient_rates, sample_index)
                s_idx_amb = sample_index.reshape(-1).to(torch.long)
                amb_log_scale = self.sample_ambient_log_scale[s_idx_amb].unsqueeze(-1)
                if log_c.ndim > amb_log_scale.ndim:
                    amb_log_scale = amb_log_scale.unsqueeze(0)
                amb_scale = torch.exp((log_c + amb_log_scale).clamp(max=20.0))
                ambient = torch.where(amb_rows > 0, amb_scale * amb_rows, zeros)
            else:
                amb_rows = self._context_rows(self.ambient_composition(), b_idx)
                amb_scale = torch.exp(log_c.clamp(max=20.0))
                ambient = torch.where(amb_rows > 0, amb_scale * amb_rows, zeros)
            if getattr(self, "ambient_efficiency", "scaled") == "observed":
                # The empty-droplet anchor is in observed counts, which already carry the capture
                # efficiency; dividing here makes efficiency * rate leave the ambient term unscaled.
                ambient = ambient / out["per_batch_efficiency"]
            if mode == "ambient":
                raw_back = py_["rate_back"]
                py_["rate_back"] = ambient + raw_back
                py_["rate_fore"] = ambient + raw_back * fore_scale
                nonspecific, native = back_mean, back_mean * (fore_scale - 1.0)
                if unst is not None:
                    native = torch.where(unst, zeros, native)
                    py_["rate_fore"] = torch.where(unst, py_["rate_back"], py_["rate_fore"])
            else:
                if h is None:
                    raise NotImplementedError("protein_noise_model='ambient_isotype' needs h from inference.")
                eta = self.nuisance_eta[b_idx.reshape(-1).to(torch.long)]
                nonspecific = F.softplus(eta + h @ self._effective_nuisance_lambda())
                if sample_index is not None and hasattr(self, "sample_protein_mask") and hasattr(self, "isotype_mask"):
                    s_idx = sample_index.reshape(-1).to(torch.long)
                    s_mask = self.sample_protein_mask[s_idx]
                    has_iso = (s_mask & self.isotype_mask.unsqueeze(0)).any(dim=-1, keepdim=True)
                    has_any_prot = s_mask.any(dim=-1, keepdim=True)
                    if nonspecific.ndim > has_iso.ndim:
                        has_iso = has_iso.unsqueeze(0)
                        has_any_prot = has_any_prot.unsqueeze(0)
                    # Partial-panel samples with targets and 0 measured isotypes inherit the batch
                    # baseline softplus(eta) (h=0); completely RNA-only samples stay at 0.
                    eta_base = F.softplus(eta)
                    if nonspecific.ndim > eta_base.ndim:
                        eta_base = eta_base.unsqueeze(0)
                    fallback_ns = torch.where(has_any_prot, eta_base.expand_as(nonspecific), zeros)
                    nonspecific = torch.where(has_iso, nonspecific, fallback_ns)
                # S = exp(alpha) f (f >= 1, so S never vanishes); torch.where avoids inf * 0 = NaN on isotypes.
                raw_native = torch.exp(py_["back_alpha"].clamp(max=20.0)) * fore_scale
                if margin > 0.0:
                    # Enforce explicit foreground separation above background so back_alpha cannot absorb margin.
                    raw_native = torch.maximum(raw_native, margin * (ambient + nonspecific))
                native = torch.where(self.target_mask.bool(), raw_native, zeros)
                if unst is not None:
                    native = torch.where(unst, zeros, native)
                py_["rate_back"] = ambient + nonspecific
                py_["rate_fore"] = ambient + nonspecific + native
        py_["ambient_mean"] = ambient
        py_["nonspecific_mean"] = nonspecific
        py_["native_mean"] = native
        eff = out["per_batch_efficiency"]
        out["py_norm_"] = {**py_, "rate_back": eff * py_["rate_back"], "rate_fore": eff * py_["rate_fore"]}
        return out

    @staticmethod
    def _bayes_posterior_positivity(
        y: torch.Tensor,
        mu_bg: torch.Tensor,
        mu_fg: torch.Tensor,
        pi_bg: torch.Tensor | None,
        theta: torch.Tensor,
        *,
        mixing_logits: torch.Tensor | None = None,
        outlier_bg_prob: float = 0.0,
    ) -> torch.Tensor:
        """Exact log-space Bayes posterior responsibility ``P(fg | y, z, c, h)``.

        Returns ``NaN`` where ``mu_fg <= mu_bg + 1e-7`` (flat/unidentifiable proteins).
        When ``outlier_bg_prob > 0``, the background component is mixed with a heavy-tailed
        contaminant NB (mean ``max(mu_fg, 50)``, dispersion ``0.5``) to resist aggregates.
        """
        if not (0.0 <= float(outlier_bg_prob) < 0.5):
            raise ValueError(f"outlier_bg_prob must lie in [0, 0.5); got {outlier_bg_prob!r}.")
        mu_bg_safe = mu_bg.clamp_min(1e-8)
        mu_fg_safe = mu_fg.clamp_min(1e-8)
        theta_safe = theta.clamp_min(1e-8)
        y_eval = y.unsqueeze(0).expand_as(mu_bg_safe) if mu_bg_safe.ndim > y.ndim else y
        y_safe = y_eval.clamp_min(0.0)
        log_nb_bg = NegativeBinomial(mu=mu_bg_safe, theta=theta_safe).log_prob(y_safe)
        if outlier_bg_prob > 0.0:
            eps_t = torch.tensor(float(outlier_bg_prob), dtype=log_nb_bg.dtype, device=log_nb_bg.device)
            log_nb_agg = NegativeBinomial(
                mu=torch.maximum(mu_fg_safe, torch.full_like(mu_fg_safe, 50.0)),
                theta=torch.full_like(theta_safe, 0.5),
            ).log_prob(y_safe)
            log_nb_bg = torch.logaddexp(torch.log1p(-eps_t) + log_nb_bg, torch.log(eps_t) + log_nb_agg)
        log_nb_fg = NegativeBinomial(mu=mu_fg_safe, theta=theta_safe).log_prob(y_safe)
        if mixing_logits is not None:
            log_pi_bg = -F.softplus(-mixing_logits)
            log_pi_fg = -F.softplus(mixing_logits)
        else:
            if pi_bg is None:
                raise ValueError("Either pi_bg or mixing_logits must be provided.")
            pi_safe = pi_bg.clamp(1e-12, 1.0 - 1e-12)
            log_pi_bg = torch.log(pi_safe)
            log_pi_fg = torch.log1p(-pi_safe)
        pos_prob = torch.sigmoid((log_pi_fg + log_nb_fg) - (log_pi_bg + log_nb_bg))
        flat = (mu_fg_safe - mu_bg_safe) <= 1e-7
        return torch.where(flat, torch.full_like(pos_prob, float("nan")), pos_prob)

    @torch.inference_mode()
    def protein_components(
        self,
        tensors: dict[str, torch.Tensor],
        n_samples: int = 1,
        *,
        native_posterior_mode: str = "prior_mean",
        outlier_bg_prob: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        """Posterior expected protein components on the raw count scale.

        Returns ``native``, ``ambient``, ``nonspecific``, ``observed`` (their sum),
        ``foreground_probability``, and ``positive_probability``, each ``(cells, proteins)``,
        averaged over ``n_samples`` posterior draws. ``efficiency`` multiplies every component (C7).
        With ``native_posterior_mode="gamma_poisson"``, ``native_posterior`` uses the exact
        conjugate Gamma-Poisson foreground posterior conditioned on the observed count ``y``.
        With ``outlier_bg_prob > 0``, ``positive_probability`` mixes a heavy-tailed aggregate
        component into the background likelihood.
        """
        if native_posterior_mode not in {"prior_mean", "gamma_poisson"}:
            raise ValueError(
                f"native_posterior_mode must be 'prior_mean' or 'gamma_poisson'; got {native_posterior_mode!r}."
            )
        if not (0.0 <= float(outlier_bg_prob) < 0.5):
            raise ValueError(f"outlier_bg_prob must lie in [0, 0.5); got {outlier_bg_prob!r}.")
        # generative() and the z_base background head read batch tensors straight from
        # ``tensors``; only inference() moves its inputs, so move them all here.
        tensors = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in tensors.items()}
        inf_in = self._get_inference_input(tensors)
        inf_out = self.inference(**inf_in, n_samples=n_samples)
        gen_in = self._get_generative_input(tensors, inf_out)
        gen_out = self.generative(**gen_in)
        py_ = gen_out["py_"]
        eff = gen_out["per_batch_efficiency"]
        if "native_mean" not in py_:
            back_mean = torch.exp(py_["back_alpha"] + 0.5 * py_["back_beta"].square())
            native_fallback = back_mean * (py_["fore_scale"] - 1.0)
            if "unstained_mask" in tensors:
                u_m = tensors["unstained_mask"].reshape(-1).bool()
                u_m = u_m.view(1, -1, 1) if native_fallback.ndim == 3 else u_m.view(-1, 1)
                native_fallback = torch.where(u_m, torch.zeros_like(native_fallback), native_fallback)
            py_ = {
                **py_,
                "ambient_mean": torch.zeros_like(back_mean),
                "nonspecific_mean": back_mean,
                "native_mean": native_fallback,
            }
        fg = 1.0 - torch.sigmoid(py_["mixing"])
        pos_prob = self._bayes_posterior_positivity(
            tensors[REGISTRY_KEYS.PROTEIN_EXP_KEY],
            eff * py_["rate_back"],
            eff * py_["rate_fore"],
            None,
            py_["r"],
            mixing_logits=py_["mixing"],
            outlier_bg_prob=outlier_bg_prob,
        )
        if "unstained_mask" in tensors:
            unst_c = tensors["unstained_mask"].reshape(-1).bool()
            unst_c = unst_c.view(1, -1, 1) if fg.ndim == 3 else unst_c.view(-1, 1)
            fg = torch.where(unst_c, torch.zeros_like(fg), fg)
            target_cols = (
                self.target_mask.bool()
                if self.protein_noise_model == "ambient_isotype" and hasattr(self, "target_mask")
                else torch.ones(fg.shape[-1], dtype=torch.bool, device=fg.device)
            )
            pos_prob = torch.where(unst_c & target_cols, torch.zeros_like(pos_prob), pos_prob)
        pos_safe = torch.nan_to_num(pos_prob, nan=0.0)
        if native_posterior_mode == "gamma_poisson":
            mu_fg = (eff * py_["rate_fore"]).clamp_min(1e-8)
            mu_native = eff * py_["native_mean"]
            theta = py_["r"].clamp_min(1e-8)
            y_obs = tensors[REGISTRY_KEYS.PROTEIN_EXP_KEY]
            y_eval = y_obs.unsqueeze(0).expand_as(mu_fg) if mu_fg.ndim > y_obs.ndim else y_obs
            y_safe = y_eval.clamp_min(0.0)
            post_fg_rate = (theta + y_safe) / (theta / mu_fg + 1.0)
            native_posterior = pos_safe * (mu_native / mu_fg) * post_fg_rate
        else:
            native_posterior = eff * pos_safe * py_["native_mean"]
        res = {
            "native": eff * fg * py_["native_mean"],
            "native_posterior": native_posterior,
            "ambient": eff * py_["ambient_mean"].expand_as(fg),
            "nonspecific": eff * py_["nonspecific_mean"].expand_as(fg),
            "foreground_probability": fg,
            "positive_probability": pos_prob,
        }
        res["observed"] = res["native"] + res["ambient"] + res["nonspecific"]
        if n_samples > 1:
            res = {k: v.mean(dim=0) for k, v in res.items()}
        return res

    def restore_frozen_reference_rows(self) -> None:
        """Restore saved reference rows ``[:n_ref]`` on expanded query tables (defeating weight decay)."""
        slices = getattr(self, "_frozen_reference_slices", None)
        if not slices:
            return
        with torch.no_grad():
            for param, n_ref, saved in slices:
                param.data[:n_ref].copy_(saved.to(device=param.device, dtype=param.dtype))

    def train(self, mode: bool = True):
        """Keep surgically frozen BatchNorm layers in ``eval()`` mode during query fine-tuning."""
        super().train(mode)
        if mode:
            for bn, _ in getattr(self, "_frozen_batchnorm_momentum", ()):
                bn.eval()
        return self

    def configure_query_surgery(
        self,
        *,
        n_ref_samples: int,
        freeze_encoder: bool = True,
        freeze_decoder: bool = True,
        freeze_reference_samples: bool = True,
        freeze_nuisance: bool = True,
    ) -> None:
        """Freeze reference modules and install prefix-row hooks on both sample embedding tables."""
        for h in getattr(self, "_query_surgery_handles", []):
            h.remove()
        self._query_surgery_handles = []
        self._frozen_reference_slices = []
        # Frozen BatchNorm layers keep their running statistics: momentum 0 leaves them as they are.
        for bn, momentum in getattr(self, "_frozen_batchnorm_momentum", []):
            bn.momentum = momentum
        self._frozen_batchnorm_momentum = []
        frozen_parts = [
            *((self.encoder, self.qu) if freeze_encoder else ()),
            *((self.decoder, self.qz) if freeze_decoder else ()),
        ]
        if freeze_nuisance and hasattr(self, "nuisance_encoder"):
            frozen_parts.append(self.nuisance_encoder)
        for part in frozen_parts:
            for m in part.modules():
                if isinstance(m, torch.nn.modules.batchnorm._BatchNorm) and m.track_running_stats:
                    self._frozen_batchnorm_momentum.append((m, m.momentum))
                    m.momentum = 0.0
                    m.eval()

        if freeze_encoder:
            for mod in (self.encoder, self.qu):
                for p in mod.parameters():
                    p.requires_grad_(False)
            for attr in ("u_prior_means", "u_prior_scales", "u_prior_logits", "u_vamp_pseudo"):
                p = getattr(self, attr, None)
                if isinstance(p, torch.nn.Parameter):
                    p.requires_grad_(False)

        if freeze_decoder:
            for p in self.decoder.parameters():
                p.requires_grad_(False)
            for attr in (
                "px_r",
                "py_r",
                "background_pro_alpha",
                "background_pro_log_beta",
                "log_per_batch_efficiency",
                "pz_scale",
            ):
                p = getattr(self, attr, None)
                if isinstance(p, torch.nn.Parameter):
                    p.requires_grad_(False)
            for p in self.qz.parameters():
                p.requires_grad_(False)

        if freeze_nuisance:
            if hasattr(self, "nuisance_encoder"):
                for p in self.nuisance_encoder.parameters():
                    p.requires_grad_(False)
            for attr in ("nuisance_eta", "nuisance_lambda"):
                p = getattr(self, attr, None)
                if isinstance(p, torch.nn.Parameter):
                    p.requires_grad_(False)

        # Unfreeze ALL sample embedding tables (qz + qu) and freeze their [:n_ref_samples] rows via hooks
        tables: list[torch.nn.Parameter] = [self.qz.embedding.weight]
        if hasattr(self.qu, "sample_embed"):
            tables.append(self.qu.sample_embed.weight)
        for norm_name in ("cond_norm1", "cond_norm2"):
            cond_norm = getattr(self.qu, norm_name, None)
            if cond_norm is not None:
                for emb_attr in ("gamma_embedding", "beta_embedding"):
                    emb_mod = getattr(cond_norm, emb_attr, None)
                    if emb_mod is not None and isinstance(emb_mod.weight, torch.nn.Parameter):
                        tables.append(emb_mod.weight)

        for weight in tables:
            weight.requires_grad_(True)
            if freeze_reference_samples and n_ref_samples > 0:
                saved_ref = weight.detach()[:n_ref_samples].clone()
                self._frozen_reference_slices.append((weight, n_ref_samples, saved_ref))

                def _make_hook(n_frozen: int):
                    def _hook(grad: torch.Tensor) -> torch.Tensor:
                        out = grad.clone()
                        out[:n_frozen].zero_()
                        return out

                    return _hook

                self._query_surgery_handles.append(weight.register_hook(_make_hook(n_ref_samples)))

        if self._frozen_reference_slices:
            handle_pre = self.register_forward_pre_hook(lambda module, _args: module.restore_frozen_reference_rows())
            self._query_surgery_handles.append(handle_pre)

    @torch.inference_mode()
    def compute_counterfactual_z(
        self,
        u: torch.Tensor,
        target_sample_indices: torch.Tensor,
        *,
        target_chunk_size: int | None = None,
        deterministic: bool = True,
    ) -> torch.Tensor:
        """Compute counterfactual ``z`` for cells ``u`` across ``target_sample_indices``.

        ``deterministic=True`` (default) uses the posterior mean of ``eps`` in legacy
        mode with ``use_map=False``, so mean-based estimators are reproducible.

        Parameters
        ----------
        u
            Shared cell-state representation of shape ``(n_cells, n_latent_u)`` or
            ``(n_draws, n_cells, n_latent_u)``.
        target_sample_indices
            1D integer tensor of registered target sample indices ``(n_targets,)``.
        target_chunk_size
            Optional chunk size over target samples to bound peak memory.

        Returns
        -------
        torch.Tensor
            Counterfactual latent tensor of shape ``(..., n_cells, n_targets, n_latent)``.
        """
        targets = torch.as_tensor(target_sample_indices, dtype=torch.long, device=u.device).reshape(-1)
        if targets.numel() == 0:
            raise ValueError("target_sample_indices must be non-empty.")
        if int(targets.min().item()) < 0 or int(targets.max().item()) >= self._n_sample:
            raise ValueError(f"target_sample_indices out of bounds for n_sample={self._n_sample}.")

        if self.hierarchy_mode == "centered_v2":
            _, _, _, z_all = self._all_sample_residuals(u, target_chunk_size=target_chunk_size)
            sample_dim = 1 if u.ndim == 2 else 2
            return z_all.index_select(sample_dim, targets)

        # Legacy mode: evaluate qz directly for requested target samples
        step = targets.numel() if target_chunk_size is None else max(1, int(target_chunk_size))
        chunks: list[torch.Tensor] = []
        if u.ndim == 2:
            n_cells = u.shape[0]
            for start in range(0, targets.numel(), step):
                t_chunk = targets[start : start + step]
                k = t_chunk.numel()
                u_exp = u.unsqueeze(1).expand(n_cells, k, u.shape[-1]).reshape(n_cells * k, u.shape[-1])
                t_exp = t_chunk.unsqueeze(0).expand(n_cells, k).reshape(n_cells * k, 1)
                z_base, eps, _ = self.qz(u_exp, t_exp, deterministic=deterministic)
                chunks.append((z_base + eps).reshape(n_cells, k, self.n_latent))
            return torch.cat(chunks, dim=1)

        n_draws, n_cells, u_dim = u.shape
        for start in range(0, targets.numel(), step):
            t_chunk = targets[start : start + step]
            k = t_chunk.numel()
            u_exp = u.unsqueeze(2).expand(n_draws, n_cells, k, u_dim).reshape(n_draws * n_cells * k, u_dim)
            t_exp = t_chunk.view(1, 1, k).expand(n_draws, n_cells, k).reshape(n_draws * n_cells * k, 1)
            z_base, eps, _ = self.qz(u_exp, t_exp, deterministic=deterministic)
            chunks.append((z_base + eps).reshape(n_draws, n_cells, k, self.n_latent))
        return torch.cat(chunks, dim=2)

    @torch.inference_mode()
    def decode_counterfactual(
        self,
        z: torch.Tensor,
        library_size: torch.Tensor,
        batch_index: torch.Tensor,
        cont_covs: torch.Tensor | None = None,
        cat_covs: torch.Tensor | None = None,
        *,
        z_base: torch.Tensor | None = None,
        mask_isotypes: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Decode ambient-clean counterfactual RNA and native protein means from ``z``.

        In ``ambient_isotype`` and ``ambient`` modes, ``protein_native`` is the pure
        native biological signal ``efficiency * (1 - pi(z)) * S(z)`` completely decoupled
        from ambient soup ``A`` and nonspecific binding ``N``. Isotype columns are set to
        ``NaN`` when ``mask_isotypes=True`` in ``ambient_isotype`` mode.
        """
        out = self._deterministic_decode(z, library_size, batch_index, cont_covs, cat_covs, z_base=z_base)
        protein_native = out["protein_native_mean"]
        fg_prob = out["protein_foreground_probability"]
        if mask_isotypes and self.protein_noise_model == "ambient_isotype" and hasattr(self, "isotype_index"):
            protein_native = protein_native.clone()
            fg_prob = fg_prob.clone()
            protein_native[..., self.isotype_index] = float("nan")
            fg_prob[..., self.isotype_index] = float("nan")
        return {
            **out,
            "protein_native": protein_native,
            "protein_foreground_probability": fg_prob,
        }

    def _deterministic_decoder_parameters(
        self,
        z: torch.Tensor,
        library_size: torch.Tensor,
        batch_index: torch.Tensor,
        cont_covs: torch.Tensor | None = None,
        cat_covs: torch.Tensor | None = None,
        *,
        z_base: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Decode RNA and protein means without using stochastic ``rate_back``."""
        return self._deterministic_decode(z, library_size, batch_index, cont_covs, cat_covs, z_base=z_base)

    @torch.inference_mode()
    def _deterministic_decode(
        self,
        z: torch.Tensor,
        library_size: torch.Tensor,
        batch_index: torch.Tensor,
        cont_covs: torch.Tensor | None = None,
        cat_covs: torch.Tensor | None = None,
        *,
        z_base: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if cont_covs is None:
            decoder_input = z
        else:
            decoder_input = torch.cat([z, cont_covs], dim=-1)
        if getattr(self, "protein_background_source", "z") == "z_base":
            if z_base is None:
                raise ValueError("protein_background_source='z_base' requires z_base for counterfactual decoding.")
            bg_decoder_input = z_base if cont_covs is None else torch.cat([z_base, cont_covs], dim=-1)
        else:
            bg_decoder_input = decoder_input
        categorical_input = tuple(torch.split(cat_covs, 1, dim=1)) if cat_covs is not None else ()
        decoder = self.decoder
        conditioning = (batch_index, *categorical_input)

        px = decoder.px_decoder(decoder_input, *conditioning)
        px_cat_z = torch.cat([px, decoder_input], dim=-1)
        rna_scale = decoder.px_scale_activation(
            decoder.px_scale_decoder(
                px_cat_z,
                *conditioning,
            )
        )

        py_back = decoder.py_back_decoder(
            bg_decoder_input,
            *conditioning,
        )
        py_back_cat_z = torch.cat([py_back, bg_decoder_input], dim=-1)
        back_alpha = decoder.py_back_mean_log_alpha(
            py_back_cat_z,
            *conditioning,
        )
        back_beta = (
            decoder.activation_function_bg(
                decoder.py_back_mean_log_beta(
                    py_back_cat_z,
                    *conditioning,
                )
            )
            + 1e-8
        )

        py_fore = decoder.py_fore_decoder(
            decoder_input,
            *conditioning,
        )
        py_fore_cat_z = torch.cat([py_fore, decoder_input], dim=-1)
        fore_scale = (
            decoder.py_fore_scale_decoder(
                py_fore_cat_z,
                *conditioning,
            )
            + 1
            + 1e-8
            + float(getattr(self, "fore_scale_min_margin", 0.0))
        )

        mixing_hidden = decoder.sigmoid_decoder(
            decoder_input,
            *conditioning,
        )
        mixing_cat_z = torch.cat([mixing_hidden, decoder_input], dim=-1)
        mixing = decoder.py_background_decoder(
            mixing_cat_z,
            *conditioning,
        )
        efficiency = torch.exp(
            F.linear(
                F.one_hot(
                    batch_index.squeeze(-1).to(torch.int64),
                    self.n_batch,
                ).float(),
                self.log_per_batch_efficiency,
            )
        )
        foreground_probability = 1.0 - torch.sigmoid(mixing)
        mode = getattr(self, "protein_noise_model", "totalvi")
        if mode == "ambient_isotype":
            # Ambient-clean pure native biological signal: e_{bp} * (1 - pi) * exp(alpha) * fore_scale * target_mask
            native_component = torch.where(
                self.target_mask.bool(),
                efficiency * torch.exp(back_alpha.clamp(max=20.0)) * fore_scale,
                torch.zeros_like(fore_scale),
            )
            protein_native_mean = foreground_probability * native_component
            background = torch.zeros_like(native_component)
            foreground = native_component
            background_contribution = background
            foreground_contribution = protein_native_mean
            protein_total_mean = protein_native_mean
        elif mode == "ambient":
            # Ambient-clean counterfactual decoupled from c * a
            background = efficiency * torch.exp(back_alpha + 0.5 * back_beta.square())
            native_component = background * (fore_scale - 1.0)
            protein_native_mean = foreground_probability * native_component
            foreground = background * fore_scale
            background_contribution = (1.0 - foreground_probability) * background
            foreground_contribution = foreground_probability * foreground
            protein_total_mean = background_contribution + foreground_contribution
        else:
            background = efficiency * torch.exp(back_alpha + 0.5 * back_beta.square())
            foreground = background * fore_scale
            protein_native_mean = foreground_probability * (foreground - background)
            background_contribution = (1.0 - foreground_probability) * background
            foreground_contribution = foreground_probability * foreground
            protein_total_mean = background_contribution + foreground_contribution
        rna_rate = library_size * rna_scale
        rna_extra = {}
        if self.gene_likelihood == "zinb":
            # rna_rate stays the NB component mean; the expected count also needs the zero probability.
            dropout_cat_z = torch.cat([mixing_hidden, decoder_input], dim=-1)
            zero_probability = torch.sigmoid(decoder.px_dropout_decoder_gene(dropout_cat_z, *conditioning))
            rna_extra = {
                "rna_zero_probability": zero_probability,
                "rna_expected_count": (1.0 - zero_probability) * rna_rate,
            }
        return {
            "rna_scale": rna_scale,
            "rna_rate": rna_rate,
            **rna_extra,
            "protein_native_mean": protein_native_mean,
            "protein_background_component_mean": background,
            "protein_foreground_component_mean": foreground,
            "protein_foreground_probability": foreground_probability,
            "protein_background_contribution": background_contribution,
            "protein_foreground_contribution": foreground_contribution,
            "protein_total_mean": protein_total_mean,
            "protein_batch_efficiency": efficiency,
        }

    @torch.inference_mode()
    def _infer_lfc_aux(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        batch_index: torch.Tensor,
        panel_index: torch.Tensor | None = None,
        label: torch.Tensor | None = None,
        cont_covs: torch.Tensor | None = None,
        cat_covs: torch.Tensor | None = None,
        sample_index: torch.Tensor | None = None,
        cf_sample: torch.Tensor | None = None,
        **_,
    ) -> dict:
        """Return inference outputs that are constant across CRN MC draws.

        ``library_gene`` depends only on ``x`` and ``batch_index``, not on
        ``u_anchor``, so it is safe to compute once per batch value and cache.
        Called by ``_stats.py`` before the MC loop to avoid running the full
        encoder ``mc_samples*(1+n_fixed)`` times per batch value.
        """
        n_cells = x.shape[0]
        if label is None:
            label = torch.zeros(n_cells, 1, dtype=torch.long, device=x.device)
        if panel_index is None:
            panel_index = batch_index
        out = self._regular_inference(
            x,
            y,
            batch_index=batch_index,
            panel_index=panel_index,
            label=label,
            n_samples=1,
            cont_covs=cont_covs,
            cat_covs=cat_covs,
            sample_index=sample_index,
            cf_sample=cf_sample,
        )
        return {"library_gene": out["library_gene"]}

    @torch.inference_mode()
    def compute_h_from_x_eps(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        sample_index: torch.Tensor,
        batch_index: torch.Tensor,
        extra_eps: torch.Tensor,
        label: torch.Tensor | None = None,
        panel_index: torch.Tensor | None = None,
        cont_covs: torch.Tensor | None = None,
        cat_covs: torch.Tensor | None = None,
        cf_sample: torch.Tensor | None = None,
        u_anchor: torch.Tensor | None = None,
        _lfc_aux: dict | None = None,
    ) -> torch.Tensor:
        """Return ``concat([px_scale, py_scale_det])`` at ``z = z_base + extra_eps``.

        This is the decoder hook consumed by the LFC block in
        :func:`~hdprovi._stats.differential_expression` when
        ``store_lfc=True``.  It mirrors MRVI's ``compute_h_from_x_eps`` but
        handles the TotalVI multimodal output (RNA + protein) and uses a
        deterministic protein background reconstruction (D-021) so that the
        x_1/x_0 contrast differs only via ``extra_eps``, not via independent
        background draws.

        Parameters
        ----------
        x
            RNA count matrix, shape ``(batch, n_genes)``.
        y
            Protein count matrix, shape ``(batch, n_proteins)``.
        sample_index
            Integer donor index, shape ``(batch, 1)`` or ``(batch,)``.
        batch_index
            Batch integer index for the counterfactual decode, shape
            ``(batch, 1)``.  Can differ from the cell's own batch to obtain
            batch-averaged LFC.
        extra_eps
            Counterfactual eps shift, shape ``(batch, n_latent)``.
            Set to the regression beta vector for the active covariate when
            computing x_1; set to the null (zeros or ``eps_mean``) for x_0.
        label
            Cell-type label tensor.  Defaults to zeros when ``None``.
        panel_index
            Protein panel index.  Defaults to ``batch_index`` when ``None``.
        cont_covs
            Continuous covariate tensor (passed through to inference).
        cat_covs
            Categorical covariate tensor (passed through to inference).
        cf_sample
            Counterfactual sample override for the eps encoder.  ``None``
            uses ``sample_index`` (real donor).

        Returns
        -------
        :class:`torch.Tensor`
            Shape ``(batch, n_genes + n_proteins)``.  RNA columns first,
            protein columns second.  The ``gene``/``protein`` coordinate
            split is applied at the model level (B3) when assembling the
            xarray output.
        """
        n_cells = x.shape[0]
        if label is None:
            label = torch.zeros(n_cells, 1, dtype=torch.long, device=x.device)
        if panel_index is None:
            panel_index = batch_index

        sample_index_cf = sample_index if cf_sample is None else cf_sample

        if u_anchor is not None and _lfc_aux is not None:
            # CRN fast path: skip inference — library_gene is constant per batch
            # value and was pre-computed by _infer_lfc_aux in _stats.py.
            u = u_anchor
            library_gene = _lfc_aux["library_gene"]
        else:
            # Full inference path: needed when u_anchor is None (legacy biased
            # path) or when no aux cache is available.
            if u_anchor is None:
                import warnings

                warnings.warn(
                    "compute_h_from_x_eps called without u_anchor: falling back to "
                    "qu.mean, which produces Jensen-biased LFC estimates. Pass "
                    "u_anchor (a sample from q(u|x)) for unbiased CRN estimation.",
                    UserWarning,
                    stacklevel=2,
                )
            out = self._regular_inference(
                x,
                y,
                batch_index=batch_index,
                panel_index=panel_index,
                label=label,
                n_samples=1,
                cont_covs=cont_covs,
                cat_covs=cat_covs,
                sample_index=sample_index,
                cf_sample=cf_sample,
            )
            qu = out["qu"]
            u = u_anchor if u_anchor is not None else qu.mean
            library_gene = out["library_gene"]

        z_base, _, _ = self.qz(u, sample_index_cf)
        z = z_base + extra_eps  # counterfactual latent

        gen_out = self.generative(
            z=z,
            library_gene=library_gene,
            batch_index=batch_index,
            label=label,
            cont_covs=cont_covs,
            cat_covs=cat_covs,
        )

        px_ = gen_out["px_"]
        py_ = gen_out["py_"]

        # RNA: softmax scale is deterministic given z.
        px_scale = px_["scale"]  # (batch, n_genes)

        # Protein: deterministic background reconstruction (D-021).
        # py_["scale"] is stochastic because DecoderTOTALVI calls
        # Normal(back_alpha, back_beta).rsample() internally.  Using that
        # stochastic draw in both x_1 and x_0 introduces independent
        # background noise that does NOT cancel in the LFC.  Fix: use the
        # log-mean back_alpha directly (exp of the Gaussian mean) as a
        # deterministic background stand-in.
        rate_back_det = torch.exp(py_["back_alpha"])  # (batch, n_proteins)
        rate_fore_det = rate_back_det * py_["fore_scale"]  # fore_scale is deterministic
        # py_["mixing"] is a raw logit; sigmoid → mixing probability.
        protein_mixing_det = torch.sigmoid(py_["mixing"])
        py_scale_det = F.normalize((1.0 - protein_mixing_det) * rate_fore_det, p=1, dim=-1)  # (batch, n_proteins)

        return torch.cat([px_scale, py_scale_det], dim=-1)  # (batch, n_genes + n_proteins)
