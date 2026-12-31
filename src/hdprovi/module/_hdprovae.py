"""HDProVAE — TotalVI with MrVI-style hierarchical donor latent space."""

from __future__ import annotations

import contextlib
import math
import warnings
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
    _eval_mode,
    _move_tensors_to_device,
    init_u_prior,
)
from ._components import (
    build_u_prior as _build_u_prior,
)
from ._components import (
    kl_u as _kl_u,
)
from ._drvi import SplitAdditiveRNADecoder

# Active-unit cut-off of Burda et al. (2016, ICLR): a latent dimension is active when the
# variance of its posterior mean across cells exceeds 0.01.
RESIDUAL_ACTIVE_THRESHOLD = 0.01
MAX_RNA_AMBIENT_RHO = 0.90
MAX_RNA_BURDEN_FEATS = 1024


def residual_collapse_metrics(
    eps: torch.Tensor,
    z: torch.Tensor,
    u: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Minibatch collapse diagnostics of the donor residual ``eps`` and optional cell-state ``u``.

    ``residual_active_units`` counts the ``eps`` dimensions whose variance across the
    cells of the minibatch exceeds :data:`RESIDUAL_ACTIVE_THRESHOLD` (Burda et al. 2016).
    ``residual_share`` is ``mean ||eps||^2 / mean ||z||^2``. When ``u`` is supplied,
    ``u_active_units`` counts the active dimensions of ``u`` under the same threshold.
    """
    with torch.no_grad():
        active = (eps.var(dim=0, unbiased=False) > RESIDUAL_ACTIVE_THRESHOLD).sum().to(eps.dtype)
        share = eps.pow(2).sum(-1).mean() / z.pow(2).sum(-1).mean().clamp_min(1e-12)
        out = {"residual_active_units": active, "residual_share": share}
        if u is not None:
            out["u_active_units"] = (u.var(dim=0, unbiased=False) > RESIDUAL_ACTIVE_THRESHOLD).sum().to(u.dtype)
    return out


class _HDProDecoderTOTALVI(DecoderTOTALVI):
    """``DecoderTOTALVI`` that can skip outputs an ``ambient_isotype`` training step never reads.

    With ``skip_unread`` set by :meth:`HDProVAE.generative` and the decoder in training
    mode, ``forward`` runs the same layers in the same order while omitting the RNA
    zero-inflation head, ``py_["scale"]``, and the ``exp`` turning the background draw
    into ``rate_back``. The ``Normal(back_alpha, back_beta)`` draw is preserved so the
    random generator advances identically to the full forward.
    """

    skip_unread = False
    skip_rna_decoder = False
    # Annotation only (no class-level ``= None``) so ``nn.Module.__getattr__`` resolves ``_modules["drvi_rna"]``.
    drvi_rna: SplitAdditiveRNADecoder | None
    _drvi_n_latent: int = 0

    def _decode_drvi_rna(
        self,
        z: torch.Tensor,
        *cat_list: Any,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Decode RNA scale (and optional ZINB dropout logits) via ``SplitAdditiveRNADecoder``."""
        drvi_rna = getattr(self, "drvi_rna", None)
        assert drvi_rna is not None
        n_lat = int(self._drvi_n_latent)
        z_only = z[..., :n_lat]
        cont = z[..., n_lat:] if z.shape[-1] > n_lat else None
        px_logit, px_dropout, _ = drvi_rna(z_only, *cat_list, cont=cont)
        return F.softmax(px_logit, dim=-1), px_dropout

    def forward(self, z: torch.Tensor, library_gene: torch.Tensor, *cat_list: int):
        if self.skip_rna_decoder:
            py_ = {}
            log_pro_back_mean = self._protein_heads_eval(py_, z, *cat_list)
            return ({}, py_, log_pro_back_mean)
        if getattr(self, "drvi_rna", None) is not None:
            px_ = {}
            py_ = {}
            px_scale, px_dropout = self._decode_drvi_rna(z, *cat_list)
            px_["scale"] = px_scale
            px_["rate"] = library_gene * px_scale
            if px_dropout is not None:
                px_["dropout"] = px_dropout
            lean_prot = self.skip_unread and self.training
            main = torch.cuda.current_stream(z.device) if z.is_cuda else None
            if lean_prot and main is not None and torch.cuda.is_current_stream_capturing():
                side = _cuda_stream("side", z.device)
                side.wait_stream(main)
                for operand in (z, *cat_list):
                    if isinstance(operand, torch.Tensor):
                        operand.record_stream(side)
                with torch.cuda.stream(side):
                    log_pro_back_mean = self._protein_heads(py_, z, *cat_list)
                main.wait_stream(side)
                for value in py_.values():
                    value.record_stream(main)
            elif lean_prot:
                log_pro_back_mean = self._protein_heads(py_, z, *cat_list)
            else:
                log_pro_back_mean = self._protein_heads_eval(py_, z, *cat_list)
            return (px_, py_, log_pro_back_mean)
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
            side = _cuda_stream("side", z.device)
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

    def _protein_heads_eval(self, py_: dict, z: torch.Tensor, *cat_list: int) -> torch.Tensor:
        """Compute full protein heads without running the RNA decoder (bitwise identical ``py_``)."""
        py_back = self.py_back_decoder(z, *cat_list)
        py_back_cat_z = torch.cat([py_back, z], dim=-1)
        py_["back_alpha"] = self.py_back_mean_log_alpha(py_back_cat_z, *cat_list)
        py_["back_beta"] = self.activation_function_bg(self.py_back_mean_log_beta(py_back_cat_z, *cat_list)) + 1e-8
        log_pro_back_mean = Normal(py_["back_alpha"], py_["back_beta"]).rsample()
        py_["rate_back"] = torch.exp(log_pro_back_mean)
        py_fore = self.py_fore_decoder(z, *cat_list)
        py_fore_cat_z = torch.cat([py_fore, z], dim=-1)
        py_["fore_scale"] = self.py_fore_scale_decoder(py_fore_cat_z, *cat_list) + 1 + 1e-8
        py_["rate_fore"] = py_["rate_back"] * py_["fore_scale"]
        p_mixing = self.sigmoid_decoder(z, *cat_list)
        p_mixing_cat_z = torch.cat([p_mixing, z], dim=-1)
        py_["mixing"] = self.py_background_decoder(p_mixing_cat_z, *cat_list)
        protein_mixing = 1 / (1 + torch.exp(-py_["mixing"]))
        py_["scale"] = F.normalize((1 - protein_mixing) * py_["rate_fore"], p=1, dim=-1)
        return log_pro_back_mean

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


_CUDA_STREAMS: dict[tuple[str, int], torch.cuda.Stream] = {}


def _cuda_stream(role: str, device: torch.device) -> torch.cuda.Stream:
    """Return a cached auxiliary CUDA stream keyed by ``(role, device_index)``."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    key = (role, index)
    if key not in _CUDA_STREAMS:
        _CUDA_STREAMS[key] = torch.cuda.Stream(index)
    return _CUDA_STREAMS[key]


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
    n_latent_u
        Dimensionality of the shared cell-state representation ``u`` (defaults to ``n_latent``).
    u_prior
        Prior over ``u``: ``"mog"`` (default) or ``"standard"``.
    u_prior_mixture_k
        Number of mixture components for the ``"mog"`` prior.
    qz_kwargs
        Optional keyword overrides forwarded to :class:`~._components.EncoderUZ`.
    qu_kwargs
        Optional keyword overrides forwarded to :class:`~._components.EncoderXU_TotalVI`.
    protein_dropout_rate
        Per-cell probability of dropping protein inputs to ``qu`` during training so
        cells without measured proteins share the same ``u`` manifold.
    scale_global_priors_by_n_obs
        Whether to normalize global protein-efficiency and nonspecific-binding priors
        by the number of observations in each batch/cohort.
    rna_dispersion_floor
        Optional positive lower bound added to the RNA Negative Binomial dispersion ``theta``.
    efficiency_prior_mode
        Prior structure over per-batch protein capture efficiencies (``"hierarchical"``
        or ``"independent"``).
    fore_scale_min_margin
        Minimum foreground-over-background fold-change margin added to ``fore_scale``.
    decoder_mode
        RNA decoder architecture: ``"mlp"`` (default TotalVI decoder) or ``"drvi"``
        (experimental DRVI-style split-additive ``logsumexp`` RNA decoder; leaves the
        physical protein decoder untouched).
    drvi_kwargs
        Optional keyword arguments forwarded to :class:`~hdprovi.module._drvi.SplitAdditiveRNADecoder`
        when ``decoder_mode="drvi"`` (for example ``n_split``, ``reuse_weights``, ``n_hidden``).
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
        n_latent_u: int | None = None,
        u_prior: str = "mog",
        u_prior_mixture_k: int = 20,
        qz_kwargs: dict | None = None,
        qu_kwargs: dict | None = None,
        protein_dropout_rate: float = 0.0,
        scale_global_priors_by_n_obs: bool = True,
        rna_dispersion_floor: float | None = None,
        efficiency_prior_mode: str = "hierarchical",
        fore_scale_min_margin: float = 0.3,
        decoder_mode: str = "mlp",
        drvi_kwargs: dict[str, Any] | None = None,
        **kwargs,
    ) -> None:
        if kwargs.get("latent_distribution", "normal") != "normal":
            raise ValueError(
                "HDProVAE requires latent_distribution='normal'. "
                "Under 'ln' (softmax), u is simplex-constrained and the "
                "additive residual hierarchy is invalid."
            )
        kwargs["latent_distribution"] = "normal"
        if u_prior not in {"standard", "mog"}:
            raise ValueError("u_prior must be exactly one of {'standard', 'mog'}.")
        if decoder_mode not in {"mlp", "drvi"}:
            raise ValueError(f"decoder_mode must be 'mlp' or 'drvi'; got {decoder_mode!r}.")

        n_continuous_cov = kwargs.get("n_continuous_cov", 0)
        n_cats_per_cov = kwargs.get("n_cats_per_cov", None)
        qu_encode_covariates = kwargs.get("encode_covariates", False)
        if kwargs.get("n_panel") is None:
            kwargs["n_panel"] = kwargs.get("n_batch", 0)

        super().__init__(n_input_genes, n_input_proteins, **kwargs)
        # Same layers and parameters; only adds the skip of unread outputs (see generative).
        self.decoder.__class__ = _HDProDecoderTOTALVI
        self.decoder_mode = str(decoder_mode)
        self.drvi_kwargs = dict(drvi_kwargs or {})
        if self.decoder_mode == "drvi":
            cat_cardinalities = [int(self.n_batch)] + [int(c) for c in (n_cats_per_cov or ())]
            drvi_rna = SplitAdditiveRNADecoder(
                n_input=int(self.n_latent),
                n_output=int(n_input_genes),
                n_cat_list=cat_cardinalities,
                n_continuous_cov=int(n_continuous_cov),
                model_zero_inflation=(self.gene_likelihood == "zinb"),
                **self.drvi_kwargs,
            )
            self.decoder.drvi_rna = drvi_rna
            self.decoder._drvi_n_latent = int(self.n_latent)
            # Drop unused MLP RNA heads so checkpoints and query surgery stay clean.
            self.decoder.px_decoder = None
            self.decoder.px_scale_decoder = None
            self.decoder.px_dropout_decoder_gene = None
        if not (np.isfinite(protein_dropout_rate) and 0.0 <= float(protein_dropout_rate) < 1.0):
            raise ValueError("protein_dropout_rate must be finite and in [0, 1).")
        self.protein_dropout_rate = float(protein_dropout_rate)
        self._replay_encoder_in_eval = False
        self._deferred_joins: list[torch.cuda.Stream] | None = None
        self._all_proteins_measured = True
        self._all_batch_proteins_measured = True
        self.register_buffer("_panel_protein_mask", self._build_panel_protein_mask(), persistent=False)
        init_batch_mask = None
        if (
            self._panel_protein_mask is not None
            and self.panel_key == REGISTRY_KEYS.BATCH_KEY
            and self.n_batch > 0
            and self._panel_protein_mask.shape[0] >= self.n_batch
        ):
            init_batch_mask = self._panel_protein_mask[: self.n_batch].T.contiguous()
        self.register_buffer("_batch_protein_mask", init_batch_mask, persistent=True)
        self.register_buffer("n_obs_per_batch", None, persistent=True)
        self.register_buffer("n_obs_per_batch_protein", None, persistent=True)

        self.protein_noise_model = "totalvi"
        self.ambient_indexing = "batch"
        self.feature_digest = ""
        self.rna_ambient = False
        self.rna_ambient_by_sample = False
        self.rna_prior_sd = 0.5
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
        self._n_sample = n_sample
        self._n_latent_sample = n_latent_sample
        self._n_latent_u_requested = n_latent_u
        self.u_prior_mixture_k = int(u_prior_mixture_k)
        self.u_prior_type = u_prior
        self.qz_kwargs = qz_kwargs or {}
        self.qu_kwargs = qu_kwargs or {}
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
        self.n_continuous_cov = int(n_continuous_cov)
        self.n_cats_per_cov = list(n_cats_per_cov or [])
        self.qu_encode_covariates = bool(qu_encode_covariates)

        if n_sample > 0:
            self._setup_hierarchy(n_sample, n_latent_sample)

    # ------------------------------------------------------------------
    # Hierarchy setup
    # ------------------------------------------------------------------

    def _module_device(self) -> torch.device:
        """Current device of this module's parameters/buffers (safe even without ``px_r``)."""
        param = next(self.parameters(), None)
        if param is not None:
            return param.device
        buf = next(self.buffers(), None)
        if buf is not None:
            return buf.device
        return torch.device("cpu")

    def _setup_hierarchy(
        self,
        n_sample: int,
        n_latent_sample: int | None = None,
        n_obs_per_sample: torch.Tensor | None = None,
        n_obs_per_batch: torch.Tensor | None = None,
        n_obs_per_batch_protein: torch.Tensor | None = None,
    ) -> None:
        """Build / replace the u->z hierarchy after the base TOTALVAE is initialised."""
        if n_latent_sample is None:
            n_latent_sample = self._n_latent_sample
        else:
            self._n_latent_sample = int(n_latent_sample)

        dev = self._module_device()
        self._n_sample = n_sample
        self._n_latent_sample = n_latent_sample
        if self.use_observed_lib_size:
            self.encoder.requires_grad_(False)
        if self.sample_ambient_rates.shape[0] != max(int(n_sample), 1):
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

        n_latent_u = self.n_latent if self._n_latent_u_requested is None else int(self._n_latent_u_requested)

        self.qu = EncoderXU_TotalVI(
            n_input_genes=self.n_input_genes,
            n_input_proteins=self.n_input_proteins,
            n_latent=n_latent_u,
            n_sample=n_sample,
            n_batch=self.n_batch,
            n_continuous_cov=self.n_continuous_cov,
            n_cats_per_cov=self.n_cats_per_cov,
            encode_covariates=self.qu_encode_covariates,
            **self.qu_kwargs,
        ).to(dev)

        # Isomorphic dims (n_latent_u=None) -> z_base = u, decoder unchanged
        self.qz = EncoderUZ(
            n_latent=self.n_latent,
            n_sample=n_sample,
            n_latent_u=None if n_latent_u == self.n_latent else n_latent_u,
            n_latent_sample=n_latent_sample,
            **self.qz_kwargs,
        ).to(dev)
        init_u_prior(
            self,
            n_latent_u=n_latent_u,
            u_prior_mixture_k=self.u_prior_mixture_k,
            u_prior_type=getattr(self, "u_prior_type", "mog"),
        )
        for attr in ("u_prior_logits", "u_prior_means", "u_prior_scales"):
            p = getattr(self, attr, None)
            if isinstance(p, nn.Parameter) and p.device != dev:
                setattr(self, attr, nn.Parameter(p.data.to(dev)))
        if hasattr(self, "u_prior_scale") and self.u_prior_scale.device != dev:
            self.register_buffer("u_prior_scale", self.u_prior_scale.to(dev))

        # Keep fixed zero pz_scale buffer for standard Normal N(0, 1) prior on eps and v2.x state_dict parity.
        self.register_buffer("pz_scale", torch.zeros(self.n_latent, device=dev))

        persist_n_obs = bool(getattr(self, "scale_global_priors_by_n_obs", False))
        if persist_n_obs and n_obs_per_sample is not None:
            self.register_buffer("n_obs_per_sample", n_obs_per_sample.float().to(dev), persistent=True)
        else:
            self.n_obs_per_sample = None
        if n_obs_per_batch is not None:
            self.register_buffer("n_obs_per_batch", n_obs_per_batch.float().to(dev), persistent=persist_n_obs)
        else:
            self.register_buffer("n_obs_per_batch", None, persistent=persist_n_obs)
        if n_obs_per_batch_protein is not None:
            n_bp = n_obs_per_batch_protein.float().to(dev)
            self.register_buffer("n_obs_per_batch_protein", n_bp, persistent=persist_n_obs)
            self.register_buffer("_batch_protein_mask", (n_bp.T > 0).contiguous(), persistent=True)
        elif (
            self._panel_protein_mask is not None
            and self.panel_key == REGISTRY_KEYS.BATCH_KEY
            and self.n_batch > 0
            and self._panel_protein_mask.shape[0] >= self.n_batch
        ):
            self.register_buffer("n_obs_per_batch_protein", None, persistent=persist_n_obs)
            self.register_buffer(
                "_batch_protein_mask", self._panel_protein_mask[: self.n_batch].T.contiguous().to(dev), persistent=True
            )
        else:
            self.register_buffer("n_obs_per_batch_protein", None, persistent=persist_n_obs)
            self.register_buffer("_batch_protein_mask", None, persistent=True)

    # ------------------------------------------------------------------
    # DataLoader -> inference plumbing
    # ------------------------------------------------------------------

    def _get_inference_input(
        self,
        tensors: dict[str, torch.Tensor],
        full_forward_pass: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Extend TotalVI's inference input with the sample index."""
        if self.minified_data_type is not None:
            raise NotImplementedError(
                f"HDProVAE does not support minified-data mode (minified_data_type={self.minified_data_type!r})."
            )
        base = super()._get_inference_input(tensors, full_forward_pass=full_forward_pass)
        base["sample_index"] = tensors[REGISTRY_KEYS.SAMPLE_KEY]
        return base

    # ------------------------------------------------------------------
    # Inference: u → (z_base, eps) → z
    # ------------------------------------------------------------------

    def _build_panel_protein_mask(self) -> torch.Tensor | None:
        """Build a ``(n_panel, P)`` boolean buffer from ``protein_batch_mask`` for device-side indexing."""
        pbm = getattr(self, "protein_batch_mask", None)
        if pbm is None or len(pbm) == 0:
            return None
        keys = [int(k) for k in pbm]
        n_rows = max(max(keys) + 1, int(getattr(self, "n_panel", 0)), int(getattr(self, "n_batch", 0)), 1)
        table = torch.ones((n_rows, self.n_input_proteins), dtype=torch.bool)
        for k, vals in pbm.items():
            table[int(k)] = torch.as_tensor(np.asarray(vals, dtype=bool).reshape(-1), dtype=torch.bool)
        return table

    def _refresh_batch_protein_measured_flag(self) -> None:
        """Cache whether every ``(batch, protein)`` is fully measured (avoids per-step ``.item()``)."""
        b_mask = getattr(self, "_batch_protein_mask", None)
        if b_mask is None:
            self._all_batch_proteins_measured = True
            return
        if not bool(b_mask.all().item()):
            self._all_batch_proteins_measured = False
            return
        n_bp = getattr(self, "n_obs_per_batch_protein", None)
        n_b = getattr(self, "n_obs_per_batch", None)
        if n_bp is not None and n_b is not None and n_b.shape[0] == n_bp.shape[0]:
            self._all_batch_proteins_measured = bool((n_bp == n_b.unsqueeze(-1)).all().item())
            return
        self._all_batch_proteins_measured = True

    def register_buffer(self, name: str, tensor: torch.Tensor | None, persistent: bool = True) -> None:
        """Keep cached mask booleans in Python and keep batch-count buffers persistent when scaling priors."""
        if name in ("n_obs_per_batch", "n_obs_per_batch_protein"):
            persistent = bool(getattr(self, "scale_global_priors_by_n_obs", False))
        super().register_buffer(name, tensor, persistent=persistent)
        if name == "sample_protein_mask":
            self._all_proteins_measured = True if tensor is None else bool(tensor.all().item())
        elif name in ("_batch_protein_mask", "n_obs_per_batch_protein", "n_obs_per_batch"):
            self._refresh_batch_protein_measured_flag()

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        """Keep legacy checkpoints missing optional persistent count/mask buffers loadable."""
        optional_buffers = ("_batch_protein_mask", "n_obs_per_batch", "n_obs_per_batch_protein")
        had_in_state: dict[str, bool] = {}
        dev = self._module_device()
        for buf_name in optional_buffers:
            key = f"{prefix}{buf_name}"
            present = key in state_dict
            had_in_state[buf_name] = present
            if present:
                saved = state_dict[key]
                cur = getattr(self, buf_name, None)
                if cur is None or cur.shape != saved.shape or cur.dtype != saved.dtype:
                    self.register_buffer(buf_name, torch.empty_like(saved, device=dev), persistent=True)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        for buf_name in optional_buffers:
            key = f"{prefix}{buf_name}"
            if not had_in_state[buf_name] and key in missing_keys:
                missing_keys.remove(key)
        sp_mask = getattr(self, "sample_protein_mask", None)
        self._all_proteins_measured = True if sp_mask is None else bool(sp_mask.all().item())
        self._refresh_batch_protein_measured_flag()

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
        panel_index: torch.Tensor | None,
        n_samples: int = 1,
    ) -> dict[str, torch.Tensor | None]:
        """Fast inference for observed library size, skipping the dead TOTALVAE encoder.

        Skips the unused 2.18M-parameter ``TOTALVAE.encoder`` in both training and ``eval()``
        for any ``n_samples >= 1`` while advancing the RNG by the exact same ``Normal`` (and
        training-mode dropout) draws so trajectories and ``eval()`` Monte Carlo draws remain
        bitwise identical to ``super()._regular_inference``.
        """
        n_cells = x.shape[0]
        encoder = self.encoder
        branches = (
            (encoder.encoder, encoder.z_mean_encoder),
            (encoder.l_gene_encoder, encoder.l_gene_mean_encoder),
        )
        deferred = self._deferred_stream(x)
        with torch.cuda.stream(deferred) if deferred is not None else contextlib.nullcontext():
            for fc_layers, head in branches:
                if self.training:
                    for layers in fc_layers.fc_layers:
                        weight = layers[0].weight
                        for layer in layers:
                            if isinstance(layer, nn.Dropout) and layer.training:
                                mask_input = torch.empty(
                                    (n_cells, weight.shape[0]), dtype=weight.dtype, device=weight.device
                                )
                                F.dropout(mask_input, layer.p, True)
                _standard_normal((n_cells, head.out_features), dtype=head.weight.dtype, device=head.weight.device)
            if n_samples > 1:
                for _, head in branches:
                    _standard_normal(
                        (n_samples, n_cells, head.out_features), dtype=head.weight.dtype, device=head.weight.device
                    )

        library_gene = x.sum(1).unsqueeze(1)
        if n_samples > 1:
            library_gene = library_gene.unsqueeze(0).expand((n_samples, library_gene.size(0), library_gene.size(1)))
        if self.protein_noise_model == "ambient_isotype":
            self.back_mean_prior = None
        elif self.n_panel > 0:
            panel_oh = F.one_hot(panel_index.reshape(-1).to(torch.int64), self.n_panel).float()
            py_back_alpha_prior = F.linear(panel_oh, self.background_pro_alpha)
            py_back_beta_prior = F.linear(panel_oh, torch.exp(self.background_pro_log_beta))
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
        (``"mog"`` or ``"standard"``) and adds ``kl_z`` for ``eps``.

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
        if hasattr(self, "qz") and sample_index is None:
            raise ValueError("sample_index is required for HDProVAE inference once hierarchy is initialized.")
        # Mask unmeasured protein entries before TotalVI's encoder pass so unmeasured
        # counts / NaNs never leak into ql / library_gene (use_observed_lib_size=False)
        # or qu (including panel-level masks when samples span panels).
        cell_mask = self._cell_protein_mask(sample_index, panel_index=panel_index) if hasattr(self, "qz") else None
        y_safe = torch.where(cell_mask, y.clamp_min(0.0), torch.zeros_like(y)) if cell_mask is not None else y

        replay_train_or_val = (
            (self.training or self._replay_encoder_in_eval) and n_samples == 1 and self._totalvi_encoder_is_replayable()
        )
        skip_eval = (not self.training) and (not self._replay_encoder_in_eval) and n_samples >= 1
        if (replay_train_or_val or skip_eval) and self.use_observed_lib_size and hasattr(self, "qz") and x.dim() == 2:
            out = self._observed_library_inference(x, panel_index, n_samples=n_samples)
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
            side = _cuda_stream("side", y.device)
            side.wait_stream(main)
            y.record_stream(side)
            if cell_mask is not None:
                cell_mask.record_stream(side)
            with torch.cuda.stream(side):
                nuisance = self.nuisance_encoder(y, iso_idx, protein_mask=cell_mask)

        # Pass technical covariates only when encode_covariates=True; sample conditioning
        # is handled by EncoderXU_TotalVI's conditional normalization layers.
        # Modality dropout zeroes protein inputs ONLY for qu (never for nuisance_encoder or
        # protein reconstruction) so RNA-only queries land on the same u manifold without
        # biasing ambient/isotype calibration.
        y_qu = y_safe
        qu_protein_mask = cell_mask
        p_drop = float(getattr(self, "protein_dropout_rate", 0.0))
        if self.training and p_drop > 0.0:
            keep_prot = torch.rand((y_safe.shape[0], 1), device=y_safe.device, dtype=torch.float32) >= p_drop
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
        z_base, eps, eps_dist = self.qz(u, sample_index_cf)
        z = z_base + eps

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
                if getattr(self, "ambient_indexing", "batch") == "sample":
                    sample_log_scale = getattr(self, "sample_ambient_log_scale", None)
                    if sample_log_scale is not None and sample_index is not None:
                        s_offset = self._context_rows(sample_log_scale.unsqueeze(-1), sample_index)
                        if fallback_loc.ndim > s_offset.ndim:
                            s_offset = s_offset.unsqueeze(0)
                        fallback_loc = fallback_loc + s_offset
                else:
                    batch_log_scale = getattr(self, "batch_ambient_log_scale", None)
                    if batch_log_scale is not None:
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
        out["eps_dist"] = eps_dist  # Always None for deterministic MAP EncoderUZ
        if self.rna_ambient:
            raw_idx = sample_index if self.rna_ambient_by_sample else batch_index
            amb_idx = self._rna_group_index(raw_idx, x.shape[0], x.device)
            amb_b = self.rna_profile[amb_idx]
            x_sub = torch.index_select(x, dim=-1, index=self.rna_amb_feat_idx)
            x_dot_a = (x * amb_b).sum(dim=-1, keepdim=True)
            log_lib = torch.log1p(x.sum(dim=-1, keepdim=True))
            feats = torch.cat([torch.log1p(x_sub), torch.log1p(x_dot_a), log_lib], dim=-1)
            loc, raw_sd = self.rna_burden_net(feats).chunk(2, dim=-1)
            prior_loc = self.rna_log_total[amb_idx]
            qc_rna = Normal(prior_loc + loc, F.softplus(raw_sd) + 1e-4)
            out["qc_rna"] = qc_rna
            out["log_c_rna"] = qc_rna.rsample((n_samples,)) if n_samples > 1 else qc_rna.rsample()
            out["rna_amb_index"] = amb_idx
        return out

    def build_u_prior(self, u: torch.Tensor):
        """Build the configured prior over ``u``."""
        return _build_u_prior(self, u)

    def kl_u(self, qu: Normal, sampled_u: torch.Tensor) -> torch.Tensor:
        """Compute ``KL(q(u|x,s) || p(u))`` under the configured prior."""
        return _kl_u(self, qu, sampled_u)

    def _cell_protein_mask(
        self,
        sample_index: torch.Tensor | None,
        panel_index: torch.Tensor | None = None,
        *,
        include_mask_channels: bool = True,
    ) -> torch.Tensor | None:
        """Return ``(batch, P)`` boolean mask combining sample-level and panel-level masks."""
        mask: torch.Tensor | None = None
        if sample_index is not None:
            mask_table = getattr(self, "sample_protein_mask", None)
            if mask_table is not None and (
                not self._all_proteins_measured
                or (include_mask_channels and getattr(self.qu, "use_protein_mask_channels", False))
            ):
                idx = sample_index.reshape(-1).to(torch.long)
                mask = mask_table[idx]
        panel_table = getattr(self, "_panel_protein_mask", None)
        if panel_table is not None and panel_index is not None:
            p_idx = panel_index.reshape(-1).to(torch.long)
            p_mask = panel_table[p_idx]
            mask = p_mask if mask is None else (mask & p_mask)
        return mask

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
            side = _cuda_stream("side", y.device)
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

        if self._panel_protein_mask is not None and panel_index is not None:
            pro_batch_mask_minibatch = self._panel_protein_mask[panel_index.reshape(-1).to(torch.long)]
        elif self.protein_batch_mask is not None and panel_index is not None:
            pro_batch_mask_minibatch = torch.zeros_like(y, dtype=torch.bool)
            for b in torch.unique(panel_index):
                b_indices = (panel_index == b).reshape(-1)
                pro_batch_mask_minibatch[b_indices] = torch.tensor(
                    np.asarray(self.protein_batch_mask[str(int(b.item()))], dtype=bool).reshape(-1),
                    device=y.device,
                )
        else:
            pro_batch_mask_minibatch = None

        sample_index = tensors.get(REGISTRY_KEYS.SAMPLE_KEY)
        cell_sample_mask = self._cell_protein_mask(sample_index, include_mask_channels=False)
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
            batch_oh = F.one_hot(batch_index.reshape(-1).to(torch.int64), n_batch).float()
            local_library_log_means = F.linear(batch_oh, self.library_log_means)
            local_library_log_vars = F.linear(batch_oh, self.library_log_vars)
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

        if eff_prior_mode == "hierarchical":
            # Zero-sum centered hierarchical Gaussian prior on log e_{bp}:
            # centered deviations delta_{bp} = raw_{bp} - mu_{e,p} ~ N(0, sigma_w^2) model batch titration
            # ratios while enforcing prod_{b in M_p} e_{bp} = 1 (e_{bp} = 1 when |M_p| <= 1 or unmeasured)
            # so global per-protein efficiency drift cannot distort the empty-droplet ambient ratio a_p / a_iso.
            # Drops the LogNormal Jacobian so prior MAP mode is log e_{bp}^* = 0 (e_{bp}^* = 1) for every B.
            sigma_w = 0.5
            if self._all_batch_proteins_measured:
                mu_var = 1.0 + (sigma_w**2) / float(max(self.n_batch, 1))
                mu_e = self.log_per_batch_efficiency.mean(dim=1, keepdim=True).T  # (1, P)
                while mu_e.ndim < log_efficiency.ndim:
                    mu_e = mu_e.unsqueeze(0)
                dev_term = (
                    0.5 * (log_efficiency / sigma_w).square() + math.log(sigma_w * math.sqrt(2.0 * math.pi))
                    if self.n_batch > 1
                    else torch.zeros_like(log_efficiency)
                )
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
                        lkl_back_pro_full = dev_term + mean_term / float(max(self.n_batch, 1))
                else:
                    lkl_back_pro_full = dev_term + mean_term / float(max(self.n_batch, 1))
            else:
                # Masked-batch hierarchical prior centered strictly over measured batches M_p
                m_f = self._batch_protein_mask.to(dtype=log_efficiency.dtype)  # (P, B)
                k_p = m_f.sum(dim=1)  # (P,)
                k_safe = k_p.clamp_min(1.0)
                mu_e = ((self.log_per_batch_efficiency * m_f).sum(dim=1) / k_safe).unsqueeze(0)  # (1, P)
                mu_var = (1.0 + (sigma_w**2) / k_safe).unsqueeze(0)  # (1, P)
                k_row = k_p.unsqueeze(0)  # (1, P)
                while mu_e.ndim < log_efficiency.ndim:
                    mu_e = mu_e.unsqueeze(0)
                    mu_var = mu_var.unsqueeze(0)
                    k_row = k_row.unsqueeze(0)
                dev_raw = 0.5 * (log_efficiency / sigma_w).square() + math.log(sigma_w * math.sqrt(2.0 * math.pi))
                dev_term = torch.where(k_row > 1.0, dev_raw, torch.zeros_like(log_efficiency))
                mean_raw = 0.5 * mu_e.square() / mu_var + 0.5 * (math.log(2.0 * math.pi) + torch.log(mu_var))
                mean_term = torch.where(k_row > 0.0, mean_raw, torch.zeros_like(mu_e))
                if scale_global:
                    n_bp = getattr(self, "n_obs_per_batch_protein", None)
                    if n_bp is not None:
                        b_idx = batch_index.reshape(-1).to(torch.long).clamp(0, n_bp.shape[0] - 1)
                        denom = n_bp[b_idx].clamp_min(1.0)
                        n_obs_p = n_bp.sum(dim=0).clamp_min(1.0).unsqueeze(0)
                        while denom.ndim < log_efficiency.ndim:
                            denom = denom.unsqueeze(0)
                        while n_obs_p.ndim < log_efficiency.ndim:
                            n_obs_p = n_obs_p.unsqueeze(0)
                        lkl_back_pro_full = dev_term / denom + mean_term / n_obs_p
                    else:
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
                            lkl_back_pro_full = dev_term + mean_term / k_row.clamp_min(1.0)
                else:
                    lkl_back_pro_full = dev_term + mean_term / k_row.clamp_min(1.0)
            if mask_b is not None:
                lkl_back_pro_full = torch.where(mask_b, lkl_back_pro_full, torch.zeros_like(lkl_back_pro_full))
        else:
            # Closed-form -log LogNormal(0, 1).log_prob(efficiency), bit-identical without host tensor allocs.
            lkl_back_pro_full = log_efficiency + (log_efficiency**2 / 2 + math.log(math.sqrt(2 * math.pi)))
            if mask_b is not None:
                lkl_back_pro_full = torch.where(mask_b, lkl_back_pro_full, torch.zeros_like(lkl_back_pro_full))
            if scale_global:
                n_bp = None if self._all_batch_proteins_measured else getattr(self, "n_obs_per_batch_protein", None)
                if n_bp is not None:
                    b_idx = batch_index.reshape(-1).to(torch.long).clamp(0, n_bp.shape[0] - 1)
                    denom = n_bp[b_idx].clamp_min(1.0)
                    while denom.ndim < lkl_back_pro_full.ndim:
                        denom = denom.unsqueeze(0)
                    lkl_back_pro_full = lkl_back_pro_full / denom
                else:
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
            nuisance_kl = self._nuisance_kl(
                inference_outputs,
                batch_index=tensors[REGISTRY_KEYS.BATCH_KEY],
                sample_index=sample_index,
            )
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
                "z": inference_outputs.get("u", inference_outputs[MODULE_KEYS.Z_KEY]),
                "batch": tensors[REGISTRY_KEYS.BATCH_KEY],
                "labels": tensors[REGISTRY_KEYS.LABELS_KEY],
                "x": tensors[REGISTRY_KEYS.X_KEY],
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
        evaluates ``q(u | x)`` at ``z``. That ignores the MoG prior on ``u``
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
        learned mixture-of-Gaussians with ``u_prior_type="mog"`` and
        ``u_prior_mixture_k`` components).  This method adds:

        .. math::
            kl_z = -\log p(\varepsilon) = -\log N(0,\; \exp(\text{pz\_scale}))(\varepsilon)

        and folds it into both ``loss`` and ``kl_local["kl_div_z"]``.

        By default (``efficiency_prior_mode="hierarchical"`` and
        ``scale_global_priors_by_n_obs=True``), per-batch log protein efficiencies use a
        zero-sum centered Gaussian prior across measured batches and shared per-batch /
        global prior terms are normalized by batch/cohort observation counts so their total
        weight remains :math:`O(1)` across dataset sizes. Setting
        ``efficiency_prior_mode="independent"`` and ``scale_global_priors_by_n_obs=False``
        recovers stock TotalVI's per-cell ``LogNormal(0, 1)`` efficiency prior.
        """
        has_sample_mask = not self._all_proteins_measured
        use_custom_loss = (
            inference_outputs[MODULE_KEYS.Z_KEY].ndim > 2
            or self.protein_noise_model != "totalvi"
            or getattr(self, "rna_ambient", False)
            or has_sample_mask
            or getattr(self, "_panel_protein_mask", None) is not None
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
                    nuisance_kl = self._nuisance_kl(
                        inference_outputs,
                        batch_index=tensors[REGISTRY_KEYS.BATCH_KEY],
                        sample_index=tensors.get(REGISTRY_KEYS.SAMPLE_KEY),
                    )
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
            if self.extra_payload_autotune and "u" in inference_outputs:
                extra_metrics = dict(extra_metrics)
                extra_metrics["z"] = inference_outputs["u"]

        if "eps" not in inference_outputs:
            return loss_out

        if kl_forked is None:
            kl_u, kl_z = self._two_level_kl(tensors, inference_outputs)
        else:
            kl_u, kl_z = kl_forked
            _join(kl_side, kl_u, kl_z)

        kl_local = dict(kl_local)
        kl_local["kl_div_z"] = kl_u + kl_z
        loss = (
            reconst_losses["reconst_loss_gene"]
            + kl_weight * pro_recons_weight * reconst_losses["reconst_loss_protein"]
            + kl_weight * kl_local["kl_div_z"]
            + kl_local["kl_div_l_gene"]
            + kl_weight * kl_local["kl_div_back_pro"]
        ).mean()

        eps, z = inference_outputs["eps"], inference_outputs[MODULE_KEYS.Z_KEY]
        qu_loc = inference_outputs["qu"].loc if "qu" in inference_outputs else None
        if eps.ndim == 3:
            eps, z = eps[0], z[0]
        if eps.shape[0] >= 2:
            deferred = self._deferred_stream(eps)
            if deferred is None:
                extra_metrics.update(residual_collapse_metrics(eps, z, qu_loc))
            else:
                main = torch.cuda.current_stream(eps.device)
                eps.record_stream(deferred)
                z.record_stream(deferred)
                if qu_loc is not None:
                    qu_loc.record_stream(deferred)
                with torch.cuda.stream(deferred):
                    collapse = residual_collapse_metrics(eps, z, qu_loc)
                for value in collapse.values():
                    value.record_stream(main)
                extra_metrics.update(collapse)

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
        stream = _cuda_stream("deferred", x.device)
        stream.wait_stream(torch.cuda.current_stream(x.device))
        if stream not in joins:
            joins.append(stream)
        return stream

    def _capture_kl_stream(self, x: torch.Tensor) -> torch.cuda.Stream | None:
        """The KL branch's side stream while a CUDA graph is captured, else ``None``."""
        if x.is_cuda and torch.cuda.is_current_stream_capturing():
            return _cuda_stream("kl", x.device)
        return None

    def _two_level_kl(
        self,
        tensors: dict[str, torch.Tensor],
        inference_outputs: dict[str, torch.Tensor | dict],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-cell ``(kl_u, kl_z)`` of :meth:`loss`."""
        del tensors
        kl_u = self.kl_u(
            inference_outputs.get("qu", inference_outputs[MODULE_KEYS.QZ_KEY]),
            inference_outputs["u"],
        )
        eps_scale = torch.exp(self.pz_scale.clamp(min=-4.0))
        peps = Normal(eps_scale.new_zeros(()), eps_scale)
        kl_z = -peps.log_prob(inference_outputs["eps"]).sum(dim=-1)
        if kl_z.ndim > 1:
            kl_z = kl_z.mean(dim=0)
        return kl_u, kl_z

    # ------------------------------------------------------------------
    # Ambient- and isotype-aware protein noise model
    # ------------------------------------------------------------------

    def configure_protein_noise(
        self,
        protein_noise_model: str = "totalvi",
        ambient_profile: np.ndarray | None = None,
        isotype_mask: np.ndarray | None = None,
        ambient_burden_prior: tuple[float, float] = (0.0, 2.0),
        n_nuisance: int = 1,
        background_mixing_reg: float = 1e-3,
        nonspecific_nonnegative: bool = False,
        nonspecific_isotype_reg: float = 0.0,
        nuisance_ortho_reg: float | None = None,
        *,
        sample_ambient_rates: np.ndarray | None = None,
        sample_ambient_log_scale: np.ndarray | None = None,
        batch_ambient_log_scale: np.ndarray | None = None,
        sample_protein_mask: np.ndarray | None = None,
        feature_digest: str | None = None,
    ) -> None:
        """Configure the protein noise model (``'ambient_isotype'``, ``'ambient'``, or ``'totalvi'``)."""
        if protein_noise_model not in {"totalvi", "ambient", "ambient_isotype"}:
            raise ValueError("protein_noise_model must be 'totalvi', 'ambient' or 'ambient_isotype'.")
        if protein_noise_model == "totalvi" and background_mixing_reg != 1e-3:
            raise ValueError("background_mixing_reg applies to the opt-in protein noise models only.")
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
        P = self.n_input_proteins
        n_samp = max(int(self._n_sample or 1), 1)
        dev = self._module_device()

        sp_mask_arr: np.ndarray | None = None
        if sample_protein_mask is not None:
            sp_mask_arr = np.asarray(sample_protein_mask, dtype=bool)
            if sp_mask_arr.shape != (n_samp, P):
                raise ValueError(f"sample_protein_mask has shape {sp_mask_arr.shape}; expected ({n_samp}, {P}).")

        iso_bool_arr: np.ndarray | None = None
        if isotype_mask is not None:
            iso_bool_arr = np.asarray(isotype_mask, dtype=bool)
            if iso_bool_arr.shape != (P,):
                raise ValueError(f"isotype_mask has shape {iso_bool_arr.shape}; expected ({P},).")

        rates_norm: np.ndarray | None = None
        log_sc_arr: np.ndarray | None = None
        profile_norm: np.ndarray | None = None
        b_log_sc_arr: np.ndarray | None = None
        loc_f = 0.0
        scale_f = 2.0
        iso_mask_checked: np.ndarray | None = None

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
                rates_norm = rates / rates.sum(axis=1, keepdims=True)
                if sample_ambient_log_scale is not None:
                    log_sc = np.asarray(sample_ambient_log_scale, dtype=np.float32).reshape(-1)
                    if log_sc.shape != (n_samp,) or not np.all(np.isfinite(log_sc)):
                        raise ValueError(f"sample_ambient_log_scale must be finite with shape ({n_samp},).")
                    log_sc_arr = log_sc
                else:
                    log_sc_arr = np.zeros(n_samp, dtype=np.float32)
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
                profile_norm = profile / profile.sum(axis=1, keepdims=True)
                if batch_ambient_log_scale is not None:
                    b_log_sc = np.asarray(batch_ambient_log_scale, dtype=np.float32).reshape(-1)
                    if b_log_sc.shape != (profile_norm.shape[0],) or not np.all(np.isfinite(b_log_sc)):
                        raise ValueError(
                            f"batch_ambient_log_scale must be finite with shape ({profile_norm.shape[0]},); "
                            f"got {b_log_sc.shape}."
                        )
                    b_log_sc_arr = b_log_sc
                else:
                    b_log_sc_arr = np.zeros(profile_norm.shape[0], dtype=np.float32)

            loc, scale = ambient_burden_prior
            if not (np.isfinite(loc) and np.isfinite(scale) and scale > 0):
                raise ValueError("ambient_burden_prior must be a finite (loc, scale) with scale > 0.")
            loc_f, scale_f = float(loc), float(scale)

            if protein_noise_model == "ambient_isotype":
                mask = np.zeros(P, dtype=bool) if iso_bool_arr is None else iso_bool_arr
                if not mask.any():
                    # Fail closed: require explicit isotype controls rather than synthesizing them.
                    raise ValueError(
                        "protein_noise_model='ambient_isotype' needs at least one isotype control in isotype_names. "
                        "Pass protein_noise_model='totalvi' to fit without controls."
                    )
                iso_mask_checked = mask

        # All validations passed — apply state updates and remove stale mode attributes.
        self.background_mixing_reg = float(background_mixing_reg)
        self.nonspecific_nonnegative = bool(nonspecific_nonnegative)
        self.nonspecific_isotype_reg = float(nonspecific_isotype_reg)
        self.nuisance_ortho_reg = resolved_ortho
        self.protein_noise_model = protein_noise_model
        if feature_digest is not None:
            self.feature_digest = str(feature_digest)

        if sp_mask_arr is not None:
            self.register_buffer(
                "sample_protein_mask", torch.as_tensor(sp_mask_arr, dtype=torch.bool, device=dev), persistent=False
            )
        if iso_bool_arr is not None:
            self.register_buffer(
                "isotype_mask", torch.as_tensor(iso_bool_arr, dtype=torch.bool, device=dev), persistent=False
            )

        if protein_noise_model != "ambient_isotype":
            for stale_attr in ("isotype_index", "nuisance_eta", "nuisance_lambda"):
                if hasattr(self, stale_attr):
                    delattr(self, stale_attr)
        if protein_noise_model == "totalvi":
            for stale_attr in (
                "ambient_profile",
                "batch_ambient_log_scale",
                "target_mask",
                "nuisance_encoder",
                "ambient_burden_prior_loc",
                "ambient_burden_prior_scale",
            ):
                if hasattr(self, stale_attr):
                    delattr(self, stale_attr)
            self.ambient_indexing = "batch"
            return

        if rates_norm is not None:
            if hasattr(self, "batch_ambient_log_scale"):
                delattr(self, "batch_ambient_log_scale")
            self.register_buffer(
                "sample_ambient_rates", torch.as_tensor(rates_norm, dtype=torch.float32, device=dev), persistent=False
            )
            self.register_buffer(
                "sample_ambient_log_scale",
                torch.as_tensor(log_sc_arr, dtype=torch.float32, device=dev),
                persistent=False,
            )
            self.register_buffer("ambient_profile", torch.tensor(rates_norm, dtype=torch.float32, device=dev))
            self.ambient_indexing = "sample"
        else:
            assert profile_norm is not None and b_log_sc_arr is not None
            self.register_buffer("ambient_profile", torch.as_tensor(profile_norm, dtype=torch.float32, device=dev))
            self.ambient_indexing = "batch"
            self.register_buffer(
                "batch_ambient_log_scale",
                torch.as_tensor(b_log_sc_arr, dtype=torch.float32, device=dev),
                persistent=False,
            )
            if profile_norm.shape[0] == 1:
                expanded = np.repeat(profile_norm, n_samp, axis=0)
                self.register_buffer(
                    "sample_ambient_rates",
                    torch.as_tensor(expanded, dtype=torch.float32, device=dev),
                    persistent=False,
                )

        self.ambient_burden_prior_loc = loc_f
        self.ambient_burden_prior_scale = scale_f
        n_iso = 0
        target = np.ones(P, dtype=np.float32)
        if protein_noise_model == "ambient_isotype":
            assert iso_mask_checked is not None
            n_iso = int(iso_mask_checked.sum())
            if int(n_nuisance) > 1 and n_iso < 4:
                warnings.warn(
                    f"n_nuisance={int(n_nuisance)} with only {n_iso} isotype control(s) is weakly identified; "
                    "provide >= 4 distinct isotype subclasses (e.g. IgG1/IgG2a/IgG2b/IgM) or use n_nuisance=1.",
                    UserWarning,
                    stacklevel=2,
                )
            target = (~iso_mask_checked).astype(np.float32)
            self.register_buffer(
                "isotype_index", torch.as_tensor(np.flatnonzero(iso_mask_checked), dtype=torch.long, device=dev)
            )
            self.register_buffer(
                "isotype_mask", torch.as_tensor(iso_mask_checked, dtype=torch.bool, device=dev), persistent=False
            )
            self.nuisance_eta = nn.Parameter(torch.zeros(max(self.n_batch, 1), P, device=dev))
            init_lam = math.log(math.expm1(0.1)) if self.nonspecific_nonnegative else 0.1
            lam_init = torch.full((int(n_nuisance), P), init_lam, dtype=torch.float32, device=dev)
            if int(n_nuisance) > 1:
                # Break exact row symmetry so cosine orthogonality gradients are non-zero at step 0.
                k_idx = torch.arange(1, int(n_nuisance) + 1, dtype=torch.float32, device=dev).unsqueeze(1)
                p_idx = (torch.arange(P, dtype=torch.float32, device=dev) + 0.5).unsqueeze(0)
                lam_init = lam_init + 0.05 * torch.cos(math.pi * k_idx * p_idx / max(float(P), 1.0))
            self.nuisance_lambda = nn.Parameter(lam_init)
        self.register_buffer("target_mask", torch.as_tensor(target, dtype=torch.float32, device=dev))
        self.nuisance_encoder = AmbientNuisanceEncoder(P, n_isotypes=n_iso, n_nuisance=int(n_nuisance)).to(dev)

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
        b_mask = getattr(self, "_batch_protein_mask", None)
        sp_mask = None if self._all_proteins_measured else getattr(self, "sample_protein_mask", None)
        global_meas: torch.Tensor | None = None
        if b_mask is not None and not self._all_batch_proteins_measured:
            global_meas = b_mask.any(dim=1)
        elif sp_mask is not None:
            global_meas = sp_mask.any(dim=0)

        if ortho_reg > 0.0 and lam.shape[0] > 1:
            lam_ortho = lam if global_meas is None else lam * global_meas.to(dtype=lam.dtype)
            row_norm = lam_ortho / lam_ortho.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            gram = row_norm @ row_norm.T
            off_diag = gram - torch.diag_embed(torch.diagonal(gram))
            # Unit-bounded cosine Gram penalty stays O(1) and is not divided by n_obs_total.
            ortho_pen = ortho_reg * off_diag.square().sum()
            total_pen = total_pen + ortho_pen
        if reg <= 0.0:
            return total_pen
        iso_idx = self.isotype_index
        target_mask = self.target_mask
        b_idx = batch_index.reshape(-1).to(torch.long)
        eta_b = self.nuisance_eta[b_idx]
        if b_mask is not None and not self._all_batch_proteins_measured:
            b_meas = b_mask.T[b_idx].to(dtype=eta_b.dtype)
            eta_tmask = target_mask.unsqueeze(0) * b_meas
            iso_b_meas = b_meas.index_select(-1, iso_idx)
            n_iso_b = iso_b_meas.sum(dim=-1, keepdim=True)
            eta_iso_mean = (
                (eta_b.index_select(-1, iso_idx) * iso_b_meas).sum(dim=-1, keepdim=True) / n_iso_b.clamp_min(1.0)
            ).detach()
            n_target_b = eta_tmask.sum(dim=-1)
            eta_pen_raw = ((F.relu(eta_b - eta_iso_mean) ** 2) * eta_tmask).sum(dim=-1) / n_target_b.clamp_min(1.0)
            eta_pen = torch.where(
                (n_iso_b.squeeze(-1) > 0) & (n_target_b > 0), eta_pen_raw, torch.zeros_like(eta_pen_raw)
            )
        elif global_meas is not None:
            g_f = global_meas.to(dtype=eta_b.dtype)
            eta_tmask = target_mask * g_f
            iso_g = g_f.index_select(-1, iso_idx)
            n_iso_g = iso_g.sum()
            eta_iso_mean = (
                (eta_b.index_select(-1, iso_idx) * iso_g).sum(dim=-1, keepdim=True) / n_iso_g.clamp_min(1.0)
            ).detach()
            n_target_g = eta_tmask.sum()
            eta_pen_raw = ((F.relu(eta_b - eta_iso_mean) ** 2) * eta_tmask).sum(dim=-1) / n_target_g.clamp_min(1.0)
            eta_pen = torch.where((n_iso_g > 0) & (n_target_g > 0), eta_pen_raw, torch.zeros_like(eta_pen_raw))
        else:
            n_target = target_mask.sum().clamp_min(1.0)
            eta_iso_mean = eta_b.index_select(-1, iso_idx).mean(dim=-1, keepdim=True).detach()
            # One-sided upper bound: prevents target nonspecific intercept from exceeding the
            # isotype background floor (stealing native signal) without pulling low-count markers up.
            eta_pen = ((F.relu(eta_b - eta_iso_mean) ** 2) * target_mask).sum(dim=-1) / n_target

        # When nonspecific_nonnegative=False, compare magnitudes so (h, lam) -> (-h, -lam) cannot evade penalty.
        lam_mag = lam if getattr(self, "nonspecific_nonnegative", False) else lam.abs()
        if global_meas is not None:
            g_f = global_meas.to(dtype=lam_mag.dtype)
            lam_tmask = target_mask * g_f
            iso_g = g_f.index_select(-1, iso_idx)
            n_iso_g = iso_g.sum()
            n_target_g = lam_tmask.sum()
            lam_iso_mean = (
                (lam_mag.index_select(-1, iso_idx) * iso_g).sum(dim=-1, keepdim=True) / n_iso_g.clamp_min(1.0)
            ).detach()
            lam_pen_raw = ((F.relu(lam_mag - lam_iso_mean) ** 2) * lam_tmask).sum() / (
                n_target_g.clamp_min(1.0) * lam.shape[0]
            )
            lam_pen = torch.where((n_iso_g > 0) & (n_target_g > 0), lam_pen_raw, torch.zeros_like(lam_pen_raw))
        else:
            n_target = target_mask.sum().clamp_min(1.0)
            lam_iso_mean = lam_mag.index_select(-1, iso_idx).mean(dim=-1, keepdim=True).detach()
            lam_pen = ((F.relu(lam_mag - lam_iso_mean) ** 2) * target_mask).sum() / (n_target * lam.shape[0])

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

    def configure_rna_ambient(
        self,
        profile: np.ndarray,
        log_total: np.ndarray,
        log_lib_med: np.ndarray,
        prior_sd: float = 0.5,
        *,
        by_sample: bool = False,
    ) -> None:
        """Configure opt-in RT-coupled ambient RNA mixture with compact G-invariant burden network."""
        prof = np.atleast_2d(np.asarray(profile, dtype=np.float32))
        if prof.ndim != 2 or prof.shape[1] != self.n_input_genes:
            raise ValueError(f"RNA ambient profile has shape {prof.shape}; expected (K, {self.n_input_genes}).")
        if not np.all(np.isfinite(prof)) or prof.min() < 0.0:
            raise ValueError("RNA ambient profile must be finite and non-negative.")
        row_sums = prof.sum(axis=1, keepdims=True)
        if not np.all(row_sums > 0.0):
            raise ValueError("RNA ambient profile must have positive row sums.")
        prof = prof / row_sums

        n_groups = prof.shape[0]
        expected_groups = int(self._n_sample) if by_sample else int(self.n_batch)
        valid_rows = {1} if expected_groups <= 0 else {1, expected_groups}
        if n_groups not in valid_rows:
            group_label = "sample" if by_sample else "batch"
            raise ValueError(
                f"RNA ambient profile has {n_groups} row(s); expected 1 (pooled) or "
                f"{expected_groups} (one per {group_label})."
            )
        log_tot = np.asarray(log_total, dtype=np.float32).reshape(-1)
        log_lib = np.asarray(log_lib_med, dtype=np.float32).reshape(-1)
        if log_tot.shape != (n_groups,) or not np.all(np.isfinite(log_tot)):
            raise ValueError(f"log_total must be finite with shape ({n_groups},); got {log_tot.shape}.")
        if log_lib.shape != (n_groups,) or not np.all(np.isfinite(log_lib)):
            raise ValueError(f"log_lib_med must be finite with shape ({n_groups},); got {log_lib.shape}.")
        if isinstance(prior_sd, bool) or not np.isfinite(prior_sd) or float(prior_sd) <= 0.0:
            raise ValueError(f"rna_ambient_prior_sd must be finite and > 0; got {prior_sd!r}.")

        dev = self._module_device()
        self.register_buffer("rna_profile", torch.as_tensor(prof, dtype=torch.float32, device=dev))
        self.register_buffer("rna_log_total", torch.as_tensor(log_tot, dtype=torch.float32, device=dev).reshape(-1, 1))
        self.register_buffer(
            "rna_log_lib_med", torch.as_tensor(log_lib, dtype=torch.float32, device=dev).reshape(-1, 1)
        )
        # Top-K highest-ambient genes keep the burden network O(1) in total gene count G.
        k_feat = min(self.n_input_genes, MAX_RNA_BURDEN_FEATS)
        top_idx = np.argsort(prof.mean(axis=0))[::-1][:k_feat].copy()
        self.register_buffer("rna_amb_feat_idx", torch.as_tensor(top_idx, dtype=torch.long, device=dev))

        self.rna_prior_sd = float(prior_sd)
        self.rna_ambient_by_sample = bool(by_sample)
        self.rna_rt_alpha_logit = nn.Parameter(torch.tensor(0.0, dtype=torch.float32, device=dev))
        in_dim = k_feat + 2  # top-K log1p counts + log1p(x @ a_group) + log1p(lib)
        self.rna_burden_net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.GELU(),
            nn.Linear(64, 2),
        ).to(dev)
        nn.init.zeros_(self.rna_burden_net[-1].weight)
        nn.init.zeros_(self.rna_burden_net[-1].bias)
        self.rna_ambient = True

    def _rna_group_index(self, raw_idx: torch.Tensor | None, n_cells: int, device: torch.device) -> torch.Tensor:
        if self.rna_profile.shape[0] == 1 or raw_idx is None:
            return torch.zeros(n_cells, dtype=torch.long, device=device)
        return raw_idx.reshape(-1).to(torch.long)

    def _nuisance_kl(
        self,
        inference_outputs,
        batch_index: torch.Tensor | None = None,
        sample_index: torch.Tensor | None = None,
    ) -> torch.Tensor | float:
        kl: torch.Tensor | float = 0.0
        if getattr(self, "protein_noise_model", "totalvi") != "totalvi":
            qc = inference_outputs["qc"]
            prior_loc = torch.full_like(qc.loc, self.ambient_burden_prior_loc)
            if getattr(self, "ambient_indexing", "batch") == "sample":
                sample_log_scale = getattr(self, "sample_ambient_log_scale", None)
                if sample_log_scale is not None:
                    if sample_index is None and sample_log_scale.shape[0] > 1:
                        raise ValueError("sample_index is required when ambient_indexing='sample'.")
                    s_offset = self._context_rows(sample_log_scale.unsqueeze(-1), sample_index)
                    prior_loc = prior_loc + s_offset
            else:
                batch_log_scale = getattr(self, "batch_ambient_log_scale", None)
                if batch_log_scale is not None:
                    b_offset = self._context_rows(batch_log_scale.unsqueeze(-1), batch_index)
                    prior_loc = prior_loc + b_offset
            prior_c = Normal(
                prior_loc,
                torch.full_like(qc.scale, self.ambient_burden_prior_scale),
            )
            kl_p = kl_divergence(qc, prior_c).sum(dim=-1)
            cell_mask = inference_outputs.get("cell_protein_mask")
            if cell_mask is not None:
                has_prot = cell_mask.any(dim=-1)
                kl_p = torch.where(has_prot, kl_p, torch.zeros_like(kl_p))
            qh = inference_outputs.get("qh")
            if qh is not None:
                kl_h = kl_divergence(qh, Normal(torch.zeros_like(qh.loc), torch.ones_like(qh.scale))).sum(dim=-1)
                iso_idx = getattr(self, "isotype_index", None)
                if cell_mask is not None and iso_idx is not None:
                    has_iso = cell_mask[..., iso_idx].any(dim=-1)
                    kl_h = torch.where(has_iso, kl_h, torch.zeros_like(kl_h))
                kl_p = kl_p + kl_h
            kl = kl + kl_p
        if getattr(self, "rna_ambient", False):
            qc_rna = inference_outputs["qc_rna"]
            amb_idx = inference_outputs.get(
                "rna_amb_index",
                self._rna_group_index(
                    sample_index if self.rna_ambient_by_sample else batch_index,
                    qc_rna.loc.shape[0],
                    qc_rna.loc.device,
                ),
            )
            prior_loc_rna = self.rna_log_total[amb_idx]
            prior_rna = Normal(prior_loc_rna, torch.full_like(prior_loc_rna, self.rna_prior_sd))
            kl = kl + kl_divergence(qc_rna, prior_rna).sum(dim=-1)
        return kl

    def _get_generative_input(self, tensors, inference_outputs):
        base = super()._get_generative_input(tensors, inference_outputs)
        if "unstained_mask" in tensors:
            base["unstained_mask"] = tensors["unstained_mask"]
        if getattr(self, "protein_noise_model", "totalvi") != "totalvi":
            base["log_c"] = inference_outputs.get("log_c")
            base["h"] = inference_outputs.get("h")
            if REGISTRY_KEYS.SAMPLE_KEY in tensors:
                base["sample_index"] = tensors[REGISTRY_KEYS.SAMPLE_KEY]
        if getattr(self, "rna_ambient", False):
            base["log_c_rna"] = inference_outputs.get("log_c_rna")
            base["rna_amb_index"] = inference_outputs.get("rna_amb_index")
            if REGISTRY_KEYS.SAMPLE_KEY in tensors and "sample_index" not in base:
                base["sample_index"] = tensors[REGISTRY_KEYS.SAMPLE_KEY]
        return base

    def _effective_log_per_batch_efficiency(self) -> torch.Tensor:
        """Per-batch log protein efficiency ``(P, B)``; zero-sum centered across measured batches."""
        raw = self.log_per_batch_efficiency
        if getattr(self, "efficiency_prior_mode", "independent") == "hierarchical":
            # Centering log(e_{bp}) across measured batches fixes global scale (e_{0p}=1 on
            # single-batch cohorts) so per-protein efficiency drift cannot distort empty-droplet
            # soup ratios a_p / a_iso, while preserving relative multi-batch titration ratios.
            if self._all_batch_proteins_measured or getattr(self, "_batch_protein_mask", None) is None:
                return raw - raw.mean(dim=1, keepdim=True)
            m = self._batch_protein_mask
            m_f = m.to(dtype=raw.dtype)
            k_p = m_f.sum(dim=1, keepdim=True)
            mu_e = (raw * m_f).sum(dim=1, keepdim=True) / k_p.clamp_min(1.0)
            active = m & (k_p > 1.0)
            return torch.where(active, raw - mu_e, torch.zeros_like(raw))
        return raw

    @contextlib.contextmanager
    def _skip_rna_decoder(self):
        """Temporarily skip the unused RNA decoder branch during protein-only inference."""
        prev = getattr(self.decoder, "skip_rna_decoder", False)
        self.decoder.skip_rna_decoder = True
        try:
            yield
        finally:
            self.decoder.skip_rna_decoder = prev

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
        log_c=None,
        h=None,
        sample_index=None,
        unstained_mask=None,
        log_c_rna=None,
        rna_amb_index=None,
    ):
        """TOTALVAE generative step, extended by the protein and optional RNA ambient noise models."""
        mode = getattr(self, "protein_noise_model", "totalvi")
        skip_rna = bool(getattr(self.decoder, "skip_rna_decoder", False))
        self.decoder.skip_unread = (not skip_rna) and mode == "ambient_isotype" and self.gene_likelihood == "nb"
        try:
            out = super().generative(
                z, library_gene, batch_index, label, cont_covs, cat_covs, size_factor, transform_batch
            )
        finally:
            self.decoder.skip_unread = False
        b_idx = batch_index if transform_batch is None else torch.full_like(batch_index, int(transform_batch))
        # Smooth dispersion floor: theta_g = floor + exp(px_r) > floor with non-zero gradient everywhere,
        # consistent across training loss, get_rna_posterior(), and posterior predictive sampling.
        if not skip_rna:
            rna_floor = getattr(self, "rna_dispersion_floor", None)
            if rna_floor is not None:
                out["px_"]["r"] = out["px_"]["r"] + rna_floor
            if getattr(self, "rna_ambient", False):
                if log_c_rna is None:
                    raise NotImplementedError("rna_ambient=True needs log_c_rna from inference.")
                px_ = out["px_"]
                if transform_batch is not None and not self.rna_ambient_by_sample:
                    amb_idx = self._rna_group_index(b_idx, z.shape[-2], z.device)
                elif rna_amb_index is not None:
                    amb_idx = rna_amb_index
                else:
                    raw_idx = sample_index if self.rna_ambient_by_sample else b_idx
                    amb_idx = self._rna_group_index(raw_idx, z.shape[-2], z.device)
                amb_b = self.rna_profile[amb_idx]
                # Couple empty-droplet RNA burden to cell library size via learned RT-efficiency
                # elasticity alpha in (0, 1); cap rho at MAX_RNA_AMBIENT_RHO so native gradients
                # remain alive even in low-UMI cells.
                alpha = torch.sigmoid(self.rna_rt_alpha_logit)
                log_lib_ratio = torch.log(library_gene.clamp_min(1.0)) - self.rna_log_lib_med[amb_idx]
                c_eff = torch.exp((log_c_rna + alpha * log_lib_ratio).clamp(max=20.0))
                rho = (c_eff / library_gene.clamp_min(1.0)).clamp(max=MAX_RNA_AMBIENT_RHO)
                if self.use_size_factor_key:
                    native_rate = (1.0 - rho) * px_["rate"]
                    ambient_rate = rho * library_gene * amb_b
                    px_["rate"] = native_rate + ambient_rate
                else:
                    px_["rate"] = library_gene * torch.lerp(px_["scale"], amb_b, rho)
                    ambient_rate = library_gene * rho * amb_b
                    native_rate = library_gene * (1.0 - rho) * px_["scale"]
                if not self.training:
                    px_["c_eff"] = c_eff
                    px_["rho"] = rho
                    px_["ambient_rate"] = ambient_rate
                    px_["native_rate"] = native_rate
        eff_hier = getattr(self, "efficiency_prior_mode", "independent") == "hierarchical"
        if eff_hier:
            eff_centered = torch.exp(
                F.linear(
                    F.one_hot(b_idx.reshape(-1).to(torch.int64), self.n_batch).float(),
                    self._effective_log_per_batch_efficiency(),
                )
            )
            if out["per_batch_efficiency"].ndim == 3 and eff_centered.ndim == 2:
                eff_centered = eff_centered.unsqueeze(0).expand_as(out["per_batch_efficiency"])
            out["per_batch_efficiency"] = eff_centered
        py_ = out["py_"]
        margin = float(getattr(self, "fore_scale_min_margin", 0.0))
        if margin > 0.0:
            py_["fore_scale"] = py_["fore_scale"] + margin
        if mode == "totalvi":
            if eff_hier or margin > 0.0 or unstained_mask is not None:
                eff = out["per_batch_efficiency"]
                py_["rate_fore"] = py_["rate_back"] * py_["fore_scale"]
                if unstained_mask is not None:
                    unst = unstained_mask.reshape(-1).bool()
                    unst = unst.view(1, -1, 1) if py_["rate_fore"].ndim == 3 else unst.view(-1, 1)
                    py_["rate_fore"] = torch.where(unst, py_["rate_back"], py_["rate_fore"])
                out["py_norm_"] = {**py_, "rate_back": eff * py_["rate_back"], "rate_fore": eff * py_["rate_fore"]}
            return out
        fore_scale = py_["fore_scale"]
        zeros = torch.zeros_like(fore_scale)
        unst: torch.Tensor | None = None
        if unstained_mask is not None:
            unst_raw = unstained_mask.reshape(-1).bool()
            unst = unst_raw.view(1, -1, 1) if fore_scale.ndim == 3 else unst_raw.view(-1, 1)
        if log_c is None:
            raise NotImplementedError(f"protein_noise_model={mode!r} needs the ambient burden from inference.")
        if getattr(self, "ambient_indexing", "batch") == "sample":
            if sample_index is None:
                raise ValueError("sample_index is required when ambient_indexing='sample'.")
            amb_rows = self._context_rows(self.sample_ambient_rates, sample_index)
            amb_scale = torch.exp(log_c.clamp(max=20.0))
            ambient = torch.where(amb_rows > 0, amb_scale * amb_rows, zeros)
        else:
            amb_rows = self._context_rows(self.ambient_composition(), b_idx)
            amb_scale = torch.exp(log_c.clamp(max=20.0))
            ambient = torch.where(amb_rows > 0, amb_scale * amb_rows, zeros)
        if mode == "ambient":
            raw_back = py_["rate_back"]
            py_["rate_back"] = ambient + raw_back
            py_["rate_fore"] = ambient + raw_back * fore_scale
            back_mean = torch.exp((py_["back_alpha"] + 0.5 * py_["back_beta"].square()).clamp(max=20.0))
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
                eta_base = F.softplus(eta)
                if nonspecific.ndim > eta_base.ndim:
                    eta_base = eta_base.unsqueeze(0)
                # Target-only stained donors (no isotypes) fall back to the batch nonspecific
                # baseline softplus(eta) (h=0) rather than hard-zeroing; RNA-only donors stay 0.
                fallback_ns = torch.where(has_any_prot, eta_base.expand_as(nonspecific), zeros)
                nonspecific = torch.where(has_iso, nonspecific, fallback_ns)
            raw_native = torch.exp(py_["back_alpha"].clamp(max=20.0)) * fore_scale
            if margin > 0.0:
                # Floor foreground separation above background during training/decomposition to
                # prevent flat foreground collapse; counterfactual _deterministic_decode omits
                # both (A+N) and this floor to read pure ambient-free native rates.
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
        When ``outlier_bg_prob > 0``, both background and foreground components share a
        symmetric heavy-tailed outlier NB (mean ``max(mu_fg, 50)``, dispersion ``0.5``)
        so negative cells with antibody aggregates revert to their low prior while bright
        positive expressers never suffer tail inversion.
        """
        if not (0.0 <= float(outlier_bg_prob) < 0.5):
            raise ValueError(f"outlier_bg_prob must lie in [0, 0.5); got {outlier_bg_prob!r}.")
        mu_bg_safe = mu_bg.clamp_min(1e-8)
        mu_fg_safe = mu_fg.clamp_min(1e-8)
        theta_safe = theta.clamp_min(1e-8)
        y_eval = y.unsqueeze(0).expand_as(mu_bg_safe) if mu_bg_safe.ndim > y.ndim else y
        y_safe = torch.nan_to_num(y_eval, nan=0.0).clamp_min(0.0)
        log_nb_bg = NegativeBinomial(mu=mu_bg_safe, theta=theta_safe).log_prob(y_safe)
        log_nb_fg = NegativeBinomial(mu=mu_fg_safe, theta=theta_safe).log_prob(y_safe)
        if outlier_bg_prob > 0.0:
            eps_t = torch.tensor(float(outlier_bg_prob), dtype=log_nb_bg.dtype, device=log_nb_bg.device)
            log_nb_agg = NegativeBinomial(
                mu=torch.maximum(mu_fg_safe, torch.full_like(mu_fg_safe, 50.0)),
                theta=torch.full_like(theta_safe, 0.5),
            ).log_prob(y_safe)
            log_one_minus_eps = torch.log1p(-eps_t)
            log_eps = torch.log(eps_t)
            log_nb_bg = torch.logaddexp(log_one_minus_eps + log_nb_bg, log_eps + log_nb_agg)
            log_nb_fg = torch.logaddexp(log_one_minus_eps + log_nb_fg, log_eps + log_nb_agg)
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
        # Flat/isotype components (mu_fg == mu_bg) carry no foreground identifiability; return
        # NaN rather than 0.5 so downstream gating never treats them as uncertain positives.
        flat = (mu_fg_safe - mu_bg_safe) <= 1e-7
        return torch.where(flat, torch.full_like(pos_prob, float("nan")), pos_prob)

    @torch.inference_mode()
    def protein_components(
        self,
        tensors: dict[str, torch.Tensor],
        n_samples: int = 1,
        *,
        native_posterior_mode: str = "gamma_poisson",
        outlier_bg_prob: float = 0.01,
    ) -> dict[str, torch.Tensor]:
        """Posterior expected protein components on the raw count scale.

        Returns ``native``, ``native_posterior``, ``ambient``, ``nonspecific``,
        ``observed`` (``native + ambient + nonspecific``), ``foreground_probability``,
        and ``positive_probability``, each ``(cells, proteins)``, averaged over
        ``n_samples`` posterior draws; batch-protein ``efficiency`` scales every
        component identically.
        With ``native_posterior_mode="gamma_poisson"`` (default), ``native_posterior`` uses the exact
        conjugate Gamma-Poisson foreground posterior conditioned on the observed count ``y``.
        With ``outlier_bg_prob > 0`` (default ``0.01``), ``positive_probability`` mixes a symmetric
        heavy-tailed aggregate NB component into both the background and foreground likelihoods so
        negative-cell antibody aggregates revert to their low prior without causing tail inversion on
        bright positive expressers.
        """
        if native_posterior_mode not in {"prior_mean", "gamma_poisson"}:
            raise ValueError(
                f"native_posterior_mode must be 'prior_mean' or 'gamma_poisson'; got {native_posterior_mode!r}."
            )
        if not (0.0 <= float(outlier_bg_prob) < 0.5):
            raise ValueError(f"outlier_bg_prob must lie in [0, 0.5); got {outlier_bg_prob!r}.")
        # generative() reads batch tensors straight from ``tensors``; only inference()
        # auto-moves its inputs, so transfer the entire minibatch dict here.
        tensors = _move_tensors_to_device(tensors, self.device)
        with _eval_mode(self):
            inf_in = self._get_inference_input(tensors)
            inf_out = self.inference(**inf_in, n_samples=n_samples)
            gen_in = self._get_generative_input(tensors, inf_out)
            with self._skip_rna_decoder():
                gen_out = self.generative(**gen_in)
            return self._protein_components_from_generative(
                tensors,
                gen_out,
                n_samples=n_samples,
                native_posterior_mode=native_posterior_mode,
                outlier_bg_prob=outlier_bg_prob,
            )

    @torch.inference_mode()
    def _protein_components_from_generative(
        self,
        tensors: dict[str, torch.Tensor],
        gen_out: dict[str, Any],
        *,
        n_samples: int = 1,
        native_posterior_mode: str = "gamma_poisson",
        outlier_bg_prob: float = 0.01,
    ) -> dict[str, torch.Tensor]:
        """Compute expected protein components from pre-evaluated generative outputs."""
        py_ = gen_out["py_"]
        eff = gen_out["per_batch_efficiency"]
        if "native_mean" not in py_:
            back_mean = torch.exp((py_["back_alpha"] + 0.5 * py_["back_beta"].square()).clamp(max=20.0))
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
            y_safe = torch.nan_to_num(y_eval, nan=0.0).clamp_min(0.0)
            post_fg_rate = (theta + y_safe) / (theta / mu_fg + 1.0)
            if self.protein_noise_model == "ambient_isotype":
                fg_native_frac = mu_native / mu_fg
            else:
                fg_native_frac = (
                    (py_["rate_fore"] - py_["rate_back"]).clamp_min(0.0) / py_["rate_fore"].clamp_min(1e-8)
                ).clamp(0.0, 1.0)
            native_posterior = pos_safe * fg_native_frac * post_fg_rate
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
            res = {
                k: (torch.nanmean(v, dim=0) if k == "positive_probability" else v.mean(dim=0)) for k, v in res.items()
            }
        return res

    def restore_frozen_reference_rows(self) -> None:
        """Restore saved reference rows ``[:n_ref]`` on expanded query tables (defeating weight decay)."""
        slices = getattr(self, "_frozen_reference_slices", None)
        if not slices:
            return
        with torch.no_grad():
            for idx, (param, n_ref, saved) in enumerate(slices):
                if saved.device != param.device or saved.dtype != param.dtype:
                    saved = saved.to(device=param.device, dtype=param.dtype)
                    slices[idx] = (param, n_ref, saved)
                param.data[:n_ref].copy_(saved)

    def train(self, mode: bool = True):
        """Keep surgically frozen BatchNorm and Dropout layers in ``eval()`` mode during query fine-tuning."""
        super().train(mode)
        if mode:
            for bn, _ in getattr(self, "_frozen_batchnorm_momentum", ()):
                bn.eval()
            for drop in getattr(self, "_frozen_dropout_modules", ()):
                drop.eval()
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
        # Collect sample embedding tables and validate n_ref_samples before mutating module state.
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

        if isinstance(n_ref_samples, bool) or int(n_ref_samples) != n_ref_samples or int(n_ref_samples) < 0:
            raise ValueError(f"n_ref_samples must be a non-negative integer; got {n_ref_samples!r}.")
        n_ref = int(n_ref_samples)
        for weight in tables:
            if n_ref > weight.shape[0]:
                raise ValueError(f"n_ref_samples={n_ref} exceeds sample embedding table rows ({weight.shape[0]}).")

        for h in getattr(self, "_query_surgery_handles", []):
            h.remove()
        self._query_surgery_handles = []
        self._frozen_reference_slices = []
        # Frozen BatchNorm layers keep their running statistics: momentum 0 leaves them as they are.
        for bn, momentum in getattr(self, "_frozen_batchnorm_momentum", []):
            bn.momentum = momentum
        self._frozen_batchnorm_momentum = []
        self._frozen_dropout_modules: list[nn.Module] = []
        frozen_parts = [
            *((self.encoder, self.qu) if freeze_encoder else ()),
            *((self.decoder, self.qz) if freeze_decoder else ()),
        ]
        if freeze_nuisance:
            if hasattr(self, "nuisance_encoder"):
                frozen_parts.append(self.nuisance_encoder)
            if hasattr(self, "rna_burden_net"):
                frozen_parts.append(self.rna_burden_net)
        for part in frozen_parts:
            for m in part.modules():
                if isinstance(m, torch.nn.modules.batchnorm._BatchNorm) and m.track_running_stats:
                    self._frozen_batchnorm_momentum.append((m, m.momentum))
                    m.momentum = 0.0
                    m.eval()
                elif isinstance(m, nn.modules.dropout._DropoutNd):
                    m.eval()
                    self._frozen_dropout_modules.append(m)

        if freeze_encoder:
            for mod in (self.encoder, self.qu):
                for p in mod.parameters():
                    p.requires_grad_(False)
            for attr in ("u_prior_means", "u_prior_scales", "u_prior_logits"):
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
            if hasattr(self, "rna_burden_net"):
                for p in self.rna_burden_net.parameters():
                    p.requires_grad_(False)
            for attr in ("nuisance_eta", "nuisance_lambda", "rna_rt_alpha_logit"):
                p = getattr(self, attr, None)
                if isinstance(p, torch.nn.Parameter):
                    p.requires_grad_(False)

        # Unfreeze ALL sample embedding tables (qz + qu) and freeze their [:n_ref] rows via hooks
        for weight in tables:
            weight.requires_grad_(True)
            if freeze_reference_samples and n_ref > 0:
                saved_ref = weight.detach()[:n_ref].clone()
                self._frozen_reference_slices.append((weight, n_ref, saved_ref))

                def _make_hook(n_frozen: int):
                    def _hook(grad: torch.Tensor) -> torch.Tensor:
                        out = grad.clone()
                        out[:n_frozen].zero_()
                        return out

                    return _hook

                self._query_surgery_handles.append(weight.register_hook(_make_hook(n_ref)))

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

        Parameters
        ----------
        u
            Shared cell-state representation of shape ``(n_cells, n_latent_u)`` or
            ``(n_draws, n_cells, n_latent_u)``.
        target_sample_indices
            1D integer tensor of registered target sample indices ``(n_targets,)``.
        target_chunk_size
            Optional chunk size over target samples to bound peak memory.
        deterministic
            Retained for call-site compatibility; forwarded to :class:`~._components.EncoderUZ`.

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

        step = targets.numel() if target_chunk_size is None else max(1, int(target_chunk_size))
        chunks: list[torch.Tensor] = []
        with _eval_mode(self):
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

        In ``ambient_isotype`` mode, ``protein_native`` is the pure native biological
        signal ``efficiency * (1 - pi(z)) * exp(back_alpha(z)) * fore_scale(z)``
        completely decoupled from ambient soup ``A`` and nonspecific binding ``N``.
        In ``ambient`` mode, ``protein_native`` is decoupled from free ambient soup
        ``c * a`` while retaining the cell-intrinsic decoder background baseline
        ``background * (fore_scale(z) - 1)``. Isotype columns are set to ``NaN`` when
        ``mask_isotypes=True`` in ``ambient_isotype`` mode.

        Parameters
        ----------
        z
            Latent coordinates to decode, shape ``(n_cells, n_latent)``.
        library_size
            Target RNA library size tensor, shape ``(n_cells, 1)``.
        batch_index
            Integer batch index tensor, shape ``(n_cells, 1)``.
        cont_covs
            Optional continuous covariate matrix, shape ``(n_cells, n_continuous_cov)``.
        cat_covs
            Optional categorical covariate matrix, shape ``(n_cells, n_categorical_cov)``.
        z_base
            Optional base latent coordinates retained for API compatibility.
        mask_isotypes
            Whether to set isotype control columns to ``NaN`` in ``ambient_isotype`` mode.
        """
        del z_base
        with _eval_mode(self):
            out = self._deterministic_decode(z, library_size, batch_index, cont_covs, cat_covs)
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

    @torch.inference_mode()
    def _deterministic_decode(
        self,
        z: torch.Tensor,
        library_size: torch.Tensor,
        batch_index: torch.Tensor,
        cont_covs: torch.Tensor | None = None,
        cat_covs: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        with _eval_mode(self):
            if cont_covs is None:
                decoder_input = z
            else:
                decoder_input = torch.cat([z, cont_covs], dim=-1)
            bg_decoder_input = decoder_input
            categorical_input = tuple(torch.split(cat_covs, 1, dim=1)) if cat_covs is not None else ()
            decoder = self.decoder
            conditioning = (batch_index, *categorical_input)

            drvi_dropout: torch.Tensor | None = None
            if getattr(decoder, "drvi_rna", None) is not None:
                rna_scale, drvi_dropout = decoder._decode_drvi_rna(decoder_input, *conditioning)
            else:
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
                        batch_index.reshape(-1).to(torch.int64),
                        self.n_batch,
                    ).float(),
                    self._effective_log_per_batch_efficiency(),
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
                background = efficiency * torch.exp((back_alpha + 0.5 * back_beta.square()).clamp(max=20.0))
                native_component = background * (fore_scale - 1.0)
                protein_native_mean = foreground_probability * native_component
                foreground = background * fore_scale
                background_contribution = (1.0 - foreground_probability) * background
                foreground_contribution = foreground_probability * foreground
                protein_total_mean = background_contribution + foreground_contribution
            else:
                background = efficiency * torch.exp((back_alpha + 0.5 * back_beta.square()).clamp(max=20.0))
                foreground = background * fore_scale
                protein_native_mean = foreground_probability * (foreground - background)
                background_contribution = (1.0 - foreground_probability) * background
                foreground_contribution = foreground_probability * foreground
                protein_total_mean = background_contribution + foreground_contribution
            rna_rate = library_size * rna_scale
            rna_extra = {}
            if self.gene_likelihood == "zinb":
                # rna_rate stays the NB component mean; the expected count also needs the zero probability.
                if drvi_dropout is not None:
                    zero_probability = torch.sigmoid(drvi_dropout)
                else:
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
