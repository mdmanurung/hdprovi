"""Neural network components for HDProVI.

Ported from :mod:`scvi.external.mrvi_torch._components` (AttentionBlock, MLP, etc.)
and :mod:`scvi.external.mrvi_torch._module` (EncoderUZ) as the shared building blocks
for the ``u -> z`` hierarchical latent space without depending on ``mrvi_torch`` internals.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from typing import Literal

import torch
import torch.nn.functional as F
from scvi.module.base import auto_move_data
from torch import nn
from torch.distributions import Categorical, Independent, MixtureSameFamily, Normal, kl_divergence
from torch.nn import init


@contextmanager
def _eval_mode(module: nn.Module):
    """Run ``module`` in eval mode and restore the caller's training flag on exit."""
    was_training = module.training
    module.eval()
    try:
        yield
    finally:
        module.train(was_training)


def _move_tensors_to_device(tensors: dict[str, Any], device: torch.device) -> dict[str, Any]:
    """Transfer all :class:`torch.Tensor` entries in a minibatch dictionary to ``device``."""
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in tensors.items()}


def _gelu(x: torch.Tensor) -> torch.Tensor:
    """GELU with tanh approximation, matching JAX/Flax ``nn.gelu(approximate=True)``."""
    return F.gelu(x, approximate="tanh")


class Dense(nn.Linear):
    """Thin alias for :class:`~torch.nn.Linear`."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)


class ResnetBlock(nn.Module):
    """Resnet block.

    Parameters
    ----------
    n_in
        Number of input units.
    n_out
        Number of output units.
    n_hidden
        Number of hidden units.
    internal_activation
        Activation function to use after the first :class:`~Dense` layer.
    output_activation
        Activation function to use after the last :class:`~Dense` layer.
    """

    def __init__(
        self,
        n_in: int,
        n_out: int,
        n_hidden: int = 128,
        internal_activation: Callable[[torch.Tensor], torch.Tensor] = F.relu,
        output_activation: Callable[[torch.Tensor], torch.Tensor] = F.relu,
    ):
        super().__init__()
        self.n_in = n_in
        self.n_out = n_out
        self.n_hidden = n_hidden
        self.internal_activation = internal_activation
        self.output_activation = output_activation

        self.fc1 = nn.Linear(in_features=n_in, out_features=n_hidden)
        self.layer_norm1 = nn.LayerNorm(n_hidden, eps=1e-6)

        if n_in != n_hidden:
            self.fc_match = nn.Linear(in_features=n_in, out_features=n_hidden)
        else:
            self.fc_match = None

        self.fc2 = nn.Linear(in_features=n_hidden, out_features=n_out)
        self.layer_norm2 = nn.LayerNorm(n_out, eps=1e-6)

    @auto_move_data
    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        h = self.fc1(inputs)
        h = self.layer_norm1(h)
        h = self.internal_activation(h)

        if self.fc_match is not None:
            h = h + self.fc_match(inputs)
        else:
            h = h + inputs

        h = self.fc2(h)
        h = self.layer_norm2(h)
        return self.output_activation(h)


class MLP(nn.Module):
    """Multi-layer perceptron with resnet blocks.

    Applies ``n_layers`` :class:`~ResnetBlock` blocks to the input, followed by a
    :class:`~Dense` layer to project to the output dimension.

    Parameters
    ----------
    n_in
        Number of input units.
    n_out
        Number of output units.
    n_hidden
        Number of hidden units.
    n_layers
        Number of resnet blocks.
    activation
        Activation function to use.
    """

    def __init__(
        self,
        n_in: int,
        n_out: int,
        n_hidden: int = 128,
        n_layers: int = 1,
        activation: Callable[[torch.Tensor], torch.Tensor] = F.relu,
    ):
        super().__init__()
        self.n_in = n_in
        self.n_out = n_out
        self.n_hidden = n_hidden
        self.n_layers = n_layers
        self.activation = activation

        self.resnet_blocks = nn.Sequential(
            *[
                ResnetBlock(
                    n_in=n_in if i == 0 else n_hidden,
                    n_out=n_hidden,
                    internal_activation=activation,
                    output_activation=activation,
                )
                for i in range(n_layers)
            ]
        )
        self.fc = Dense(in_features=n_hidden, out_features=n_out)

    @auto_move_data
    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        h = self.resnet_blocks(inputs)
        return self.fc(h)


class NormalDistOutputNN(nn.Module):
    """Fully-connected neural net parameterizing a normal distribution.

    Applies ``n_layers`` :class:`~ResnetBlock` blocks followed by separate
    ``fc_mean`` and ``fc_scale`` (Softplus) heads.  Ported verbatim from
    :class:`scvi.external.mrvi_torch._components.NormalDistOutputNN`.

    Parameters
    ----------
    n_in
        Number of input units.
    n_out
        Number of output units.
    n_hidden
        Number of hidden units.
    n_layers
        Number of resnet blocks.
    scale_eps
        Numerical stability constant added to the scale.
    """

    def __init__(
        self,
        n_in: int,
        n_out: int,
        n_hidden: int = 128,
        n_layers: int = 1,
        scale_eps: float = 1e-5,
    ):
        super().__init__()
        self.scale_eps = scale_eps

        self.resnet_blocks = nn.ModuleList()
        for i in range(n_layers):
            block_n_in = n_in if i == 0 else n_hidden
            self.resnet_blocks.append(ResnetBlock(n_in=block_n_in, n_out=n_hidden))

        self.fc_mean = Dense(in_features=n_hidden, out_features=n_out)
        self.fc_scale = nn.Sequential(
            Dense(in_features=n_hidden, out_features=n_out),
            nn.Softplus(),
        )

    @auto_move_data
    def forward(self, inputs: torch.Tensor) -> Normal:
        """Forward pass — returns ``Normal(mean, scale + scale_eps)``."""
        h = inputs
        for block in self.resnet_blocks:
            h = block(h)
        mean = self.fc_mean(h)
        scale = self.fc_scale(h)
        return Normal(mean, scale + self.scale_eps)


def init_u_prior(
    module: nn.Module,
    n_latent_u: int,
    u_prior_mixture_k: int = 20,
    u_prior_type: str = "mog",
) -> None:
    """Register the MrVI-style prior over ``u`` on ``module``.

    Parameters
    ----------
    module
        Module on which prior parameters or buffers are registered.
    n_latent_u
        Dimensionality of the shared latent representation ``u``.
    u_prior_mixture_k
        Number of mixture components when ``u_prior_type="mog"``.
    u_prior_type
        ``"mog"`` (default) for a learned mixture-of-Gaussians, or ``"standard"``
        for an isotropic Gaussian prior.
    """
    if u_prior_type not in {"mog", "standard"}:
        raise ValueError(f"u_prior_type must be 'mog' or 'standard'; got {u_prior_type!r}.")

    prior_names = (
        "u_prior_logits",
        "u_prior_means",
        "u_prior_scales",
        "u_prior_scale",
    )
    for name in prior_names:
        if hasattr(module, name):
            delattr(module, name)

    module.n_latent_u = int(n_latent_u)
    module.u_prior_mixture_k = int(u_prior_mixture_k)
    module.u_prior_type = u_prior_type

    if u_prior_type == "mog":
        resolved_k = int(u_prior_mixture_k)
        module.resolved_u_prior_mixture_k = resolved_k
        module.u_prior_logits = nn.Parameter(torch.zeros(resolved_k))
        module.u_prior_means = nn.Parameter(torch.randn(resolved_k, n_latent_u))
        module.u_prior_scales = nn.Parameter(torch.zeros(resolved_k, n_latent_u))
    else:
        module.resolved_u_prior_mixture_k = 0
        module.register_buffer("u_prior_scale", torch.tensor(0.0))


def build_u_prior(
    module: nn.Module,
    u: torch.Tensor,
) -> Normal | MixtureSameFamily:
    """Construct the prior distribution over ``u`` for the current minibatch."""
    prior_type = getattr(module, "u_prior_type", "mog")

    if prior_type == "mog":
        cats = Categorical(logits=module.u_prior_logits.to(device=u.device, dtype=u.dtype))
        components = Independent(
            Normal(
                module.u_prior_means.to(device=u.device, dtype=u.dtype),
                torch.exp(module.u_prior_scales.to(device=u.device, dtype=u.dtype).clamp(min=-6.0, max=6.0)),
            ),
            1,
        )
        return MixtureSameFamily(cats, components)

    zero = torch.zeros((), device=u.device, dtype=u.dtype)
    scale = torch.exp(module.u_prior_scale.to(device=u.device, dtype=u.dtype))
    return Normal(zero, scale)


def kl_u(
    module: nn.Module,
    qu: Normal,
    sampled_u: torch.Tensor,
) -> torch.Tensor:
    """Compute ``KL(q(u|x,s) || p(u))`` under the configured MoG or Gaussian prior."""
    pu = build_u_prior(module, sampled_u)
    if getattr(module, "u_prior_type", "mog") == "mog":
        kl = qu.log_prob(sampled_u).sum(-1) - pu.log_prob(sampled_u)
    else:
        kl = kl_divergence(qu, pu).sum(-1)
    if kl.ndim > 1:
        kl = kl.mean(dim=0)
    return kl


def _covariate_n_input(
    n_batch: int,
    n_continuous_cov: int,
    n_cats_per_cov: list[int],
    encode_covariates: bool,
) -> int:
    """Width contributed by covariates to an encoder's first linear layer."""
    if not encode_covariates:
        return 0
    return int(n_batch) + int(n_continuous_cov) + int(sum(n_cats_per_cov))


def _append_covariates(
    x: torch.Tensor,
    *,
    batch_index: torch.Tensor | None,
    cont_covs: torch.Tensor | None,
    cat_covs: torch.Tensor | None,
    n_batch: int,
    n_continuous_cov: int,
    n_cats_per_cov: list[int],
    encode_covariates: bool,
) -> torch.Tensor:
    """Concatenate registered covariates onto an encoder input."""
    if not encode_covariates:
        return x

    covariates: list[torch.Tensor] = []
    if n_batch > 0:
        if batch_index is None:
            raise ValueError("batch_index is required when encode_covariates=True.")
        covariates.append(F.one_hot(batch_index.reshape(-1).to(torch.int64), n_batch).float())

    if len(n_cats_per_cov) > 0:
        if cat_covs is None:
            raise ValueError("cat_covs is required when categorical covariates are registered.")
        for cov, n_cat in zip(torch.split(cat_covs, 1, dim=-1), n_cats_per_cov, strict=True):
            covariates.append(F.one_hot(cov.reshape(-1).to(torch.int64), n_cat).float())

    if n_continuous_cov > 0:
        if cont_covs is None:
            raise ValueError("cont_covs is required when continuous covariates are registered.")
        covariates.append(cont_covs.float())

    if covariates:
        return torch.cat([x, *covariates], dim=-1)
    return x


class ConditionalNormalization(nn.Module):
    """Condition-specific normalization.

    Applies layer (or batch) normalization followed by condition-specific
    scaling (``gamma``) and shifting (``beta``) from learnable embedding tables.
    Ported verbatim from
    :class:`scvi.external.mrvi_torch._components.ConditionalNormalization`.

    Parameters
    ----------
    n_features
        Number of features.
    n_conditions
        Number of conditions (e.g. number of donors).
    normalization_type
        ``"layer"`` (default) or ``"batch"``.
    """

    def __init__(
        self,
        n_features: int,
        n_conditions: int,
        normalization_type: Literal["batch", "layer"] = "layer",
    ):
        super().__init__()
        self.normalization_type = normalization_type

        self.gamma_embedding = nn.Embedding(n_conditions, n_features)
        self.beta_embedding = nn.Embedding(n_conditions, n_features)
        nn.init.normal_(self.gamma_embedding.weight, mean=1.0, std=0.02)
        nn.init.zeros_(self.beta_embedding.weight)

        if normalization_type == "batch":
            self.norm_layer = nn.BatchNorm1d(n_features, affine=False, track_running_stats=True)
        elif normalization_type == "layer":
            self.norm_layer = nn.LayerNorm(n_features, elementwise_affine=False, eps=1e-6)
        else:
            raise ValueError("`normalization_type` must be one of ['batch', 'layer'].")

    @auto_move_data
    def forward(
        self,
        x: torch.Tensor,
        condition: torch.Tensor,
        training: bool | None = None,
    ) -> torch.Tensor:
        """Forward pass."""
        if self.normalization_type == "batch" and training is not None:
            was_training = self.training
            try:
                self.train(bool(training))
                x = self.norm_layer(x)
            finally:
                self.train(was_training)
        else:
            x = self.norm_layer(x)
        cond_int = condition.reshape(-1).to(torch.int64) if x.ndim == 2 else condition.squeeze(-1).to(torch.int64)
        gamma = self.gamma_embedding(cond_int)
        beta = self.beta_embedding(cond_int)
        return gamma * x + beta


class EncoderXU_TotalVI(nn.Module):
    """Mode-selectable u-encoder for TotalVI (RNA + protein).

    Mirrors MrVI's ``EncoderXU`` but accepts concatenated gene and protein
    count matrices as input.  Each hidden layer is conditioned on donor
    identity via :class:`~ConditionalNormalization`, so sample information
    is woven into the base representation ``u`` itself — not just the ``eps``
    residual.

    Architecture (matching MrVI's EncoderXU):

    .. code-block::

        x = log1p(concat([x_rna, x_protein]))
        x = fc1(x)
        x = ConditionalNorm1(x, sample) → activation
        x = fc2(x)
        x = ConditionalNorm2(x, sample) → activation
        u ~ NormalDistOutputNN(x + sample_embed[sample])

    Parameters
    ----------
    n_input_genes
        Number of input genes.
    n_input_proteins
        Number of input proteins.
    n_latent
        Dimensionality of the output latent space.
    n_sample
        Number of donors/samples.
    n_batch
        Number of registered technical batches (used when ``encode_covariates=True``).
    n_continuous_cov
        Number of registered continuous covariates.
    n_cats_per_cov
        Category cardinalities for each registered categorical covariate.
    encode_covariates
        Whether to concatenate registered batch and covariates onto the encoder input.
    n_hidden
        Number of hidden units in each linear layer.
    n_layers
        Number of resnet blocks in :class:`~NormalDistOutputNN`.
    activation
        Activation function applied after each :class:`~ConditionalNormalization`.
    use_protein_mask_channels
        Whether to append explicit binary protein-measurement mask channels to the input.
    """

    def __init__(
        self,
        n_input_genes: int,
        n_input_proteins: int,
        n_latent: int,
        n_sample: int,
        n_batch: int = 0,
        n_continuous_cov: int = 0,
        n_cats_per_cov: Iterable[int] | None = None,
        encode_covariates: bool = False,
        n_hidden: int = 128,
        n_layers: int = 1,
        activation: Callable[[torch.Tensor], torch.Tensor] = _gelu,
        use_protein_mask_channels: bool = False,
    ):
        super().__init__()
        self.activation = activation
        self.n_batch = int(n_batch)
        self.n_continuous_cov = int(n_continuous_cov)
        self.n_cats_per_cov = list(n_cats_per_cov or [])
        self.encode_covariates = bool(encode_covariates)
        self.use_protein_mask_channels = bool(use_protein_mask_channels)
        n_prot_channels = 2 * n_input_proteins if self.use_protein_mask_channels else n_input_proteins
        n_input = (
            n_input_genes
            + n_prot_channels
            + _covariate_n_input(
                self.n_batch,
                self.n_continuous_cov,
                self.n_cats_per_cov,
                self.encode_covariates,
            )
        )

        self.fc1 = nn.Linear(n_input, n_hidden)
        self.cond_norm1 = ConditionalNormalization(n_hidden, n_sample)
        self.fc2 = nn.Linear(n_hidden, n_hidden)
        self.cond_norm2 = ConditionalNormalization(n_hidden, n_sample)

        self.sample_embed = nn.Embedding(n_sample, n_hidden)
        init.normal_(self.sample_embed.weight, std=0.1)

        self.output_nn = NormalDistOutputNN(n_hidden, n_latent, n_hidden, n_layers)

    @auto_move_data
    def forward(
        self,
        x_rna: torch.Tensor,
        x_protein: torch.Tensor,
        sample_covariate: torch.Tensor,
        batch_index: torch.Tensor | None = None,
        cont_covs: torch.Tensor | None = None,
        cat_covs: torch.Tensor | None = None,
        protein_mask: torch.Tensor | None = None,
    ) -> Normal:
        """Compute the sample-conditioned ``u`` distribution.

        Parameters
        ----------
        x_rna
            Raw gene count matrix, shape ``(batch, n_input_genes)``.
        x_protein
            Raw protein count matrix, shape ``(batch, n_input_proteins)``.
        sample_covariate
            Integer donor index, shape ``(batch,)`` or ``(batch, 1)``.
        batch_index
            Optional integer batch index, shape ``(batch, 1)``, used when ``encode_covariates=True``.
        cont_covs
            Optional continuous covariate matrix, shape ``(batch, n_continuous_cov)``.
        cat_covs
            Optional categorical covariate matrix, shape ``(batch, n_categorical_cov)``.
        protein_mask
            Optional boolean/binary measurement mask of shape ``(batch, n_input_proteins)``.
            When provided, unmeasured protein channels are masked to zero and RNA-only
            cells (all zeros in ``protein_mask``) gate out the entire protein branch.

        Returns
        -------
        :class:`~torch.distributions.Normal`
            Distribution over ``u`` with parameters of shape
            ``(batch, n_latent)``.
        """
        if protein_mask is not None:
            # Gate out the entire protein branch on RNA-only cells (has_prot=0) and optionally
            # append binary measurement channels so partial-panel cells distinguish true zeros
            # from unmeasured antibodies.
            m_bool = protein_mask.bool()
            m_float = m_bool.to(dtype=x_protein.dtype)
            has_prot = (m_bool.any(dim=-1, keepdim=True)).to(dtype=x_protein.dtype)
            x_prot_safe = torch.where(m_bool, x_protein.clamp_min(0.0), torch.zeros_like(x_protein))
            x_prot_log = has_prot * m_float * torch.log1p(x_prot_safe)
            if self.use_protein_mask_channels:
                x = torch.cat([torch.log1p(x_rna), x_prot_log, has_prot * m_float], dim=-1)
            else:
                x = torch.cat([torch.log1p(x_rna), x_prot_log], dim=-1)
        elif self.use_protein_mask_channels:
            m_ones = torch.ones_like(x_protein)
            x = torch.cat([torch.log1p(x_rna), torch.log1p(x_protein), m_ones], dim=-1)
        else:
            x = torch.log1p(torch.cat([x_rna, x_protein], dim=-1))
        x = _append_covariates(
            x,
            batch_index=batch_index,
            cont_covs=cont_covs,
            cat_covs=cat_covs,
            n_batch=self.n_batch,
            n_continuous_cov=self.n_continuous_cov,
            n_cats_per_cov=self.n_cats_per_cov,
            encode_covariates=self.encode_covariates,
        )
        x = self.fc1(x)
        x = self.cond_norm1(x, sample_covariate)
        x = self.activation(x)
        x = self.fc2(x)
        x = self.cond_norm2(x, sample_covariate)
        x = self.activation(x)
        sample_effect = self.sample_embed(sample_covariate.reshape(-1).to(torch.int64))
        return self.output_nn(x + sample_effect)


class AttentionBlock(nn.Module):
    """Attention block matching the JAX/Flax MultiHeadDotProductAttention architecture.

    Implements the same computation as the Flax version:

    1. Project query/kv to (outerprod_dim, 1) via DenseGeneral-equivalent.
    2. Multi-head attention with internal Q/K/V projections from dim 1.
    3. Output projection to n_channels features (NOT n_channels * n_heads).
    4. MLP processing on flattened attention output (outerprod_dim * n_channels).

    Parameters
    ----------
    query_dim
        Dimension of the query input.
    kv_dim
        Dimension of the kv input.
    out_dim
        Dimension of the output.
    outerprod_dim
        Dimension of the outer product.
    n_channels
        Number of channels (output features from attention).
    n_heads
        Number of heads.
    dropout_rate
        Dropout rate.
    n_hidden_mlp
        Number of hidden units in the MLP.
    n_layers_mlp
        Number of layers in the MLP.
    stop_gradients_mlp
        Whether to detach ``query_embed`` before ``query_proj`` (stopping gradients
        into ``query_embed`` through the attention query branch while keeping the
        skip connection into ``mlp_residual`` differentiable).
    activation
        Activation function to use.
    """

    def __init__(
        self,
        query_dim: int,
        kv_dim: int,
        out_dim: int,
        outerprod_dim: int = 16,
        n_channels: int = 4,
        n_heads: int = 2,
        dropout_rate: float = 0.0,
        n_hidden_mlp: int = 32,
        n_layers_mlp: int = 1,
        stop_gradients_mlp: bool = False,
        activation: Callable[[torch.Tensor], torch.Tensor] = _gelu,
    ):
        super().__init__()
        self.query_dim = query_dim
        self.kv_dim = kv_dim
        self.out_dim = out_dim
        self.outerprod_dim = outerprod_dim
        self.n_channels = n_channels
        self.n_heads = n_heads
        self.dropout_rate = dropout_rate
        self.n_hidden_mlp = n_hidden_mlp
        self.n_layers_mlp = n_layers_mlp
        self.stop_gradients_mlp = stop_gradients_mlp
        self.activation = activation

        # Projection to (outerprod_dim, 1) — matches JAX DenseGeneral((outerprod_dim, 1))
        self.query_proj = nn.Linear(in_features=query_dim, out_features=outerprod_dim, bias=False)
        self.kv_proj = nn.Linear(in_features=kv_dim, out_features=outerprod_dim, bias=False)

        # Q/K/V projections matching Flax MultiHeadDotProductAttention.
        # depth_per_head = n_channels, where
        # qkv_features = n_channels * n_heads.
        self.depth_per_head = n_channels
        qkv_dim = n_heads * self.depth_per_head
        self.q_proj = nn.Linear(in_features=1, out_features=qkv_dim, bias=True)
        self.k_proj = nn.Linear(in_features=1, out_features=qkv_dim, bias=True)
        self.v_proj = nn.Linear(in_features=1, out_features=qkv_dim, bias=True)

        # Output projection: (n_heads * depth_per_head) → n_channels
        self.out_proj = nn.Linear(in_features=qkv_dim, out_features=n_channels, bias=True)

        # MLP input dim: outerprod_dim * n_channels (NOT * n_heads)
        self.mlp_eps = MLP(
            n_in=outerprod_dim * n_channels,
            n_out=outerprod_dim,
            n_hidden=n_hidden_mlp,
            n_layers=n_layers_mlp,
            activation=activation,
        )
        self.mlp_residual = MLP(
            n_in=outerprod_dim + query_dim,
            n_out=out_dim,
            n_hidden=n_hidden_mlp,
            n_layers=n_layers_mlp,
            activation=activation,
        )

    @auto_move_data
    def forward(
        self,
        query_embed: torch.Tensor,
        kv_embed: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        query_embed
            Query embeddings of shape ``(batch, query_dim)`` or
            ``(mc_samples, batch, query_dim)``.
        kv_embed
            Key-value embeddings of shape ``(batch, kv_dim)`` or
            ``(mc_samples, batch, kv_dim)``.

        Returns
        -------
        Residual tensor of shape ``(batch, out_dim)`` or ``(mc_samples, batch, out_dim)``.
        """
        has_mc_samples = query_embed.ndim == 3

        if self.stop_gradients_mlp:
            query_embed_stop = query_embed.detach()
        else:
            query_embed_stop = query_embed

        # Project to (*, outerprod_dim, 1)
        query_for_att = self.query_proj(query_embed_stop).unsqueeze(-1)
        kv_for_att = self.kv_proj(kv_embed).unsqueeze(-1)

        # Flatten mc_samples × batch for attention
        if has_mc_samples:
            mc_samples, batch_size = query_embed.shape[0], query_embed.shape[1]
            query_embed_flat = query_embed.reshape(mc_samples * batch_size, -1)
            query_for_att = query_for_att.reshape(mc_samples * batch_size, self.outerprod_dim, 1)
            kv_for_att = kv_for_att.reshape(mc_samples * batch_size, self.outerprod_dim, 1)
        else:
            query_embed_flat = query_embed

        # Q/K/V projections: (batch, outerprod_dim, 1) → (batch, outerprod_dim, qkv_dim)
        q = self.q_proj(query_for_att)
        k = self.k_proj(kv_for_att)
        v = self.v_proj(kv_for_att)

        # Reshape for multi-head attention:
        # (batch, outerprod_dim, n_heads * depth) → (batch, n_heads, outerprod_dim, depth)
        flat_batch = q.shape[0]

        def _to_heads(t: torch.Tensor) -> torch.Tensor:
            return t.view(flat_batch, self.outerprod_dim, self.n_heads, self.depth_per_head).transpose(1, 2)

        q, k, v = _to_heads(q), _to_heads(k), _to_heads(v)

        # Scaled dot-product attention
        dropout_p = self.dropout_rate if self.training else 0.0
        attn_out = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p)
        # (batch, n_heads, outerprod_dim, depth_per_head)

        # Transpose back and flatten heads: → (batch, outerprod_dim, n_heads * depth_per_head)
        attn_out = attn_out.transpose(1, 2).reshape(flat_batch, self.outerprod_dim, self.n_heads * self.depth_per_head)

        # Output projection: → (batch, outerprod_dim, n_channels)
        eps = self.out_proj(attn_out)

        # Flatten to (batch, outerprod_dim * n_channels)
        eps = eps.reshape(flat_batch, self.outerprod_dim * self.n_channels)

        eps_ = self.mlp_eps(eps)
        inputs = torch.cat([query_embed_flat, eps_], dim=-1)
        residual = self.mlp_residual(inputs)

        if has_mc_samples:
            residual = residual.reshape(mc_samples, batch_size, -1)

        return residual


class EncoderUZ(nn.Module):
    """Attention-based encoder from ``u`` to ``z``.

    Decomposes the cell-level base representation ``u`` into a sample-aware
    residual ``eps`` via attention over a per-sample embedding table, giving
    ``z = z_base + eps``.

    When ``n_latent_u is None`` (isomorphic dims), ``z_base = u`` directly
    (no projection), keeping the decoder input dimension unchanged.

    Parameters
    ----------
    n_latent
        Number of latent variables (output dim = z dim).
    n_sample
        Number of samples/donors.
    n_latent_u
        Number of latent variables for ``u``. If ``None``, isomorphic dims
        are assumed (``n_latent_u == n_latent``) and no projection is applied.
    n_latent_sample
        Dimension of the per-sample embedding.
    n_channels
        Number of channels in the attention block.
    n_heads
        Number of heads in the attention block.
    dropout_rate
        Dropout rate for attention.
    stop_gradients
        Whether to stop gradients through ``u`` before attention.
    stop_gradients_mlp
        Whether to detach the query input before ``query_proj`` inside
        ``AttentionBlock`` (stopping gradients through the attention query branch).
    n_hidden
        Number of hidden units in the MLP.
    n_layers
        Number of layers in the MLP.
    activation
        Activation function for the MLP.
    """

    def __init__(
        self,
        n_latent: int,
        n_sample: int,
        n_latent_u: int | None = None,
        n_latent_sample: int = 16,
        n_channels: int = 4,
        n_heads: int = 2,
        dropout_rate: float = 0.0,
        stop_gradients: bool = False,
        stop_gradients_mlp: bool = False,
        n_hidden: int = 32,
        n_layers: int = 1,
        activation: Callable[[torch.Tensor], torch.Tensor] = _gelu,
    ):
        super().__init__()
        self.n_latent = n_latent
        self.n_sample = n_sample
        self.n_latent_u = n_latent_u if n_latent_u is not None else n_latent
        self.n_latent_sample = n_latent_sample
        self.n_channels = n_channels
        self.n_heads = n_heads
        self.dropout_rate = dropout_rate
        self.stop_gradients = stop_gradients
        self.stop_gradients_mlp = stop_gradients_mlp
        self.n_hidden = n_hidden
        self.n_layers = n_layers
        self.activation = activation

        self.layer_norm = nn.LayerNorm(self.n_latent_u, eps=1e-6)
        self.embedding = nn.Embedding(self.n_sample, self.n_latent_sample)
        # Initialize with same std as JAX version
        init.normal_(self.embedding.weight, std=0.1)
        self.layer_norm_embed = nn.LayerNorm(self.n_latent_sample, eps=1e-6)

        self.attention_block = AttentionBlock(
            query_dim=self.n_latent_u,
            kv_dim=self.n_latent_sample,
            out_dim=self.n_latent,
            outerprod_dim=self.n_latent_sample,
            n_channels=self.n_channels,
            n_heads=self.n_heads,
            dropout_rate=self.dropout_rate,
            stop_gradients_mlp=self.stop_gradients_mlp,
            n_hidden_mlp=self.n_hidden,
            n_layers_mlp=self.n_layers,
            activation=self.activation,
        )

        # Projection from n_latent_u -> n_latent only when dims are NOT isomorphic
        if n_latent_u is not None:
            self.fc = nn.Linear(self.n_latent_u, self.n_latent)
        else:
            self.fc = None  # isomorphic: z_base = u directly

    @auto_move_data
    def forward(
        self,
        u: torch.Tensor,
        sample_covariate: torch.Tensor,
        deterministic: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, None]:
        """Compute deterministic MAP ``z_base`` and ``eps`` from ``u`` and sample covariate.

        Parameters
        ----------
        u
            Base cell representation of shape ``(batch, n_latent_u)`` or
            ``(mc_samples, batch, n_latent_u)``.
        sample_covariate
            Integer sample index of shape ``(batch,)`` or ``(batch, 1)``.
        deterministic
            Retained for call-site compatibility (residual is always deterministic MAP).

        Returns
        -------
        z_base : torch.Tensor
            Base z before residual: shape ``(batch, n_latent)`` or
            ``(mc_samples, batch, n_latent)``.
        eps : torch.Tensor
            Sample-specific residual: same shape as ``z_base``.
        eps_dist : None
            Always ``None`` (deterministic MAP residual).
        """
        del deterministic
        sample_covariate = sample_covariate.to(torch.int64).flatten()
        has_mc_samples = u.ndim == 3
        # Detaching u before the sample attention residual prevents donor-specific gradients
        # from pulling donor identity back into the cell-state representation u.
        u_stop = u if not self.stop_gradients else u.detach()
        u_ = self.layer_norm(u_stop)

        sample_embed = self.layer_norm_embed(self.embedding(sample_covariate))

        if has_mc_samples:
            sample_embed = sample_embed.unsqueeze(0).expand(u_.shape[0], -1, -1)

        residual = self.attention_block(query_embed=u_, kv_embed=sample_embed)

        if self.fc is not None:
            z_base = self.fc(u)
            return z_base, residual, None
        return u, residual, None


class AmbientNuisanceEncoder(nn.Module):
    """Amortised posteriors for the ambient burden ``log c`` and isotype factor ``h``.

    ``q(log c | y) = Normal`` from ``log1p`` protein counts and the log total;
    ``q(h | y_iso) = Normal`` from the isotype block only, so ``h`` is identified by the
    controls rather than by target proteins.

    The isotype block is joined by the log total over all proteins.

    Parameters
    ----------
    n_proteins
        Number of protein features in ``y``.
    n_isotypes
        Number of isotype control features used to infer ``q(h | y_iso)``.
    n_nuisance
        Dimensionality of the latent nonspecific-binding factor ``h``.
    n_hidden
        Hidden width of the encoder MLPs.
    """

    def __init__(
        self,
        n_proteins: int,
        n_isotypes: int = 0,
        n_nuisance: int = 1,
        n_hidden: int = 64,
    ):
        super().__init__()
        self.c_net = nn.Sequential(nn.Linear(n_proteins + 1, n_hidden), nn.GELU(), nn.Linear(n_hidden, 2))
        self.n_isotypes = int(n_isotypes)
        self.n_nuisance = int(n_nuisance)
        if self.n_isotypes > 0:
            self.h_net = nn.Sequential(
                nn.Linear(self.n_isotypes + 1, n_hidden),
                nn.GELU(),
                nn.Linear(n_hidden, 2 * self.n_nuisance),
            )

    def forward(
        self,
        y: torch.Tensor,
        isotype_index: torch.Tensor | None = None,
        protein_mask: torch.Tensor | None = None,
    ):
        """Infer posterior distributions ``(qc, qh)`` from raw protein counts.

        Parameters
        ----------
        y
            Raw protein count matrix, shape ``(batch, n_proteins)``.
        isotype_index
            Optional 1D integer tensor indexing isotype control columns in ``y``.
        protein_mask
            Optional boolean measurement mask of shape ``(batch, n_proteins)``.
        """
        if protein_mask is not None:
            # Mask unmeasured antibodies to zero before log1p/summation so partial-panel
            # samples do not leak NaN or unmeasured zeros into the ambient burden encoder.
            m_bool = protein_mask.bool()
            y_safe = torch.where(m_bool, y.clamp_min(0.0), torch.zeros_like(y))
        else:
            m_bool = None
            y_safe = y
        log_total = torch.log1p(y_safe.sum(dim=-1, keepdim=True))
        c_out = self.c_net(torch.cat([torch.log1p(y_safe), log_total], dim=-1))
        qc = Normal(c_out[..., :1], F.softplus(c_out[..., 1:]) + 1e-4)
        qh = None
        if self.n_isotypes > 0:
            if isotype_index is None:
                raise ValueError("isotype_index is required when n_isotypes > 0.")
            y_iso = y_safe[..., isotype_index]
            h_out = self.h_net(torch.cat([torch.log1p(y_iso), log_total], dim=-1))
            k = self.n_nuisance
            h_loc = h_out[..., :k]
            h_scale = F.softplus(h_out[..., k:]) + 1e-4
            if m_bool is not None:
                has_iso = m_bool[..., isotype_index].any(dim=-1, keepdim=True)
                h_loc = torch.where(has_iso, h_loc, torch.zeros_like(h_loc))
                h_scale = torch.where(has_iso, h_scale, torch.ones_like(h_scale))
            qh = Normal(h_loc, h_scale)
        return qc, qh
