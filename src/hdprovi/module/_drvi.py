"""Self-contained DRVI-style split-additive RNA decoder for HDProVI.

Implements an additive split-latent RNA decoder (``logsumexp`` pooling over parallel
split sub-networks, Moinfar & Theis 2024) in pure PyTorch with zero dependency on
``scvi.external.drvi`` private internals. Designed to pair exclusively with HDProVI's
RNA likelihood while leaving the physical ``ambient_isotype`` protein decoder untouched.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Literal

import torch
import torch.nn.functional as F
from torch import nn


class StackedLinearLayer(nn.Module):
    """Parallel per-split linear transform ``(*, n_stacks, in_features) -> (*, n_stacks, out_features)``.

    Uses a single batched matrix multiplication (``torch.bmm``) across all stacks and
    matches PyTorch's default ``nn.Linear`` uniform ``[-1/sqrt(fan_in), 1/sqrt(fan_in)]``
    initialization.
    """

    __constants__ = ["n_stacks", "in_features", "out_features"]
    n_stacks: int
    in_features: int
    out_features: int

    def __init__(
        self,
        n_stacks: int,
        in_features: int,
        out_features: int,
        bias: bool = True,
        device: Any = None,
        dtype: Any = None,
    ) -> None:
        super().__init__()
        factory_kwargs = {"device": device, "dtype": dtype}
        self.n_stacks = int(n_stacks)
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.weight = nn.Parameter(torch.empty((self.n_stacks, self.out_features, self.in_features), **factory_kwargs))
        if bias:
            self.bias: nn.Parameter | None = nn.Parameter(
                torch.empty((self.n_stacks, self.out_features), **factory_kwargs)
            )
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        bound = 1.0 / math.sqrt(self.in_features)
        nn.init.uniform_(self.weight, -bound, bound)
        if self.bias is not None:
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        *lead_shape, n_stacks, in_features = x.shape
        x_flat = x.reshape(-1, n_stacks, in_features)
        out = torch.bmm(x_flat.transpose(0, 1), self.weight.transpose(1, 2)).transpose(0, 1)
        out = out.reshape(*lead_shape, n_stacks, self.out_features)
        if self.bias is not None:
            out = out + self.bias
        return out

    def extra_repr(self) -> str:
        return (
            f"n_stacks={self.n_stacks}, in_features={self.in_features}, "
            f"out_features={self.out_features}, bias={self.bias is not None}"
        )


def _one_hot_cat(cat: torch.Tensor, n_cat: int, dtype: torch.dtype) -> torch.Tensor:
    idx = cat.squeeze(-1).long()
    return F.one_hot(idx, num_classes=n_cat).to(dtype=dtype)


class _SplitMLPBody(nn.Module):
    """Per-split fully connected body with covariate injection and per-split LayerNorm."""

    def __init__(
        self,
        n_in: int,
        n_out: int,
        *,
        n_split: int,
        n_layers: int = 1,
        n_hidden: int = 128,
        n_cat_list: Sequence[int] | None = None,
        n_continuous_cov: int = 0,
        reuse_weights: Sequence[bool],
        inject_covariates: bool = True,
        use_layer_norm: bool = True,
        activation: Literal["relu", "elu"] = "relu",
    ) -> None:
        super().__init__()
        self.n_split = int(n_split)
        self.n_layers = int(n_layers)
        self.n_cat_list_raw = [int(c) for c in (n_cat_list or ())]
        self.n_cat_list = [c for c in self.n_cat_list_raw if c > 1]
        self.n_cat_total = int(sum(self.n_cat_list))
        self.n_continuous_cov = int(n_continuous_cov)
        self.inject_covariates = bool(inject_covariates)
        self.reuse_weights = list(reuse_weights)
        self.activation_name = activation

        dims = [int(n_in)] + [int(n_hidden)] * max(self.n_layers - 1, 0) + [int(n_out)]
        self.linears = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.acts = nn.ModuleList()

        for layer_idx in range(self.n_layers):
            in_d = dims[layer_idx]
            out_d = dims[layer_idx + 1]
            if self._injects_layer(layer_idx):
                in_d += self.n_cat_total + self.n_continuous_cov
            if self.reuse_weights[layer_idx]:
                lin: nn.Module = nn.Linear(in_d, out_d)
            else:
                lin = StackedLinearLayer(self.n_split, in_d, out_d)
            self.linears.append(lin)
            self.norms.append(nn.LayerNorm(out_d, elementwise_affine=False) if use_layer_norm else nn.Identity())
            self.acts.append(nn.ELU() if activation == "elu" else nn.ReLU())

    def _injects_layer(self, layer_idx: int) -> bool:
        return self.inject_covariates or (layer_idx == 0 and (self.n_cat_total > 0 or self.n_continuous_cov > 0))

    def _broadcast_covs(
        self,
        x: torch.Tensor,
        cat_list: Sequence[torch.Tensor],
        cont: torch.Tensor | None,
    ) -> torch.Tensor:
        lead = x.shape[:-1]  # (*batch, n_split)
        parts: list[torch.Tensor] = [x]
        if cont is not None and self.n_continuous_cov > 0:
            c_t = cont.to(dtype=x.dtype)
            if c_t.ndim < x.ndim:
                c_t = c_t.unsqueeze(-2)
            while c_t.ndim < x.ndim:
                c_t = c_t.unsqueeze(0)
            parts.append(c_t.expand(*lead, c_t.shape[-1]))
        if cat_list and self.n_cat_list_raw:
            # Match scvi FCLayers positional convention: skip any slot whose cardinality <= 1.
            for cat, n_cat in zip(cat_list, self.n_cat_list_raw, strict=False):
                if n_cat <= 1:
                    continue
                oh = _one_hot_cat(cat, n_cat, x.dtype)
                if oh.ndim < x.ndim:
                    oh = oh.unsqueeze(-2)
                while oh.ndim < x.ndim:
                    oh = oh.unsqueeze(0)
                parts.append(oh.expand(*lead, n_cat))
        if len(parts) == 1:
            return x
        return torch.cat(parts, dim=-1)

    def forward(
        self,
        x: torch.Tensor,
        *cat_list: torch.Tensor,
        cont: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = x
        for idx, (lin, norm, act) in enumerate(zip(self.linears, self.norms, self.acts, strict=True)):
            inp = self._broadcast_covs(h, cat_list, cont) if self._injects_layer(idx) else h
            h = act(norm(lin(inp)))
        return h


class SplitAdditiveRNADecoder(nn.Module):
    """DRVI-style additive split-latent RNA decoder (``logsumexp`` pooling over splits).

    Maps ``z`` ``(*, n_latent)`` into ``n_split`` independent channels via ``split_map``
    (or ``split_mask``), decodes each split through a shared (or per-split) nonlinear MLP
    with per-split ``LayerNorm``, projects to per-split gene log-rates ``(*, n_split, n_genes)``,
    and pools across splits via ``logsumexp(x, dim=-2) - log(n_split)`` (strictly positive
    additive rate contributions, preventing cross-split negative cancellations).

    Parameters
    ----------
    n_input
        Latent dimensionality ``n_latent``. Must be divisible by ``n_split``.
    n_output
        Number of genes.
    n_split
        Number of additive splits (defaults to ``n_input``).
    split_method
        ``"split_map"`` (default, per-split linear map) or ``"split_mask"``.
    n_split_output
        Output width of the split projection (``"auto"`` uses ``n_input``).
    split_aggregation
        ``"logsumexp"`` (default, additive rate pooling) or ``"mean"``.
    n_cat_list
        List of categorical covariate cardinalities (e.g. ``[n_batch, ...]``).
    n_continuous_cov
        Number of continuous covariates injected into the split body.
    n_layers
        Number of hidden layers in the split decoder body (default ``1``).
    n_hidden
        Hidden width per split (default ``128``).
    reuse_weights
        Weight-sharing policy across splits: ``"everywhere"`` (default, verified winner),
        ``"hidden"``, ``"last"``, ``"hidden_except_first"``, or ``"nowhere"``.
    inject_covariates
        Inject categorical and continuous covariates into every hidden layer.
    use_layer_norm
        Apply affine-free ``LayerNorm(n_hidden)`` independently to each split.
    activation
        Hidden activation: ``"relu"`` (default) or ``"elu"``.
    model_zero_inflation
        Also build a split zero-inflation logit head for ``gene_likelihood="zinb"``.
    """

    def __init__(
        self,
        n_input: int,
        n_output: int,
        *,
        n_split: int | None = None,
        split_method: Literal["split_map", "split_mask"] = "split_map",
        n_split_output: int | Literal["auto"] = "auto",
        split_aggregation: Literal["logsumexp", "mean"] = "logsumexp",
        n_cat_list: Sequence[int] | None = None,
        n_continuous_cov: int = 0,
        n_layers: int = 1,
        n_hidden: int = 128,
        reuse_weights: Literal["everywhere", "last", "hidden", "nowhere", "hidden_except_first"] = "everywhere",
        inject_covariates: bool = True,
        use_layer_norm: bool = True,
        activation: Literal["relu", "elu"] = "relu",
        model_zero_inflation: bool = False,
    ) -> None:
        super().__init__()
        self.n_latent = int(n_input)
        self.n_output = int(n_output)
        self.n_split = self.n_latent if n_split is None else int(n_split)
        if self.n_split < 1 or self.n_latent % self.n_split != 0:
            raise ValueError(
                f"n_latent ({self.n_latent}) must be divisible by n_split ({self.n_split}) for decoder_mode='drvi'."
            )
        if split_method not in ("split_map", "split_mask"):
            raise ValueError(f"split_method must be 'split_map' or 'split_mask'; got {split_method!r}.")
        if split_aggregation not in ("logsumexp", "mean"):
            raise ValueError(f"split_aggregation must be 'logsumexp' or 'mean'; got {split_aggregation!r}.")
        if reuse_weights not in ("everywhere", "last", "hidden", "nowhere", "hidden_except_first"):
            raise ValueError(f"Invalid reuse_weights={reuse_weights!r}.")
        if activation not in ("relu", "elu"):
            raise ValueError(f"activation must be 'relu' or 'elu'; got {activation!r}.")

        self.split_method = split_method
        self.split_aggregation = split_aggregation
        self.reuse_weights = reuse_weights
        self.n_layers = int(n_layers)
        self.n_hidden = int(n_hidden)
        self.inspect_mode = False
        self.n_split_output = self.n_latent if n_split_output == "auto" else int(n_split_output)
        # Keep raw n_cat_list so we know which incoming cat tensors have cardinality > 1
        self._raw_cat_cardinalities = [int(c) for c in (n_cat_list or ())]

        if self.split_method == "split_mask":
            if self.n_split_output != self.n_latent:
                raise ValueError(
                    f"split_mask requires n_split_output='auto' or {self.n_latent}; got {self.n_split_output}."
                )
            self.split_transform: StackedLinearLayer | None = None
        else:
            self.split_transform = StackedLinearLayer(
                self.n_split, self.n_latent // self.n_split, self.n_split_output, bias=False
            )

        if reuse_weights in ("everywhere", "hidden"):
            hidden_reuse = [True] * self.n_layers
        elif reuse_weights == "hidden_except_first":
            hidden_reuse = [i != 0 for i in range(self.n_layers)]
        else:
            hidden_reuse = [False] * self.n_layers
        last_reuse = reuse_weights in ("everywhere", "last", "hidden_except_first")

        self.px_decoder = _SplitMLPBody(
            n_in=self.n_split_output,
            n_out=self.n_hidden,
            n_split=self.n_split,
            n_layers=self.n_layers,
            n_hidden=self.n_hidden,
            n_cat_list=self._raw_cat_cardinalities,
            n_continuous_cov=n_continuous_cov,
            reuse_weights=hidden_reuse,
            inject_covariates=inject_covariates,
            use_layer_norm=use_layer_norm,
            activation=activation,
        )

        def _make_head(out_dim: int) -> nn.Module:
            if last_reuse:
                return nn.Linear(self.n_hidden, out_dim)
            return StackedLinearLayer(self.n_split, self.n_hidden, out_dim)

        self.px_scale_decoder = _make_head(self.n_output)
        self.px_dropout_decoder = _make_head(self.n_output) if model_zero_inflation else None

    def _filter_cats(self, cat_list: Sequence[torch.Tensor]) -> list[torch.Tensor]:
        if not cat_list or not self._raw_cat_cardinalities:
            return []
        kept: list[torch.Tensor] = []
        for cat, n_cat in zip(cat_list, self._raw_cat_cardinalities, strict=False):
            if n_cat > 1:
                kept.append(cat)
        return kept

    def _apply_split(self, z: torch.Tensor) -> torch.Tensor:
        *lead_shape, n_latent = z.shape
        if self.split_method == "split_mask":
            zt = z.reshape(*lead_shape, self.n_split, n_latent // self.n_split).transpose(-2, -1)
            blocks = torch.diag_embed(zt)
            return blocks.reshape(*lead_shape, self.n_split, n_latent)
        assert self.split_transform is not None
        z_chunks = z.reshape(*lead_shape, self.n_split, n_latent // self.n_split)
        return self.split_transform(z_chunks)

    def _aggregate(self, x: torch.Tensor) -> torch.Tensor:
        if self.split_aggregation == "logsumexp":
            return torch.logsumexp(x, dim=-2) - math.log(self.n_split)
        return x.sum(dim=-2) / float(self.n_split)

    def forward(
        self,
        z: torch.Tensor,
        *cat_list: torch.Tensor,
        cont: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Decode ``z`` into ``(px_scale_logit, px_dropout_logit, per_split_scale_logit)``.

        Parameters
        ----------
        z
            Latent tensor of shape ``(..., n_latent)``.
        *cat_list
            Optional categorical covariate index tensors matching ``n_cat_list``.
        cont
            Optional continuous covariate tensor of shape ``(..., n_continuous_cov)``.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]
            ``(px_scale_logit, px_dropout_logit, per_split_scale_logit)``, where
            ``per_split_scale_logit`` has shape ``(..., n_split, n_genes)`` when
            ``self.inspect_mode`` is ``True`` and ``None`` otherwise.
        """
        z_split = self._apply_split(z)
        cats = self._filter_cats(cat_list)
        h = self.px_decoder(z_split, *cats, cont=cont)
        per_split = self.px_scale_decoder(h)
        px_scale_logit = self._aggregate(per_split)
        px_dropout_logit = (
            -self._aggregate(-self.px_dropout_decoder(h)) if self.px_dropout_decoder is not None else None
        )
        return px_scale_logit, px_dropout_logit, (per_split if self.inspect_mode else None)
