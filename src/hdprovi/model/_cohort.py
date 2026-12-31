"""Shared u-space statistical APIs for HDProVI."""

from __future__ import annotations

import math
import threading
import warnings
from collections.abc import Sequence
from contextlib import contextmanager
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
import xarray as xr
from scipy.special import logsumexp
from scipy.stats import f as scipy_f
from scvi import settings
from threadpoolctl import threadpool_limits
from torch.distributions import Categorical, Independent, MixtureSameFamily, Normal
from tqdm import tqdm

from hdprovi.module._components import _eval_mode


def _validate_sample_level_covariates(obs, sample_key: str, cov_keys: list[str]) -> None:
    """Raise ValueError if any cov in cov_keys is not constant within sample_key."""
    for cov in cov_keys:
        if cov not in obs.columns:
            continue
        n_per_sample = obs.groupby(sample_key, observed=True)[cov].nunique()
        bad = n_per_sample[n_per_sample > 1]
        if len(bad):
            raise ValueError(
                f"sample_cov_key '{cov}' is not constant within sample_key '{sample_key}' "
                f"for the following samples: {bad.index.tolist()}. "
                f"Each sample (sample_key level) must map to exactly one covariate value; "
                f"otherwise drop_duplicates() picks an arbitrary value and the design matrix "
                f"is incorrect. To test a within-sample condition (e.g. timepoint), retrain "
                f"with a more granular sample_key (e.g. 'donor_timepoint')."
            )


def _rowwise_max_excluding_diagonal(matrix: torch.Tensor) -> torch.Tensor:
    if matrix.ndim != 2:
        raise ValueError(f"Expected a 2D matrix, got shape {tuple(matrix.shape)}.")
    n_cols = matrix.shape[1]
    if n_cols == 1:
        return matrix[:, 0]
    mask = ~torch.eye(n_cols, dtype=torch.bool, device=matrix.device)
    return torch.where(mask, matrix, torch.tensor(-float("inf"), device=matrix.device)).max(dim=1).values


def _leave_one_out_max(component_distribution, points: torch.Tensor, batch_size: int) -> torch.Tensor:
    """Row-wise max of ``log_prob`` of ``points`` over their own components, excluding each row's own."""
    out = []
    for start in range(0, points.shape[0], batch_size):
        rows = points[start : start + batch_size]
        scores = component_distribution.log_prob(rows.unsqueeze(-2))
        # Rows start..start+len(rows) sit on columns start.. of the square matrix.
        own = torch.arange(rows.shape[0], device=scores.device)
        scores[own, own + start] = -float("inf")
        out.append(scores.max(dim=1).values)
    return torch.cat(out)


def _as_indices(adata, indices):
    if indices is None:
        if adata.n_obs == 0:
            raise ValueError("indices selects no cells (adata has 0 observations).")
        return np.arange(adata.n_obs)
    indices = np.asarray(indices)
    if indices.dtype == np.bool_:
        if indices.shape != (adata.n_obs,):
            raise ValueError(f"Boolean indices have length {indices.size}, expected n_obs={adata.n_obs}.")
        indices = np.flatnonzero(indices)
    if indices.size == 0:
        raise ValueError("indices selects no cells; pass at least one observation.")
    return indices


def _restore_request_order(values, inverse, names):
    """Reorder loader rows (unique, ascending) back to the request order.

    ``values`` may be a DataFrame (re-labelled with ``names``), an array or a dict of arrays.
    """
    if isinstance(values, dict):
        return {key: _restore_request_order(value, inverse, names) for key, value in values.items()}
    if hasattr(values, "iloc"):
        reordered = values.iloc[inverse].copy()
        reordered.index = names
        return reordered
    return values[inverse]


def _loader_order(adata, indices):
    """Indices to hand the data loader, and the permutation back to request order.

    scvi-tools sorts indices inside each minibatch for backed AnnData, so rows would come
    back in sorted order, and h5py rejects repeated indices. For backed data each cell is
    loaded once in ascending order, and the returned index array maps those rows back to
    the request order; otherwise it is ``None``.
    """
    if indices is None:
        return indices, None
    indices = _as_indices(adata, indices)
    is_backed = bool(getattr(adata, "isbacked", False)) or (
        hasattr(adata, "mod") and any(bool(getattr(m, "isbacked", False)) for m in adata.mod.values())
    )
    if not is_backed:
        return indices, None
    unique_indices, inverse = np.unique(indices, return_inverse=True)
    return unique_indices, inverse


def collect_u_posterior(model, adata=None, indices=None, batch_size: int = 256):
    """Collect posterior Normal parameters for ``u`` from a model dataloader."""
    adata = model._validate_anndata(adata)
    indices = _as_indices(adata, indices)
    loader_indices, inverse = _loader_order(adata, indices)
    dataloader = model._make_data_loader(adata=adata, indices=loader_indices, batch_size=batch_size)

    locs = []
    scales = []
    with _eval_mode(model.module), torch.inference_mode():
        for tensors in dataloader:
            inference_inputs = model.module._get_inference_input(tensors)
            outputs = model.module.inference(**inference_inputs)
            qu = outputs.get("qu")
            if qu is None:
                qu = outputs.get("qz")
            if qu is None:
                locs.append(outputs["qz_m"])
                scales.append(torch.sqrt(outputs["qz_v"]))
            else:
                locs.append(qu.loc)
                scales.append(qu.scale)

    loc, scale = torch.cat(locs, dim=0), torch.cat(scales, dim=0)
    if inverse is not None:
        loc, scale = loc[inverse], scale[inverse]
    return loc, scale


def get_aggregated_posterior(
    model,
    *,
    adata=None,
    sample_key: str,
    sample: str | int | None = None,
    indices=None,
    batch_size: int = 256,
    max_components_per_sample: int | None = None,
) -> MixtureSameFamily:
    """Compute the aggregated posterior mixture over ``u``."""
    model._check_if_trained(warn=False)
    adata = model._validate_anndata(adata)
    obs = model._get_obs_df(adata) if hasattr(model, "_get_obs_df") else adata.obs
    indices = _as_indices(adata, indices)
    out_of_range = (indices < 0) | (indices >= adata.n_obs)
    if out_of_range.any():
        raise IndexError(f"indices holds positions outside 0..{adata.n_obs - 1}: {indices[out_of_range][:5].tolist()}.")
    if sample is not None:
        indices = indices[np.isin(indices, np.flatnonzero(obs[sample_key] == sample))]
    if len(indices) == 0:
        raise ValueError("Cannot build an aggregated posterior from zero cells.")
    if max_components_per_sample is not None:
        if max_components_per_sample < 1:
            raise ValueError("max_components_per_sample must be >= 1.")
        if len(indices) > max_components_per_sample:
            rng = np.random.default_rng(0)
            indices = np.sort(rng.choice(indices, size=int(max_components_per_sample), replace=False))

    loc, scale = collect_u_posterior(model, adata=adata, indices=indices, batch_size=batch_size)
    weights = torch.ones(loc.shape[0], device=loc.device, dtype=loc.dtype) / loc.shape[0]
    return MixtureSameFamily(Categorical(probs=weights), Independent(Normal(loc, scale), 1))


def _knn_sample_counts(
    u: np.ndarray,
    sample_codes: np.ndarray,
    n_samples: int,
    k: int,
    omit_original_sample: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Count reference cells per sample among each query cell's ``k`` nearest neighbours.

    ``sample_codes`` holds the column index of each cell's sample in the analysed sample
    list, or ``-1`` for cells of samples outside the analysis (queried but never reference).
    The reference of query cell ``i`` is every analysed cell except ``i`` itself, and, when
    ``omit_original_sample`` is true, except every cell of ``i``'s own sample.

    Returns ``counts`` and ``n_ref``, both ``(n_cells, n_samples)``. ``counts[i, s]`` is
    the number of the ``k`` neighbours from sample ``s``; ``n_ref[i, s]`` is the number of
    reference cells of sample ``s`` available to cell ``i`` (0 for its own sample when
    omitted).
    """
    from sklearn.neighbors import NearestNeighbors

    n_cells = u.shape[0]
    in_ref = sample_codes >= 0
    ref_idx = np.flatnonzero(in_ref)
    sizes = np.bincount(sample_codes[in_ref], minlength=n_samples)
    counts = np.zeros((n_cells, n_samples), dtype=np.int64)
    n_ref = np.tile(sizes, (n_cells, 1))
    own = np.flatnonzero(in_ref)
    if omit_original_sample:
        n_ref[own, sample_codes[own]] = 0
    else:
        n_ref[own, sample_codes[own]] -= 1  # the cell itself is not its own neighbour

    def _count(query: np.ndarray, ref: np.ndarray, drop_self: bool) -> None:
        if ref.size < k + int(drop_self):
            raise ValueError(
                f"density_estimator='knn' needs at least k={k} reference cells for "
                f"every query cell; found {ref.size}. Lower k."
            )
        nn = NearestNeighbors(n_neighbors=k + int(drop_self)).fit(u[ref])
        nbr = ref[nn.kneighbors(u[query], return_distance=False)]
        if drop_self:
            is_self = nbr == query[:, None]
            # a query cell outside the reference, or a tie that pushed it out, loses its
            # farthest neighbour instead
            is_self[~is_self.any(axis=1), -1] = True
            keep = ~is_self
            nbr = nbr[keep].reshape(len(query), k)
        codes = sample_codes[nbr]
        for sample in range(n_samples):
            counts[query, sample] = (codes == sample).sum(axis=1)

    if omit_original_sample:
        for sample in range(n_samples):
            query = np.flatnonzero(sample_codes == sample)
            if query.size:
                _count(query, ref_idx[sample_codes[ref_idx] != sample], drop_self=False)
        query = np.flatnonzero(~in_ref)
        if query.size:
            _count(query, ref_idx, drop_self=False)
    else:
        _count(np.flatnonzero(in_ref), ref_idx, drop_self=True)
        query = np.flatnonzero(~in_ref)
        if query.size:
            _count(query, ref_idx, drop_self=False)
    return counts, n_ref


def _knn_log_density(counts: np.ndarray, n_ref: np.ndarray) -> np.ndarray:
    """``log(count + 0.5) - log(n_ref)``; NaN where the group has no reference cells."""
    with np.errstate(divide="ignore"):
        out = np.log(counts + 0.5) - np.log(n_ref)
    return np.where(n_ref > 0, out, np.nan)


def _warn_if_posterior_below_spacing(ap, u: np.ndarray, n_sample: int = 1000) -> None:
    """Warn when posterior kernels are narrower than the typical gap between cells (sampled)."""
    if len(u) < 2:
        # One cell has no neighbour, so there is no spacing to compare against.
        return
    rng = np.random.default_rng(0)
    pts = torch.as_tensor(u[rng.choice(len(u), size=min(len(u), n_sample), replace=False)], dtype=torch.float32)
    dist = torch.cdist(pts, pts)
    dist.fill_diagonal_(float("inf"))
    spacing = dist.min(dim=1).values.median().item()
    scale = ap.component_distribution.base_dist.scale.float().median().item()
    if scale < spacing:
        warnings.warn(
            f"The median posterior scale ({scale:.3g}) is below the median nearest-neighbour spacing "
            f"({spacing:.3g}) of u, so density_estimator='posterior' scores are dominated by noise on "
            "a null. Try density_estimator='knn'.",
            UserWarning,
            stacklevel=3,
        )


def _leave_one_cell_out(ap, u_tensor, lp: np.ndarray, own: np.ndarray) -> np.ndarray:
    """Remove each cell's own Normal component from its own sample's mixture density.

    ``lp`` is ``ap.log_prob(u_tensor)`` with uniform weights ``1/n``. For a cell whose
    component is ``own[i] >= 0`` the result is ``log((n * p - c_i) / (n - 1))``, computed in
    log space as ``logsumexp(component log-probs without c_i) - log(n - 1)``. Cells with
    ``own[i] < 0`` keep ``lp``. A one-component mixture has nothing left: NaN.
    """
    hit = np.nonzero(own >= 0)[0]
    if hit.size == 0:
        return lp
    lp = lp.copy()
    n_comp = ap.component_distribution.base_dist.loc.shape[0]
    if n_comp == 1:
        lp[hit] = np.nan
        return lp
    comp = ap.component_distribution.log_prob(u_tensor[hit].unsqueeze(-2))
    comp[torch.arange(hit.size, device=comp.device), torch.as_tensor(own[hit], device=comp.device)] = -float("inf")
    lp[hit] = (torch.logsumexp(comp, dim=-1) - np.log(n_comp - 1)).detach().cpu().numpy()
    return lp


def differential_abundance(
    model,
    *,
    adata=None,
    sample_key: str,
    sample_cov_keys: list[str] | None = None,
    sample_subset: list[str] | None = None,
    compute_log_enrichment: bool = False,
    omit_original_sample: bool = True,
    donor_key: str | None = None,
    batch_size: int = 128,
    n_draws: int = 1,
    validated_sample_order: list | None = None,
    density_estimator: Literal["posterior", "knn"] = "posterior",
    k: int = 50,
    max_components_per_sample: int | None = 2000,
    _return_aggregator: bool = False,
) -> xr.Dataset:
    """Compute MrVI-style differential abundance log probabilities over ``u``.

    With ``omit_original_sample=False`` (also forced by ``donor_key``) every cell is scored
    leave-one-cell-out: its own Normal component is removed from its own sample's aggregated
    posterior (in log space, renormalised by ``n_s - 1``), as ``local_sample_enrichment`` and
    ``get_outlier_cell_sample_pairs`` already do. **This departs from upstream MrVI**, which
    keeps the component; that bias made every cell look enriched for its own group (on a
    null stub, +67.8 nats for ``"posterior"`` and +32.6 with
    ``donor_key``). The default ``omit_original_sample=True`` is unchanged. A sample with a
    single cell has no leave-one-out density: its per-sample ``log_probs`` for that cell are
    NaN and it carries no weight in group aggregates.

    Group results are NaN, never ``-inf`` or ``inf``, when a cell's group has no reference
    sample: a group made only of the cell's own sample under ``omit_original_sample=True``,
    or only of a one-cell own sample under ``False``. Enrichments involving such a group are
    NaN. A ``UserWarning`` gives the number of affected cells.

    Parameters
    ----------
    density_estimator
        How per-sample densities over ``u`` are estimated.

        ``"posterior"`` (default) is the MrVI aggregated posterior: one Normal kernel per
        cell, using that cell's posterior scale. It reproduces earlier outputs exactly.
        Per-cell posterior scales are often far smaller than the spacing between
        neighbouring cells, which makes the estimate noise-dominated: pairs of samples with
        no real abundance change can score tens of nats apart.

        The same noise has a directional effect. ``logmeanexp`` over noise-dominated
        per-sample log densities behaves like a maximum, so a group of more samples scores
        higher, and ``omit_original_sample=True`` removes one sample from a cell's own
        group, which pushes cells away from their own group. With unequal group sizes the
        sign of the default log-enrichment can track samples per group (null stub, A with 2
        samples against B with 8: mean about -18.7 nats for A against B, ``"knn"`` gave 0.0).
        This matches the MrVI formula. Use ``"knn"`` for unbalanced designs.

        ``"knn"`` replaces kernels with neighbour counts in the point-estimate ``u``
        (``n_draws`` must be 1). For each query cell, take its ``k`` nearest
        reference cells, where the reference is every cell of an analysed sample except the
        cell itself, and also except the cell's own sample when
        ``omit_original_sample=True``. With ``k_g`` of those neighbours in group ``g`` and
        ``n_g`` reference cells in ``g``, the group score is
        ``log(k_g + 0.5) - log(n_g)``. It is a log density of ``g`` at the cell up to an
        additive term, ``-log(volume of the neighbourhood)``, that is the same for every
        group. Consequences for the outputs:

        - ``{key}_log_probs`` and the log-enrichments are exactly this score and its
          differences. Enrichment of ``g`` against the rest is
          ``log(k_g + 0.5) - log(k_rest + 0.5) - log(n_g / n_rest)``, the neighbour-count
          ratio with pseudocount and sample-size correction.
        - Per-sample ``log_probs`` use the same score with ``g`` a single sample. They are
          **not** comparable with ``"posterior"`` values or across cells, because the
          neighbourhood volume differs per cell. Use differences (the enrichments) across
          cells. Within one cell they are comparable across samples of similar size only:
          the pseudocount 0.5 is fixed while the expected neighbour count of sample ``g``
          is ``k * n_g / N`` (``N`` the reference size). Where that is below about 1, the
          score tends to ``log(0.5 / n_g)``, which favours the smaller sample (null stub with
          samples of 2000, 2000, 2000 and 30 cells and ``k=50``: the 30-cell sample
          ranked first for every cell). Group scores pool counts but share the bias when a
          pooled group's expected count ``k * n_g / N`` is below about 1 (null stub with
          groups of 4000 and 30 cells, ``k=50``: mean log-enrichment +0.65 towards the
          30-cell group); a warning names such groups.
        - A group with no reference cells for a cell (its own sample under
          ``omit_original_sample=True``) scores NaN, as it does under ``"posterior"``.
        - Group scores are sample-size corrected by cell counts (pooled cells), not by the
          equal-sample ``logmeanexp`` that ``"posterior"`` uses. Samples with more cells
          weigh more in a group.
        - ``donor_key`` is not supported (the centering acts on densities, not counts).
        - Reference cells are those of ``sample_subset`` samples when given.

    k
        Neighbours per query cell for ``"knn"``; ignored otherwise. Must be at least 1 and
        not exceed the reference size.
    n_draws
        Number of Monte-Carlo draws from ``q(u|x)`` used to estimate the
        per-cell log-probability under each sample's aggregated posterior.

        When ``n_draws=1`` (default) the posterior mean is used as a
        plug-in estimate (``give_mean=True``).  This is fast and
        **deterministic** given fixed model weights.

        When ``n_draws > 1``, ``K`` draws ``u_k ~ q(u|x)`` are taken and
        the estimate is ``log(1/K * Σ_k p(u_k | sample))``, i.e.
        ``logsumexp(log_probs_k) - log(K)``.  This scores the cell's posterior
        ``q(u|x)`` against each sample mixture: the log of the expected density under
        ``q(u|x)``, a smoothed and stochastic alternative to the plug-in value
        ``log p(E[u])``. It is not a debiased version of the plug-in (the Jensen
        inequality is ``E[log p(u)] ≤ log E[p(u)]``, which does not relate the two), so
        outputs from ``n_draws=1`` and ``> 1`` sit on different scales and should not
        be mixed. It costs ``K`` forward passes.

        **Important:** ``n_draws > 1`` does *not* reduce cross-training-
        seed variance in DA results.  The seed variance originates from
        training (the u-encoder converges to a different attractor per seed),
        not from the evaluation estimator.  Once model weights are fixed, DA
        is deterministic for ``n_draws=1``; for ``n_draws > 1`` set
        :attr:`scvi.settings.seed` before calling to ensure reproducibility.
    """
    adata = model._validate_anndata(adata)

    if n_draws < 1:
        raise ValueError("n_draws must be >= 1.")
    if density_estimator not in ("posterior", "knn"):
        raise ValueError(f"density_estimator must be 'posterior' or 'knn'; got {density_estimator!r}.")
    if int(k) != k or k < 1:
        raise ValueError("k must be an integer >= 1.")
    if density_estimator == "knn":
        if n_draws != 1:
            raise ValueError("density_estimator='knn' uses the posterior mean; set n_draws=1.")
        if donor_key is not None:
            raise ValueError("donor_key is not supported with density_estimator='knn'.")

    if max_components_per_sample is not None and max_components_per_sample < 1:
        raise ValueError("max_components_per_sample must be >= 1.")
    if compute_log_enrichment and not sample_cov_keys:
        raise ValueError(
            "compute_log_enrichment=True needs sample_cov_keys: enrichment is computed per covariate level."
        )
    obs = model._get_obs_df(adata) if hasattr(model, "_get_obs_df") else adata.obs
    if validated_sample_order is not None:
        sample_values = list(validated_sample_order)
    else:
        sample_values = list(model.sample_order) if hasattr(model, "sample_order") else list(obs[sample_key].unique())
        if sample_subset is not None:
            sample_values = [s for s in sample_values if s in set(sample_subset)]

    obs_analysed = obs.loc[obs[sample_key].isin(sample_values)]
    if sample_cov_keys:
        _validate_sample_level_covariates(obs_analysed, sample_key, list(sample_cov_keys))
        # Covariate keys become output dimensions; a clash would relabel another one.
        taken = {"cell_name"} if sample_key == "sample" else {"cell_name", "sample"}
        if compute_log_enrichment:
            taken |= {f"{key}_enrichment" for key in sample_cov_keys}
        clashes = [key for key in sample_cov_keys if key in taken]
        if clashes:
            raise ValueError(
                f"sample_cov_keys {clashes} have the same name as an output dimension. Rename these columns in obs."
            )

    donor_column_groups: list[list[int]] = []
    if donor_key is not None:
        if omit_original_sample:
            raise ValueError(
                "donor_key cannot be combined with omit_original_sample=True: the "
                "cell's own component inflates its own sample's density, and that "
                "inflated value enters the donor mean that is subtracted from the "
                "donor's other samples. Pass omit_original_sample=False."
            )
        _validate_sample_level_covariates(obs_analysed, sample_key, [donor_key])
        if not sample_cov_keys:
            warnings.warn(
                "donor_key only changes the covariate aggregates; without "
                "sample_cov_keys it has no effect on the output.",
                UserWarning,
                stacklevel=2,
            )
        donor_cols = [sample_key] if donor_key == sample_key else [sample_key, donor_key]
        sample_info_da = obs_analysed[donor_cols].drop_duplicates(subset=sample_key).set_index(sample_key)
        donor_series = sample_info_da.index.to_series() if donor_key == sample_key else sample_info_da[donor_key]
        single_sample_donors = []
        for donor_id in donor_series.unique():
            donor_samples = set(sample_info_da.index[donor_series == donor_id].tolist())
            col_idx = [i for i, name in enumerate(sample_values) if name in donor_samples]
            if len(col_idx) == 1:
                single_sample_donors.append(donor_id)
            elif len(col_idx) > 1:
                donor_column_groups.append(col_idx)
        if single_sample_donors:
            raise ValueError(
                "donor_key centering needs at least two analysed samples per donor; "
                f"donors with one sample: {single_sample_donors}. A single-sample "
                "donor would keep uncentered log-densities and be pooled with "
                "centered ones. Drop them with sample_subset or omit donor_key."
            )

    if n_draws == 1:
        us_list = [model.get_latent_representation(adata, give_mean=True, give_z=False, batch_size=batch_size)]
    else:
        us_list = [
            model.get_latent_representation(adata, give_mean=False, give_z=False, batch_size=batch_size)
            for _ in range(n_draws)
        ]

    log_probs = []
    knn_counts = knn_n_ref = None
    n_splits = max(int(np.ceil(adata.n_obs / batch_size)), 1)
    if density_estimator == "knn":
        sample_codes = pd.Index(sample_values).get_indexer(obs[sample_key].to_numpy())
        sample_sizes = np.bincount(sample_codes[sample_codes >= 0], minlength=len(sample_values))
        small_samples = [
            (sample_values[i], int(sample_sizes[i])) for i in range(len(sample_values)) if int(sample_sizes[i]) < int(k)
        ]
        if small_samples:
            shown = ", ".join(f"{str(s)!r} (n={n})" for s, n in small_samples[:5])
            more = f" and {len(small_samples) - 5} more" if len(small_samples) > 5 else ""
            warnings.warn(
                f"density_estimator='knn' with k={int(k)}: {len(small_samples)} sample(s) have fewer "
                f"than k cells ({shown}{more}). Their per-sample kNN density scores are capped at "
                "at most n_cells neighbours and may be distorted by the +0.5 pseudocount; lower k "
                "or exclude tiny samples with sample_subset.",
                UserWarning,
                stacklevel=2,
            )
        knn_counts, knn_n_ref = _knn_sample_counts(
            us_list[0], sample_codes, len(sample_values), int(k), omit_original_sample
        )
        sample_sequence = []
        log_probs = [_knn_log_density(knn_counts, knn_n_ref)]
    else:
        sample_sequence = sample_values
    for sample_name in tqdm(sample_sequence, desc="Aggregated posterior log probabilities"):
        in_sample = np.where(obs[sample_key].to_numpy() == sample_name)[0]
        if max_components_per_sample is not None and in_sample.shape[0] > max_components_per_sample:
            rng_sub = np.random.default_rng(0)
            comp_indices = np.sort(rng_sub.choice(in_sample, size=int(max_components_per_sample), replace=False))
            ap = model.get_aggregated_posterior(
                adata=adata,
                sample=sample_name,
                indices=comp_indices,
                batch_size=batch_size,
            )
        else:
            comp_indices = in_sample
            ap = model.get_aggregated_posterior(
                adata=adata,
                sample=sample_name,
                batch_size=batch_size,
            )
        if density_estimator == "posterior" and not log_probs:
            _warn_if_posterior_below_spacing(ap, us_list[0])
        _dtype = ap.component_distribution.base_dist.loc.dtype
        _device = ap.component_distribution.base_dist.loc.device
        # Component j of ``ap`` is the j-th selected cell of this sample. With
        # omit_original_sample=False a cell of this sample must not score against its own
        # component, so ``own_component`` maps each cell to that component (-1 = not in ap).
        own_component = None
        if not omit_original_sample:
            own_component = np.full(adata.n_obs, -1, dtype=np.int64)
            own_component[comp_indices] = np.arange(comp_indices.shape[0])
        draw_log_probs = []
        for us in us_list:
            chunk_lps = []
            for rows, u_rep in zip(
                np.array_split(np.arange(adata.n_obs), n_splits),
                np.array_split(us, n_splits),
                strict=True,
            ):
                u_tensor = torch.as_tensor(u_rep, dtype=_dtype, device=_device)
                lp = ap.log_prob(u_tensor).detach().cpu().numpy()
                if own_component is not None:
                    lp = _leave_one_cell_out(ap, u_tensor, lp, own_component[rows])
                chunk_lps.append(lp)
            draw_log_probs.append(np.concatenate(chunk_lps, axis=0))  # (n_cells,)
        if n_draws == 1:
            cell_lp = draw_log_probs[0]
        else:
            cell_lp = logsumexp(np.stack(draw_log_probs, axis=0), axis=0) - np.log(n_draws)
        log_probs.append(cell_lp[:, None])

    log_probs = log_probs[0] if density_estimator == "knn" else np.concatenate(log_probs, axis=1)

    # Scores used for covariate aggregation. ``log_probs`` stays uncentered in the output.
    agg_log_probs = log_probs
    if donor_column_groups:
        # Within-donor centering: subtract the per-donor mean across that donor's
        # samples so that donor blocks are absorbed before covariate aggregation.
        # A NaN sample (a one-cell own sample) is left out of the donor mean.
        agg_log_probs = log_probs.copy()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for col_idx in donor_column_groups:
                agg_log_probs[:, col_idx] -= np.nanmean(agg_log_probs[:, col_idx], axis=1, keepdims=True)

    coords = {"cell_name": adata.obs_names.to_numpy(), "sample": np.asarray(sample_values)}
    data_vars = {"log_probs": (["cell_name", "sample"], log_probs)}
    log_probs_ds = xr.Dataset(data_vars, coords=coords)

    if not sample_cov_keys:
        return log_probs_ds

    for key in sample_cov_keys:
        n_cov_values = len(obs_analysed[key].unique())
        if n_cov_values > len(sample_values) / 2:
            warnings.warn(
                f"The covariate '{key}' has {n_cov_values} unique values across "
                f"{len(sample_values)} samples; DA covariates should be discrete.",
                UserWarning,
                stacklevel=2,
            )

    # the sample key may itself be a covariate; a repeated column would make sample_info[key] a frame
    columns = [sample_key, *(key for key in sample_cov_keys if key != sample_key)]
    sample_info = obs_analysed[columns].drop_duplicates(subset=sample_key)
    agg_ds = xr.DataArray(
        agg_log_probs,
        dims=["cell_name", "sample"],
        coords={"cell_name": adata.obs_names.to_numpy(), "sample": np.asarray(sample_values)},
    )

    empty_group = np.zeros(adata.n_obs, dtype=bool)  # cells with a group that has no reference

    def aggregate(samples: np.ndarray) -> np.ndarray:
        if density_estimator == "knn":
            cols = pd.Index(sample_values).get_indexer(samples)
            if (cols < 0).any():
                missing = [samples[i] for i in np.flatnonzero(cols < 0)]
                raise ValueError(f"aggregate() received sample(s) outside analysed sample_values: {missing}.")
            n_ref = knn_n_ref[:, cols].sum(axis=1)
            empty_group[n_ref == 0] = True
            return _knn_log_density(knn_counts[:, cols].sum(axis=1), n_ref)
        sample_log_probs = agg_ds.loc[{"sample": samples}].values
        if omit_original_sample:
            sample_one_hot = np.zeros((adata.n_obs, len(samples)))
            for i, sample_name in enumerate(samples):
                sample_one_hot[obs[sample_key].to_numpy() == sample_name, i] = 1
            n_ref = (1 - sample_one_hot).sum(axis=1)
            sample_log_probs = np.where(sample_one_hot, -np.inf, sample_log_probs)
            result = logsumexp(sample_log_probs, axis=1) - np.log(np.maximum(n_ref, 1))
            result[n_ref == 0] = np.nan  # group is only the cell's own sample
        else:
            # NaN marks a sample whose leave-one-cell-out density is empty (a one-cell own
            # sample); it carries no weight, and a group with no usable sample is NaN.
            usable = ~np.isnan(sample_log_probs)
            n_ref = usable.sum(axis=1)
            result = logsumexp(np.where(usable, sample_log_probs, -np.inf), axis=1) - np.log(np.maximum(n_ref, 1))
            result[n_ref == 0] = np.nan
        empty_group[n_ref == 0] = True
        return result

    cov_log_probs = {}
    cov_log_enrichs = {}
    if density_estimator == "knn" and sample_cov_keys:
        # The fixed 0.5 pseudocount favours a group whose expected neighbour count is
        # below about 1.
        cells_per_sample = obs_analysed[sample_key].value_counts()
        n_reference = cells_per_sample.reindex(sample_values).fillna(0).sum()
        small_groups = []
        for key in sample_cov_keys:
            for value in sample_info[key].unique():
                samples = sample_info.loc[sample_info[key] == value, sample_key]
                samples = samples[samples.isin(sample_values)]  # analysed samples only
                n_group = cells_per_sample.reindex(samples).fillna(0).sum()
                if 0 < k * n_group / n_reference < 1:
                    small_groups.append(f"{key}={value}")
        if small_groups:
            warnings.warn(
                "knn group scores are biased towards groups whose expected neighbour "
                f"count k * n_g / N is below 1: {small_groups}. Increase k or "
                "use density_estimator='posterior'.",
                UserWarning,
                stacklevel=2,
            )
    sample_values_arr = np.asarray(sample_values)
    for key in sample_cov_keys:
        per_value = {}
        per_enrich = {}
        for value in sample_info[key].unique():
            samples = sample_info.loc[sample_info[key] == value, sample_key].to_numpy()
            samples = samples[np.isin(samples, sample_values_arr)]
            if len(samples) == 0:
                continue
            val_log_probs = aggregate(samples)
            per_value[value] = val_log_probs
            if compute_log_enrichment:
                rest = np.setdiff1d(sample_values_arr, samples)
                if len(rest) == 0:
                    continue
                per_enrich[value] = val_log_probs - aggregate(rest)
        # The sample key as a covariate shares the "sample" labels, so it keeps their order.
        values = [s for s in sample_values if s in per_value] if key == sample_key else list(per_value)
        cov_log_probs[key] = (values, np.vstack([per_value[v] for v in values]).T)
        if per_enrich:
            enrich_values = [v for v in values if v in per_enrich]
            cov_log_enrichs[key] = (
                enrich_values,
                np.vstack([per_enrich[v] for v in enrich_values]).T,
            )

    if empty_group.any():
        warnings.warn(
            f"{int(empty_group.sum())} cells have a group with no reference sample once "
            "their own cell or sample is left out; their log probabilities and "
            "enrichments for that group are NaN.",
            UserWarning,
            stacklevel=2,
        )

    coords = {"cell_name": adata.obs_names.to_numpy(), "sample": np.asarray(sample_values)}
    for key, (values, _) in cov_log_probs.items():
        coords[key] = np.asarray(values)

    data_vars = {"log_probs": (["cell_name", "sample"], log_probs)}
    for key, (_, values) in cov_log_probs.items():
        data_vars[f"{key}_log_probs"] = (["cell_name", key], values)
    if compute_log_enrichment:
        for key, (values, arr) in cov_log_enrichs.items():
            enrich_dim = f"{key}_enrichment"
            coords[enrich_dim] = np.asarray(values)
            data_vars[f"{key}_log_enrichs"] = (["cell_name", enrich_dim], arr)

    if _return_aggregator:
        out_ds = xr.Dataset(data_vars, coords=coords)
        if knn_counts is not None and knn_n_ref is not None:
            out_ds.attrs["_knn_counts"] = knn_counts
            out_ds.attrs["_knn_n_ref"] = knn_n_ref
        return out_ds, aggregate
    return xr.Dataset(data_vars, coords=coords)


MAX_GROUP_CELL_RATIO = 1.5


def _tmm_edgeR_pooled(
    counts: np.ndarray,
    raw_lib: np.ndarray,
    *,
    logratio_trim: float = 0.30,
    sum_trim: float = 0.05,
    min_features: int = 4,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Robinson-Oshlack TMM effective library sizes against the pooled cohort reference.

    Avoids zero-count filtering fallbacks on sparse/low-count donors while protecting
    against compositional closure when a major lineage expands sharply.
    """
    K = np.asarray(counts, dtype=np.float64)
    lib = np.asarray(raw_lib, dtype=np.float64)
    n_units, n_types = K.shape
    ref = K.sum(axis=0)
    n_ref = float(ref.sum())
    if n_ref <= 0.0 or n_types < min_features:
        return lib.copy(), {"fallback_donors": n_units, "nf_min": 1.0, "nf_max": 1.0}
    nf = np.ones(n_units, dtype=np.float64)
    n_fallback = 0
    for d in range(n_units):
        obs = K[d]
        n_obs = float(lib[d])
        if n_obs <= 0.0:
            n_fallback += 1
            continue
        fin = (obs > 0.0) & (ref > 0.0)
        if int(fin.sum()) < min_features:
            n_fallback += 1
            continue
        o_f, r_f = obs[fin], ref[fin]
        m_val = np.log2((o_f / n_obs) / (r_f / n_ref))
        a_val = 0.5 * (np.log2(o_f / n_obs) + np.log2(r_f / n_ref))
        v_m = (n_obs - o_f) / (n_obs * o_f) + (n_ref - r_f) / (n_ref * r_f)
        m_n = len(m_val)
        lo_m = int(math.floor(m_n * logratio_trim))
        hi_m = m_n - lo_m
        lo_a = int(math.floor(m_n * sum_trim))
        hi_a = m_n - lo_a
        rank_m = np.argsort(np.argsort(m_val))
        rank_a = np.argsort(np.argsort(a_val))
        keep = (
            (rank_m >= lo_m)
            & (rank_m < hi_m)
            & (rank_a >= lo_a)
            & (rank_a < hi_a)
            & np.isfinite(v_m)
            & (v_m > 0.0)
        )
        if int(keep.sum()) == 0:
            keep = np.isfinite(v_m) & (v_m > 0.0)
        if int(keep.sum()) == 0:
            n_fallback += 1
            continue
        w = 1.0 / np.maximum(v_m[keep], 1e-12)
        f_val = 2.0 ** float(np.sum(w * m_val[keep]) / np.sum(w))
        if np.isfinite(f_val) and 0.1 < f_val < 10.0:
            nf[d] = f_val
        else:
            n_fallback += 1
    nf = nf / float(np.exp(np.mean(np.log(nf))))
    return lib * nf, {"fallback_donors": int(n_fallback), "nf_min": float(nf.min()), "nf_max": float(nf.max())}


def _fit_nb_glm_irls(
    counts: np.ndarray,
    offset: np.ndarray,
    design: np.ndarray,
    phi: np.ndarray,
    *,
    max_iter: int = 25,
    tol: float = 1e-7,
    ridge: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized IRLS for Negative Binomial log-link GLM across M cell groups."""
    K = np.asarray(counts, dtype=np.float64)
    X = np.asarray(design, dtype=np.float64)
    _, n_feat = K.shape
    p = X.shape[1]
    off = offset[:, None]
    phi_row = np.maximum(phi[None, :], 0.0)

    total_off = float(np.sum(np.exp(offset)))
    rate0 = (K.sum(axis=0) + 0.05) / max(total_off, 1e-12)
    B = np.zeros((p, n_feat), dtype=np.float64)
    B[0] = np.log(np.maximum(rate0, 1e-10))

    r_pen = np.eye(p, dtype=np.float64) * float(ridge)
    r_pen[0, 0] = 0.0

    eta = np.clip(off + X @ B, -25.0, 20.0)
    mu = np.exp(eta)
    for _ in range(max_iter):
        denom = 1.0 + phi_row * mu
        w_mat = np.clip(mu / denom, 1e-10, 1e10)
        score_w = (K - mu) / denom
        grad = X.T @ score_w - r_pen @ B
        hess = np.einsum("di,dm,dj->mij", X, w_mat, X) + r_pen[None, :, :]
        try:
            step = np.linalg.solve(hess, grad.T[..., None])[..., 0].T
        except np.linalg.LinAlgError:
            step = np.einsum("mij,mj->mi", np.linalg.pinv(hess), grad.T).T
        max_step = np.max(np.abs(step), axis=0, keepdims=True)
        scale = np.where(max_step > 3.0, 3.0 / np.maximum(max_step, 1e-12), 1.0)
        step = step * scale
        B = B + step
        eta = np.clip(off + X @ B, -25.0, 20.0)
        mu = np.exp(eta)
        if float(np.max(np.abs(step))) < tol:
            break
    return B, mu


def _nb_deviance(counts: np.ndarray, mu: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """Negative Binomial (or exact Poisson when phi == 0) residual deviance per feature."""
    mu_s = np.maximum(mu, 1e-12)
    phi_row = np.maximum(phi[None, :], 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = np.where(counts > 0.0, counts * np.log(np.maximum(counts, 1e-300) / mu_s), 0.0)
    pos_phi = phi_row > 1e-10
    inv_phi = np.where(pos_phi, 1.0 / np.where(pos_phi, phi_row, 1.0), 0.0)
    t2_nb = -(counts + inv_phi) * np.log((1.0 + phi_row * counts) / (1.0 + phi_row * mu_s))
    t2_pois = -(counts - mu_s)
    t2 = np.where(pos_phi, t2_nb, t2_pois)
    return np.maximum(2.0 * np.sum(t1 + t2, axis=0), 0.0)


def _qlf_nb_glm_da(
    counts: np.ndarray,
    raw_lib: np.ndarray,
    design: np.ndarray,
    contrast_idx: int,
    *,
    normalization: Literal["tmm", "libsize"] = "tmm",
    prior_count_display: float = 0.125,
    ridge: float = 1e-4,
) -> dict[str, Any]:
    """Contrast-blind Quasi-Likelihood NB GLM F-test with Smyth EB + Phipson guard + Kish df.

    Dispersion ``phi_common`` is estimated strictly from the reduced null design ``X_null``
    so strong true shifts cannot inflate common dispersion. Hypothesis tests (``F_stat``,
    ``pvalue``) use exact zero-pseudocount NB deviance LRTs, while display ``log2fc`` uses
    ``edgeR::predFC``-style ``prior_count_display`` shrinkage so complete-separation cell
    types report finite, interpretable fold changes.
    """
    from hdprovi.model._v2_counterfactual import _benjamini_hochberg, _fit_smyth_eb_prior

    K = np.asarray(counts, dtype=np.float64)
    lib = np.asarray(raw_lib, dtype=np.float64)
    X = np.asarray(design, dtype=np.float64)
    n_units, n_types = K.shape
    p = X.shape[1]
    rank = int(np.linalg.matrix_rank(X))
    df_resid = float(n_units - rank)
    if df_resid <= 0.0:
        raise ValueError(
            f"Design matrix has insufficient residual degrees of freedom (n_units={n_units}, rank={rank}). "
            "Reduce covariates or add donors."
        )

    if normalization == "tmm":
        eff_lib, norm_info = _tmm_edgeR_pooled(K, lib)
    elif normalization == "libsize":
        eff_lib = lib.copy()
        norm_info = {"fallback_donors": 0, "nf_min": 1.0, "nf_max": 1.0}
    else:
        raise ValueError(f"Unsupported normalization {normalization!r}; choose 'tmm' or 'libsize'.")

    offset = np.log(np.maximum(eff_lib, 1.0))
    active = K.sum(axis=0) > 0.0
    beta_out = np.full(n_types, np.nan, dtype=np.float64)
    lfc2_out = np.full(n_types, np.nan, dtype=np.float64)
    f_out = np.full(n_types, np.nan, dtype=np.float64)
    p_out = np.full(n_types, np.nan, dtype=np.float64)
    s2_post_out = np.full(n_types, np.nan, dtype=np.float64)

    if not active.any():
        return {
            "beta": beta_out,
            "log2fc": lfc2_out,
            "F_stat": f_out,
            "pvalue": p_out,
            "padj": _benjamini_hochberg(p_out),
            "phi_common": 0.0,
            "d0": 0.0,
            "s0_sq": float("nan"),
            "df_resid": df_resid,
            "s2_post": s2_post_out,
            "effective_libsize": eff_lib,
            "norm_info": norm_info,
        }

    K_a = K[:, active]
    m_a = K_a.shape[1]
    keep_null = [j for j in range(p) if j != contrast_idx]
    X_null = X[:, keep_null]
    df_null = float(n_units - int(np.linalg.matrix_rank(X_null)))

    # Contrast-blind NB common dispersion estimated strictly from X_null
    _, mu_p0 = _fit_nb_glm_irls(K_a, offset, X_null, np.zeros(m_a, dtype=np.float64), max_iter=15, ridge=ridge)
    num_phi = np.sum((K_a - mu_p0) ** 2 - mu_p0, axis=0) * (n_units / max(df_null, 1.0))
    den_phi = np.sum(mu_p0 * mu_p0, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        phi_raw = np.where(den_phi > 1e-6, num_phi / den_phi, 0.0)
    phi_raw = np.clip(np.nan_to_num(phi_raw, nan=0.0), 0.0, 5.0)
    good = (mu_p0.mean(axis=0) >= 0.5) & np.isfinite(phi_raw)
    phi_common = float(np.median(phi_raw[good])) if int(good.sum()) >= 3 else float(np.median(phi_raw))
    phi_vec = np.full(m_a, max(phi_common, 0.0), dtype=np.float64)

    # Zero-pseudocount NB GLM full vs null deviance LRT
    B_full, mu_full = _fit_nb_glm_irls(K_a, offset, X, phi_vec, max_iter=25, ridge=ridge)
    _, mu_null = _fit_nb_glm_irls(K_a, offset, X_null, phi_vec, max_iter=25, ridge=ridge)
    dev_full = _nb_deviance(K_a, mu_full, phi_vec)
    dev_null = _nb_deviance(K_a, mu_null, phi_vec)
    delta_dev = np.maximum(dev_null - dev_full, 0.0)

    # Kish Satterthwaite effective residual df under heterogeneous donor cell counts
    w_null = mu_null / np.maximum(1.0 + phi_vec[None, :] * mu_null, 1e-10)
    n_eff = (w_null.sum(axis=0) ** 2) / np.maximum(np.sum(w_null * w_null, axis=0), 1e-12)
    df_floor = min(2.0, df_resid)
    df_eff = np.clip(n_eff - float(rank), df_floor, df_resid)

    # Pearson QL dispersion + Smyth EB + Phipson upper-tail outlier guard + unit variance floor
    var_full = mu_full + phi_vec[None, :] * (mu_full * mu_full)
    s2_ql = np.sum(((K_a - mu_full) ** 2) / np.maximum(var_full, 1e-10), axis=0) / df_resid
    d0, s0_sq = _fit_smyth_eb_prior(np.where(s2_ql > 1e-6, s2_ql, np.nan), df_eff)
    d0_use = 50.0 if (np.isinf(d0) or d0 > 50.0) else d0
    if d0_use > 0.0 and np.isfinite(s0_sq) and s0_sq > 0.0:
        d0_vec = np.full(m_a, d0_use, dtype=np.float64)
        p_up = scipy_f.sf(s2_ql / max(s0_sq, 1e-12), df_eff, d0_use)
        is_hi = (s2_ql > s0_sq) & (p_up < 0.05)
        if is_hi.any():
            d0_vec[is_hi] = d0_use * np.clip(p_up[is_hi] / 0.05, 0.0, 1.0)
            d0_vec[(s2_ql > s0_sq) & (p_up < 0.005)] = 0.0
        s2_post = (d0_vec * s0_sq + df_eff * s2_ql) / np.maximum(d0_vec + df_eff, 1e-12)
        df_post = d0_vec + df_eff
    else:
        s2_post = np.maximum(s2_ql, 1e-6)
        df_post = df_eff

    s2_post = np.maximum(s2_post, 1.0)
    f_stat = delta_dev / s2_post
    pvals = scipy_f.sf(f_stat, 1.0, df_post)

    # edgeR::predFC-style shrunken display log2fc (stabilizes complete separation; p-values stay 0-pc)
    if prior_count_display > 0.0:
        lib_scale = eff_lib / max(float(np.mean(eff_lib)), 1.0)
        prior_vec = float(prior_count_display) * lib_scale[:, None]
        K_disp = K_a + prior_vec
        off_disp = np.log(np.maximum(eff_lib + float(prior_count_display) * float(m_a) * lib_scale, 1.0))
        B_disp, _ = _fit_nb_glm_irls(K_disp, off_disp, X, phi_vec, max_iter=25, ridge=ridge)
        beta_disp = B_disp[contrast_idx]
    else:
        beta_disp = B_full[contrast_idx]

    beta_out[active] = beta_disp
    lfc2_out[active] = beta_disp / math.log(2.0)
    f_out[active] = f_stat
    p_out[active] = np.clip(pvals, 0.0, 1.0)
    s2_post_out[active] = s2_post
    return {
        "beta": beta_out,
        "log2fc": lfc2_out,
        "F_stat": f_out,
        "pvalue": p_out,
        "padj": _benjamini_hochberg(p_out),
        "phi_common": float(phi_common),
        "d0": float(d0),
        "s0_sq": float(s0_sq),
        "df_resid": df_resid,
        "s2_post": s2_post_out,
        "effective_libsize": eff_lib,
        "norm_info": norm_info,
    }


def _build_da_design_matrix(
    unit_meta: pd.DataFrame,
    group_key: str,
    cov_keys: list[str],
    *,
    is_continuous_group: bool,
    level_a: Any | None = None,
    paired_donor_col: str | None = None,
) -> tuple[np.ndarray, list[str], int]:
    """Build intercept + tested term + adjustment covariates (+ optional donor blocks) for QLF-NB DA."""
    n_u = len(unit_meta)
    cols: list[np.ndarray] = [np.ones(n_u, dtype=np.float64)]
    names: list[str] = ["intercept"]

    if is_continuous_group:
        g_vals = unit_meta[group_key].to_numpy(dtype=np.float64)
        if not np.isfinite(g_vals).all():
            raise ValueError(f"Continuous group_key={group_key!r} contains non-finite values.")
        if float(np.std(g_vals)) <= 1e-12:
            raise ValueError(f"Continuous group_key={group_key!r} is constant across samples.")
        cols.append(g_vals)
        names.append(str(group_key))
    else:
        g_str = unit_meta[group_key].astype(str).to_numpy()
        cols.append((g_str == str(level_a)).astype(np.float64))
        names.append(f"{group_key}[{level_a}]")
    contrast_idx = 1

    # Add optional paired donor fixed effects first so donor-constant covariates are pruned cleanly.
    nuisance_terms: list[str] = []
    if paired_donor_col is not None:
        nuisance_terms.append(paired_donor_col)
    for c in cov_keys:
        if c != group_key and c != paired_donor_col and c not in nuisance_terms:
            nuisance_terms.append(c)

    cur_mat = np.column_stack(cols)
    cur_rank = int(np.linalg.matrix_rank(cur_mat))
    for term in nuisance_terms:
        s = unit_meta[term]
        is_num = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
        cand_cols: list[tuple[str, np.ndarray]] = []
        if is_num:
            vals = s.to_numpy(dtype=np.float64)
            if not np.isfinite(vals).all():
                raise ValueError(f"Covariate {term!r} contains non-finite values.")
            std = float(np.std(vals))
            if std > 1e-12:
                cand_cols.append((str(term), (vals - float(np.mean(vals))) / std))
        else:
            vals_str = s.astype(str).to_numpy()
            levels = sorted(set(vals_str.tolist()))
            if len(levels) >= 2:
                for lv in levels[1:]:
                    cand_cols.append((f"{term}[{lv}]", (vals_str == lv).astype(np.float64)))
        for cname, cvec in cand_cols:
            trial = np.column_stack([cur_mat, cvec])
            new_rank = int(np.linalg.matrix_rank(trial))
            if new_rank > cur_rank:
                cols.append(cvec)
                names.append(cname)
                cur_mat = trial
                cur_rank = new_rank

    return cur_mat, names, contrast_idx


def _differential_abundance_qlf_nb(
    obs: pd.DataFrame,
    *,
    sample_key: str,
    group_key: str,
    cell_type_key: str,
    samples: list[Any],
    covariates: list[str],
    normalization: Literal["tmm", "libsize"] = "tmm",
    min_samples_per_group: int = 4,
    donor_key: str | None = None,
    strata_key: str | None = None,
) -> pd.DataFrame:
    """Donor-level Quasi-Likelihood NB GLM test of discrete cell-type differential abundance."""
    from hdprovi._contracts import check_design, warn_if_samples_share_donors

    in_subset = obs[sample_key].isin(samples).to_numpy()
    if not in_subset.any():
        raise ValueError("No cells belong to the selected samples.")
    obs_sub = obs.loc[in_subset].copy()
    if obs_sub[cell_type_key].isna().any():
        raise ValueError(f"cell_type_key={cell_type_key!r} contains missing values.")

    cov_list = list(dict.fromkeys([*covariates, *([strata_key] if strata_key is not None else [])]))
    cov_list = [c for c in cov_list if c != group_key]
    all_meta_cols = list(
        dict.fromkeys([sample_key, group_key, *cov_list, *([donor_key] if donor_key is not None else [])])
    )
    missing_cols = [c for c in all_meta_cols if c not in obs_sub.columns]
    if missing_cols:
        raise KeyError(f"Column(s) {missing_cols} are not in adata.obs.")

    sample_info = obs_sub[all_meta_cols].drop_duplicates(subset=sample_key).set_index(sample_key)
    present_samples = [s for s in samples if s in sample_info.index]
    sample_info = sample_info.loc[present_samples].copy()

    g_series = sample_info[group_key]
    is_cont = (
        pd.api.types.is_numeric_dtype(g_series)
        and not pd.api.types.is_bool_dtype(g_series)
        and (len(pd.unique(g_series.dropna())) > 2)
    )

    level_a: Any | None = None
    level_b: Any | None = None
    design_type = "continuous"
    n_a: int | None = None
    n_b: int | None = None
    n_donors: int

    if is_cont:
        if len(present_samples) < max(min_samples_per_group, 3):
            raise ValueError(
                f"Continuous DA test on {group_key!r} requires at least {max(min_samples_per_group, 3)} samples; "
                f"found {len(present_samples)}."
            )
        if donor_key is not None and donor_key != sample_key:
            n_donors = int(sample_info[donor_key].nunique())
        else:
            n_donors = len(present_samples)
            if donor_key is None:
                warn_if_samples_share_donors(obs_sub, sample_key=sample_key, samples=present_samples)
    else:
        levels = pd.unique(g_series)
        if len(levels) != 2:
            raise ValueError(
                f"{group_key!r} must be numeric (continuous) or have exactly two levels across samples; "
                f"found {len(levels)}."
            )
        level_a, level_b = sorted(levels, key=str)
        design_df = check_design(
            obs_sub,
            sample_key=sample_key,
            covariate_keys=[group_key],
            donor_key=donor_key,
            sample_subset=present_samples,
        )
        design_row = design_df.iloc[0]
        design_type = str(design_row["design"])
        if design_type == "mixed":
            raise ValueError(
                f"Mixed between/within-donor design for {group_key!r} with donor_key={donor_key!r} "
                "is unsupported. Subset to a pure between-donor or paired longitudinal cohort."
            )
        labels = sample_info[group_key].to_numpy()
        n_a, n_b = int((labels == level_a).sum()), int((labels == level_b).sum())
        n_donors = int(design_row["n_donors"])
        min_unit = int(design_row["min_donors_per_level"]) if donor_key is not None else min(n_a, n_b)
        if min_unit < min_samples_per_group:
            unit_name = "donors" if donor_key is not None else "samples"
            raise ValueError(
                f"Each group needs at least {min_samples_per_group} {unit_name}; "
                f"found {level_a}={n_a}, {level_b}={n_b} (min {unit_name}={min_unit})."
            )
        if donor_key is None:
            warn_if_samples_share_donors(obs_sub, sample_key=sample_key, samples=present_samples)

    # Collapse technical replicate captures sharing (donor, group, covariates) by summing raw counts
    obs_sub["_da_ct"] = obs_sub[cell_type_key].astype(str)
    if donor_key is not None and donor_key != sample_key and design_type != "within_donor_paired":
        key_cols = [donor_key, group_key, *cov_list]
        unit_tuples: dict[Any, tuple[Any, ...]] = {}
        for s in present_samples:
            row = sample_info.loc[s]
            unit_tuples[s] = tuple(
                float(row[c])
                if (pd.api.types.is_numeric_dtype(sample_info[c]) and not pd.api.types.is_bool_dtype(sample_info[c]))
                else str(row[c])
                for c in key_cols
            )
        unique_u = list(dict.fromkeys(unit_tuples.values()))
        u_map = {t: f"u_{i}" for i, t in enumerate(unique_u)}
        s_to_u = {s: u_map[t] for s, t in unit_tuples.items()}
        obs_sub["_da_unit"] = obs_sub[sample_key].map(s_to_u)
        rep_rows = []
        rep_ids = []
        seen: set[str] = set()
        for s in present_samples:
            uid = s_to_u[s]
            if uid not in seen:
                seen.add(uid)
                rep_ids.append(uid)
                rep_rows.append(sample_info.loc[s])
        unit_meta = pd.DataFrame(rep_rows, index=pd.Index(rep_ids, name="_da_unit"))
    else:
        obs_sub["_da_unit"] = obs_sub[sample_key]
        unit_meta = sample_info.loc[present_samples].copy()

    ct_names = sorted(obs_sub["_da_ct"].unique().tolist())
    counts_df = pd.crosstab(obs_sub["_da_unit"], obs_sub["_da_ct"]).reindex(
        index=unit_meta.index, columns=ct_names, fill_value=0
    )
    K = counts_df.to_numpy(dtype=np.float64)
    raw_lib = K.sum(axis=1)

    paired_col = donor_key if (design_type == "within_donor_paired" and donor_key is not None) else None
    X, term_names, contrast_idx = _build_da_design_matrix(
        unit_meta,
        group_key,
        cov_list,
        is_continuous_group=is_cont,
        level_a=level_a,
        paired_donor_col=paired_col,
    )
    res = _qlf_nb_glm_da(K, raw_lib, X, contrast_idx, normalization=normalization)

    if is_cont:
        sep_flag = np.zeros(len(ct_names), dtype=bool)
    else:
        in_a = unit_meta[group_key].astype(str).to_numpy() == str(level_a)
        sum_a = K[in_a].sum(axis=0)
        sum_b = K[~in_a].sum(axis=0)
        sep_flag = ((sum_a == 0.0) & (sum_b > 0.0)) | ((sum_b == 0.0) & (sum_a > 0.0))

    df = pd.DataFrame(
        {
            "log2fc": res["log2fc"],
            "statistic": res["log2fc"],
            "F_stat": res["F_stat"],
            "n_cells": K.sum(axis=0).astype(int),
            "pvalue": res["pvalue"],
            "padj": res["padj"],
            "is_complete_separation": sep_flag,
        },
        index=pd.Index(ct_names, name=cell_type_key),
    )
    if is_cont:
        df = df.assign(
            covariate=str(group_key),
            n_samples=len(present_samples),
            n_donors=int(n_donors),
            design=design_type,
            method="qlf_nb",
        )
    else:
        df = df.assign(
            group_a=str(level_a),
            group_b=str(level_b),
            n_samples_a=int(n_a),
            n_samples_b=int(n_b),
            n_donors=int(n_donors),
            design=design_type,
            method="qlf_nb",
        )
    df.attrs.update(
        {
            "method": "qlf_nb",
            "normalization": normalization,
            "phi_common": float(res["phi_common"]),
            "eb_prior_df": float(res["d0"]),
            "eb_prior_var": float(res["s0_sq"]),
            "df_resid": float(res["df_resid"]),
            "covariates": cov_list,
            "design_terms": term_names,
            "effective_libsize": pd.Series(res["effective_libsize"], index=unit_meta.index),
            "norm_info": res["norm_info"],
        }
    )
    return df


def _label_permutations(n_a: int, n_total: int, max_exact: int, n_random: int, rng):
    """Group-A index sets: every combination when there are at most ``max_exact``, else random ones."""
    from itertools import combinations
    from math import comb

    if comb(n_total, n_a) <= max_exact:
        return [np.asarray(c) for c in combinations(range(n_total), n_a)], True
    return [np.sort(rng.permutation(n_total)[:n_a]) for _ in range(n_random)], False


def differential_abundance_test(
    model,
    *,
    adata,
    sample_key: str,
    group_key: str,
    cell_type_key: str,
    validated_sample_order: list,
    method: Literal["qlf_nb", "knn_permutation"] | None = None,
    covariates: str | Sequence[str] | None = None,
    normalization: Literal["tmm", "libsize"] = "tmm",
    density_estimator: Literal["knn"] | None = None,
    k: int = 50,
    batch_size: int = 128,
    min_samples_per_group: int | None = None,
    max_exact: int = 10000,
    n_permutations: int = 9999,
    donor_key: str | None = None,
    strata_key: str | None = None,
    random_state: int | None = 0,
) -> pd.DataFrame:
    """Donor-level test of differential abundance per discrete cell group.

    By default (``method="qlf_nb"``), fits a contrast-blind Quasi-Likelihood Negative Binomial
    GLM with Robinson-Oshlack pooled TMM effective library sizes, Smyth Empirical-Bayes
    dispersion moderation with Phipson upper-tail outlier protection, Kish Satterthwaite
    effective degrees of freedom, and exact zero-pseudocount deviance LRT F-tests. Supports
    unblocked, multi-covariate (``covariates``), continuous (numeric ``group_key``),
    between-donor, and within-donor paired longitudinal designs, and stays calibrated under
    strong (10x) cell-count imbalance and compositional closure.

    Legacy ``method="knn_permutation"`` retains donor-level kNN density-ratio permutations
    (exact or random splits; paired sign-flip permutations attach ``donor_log_ratios``),
    emitting a warning whenever group mean cell counts differ by more than ``1.5x``.
    """
    from scipy.stats import false_discovery_control

    from hdprovi._contracts import check_design, warn_if_samples_share_donors
    from hdprovi.model._cohort_v2 import generate_design_permutations

    if density_estimator is not None and density_estimator != "knn":
        raise ValueError(
            "differential_abundance_test needs density_estimator='knn'; 'posterior' is not calibrated under a null."
        )
    resolved_method: Literal["qlf_nb", "knn_permutation"]
    if method is None:
        resolved_method = "knn_permutation" if density_estimator == "knn" else "qlf_nb"
    elif method in ("qlf_nb", "knn_permutation"):
        resolved_method = method
    else:
        raise ValueError(f"Unsupported method {method!r}; choose 'qlf_nb' or 'knn_permutation'.")

    cov_list = (
        []
        if covariates is None
        else ([covariates] if isinstance(covariates, str) else [str(c) for c in covariates])
    )
    resolved_min_samples = (
        int(min_samples_per_group)
        if min_samples_per_group is not None
        else (4 if resolved_method == "qlf_nb" else 8)
    )

    if isinstance(n_permutations, bool) or not isinstance(n_permutations, (int, np.integer)) or int(n_permutations) < 1:
        raise ValueError(f"n_permutations must be an integer >= 1; got {n_permutations!r}.")

    obs = model._get_obs_df(adata) if hasattr(model, "_get_obs_df") else adata.obs
    if resolved_method == "qlf_nb":
        return _differential_abundance_qlf_nb(
            obs,
            sample_key=sample_key,
            group_key=group_key,
            cell_type_key=cell_type_key,
            samples=list(validated_sample_order),
            covariates=cov_list,
            normalization=normalization,
            min_samples_per_group=resolved_min_samples,
            donor_key=donor_key,
            strata_key=strata_key,
        )

    if cov_list:
        raise ValueError(
            "covariates is only supported with method='qlf_nb'. Use strata_key for blocked "
            "permutations or switch to the default method='qlf_nb'."
        )
    info_cols = list(dict.fromkeys(c for c in (sample_key, group_key, donor_key, strata_key) if c is not None))
    sample_info = obs[info_cols].drop_duplicates(subset=sample_key).set_index(sample_key)
    samples = [s for s in validated_sample_order if s in sample_info.index]

    def _sample_col(col: str) -> np.ndarray:
        if col == sample_key:
            return np.asarray(samples)
        return sample_info.loc[samples, col].to_numpy()

    levels = pd.unique(_sample_col(group_key))
    if len(levels) != 2:
        raise ValueError(f"{group_key!r} must have exactly two levels across samples, found {len(levels)}.")
    level_a, level_b = sorted(levels, key=str)

    design_df = check_design(
        obs,
        sample_key=sample_key,
        covariate_keys=[group_key],
        donor_key=donor_key,
        sample_subset=samples,
    )
    design_row = design_df.iloc[0]
    design_type = str(design_row["design"])
    if design_type == "mixed":
        raise ValueError(
            f"Mixed between/within-donor design for {group_key!r} with donor_key={donor_key!r} "
            "is unsupported. Subset to a pure between-donor or paired longitudinal cohort."
        )

    labels = _sample_col(group_key)
    n_a, n_b = int((labels == level_a).sum()), int((labels == level_b).sum())
    n_donors = int(design_row["n_donors"])
    min_unit = int(design_row["min_donors_per_level"]) if donor_key is not None else min(n_a, n_b)
    if min_unit < resolved_min_samples:
        unit_name = "donors" if donor_key is not None else "samples"
        raise ValueError(
            f"Each group needs at least {resolved_min_samples} {unit_name}; "
            f"found {level_a}={n_a}, {level_b}={n_b} (min {unit_name}={min_unit})."
        )

    if design_type != "within_donor_paired":
        cell_counts_s = obs[sample_key].value_counts().reindex(samples, fill_value=0).to_numpy(dtype=np.float64)
        mean_a = float(np.mean(cell_counts_s[labels == level_a]))
        mean_b = float(np.mean(cell_counts_s[labels == level_b]))
        if min(mean_a, mean_b) > 0.0:
            ratio = max(mean_a, mean_b) / min(mean_a, mean_b)
            if ratio > MAX_GROUP_CELL_RATIO:
                warnings.warn(
                    f"Legacy unpaired method='knn_permutation' has a {ratio:.2f}x group cell-count "
                    f"imbalance ({level_a} mean={mean_a:.0f}, {level_b} mean={mean_b:.0f}, limit "
                    f"{MAX_GROUP_CELL_RATIO}x), which inflates false positives under the null. "
                    "Use the default method='qlf_nb' instead.",
                    UserWarning,
                    stacklevel=3,
                )

    if donor_key is None:
        warn_if_samples_share_donors(obs, sample_key=sample_key, samples=samples)

    da_ds, aggregate = differential_abundance(
        model,
        adata=adata,
        sample_key=sample_key,
        sample_cov_keys=[group_key],
        omit_original_sample=True,
        batch_size=batch_size,
        validated_sample_order=samples,
        density_estimator="knn",
        k=k,
        _return_aggregator=True,
    )
    in_subset = obs[sample_key].isin(samples).to_numpy()
    if obs[cell_type_key][in_subset].isna().any():
        raise ValueError(f"cell_type_key={cell_type_key!r} contains missing values.")
    groups = obs[cell_type_key].astype(str).to_numpy()
    group_names = np.unique(groups[in_subset])
    members = [(groups == g) & in_subset for g in group_names]
    samples_arr = np.asarray(samples)
    rng = np.random.default_rng(random_state if random_state is not None else settings.seed)

    donor_arr = _sample_col(donor_key) if donor_key is not None else None
    strata_arr = _sample_col(strata_key) if strata_key is not None else None

    if design_type == "within_donor_paired" and donor_arr is not None:
        if strata_arr is not None:
            for d in pd.unique(donor_arr):
                if len(set(strata_arr[donor_arr == d].tolist())) != 1:
                    raise ValueError(
                        f"strata_key={strata_key!r} varies within donor {d!r}; "
                        "within-donor paired sign-flip permutations cannot preserve differing strata."
                    )
        # Pool raw k-NN neighbor counts & reference totals per (donor, cell_group) BEFORE
        # taking log-ratios, using size-proportional pseudocounts c0 * n_ref / (n_a_ref + n_b_ref)
        # (c0 = 1.0, reducing to 0.5 when n_a_ref == n_b_ref) so unequal sample sizes stay unbiased.
        knn_c = da_ds.attrs.get("_knn_counts")
        knn_r = da_ds.attrs.get("_knn_n_ref")
        lp_mat = np.asarray(da_ds["log_probs"].values, dtype=np.float64)
        obs_sample_vals = obs[sample_key].to_numpy()
        donor_order = list(pd.unique(donor_arr))
        donor_deltas = np.empty((len(donor_order), len(group_names)), dtype=np.float64)
        for d_i, d in enumerate(donor_order):
            idx_a = int(np.flatnonzero((donor_arr == d) & (labels == level_a))[0])
            idx_b = int(np.flatnonzero((donor_arr == d) & (labels == level_b))[0])
            if knn_c is not None and knn_r is not None:
                not_d = (obs_sample_vals != samples[idx_a]) & (obs_sample_vals != samples[idx_b])
                for g_i, m in enumerate(members):
                    q = m & not_d
                    if not q.any():
                        donor_deltas[d_i, g_i] = np.nan
                        continue
                    k_a = float(knn_c[q, idx_a].sum())
                    n_a_ref = float(knn_r[q, idx_a].sum())
                    k_b = float(knn_c[q, idx_b].sum())
                    n_b_ref = float(knn_r[q, idx_b].sum())
                    if n_a_ref <= 0.0 or n_b_ref <= 0.0:
                        donor_deltas[d_i, g_i] = np.nan
                    elif k_a == 0.0 and k_b == 0.0:
                        donor_deltas[d_i, g_i] = 0.0
                    else:
                        tot_ref = n_a_ref + n_b_ref
                        c_a = n_a_ref / tot_ref
                        c_b = n_b_ref / tot_ref
                        donor_deltas[d_i, g_i] = np.log((k_a + c_a) / n_a_ref) - np.log((k_b + c_b) / n_b_ref)
            else:
                cell_diff = lp_mat[:, idx_a] - lp_mat[:, idx_b]
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    donor_deltas[d_i] = [np.nanmean(cell_diff[m]) for m in members]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            observed = np.nanmean(donor_deltas, axis=0)
        n_d = len(donor_order)
        if 2**n_d <= max_exact:
            import itertools

            signs_list = [np.asarray(bits, dtype=np.float64) for bits in itertools.product((-1.0, 1.0), repeat=n_d)]
            exact = True
        else:
            signs_list = [rng.choice((-1.0, 1.0), size=n_d) for _ in range(int(n_permutations))]
            exact = False
        exceed = np.zeros(len(group_names), dtype=np.float64)
        valid_perms = np.zeros(len(group_names), dtype=np.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for signs in signs_list:
                perm_stat = np.nanmean(signs[:, None] * donor_deltas, axis=0)
                fin_p = np.isfinite(perm_stat)
                exceed += fin_p & (np.abs(perm_stat) >= np.abs(observed) - 1e-12)
                valid_perms += fin_p
        n_perms_used = len(signs_list)
        finite = np.isfinite(observed) & (valid_perms > 0.0)
        pvalue = np.where(
            finite,
            exceed / np.maximum(valid_perms, 1.0) if exact else (1.0 + exceed) / (1.0 + valid_perms),
            np.nan,
        )
        padj = np.full(len(group_names), np.nan)
        if finite.any():
            padj[finite] = false_discovery_control(pvalue[finite], method="bh")
        df = pd.DataFrame(
            {
                "statistic": observed,
                "n_cells": [int(m.sum()) for m in members],
                "pvalue": np.where(finite, pvalue, np.nan),
                "padj": padj,
            },
            index=pd.Index(group_names, name=cell_type_key),
        ).assign(
            group_a=str(level_a),
            group_b=str(level_b),
            n_samples_a=n_a,
            n_samples_b=n_b,
            n_donors=n_donors,
            design=design_type,
            n_permutations=n_perms_used,
            exact=exact,
        )
        df.attrs["donor_log_ratios"] = pd.DataFrame(
            donor_deltas,
            index=pd.Index([str(d) for d in donor_order], name=donor_key),
            columns=pd.Index(group_names, name=cell_type_key),
        )
        return df

    if donor_arr is None and strata_arr is None:
        splits, exact = _label_permutations(n_a, len(samples), max_exact, n_permutations, rng)
        perm_a_indices = splits
        resolved_design = "unblocked"
    else:
        perm_labels, exact, resolved_design = generate_design_permutations(
            labels,
            donor_ids=donor_arr,
            strata=strata_arr,
            max_exact=max_exact,
            n_permutations=n_permutations,
            rng=rng,
        )
        perm_a_indices = [np.flatnonzero(p == level_a) for p in perm_labels]

    obs_a_idx = np.flatnonzero(labels == level_a)
    knn_c = da_ds.attrs.get("_knn_counts") if da_ds is not None else None
    knn_r = da_ds.attrs.get("_knn_n_ref") if da_ds is not None else None

    if knn_c is not None and knn_r is not None:
        # Chunk-vectorized donor-label permutations via BLAS SGEMM (knn_counts_f32 @ mask_mat)
        # with exact complements c_b = k - c_a and r_b = tot_r - r_a.
        sub_idx = np.flatnonzero(in_subset)
        n_s = len(samples)
        n_g = len(group_names)
        cell_groups_sub = groups[sub_idx]
        group_pos = [np.flatnonzero(cell_groups_sub == g) for g in group_names]
        order = np.concatenate(group_pos)
        group_slices: list[tuple[int, int]] = []
        cursor = 0
        for gp in group_pos:
            nxt = cursor + int(gp.size)
            group_slices.append((cursor, nxt))
            cursor = nxt

        kc_ord_int = knn_c[sub_idx][order]
        kc_f32 = np.ascontiguousarray(kc_ord_int, dtype=np.float32)
        tot_c = kc_ord_int.sum(axis=1)
        use_lut = int(tot_c.min()) == int(k) and int(tot_c.max()) == int(k) and int(k) <= 10000
        log_c_lut = (
            np.log(np.arange(int(k) + 1, dtype=np.float64) + 0.5)
            - np.log(int(k) - np.arange(int(k) + 1, dtype=np.float64) + 0.5)
            if use_lut
            else None
        )

        # Every cell of sample s shares the same leave-own-sample-out reference count row.
        cell_sample_codes = pd.Index(samples).get_indexer(obs[sample_key].to_numpy()[sub_idx][order])
        sample_sizes = np.bincount(cell_sample_codes, minlength=n_s).astype(np.float64)
        kr_by_sample = np.tile(sample_sizes, (n_s, 1))
        np.fill_diagonal(kr_by_sample, 0.0)
        tot_r_by_sample = kr_by_sample.sum(axis=1, keepdims=True)
        group_sample_frac = np.zeros((n_g, n_s), dtype=np.float64)
        for g_i, (s0, s1) in enumerate(group_slices):
            group_sample_frac[g_i] = np.bincount(cell_sample_codes[s0:s1], minlength=n_s) / max(s1 - s0, 1)

        def _eval_masks(mask_f32: np.ndarray) -> np.ndarray:
            c_a = kc_f32 @ mask_f32  # (N_sub, B), exact integer counts in 0..k
            mask_f64 = mask_f32.astype(np.float64)
            r_a_s = kr_by_sample @ mask_f64  # (S, B)
            r_b_s = tot_r_by_sample - r_a_s  # (S, B)
            out_stats = np.empty((n_g, mask_f32.shape[1]), dtype=np.float64)
            if bool((r_a_s > 0.0).all() and (r_b_s > 0.0).all()):
                log_r_ratio_s = np.log(r_b_s) - np.log(r_a_s)
                r_term = group_sample_frac @ log_r_ratio_s
                for g_i, (s0, s1) in enumerate(group_slices):
                    if log_c_lut is not None:
                        c_term = log_c_lut[np.rint(c_a[s0:s1]).astype(np.int32)].mean(axis=0)
                    else:
                        ca_g = c_a[s0:s1].astype(np.float64)
                        cb_g = tot_c[s0:s1, None] - ca_g
                        c_term = (np.log(ca_g + 0.5) - np.log(cb_g + 0.5)).mean(axis=0)
                    out_stats[g_i] = c_term + r_term[g_i]
            else:
                valid_s = (r_a_s > 0.0) & (r_b_s > 0.0)
                with np.errstate(divide="ignore", invalid="ignore"):
                    log_r_ratio_s = np.where(valid_s, np.log(r_b_s) - np.log(r_a_s), 0.0)
                for g_i, (s0, s1) in enumerate(group_slices):
                    sc_g = cell_sample_codes[s0:s1]
                    ok_g = valid_s[sc_g]
                    if log_c_lut is not None:
                        c_val_g = log_c_lut[np.rint(c_a[s0:s1]).astype(np.int32)]
                    else:
                        ca_g = c_a[s0:s1].astype(np.float64)
                        cb_g = tot_c[s0:s1, None] - ca_g
                        c_val_g = np.log(ca_g + 0.5) - np.log(cb_g + 0.5)
                    sc_mat = np.where(ok_g, c_val_g + log_r_ratio_s[sc_g], 0.0)
                    cnt_g = ok_g.sum(axis=0)
                    out_stats[g_i] = np.where(cnt_g > 0, sc_mat.sum(axis=0) / np.maximum(cnt_g, 1), np.nan)
            return out_stats

        obs_mask = np.zeros((n_s, 1), dtype=np.float32)
        obs_mask[obs_a_idx, 0] = 1.0
        observed = _eval_masks(obs_mask)[:, 0]
        abs_obs = np.abs(observed)[:, None] - 1e-12

        exceed = np.zeros(n_g, dtype=np.float64)
        valid_perms = np.zeros(n_g, dtype=np.float64)
        n_total_perms = len(perm_a_indices)
        chunk_size = max(1, min(n_total_perms, int(8_000_000 // max(int(sub_idx.size), 1))))
        for start in range(0, n_total_perms, chunk_size):
            batch_splits = perm_a_indices[start : start + chunk_size]
            bsz = len(batch_splits)
            mask_mat = np.zeros((n_s, bsz), dtype=np.float32)
            for col_i, a_idx in enumerate(batch_splits):
                mask_mat[a_idx, col_i] = 1.0
            perm_stats = _eval_masks(mask_mat)
            fin_p = np.isfinite(perm_stats)
            exceed += np.sum(fin_p & (np.abs(perm_stats) >= abs_obs), axis=1)
            valid_perms += np.sum(fin_p, axis=1)
    else:

        def statistic(a_idx: np.ndarray) -> np.ndarray:
            in_a = np.zeros(len(samples), dtype=bool)
            in_a[a_idx] = True
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                score = aggregate(samples_arr[in_a]) - aggregate(samples_arr[~in_a])
                return np.asarray([np.nanmean(score[m]) for m in members])

        observed = statistic(obs_a_idx)
        exceed = np.zeros(len(group_names), dtype=np.float64)
        valid_perms = np.zeros(len(group_names), dtype=np.float64)
        for a_idx in perm_a_indices:
            p_stat = statistic(a_idx)
            fin_p = np.isfinite(p_stat)
            exceed += fin_p & (np.abs(p_stat) >= np.abs(observed) - 1e-12)
            valid_perms += fin_p
    finite = np.isfinite(observed) & (valid_perms > 0.0)
    pvalue = np.where(
        finite,
        exceed / np.maximum(valid_perms, 1.0) if exact else (1.0 + exceed) / (1.0 + valid_perms),
        np.nan,
    )
    padj = np.full(len(group_names), np.nan)
    if finite.any():
        padj[finite] = false_discovery_control(pvalue[finite], method="bh")
    return pd.DataFrame(
        {
            "statistic": observed,
            "n_cells": [int(m.sum()) for m in members],
            "pvalue": np.where(finite, pvalue, np.nan),
            "padj": padj,
        },
        index=pd.Index(group_names, name=cell_type_key),
    ).assign(
        group_a=str(level_a),
        group_b=str(level_b),
        n_samples_a=n_a,
        n_samples_b=n_b,
        n_donors=n_donors,
        design=resolved_design,
        n_permutations=len(perm_a_indices),
        exact=exact,
    )


def get_outlier_cell_sample_pairs(
    model,
    *,
    adata=None,
    sample_key: str,
    subsample_size: int | None = 5_000,
    quantile_threshold: float = 0.05,
    admissibility_threshold: float = 0.0,
    batch_size: int = 256,
    random_state: int | None = 0,
    threshold_mode: str = "global",
    require_matched_modality: bool = False,
) -> xr.Dataset:
    """Compute admissible cell-sample pairs using aggregated posteriors over ``u``.

    One global threshold is used: the ``quantile_threshold`` quantile of leave-one-out
    scores pooled over all samples. A cell scored against its own sample excludes its own
    component, so about ``quantile_threshold`` of own-sample pairs fail by design (0.95
    admissible at the default). The private DE filter therefore drops about that share of
    cells from their own sample. ``get_counterfactual_latent`` uses a different rule (one
    threshold per target sample), so its ``admissible`` flag is a different quantity.

    A registered sample with no cells in ``adata`` gets a NaN, inadmissible column and adds
    no threshold scores. A sample whose mixture has one component (a one-cell sample, or
    ``subsample_size=1``) gives that cell a NaN, inadmissible score for its own sample and
    adds no threshold score. ``random_state`` seeds the per-sample subsample; ``None`` uses
    :attr:`scvi.settings.seed` when set, otherwise the subsample is not reproducible.
    """
    if subsample_size is not None and (isinstance(subsample_size, bool) or int(subsample_size) < 1):
        raise ValueError(f"subsample_size must be a positive integer or None; got {subsample_size!r}.")
    if (
        isinstance(quantile_threshold, bool)
        or not np.isfinite(quantile_threshold)
        or not (0.0 <= float(quantile_threshold) <= 1.0)
    ):
        raise ValueError(f"quantile_threshold must lie in [0, 1]; got {quantile_threshold!r}.")
    if threshold_mode not in {"global", "per_sample"}:
        raise ValueError(f"threshold_mode must be 'global' or 'per_sample'; got {threshold_mode!r}.")
    rng = np.random.default_rng(random_state if random_state is not None else settings.seed)
    adata = model._validate_anndata(adata)
    us = model.get_latent_representation(
        adata,
        give_mean=True,
        give_z=False,
        batch_size=batch_size,
    )

    sample_values = list(model.sample_order) if hasattr(model, "sample_order") else list(adata.obs[sample_key].unique())
    log_probs = []
    thresholds = []
    per_sample_thresholds: list[float] = []
    n_splits = max(int(np.ceil(adata.n_obs / batch_size)), 1)
    obs_df = model._get_obs_df(adata) if hasattr(model, "_get_obs_df") else adata.obs
    cell_samples_str = obs_df[sample_key].astype(str).to_numpy()
    for sample_name in tqdm(sample_values, desc="Outlier cell-sample scores"):
        sample_idxs = np.where(obs_df[sample_key].to_numpy() == sample_name)[0]
        if sample_idxs.size == 0:
            # A registered sample absent from this adata has no mixture: every pair is
            # NaN and inadmissible, and it adds no threshold scores.
            log_probs.append(np.full((us.shape[0], 1), np.nan, dtype=np.float32))
            per_sample_thresholds.append(float("nan"))
            continue
        if subsample_size is not None and sample_idxs.shape[0] > subsample_size:
            # Sorted, so component j is the j-th index whatever order the loader keeps.
            sample_idxs = np.sort(rng.choice(sample_idxs, size=subsample_size, replace=False))

        ap = model.get_aggregated_posterior(
            adata=adata,
            indices=sample_idxs,
            batch_size=batch_size,
        )
        in_sample = torch.as_tensor(
            us[sample_idxs],
            dtype=ap.component_distribution.base_dist.loc.dtype,
            device=ap.component_distribution.base_dist.loc.device,
        )
        # A one-component mixture has no leave-one-out score, so it adds nothing to the
        # pooled threshold (its 1x1 entry would be the cell's own self-density).
        if sample_idxs.shape[0] > 1:
            loo_s = _leave_one_out_max(ap.component_distribution, in_sample, batch_size).detach().cpu()
            thresholds.append(loo_s)
            per_sample_thresholds.append(float(np.quantile(loo_s.numpy(), q=quantile_threshold)))
        else:
            per_sample_thresholds.append(float("nan"))

        # A cell inside this sample's subsample must not match its own component,
        # mirroring the leave-one-out thresholds above.
        own_component = np.full(us.shape[0], -1, dtype=np.int64)
        own_component[sample_idxs] = np.arange(sample_idxs.shape[0])

        sample_log_probs = []
        for rows in np.array_split(np.arange(us.shape[0]), n_splits):
            u_tensor = torch.as_tensor(
                us[rows],
                dtype=ap.component_distribution.base_dist.loc.dtype,
                device=ap.component_distribution.base_dist.loc.device,
            )
            comp_log_probs = ap.component_distribution.log_prob(u_tensor.unsqueeze(-2))
            chunk_own = own_component[rows]
            hit = np.nonzero(chunk_own >= 0)[0]
            if hit.size:
                comp_log_probs[
                    torch.as_tensor(hit, device=comp_log_probs.device),
                    torch.as_tensor(chunk_own[hit], device=comp_log_probs.device),
                ] = -float("inf")
            sample_log_probs.append(comp_log_probs.max(dim=1, keepdim=True).values.cpu().numpy())
        sample_scores = np.concatenate(sample_log_probs, axis=0)
        if sample_idxs.shape[0] == 1:
            # The only component is the cell itself: no independent reference, so NaN
            # (inadmissible), as in differential_abundance.
            sample_scores[sample_idxs] = np.nan
        log_probs.append(sample_scores)

    if not thresholds:
        raise ValueError(
            f"No registered sample of '{sample_key}' has at least 2 cells in adata; "
            "leave-one-out thresholds are undefined."
        )
    threshold_values = torch.cat(thresholds).numpy()
    global_threshold = np.quantile(threshold_values, q=quantile_threshold)
    log_probs = np.concatenate(log_probs, axis=1)
    if threshold_mode == "per_sample":
        thr_row = np.asarray(per_sample_thresholds, dtype=np.float64)[None, :]
        log_ratios = log_probs - thr_row
    else:
        log_ratios = log_probs - global_threshold

    admissible = log_ratios > admissibility_threshold
    if require_matched_modality:
        noise_modes = getattr(model, "sample_noise_modes_", None)
        if isinstance(noise_modes, dict) and noise_modes:
            cell_modes = np.asarray([noise_modes.get(str(s), None) for s in cell_samples_str], dtype=object)[:, None]
            tgt_modes = np.asarray([noise_modes.get(str(s), None) for s in sample_values], dtype=object)[None, :]
            known = (cell_modes != None) & (tgt_modes != None)  # noqa: E711
            admissible = admissible & known & (cell_modes == tgt_modes)
        else:
            warnings.warn(
                "require_matched_modality=True requested, but model has no populated sample_noise_modes_; "
                "modality matching could not be applied.",
                UserWarning,
                stacklevel=2,
            )

    coords = {"cell_name": adata.obs_names.to_numpy(), "sample": np.asarray(sample_values)}
    return xr.Dataset(
        {
            "log_probs": (["cell_name", "sample"], log_probs),
            "log_ratios": (["cell_name", "sample"], log_ratios),
            "is_admissible": (
                ["cell_name", "sample"],
                admissible,
            ),
        },
        coords=coords,
    )


# ---------------------------------------------------------------------------
# GloScope sample-level divergences and classical MDS
# ---------------------------------------------------------------------------

MIN_CELLS = 500  # GloScope warns below this many cells per sample

# threadpool limits are process-wide, so two threads must not set and restore them at once
_BLAS_LOCK = threading.Lock()


@contextmanager
def _single_blas_thread():
    """Run the many small GMM fits and scorings on one BLAS thread; more threads only contend."""
    with _BLAS_LOCK, threadpool_limits(limits=1):
        yield


def _gmm(x: np.ndarray, num_components: tuple[int, ...], random_state: int | None):
    """Fit one full-covariance GMM per candidate component count; keep the best BIC."""
    from sklearn.mixture import GaussianMixture

    candidates = sorted({min(g, x.shape[0] - 1) for g in num_components})
    fits = [GaussianMixture(g, covariance_type="full", random_state=random_state).fit(x) for g in candidates]
    best = min(fits, key=lambda m: m.bic(x))
    best.hard_weights_ = np.bincount(best.predict(x), minlength=best.n_components) / x.shape[0]
    return best


def _sample_gmm(model, r: int, rng: np.random.Generator) -> np.ndarray:
    """Draw ``r`` points from a fitted full-covariance mixture; component counts follow its hard-classification shares."""
    counts = rng.multinomial(r, model.hard_weights_)
    parts = [rng.multivariate_normal(model.means_[c], model.covariances_[c], size=n) for c, n in enumerate(counts) if n]
    return np.vstack(parts)


def _kth_distance(query: np.ndarray, reference: np.ndarray, k: int, self_match: bool) -> np.ndarray:
    """Distance from each query point to its k-th neighbour in ``reference``."""
    from sklearn.neighbors import NearestNeighbors

    n_neighbors = k + 1 if self_match else k
    dist, _ = NearestNeighbors(n_neighbors=n_neighbors).fit(reference).kneighbors(query)
    return dist[:, -1]


def _kth_cdist_self(x: np.ndarray, k: int, self_match: bool, chunk: int = 1024) -> np.ndarray:
    """Exact Euclidean distance from each row of ``x`` to its k-th neighbour in ``x``."""
    from scipy.spatial.distance import cdist

    rank = k if self_match else k - 1
    n = x.shape[0]
    if n * n <= 4_000_000:
        dmat = cdist(x, x, metric="euclidean")
        return np.partition(dmat, rank, axis=1)[:, rank]
    out = np.empty(n, dtype=np.float64)
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        dmat = cdist(x[start:end], x, metric="euclidean")
        out[start:end] = np.partition(dmat, rank, axis=1)[:, rank]
    return out


def _kth_cdist_pair(x: np.ndarray, y: np.ndarray, k: int, chunk: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    """Exact k-th Euclidean cross-distances ``x -> y`` and ``y -> x`` with bounded memory."""
    from scipy.spatial.distance import cdist

    n, m = x.shape[0], y.shape[0]
    rank = k - 1
    if n * m <= 4_000_000:
        dmat = cdist(x, y, metric="euclidean")
        return (
            np.partition(dmat, rank, axis=1)[:, rank],
            np.partition(dmat, rank, axis=0)[rank, :],
        )
    xy = np.empty(n, dtype=np.float64)
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        dmat = cdist(x[start:end], y, metric="euclidean")
        xy[start:end] = np.partition(dmat, rank, axis=1)[:, rank]
    yx = np.empty(m, dtype=np.float64)
    for start in range(0, m, chunk):
        end = min(start + chunk, m)
        dmat = cdist(y[start:end], x, metric="euclidean")
        yx[start:end] = np.partition(dmat, rank, axis=1)[:, rank]
    return xy, yx


def _knn_kl(x: np.ndarray, y: np.ndarray, k: int) -> float:
    """Directed KL(x || y) by the k-NN estimator of FNN::KL.divergence, ``log(m / n)`` term included."""
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or int(k) < 1:
        raise ValueError(f"k must be an integer >= 1; got {k!r}.")
    k = int(k)
    n, d = x.shape
    m = y.shape[0]
    rho = np.maximum(_kth_distance(x, x, k, self_match=True), 1e-300)
    nu = np.maximum(_kth_distance(x, y, k, self_match=False), 1e-300)
    return float(d * np.mean(np.log(nu) - np.log(rho)) + np.log(m / n))


def _knn_js_terms(
    d_self: np.ndarray,
    d_cross: np.ndarray,
    n_self: int,
    n_cross: int,
    dim: int,
) -> np.ndarray:
    """Compute per-point JS log-ratio terms matching GloScope's ``.calc_JS`` bit-for-bit.

    Falls back to log-space ``logaddexp`` when ``r**d`` underflows or overflows (e.g. duplicate cells).
    """
    with np.errstate(over="ignore", under="ignore"):
        v_self = d_self**dim
        v_cross = d_cross**dim
    bad = (v_self <= 0.0) | (v_cross <= 0.0) | (~np.isfinite(v_self)) | (~np.isfinite(v_cross))
    if not bad.any():
        return np.log(2 * n_cross * v_cross / (n_cross * v_cross + (n_self - 1) * v_self))
    out = np.empty_like(d_self, dtype=np.float64)
    good = ~bad
    if good.any():
        out[good] = np.log(2 * n_cross * v_cross[good] / (n_cross * v_cross[good] + (n_self - 1) * v_self[good]))
    log_s = np.log(np.maximum(d_self[bad], 1e-300))
    log_c = np.log(np.maximum(d_cross[bad], 1e-300))
    out[bad] = np.log(2.0 * n_cross) - np.logaddexp(
        np.log(float(n_cross)),
        np.log(float(max(n_self - 1, 1))) + dim * (log_s - log_c),
    )
    return out


def _knn_js(x: np.ndarray, y: np.ndarray, k: int) -> float:
    """Plug-in k-NN Jensen-Shannon divergence, as GloScope's ``.calc_JS``.

    As there (``RANN::nn2`` with the sample as its own query), the within-sample k-th
    neighbour counts the point itself, so it is the (k-1)-th other point.
    """
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or int(k) < 1:
        raise ValueError(f"k must be an integer >= 1; got {k!r}.")
    k = int(k)
    n, d = x.shape
    m = y.shape[0]
    d_xx = _kth_distance(x, x, k, self_match=False)
    d_xy = _kth_distance(x, y, k, self_match=False)
    d_yy = _kth_distance(y, y, k, self_match=False)
    d_yx = _kth_distance(y, x, k, self_match=False)
    term_x = _knn_js_terms(d_xx, d_xy, n, m, d)
    term_y = _knn_js_terms(d_yy, d_yx, m, n, d)
    return float(term_x.mean() / 2 + term_y.mean() / 2)


_DEFAULT_KNN_KL = _knn_kl
_DEFAULT_KNN_JS = _knn_js


def sample_divergence(
    embedding: npt.ArrayLike,
    sample_ids: npt.ArrayLike,
    samples: list | None = None,
    density_estimator: Literal["knn", "gmm"] = "knn",
    dist_metric: Literal["KL", "JS"] = "KL",
    n_draws: int = 10000,
    num_components: tuple[int, ...] = (5, 10, 15, 20),
    k: int = 50,
    random_state: int | None = 0,
    gmm_model: Literal["full"] = "full",
) -> tuple[np.ndarray, list]:
    """Symmetric divergence between the cell distributions of every pair of samples.

    Parameters
    ----------
    embedding
        ``(n_cell, n_dim)`` cell coordinates.
    sample_ids
        ``(n_cell,)`` sample label of each cell.
    samples
        Sample order of the output. Defaults to the sorted unique labels.
    density_estimator
        ``"gmm"`` fits a Gaussian mixture per sample; ``"knn"`` uses k-nearest-neighbour
        estimators with no density fit.
    dist_metric
        ``"KL"``: ``KL(p||q) + KL(q||p)``. ``"JS"``: Jensen-Shannon divergence. The
        plug-in JS estimators can fall below zero for close samples; such values are set
        to 0 with a warning that gives their count.
    n_draws
        Monte Carlo draws per sample pair and direction (GMM only).
    num_components
        Candidate component counts for the GMM, chosen by BIC; capped at ``n_cell - 1``.
    k
        Neighbour rank for ``density_estimator="knn"``. Samples with ``k`` or fewer cells get NaN.
    gmm_model
        Covariance model of the GMM. ``"full"`` (default): scikit-learn full covariances (mclust
        ``VVV``). Keeps per-pair draws and hard-classification proportions.
    random_state
        Seed of the GMM fits and the Monte Carlo draws. ``None`` uses
        :attr:`scvi.settings.seed`. Each (pair, direction) draw has its own stream derived
        from the seed and the sorted-label rank of the samples, so results do not depend on
        the order of ``samples`` or on pair scheduling.

    Returns
    -------
    ``(n_sample, n_sample)`` divergence matrix with a zero diagonal, and the sample order.
    """
    if density_estimator not in ("gmm", "knn"):
        raise ValueError(f"density_estimator must be 'gmm' or 'knn', not {density_estimator!r}.")
    if dist_metric not in ("KL", "JS"):
        raise ValueError(f"dist_metric must be 'KL' or 'JS', not {dist_metric!r}.")
    if gmm_model != "full":
        raise ValueError(f"gmm_model must be 'full', not {gmm_model!r}.")
    if density_estimator == "knn":
        if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or int(k) < 1:
            raise ValueError(f"k must be an integer >= 1; got {k!r}.")
        k = int(k)
    x = np.asarray(embedding, dtype=np.float64)
    ids = np.asarray(sample_ids)
    if x.ndim != 2 or ids.shape != (x.shape[0],):
        raise ValueError("embedding must be (n_cell, n_dim) and sample_ids (n_cell,).")
    samples = list(samples) if samples is not None else sorted(set(ids.tolist()))
    groups = {s: x[ids == s] for s in samples}
    small = [s for s, g in groups.items() if g.shape[0] < MIN_CELLS]
    if small:
        warnings.warn(
            f"{len(small)} samples have fewer than {MIN_CELLS} cells; their divergences may be unreliable.",
            UserWarning,
            stacklevel=2,
        )
    seed = random_state if random_state is not None else settings.seed

    usable = {s: g.shape[0] > (k if density_estimator == "knn" else 1) for s, g in groups.items()}
    dropped = [s for s, ok in usable.items() if not ok]
    if dropped:
        warnings.warn(
            f"Samples with too few cells for density_estimator={density_estimator!r} get NaN divergences: {dropped}.",
            UserWarning,
            stacklevel=2,
        )

    with _single_blas_thread():
        if density_estimator == "gmm":
            # Rank in the sorted labels, not the position in ``samples``, keys every random stream.
            rank = {s: i for i, s in enumerate(sorted(set(ids.tolist())))}
            models = {
                s: _gmm(groups[s], num_components, None if seed is None else seed + rank[s])
                for s in samples
                if usable[s]
            }
            root = np.random.SeedSequence(seed)
        else:
            # Precompute within-sample k-th distances once per sample — O(S) — and share
            # one Euclidean cdist matrix per (s, t) pair to avoid BLAS thread thrashing and
            # redundant tree fits while preserving exact _knn_kl / _knn_js parity.
            d = x.shape[1]
            use_fast_knn = (dist_metric == "KL" and _knn_kl is _DEFAULT_KNN_KL) or (
                dist_metric == "JS" and _knn_js is _DEFAULT_KNN_JS
            )
            if use_fast_knn and dist_metric == "KL":
                log_rho = {
                    s: np.log(np.maximum(_kth_cdist_self(groups[s], k, self_match=True), 1e-300))
                    for s in samples
                    if usable[s]
                }
            elif use_fast_knn:
                self_dist_js = {s: _kth_cdist_self(groups[s], k, self_match=False) for s in samples if usable[s]}

        n = len(samples)
        out = np.full((n, n), np.nan)
        for i, s in enumerate(samples):
            if not usable[s]:
                continue
            out[i, i] = 0.0
            for j in range(i):
                t = samples[j]
                if not usable[t]:
                    continue
                if density_estimator == "gmm":
                    lo, hi = sorted((rank[s], rank[t]))
                    # Fresh draws from each sample of the pair, one stream per direction.
                    rng_s, rng_t = (
                        np.random.default_rng(
                            np.random.SeedSequence(root.entropy, spawn_key=(lo, hi, int(rank[u] > rank[v])))
                        )
                        for u, v in ((s, t), (t, s))
                    )
                    x_s, x_t = _sample_gmm(models[s], n_draws, rng_s), _sample_gmm(models[t], n_draws, rng_t)
                    s_in_s, s_in_t = models[s].score_samples(x_s), models[t].score_samples(x_s)
                    t_in_t, t_in_s = models[t].score_samples(x_t), models[s].score_samples(x_t)
                if density_estimator == "gmm" and dist_metric == "KL":
                    value = (s_in_s - s_in_t).mean() + (t_in_t - t_in_s).mean()
                elif density_estimator == "gmm":
                    mix_s = np.logaddexp(s_in_s, s_in_t) - np.log(2)
                    mix_t = np.logaddexp(t_in_t, t_in_s) - np.log(2)
                    value = (s_in_s - mix_s).mean() / 2 + (t_in_t - mix_t).mean() / 2
                elif not use_fast_knn and dist_metric == "KL":
                    value = _knn_kl(groups[s], groups[t], k) + _knn_kl(groups[t], groups[s], k)
                elif not use_fast_knn:
                    value = _knn_js(groups[s], groups[t], k)
                elif dist_metric == "KL":
                    n_s, n_t = groups[s].shape[0], groups[t].shape[0]
                    nu_st, nu_ts = _kth_cdist_pair(groups[s], groups[t], k)
                    kl_st = float(d * np.mean(np.log(np.maximum(nu_st, 1e-300)) - log_rho[s]) + np.log(n_t / n_s))
                    kl_ts = float(d * np.mean(np.log(np.maximum(nu_ts, 1e-300)) - log_rho[t]) + np.log(n_s / n_t))
                    value = kl_st + kl_ts
                else:
                    n_s, n_t = groups[s].shape[0], groups[t].shape[0]
                    d_st, d_ts = _kth_cdist_pair(groups[s], groups[t], k)
                    term_s = _knn_js_terms(self_dist_js[s], d_st, n_s, n_t, d)
                    term_t = _knn_js_terms(self_dist_js[t], d_ts, n_t, n_s, d)
                    value = float(term_s.mean() / 2 + term_t.mean() / 2)
                out[i, j] = out[j, i] = value
    negative = out < 0
    if negative.any():
        label = "Jensen-Shannon" if dist_metric == "JS" else "KL"
        warnings.warn(
            f"{int(np.triu(negative).sum())} sample pairs have a negative {label} estimate "
            f"(min {float(out[negative].min()):.3g}); they are set to 0, so that MDS and PERMANOVA, "
            "which square the divergence, do not read them as distant.",
            UserWarning,
            stacklevel=2,
        )
        out[negative] = 0.0
    return out, samples


def classical_mds(distances: npt.ArrayLike, n_components: int = 2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Classical (Torgerson) MDS, as R's ``cmdscale`` used by GloScope's ``plotMDS``.

    Returns the ``(n, n_components)`` coordinates, the eigenvalues of the axes kept, and every
    eigenvalue of the double-centred matrix in descending order. The last one gives the share of
    variance each axis carries: divide by the sum of the positive eigenvalues, not by the sum of
    the kept ones. Axes with non-positive eigenvalues are dropped, with a warning.
    """
    d = np.asarray(distances, dtype=np.float64)
    if d.ndim != 2 or d.shape[0] != d.shape[1]:
        raise ValueError("distances must be a square matrix.")
    if not np.isfinite(d).all():
        raise ValueError("distances contain NaN or inf; drop those samples first.")
    if (d < 0.0).any():
        raise ValueError(
            "distances contain negative entries; clamp negative divergence estimates to 0 before classical_mds()."
        )
    n = d.shape[0]
    centre = np.eye(n) - np.ones((n, n)) / n
    b = -0.5 * centre @ (d**2) @ centre
    eigval, eigvec = np.linalg.eigh((b + b.T) / 2)
    order = np.argsort(eigval)[::-1]
    eigval_all = eigval[order]
    eigval, eigvec = eigval_all[:n_components], eigvec[:, order][:, :n_components]
    keep = eigval > 0
    if not keep.all():
        warnings.warn(
            f"Only {int(keep.sum())} of {n_components} MDS axes have positive eigenvalues; the rest are dropped.",
            UserWarning,
            stacklevel=2,
        )
    return eigvec[:, keep] * np.sqrt(eigval[keep]), eigval[keep], eigval_all
