"""Cohort-level abundance, divergence, embedding, and group-test methods for :class:`~hdprovi.HDProVI`."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
import xarray as xr
from scvi import settings

from hdprovi._contracts import validate_sample_metadata

from ._cohort import (
    _as_indices,
    classical_mds,
    sample_divergence,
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

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy.typing as npt
    from anndata import AnnData
    from mudata import MuData


class _CohortMixin:
    """Internal mixin providing cohort-level abundance, divergence, and group-testing methods."""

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
            See :func:`~hdprovi.model._cohort.differential_abundance`.
            Default ``1`` is deterministic.
        density_estimator
            ``"posterior"`` (default, unchanged MrVI aggregated posterior), ``"knn"``
            (neighbour-count density ratio in ``u``). ``"knn"`` is an opt-in
            calibration for the noise of per-cell posterior scales; see :func:`~hdprovi.model._cohort.differential_abundance` for how each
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
        from . import _hdprovi as _hdprovi_mod

        result = _hdprovi_mod._differential_abundance(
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
        method: Literal["qlf_nb", "knn_permutation"] = "qlf_nb",
        covariates: str | Sequence[str] | None = None,
        normalization: Literal["tmm", "libsize"] = "tmm",
        k: int = 50,
        sample_subset: list[str] | None = None,
        batch_size: int = 128,
        min_samples_per_group: int | None = None,
        n_permutations: int = 9999,
        donor_key: str | None = None,
        strata_key: str | None = None,
        random_state: int | None = 0,
    ) -> pd.DataFrame:
        """Donor-level test of differential abundance per discrete cell group.

        By default (``method="qlf_nb"``), fits a contrast-blind Quasi-Likelihood Negative Binomial
        GLM across biological donors with Robinson-Oshlack pooled TMM effective library sizes,
        Smyth Empirical-Bayes dispersion moderation with Phipson upper-tail outlier protection,
        Kish Satterthwaite effective degrees of freedom, and exact zero-pseudocount deviance LRT
        F-tests (with ``edgeR::predFC``-style shrunken display ``log2fc`` under complete separation).
        Supports unblocked, multi-covariate (``covariates``), continuous (numeric ``group_key``),
        between-donor, and within-donor paired longitudinal designs, remaining calibrated under
        strong (10x) cell-count imbalance and compositional closure.

        Legacy ``method="knn_permutation"`` retains donor-level kNN density-ratio permutations in
        ``u`` (exact when at most 10,000 splits, else ``n_permutations`` random splits), emitting
        a warning if group cell counts are imbalanced by more than 1.5x.

        Parameters
        ----------
        group_key
            Sample-level ``adata.obs`` column to test: a binary factor (or, with ``method="qlf_nb"``,
            a numeric continuous covariate such as age).
        cell_type_key
            Cell-level ``adata.obs`` column defining the discrete cell groups tested.
        adata
            AnnData or MuData object. Defaults to the object used to initialise the model.
        method
            ``"qlf_nb"`` (default, calibrated Quasi-Likelihood NB GLM) or ``"knn_permutation"``
            (legacy kNN log-enrichment permutation test in ``u``).
        covariates
            Optional sample-level ``adata.obs`` column name or list of column names to adjust for
            (e.g. ``["sex", "batch"]``). Supported with ``method="qlf_nb"``.
        normalization
            Effective library-size normalization for ``method="qlf_nb"``: ``"tmm"`` (default,
            Robinson-Oshlack pooled-reference TMM robust to compositional closure) or ``"libsize"``
            (raw donor cell counts).
        k
            Neighbours per cell when ``method="knn_permutation"`` (ignored by ``"qlf_nb"``).
        sample_subset
            Restrict to these samples: only their cells enter the test and ``n_cells``.
        batch_size
            Dataloader batch size when ``method="knn_permutation"``.
        min_samples_per_group
            Smallest number of donors/samples allowed per level (defaults to ``4`` for ``"qlf_nb"``
            and ``8`` for ``"knn_permutation"``).
        n_permutations
            Random splits when ``method="knn_permutation"`` exceeds 10,000 exact splits.
        donor_key
            Column in ``adata.obs`` of the donor behind each sample; ``None`` uses the
            ``donor_key`` given to ``setup_anndata``. Collapses technical replicates for
            between-donor designs and fits paired within-donor contrasts when donors span both
            levels of ``group_key``. Mixed designs raise an error.
        strata_key
            Optional sample-level stratification column (added as a covariate in ``"qlf_nb"``, or
            used to restrict label permutations in ``"knn_permutation"``).
        random_state
            Seed for ``method="knn_permutation"`` random splits (default 0). ``None`` uses
            :attr:`scvi.settings.seed`.

        Returns
        -------
        :class:`~pandas.DataFrame` indexed by cell group. With ``method="qlf_nb"``, returns
        ``log2fc``, ``statistic``, ``F_stat``, ``n_cells``, ``pvalue``, ``padj``,
        ``is_complete_separation``, and design metadata. With ``method="knn_permutation"``,
        returns ``statistic``, ``n_cells``, ``pvalue``, ``padj``, and permutation metadata.
        """
        self._check_if_trained(warn=False)
        donor_key = self._resolve_donor_key(donor_key)
        adata = self._validate_anndata(adata)
        obs_df = self._get_obs_df(adata)
        if cell_type_key not in obs_df:
            raise KeyError(f"cell_type_key column {cell_type_key!r} is not in adata.obs.")
        cov_list = (
            []
            if covariates is None
            else ([covariates] if isinstance(covariates, str) else [str(c) for c in covariates])
        )
        cov_keys = list(dict.fromkeys([group_key, *cov_list, *([strata_key] if strata_key is not None else [])]))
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
            method=method,
            covariates=cov_list,
            normalization=normalization,
            k=k,
            batch_size=batch_size,
            min_samples_per_group=min_samples_per_group,
            max_exact=10000,
            n_permutations=n_permutations,
            donor_key=donor_key,
            strata_key=strata_key,
            random_state=random_state,
        )
        if method == "knn_permutation":
            result.attrs["density_estimator"] = "knn"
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

    def get_sample_divergence(
        self,
        adata: AnnData | MuData | None = None,
        indices: npt.ArrayLike | None = None,
        dist_metric: Literal["KL", "JS"] = "KL",
        k: int = 50,
        random_state: int | None = 0,
        batch_size: int | None = None,
        min_cells: int | None = None,
        max_cells_per_sample: int | None = None,
        latent: Literal["z", "u"] = "z",
    ) -> xr.DataArray:
        """GloScope kNN divergence between the cell distributions of every pair of samples.

        Each sample is the distribution of its cells' posterior-mean ``z`` (the
        sample-aware latent of :meth:`get_latent_representation`), so the divergence
        reflects both cell-state composition and within-state sample shifts. This ports
        GloScope's k-nearest-neighbour estimator (Wang et al., Genome Biol 2024,
        doi:10.1186/s13059-024-03398-1; verified against R GloScope 1.4.0 and 2.0.1 to
        1e-13).

        Parameters
        ----------
        adata
            AnnData object. Defaults to the object used to initialise the model.
        indices
            Indices of observations to use.
        dist_metric
            ``"KL"`` (GloScope default): ``KL(p||q) + KL(q||p)``. ``"JS"``:
            Jensen-Shannon divergence.
        k
            Neighbour rank for the kNN density estimator (GloScope default ``50``).
            Samples with ``k`` or fewer cells get NaN.
        random_state
            Seed for ``max_cells_per_sample`` subsampling. ``None`` uses
            :attr:`scvi.settings.seed`.
        batch_size
            Minibatch size for encoding.
        min_cells
            Leave out samples with fewer cells than this, with a warning that names them. ``None``
            (default) keeps every sample; ``MIN_CELLS`` (500) is the size below which GloScope
            warns. A sample needs more than ``k`` cells whatever this is set to; a smaller one gets NaN.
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
            density_estimator="knn",
            dist_metric=dist_metric,
            k=k,
            random_state=random_state,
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
                "density_estimator": "knn",
                "dist_metric": dist_metric,
                "latent": latent,
                "k": int(k),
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
        random_state: int | None = None,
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
        random_state
            Seed for ``n_bootstrap`` Procrustes resampling (and forwarded to
            :meth:`get_sample_divergence` when ``divergence`` is ``None``). ``None`` uses
            :attr:`scvi.settings.seed` when set, otherwise ``0``.
        **kwargs
            Passed to :meth:`get_sample_divergence` when ``divergence`` is ``None``.

        Returns
        -------
        :class:`~pandas.DataFrame` indexed by sample, one column per MDS axis
        (``MDS1``, ``MDS2``, ...) and, when the divergence carries it, ``n_cells``. Samples with
        non-finite divergences are left out, with a warning. In ``.attrs``: ``eigenvalues``
        (kept axes), ``eigenvalues_all``, ``variance_share`` (each kept axis over the sum of the
        positive eigenvalues, so it is the share of the whole configuration, not of the kept axes),
        ``negative_share`` (negative eigenvalues over the positive sum; the divergence is not a
        metric, so it can be above zero) and ``dropped``. With ``n_bootstrap``, also
        ``attrs["procrustes_stability"]`` and a ``displacement_sd`` column. ``displacement_sd``
        is in the unit-Frobenius-norm scale of :func:`scipy.spatial.procrustes`, not in the
        units of the ``MDS`` columns; compare it between samples of one embedding only.
        A ``ValueError`` is raised when fewer than 2 usable samples remain.
        """
        if divergence is None:
            div_kw = {**kwargs, "random_state": random_state} if random_state is not None else kwargs
            divergence = self.get_sample_divergence(**div_kw)
        elif kwargs:
            raise ValueError("Pass either divergence or get_sample_divergence arguments, not both.")
        # Drop samples with non-finite diagonals or non-finite off-diagonal divergences, by name.
        vals = np.asarray(divergence.values, dtype=np.float64)
        n_orig = vals.shape[0]
        names = divergence["sample_x"].values
        keep = np.ones(n_orig, dtype=bool)
        if n_orig > 0:
            off_diag = ~np.eye(n_orig, dtype=bool)
            diag_bad = ~np.isfinite(np.diag(vals))
            if n_orig > 1:
                no_finite_off = np.array(
                    [not np.isfinite(vals[i, off_diag[i]]).any() for i in range(n_orig)],
                    dtype=bool,
                )
            else:
                no_finite_off = np.zeros(n_orig, dtype=bool)
            keep &= ~(diag_bad | no_finite_off)
            while int(keep.sum()) >= 2:
                idx_k = np.flatnonzero(keep)
                bad_mat = ~np.isfinite(vals[np.ix_(idx_k, idx_k)])
                if not bad_mat.any():
                    break
                drop_pos = int(idx_k[int(np.argmax(bad_mat.sum(axis=1)))])
                keep[drop_pos] = False
        unusable = ~keep
        dropped = list(divergence.attrs.get("dropped", [])) + names[unusable].tolist()
        if unusable.any():
            warnings.warn(
                f"Samples with a NaN divergence are left out of the embedding: {names[unusable].tolist()}.",
                UserWarning,
                stacklevel=2,
            )
            divergence = divergence.isel(sample_x=keep, sample_y=keep)
        if divergence.sizes["sample_x"] < 2:
            raise ValueError(
                f"No sample is left for the embedding (usable samples: {divergence.sizes['sample_x']}; "
                f"at least 2 required; left out: {dropped}). Lower min_cells, "
                "or lower k for density_estimator='knn', so that at least 2 samples keep enough cells."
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
        frame.attrs["variance_share"] = eigval / positive if positive > 0 else np.full_like(eigval, np.nan)
        frame.attrs["negative_share"] = (
            float(-eigval_all[eigval_all < 0].sum() / positive) if positive > 0 else float("nan")
        )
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
                "num_components": tuple(
                    divergence.attrs.get("num_components", kwargs.get("num_components", (5, 10, 15, 20)))
                ),
                "gmm_model": divergence.attrs.get("gmm_model", kwargs.get("gmm_model", "full")),
            }
            boot_seed = random_state if random_state is not None else settings.seed
            if boot_seed is None:
                boot_seed = 0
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
                random_state=int(boot_seed),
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
        n_permutations: int = 9999,
        pairwise: bool = True,
        random_state: int | None = 0,
        **divergence_kwargs,
    ) -> dict[str, Any]:
        """Donor-aware PERMANOVA + PERMDISP + confounder audit on sample divergences.

        Uses exact permutation enumeration when the total number of splits is at most
        10,000, else ``n_permutations`` random draws. Uses the heteroscedastic ``Wd_star``
        statistic unconditionally whenever group sizes are unbalanced and classical
        pseudo-F when group sizes are balanced, while reporting PERMDISP as a dispersion
        diagnostic warning.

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
        n_permutations
            Random permutations drawn when exact enumeration exceeds 10,000.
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
        k: int = 20,
        random_state: int = 0,
        batch_size: int | None = None,
    ) -> xr.Dataset:
        """Joint ``(z, c)`` chain-rule kNN KL upper bound decomposed into composition vs within-type state shift.

        Computes the symmetric joint KL ``KL(p_s(z, c) || p_t(z, c)) + KL(p_t(z, c) || p_s(z, c))``,
        which upper-bounds the marginal sample KL in ``z`` (and equals it only when cell types have
        disjoint support in ``z``). See :func:`hdprovi.decompose_sample_divergence` for the outputs.
        Each cell type requires at least ``k + 1`` cells in both samples to enter ``cell_state``.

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
        k
            Number of nearest neighbours (requires at least ``k + 1`` cells per cell type and sample).
        random_state
            Seed for deterministic size-matching subsamples when cell-type counts differ between samples.
        batch_size
            Cells per minibatch. It changes speed and memory only.
        """
        self._check_if_trained(warn=False)
        if latent not in ("z", "u"):
            raise ValueError(f"latent must be 'z' or 'u'; got {latent!r}.")
        target = self._validate_anndata(adata)
        obs_all = self._get_obs_df(target)
        if cell_type_key not in obs_all.columns:
            raise KeyError(f"cell_type_key={cell_type_key!r} is absent from obs.")
        resolved_idx = None if indices is None else _as_indices(target, indices)
        obs_sub = obs_all if resolved_idx is None else obs_all.iloc[resolved_idx]
        if obs_sub[self.sample_key].isna().any():
            raise ValueError(f"sample_key={self.sample_key!r} contains missing values.")
        if obs_sub[cell_type_key].isna().any():
            raise ValueError(f"cell_type_key={cell_type_key!r} contains missing values.")
        emb = self.get_latent_representation(
            target, indices=resolved_idx, give_mean=True, give_z=(latent == "z"), batch_size=batch_size
        )
        sids = obs_sub[self.sample_key].astype(str).to_numpy()
        cts = obs_sub[cell_type_key].astype(str).to_numpy()
        present = [str(s) for s in self.sample_order if str(s) in set(sids.tolist())]
        return _decompose_sample_divergence(
            emb,
            sids,
            cts,
            samples=present,
            k=k,
            random_state=random_state,
        )

    def audit_sample_effects(
        self,
        adata: AnnData | MuData | None = None,
        *,
        indices: npt.ArrayLike | None = None,
        latent: Literal["z", "u"] = "z",
        k: int = 20,
        n_splits: int = 5,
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
        resolved_idx = None if indices is None else _as_indices(target, indices)
        obs_sub = obs_all if resolved_idx is None else obs_all.iloc[resolved_idx]
        if obs_sub[self.sample_key].isna().any():
            raise ValueError(f"sample_key={self.sample_key!r} contains missing values.")
        emb = self.get_latent_representation(
            target, indices=resolved_idx, give_mean=True, give_z=(latent == "z"), batch_size=batch_size
        )
        sids = obs_sub[self.sample_key].astype(str).to_numpy()
        present = [str(s) for s in self.sample_order if str(s) in set(sids.tolist())]
        return _audit_sample_effects(
            emb,
            sids,
            samples=present,
            k=k,
            n_splits=n_splits,
            dist_metric=dist_metric,
            random_state=random_state,
        )
