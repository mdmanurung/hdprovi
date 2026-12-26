"""Counterfactual latent/expression, local sample shift, and DE methods for :class:`~hdprovi.HDProVI`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import torch
import xarray as xr
from scvi import REGISTRY_KEYS
from tqdm import tqdm

from hdprovi._contracts import validate_sample_metadata

from ._cohort import _loader_order
from ._counterfactual import (
    _refuse_untrained_targets,
)
from ._counterfactual import (
    get_counterfactual_expression as _get_counterfactual_expression,
)
from ._counterfactual import (
    get_counterfactual_latent as _get_counterfactual_latent,
)
from ._counterfactual import (
    local_sample_enrichment as _local_sample_enrichment,
)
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


class _CounterfactualMixin:
    """Internal mixin providing counterfactual, local-sample, and differential-expression methods."""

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
        from . import _hdprovi as _hdprovi_mod

        ds = _hdprovi_mod._differential_expression(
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
