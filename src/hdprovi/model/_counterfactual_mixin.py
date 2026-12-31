"""Counterfactual latent/expression, local sample shift, perturbation, and DE methods for :class:`~hdprovi.HDProVI`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import torch
import xarray as xr
from scvi import REGISTRY_KEYS
from tqdm import tqdm

from hdprovi.module._components import _eval_mode

from ._cohort import _loader_order
from ._drvi_interpretability import (
    get_latent_dimension_stats as _get_latent_dimension_stats,
)
from ._drvi_interpretability import (
    get_split_effects as _get_split_effects,
)
from ._drvi_interpretability import (
    test_split_effects as _test_split_effects,
)
from ._perturb_counterfactual import (
    ot_counterfactual_pairing as _ot_counterfactual_pairing,
)
from ._perturb_counterfactual import (
    predict_covariate_counterfactual as _predict_covariate_counterfactual,
)
from ._v2_counterfactual import (
    _refuse_untrained_targets,
    _resolve_cell_indices,
    _resolve_target_indices,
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

    from ._whole_transcriptome import WholeTranscriptomeDecoder


class _CounterfactualMixin:
    """Internal mixin providing counterfactual, perturbation, local-sample, and DE methods."""

    def sample_counterfactual_expression(
        self,
        adata: AnnData | MuData | None = None,
        *,
        indices: npt.ArrayLike | None = None,
        target_samples: Sequence[Any] | None = None,
        n_draws: int = 10,
        library_size: float = 1e4,
        transform_batch: int | str | None = None,
        admissibility: xr.DataArray | None = None,
        wt_decoder: WholeTranscriptomeDecoder | None = None,
        batch_size: int = 256,
        max_gb: float | None = 2.0,
        random_state: int = 0,
        impute_unmeasured: bool = False,
    ) -> xr.Dataset:
        """Draw MC ambient-clean counterfactual RNA and native protein predictions.

        Supports ``ambient_isotype``, ``ambient``, and ``totalvi`` noise models, masking
        unmeasured sample-protein entries to ``NaN`` unless ``impute_unmeasured=True`` and
        masking out-of-support cell-sample pairs to ``NaN`` when ``admissibility`` is given.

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
            Batch to decode in: ``None`` (default) averages across all registered batches for RNA
            and per-protein measured/stained batches for protein (geometric mean); an integer is a
            batch code, a string a batch name.
        admissibility
            Optional boolean ``(cell_name, sample)`` support mask from
            :meth:`get_outlier_cell_sample_pairs`. Out-of-support ``(cell, target_sample)``
            entries are set to ``NaN`` and recorded in ``in_support``.
        wt_decoder
            Optional fitted :class:`~hdprovi.WholeTranscriptomeDecoder` to decode counterfactual
            RNA across all expressed genes instead of only the model's HVGs.
        batch_size
            Cells per minibatch. It changes speed and memory only.
        max_gb
            Raise before computing when the output would exceed this many GiB. ``None`` disables the check.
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
            admissibility=admissibility,
            wt_decoder=wt_decoder,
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
        donor_key: str | None = None,
        marker_pairs: Mapping[str, str] | Sequence[tuple[str, str]] | None = None,
        indices: npt.ArrayLike | None = None,
        admissibility: xr.DataArray | None = None,
        batch_size: int = 256,
        transform_batch: int | str | None = None,
        wt_decoder: WholeTranscriptomeDecoder | None = None,
        discordance_lfc_threshold: float = 0.5,
        impute_unmeasured: bool = False,
    ) -> dict[str, Any]:
        """Decompose group1-vs-group2 counterfactual shifts into RNA vs native protein.

        Automatically averages per-donor paired ``log2`` fold changes when ``donor_key`` pairs
        donors across ``group1`` and ``group2``, and flags both protein-dominant and opposite-sign
        shifts as post-transcriptional in ``pair_table``.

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
        donor_key
            Optional donor column in ``adata.obs`` used to average multi-capture technical
            replicates to biological-donor level and detect paired designs. Defaults to any
            ``donor_key`` registered in ``setup_anndata``.
        marker_pairs
            Pairs of protein and gene name to compare.
        indices
            Positions of the cells to use. Defaults to all cells.
        admissibility
            Optional boolean ``(cell_name, sample)`` support mask from
            :meth:`get_outlier_cell_sample_pairs`. Each target sample averages only over cells
            with support in that sample.
        batch_size
            Cells per minibatch. It changes speed and memory only.
        transform_batch
            Batch to decode in: ``None`` (default) averages across all registered batches for RNA
            and per-protein measured/stained batches for protein (geometric mean); an integer is a
            batch code, a string a batch name.
        wt_decoder
            Optional fitted :class:`~hdprovi.WholeTranscriptomeDecoder` to attribute RNA shifts
            across all expressed genes instead of only the model's HVGs.
        discordance_lfc_threshold
            Smallest protein change, and smallest gap to the RNA change, for a post-transcriptional call
            (``log2``; accepts both attenuated and opposite-sign RNA changes).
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
            donor_key=donor_key,
            marker_pairs=marker_pairs,
            indices=indices,
            admissibility=admissibility,
            batch_size=batch_size,
            library_size=1e4,
            transform_batch=transform_batch,
            wt_decoder=wt_decoder,
            pseudocount=None,
            protein_pseudocount=0.5,
            discordance_lfc_threshold=discordance_lfc_threshold,
            impute_unmeasured=impute_unmeasured,
        )

    def get_sample_covariate_effects(
        self,
        adata: AnnData | MuData | None = None,
        *,
        sample_cov_keys: str | Sequence[str],
        sample_subset: Sequence[Any] | None = None,
        donor_key: str | None = None,
        indices: npt.ArrayLike | None = None,
        admissibility: xr.DataArray | None = None,
        include_features: bool = False,
        cell_type_key: str | None = None,
        batch_size: int = 256,
        transform_batch: int | str | None = None,
        wt_decoder: WholeTranscriptomeDecoder | None = None,
        pseudocount: float | Literal["auto"] | None = None,
        normalize_size_factors: bool | Literal["auto"] = "auto",
        delta: float = 0.0,
        fdr_target: float = 0.05,
        impute_unmeasured: bool = False,
    ) -> xr.Dataset:
        """Closed-form ridge OLS (unpenalized intercept) of sample covariates onto ``eps`` and features.

        When ``include_features=True``, also computes donor-level OLS Empirical-Bayes moderated t /
        ``limma::treat`` statistics (``rna_eb_t_stat``, ``rna_eb_pvalue``, ``rna_eb_fdr``,
        ``protein_native_eb_t_stat``, ``protein_native_eb_pvalue``, ``protein_native_eb_fdr``)
        for every covariate term in its original units.

        Parameters
        ----------
        adata
            AnnData or MuData to use. Defaults to the object the model was set up with.
        sample_cov_keys
            One or more sample-level columns of ``adata.obs``.
        sample_subset
            Names of the samples to fit. Defaults to all.
        donor_key
            Optional donor column in ``adata.obs`` used to collapse technical replicate captures
            sharing the same donor and covariate profile. Defaults to any ``donor_key``
            registered in ``setup_anndata``.
        indices
            Positions of the cells to use. Defaults to all cells.
        admissibility
            Optional boolean ``(cell_name, sample)`` support mask from
            :meth:`get_outlier_cell_sample_pairs`. Each cell/group fits the covariate design
            only over supported samples.
        include_features
            Also fit gene and protein expression (ridge slopes + EB moderated t / ``limma::treat``).
        cell_type_key
            Column of ``adata.obs`` to average the gene and protein effects by.
        batch_size
            Cells per minibatch. It changes speed and memory only.
        transform_batch
            Batch to decode in: ``None`` (default) averages across all registered batches
            (geometric mean); an integer is a batch code, a string a batch name.
        wt_decoder
            Optional fitted :class:`~hdprovi.WholeTranscriptomeDecoder` to estimate RNA
            covariate slopes across all expressed genes when ``include_features=True``.
        pseudocount
            RNA log2 pseudocount when ``include_features=True``: ``None`` (default) uses ``0.5``
            at library size 10,000; ``"auto"`` uses the unweighted donor-pooled 90th-percentile
            near-zero decoded rate; or pass a positive float.
        normalize_size_factors
            Apply DESeq2 median-of-ratios normalization to counterfactual RNA donor means before
            log2 regression: ``"auto"`` (default) enables it when ``delta > 0`` and disables it
            at ``delta == 0``; pass ``True`` or ``False`` to force.
        delta
            Smallest absolute log2 slope tested under the composite null ``H0: |beta| <= delta``
            for the Empirical-Bayes ``limma::treat`` p-values when ``include_features=True``
            (default ``0.0`` for exact Smyth moderated t-test).
        fdr_target
            Target Benjamini-Hochberg FDR stored in output metadata.
        impute_unmeasured
            Return the model's prediction for proteins a sample did not measure. By default they are ``NaN``.
        """
        return _get_sample_covariate_effects(
            self,
            adata=adata,
            sample_cov_keys=sample_cov_keys,
            sample_subset=sample_subset,
            donor_key=donor_key,
            indices=indices,
            admissibility=admissibility,
            ridge_alpha=1e-2,
            include_features=include_features,
            cell_type_key=cell_type_key,
            batch_size=batch_size,
            library_size=1e4,
            transform_batch=transform_batch,
            wt_decoder=wt_decoder,
            pseudocount=pseudocount,
            protein_pseudocount=0.5,
            normalize_size_factors=normalize_size_factors,
            delta=delta,
            fdr_target=fdr_target,
            impute_unmeasured=impute_unmeasured,
        )

    def differential_expression(
        self,
        adata: AnnData | MuData | None = None,
        *,
        group1: str | Sequence[Any] | None = None,
        group2: str | Sequence[Any] | None = None,
        group_key: str | None = None,
        covariate_key: str | None = None,
        covariates: str | Sequence[str] | None = None,
        sample_subset: Sequence[Any] | None = None,
        cell_type_key: str | None = None,
        cell_type: str | Sequence[str] | None = None,
        donor_key: str | None = None,
        indices: npt.ArrayLike | None = None,
        admissibility: xr.DataArray | None = None,
        n_bootstrap: int = 500,
        delta: float = 0.5,
        fdr_target: float = 0.05,
        switched_off_proteins: Sequence[str] | None = None,
        batch_size: int = 256,
        transform_batch: int | str | None = None,
        wt_decoder: WholeTranscriptomeDecoder | None = None,
        pseudocount: float | Literal["auto"] | None = None,
        normalize_size_factors: bool | Literal["auto"] = "auto",
        protein_mode: Literal["counterfactual", "native_posterior"] = "counterfactual",
        min_group_mean: float = 0.0,
        min_protein_mean: float = 1.0,
        min_protein_fg_prob: float = 0.05,
        random_state: int = 0,
        impute_unmeasured: bool = False,
        n_permutations: int = 0,
    ) -> dict[str, pd.DataFrame]:
        """Donor-level counterfactual DE for RNA and ambient-clean native protein.

        Requires explicit donor groups ``group1`` and ``group2`` (>= 2 donors per group) or
        a sample-level ``covariate_key`` (continuous or binary). Calling without donor groups
        or a covariate refuses ungrouped cell-level DE; for formal frequentist count-based DE
        on raw counts, use :meth:`export_pseudobulk` with donor-pseudobulk PyDESeq2, edgeR,
        or dreamlet.

        Every table includes McCarthy & Smyth (2009) ``limma::treat`` composite-null
        Empirical-Bayes moderated t-test columns (``eb_lfc``, ``eb_t_stat``, ``eb_pvalue``,
        ``eb_fdr``, ``is_de_eb``; exact Smyth 2004 moderated t-test when ``delta == 0``)
        computed across biological donors (with automatic paired within-donor testing when
        ``donor_key`` pairs donors across ``group1`` and ``group2``, and optional donor-level
        OLS adjustment for ``covariates``), alongside raw pseudobulk diagnostic columns
        (``raw_mean_g1``, ``raw_mean_g2``, ``raw_lfc``, ``pct_nonzero_g1``, ``pct_nonzero_g2``,
        ``n_donors_nonzero``) and directional Dirichlet donor-bootstrap summaries in 2-group
        mode. ``n_permutations > 0`` adds fast vectorized donor-label or Freedman-Lane
        residual permutation p-values and Benjamini-Hochberg FDR (``permutation_pvalue``,
        ``permutation_fdr``, ``is_de_permutation``).

        Parameters
        ----------
        adata
            AnnData or MuData to use. Defaults to the object the model was set up with.
        group1
            First donor group: a level of ``group_key``, or a list of sample names. Fold changes are ``group1``
            over ``group2``. Mutually exclusive with ``covariate_key``.
        group2
            Second donor group, given in the same way as ``group1``.
        group_key
            Column of ``adata.obs`` that holds the group of each sample. Not needed with lists of sample names.
        covariate_key
            Optional sample-level column of ``adata.obs`` (continuous numeric or binary) to test
            across donors via donor OLS Empirical-Bayes ``limma::treat`` without specifying
            ``group1``/``group2``.
        covariates
            Optional sample-level column name or list of column names in ``adata.obs`` to adjust
            for in the donor-level OLS Empirical-Bayes model (e.g. ``["sex", "batch"]``).
        sample_subset
            Optional list of registered sample names to restrict the analysis to when using
            ``covariate_key``.
        cell_type_key
            Column of ``adata.obs`` with cell types. It needs ``cell_type``.
        cell_type
            Cell type or types to test in.
        donor_key
            Optional donor column in ``adata.obs`` used to collapse multi-capture replicates to
            biological-donor level and detect paired within-donor designs. Defaults to any
            ``donor_key`` registered in ``setup_anndata``.
        indices
            Positions of the cells to use. Defaults to all cells.
        admissibility
            Optional boolean ``(cell_name, sample)`` support mask from
            :meth:`get_outlier_cell_sample_pairs`. Intersects support across active contrasted
            donors so both groups average over the same common-support cells.
        n_bootstrap
            Donor bootstrap replicates in 2-group mode, at least 10.
        delta
            Smallest absolute ``log2`` fold change (or per-unit slope for continuous ``covariate_key``)
            tested under the composite null ``H0: |LFC| <= delta``.
        fdr_target
            Cut-off for ``is_de_eb``, ``is_de_fdr``, and ``is_de_permutation``.
        switched_off_proteins
            Proteins excluded as switched off. ``None`` (default) auto-detects them via
            :func:`~hdprovi.diagnostics.check_protein_collapse`; pass ``()`` or ``[]`` to keep all proteins.
        batch_size
            Cells per minibatch. It changes speed and memory only.
        transform_batch
            Batch to decode in: ``None`` (default) averages across all registered batches for RNA
            and per-protein measured/stained batches for protein (geometric mean); an integer is a
            batch code, a string a batch name.
        wt_decoder
            Optional fitted :class:`~hdprovi.WholeTranscriptomeDecoder` to test counterfactual
            RNA across all expressed genes instead of only the model's HVGs.
        pseudocount
            RNA log2 pseudocount: ``None`` (default) uses ``0.5`` at library size 10,000;
            ``"auto"`` computes the group-blind unweighted donor-pooled 90th-percentile near-zero
            decoded rate (adapting between HVGs and 20k whole-transcriptome decoding); or pass a
            positive float. Protein pseudocount remains fixed at ``0.5``.
        normalize_size_factors
            Apply group-blind DESeq2 median-of-ratios size-factor normalization across donor
            counterfactual RNA means before log2 testing to remove softmax compositional drift:
            ``"auto"`` (default) enables it when ``delta > 0`` and disables it when ``delta == 0``;
            pass ``True`` or ``False`` to force.
        protein_mode
            ``"counterfactual"`` (default, ambient- and batch-immune counterfactual native protein
            decoding) or ``"native_posterior"`` (opt-in efficiency-harmonized observed-cell
            ``native_posterior`` aggregated per donor, which recovers ``u``-absorbed sub-state
            shifts; pair with ``delta >= 0.5`` or ``mean_log_ambient_burden`` under severe
            group-confounded soup).
        min_group_mean
            Group-blind independent RNA filter: exclude genes whose pooled mean across contrasted
            donors (at library size 10,000) is below this threshold from the EB prior and FDR.
        min_protein_mean
            Group-blind independent protein filter (default ``1.0``): exclude biological proteins
            whose pooled donor mean is below this threshold from the Smyth EB prior and FDR,
            preventing prior variance collapse on small panels. Pass ``0.0`` to disable.
        min_protein_fg_prob
            Group-blind independent protein foreground filter (default ``0.05``): exclude biological
            proteins whose pooled donor foreground probability is below this threshold from the
            Smyth EB prior and FDR. Pass ``0.0`` to disable.
        random_state
            Seed of the bootstrap, collapse check, native posterior draws, and permutations.
        impute_unmeasured
            Return the model's prediction for proteins a sample did not measure. By default they are ``NaN``.
        n_permutations
            Fast vectorized donor-label permutations (or Freedman-Lane donor-residual permutations
            when ``covariates`` or ``covariate_key`` is set), testing the composite null when
            ``delta > 0``. ``0`` skips them.
        """
        if covariate_key is None and (group1 is None or group2 is None):
            raise RuntimeError(
                "HDProVI.differential_expression() requires explicit donor groups (group1 and group2) "
                "or a sample-level covariate_key for donor-level counterfactual DE; ungrouped cell-level DE "
                "is disabled. For frequentist count-based DE, use export_pseudobulk() with donor-pseudobulk "
                "PyDESeq2, edgeR, or dreamlet."
            )
        return _donor_bootstrapped_de(
            self,
            adata=adata,
            group1=group1,
            group2=group2,
            group_key=group_key,
            covariate_key=covariate_key,
            covariates=covariates,
            sample_subset=sample_subset,
            cell_type_key=cell_type_key,
            cell_type=cell_type,
            donor_key=donor_key,
            indices=indices,
            admissibility=admissibility,
            n_bootstrap=n_bootstrap,
            delta=delta,
            fdr_target=fdr_target,
            exclude_switched_off=True,
            switched_off_proteins=switched_off_proteins,
            batch_size=batch_size,
            library_size=1e4,
            transform_batch=transform_batch,
            wt_decoder=wt_decoder,
            pseudocount=pseudocount,
            protein_pseudocount=0.5,
            normalize_size_factors=normalize_size_factors,
            protein_mode=protein_mode,
            min_group_mean=min_group_mean,
            min_protein_mean=min_protein_mean,
            min_protein_fg_prob=min_protein_fg_prob,
            random_state=random_state,
            impute_unmeasured=impute_unmeasured,
            n_permutations=n_permutations,
        )

    def predict_covariate_counterfactual(
        self,
        adata: AnnData | MuData | None = None,
        *,
        sample_cov_keys: str | Sequence[str],
        target_covariates: Mapping[str, Any] | Sequence[Mapping[str, Any]] | pd.DataFrame,
        reference_mode: Literal["basal", "observed"] = "basal",
        sample_subset: Sequence[Any] | None = None,
        donor_key: str | None = None,
        indices: npt.ArrayLike | None = None,
        admissibility: xr.DataArray | None = None,
        library_size: float = 1e4,
        transform_batch: int | str | None = None,
        wt_decoder: WholeTranscriptomeDecoder | None = None,
        batch_size: int = 256,
        max_gb: float | None = 2.0,
        impute_unmeasured: bool = False,
    ) -> xr.Dataset:
        """Synthesize counterfactual expression for novel or combinatorial covariate profiles.

        Uses local ``u``-conditioned ridge covariate slopes to predict counterfactual latent
        states, RNA rates, and ambient-clean native protein for arbitrary covariate profiles,
        with explicit ridge-leverage and range-based interpolation vs. extrapolation diagnostics
        (``leverage``, ``is_extrapolation``, ``is_unseen_combination``). Also warns when
        observed numeric covariates extrapolate outside training bounds in
        ``reference_mode="observed"`` or when ``admissibility`` restricts per-cell support.

        Parameters
        ----------
        adata
            AnnData or MuData to use (may be a query object mapped via :meth:`load_query_data`
            together with reference donor covariates or an explicit ``sample_subset``).
            Defaults to the object the model was set up with.
        sample_cov_keys
            One or more sample-level covariate columns of ``adata.obs`` (categorical or numeric).
        target_covariates
            Target covariate profile(s) to synthesize: a mapping for one profile, a sequence of
            mappings, or a :class:`~pandas.DataFrame` with one row per profile.
        reference_mode
            ``"basal"`` (default) synthesizes from the shared base state ``z_base(u)``;
            ``"observed"`` adds the covariate delta ``(x* - x_obs)^T B(u)`` onto each cell's
            observed ``z_obs`` (context transfer onto observed or query donors).
        sample_subset
            Registered training samples used to fit the covariate slopes. Defaults to all.
        donor_key
            Optional donor column in ``adata.obs`` used to collapse technical replicates sharing
            the same donor and covariate profile. Defaults to any registered ``donor_key``.
        indices
            Positions of the cells to predict for. Defaults to all cells.
        admissibility
            Optional boolean ``(cell_name, sample)`` support mask from
            :meth:`get_outlier_cell_sample_pairs`.
        library_size
            RNA total that decoded expression is scaled to.
        transform_batch
            Batch to decode in: ``None`` (default) averages across all registered batches for RNA
            and per-protein measured/stained batches for protein (geometric mean); an integer is a
            batch code, a string a batch name.
        wt_decoder
            Optional fitted :class:`~hdprovi.WholeTranscriptomeDecoder` to decode counterfactual
            RNA across all expressed genes instead of only the model's HVGs.
        batch_size
            Cells per minibatch. It changes speed and memory only.
        max_gb
            Raise before computing when the output would exceed this many GiB. ``None`` disables the check.
        impute_unmeasured
            Keep model predictions for proteins unmeasured across training donors. By default they are ``NaN``.

        Returns
        -------
        :class:`~xarray.Dataset`
            Counterfactual ``z_cf``, ``rna_rate``, ``protein_native``,
            ``protein_foreground_probability``, and per-profile ``leverage``,
            ``is_extrapolation``, and ``is_unseen_combination``.
        """
        return _predict_covariate_counterfactual(
            self,
            adata=adata,
            sample_cov_keys=sample_cov_keys,
            target_covariates=target_covariates,
            reference_mode=reference_mode,
            sample_subset=sample_subset,
            donor_key=donor_key,
            indices=indices,
            admissibility=admissibility,
            ridge_alpha=1e-2,
            library_size=library_size,
            transform_batch=transform_batch,
            wt_decoder=wt_decoder,
            batch_size=batch_size,
            max_gb=max_gb,
            impute_unmeasured=impute_unmeasured,
        )

    def ot_counterfactual_pairing(
        self,
        adata: AnnData | MuData | None = None,
        *,
        group1: str | Sequence[Any],
        group2: str | Sequence[Any],
        group_key: str | None = None,
        indices: npt.ArrayLike | None = None,
        reg: float = 0.05,
        reg_m: float = 0.2,
        max_cells_per_group: int = 2000,
        library_size: float = 1e4,
        transform_batch: int | str | None = None,
        batch_size: int = 256,
        random_state: int = 0,
    ) -> dict[str, Any]:
        """Pair perturbed and control cells via unbalanced Sinkhorn OT in the shared ``u`` space.

        Computes a log-stabilized entropic unbalanced optimal transport plan between ``group1``
        (perturbed) and ``group2`` (control) cells directly in ``u`` (robust under differential
        abundance), returning per-cell ``marginal_mass_ratio`` and ``low_support`` flags plus
        model-free paired Individual Treatment Effects (``ite_rna``, ``ite_protein_native``).
        Cells with ``marginal_mass_ratio < 0.1`` or absolute row-mass ratio ``row_mass * n1 < 0.05``
        are marked ``low_support=True`` and masked to ``NaN`` in ``ite_rna`` and
        ``ite_protein_native``; unstained control cells (``unstained_mask=True``) and unmeasured
        panel entries are excluded from ``ite_protein_native``; non-convergence emits a
        ``UserWarning``.

        Parameters
        ----------
        adata
            AnnData or MuData to use. Defaults to the object the model was set up with.
        group1
            Perturbed/treated donor group: a level of ``group_key``, or a list of sample names.
        group2
            Control/reference donor group, given in the same way as ``group1``.
        group_key
            Column of ``adata.obs`` holding the group of each sample. Not needed with lists of sample names.
        indices
            Positions of the cells to consider. Defaults to all cells.
        reg
            Entropic regularization strength on the median-normalized squared Euclidean cost in ``u``.
        reg_m
            KL marginal relaxation strength (default ``0.2``; finite values allow unbalanced mass
            transport under differential abundance; pass ``float("inf")`` for balanced Sinkhorn OT).
        max_cells_per_group
            Maximum cells sampled per group before computing the pairwise transport matrix.
        library_size
            RNA total used to library-normalize observed RNA counts for ``ite_rna``.
        transform_batch
            Reference batch for harmonizing ``native_posterior`` protein efficiencies: ``None``
            (default) uses the geometric mean across per-protein measured/stained batches.
        batch_size
            Cells per minibatch. It changes speed and memory only.
        random_state
            Seed for reproducible subsampling when a group exceeds ``max_cells_per_group``.

        Returns
        -------
        dict[str, Any]
            Dictionary with keys ``coupling``, ``group1_cells``, ``group2_cells``, ``ite_rna``,
            ``ite_protein_native``, and ``summary``.
        """
        return _ot_counterfactual_pairing(
            self,
            adata=adata,
            group1=group1,
            group2=group2,
            group_key=group_key,
            indices=indices,
            reg=reg,
            reg_m=reg_m,
            max_cells_per_group=max_cells_per_group,
            library_size=library_size,
            transform_batch=transform_batch,
            batch_size=batch_size,
            random_state=random_state,
        )

    def _iter_cf_representations(
        self,
        adata: AnnData,
        indices: npt.ArrayLike | None,
        batch_size: int,
        give_mean: bool = True,
        target_indices: np.ndarray | None = None,
        target_chunk_size: int = 32,
    ):
        """Yield ``(reps, cell_positions)`` per minibatch of vectorized counterfactual ``z``.

        Uses :meth:`~hdprovi.HDProVAE.compute_counterfactual_z` in chunks of
        ``target_chunk_size`` samples rather than a per-sample Python loop.
        ``reps`` has shape ``(n_cells_in_minibatch, n_targets, n_latent)``.
        """
        scdl = self._make_data_loader(adata=adata, indices=indices, batch_size=batch_size)
        n_sample = self.summary_stats.n_sample
        targets_np = (
            np.arange(n_sample, dtype=np.int64)
            if target_indices is None
            else np.asarray(target_indices, dtype=np.int64)
        )

        with _eval_mode(self.module), torch.inference_mode():
            for tensors in tqdm(scdl, desc="Counterfactual representations"):
                cell_idx = tensors[REGISTRY_KEYS.INDICES_KEY].long().flatten()
                inf_inputs = self.module._get_inference_input(tensors)
                base_out = self.module.inference(**inf_inputs)
                u = base_out["qz"].loc if give_mean else base_out["u"]
                targets_t = torch.as_tensor(targets_np, dtype=torch.long, device=u.device)
                z_cf = self.module.compute_counterfactual_z(
                    u,
                    targets_t,
                    target_chunk_size=target_chunk_size,
                    deterministic=give_mean,
                )
                yield z_cf.detach().cpu().numpy(), cell_idx.numpy()

    def _n_selected_cells(self, adata: AnnData, indices: npt.ArrayLike | None) -> int:
        """Number of cells ``indices`` selects (all cells when ``None``)."""
        if indices is None:
            return adata.n_obs
        return int(np.atleast_1d(np.arange(adata.n_obs)[np.asarray(indices)]).size)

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
        target_indices: np.ndarray | None = None,
    ) -> tuple[npt.NDArray, list[str]]:
        """Counterfactual ``z`` for every cell x target-sample combination."""
        loader_indices, inverse = _loader_order(adata, indices)
        all_reps = []
        all_positions = []
        for batch_reps, cell_positions in self._iter_cf_representations(
            adata,
            loader_indices,
            batch_size,
            give_mean=give_mean,
            target_indices=target_indices,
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
        target_samples: Sequence[Any] | None = None,
        admissibility: xr.DataArray | None = None,
    ) -> xr.DataArray:
        """Compute the local per-donor latent representation.

        For each cell, returns a ``(n_targets, n_latent)`` matrix of
        counterfactual ``z`` values — one per requested registered donor.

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
            (``n_cell * n_targets * n_latent`` float32). ``None`` disables the check.
            Pass fewer ``indices``, restrict ``target_samples``, or use
            :meth:`get_local_sample_distances` with ``cell_type_key`` to stay under it.
        target_samples
            Optional subset of registered sample names to compute counterfactuals for.
            Defaults to all registered samples.
        admissibility
            Optional boolean ``(cell_name, sample)`` support mask, for example
            ``get_outlier_cell_sample_pairs()["is_admissible"]``. A cell's
            representation for a sample it has no support in is set to NaN. ``None``
            (default) masks nothing, as upstream MrVI.

        Returns
        -------
        :class:`~xarray.DataArray` of shape ``(n_cell, n_targets, n_latent)``.
        """
        self._check_if_trained(warn=False)
        target_idx, target_names = _resolve_target_indices(self, target_samples)
        _refuse_untrained_targets(self, target_idx)
        adata = self._validate_anndata(adata)
        self._check_output_size(
            4 * self._n_selected_cells(adata, indices) * int(target_idx.size) * self.module.n_latent,
            max_gb,
            "The local sample representation",
            "Pass fewer indices or restrict target_samples.",
        )

        reps, cell_names = self._compute_cf_representations(
            adata,
            indices,
            batch_size,
            give_mean=give_mean,
            target_indices=target_idx,
        )
        if admissibility is not None:
            reps = reps.copy()
            reps[~self._admissibility_rows(admissibility, cell_names)[:, target_idx]] = np.nan
        return xr.DataArray(
            reps,
            dims=["cell_name", "sample", "latent_dim"],
            coords={
                "cell_name": cell_names,
                "sample": target_names,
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
        target_samples: Sequence[Any] | None = None,
        space: Literal["latent", "rna", "protein_native"] = "latent",
        library_size: float = 1e4,
        transform_batch: int | str | None = None,
        wt_decoder: WholeTranscriptomeDecoder | None = None,
        admissibility: xr.DataArray | None = None,
        impute_unmeasured: bool = False,
    ) -> xr.DataArray | xr.Dataset:
        """Compute cell-specific pairwise donor distance matrices.

        For each cell, computes a symmetric ``(n_targets, n_targets)`` distance
        matrix over the counterfactual donor representations. Distances are
        computed per minibatch, so the ``(n_cell, n_targets, n_latent)``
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
            ``(n_targets, n_targets)`` matrix per group. It must be ``True`` without
            ``cell_type_key``.
        max_gb
            Raise before encoding when the per-cell output (``n_cell * n_targets^2``
            float32) would exceed this many GiB. ``None`` disables the check. Use
            ``cell_type_key`` with ``keep_cell=False``, restrict ``target_samples``, or
            pass fewer ``indices`` to stay under it.
        target_samples
            Optional subset of registered sample names to compare. Defaults to all samples.
        space
            Where to measure distance: ``"latent"``, ``"rna"`` or ``"protein_native"``
            (for partial panels, ``"protein_native"`` distances are scaled by overlap
            fraction to full-panel scale).
        library_size
            RNA total that decoded expression is scaled to.
        transform_batch
            Batch to decode in: ``None`` (default) averages across all registered batches for RNA
            and per-protein measured/stained batches for protein (geometric mean); an integer is a
            batch code, a string a batch name.
        wt_decoder
            Optional fitted :class:`~hdprovi.WholeTranscriptomeDecoder` used when ``space="rna"``.
        admissibility
            Optional boolean ``(cell_name, sample)`` support mask, for example
            ``get_outlier_cell_sample_pairs()["is_admissible"]``. A cell's distance
            between two samples is NaN unless it has support in both. Group means then
            average each sample pair over the cells with support in that pair, and a
            ``<column>_n_cells`` variable holds those counts. ``None`` (default) masks
            nothing, as upstream MrVI.
        impute_unmeasured
            Return the model's prediction for proteins a sample did not measure. By default they are ``NaN``.

        Returns
        -------
        :class:`~xarray.Dataset` with ``"cell"`` (if ``keep_cell``) and one ``<column>_distances``
        variable of shape ``(<column>, sample_x, sample_y)`` per ``cell_type_key`` column.
        """
        self._check_if_trained(warn=False)
        target_idx, target_names = _resolve_target_indices(self, target_samples)
        _refuse_untrained_targets(self, target_idx)
        if space not in ("latent", "rna", "protein_native"):
            raise ValueError(f"Unsupported space {space!r}; choose 'latent', 'rna', or 'protein_native'.")
        if space != "latent":
            return _local_sample_distances_feature_space(
                self,
                adata=adata,
                space=space,
                indices=indices,
                target_samples=target_samples,
                batch_size=batch_size,
                give_mean=give_mean,
                norm=norm,
                cell_type_key=cell_type_key,
                keep_cell=keep_cell,
                admissibility=admissibility,
                max_gb=max_gb,
                library_size=library_size,
                transform_batch=transform_batch,
                wt_decoder=wt_decoder,
                impute_unmeasured=impute_unmeasured,
            )
        adata = self._validate_anndata(adata)
        if norm not in ("l2", "l1"):
            raise ValueError(f"Unsupported norm '{norm}'. Choose 'l2' or 'l1'.")
        p = 2.0 if norm == "l2" else 1.0
        group_keys = [cell_type_key] if isinstance(cell_type_key, str) else list(cell_type_key or [])
        obs_df = self._get_obs_df(adata)  # a MuData column may sit in a modality's obs
        selected_idx = _resolve_cell_indices(adata, indices)
        for key in group_keys:
            if key not in obs_df:
                raise KeyError(f"cell_type_key column {key!r} is not in adata.obs.")
            if obs_df[key].iloc[selected_idx].isna().any():
                raise ValueError(f"cell_type_key column {key!r} has missing labels; fill or drop them first.")
        if not keep_cell and not group_keys:
            raise ValueError("keep_cell=False needs cell_type_key; there would be no output.")

        n_sample = int(target_idx.size)
        n_cells = self._n_selected_cells(adata, indices)
        if keep_cell:
            self._check_output_size(
                4 * n_cells * n_sample * n_sample,
                max_gb,
                "The per-cell distance matrices",
                "Pass cell_type_key with keep_cell=False for group means, restrict target_samples, or fewer indices.",
            )
        loader_indices, inverse = _loader_order(adata, indices)
        weight = None if inverse is None else np.bincount(inverse)
        if keep_cell:
            n_loaded = n_cells if inverse is None else weight.size
            dists = np.empty((n_loaded, n_sample, n_sample), dtype=np.float32)
        positions_seen: list[np.ndarray] = []
        sums = {key: {} for key in group_keys}
        start = 0
        for batch_reps, positions in self._iter_cf_representations(
            adata,
            loader_indices,
            batch_size,
            give_mean=give_mean,
            target_indices=target_idx,
        ):
            chunk = torch.as_tensor(batch_reps, dtype=torch.float32)
            batch_d = torch.cdist(chunk, chunk, p=p, compute_mode="donot_use_mm_for_euclid_dist").numpy()
            batch_names = adata.obs_names[positions].tolist()
            positions_seen.append(positions)
            w = np.ones(len(positions)) if weight is None else weight[start : start + len(positions)]
            pair_ok = np.ones(batch_d.shape, dtype=bool)
            if admissibility is not None:
                support = self._admissibility_rows(admissibility, batch_names)[:, target_idx]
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
        coords = {"sample_x": target_names, "sample_y": target_names}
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

    def get_latent_dimension_stats(
        self,
        adata: AnnData | MuData | None = None,
        *,
        indices: npt.ArrayLike | None = None,
        vanished_threshold: float = 0.5,
        add_to_counts: float = 1.0,
        batch_size: int = 256,
    ) -> pd.DataFrame:
        """Compute latent-dimension activity, posterior-collapse (vanished), and ``z_base``/``eps`` stats.

        Works for both ``decoder_mode="mlp"`` and ``decoder_mode="drvi"``; with
        ``decoder_mode="drvi"``, also computes exact DRVI per-split ``reconstruction_effect``
        (and directional positive/negative effects when ``n_split == n_latent``).

        Parameters
        ----------
        adata
            AnnData or MuData to evaluate. Defaults to the training data.
        indices
            Optional subset of cell positions. Defaults to all cells.
        vanished_threshold
            Latent dimensions with ``max(|z|) < vanished_threshold`` are flagged ``vanished=True``.
        add_to_counts
            Pseudocount (relative to a ``1e6``-count cell) used in the DRVI ``logsumexp`` effect.
        batch_size
            Minibatch size for streaming evaluation.
        """
        return _get_latent_dimension_stats(
            self,
            adata=adata,
            indices=indices,
            vanished_threshold=vanished_threshold,
            add_to_counts=add_to_counts,
            batch_size=batch_size,
        )

    def get_split_effects(
        self,
        adata: AnnData | MuData | None = None,
        *,
        indices: npt.ArrayLike | None = None,
        method: Literal["ood", "ind", "both"] = "ood",
        directional: bool = True,
        add_to_counts: float = 1.0,
        n_steps: int = 20,
        n_samples: int = 64,
        skip_threshold: float = 1.0,
        vanished_threshold: float = 0.5,
        hide_vanished: bool = True,
        top_n: int = 10,
        batch_size: int = 256,
        random_state: int = 0,
    ) -> dict[str, Any]:
        """Extract sparse DRVI gene-program scores per split (requires ``decoder_mode="drvi"``).

        Runs the DRVI interpretability pipeline (Moinfar & Theis 2024): per-dimension activity
        and posterior-collapse stats (``"stats"``), out-of-distribution (``method="ood"``) and/or
        in-distribution (``method="ind"``) per-gene score tables (``"scores"``, ``"raw_scores"``),
        and a ranked summary of top driving genes per split (``"top_genes"``).

        Parameters
        ----------
        adata
            AnnData or MuData to evaluate. Defaults to the training data.
        indices
            Optional subset of cell positions. Defaults to all cells.
        method
            ``"ood"`` (default, latent-traversal ``max_possible``, ``min_possible``, ``combined``),
            ``"ind"`` (in-distribution activation-weighted means), or ``"both"``.
        directional
            Score positive (``+``) and negative (``-``) split directions separately (requires
            ``n_split == n_latent``).
        add_to_counts
            Pseudocount (relative to a ``1e6``-count cell) for numerical stability.
        n_steps
            Even number of latent-traversal steps for ``method="ood"`` (default ``20``).
        n_samples
            Maximum number of registered batch/covariate combinations averaged in ``method="ood"``.
        skip_threshold
            Minimum activation magnitude for weighted-mean aggregations in ``method="ind"``.
        vanished_threshold
            Threshold on ``max(|z|)`` below which a split/direction is flagged ``vanished=True``.
        hide_vanished
            Exclude vanished splits/directions from ``"scores"`` and ``"top_genes"``.
        top_n
            Number of top genes listed per split/direction in ``"top_genes"``.
        batch_size
            Minibatch size for streaming evaluation.
        random_state
            Local RNG seed for sampling batch/covariate combinations in ``method="ood"``.
        """
        return _get_split_effects(
            self,
            adata=adata,
            indices=indices,
            method=method,
            directional=directional,
            add_to_counts=add_to_counts,
            n_steps=n_steps,
            n_samples=n_samples,
            skip_threshold=skip_threshold,
            vanished_threshold=vanished_threshold,
            hide_vanished=hide_vanished,
            top_n=top_n,
            batch_size=batch_size,
            random_state=random_state,
        )

    def test_split_effects(
        self,
        adata: AnnData | MuData | None = None,
        *,
        group1: str | Sequence[Any] | None = None,
        group2: str | Sequence[Any] | None = None,
        group_key: str | None = None,
        covariate_key: str | None = None,
        covariates: str | Sequence[str] | None = None,
        sample_subset: Sequence[Any] | None = None,
        cell_type_key: str | None = None,
        cell_type: str | Sequence[str] | None = None,
        donor_key: str | None = None,
        indices: npt.ArrayLike | None = None,
        delta: float = 0.0,
        fdr_target: float = 0.05,
        vanished_threshold: float = 0.5,
        hide_vanished: bool = True,
        top_n_genes: int = 10,
        batch_size: int = 256,
        random_state: int = 0,
    ) -> pd.DataFrame:
        """Donor-level Empirical-Bayes factor test across DRVI splits annotated with top OOD genes.

        Tests which non-vanished splits shift between donor groups (``group1`` vs. ``group2``)
        or along a continuous/binary ``covariate_key`` (with optional multi-covariate adjustment
        via ``covariates`` and automatic paired-donor detection via ``donor_key``).

        Parameters
        ----------
        adata
            AnnData or MuData to evaluate. Defaults to the training data.
        group1
            First donor group (level of ``group_key`` or list of sample names).
        group2
            Second donor group (level of ``group_key`` or list of sample names).
        group_key
            Sample-level ``adata.obs`` column holding donor groups.
        covariate_key
            Sample-level ``adata.obs`` column (numeric or binary) to test directly instead of
            ``(group1, group2)``.
        covariates
            Optional additional sample-level ``adata.obs`` covariate(s) to adjust for.
        sample_subset
            Optional subset of registered samples when testing ``covariate_key``.
        cell_type_key
            Optional ``adata.obs`` column holding cell types (requires ``cell_type``).
        cell_type
            Cell type or list of cell types to average counterfactual ``z`` over.
        donor_key
            Optional donor column used to collapse technical replicates and detect paired designs.
        indices
            Optional subset of cell positions. Defaults to all cells.
        delta
            Optional minimum absolute latent-effect threshold for composite-null ``limma::treat``.
        fdr_target
            BH FDR cut-off for ``is_sig``.
        vanished_threshold
            Threshold on ``max(|z|)`` below which splits are flagged ``vanished=True``.
        hide_vanished
            Exclude vanished splits from EB variance moderation and FDR testing.
        top_n_genes
            Number of top OOD driving genes listed in ``top_genes_pos`` / ``top_genes_neg``.
        batch_size
            Minibatch size for streaming evaluation.
        random_state
            Local RNG seed for OOD split-effect gene attribution.
        """
        return _test_split_effects(
            self,
            adata=adata,
            group1=group1,
            group2=group2,
            group_key=group_key,
            covariate_key=covariate_key,
            covariates=covariates,
            sample_subset=sample_subset,
            cell_type_key=cell_type_key,
            cell_type=cell_type,
            donor_key=donor_key,
            indices=indices,
            delta=delta,
            fdr_target=fdr_target,
            vanished_threshold=vanished_threshold,
            hide_vanished=hide_vanished,
            top_n_genes=top_n_genes,
            batch_size=batch_size,
            random_state=random_state,
        )
