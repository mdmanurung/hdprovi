"""I/O, export, expression/latent getters, and validation methods for :class:`~hdprovi.HDProVI`."""

from __future__ import annotations

import warnings
import weakref
from collections.abc import Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import torch
import xarray as xr
from scvi import REGISTRY_KEYS

from hdprovi._contracts import validate_count_matrix as _validate_count_matrix
from hdprovi._exceptions import FeatureMismatchError
from hdprovi._scvi_compat import (
    MODULE_KEYS,
    _check_if_view,
    _get_batch_code_from_category,
    _get_var_names_from_manager,
)

from ._arches import (
    _match_categories,
)
from ._arches import (
    prepare_query_anndata as _prepare_query_anndata,
)
from ._arches import (
    prepare_query_mudata as _prepare_query_mudata,
)
from ._cohort import (
    _as_indices,
    _loader_order,
    _restore_request_order,
)
from ._migration import (
    REF_U_FILENAME,
    write_v2_sidecars,
)
from ._pseudobulk import export_pseudobulk as _export_pseudobulk

if TYPE_CHECKING:
    from typing import Literal

    import numpy.typing as npt
    from anndata import AnnData
    from mudata import MuData

    from ._hdprovi import HDProVI


@contextmanager
def _eval_mode(module):
    """Run ``module`` in eval mode and restore the caller's training flag, so BatchNorm stats stay put."""
    was_training = module.training
    module.eval()
    try:
        yield
    finally:
        module.train(was_training)


class _IOMixin:
    """Internal mixin providing save/query prep, expression/latent getters, export, and validation methods."""

    @classmethod
    def prepare_query_anndata(
        cls,
        adata: AnnData,
        reference_model: str | Path | HDProVI,
        *,
        inplace: bool = False,
    ) -> AnnData:
        """Align a query ``AnnData`` (CITE-seq or RNA-only) to a trained reference ``HDProVI``.

        Genes and proteins are aligned by name, and sample, batch, panel, label and covariate
        columns are coded with the reference categories; see
        :func:`hdprovi.model._arches.prepare_query_anndata` for the rules and warnings.

        Parameters
        ----------
        adata
            The query cells.
        reference_model
            The trained reference: a model or the folder it was saved in.
        inplace
            Replace the contents of ``adata`` with the aligned data. By default a new object is returned.
        """
        return _prepare_query_anndata(adata, reference_model, inplace=inplace)

    @classmethod
    def prepare_query_mudata(
        cls,
        mdata: MuData,
        reference_model: str | Path | HDProVI,
        *,
        rna_mod: str | None = None,
        prot_mod: str | None = None,
    ) -> MuData:
        """Align a query ``MuData`` (full/partial CITE-seq or RNA-only) to a trained reference ``HDProVI``.

        ``rna_mod`` and ``prot_mod`` name the query's modalities; the result uses the reference's
        names. See :func:`hdprovi.model._arches.prepare_query_mudata`.

        Parameters
        ----------
        mdata
            The query cells.
        reference_model
            The trained reference: a model or the folder it was saved in.
        rna_mod
            Name of the query's RNA modality. ``None`` uses the reference's name.
        prot_mod
            Name of the query's protein modality. ``None`` uses the reference's name.
        """
        return _prepare_query_mudata(mdata, reference_model, rna_mod=rna_mod, prot_mod=prot_mod)

    def save(
        self,
        dir_path,
        prefix: str | None = None,
        overwrite: bool = False,
        save_anndata: bool = False,
        **anndata_write_kwargs,
    ) -> None:
        """Save the model checkpoint plus v2.0 metadata, ambient profile, and protein mask sidecars.

        With ``save_anndata=False`` an ``adata.h5ad`` or ``mdata.h5mu`` left in the folder by an
        earlier save is removed, so a later :meth:`load` cannot attach it to these weights.

        Parameters
        ----------
        dir_path
            Folder to save to.
        prefix
            Prefix for the file names.
        overwrite
            Replace an existing folder.
        save_anndata
            Also save the data.
        """
        protein_names = [
            str(n) for n in self.adata_manager.get_state_registry(REGISTRY_KEYS.PROTEIN_EXP_KEY).column_names
        ]
        gene_names = [str(n) for n in _get_var_names_from_manager(self.adata_manager)]
        # scvi writes the gene names of the AnnData as it is now, so it must still hold the registered genes.
        rna = self.adata
        if hasattr(rna, "mod"):
            rna = rna.mod[self.adata_manager.registry["setup_args"]["modalities"]["rna_layer"]]
        if rna is not None:
            # New names for the same genes are fine; fewer genes or another order would not fit the weights.
            names, registered = [str(n) for n in rna.var_names], set(gene_names)
            if len(names) != len(gene_names) or any(
                n != g and n in registered for n, g in zip(names, gene_names, strict=True)
            ):
                raise ValueError(
                    "Genes of the training data were removed or reordered in place since setup, so the folder "
                    "could not be loaded again; nothing was saved."
                )
        query_surgery_meta: dict[str, Any] | None = None
        if getattr(self, "_is_query_model", False):
            cfg = dict(getattr(self, "_query_surgery_config", {}) or {})
            if "n_ref_samples" not in cfg:
                cfg["n_ref_samples"] = int(getattr(self, "_n_ref_samples", 0))
            ref_counts = getattr(self, "_ref_train_cells_per_sample", None)
            query_surgery_meta = {
                "config": cfg,
                "ref_sample_names": list(getattr(self, "_ref_sample_names", [])),
                "query_sample_names": list(getattr(self, "_query_sample_names", [])),
                "ref_train_cells_per_sample": (
                    None if ref_counts is None else [int(c) for c in np.asarray(ref_counts).reshape(-1)]
                ),
            }
        sidecars = {
            "protein_names": protein_names,
            "gene_names": gene_names,
            "sample_names": [str(s) for s in self.sample_order],
            "protein_noise_model": getattr(self.module, "protein_noise_model", "totalvi"),
            "isotype_names": getattr(self, "isotype_names", None),
            "ambient_profile": getattr(self, "_ambient_profile", None),
            "sample_protein_mask": self.module.sample_protein_mask.detach().cpu().numpy().astype(bool),
            "query_surgery": query_surgery_meta,
        }
        super().save(
            dir_path,
            prefix=prefix,
            overwrite=overwrite,
            save_anndata=save_anndata,
            **anndata_write_kwargs,
        )
        if not save_anndata:
            # A data file left by another model in a reused folder would be loaded with these weights.
            for name in ("adata.h5ad", "mdata.h5mu"):
                (Path(dir_path) / f"{prefix or ''}{name}").unlink(missing_ok=True)
        # Reference cells' u, for get_query_ood_diagnostics after a reload or a saved-folder mapping.
        ref_u_path = Path(dir_path) / f"{prefix or ''}{REF_U_FILENAME}"
        if self._ref_u_posterior_loc is None:
            ref_u_path.unlink(missing_ok=True)
        else:
            np.save(ref_u_path, self._ref_u_posterior_loc, allow_pickle=False)
        write_v2_sidecars(dir_path, prefix=prefix, **sidecars)

    @torch.inference_mode()
    def populate_adata(
        self,
        adata: AnnData | MuData | None = None,
        *,
        u_key: str = "X_hdprovi_u",
        z_key: str = "X_hdprovi_z",
        native_key: str = "native_posterior",
        pos_prob_key: str = "positive_probability",
        qc_key: str | None = "hdprovi_qc",
        n_draws: int = 25,
        batch_size: int = 256,
        drop_isotypes: bool = True,
        impute_unmeasured: bool = False,
        native_posterior_mode: Literal["prior_mean", "gamma_poisson"] = "prior_mean",
        outlier_bg_prob: float = 0.0,
        copy: bool = False,
    ) -> AnnData | MuData:
        """Write HDProVI latent embeddings and protein posteriors onto an AnnData or MuData object.

        Populates ``obsm[u_key]`` (sample-invariant ``u``), ``obsm[z_key]`` (sample-aware ``z``),
        ``obsm[native_key]`` (decontaminated ``native_posterior`` protein counts),
        ``obsm[pos_prob_key]`` (Bayes posterior ``positive_probability``), and optionally a
        compact QC summary dict in ``uns[qc_key]``.

        Parameters
        ----------
        adata
            AnnData or MuData to populate. Defaults to the object the model was set up with.
        u_key
            Key in ``obsm`` for the donor-invariant latent representation ``u``.
        z_key
            Key in ``obsm`` for the donor-aware latent representation ``z``.
        native_key
            Key in ``obsm`` for the ``native_posterior`` protein DataFrame.
        pos_prob_key
            Key in ``obsm`` for the ``positive_probability`` protein DataFrame.
        qc_key
            Key in ``uns`` for a JSON/h5ad-serializable QC summary dict. Pass ``None`` to skip.
        n_draws
            Posterior draws averaged per cell for protein decomposition.
        batch_size
            Cells per minibatch. It changes speed and memory only.
        drop_isotypes
            Leave out isotype controls from the written protein DataFrames.
        impute_unmeasured
            Return model predictions for proteins a sample did not measure. By default they are ``NaN``.
            When ``True``, unmeasured protein entries (where no count ``y`` was observed) are filled with
            their latent-conditioned prior predictions (``native`` and ``foreground_probability``).
        native_posterior_mode
            ``"prior_mean"`` (default) uses ``P(fg | y) * native_mean``. ``"gamma_poisson"``
            uses the conjugate Gamma-Poisson foreground posterior conditioned on ``y``.
        outlier_bg_prob
            Probability weight in ``[0, 0.5)`` for a heavy-tailed aggregate-contaminant
            component mixed into the background likelihood of ``positive_probability``.
        copy
            When ``True``, write onto a copy of ``adata`` and return it instead of mutating in place.

        Returns
        -------
        AnnData or MuData
            The populated object (in-place unless ``copy=True``).
        """
        self._check_if_trained(warn=False)
        if copy and adata is not None and adata is not self.adata:
            target = adata.copy()
            validated = self._validate_anndata(target)
        else:
            validated = self._validate_anndata(adata)
            target = validated.copy() if copy else validated
        u = self.get_latent_representation(validated, give_mean=True, give_z=False, batch_size=batch_size)
        z = self.get_latent_representation(validated, give_mean=True, give_z=True, batch_size=batch_size)
        decomp = self.get_protein_noise_decomposition(
            validated,
            n_draws=n_draws,
            batch_size=batch_size,
            impute_unmeasured=impute_unmeasured,
            drop_isotypes=drop_isotypes,
            native_posterior_mode=native_posterior_mode,
            outlier_bg_prob=outlier_bg_prob,
        )
        nat_df = decomp["native_posterior"]
        pos_df = decomp["positive_probability"]
        if impute_unmeasured:
            available = self._protein_available(validated, None)
            if available is not None:
                all_names = np.asarray(
                    self.adata_manager.get_state_registry(REGISTRY_KEYS.PROTEIN_EXP_KEY).column_names
                ).astype(str)
                col_idx = pd.Index(all_names).get_indexer(nat_df.columns.astype(str))
                avail_sub = available[:, col_idx]
                nat_df = nat_df.where(avail_sub, decomp["native"])
                if getattr(self, "isotype_names", None):
                    is_iso = np.isin(nat_df.columns.astype(str), self.isotype_names)[None, :]
                    pos_keep = avail_sub | is_iso
                else:
                    pos_keep = avail_sub
                pos_df = pos_df.where(pos_keep, decomp["foreground_probability"])
        target.obsm[u_key] = u
        target.obsm[z_key] = z
        target.obsm[native_key] = nat_df
        target.obsm[pos_prob_key] = pos_df
        if qc_key is not None:
            pos_arr = pos_df.to_numpy(dtype=np.float64)
            amb_arr = decomp["ambient"].to_numpy(dtype=np.float64)
            obs_arr = decomp["observed"].to_numpy(dtype=np.float64)
            valid_pos = np.isfinite(pos_arr)
            mean_pos_frac = float(np.mean(pos_arr[valid_pos] >= 0.5)) if valid_pos.any() else float("nan")
            valid_amb = np.isfinite(amb_arr) & np.isfinite(obs_arr)
            mean_amb_frac = (
                float(np.sum(amb_arr[valid_amb]) / max(float(np.sum(obs_arr[valid_amb])), 1e-12))
                if valid_amb.any()
                else float("nan")
            )
            target.uns[qc_key] = {
                "protein_noise_model": str(getattr(self.module, "protein_noise_model", "totalvi")),
                "native_posterior_mode": str(native_posterior_mode),
                "outlier_bg_prob": float(outlier_bg_prob),
                "impute_unmeasured": bool(impute_unmeasured),
                "n_draws": int(n_draws),
                "n_obs": int(target.n_obs),
                "n_proteins": int(nat_df.shape[1]),
                "mean_positive_fraction": mean_pos_frac,
                "mean_ambient_fraction": mean_amb_frac,
                "keys": {
                    "u": u_key,
                    "z": z_key,
                    "native_posterior": native_key,
                    "positive_probability": pos_prob_key,
                },
            }
        return target

    def export_pseudobulk(
        self,
        adata: AnnData | MuData | None = None,
        *,
        cell_type_key: str,
        sample_key: str | None = None,
        min_cells: int = 10,
        protein_gate_threshold: float = 0.5,
        protein_key: Literal["native_posterior", "native"] = "native_posterior",
        n_draws: int = 10,
        batch_size: int = 256,
        as_mudata: bool = False,
    ) -> dict[str, Any]:
        """Export noise-aware sample-level pseudobulk objects per ``cell_type_key`` level.

        .. warning::
            Raw RNA counts in ``.X`` / ``.layers["counts"]`` can be tested directly with
            ``edgeR``, ``PyDESeq2``, or ``dreamlet``. For **protein** frequentist count-GLM
            p-values, fit the GLM to ``obsm["protein_raw"]`` with ``batch`` and
            ``obs["mean_log_ambient_burden"]`` in the design formula, and use
            ``obsm["protein_native"]`` / ``obsm["protein_background"]`` for ambient-clean
            effect sizes and soup filtering. Treating rounded ``obsm["protein_native"]``
            directly as raw Negative Binomial counts inflates null false-positive rates
            (28% vs. 4% across 50 random 10-vs-10 Mulè CD4 T-cell splits under unadjusted
            ``edgeR`` QL) because joint neural denoising and per-batch background subtraction
            compress within-batch count dispersion.

        Parameters
        ----------
        adata
            AnnData or MuData to use. Defaults to the object the model was set up with.
        cell_type_key
            Column of ``adata.obs``. One object is returned per level.
        sample_key
            Column that identifies samples. Defaults to the model's own.
        min_cells
            Drop a sample from a cell type when it has fewer cells than this.
        protein_gate_threshold
            Smallest ``positive_probability`` for a positive cell.
        protein_key
            Which decomposition output to aggregate into ``protein_native`` and
            ``protein_native_mean``: ``"native_posterior"`` (default) or ``"native"``.
        n_draws
            Posterior draws for the noise decomposition.
        batch_size
            Cells per minibatch. It changes speed and memory only.
        as_mudata
            Return MuData objects with ``rna`` and ``protein`` modalities. By default the objects are AnnData.
        """
        return _export_pseudobulk(
            self,
            adata=adata,
            cell_type_key=cell_type_key,
            sample_key=sample_key,
            min_cells=min_cells,
            protein_gate_threshold=protein_gate_threshold,
            protein_key=protein_key,
            n_draws=n_draws,
            batch_size=batch_size,
            as_mudata=as_mudata,
        )

    def get_normalized_expression(
        self,
        adata=None,
        indices=None,
        n_samples_overall=None,
        transform_batch=None,
        gene_list=None,
        protein_list=None,
        library_size=1,
        impute_unmeasured: bool = False,
        **kwargs,
    ):
        """TOTALVI ``get_normalized_expression`` with the library scaling applied once.

        scvi-tools 1.5.2 (``scvi/model/_totalvi.py:540``) multiplies the running RNA sum by
        ``library_size`` inside the ``transform_batch`` loop, so two batches at
        ``library_size=1000`` gave row sums near 500500. This runs the upstream method at
        ``library_size=1``, where that loop is exact, and scales the RNA output once.
        Protein output and ``library_size`` of ``1`` or ``"latent"`` are unchanged, except
        that with ``protein_noise_model="ambient_isotype"`` isotype control columns of the
        protein output are ``NaN`` (their foreground probability is not identified), and
        that proteins not measured in a cell's batch or panel are ``NaN`` (as in
        :meth:`get_protein_noise_decomposition`).

        With ``protein_noise_model`` ``"ambient"`` or ``"ambient_isotype"`` the protein
        output is the ``native`` component of :meth:`get_protein_noise_decomposition` (raw
        count scale, mean over ``n_samples`` draws, an scvi-tools argument) unless ``include_protein_background=True``,
        which returns the count-scale total ``native + ambient + nonspecific`` (the ``observed``
        component, batch efficiency included). Both paths come from the decomposition, which does
        not support ``transform_batch``, ``scale_protein``, ``sample_protein_mixing`` or
        ``return_mean=False``; they raise ``NotImplementedError``. ``"totalvi"`` mode is unchanged.
        For backed AnnData, rows come back in the requested order (upstream returns them
        sorted but labels them in request order). See
        :meth:`scvi.model.TOTALVI.get_normalized_expression`.

        Parameters
        ----------
        adata
            AnnData or MuData to use. Defaults to the object the model was set up with.
        indices
            Positions of the cells to use. Defaults to all cells.
        n_samples_overall
            Cells drawn at random from ``indices``. ``None`` uses all.
        transform_batch
            Batch or batches to decode in. ``None`` uses each cell's own.
        gene_list
            Genes to return. Defaults to all.
        protein_list
            Proteins to return. Defaults to all.
        library_size
            RNA total to scale to, or ``"latent"``.
        impute_unmeasured
            Return the model's prediction for proteins a sample did not measure. By default they are ``NaN``.
        """
        resolved = self.adata if adata is None else adata
        if library_size is None:
            library_size = 1  # upstream multiplies by None and raises TypeError
        if n_samples_overall is not None:
            # Same draw as upstream (with replacement); done here so backed data loads the drawn rows.
            indices = np.random.choice(_as_indices(resolved, indices), n_samples_overall)
        native = self.module.protein_noise_model != "totalvi"
        component = "observed" if kwargs.get("include_protein_background", False) else "native"
        native_protein = None
        if native:
            unsupported = [
                name
                for name, used in (
                    ("transform_batch", transform_batch is not None),
                    ("scale_protein", bool(kwargs.get("scale_protein", False))),
                    ("sample_protein_mixing", bool(kwargs.get("sample_protein_mixing", False))),
                    ("return_mean=False", kwargs.get("return_mean", True) is False),
                )
                if used
            ]
            if unsupported:
                raise NotImplementedError(
                    f"With protein_noise_model={self.module.protein_noise_model!r} the protein output comes from "
                    f"get_protein_noise_decomposition, which does not support {unsupported}. Call "
                    "get_protein_noise_decomposition directly, or use protein_noise_model='totalvi'."
                )
            # Drawn first, so the draws match a get_protein_noise_decomposition call under the same seed.
            native_protein = self._native_protein(
                resolved,
                indices,
                protein_list,
                kwargs.get("n_samples", 1),
                kwargs.get("batch_size") or 256,
                component,
                impute_unmeasured=impute_unmeasured,
            )
        loader_indices, inverse = _loader_order(resolved, indices)
        request = dict(
            adata=adata,
            indices=loader_indices,
            transform_batch=transform_batch,
            gene_list=gene_list,
            protein_list=protein_list,
            **kwargs,
        )
        with _eval_mode(self.module):
            library_arg = library_size if isinstance(library_size, str) else 1
            # Upstream indexes the protein-name tuple with a list when it builds DataFrames, so a
            # protein subset is requested as arrays and labelled here.
            frame_subset = (
                protein_list is not None
                and not kwargs.get("return_numpy")
                and not (kwargs.get("n_samples", 1) > 1 and kwargs.get("return_mean", True) is False)
            )
            if frame_subset:
                rna, protein = super().get_normalized_expression(
                    library_size=library_arg, **{**request, "return_numpy": True}
                )
                rows = np.arange(resolved.n_obs) if loader_indices is None else loader_indices
                rows = resolved.obs_names[rows]
                manager = self.get_anndata_manager(resolved)
                genes = _get_var_names_from_manager(manager)
                if gene_list is not None:
                    genes = genes[[gene in gene_list for gene in genes]]
                proteins = np.asarray(self.protein_state_registry.column_names)
                proteins = proteins[[name in protein_list for name in proteins]]
                rna = pd.DataFrame(rna, columns=genes, index=rows)
                protein = pd.DataFrame(protein, columns=proteins, index=rows)
            else:
                rna, protein = super().get_normalized_expression(library_size=library_arg, **request)
            if library_arg == 1 and not isinstance(library_size, str) and library_size != 1:
                rna = rna * library_size
        if inverse is not None:
            names = np.asarray(resolved.obs_names)[_as_indices(resolved, indices)]
            rna = _restore_request_order(rna, inverse, names)
            protein = _restore_request_order(protein, inverse, names)
        if native_protein is not None:
            protein = native_protein.to_numpy() if kwargs.get("return_numpy") else native_protein
        protein = self._isotype_nan(protein, protein_list)
        if not impute_unmeasured:
            protein = self._unavailable_nan(protein, resolved, indices, protein_list)
        return rna, protein

    @torch.inference_mode()
    def get_rna_posterior(
        self,
        adata: AnnData | MuData | None = None,
        indices: npt.ArrayLike | None = None,
        gene_list: Sequence[str] | None = None,
        *,
        library_size: float | None = None,
        credible_mass: float = 0.9,
        n_draws: int = 25,
        batch_size: int = 256,
        random_state: int = 0,
        prior_conflict_alpha: float = 1e-4,
    ) -> dict[str, pd.DataFrame]:
        """True RNA rate of each gene in each cell, with a credible interval.

        :meth:`get_normalized_expression` returns the decoder's prediction, which does not use the
        cell's own count of the gene except through ``z``. This method combines the two. The RNA model
        is negative binomial, which is a Gamma prior on the true rate followed by Poisson counting, so
        the rate given the count ``x`` is ``Gamma(theta + x, theta / mean + 1)``. Genes with many counts
        follow the data and genes with few follow the model.

        The interval covers counting noise and the uncertainty of ``u`` for each cell's realized
        Gamma-Poisson rate (not the pre-Gamma group/lineage mean ``mu``, which differs by biological
        overdispersion ``mu^2 / theta`` at high counts). It does not cover differences between
        training seeds, and ambient RNA counts as expression.

        .. warning::
            Do not use it for a gene that is very high in a few cells where the decoder expects almost
            none, such as the antibody genes of a single plasma cell clone. The posterior can then be far
            too low: in one test cell it gave 37 for a count of 6,739. Extreme clonal spikes present
            inside the training set can also deflate a gene's fitted dispersion ``theta``, so pair
            the returned ``prior_conflict`` boolean table (which flags entries whose observed count
            falls in the extreme upper or lower tail of the decoder's Negative Binomial
            prior-predictive law) with raw-count inspection on known immunoglobulin/TCR genes.

        Parameters
        ----------
        adata
            AnnData or MuData to use. Defaults to the object the model was set up with.
        indices
            Positions of the cells to use. Defaults to all cells.
        gene_list
            Genes to return. Defaults to all, which is a dense cells x genes table per output.
        library_size
            ``None`` returns counts at the cell's own depth. A number divides by the cell's RNA total
            and multiplies by it, so cells can be compared.
        credible_mass
            Share of the posterior inside ``lower`` to ``upper``, with equal tails.
        n_draws
            Posterior draws of the latent state per cell.
        batch_size
            Cells per minibatch. It changes speed and memory only.
        random_state
            Seed of all draws. The global random state is left as it was.
        prior_conflict_alpha
            Two-sided Negative Binomial prior-predictive tail threshold in ``(0, 0.5)`` used to flag
            extreme clonal outliers in ``prior_conflict`` (flags entries with upper- or lower-tail
            probability ``< prior_conflict_alpha / 2``).

        Returns
        -------
        Dict of cells x genes DataFrames: ``mean``, ``lower`` and ``upper`` of the rate, ``log_mean``
        and ``log_sd``, the mean and SD of its natural log, and ``prior_conflict``, a boolean indicator
        flagging extreme prior-data conflicts where the conjugate Gamma posterior strongly shrinks
        the observed count.
        """
        self._check_if_trained(warn=False)
        if self.module.gene_likelihood != "nb":
            raise NotImplementedError(
                f"get_rna_posterior needs gene_likelihood='nb'; this model uses {self.module.gene_likelihood!r}."
            )
        if isinstance(n_draws, bool) or not isinstance(n_draws, (int, np.integer)) or n_draws < 1:
            raise ValueError(f"n_draws must be an integer >= 1; got {n_draws!r}.")
        if not 0.0 < credible_mass < 1.0:
            raise ValueError(f"credible_mass must lie in (0, 1); got {credible_mass!r}.")
        if library_size is not None and not (np.isfinite(library_size) and library_size > 0):
            raise ValueError(f"library_size must be None or finite and > 0; got {library_size!r}.")
        if (
            isinstance(prior_conflict_alpha, bool)
            or not np.isfinite(prior_conflict_alpha)
            or not (0.0 < float(prior_conflict_alpha) < 0.5)
        ):
            raise ValueError(f"prior_conflict_alpha must lie in (0, 0.5); got {prior_conflict_alpha!r}.")
        from scipy.special import betainc

        adata = self._validate_anndata(adata)
        indices = _as_indices(adata, indices)
        genes = np.asarray(_get_var_names_from_manager(self.get_anndata_manager(adata)))
        columns = np.arange(genes.size)
        if gene_list is not None:
            columns = pd.Index(genes).get_indexer(list(gene_list))
            missing = [g for g, c in zip(gene_list, columns, strict=True) if c < 0]
            if missing:
                raise ValueError(f"gene_list has genes the model does not hold: {missing}.")
        keep = torch.as_tensor(columns, device=self.device)
        tails = torch.tensor([(1 - credible_mass) / 2, (1 + credible_mass) / 2], device=self.device)
        rate_draws = -(-200 // n_draws)  # at least 200 rates per cell and gene for the interval
        half_alpha = float(prior_conflict_alpha) / 2.0

        loader_indices, inverse = _loader_order(adata, indices)
        chunks: dict[str, list] = {}
        devices = [self.device] if self.device.type == "cuda" else []
        with _eval_mode(self.module), torch.random.fork_rng(devices=devices):
            torch.manual_seed(random_state)
            for tensors in self._make_data_loader(adata=adata, indices=loader_indices, batch_size=batch_size):
                tensors = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in tensors.items()}
                # One draw keeps the draw axis, so the averages below see the same shape
                inference = self.module.inference(**self.module._get_inference_input(tensors), n_samples=n_draws)
                px_ = self.module.generative(**self.module._get_generative_input(tensors, inference))["px_"]
                x = tensors[REGISTRY_KEYS.X_KEY]
                x_keep = x[:, keep]
                prior_mean = px_["rate"][..., keep].clamp_min(1e-10)
                if prior_mean.ndim == 2:
                    prior_mean = prior_mean.unsqueeze(0)
                theta = (
                    px_["r"].expand(*px_["r"].shape[:-1], genes.size)[..., keep].expand_as(prior_mean).clamp_min(1e-8)
                )
                shape, inverse_scale = theta + x_keep, theta / prior_mean + 1
                per_count = torch.ones_like(x[:, :1])
                if library_size is not None:
                    per_count = library_size / x.sum(-1, keepdim=True).clamp_min(1.0)
                rates = torch.distributions.Gamma(shape, inverse_scale).sample((rate_draws,)).flatten(0, 1)
                bounds = torch.quantile(rates, tails, dim=0) * per_count
                log_rate = torch.digamma(shape) - inverse_scale.log()
                log_var = torch.polygamma(1, shape).mean(0) + log_rate.var(0, unbiased=False)
                # Exact MC mixture tail probability accumulated per draw (avoids 3D float64 RAM blowup
                # and short-circuits x == 0 where sf(-1) == 1 and cdf(0) == p^theta).
                x_np = np.floor(np.maximum(x_keep.cpu().numpy().astype(np.float64), 0.0))
                pos_x = x_np > 0.0
                p_upper_acc = np.zeros_like(x_np, dtype=np.float64)
                p_lower_acc = np.zeros_like(x_np, dtype=np.float64)
                n_mc = int(prior_mean.shape[0])
                for d_idx in range(n_mc):
                    mu_d = prior_mean[d_idx].cpu().numpy().astype(np.float64)
                    th_d = theta[d_idx].cpu().numpy().astype(np.float64)
                    nb_p = np.clip(th_d / (th_d + mu_d), 1e-15, 1.0 - 1e-15)
                    pu = np.ones_like(x_np, dtype=np.float64)
                    pl = np.exp(th_d * np.log(nb_p))
                    if pos_x.any():
                        xv = x_np[pos_x]
                        tv = th_d[pos_x]
                        pv = nb_p[pos_x]
                        pu[pos_x] = betainc(xv, tv, 1.0 - pv)
                        pl[pos_x] = betainc(tv, xv + 1.0, pv)
                    p_upper_acc += pu
                    p_lower_acc += pl
                p_upper = p_upper_acc / n_mc
                p_lower = p_lower_acc / n_mc
                conflict = (p_upper < half_alpha) | (p_lower < half_alpha)
                values = {
                    "mean": (shape / inverse_scale).mean(0) * per_count,
                    "lower": bounds[0],
                    "upper": bounds[1],
                    "log_mean": log_rate.mean(0) + per_count.log(),
                    "log_sd": log_var.sqrt(),
                }
                for key, value in values.items():
                    chunks.setdefault(key, []).append(value.cpu().numpy())
                chunks.setdefault("prior_conflict", []).append(conflict)
        frames = {}
        for key, parts in chunks.items():
            values = np.concatenate(parts)
            frames[key] = pd.DataFrame(
                values if inverse is None else values[inverse], index=adata.obs_names[indices], columns=genes[columns]
            )
        return frames

    def _native_protein(
        self, adata, indices, protein_list, n_draws, batch_size, component="native", *, impute_unmeasured: bool = False
    ):
        """One decomposition component (``native``, or ``observed`` = native + ambient + nonspecific) as a frame."""
        # Isotype columns stay; `_isotype_nan` blanks them in "ambient_isotype" mode only.
        native = self._protein_decomposition(
            adata,
            indices,
            n_draws,
            batch_size,
            drop_isotypes=False,
            impute_unmeasured=impute_unmeasured,
        )[component]
        names = np.asarray(self.adata_manager.get_state_registry(REGISTRY_KEYS.PROTEIN_EXP_KEY).column_names)
        if protein_list is not None:
            names = names[np.isin(names, list(protein_list))]
        return native.reindex(columns=names)

    def _in_request_order(self, method, adata, indices, **kwargs):
        """Run an inherited ``method`` loading each backed cell once, then restore request order."""
        resolved = self.adata if adata is None else adata
        loader_indices, inverse = _loader_order(resolved, indices)
        output = method(adata=adata, indices=loader_indices, **kwargs)
        if inverse is None:
            return output
        names = np.asarray(resolved.obs_names)[_as_indices(resolved, indices)]
        return _restore_request_order(output, inverse, names)

    def get_latent_library_size(self, adata=None, indices=None, **kwargs):
        """Library size of each cell, with rows in the requested order on backed data.

        With ``use_observed_lib_size=True`` (default) this is the observed RNA total,
        which is what the loss uses, and ``give_mean`` has no effect. (The inherited
        method returns the encoder's library posterior, which that model never trains.)
        Otherwise see :meth:`scvi.model.TOTALVI.get_latent_library_size`.

        Parameters
        ----------
        adata
            AnnData to use. Defaults to the training data.
        indices
            Cells to use, as positions in ``adata``. ``None`` uses all cells.
        **kwargs
            Passed to :meth:`scvi.model.TOTALVI.get_latent_library_size`.

        Returns
        -------
        :class:`numpy.ndarray`
            Library size of each requested cell, in request order.
        """
        if self.module.use_observed_lib_size:
            kwargs["give_mean"] = False
        return self._in_request_order(super().get_latent_library_size, adata, indices, **kwargs)

    @torch.inference_mode()
    def _get_denoised_samples(
        self, adata=None, indices=None, n_samples=25, batch_size=64, rna_size_factor=1000, transform_batch=None
    ):
        """Denoised posterior predictive draws, shape ``(cells, features, n_samples)``.

        Two faults of the inherited helper are fixed: ``n_samples=1`` raised, and under
        the ambient models the protein draws kept ambient and nonspecific counts. They
        now draw the ``native`` part only.
        """
        # one draw gives 2-D tensors upstream, so draw at least two and cut
        draws = max(n_samples, 2)
        if self.module.protein_noise_model == "totalvi":
            upstream = super()._get_denoised_samples(
                adata=adata,
                indices=indices,
                n_samples=draws,
                batch_size=batch_size,
                rna_size_factor=rna_size_factor,
                transform_batch=transform_batch,
            )
            return upstream[:, :, :n_samples]

        adata = self._validate_anndata(adata)
        loader_indices, inverse = _loader_order(adata, indices)
        loader = self._make_data_loader(adata=adata, indices=loader_indices, batch_size=batch_size)
        chunks = []
        for tensors in loader:
            _, generative_outputs = self.module.forward(
                tensors,
                inference_kwargs={"n_samples": draws},
                generative_kwargs={"transform_batch": transform_batch},
                compute_loss=False,
            )
            px_, py_ = generative_outputs["px_"], generative_outputs["py_"]
            native = py_["native_mean"]
            rate = torch.cat((rna_size_factor * px_["scale"], native), dim=-1)
            dispersion = torch.cat((px_["r"].expand_as(px_["scale"]), py_["r"].expand_as(native)), dim=-1).expand_as(
                rate
            )
            # Gamma with mean `rate`; a rate of 0 (isotype controls) draws 0
            data = torch.distributions.Gamma(dispersion.cpu(), 1.0).sample() * (rate / dispersion).cpu()
            foreground = torch.distributions.Bernoulli(logits=-py_["mixing"]).sample().cpu()
            n_genes = px_["scale"].shape[-1]
            data[..., n_genes:] *= foreground
            chunks.append(np.transpose(data.numpy(), (1, 2, 0)))
        samples = np.concatenate(chunks, axis=0)[:, :, :n_samples]
        return samples if inverse is None else samples[inverse]

    def posterior_predictive_sample(self, adata=None, indices=None, **kwargs):
        """TOTALVI ``posterior_predictive_sample`` with rows in the requested order on backed data.

        Parameters
        ----------
        adata
            AnnData or MuData to use. Defaults to the object the model was set up with.
        indices
            Positions of the cells to use. Defaults to all cells.
        """
        return self._in_request_order(super().posterior_predictive_sample, adata, indices, **kwargs)

    @torch.inference_mode()
    def get_feature_correlation_matrix(
        self,
        adata=None,
        indices=None,
        n_draws: int = 10,
        batch_size: int = 64,
        library_size: int = 1000,
        transform_batch=None,
        correlation_type: Literal["spearman", "pearson"] = "spearman",
        log_transform: bool = False,
        silent: bool = True,
        max_gb: float | None = 4.0,
    ):
        """TOTALVI ``get_feature_correlation_matrix`` that samples from ``adata``.

        The scvi-tools 1.5.2 body (``scvi/model/_totalvi.py:1046-1131``) validates
        ``adata`` but calls ``_get_denoised_samples`` without it, so correlations always
        came from the training data. This copy passes ``adata`` through. With
        ``protein_noise_model="ambient_isotype"`` the isotype rows and columns are ``NaN``,
        because a control's mixing gate is not identified. The working memory grows with
        cells x ``n_draws`` x features; a call estimated above ``max_gb`` GiB raises before it
        allocates (``None`` turns the check off). See
        :meth:`scvi.model.TOTALVI.get_feature_correlation_matrix`.

        Parameters
        ----------
        adata
            AnnData or MuData to use. Defaults to the object the model was set up with.
        indices
            Positions of the cells to use. Defaults to all cells.
        n_draws
            Posterior draws per cell. The draws are pooled, not averaged.
        batch_size
            Cells per minibatch. It changes speed and memory only.
        library_size
            RNA total that decoded expression is scaled to.
        transform_batch
            Batch or batches to decode in. ``None`` uses each cell's own.
        correlation_type
            ``"spearman"`` or ``"pearson"``.
        log_transform
            Take logs of the denoised values first.
        silent
            Hide the progress bar.
        max_gb
            Raise when the estimated memory exceeds this many GiB. ``None`` turns the check off.
        """
        from collections.abc import Iterable

        import pandas as pd
        from scipy.stats import spearmanr
        from scvi.utils import track

        if correlation_type not in ("spearman", "pearson"):
            raise ValueError(f"correlation_type must be 'spearman' or 'pearson'; got {correlation_type!r}.")
        adata = self._validate_anndata(adata)
        adata_manager = self.get_anndata_manager(adata, required=True)
        if not isinstance(transform_batch, Iterable):
            transform_batch = [transform_batch]
        transform_batch = _get_batch_code_from_category(adata_manager, transform_batch)

        # Backed AnnData rejects repeated indices; load each cell once and expand back.
        loader_indices, inverse = _loader_order(adata, indices)
        n_cells = self._n_selected_cells(adata, indices)
        n_features = self.summary_stats.n_vars + self.summary_stats.n_proteins
        # Bytes per draw: the draws (4), their float64 copy (8) and, for Spearman, the ranks (8).
        self._check_output_size(
            float(n_cells) * n_draws * n_features * (20 if correlation_type == "spearman" else 12),
            max_gb,
            "The feature correlation matrix",
            "Pass a random subset of cells as indices, or a smaller n_draws.",
        )
        corr_mats = []
        for b in track(transform_batch, disable=silent):
            with _eval_mode(self.module):
                denoised_data = self._get_denoised_samples(
                    adata=adata,
                    n_samples=n_draws,
                    batch_size=batch_size,
                    rna_size_factor=library_size,
                    transform_batch=b,
                    indices=loader_indices,
                )
            if inverse is not None:
                denoised_data = denoised_data[inverse]
            # Stack the posterior samples as extra rows: (cells * samples, features).
            flattened = np.concatenate([denoised_data[:, :, i] for i in range(n_draws)], axis=0).astype(np.float64)
            if log_transform is True:
                # Upstream reads self.n_genes, which neither TOTALVI nor HDProVI defines.
                n_genes = self.summary_stats.n_vars
                flattened[:, :n_genes] = np.log(flattened[:, :n_genes] + 1e-8)
                flattened[:, n_genes:] = np.log1p(flattened[:, n_genes:])
            if correlation_type == "pearson":
                corr_matrix = np.corrcoef(flattened, rowvar=False)
            else:
                corr_matrix, _ = spearmanr(flattened, axis=0)
            corr_mats.append(corr_matrix)
        corr_matrix = np.mean(np.stack(corr_mats), axis=0)
        names = np.concatenate(
            [
                np.asarray(_get_var_names_from_manager(adata_manager)),
                self.protein_state_registry.column_names,
            ]
        )
        corr = pd.DataFrame(corr_matrix, index=names, columns=names)
        if self.module.protein_noise_model == "ambient_isotype" and self.isotype_names:
            # A control's sampled mixing gate is not identified, so its correlations are not either.
            is_iso = np.isin(np.asarray(names).astype(str), self.isotype_names)
            corr.iloc[is_iso, :] = np.nan
            corr.iloc[:, is_iso] = np.nan
        return corr

    def get_latent_representation(
        self,
        adata: AnnData | MuData | None = None,
        indices: npt.ArrayLike | None = None,
        give_mean: bool = True,
        batch_size: int | None = None,
        give_z: bool = False,
        **kwargs,
    ) -> npt.NDArray:
        """Compute the latent representation of the data.

        Parameters
        ----------
        adata
            AnnData object. Defaults to the object used to initialise the model.
        indices
            Indices of observations to use.
        give_mean
            If ``True``, uses the posterior mean of ``u`` as the query to
            :class:`~.EncoderUZ`.  When ``give_z=True`` and ``give_mean=True``,
            returns ``z_mean = z_base(u_mean) + eps(u_mean, d)``.
        batch_size
            Minibatch size.
        give_z
            If ``False`` (default, as in upstream MrVI), returns ``u``, the
            representation for cell maps and clustering. If ``True``, returns the
            sample-aware ``z = z_base + eps`` using the cell's actual donor index;
            ``z`` separates donors strongly and is meant for per-cell sample comparisons.
            Under the legacy default encoder, ``u`` is sample-conditioned; it
            is sample-blind only when explicitly configured as such.

        Returns
        -------
        If ``give_z=True``, an array of shape ``(n_obs, n_latent)``.
        If ``give_z=False``, an array of shape ``(n_obs, n_latent_u)``.

        Notes
        -----
        This method does **not** delegate to
        :meth:`super().get_latent_representation` for the ``give_z=True`` path.
        The base class returns ``qz.loc`` when ``give_mean=True``, and ``qz`` is
        the distribution over ``u`` — silently discarding the donor residual.
        Both paths are implemented manually to avoid this silent wrong-output bug.
        """
        if kwargs:
            raise TypeError(
                "HDProVI.get_latent_representation() got unsupported keyword "
                f"arguments {sorted(kwargs)}; mc_samples, return_dist and dataloader "
                "from the base class are not implemented."
            )
        self._check_if_trained(warn=False)
        adata = self._validate_anndata(adata)
        loader_indices, inverse = _loader_order(adata, indices)
        scdl = self._make_data_loader(adata=adata, indices=loader_indices, batch_size=batch_size)

        was_training = self.module.training
        self.module.eval()
        results = []
        try:
            for tensors in scdl:
                inf_inputs = self.module._get_inference_input(tensors)
                with torch.inference_mode():
                    out = self.module.inference(**inf_inputs)

                if not give_z:
                    # Return u (sample-conditioned base, posterior mean or sample)
                    rep = out["qz"].loc if give_mean else out["u"]
                else:
                    # give_z=True: return z = z_base + eps using real sample_index.
                    # When give_mean=False, out[Z_KEY] is already z_base + eps from
                    # the reparameterised sample.  When give_mean=True we re-run qz
                    # with u_mean so the returned z uses the posterior mean of u.
                    if give_mean:
                        sample_index = inf_inputs["sample_index"]
                        u_mean = out["qz"].loc
                        with torch.inference_mode():
                            if self.hierarchy_mode == "centered_v2":
                                _, _, _, z_all = self.module._all_sample_residuals(u_mean)
                                rep = self.module._gather_sample(
                                    z_all,
                                    sample_index,
                                )
                            else:
                                z_base, eps, _ = self.module.qz(
                                    u_mean,
                                    sample_index,
                                    deterministic=True,
                                )
                                rep = z_base + eps
                    else:
                        rep = out[MODULE_KEYS.Z_KEY]

                results.append(rep.detach().cpu().numpy())
        finally:
            self.module.train(was_training)
        latent = np.concatenate(results, axis=0)
        return latent if inverse is None else latent[inverse]

    def _validate_anndata(self, adata=None, copy_if_view: bool = True):
        """Validate ``adata`` after resetting its row positions in ``obs["_indices"]``.

        ``_indices`` is written once in ``setup_anndata``. A subset, reordered or
        concatenated copy keeps the parent's positions, which then index the wrong
        rows of ``adata.obs_names`` when cell names are attached to outputs.
        """
        if adata is not None and adata is not self.adata:
            # Same in-place view handling as the base class (raises if a view and
            # copy_if_view=False), so the caller's object is registered once.
            _check_if_view(adata, copy_if_view=copy_if_view)
            adata.obs["_indices"] = np.arange(adata.n_obs).astype(int)
            self._check_feature_names(adata)
            self._check_transfer_counts(adata)
            if self.get_anndata_manager(adata, required=False) is None:
                self._code_registered_ids(adata)
        else:
            if hasattr(self.adata, "mod"):
                self._check_modality_rows(self.adata)  # reordered in place after setup
            self._check_registered_protein_axis(self.adata)
        return super()._validate_anndata(adata, copy_if_view=copy_if_view)

    def _check_transfer_counts(self, adata) -> None:
        """Raise if the RNA or protein matrix of new data is not raw counts, as setup requires.

        A copy of registered data shares its scvi-tools registration, so every new matrix object is
        scanned once; later calls with the same object skip the scan.
        """
        setup_args = self.adata_manager.registry["setup_args"]
        checked = self.__dict__.setdefault("_count_checked_matrices", {})

        def validate_count_matrix(matrix, *, name):
            ref = checked.get(id(matrix))
            if ref is not None and ref() is matrix:
                return
            _validate_count_matrix(matrix, name=name)
            for key in [k for k, r in checked.items() if r() is None]:
                del checked[key]
            try:
                checked[id(matrix)] = weakref.ref(matrix)
            except TypeError:  # not weak-referenceable: scanned on every call
                pass

        if hasattr(adata, "mod"):
            modalities = setup_args.get("modalities") or {}
            for mod_arg, layer_arg, what in (
                ("rna_layer", "rna_layer", "RNA"),
                ("protein_layer", "protein_layer", "protein"),
            ):
                mod_name, layer = modalities.get(mod_arg), setup_args.get(layer_arg)
                if mod_name in adata.mod and (layer is None or layer in adata.mod[mod_name].layers):
                    mod = adata.mod[mod_name]
                    validate_count_matrix(
                        mod.X if layer is None else mod.layers[layer], name=f"mdata[{mod_name!r}] {what}"
                    )
            return
        layer = setup_args.get("layer")
        if layer is None or layer in adata.layers:
            name = "adata.X RNA" if layer is None else f"adata.layers[{layer!r}] RNA"
            validate_count_matrix(adata.X if layer is None else adata.layers[layer], name=name)
        key = setup_args.get("protein_expression_obsm_key")
        if key is not None and key in adata.obsm:
            validate_count_matrix(adata.obsm[key], name=f"adata.obsm[{key!r}] protein")

    def _code_registered_ids(self, adata) -> None:
        """Write sample and batch ids that match the registry only as strings (``5`` for ``"5"``) in registry form.

        A query model registers sample and batch ids as strings, so new data with numeric ids would fail.
        The column of ``adata`` is converted in place, with a warning; unknown ids are left for scvi-tools to refuse.
        """
        setup_args = self.adata_manager.registry["setup_args"]
        modalities = setup_args.get("modalities") or {}
        for arg_name, field in (("sample_key", REGISTRY_KEYS.SAMPLE_KEY), ("batch_key", REGISTRY_KEYS.BATCH_KEY)):
            col = setup_args.get(arg_name)
            if col is None:
                continue
            obs = adata.obs
            if hasattr(adata, "mod") and modalities.get(arg_name) in adata.mod:
                obs = adata.mod[modalities[arg_name]].obs
            if col not in obs.columns:
                continue
            mapping = list(self.adata_manager.get_state_registry(field).categorical_mapping)
            known = set(mapping)
            if all(v in known for v in pd.unique(obs[col].dropna())):
                continue
            matched, unseen, _ = _match_categories(obs[col], mapping)
            if unseen:
                continue
            present = {m for m in matched if m is not None}
            obs[col] = pd.Categorical(matched, categories=[c for c in mapping if c in present])
            warnings.warn(
                f"obs[{col!r}] holds ids the model registered in another form (for example {mapping[0]!r}); the "
                "column was converted in place to the registered form.",
                UserWarning,
                stacklevel=4,
            )

    def _check_registered_protein_axis(self, adata) -> None:
        """Raise if the protein columns of the training data were reordered in place after setup.

        The loader reads proteins by position, so a reordered axis would apply the isotype mask,
        ambient rates and output labels to the wrong proteins. Renamed proteins are accepted.
        """
        registered = [str(p) for p in self.adata_manager.get_state_registry(REGISTRY_KEYS.PROTEIN_EXP_KEY).column_names]
        setup_args = self.adata_manager.registry["setup_args"]
        if hasattr(adata, "mod"):
            prot_mod = (setup_args.get("modalities") or {}).get("protein_layer")
            current = list(adata.mod[prot_mod].var_names) if prot_mod in adata.mod else None
            where = f"mdata[{prot_mod!r}].var_names"
        else:
            key = setup_args.get("protein_expression_obsm_key")
            matrix = adata.obsm[key] if (key is not None and key in adata.obsm) else None
            names_key = setup_args.get("protein_names_uns_key")
            if isinstance(matrix, pd.DataFrame):
                current, where = list(matrix.columns), f"adata.obsm[{key!r}] columns"
            elif names_key is not None and names_key in adata.uns:
                current, where = list(adata.uns[names_key]), f"adata.uns[{names_key!r}]"
            else:
                current = None
        if current is None:
            return
        current = [str(p) for p in current]
        known = set(registered)
        if len(current) != len(registered) or any(
            c != r and c in known for c, r in zip(current, registered, strict=True)
        ):
            raise FeatureMismatchError(
                f"{where} no longer match the registered protein names and order: the proteins were reordered, "
                "added or removed in place after setup. Restore the registered order."
            )

    def _check_modality_rows(self, mdata) -> None:
        """Raise if a registered modality holds other cells, or another row order, than the MuData."""
        for mod_name in (self.adata_manager.registry["setup_args"].get("modalities") or {}).values():
            if mod_name in mdata.mod and not mdata.mod[mod_name].obs_names.equals(mdata.obs_names):
                raise ValueError(
                    f"MuData modality {mod_name!r} obs_names do not match mdata.obs_names in exact order; "
                    "align and reindex modalities to mdata.obs_names."
                )

    def _check_feature_names(self, adata) -> None:
        """Raise if RNA or protein names differ from the registered names and order.

        The decoder reads features by position, so an equal-width permutation gives a
        wrong latent without an error; scvi-tools only warns about RNA names on load.
        """
        setup_args = self.adata_manager.registry["setup_args"]
        registered_rna = self.adata_manager.get_state_registry(REGISTRY_KEYS.X_KEY).get("column_names")
        if hasattr(adata, "mod"):
            modalities = setup_args.get("modalities") or {}
            self._check_modality_rows(adata)
            rna_mod = modalities.get("rna_layer")
            prot_mod = modalities.get("protein_layer")
            if rna_mod in adata.mod and registered_rna is not None:
                if list(adata.mod[rna_mod].var_names) != list(registered_rna):
                    raise FeatureMismatchError(
                        f"mdata[{rna_mod!r}].var_names do not match the registered RNA names and order."
                    )
            if prot_mod in adata.mod:
                registered_prot = list(
                    self.adata_manager.get_state_registry(REGISTRY_KEYS.PROTEIN_EXP_KEY).column_names
                )
                if list(adata.mod[prot_mod].var_names) != registered_prot:
                    raise FeatureMismatchError(
                        f"mdata[{prot_mod!r}].var_names do not match the registered protein names and order."
                    )
            return

        if registered_rna is not None and list(adata.var_names) != list(registered_rna):
            raise FeatureMismatchError(
                "adata.var_names do not match the registered RNA names and order; "
                "subset and reorder the genes to the registry."
            )
        key = setup_args.get("protein_expression_obsm_key")
        matrix = adata.obsm[key] if (key is not None and key in adata.obsm) else None
        if isinstance(matrix, pd.DataFrame):
            registered = list(self.adata_manager.get_state_registry(REGISTRY_KEYS.PROTEIN_EXP_KEY).column_names)
            if list(matrix.columns) != registered:
                raise FeatureMismatchError(
                    f"adata.obsm['{key}'] columns do not match the registered protein names "
                    "and order; reorder the protein matrix to the registry."
                )
        self._check_protein_names(adata)

    def _check_protein_names(self, adata) -> None:
        """Raise if ``adata.uns`` protein names differ from the registered order.

        scvi-tools compares protein names only for a DataFrame in obsm. With a numpy
        matrix the names live in ``uns``, and a reordered axis would be read against the
        registered order without an error, on transfer and on ``load``.
        """
        names_key = self.adata_manager.registry["setup_args"].get("protein_names_uns_key")
        if names_key is None:
            return
        if names_key not in adata.uns:
            warnings.warn(
                f"adata.uns['{names_key}'] is missing, so the protein axis order cannot be "
                "checked against the registry (ad.concat drops uns by default).",
                UserWarning,
                stacklevel=3,
            )
            return
        registered = list(self.adata_manager.get_state_registry(REGISTRY_KEYS.PROTEIN_EXP_KEY).column_names)
        if list(adata.uns[names_key]) != registered:
            raise FeatureMismatchError(
                f"adata.uns['{names_key}'] does not match the registered protein names "
                "and order; reorder the protein matrix to the registry."
            )

    def _admissibility_rows(self, admissibility, cell_names) -> np.ndarray:
        """Boolean ``(n_cell, n_sample)`` support rows, aligned by cell and sample name."""
        if not isinstance(admissibility, xr.DataArray) or set(admissibility.dims) != {
            "cell_name",
            "sample",
        }:
            raise ValueError("admissibility must be an xarray.DataArray over (cell_name, sample).")
        if admissibility.dtype != bool:
            raise ValueError("admissibility must be boolean.")
        for dim in ("cell_name", "sample"):
            if admissibility.indexes[dim].has_duplicates:
                raise ValueError(f"admissibility has duplicate {dim} labels.")
        missing_cells = np.setdiff1d(np.asarray(cell_names), admissibility["cell_name"].values)
        missing_samples = np.setdiff1d(np.asarray(self.sample_order), admissibility["sample"].values)
        if missing_cells.size or missing_samples.size:
            raise ValueError(
                "admissibility must cover every requested cell and registered sample; "
                f"missing {missing_cells.size} cell(s) and samples {missing_samples.tolist()}."
            )
        return (
            admissibility.sel(cell_name=list(cell_names), sample=list(self.sample_order))
            .transpose("cell_name", "sample")
            .values
        )
