"""Protein noise decomposition, gating, diagnostics, and OOD methods for :class:`~hdprovi.HDProVI`."""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from scvi import REGISTRY_KEYS

from hdprovi._contracts import _as_dense_block

from ._cohort import _as_indices, _loader_order
from ._io_mixin import _eval_mode

if TYPE_CHECKING:
    from typing import Literal

    import numpy.typing as npt
    from anndata import AnnData
    from mudata import MuData

    from hdprovi.diagnostics._report import DiagnosticReport


class _DiagnosticsMixin:
    """Internal mixin providing protein noise decomposition, gating, and diagnostic methods."""

    def get_query_ood_diagnostics(
        self,
        adata: AnnData | MuData | None = None,
        *,
        k: int = 15,
        batch_size: int = 256,
    ) -> pd.DataFrame:
        """Score query cells for out-of-distribution shift against reference ``u`` space.

        Computes kNN distance from each query cell in ``u`` to the reference ``u`` manifold
        (when available from :meth:`load_query_data`), flags cells exceeding the reference
        95th-percentile threshold as ``is_ood``, and adds ``distance_ratio``
        (``knn_distance_to_ref / ref_threshold``) plus ``support_tier`` (``"in_support"``,
        ``"moderate_shift"``, ``"severe_ood"`` at ``distance_ratio > 1.5``) to distinguish
        mild cross-study protocol shift from true out-of-distribution cells.

        Parameters
        ----------
        adata
            The query cells. Defaults to the object the model was set up with.
        k
            Number of nearest neighbours.
        batch_size
            Cells per minibatch. It changes speed and memory only.
        """
        from sklearn.neighbors import NearestNeighbors

        if isinstance(k, bool) or int(k) < 1:
            raise ValueError(f"k must be a positive integer; got {k!r}.")
        quantile = 0.95
        severe_ratio = 1.5

        self._check_if_trained(warn=False)
        target = self._validate_anndata(adata)
        if target.n_obs == 0:
            return pd.DataFrame(
                columns=["knn_distance_to_ref", "ref_threshold", "distance_ratio", "is_ood", "support_tier"],
                index=target.obs_names,
            )
        u_query = self.get_latent_representation(target, give_mean=True, give_z=False, batch_size=batch_size)
        ref_u = self._ref_u_posterior_loc
        if ref_u is None:
            raise ValueError(
                "The reference cells' u is unknown, so query cells cannot be compared with the reference. It is "
                "kept by train(), and by load() when the data are the training cells. A folder saved by 1.0.0 or an "
                "early 2.0.0 build does not record those cells: load its own saved AnnData (save_anndata=True) or "
                "train the reference again. A checkpoint written during training holds no u either: load it with "
                "the training data."
            )
        if ref_u.shape[0] < 2:
            raise ValueError(
                f"Reference u has {ref_u.shape[0]} cell(s); at least 2 reference cells are required for kNN OOD thresholds."
            )
        k_eff = min(int(k), max(ref_u.shape[0] - 1, 1))
        nn = NearestNeighbors(n_neighbors=k_eff + 1, metric="euclidean").fit(ref_u)
        ref_dists = nn.kneighbors(ref_u, return_distance=True)[0][:, 1:].mean(axis=1)
        threshold = float(np.quantile(ref_dists, float(quantile)))
        eff_threshold = max(threshold, 1e-12)
        q_dists = nn.kneighbors(u_query, n_neighbors=k_eff, return_distance=True)[0].mean(axis=1)
        dist_ratio = q_dists / eff_threshold
        is_ood = q_dists > eff_threshold
        tiers = np.where(
            ~is_ood,
            "in_support",
            np.where(dist_ratio <= float(severe_ratio), "moderate_shift", "severe_ood"),
        )
        return pd.DataFrame(
            {
                "knn_distance_to_ref": q_dists,
                "ref_threshold": threshold,
                "distance_ratio": dist_ratio,
                "is_ood": is_ood,
                "support_tier": tiers,
            },
            index=target.obs_names,
        )

    def _isotype_nan(self, values, protein_list=None):
        """Set isotype control columns to NaN in ``ambient_isotype`` mode."""
        if self.module.protein_noise_model != "ambient_isotype" or not self.isotype_names or values is None:
            return values
        names = np.asarray(self.adata_manager.get_state_registry(REGISTRY_KEYS.PROTEIN_EXP_KEY).column_names)
        if protein_list is not None:
            names = names[np.isin(names, list(protein_list))]
        is_iso = np.isin(names.astype(str), self.isotype_names)
        if hasattr(values, "iloc"):
            values = values.astype(float)
            values.loc[:, is_iso] = np.nan
        else:
            values = np.array(values, dtype=float)
            # Sample stacks are (cells, proteins, samples); the protein axis is 1.
            values[:, is_iso] = np.nan
        return values

    def _protein_available(self, adata, indices) -> np.ndarray | None:
        """Measured proteins per requested cell, ``(cells, proteins)`` bool in request order.

        Combines both panel/batch-level masks (``module.protein_batch_mask``) and
        sample-level measurement masks (``module.sample_protein_mask``). Returns ``None``
        when every protein is measured in every cell.
        """
        idx = _as_indices(adata, indices)
        manager = self.get_anndata_manager(adata)
        available: np.ndarray | None = None

        table = self.module.protein_batch_mask
        if table is not None:
            codes = np.asarray(manager.get_from_registry(self.module.panel_key)).reshape(-1).astype(int)
            flat = {str(k): np.asarray(v, dtype=bool).reshape(-1) for k, v in table.items()}
            n_prot = int(getattr(self.module, "n_input_proteins", 0))
            if n_prot == 0 and flat:
                n_prot = int(next(iter(flat.values())).size)
            default_row = np.ones(n_prot, dtype=bool)
            available = np.stack([flat.get(str(code), default_row) for code in codes[idx]])

        sp_mask = getattr(self.module, "sample_protein_mask", None)
        if sp_mask is not None and not bool(sp_mask.all().item()):
            sample_codes = np.asarray(manager.get_from_registry(REGISTRY_KEYS.SAMPLE_KEY)).reshape(-1).astype(int)
            sp_np = sp_mask.detach().cpu().numpy().astype(bool)
            n_sp = sp_np.shape[0]
            default_sp = np.ones(sp_np.shape[1], dtype=bool)
            sel_codes = sample_codes[idx]
            if np.all((sel_codes >= 0) & (sel_codes < n_sp)):
                sample_avail = sp_np[sel_codes]
            else:
                sample_avail = np.stack([sp_np[c] if 0 <= c < n_sp else default_sp for c in sel_codes])
            available = sample_avail if available is None else (available & sample_avail)
        return available

    def _unavailable_nan(self, values, adata, indices, protein_list=None):
        """Set proteins not measured in a cell's panel to NaN (``values`` in request order)."""
        available = self._protein_available(adata, indices)
        if available is None or values is None:
            return values
        if protein_list is not None:
            names = np.asarray(self.adata_manager.get_state_registry(REGISTRY_KEYS.PROTEIN_EXP_KEY).column_names)
            available = available[:, np.isin(names, list(protein_list))]
        if hasattr(values, "iloc"):
            return values.astype(float).where(available)
        values = np.asarray(values, dtype=float)
        # Sample stacks are (cells, proteins, samples); the protein axis is 1.
        return np.where(available[..., None] if values.ndim == 3 else available, values, np.nan)

    @torch.inference_mode()
    def get_protein_noise_decomposition(
        self,
        adata: AnnData | MuData | None = None,
        indices: npt.ArrayLike | None = None,
        n_draws: int = 25,
        batch_size: int = 256,
        *,
        size_factor: Literal[None, "total_adt"] = None,
        impute_unmeasured: bool = False,
        drop_isotypes: bool = True,
        quantiles: Sequence[float] | None = None,
        random_state: int | None = None,
    ) -> dict[str, pd.DataFrame]:
        """Expected protein components on the raw count scale plus Bayes posterior positivity.

        Returns DataFrames ``native``, ``native_posterior``, ``ambient``, ``nonspecific``,
        ``observed``, ``foreground_probability``, and ``positive_probability`` (cells x proteins),
        each averaged over ``n_draws`` posterior draws. ``native_posterior`` uses the conjugate
        Gamma-Poisson foreground posterior conditioned on observed counts ``y`` and
        ``positive_probability`` is the robust Bayes posterior responsibility
        ``P(fg | y, z, c, h)`` with a 1% heavy-tailed aggregate-contaminant mixture weight.
        Isotype controls are dropped from the protein columns unless ``drop_isotypes=False``. Unmeasured proteins are
        ``NaN`` when ``impute_unmeasured=False`` (and ``positive_probability`` is always
        ``NaN`` on unmeasured or flat proteins).

        With ``quantiles`` (levels in (0, 1)), the result also holds ``native_count_q<level>``:
        quantiles of per-cell native counts drawn by splitting the observed count, from this
        fit only (see :func:`hdprovi.protein_native_intervals`, which pools training seeds).
        One fit's interval is much narrower than the error of the native/ambient split, so use
        several seeds and :func:`hdprovi.calibrate_protein_intervals` before reading it as an
        uncertainty. Use ``n_draws >= 100`` for 95% intervals.

        Parameters
        ----------
        adata
            AnnData or MuData to use. Defaults to the object the model was set up with.
        indices
            Positions of the cells to use. Defaults to all cells.
        n_draws
            Posterior draws averaged per cell.
        batch_size
            Cells per minibatch. It changes speed and memory only.
        size_factor
            ``"total_adt"`` divides the count outputs by each cell's protein total over the median total.
        impute_unmeasured
            Return the model's prediction for proteins a sample did not measure. By default they are ``NaN``.
        drop_isotypes
            Leave out the isotype controls.
        quantiles
            Levels in (0, 1) for per-cell intervals of native counts.
        random_state
            Optional seed for posterior draws (and interval splits when ``quantiles`` is set).
            ``None`` uses the active PyTorch RNG state.
        """
        self._check_if_trained(warn=False)
        if isinstance(n_draws, bool) or not isinstance(n_draws, (int, np.integer)) or n_draws < 1:
            raise ValueError(f"n_draws must be an integer >= 1; got {n_draws!r}.")
        if size_factor not in (None, "total_adt"):
            raise ValueError(f"size_factor must be None or 'total_adt'; got {size_factor!r}.")
        if random_state is not None and (
            isinstance(random_state, (bool, np.bool_)) or not isinstance(random_state, (int, np.integer))
        ):
            raise ValueError(f"random_state must be an integer or None; got {random_state!r}.")
        if quantiles is not None:
            from ._protein_intervals import MIN_INTERVAL_DRAWS

            if n_draws < MIN_INTERVAL_DRAWS:
                warnings.warn(
                    f"n_draws={n_draws} gives noisy interval tails; use n_draws >= {MIN_INTERVAL_DRAWS} for 95% intervals.",
                    UserWarning,
                    stacklevel=2,
                )
        return self._protein_decomposition(
            adata,
            indices,
            n_draws,
            batch_size,
            size_factor=size_factor,
            impute_unmeasured=impute_unmeasured,
            drop_isotypes=drop_isotypes,
            native_posterior_mode="gamma_poisson",
            outlier_bg_prob=0.01,
            quantiles=quantiles,
            random_state=random_state,
        )

    @torch.inference_mode()
    def gate_proteins(
        self,
        adata: AnnData | MuData | None = None,
        *,
        indices: npt.ArrayLike | None = None,
        threshold: float = 0.5,
        min_native_counts: float = 0.0,
        min_fold_over_background: float | None = None,
        n_draws: int = 25,
        batch_size: int = 256,
    ) -> pd.DataFrame:
        """Call binary protein positivity from Bayes posterior ``positive_probability >= threshold``.

        Optionally compounds the posterior probability check with biological effect-size guards
        (``min_native_counts`` on ``native_posterior`` and/or ``min_fold_over_background`` on
        ``(native_posterior + background) / background``) to suppress off-lineage and unstained
        trace-excess false positives. Returns a ``DataFrame`` with pandas nullable ``"boolean"``
        dtype so unmeasured or flat proteins remain ``pd.NA``.

        Parameters
        ----------
        adata
            AnnData or MuData to use. Defaults to the object the model was set up with.
        indices
            Positions of the cells to use. Defaults to all cells.
        threshold
            Smallest ``positive_probability`` at which a cell is called positive.
        min_native_counts
            A positive call also needs at least this many native counts.
        min_fold_over_background
            A positive call also needs this ratio of native plus background to background. ``None`` skips the
            rule.
        n_draws
            Posterior draws averaged per cell.
        batch_size
            Cells per minibatch. It changes speed and memory only.
        """
        if isinstance(threshold, bool) or not np.isfinite(threshold) or not (0.0 <= float(threshold) <= 1.0):
            raise ValueError(f"threshold must lie in [0, 1]; got {threshold!r}.")
        if isinstance(min_native_counts, bool) or not np.isfinite(min_native_counts) or float(min_native_counts) < 0.0:
            raise ValueError(f"min_native_counts must be finite and >= 0; got {min_native_counts!r}.")
        if min_fold_over_background is not None and (
            isinstance(min_fold_over_background, bool)
            or not np.isfinite(min_fold_over_background)
            or float(min_fold_over_background) <= 0.0
        ):
            raise ValueError(
                f"min_fold_over_background must be finite and > 0 when set; got {min_fold_over_background!r}."
            )
        decomp = self.get_protein_noise_decomposition(
            adata=adata,
            indices=indices,
            n_draws=n_draws,
            batch_size=batch_size,
        )
        pos_prob = decomp["positive_probability"]
        arr = pos_prob.to_numpy(dtype=np.float64)
        valid = np.isfinite(arr)
        passed = valid & (arr >= float(threshold))
        nat_df = decomp.get("native_posterior", decomp["native"])
        nat_arr = nat_df[pos_prob.columns].to_numpy(dtype=np.float64)
        if float(min_native_counts) > 0.0:
            nat_ok = np.isfinite(nat_arr)
            valid = valid & nat_ok
            passed = passed & nat_ok & (nat_arr >= float(min_native_counts))
        if min_fold_over_background is not None:
            bg_arr = decomp["ambient"][pos_prob.columns].to_numpy(dtype=np.float64) + decomp["nonspecific"][
                pos_prob.columns
            ].to_numpy(dtype=np.float64)
            bg_ok = np.isfinite(nat_arr) & np.isfinite(bg_arr)
            valid = valid & bg_ok
            with np.errstate(divide="ignore", invalid="ignore"):
                fold = np.where(bg_ok, (nat_arr + bg_arr) / np.fmax(bg_arr, 1e-6), np.nan)
            passed = passed & bg_ok & (fold >= float(min_fold_over_background))
        passed_t = np.ascontiguousarray(passed.T, dtype=np.bool_)
        missing_t = np.ascontiguousarray((~valid).T, dtype=np.bool_)
        cols = {col: pd.arrays.BooleanArray(passed_t[j], missing_t[j]) for j, col in enumerate(pos_prob.columns)}
        return pd.DataFrame(cols, index=pos_prob.index)

    def run_diagnostics(
        self,
        adata: AnnData | MuData | None = None,
        *,
        cell_type_key: str | None = None,
        marker_pairs: Mapping[str, str] | None = None,
        seed_results: Mapping[Any, Any] | Sequence[Any] | None = None,
        thresholds: Any | None = None,
        n_draws: int = 10,
        batch_size: int = 256,
        include_ppc: bool = True,
    ) -> DiagnosticReport:
        """Run the unified HDProVI v2.0 diagnostic suite and return a :class:`~hdprovi.DiagnosticReport`.

        Parameters
        ----------
        adata
            AnnData or MuData to use. Defaults to the object the model was set up with.
        cell_type_key
            Column of ``adata.obs`` with cell types, for the per-type checks.
        marker_pairs
            Mapping of protein name to gene name for the RNA agreement check.
        seed_results
            Results of several training seeds, for the stability check.
        thresholds
            Limits for the flags. ``None`` uses the defaults of
            :class:`~hdprovi.DiagnosticThresholds`.
        n_draws
            Posterior draws averaged per cell.
        batch_size
            Cells per minibatch. It changes speed and memory only.
        include_ppc
            Compare simulated donor averages with the data.
        """
        from hdprovi.diagnostics import run_diagnostics as _run_diagnostics

        self._check_if_trained(warn=False)
        return _run_diagnostics(
            self,
            adata=adata,
            cell_type_key=cell_type_key,
            marker_pairs=marker_pairs,
            seed_results=seed_results,
            thresholds=thresholds,
            n_draws=n_draws,
            batch_size=batch_size,
            include_ppc=include_ppc,
        )

    def add_decontamination_diff(
        self,
        adata: AnnData | MuData | None = None,
        *,
        threshold: float = 0.5,
        min_native_counts: float = 0.0,
        min_fold_over_background: float | None = None,
        raw_min_count: float = 1.0,
        inplace: bool = True,
        key_prefix: str = "hdprovi_",
        n_draws: int = 10,
        batch_size: int = 256,
    ) -> pd.DataFrame:
        """Compute per-cell pre/post decontamination diffs and optionally store them in ``adata.obs``.

        Analogous to ``scCustomize::Add_CellBender_Diff`` with explicit ambient vs.
        nonspecific attribution and partial-panel/RNA-only masking.

        Parameters
        ----------
        adata
            AnnData or MuData to use. Defaults to the object the model was set up with.
        threshold
            Smallest ``positive_probability`` at which a cell is called positive.
        min_native_counts
            A positive call also needs at least this many native counts.
        min_fold_over_background
            A positive call also needs this ratio of native plus background to background. ``None`` skips the
            rule.
        raw_min_count
            Smallest raw count at which a protein counts as detected before denoising.
        inplace
            Write the columns into ``adata.obs``.
        key_prefix
            Prefix of those column names.
        n_draws
            Posterior draws averaged per cell.
        batch_size
            Cells per minibatch. It changes speed and memory only.
        """
        from hdprovi.diagnostics import protein_cell_diff

        self._check_if_trained(warn=False)
        return protein_cell_diff(
            self,
            adata=adata,
            threshold=threshold,
            min_native_counts=min_native_counts,
            min_fold_over_background=min_fold_over_background,
            raw_min_count=raw_min_count,
            inplace=inplace,
            key_prefix=key_prefix,
            n_draws=n_draws,
            batch_size=batch_size,
        )

    def get_decontamination_diff(
        self,
        adata: AnnData | MuData | None = None,
        *,
        group_key: str | None = None,
        threshold: float = 0.5,
        min_native_counts: float = 0.0,
        min_fold_over_background: float | None = None,
        raw_min_count: float = 1.0,
        n_draws: int = 10,
        batch_size: int = 256,
    ) -> dict[str, pd.DataFrame]:
        """Return pre/post decontamination diff tables at cell, sample, and feature levels.

        Returns a dictionary with keys ``"cell_diff"``, ``"feature_diff"``, and
        ``"sample_summary"`` computed from a single posterior noise decomposition pass.

        Parameters
        ----------
        adata
            AnnData or MuData to use. Defaults to the object the model was set up with.
        group_key
            Column of ``adata.obs`` to split the per-protein table by.
        threshold
            Smallest ``positive_probability`` at which a cell is called positive.
        min_native_counts
            A positive call also needs at least this many native counts.
        min_fold_over_background
            A positive call also needs this ratio of native plus background to background. ``None`` skips the
            rule.
        raw_min_count
            Smallest raw count at which a protein counts as detected before denoising.
        n_draws
            Posterior draws averaged per cell.
        batch_size
            Cells per minibatch. It changes speed and memory only.
        """
        from hdprovi.diagnostics import protein_cell_diff, protein_feature_diff, summarize_cell_diff_by_sample

        self._check_if_trained(warn=False)
        target = self.adata if adata is None else adata
        decomp = self.get_protein_noise_decomposition(
            target, n_draws=n_draws, batch_size=batch_size, impute_unmeasured=False
        )
        cell_df = protein_cell_diff(
            self,
            target,
            decomp=decomp,
            threshold=threshold,
            min_native_counts=min_native_counts,
            min_fold_over_background=min_fold_over_background,
            raw_min_count=raw_min_count,
            inplace=False,
            n_draws=n_draws,
            batch_size=batch_size,
        )
        feat_df = protein_feature_diff(
            self,
            target,
            decomp=decomp,
            group_key=group_key,
            threshold=threshold,
            min_native_counts=min_native_counts,
            min_fold_over_background=min_fold_over_background,
            raw_min_count=raw_min_count,
            n_draws=n_draws,
            batch_size=batch_size,
        )
        sample_df = summarize_cell_diff_by_sample(self, cell_df, target)
        return {
            "cell_diff": cell_df,
            "feature_diff": feat_df,
            "sample_summary": sample_df,
        }

    @torch.inference_mode()
    def _protein_decomposition(
        self,
        adata,
        indices,
        n_draws,
        batch_size,
        drop_isotypes=True,
        size_factor=None,
        impute_unmeasured=False,
        native_posterior_mode: str = "gamma_poisson",
        outlier_bg_prob: float = 0.01,
        quantiles: Sequence[float] | None = None,
        random_state: int | None = None,
    ) -> dict[str, pd.DataFrame]:
        """Body of :meth:`get_protein_noise_decomposition`, without the trained-model check."""
        from contextlib import nullcontext

        if random_state is not None and (
            isinstance(random_state, (bool, np.bool_)) or not isinstance(random_state, (int, np.integer))
        ):
            raise ValueError(f"random_state must be an integer or None; got {random_state!r}.")
        qs: tuple[float, ...] | None = None
        if quantiles is not None:
            from ._protein_intervals import _check_quantiles, _native_count_draws_from_generative

            qs = _check_quantiles(quantiles)
        adata = self._validate_anndata(adata)
        indices = _as_indices(adata, indices)
        # Backed AnnData loads each cell once in ascending order; ``inverse`` maps the
        # loaded rows back to the request order.
        loader_indices, inverse = _loader_order(adata, indices)
        names = np.asarray(self.adata_manager.get_state_registry(REGISTRY_KEYS.PROTEIN_EXP_KEY).column_names)
        keep = np.ones(names.size, dtype=bool)
        if drop_isotypes and getattr(self, "isotype_names", None):
            # self.isotype_names holds str names; registry names keep their dtype.
            keep = ~np.isin(names.astype(str), self.isotype_names)
        loader = self._make_data_loader(adata=adata, indices=loader_indices, batch_size=batch_size)
        chunks: dict[str, list] = {}
        cuda_ids = [self.module.device.index or 0] if self.module.device.type == "cuda" else []
        rng_ctx = torch.random.fork_rng(devices=cuda_ids) if random_state is not None else nullcontext()
        with _eval_mode(self.module), rng_ctx:
            if random_state is not None:
                torch.manual_seed(int(random_state))
            if qs is None:
                for tensors in loader:
                    out = self.module.protein_components(
                        tensors,
                        n_samples=n_draws,
                        native_posterior_mode=native_posterior_mode,
                        outlier_bg_prob=outlier_bg_prob,
                    )
                    for key, value in out.items():
                        chunks.setdefault(key, []).append(value.cpu().numpy())
            else:
                gen_seed = (
                    int(random_state) if random_state is not None else int(torch.randint(0, 2**31 - 1, (1,)).item())
                )
                generator = torch.Generator().manual_seed(gen_seed)
                for tensors in loader:
                    tensors_dev = {
                        k: v.to(self.module.device) if isinstance(v, torch.Tensor) else v for k, v in tensors.items()
                    }
                    inf_out = self.module.inference(
                        **self.module._get_inference_input(tensors_dev), n_samples=int(n_draws)
                    )
                    with self.module._skip_rna_decoder():
                        gen_out = self.module.generative(**self.module._get_generative_input(tensors_dev, inf_out))
                    out = self.module._protein_components_from_generative(
                        tensors_dev,
                        gen_out,
                        n_samples=int(n_draws),
                        native_posterior_mode=native_posterior_mode,
                        outlier_bg_prob=outlier_bg_prob,
                    )
                    for key, value in out.items():
                        chunks.setdefault(key, []).append(value.cpu().numpy())
                    draws = _native_count_draws_from_generative(
                        self.module,
                        tensors_dev,
                        gen_out,
                        int(n_draws),
                        generator,
                        native_posterior_mode=native_posterior_mode,
                        outlier_bg_prob=outlier_bg_prob,
                        estimand="count",
                    ).numpy()
                    for q, q_arr in zip(qs, np.quantile(draws, qs, axis=0), strict=True):
                        chunks.setdefault(f"native_count_q{q:g}", []).append(np.asarray(q_arr, dtype=np.float32))
        index = adata.obs_names[indices]
        available = self._protein_available(adata, indices)
        result = {}
        for key, parts in chunks.items():
            values = np.concatenate(parts)
            if inverse is not None:
                values = values[inverse]
            if available is not None and (
                not impute_unmeasured
                or key in ("positive_probability", "native_posterior")
                or key.startswith("native_count_")
            ):
                values = np.where(available, values, np.nan)
            df = pd.DataFrame(values[:, keep], index=index, columns=names[keep])
            if key.startswith("native_count_"):
                df.attrs["estimand"] = "count"
            result[key] = df
        if size_factor == "total_adt":
            factor = self._protein_size_factor(adata)[indices]
            if (factor == 0).any():
                raise ValueError(
                    f"size_factor='total_adt': {int((factor == 0).sum())} requested cells have a raw protein total of 0."
                )
            for key in tuple(result):
                if key in ("native", "native_posterior", "ambient", "nonspecific", "observed") or key.startswith(
                    "native_count_"
                ):
                    scaled = result[key].div(factor, axis=0)
                    if key.startswith("native_count_"):
                        scaled.attrs["estimand"] = "normalized_count"
                    result[key] = scaled
        return result

    def _protein_size_factor(self, adata) -> np.ndarray:
        """Per-cell raw protein total over its median across cells with measured proteins, in ``adata`` order."""
        # The registered protein field, as the model trains on it; rows follow adata.obs_names.
        manager = self.get_anndata_manager(adata)
        counts = manager.get_from_registry(REGISTRY_KEYS.PROTEIN_EXP_KEY)
        counts = _as_dense_block(counts, dtype=float)
        available = self._protein_available(adata, np.arange(adata.n_obs))
        if available is not None:
            counts_measured = np.where(available, counts, 0.0)
            has_measured = available.any(axis=1)
        else:
            counts_measured = counts
            has_measured = np.ones(adata.n_obs, dtype=bool)
        total = counts_measured.sum(axis=1)
        if not has_measured.any():
            raise ValueError('size_factor="total_adt" requires at least one cell with measured proteins.')
        # Compute median over cells with measured proteins (excluding RNA-only cells, keeping zero-count stained cells).
        median = float(np.median(total[has_measured]))
        if median <= 0.0:
            raise ValueError('size_factor="total_adt" needs a positive median total ADT count; the median is 0.')
        return total / median

    def get_protein_foreground_probability(self, adata=None, indices=None, **kwargs):
        """TOTALVI ``get_protein_foreground_probability`` in request order; isotype columns are ``NaN``.

        Rows come back in the requested order on backed AnnData. With
        ``protein_noise_model="ambient_isotype"`` the loss is the same for any mixing logit of
        an isotype control, so its foreground probability is not identified. Those columns are
        ``NaN``, as in :meth:`get_protein_noise_decomposition`. Proteins not measured in a
        cell's batch or panel are ``NaN`` in every mode. Pass
        arguments after ``indices`` by keyword. See
        :meth:`scvi.model.TOTALVI.get_protein_foreground_probability`.

        Parameters
        ----------
        adata
            AnnData or MuData to use. Defaults to the object the model was set up with.
        indices
            Positions of the cells to use. Defaults to all cells.
        """
        self._check_if_trained(warn=True)
        val_target = self._validate_anndata(adata)
        resolved_idx = _as_indices(val_target, indices)
        protein_list = kwargs.get("protein_list")
        wants_frame = not kwargs.get("return_numpy")
        # Upstream indexes a tuple with a list when it builds a DataFrame for a protein subset,
        # so ask for arrays and label them here.
        with _eval_mode(self.module):  # upstream leaves dropout and BatchNorm as the caller set them
            out = self._in_request_order(
                super().get_protein_foreground_probability, val_target, resolved_idx, **{**kwargs, "return_numpy": True}
            )
        if wants_frame and out.ndim == 2:
            names = np.asarray(self.protein_state_registry.column_names)
            if protein_list is not None:
                names = names[np.isin(names, list(protein_list))]
            rows = val_target.obs_names[resolved_idx]
            out = pd.DataFrame(out, index=rows, columns=names)
        # Zero known unstained control rows before masking isotypes / unmeasured proteins.
        mgr = self.get_anndata_manager(val_target, required=True)
        if "unstained_mask" in mgr.data_registry:
            unst_all = np.asarray(mgr.get_from_registry("unstained_mask"), dtype=np.float32).reshape(-1) > 0.5
            unst_rows = unst_all[resolved_idx]
            if unst_rows.any():
                if isinstance(out, pd.DataFrame):
                    out = out.copy()
                    out.iloc[unst_rows, :] = 0.0
                else:
                    out = np.asarray(out).copy()
                    out[unst_rows, ...] = 0.0
        out = self._isotype_nan(out, protein_list)
        return self._unavailable_nan(out, val_target, resolved_idx, protein_list)

    @torch.inference_mode()
    def get_protein_background_mean(self, adata=None, indices=None, batch_size=None, n_draws: int = 25):
        """Efficiency-scaled protein background rate of each cell, averaged over ``n_draws`` posterior draws.

        The inherited method returns the unscaled rate of a single draw. Proteins not measured
        in a cell's batch/panel or sample are returned as ``NaN``.

        Parameters
        ----------
        adata
            AnnData to use. Defaults to the training data.
        indices
            Cells to use, as positions in ``adata``. ``None`` uses all cells.
        batch_size
            Minibatch size. ``None`` uses the scvi-tools default.
        n_draws
            Number of posterior draws to average.

        Returns
        -------
        :class:`numpy.ndarray`
            Background rate of each cell and protein, shape ``(n_cells, n_proteins)``, in
            request order (also on backed AnnData).
        """
        self._check_if_trained(warn=False)
        if isinstance(n_draws, bool) or not isinstance(n_draws, (int, np.integer)) or n_draws < 1:
            raise ValueError(f"n_draws must be a positive integer; got {n_draws!r}.")
        adata = self._validate_anndata(adata)
        resolved_idx = _as_indices(adata, indices)
        loader_indices, inverse = _loader_order(adata, resolved_idx)
        loader = self._make_data_loader(adata=adata, indices=loader_indices, batch_size=batch_size)
        means = []
        n_samples = int(n_draws)
        with _eval_mode(self.module), self.module._skip_rna_decoder():
            for tensors in loader:
                _, generative_outputs = self.module.forward(
                    tensors,
                    inference_kwargs={"n_samples": n_samples},
                    compute_loss=False,
                )
                rate_back = generative_outputs["py_norm_"]["rate_back"]
                if rate_back.ndim == 3:
                    rate_back = rate_back.mean(dim=0)
                means.append(rate_back.cpu().numpy())
        means = np.concatenate(means)
        if inverse is not None:
            means = means[inverse]
        return self._unavailable_nan(means, adata, resolved_idx)

    def get_rna_dispersion_diagnostics(
        self,
        adata: AnnData | MuData | None = None,
        *,
        layer: str | None = None,
        min_mean: float = 0.05,
    ) -> pd.DataFrame:
        """Summarize fitted cell-level RNA NB dispersion ``theta`` as a heterogeneity/bimodality diagnostic.

        In ``HDProVI``, each gene's learned Negative Binomial inverse dispersion ``theta_cell``
        (``exp(px_r)`` plus any configured ``rna_dispersion_floor``) captures residual
        cell-to-cell variance not explained by ``z`` — making low ``theta_cell`` (high
        ``overdispersion = 1 / theta_cell``) a high-sensitivity detector of bimodal,
        bursty, or sub-state-variable genes and quantifying Gamma-Poisson posterior shrinkage
        (``shrinkage_weight = mean_count / (mean_count + theta_cell)``). The lowest 10%
        of ``theta_cell`` among expressed genes are flagged as ``high_heterogeneity_flag=True``.

        .. warning::
            **Do NOT plug cell-level ``theta_cell`` into donor-level pseudobulk DE**
            (such as ``edgeR::glmFit(..., dispersion = 1 / theta_cell)`` or
            ``1 / (K * theta_cell)``). Cell-level ``theta_cell`` measures residual within-state
            cell variance and omits donor-to-donor biological variance; substituting it into
            pseudobulk DE causes severe Type-I error inflation (``90%–100%`` of null splits
            producing false discoveries). Always let ``edgeR`` QL or ``PyDESeq2`` estimate
            donor-level dispersion from sample replicates.

        Parameters
        ----------
        adata
            AnnData or MuData used to compute per-gene ``mean_count``. Defaults to the object
            the model was set up with.
        layer
            Optional RNA layer name for computing ``mean_count``; ``None`` uses the registered
            RNA count matrix.
        min_mean
            Minimum mean raw count per cell for a gene to receive a ``bimodality_score`` and
            be eligible for ``high_heterogeneity_flag`` (default ``0.05``).

        Returns
        -------
        :class:`pandas.DataFrame`
            DataFrame indexed by gene name with columns ``theta_cell``, ``overdispersion``,
            ``mean_count``, ``shrinkage_weight``, ``bimodality_score`` (percentile rank in
            ``[0, 1]`` of ``overdispersion`` among genes with ``mean_count >= min_mean``,
            higher = more bimodal/heterogeneous), and ``high_heterogeneity_flag`` (bool).
        """
        from hdprovi._scvi_compat import _get_var_names_from_manager

        self._check_if_trained(warn=False)
        if isinstance(min_mean, bool) or not np.isfinite(min_mean) or float(min_mean) < 0.0:
            raise ValueError(f"min_mean must be finite and >= 0; got {min_mean!r}.")
        heterogeneity_quantile = 0.10

        target = self._validate_anndata(adata)
        manager = self.get_anndata_manager(target)
        genes = [str(g) for g in _get_var_names_from_manager(manager)]

        px_r_param = getattr(self.module, "px_r", None)
        if not isinstance(px_r_param, torch.Tensor):
            raise ValueError(
                "get_rna_dispersion_diagnostics requires a static gene-level dispersion parameter "
                "(gene_dispersion='gene' or 'gene-batch'); this model has no module.px_r tensor."
            )
        px_r_np = px_r_param.detach().cpu().numpy().astype(np.float64)
        theta_raw = np.exp(px_r_np)
        rna_floor = getattr(self.module, "rna_dispersion_floor", None)
        if rna_floor is not None:
            theta_raw = theta_raw + float(rna_floor)
        if theta_raw.ndim == 2:
            # gene-batch dispersion has shape (n_genes, n_batch): summarize across batches by median
            theta_cell = np.median(theta_raw, axis=1)
        else:
            theta_cell = theta_raw.reshape(-1)
        theta_cell = np.maximum(theta_cell, 1e-12)

        if layer is None:
            x_mat = manager.get_from_registry(REGISTRY_KEYS.X_KEY)
        else:
            rna_ad = (
                target.mod[manager.registry["setup_args"]["modalities"]["rna_layer"]]
                if hasattr(target, "mod")
                else target
            )
            x_mat = rna_ad.layers[layer]
        n_obs_x = int(x_mat.shape[0])
        if n_obs_x == 0:
            mean_count = np.zeros(len(genes), dtype=np.float64)
        elif isinstance(x_mat, np.ndarray) or sp.issparse(x_mat):
            mean_count = np.asarray(x_mat.mean(axis=0), dtype=np.float64).ravel()
        else:
            col_sum = np.zeros(len(genes), dtype=np.float64)
            chunk_sz = 4096
            for start in range(0, n_obs_x, chunk_sz):
                blk = x_mat[start : min(start + chunk_sz, n_obs_x)]
                if sp.issparse(blk):
                    col_sum += np.asarray(blk.sum(axis=0), dtype=np.float64).ravel()
                else:
                    col_sum += np.asarray(blk, dtype=np.float64).sum(axis=0).ravel()
            mean_count = col_sum / float(n_obs_x)

        overdisp = 1.0 / theta_cell
        shrinkage_weight = mean_count / np.maximum(mean_count + theta_cell, 1e-12)
        expressed = mean_count >= float(min_mean)
        bimodality_score = np.full(len(genes), np.nan, dtype=np.float64)
        high_het = np.zeros(len(genes), dtype=bool)
        min_overdispersion_floor = 0.1
        if expressed.any():
            ranks = pd.Series(overdisp[expressed]).rank(method="average", pct=True).to_numpy(dtype=np.float64)
            bimodality_score[expressed] = ranks
            cutoff = float(np.quantile(theta_cell[expressed], float(heterogeneity_quantile)))
            high_het[expressed] = (theta_cell[expressed] <= cutoff) & (overdisp[expressed] >= min_overdispersion_floor)

        return pd.DataFrame(
            {
                "theta_cell": theta_cell,
                "overdispersion": overdisp,
                "mean_count": mean_count,
                "shrinkage_weight": shrinkage_weight,
                "bimodality_score": bimodality_score,
                "high_heterogeneity_flag": high_het,
            },
            index=pd.Index(genes, name="gene"),
        )
