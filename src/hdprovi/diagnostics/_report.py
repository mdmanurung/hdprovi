"""Unified diagnostic report data structures and orchestrator for HDProVI v2.0."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import pandas as pd

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from anndata import AnnData

    from hdprovi.model._hdprovi import HDProVI

Severity = Literal["OK", "WARN", "FAIL"]
Scope = Literal["global", "protein", "sample", "latent"]


@dataclass(frozen=True)
class DiagnosticThresholds:
    """Configurable thresholds for the HDProVI v2.0 executable diagnostics suite.

    ``donor_leakage_acc_u_warn`` has a chance-adjusted floor: the leakage flag uses
    ``max(donor_leakage_acc_u_warn, chance + 0.5 * (1 - chance))`` with ``chance = 1 / n_samples``,
    so a value below that floor has no effect. The flag's ``threshold`` reports the value used.
    """

    # Protein collapse & signal
    min_raw_mean_for_collapse: float = 0.5
    switched_off_fg_p95: float = 0.10
    rare_marker_fg_p995: float = 0.50
    switched_off_native_fraction: float = 0.05
    low_signal_native_fraction: float = 0.15
    model_collapse_fail_fraction: float = 0.25

    # Ambient & isotype calibration
    isotype_native_leak_tol: float = 1e-3
    isotype_drift_log2_warn: float = 2.0
    ambient_dominance_warn: float = 0.85
    ambient_drift_log2_warn: float = 1.5
    ambient_order_min_spearman: float = 0.10
    ambient_order_warn_spearman: float = 0.20
    ambient_collapse_min_fraction: float = 0.05

    # RNA-protein marker concordance
    concordance_drop_tol: float = 0.15
    min_concordance_rho: float = 0.15

    # Latent disentanglement & residual collapse
    residual_collapse_fail: float = 1e-3
    residual_collapse_warn: float = 1e-2
    donor_leakage_acc_u_warn: float = 0.50
    donor_leakage_ratio_warn: float = 0.70

    # Donor PPC & specificity
    ppc_min_corr_warn: float = 0.50
    ppc_specificity_min_margin: float = 0.0
    ppc_min_cells_per_stratum: int = 5

    # Cross-seed stability
    seed_protein_spearman_warn: float = 0.85
    seed_knn_overlap_warn: float = 0.50


@dataclass(frozen=True)
class DiagnosticFlag:
    """One structured diagnostic finding emitted by a check."""

    code: str
    severity: Severity
    scope: Scope
    target: str | None
    message: str
    value: float | None = None
    threshold: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize this flag to a plain JSON-safe dictionary."""
        return asdict(self)


@dataclass
class DiagnosticReport:
    """Unified diagnostic report aggregating flags, per-feature/latent tables, and summary metrics.

    Parameters
    ----------
    flags
        Structured :class:`~hdprovi.DiagnosticFlag` findings emitted by diagnostic checks.
    tables
        Per-feature, per-sample, or latent summary tables keyed by check name.
    metrics
        Scalar summary metrics aggregated across checks.
    thresholds
        :class:`~hdprovi.DiagnosticThresholds` instance used to evaluate the flags.
    """

    flags: list[DiagnosticFlag] = field(default_factory=list)
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    thresholds: DiagnosticThresholds = field(default_factory=DiagnosticThresholds)

    @staticmethod
    def _protein_flag_target(flag: DiagnosticFlag) -> str | None:
        if flag.target is None:
            return None
        if flag.code == "MARKER_CONCORDANCE_DROP" and ":" in flag.target:
            return flag.target.rsplit(":", 1)[0]
        return flag.target

    def _evaluated_proteins(self) -> list[str]:
        collapse = self.tables.get("protein_collapse")
        if collapse is not None and len(collapse):
            if "status" in collapse.columns:
                return [str(p) for p, st in collapse["status"].items() if st != "UNMEASURED"]
            return [str(p) for p in collapse.index]
        amb_cal = self.tables.get("ambient_calibration")
        if amb_cal is not None and len(amb_cal):
            if "role" in amb_cal.columns:
                return [str(p) for p, role in amb_cal["role"].items() if role == "target"]
            return [str(p) for p in amb_cal.index]
        conc = self.tables.get("rna_protein_concordance")
        if conc is not None and len(conc):
            return [str(p) for p in conc.index]
        return []

    def _n_measured_proteins(self) -> int:
        collapse = self.tables.get("protein_collapse")
        if collapse is not None and len(collapse):
            if "status" in collapse.columns:
                return int((collapse["status"] != "UNMEASURED").sum())
            return int(len(collapse))
        n_measured = self.metrics.get("n_proteins_measured")
        if isinstance(n_measured, (int, float)) and n_measured > 0:
            return int(n_measured)
        n_checked = self.metrics.get("n_proteins_checked")
        if isinstance(n_checked, (int, float)) and n_checked > 0:
            return int(n_checked)
        return 0

    @property
    def switched_off_proteins(self) -> list[str]:
        """Names of proteins flagged with ``PROTEIN_SWITCHED_OFF``."""
        return sorted(
            {flag.target for flag in self.flags if flag.code == "PROTEIN_SWITCHED_OFF" and flag.target is not None}
        )

    @property
    def flagged_proteins(self) -> list[str]:
        """Sorted names of proteins with any ``WARN`` or ``FAIL`` protein-scoped flag."""
        flagged: set[str] = set()
        for flag in self.flags:
            if flag.scope == "protein" and flag.severity in ("WARN", "FAIL"):
                target = self._protein_flag_target(flag)
                if target is not None:
                    flagged.add(target)
        return sorted(flagged)

    @property
    def passing_proteins(self) -> list[str]:
        """Sorted names of evaluated proteins with no ``WARN`` or ``FAIL`` protein-scoped flag."""
        evaluated = self._evaluated_proteins()
        if not evaluated:
            return []
        return sorted(set(evaluated) - set(self.flagged_proteins))

    @property
    def model_status(self) -> Severity:
        """Global model health status (``'OK'``, ``'WARN'``, or ``'FAIL'``).

        Separates global model failures (latent, ambient, isotype, or numerical
        failures, as well as widespread protein collapse affecting at least
        ``thresholds.model_collapse_fail_fraction`` of measured proteins) from
        isolated per-protein collapse flags, which yield ``'WARN'`` at the model
        level while naming the affected proteins in :attr:`flagged_proteins` and
        :attr:`switched_off_proteins`.
        """
        if any(flag.severity == "FAIL" and flag.code != "PROTEIN_SWITCHED_OFF" for flag in self.flags):
            return "FAIL"

        switched = self.switched_off_proteins
        if switched:
            n_measured = self._n_measured_proteins()
            if n_measured <= 0:
                return "FAIL"
            if (len(switched) / n_measured) >= self.thresholds.model_collapse_fail_fraction:
                return "FAIL"
            return "WARN"

        if self.has_warnings:
            return "WARN"
        return "OK"

    @property
    def has_failures(self) -> bool:
        """Return ``True`` if any diagnostic flag has severity ``'FAIL'``."""
        return any(flag.severity == "FAIL" for flag in self.flags)

    @property
    def has_warnings(self) -> bool:
        """Return ``True`` if any diagnostic flag has severity ``'WARN'``."""
        return any(flag.severity == "WARN" for flag in self.flags)

    def flags_frame(self) -> pd.DataFrame:
        """Return all flags as a tidy ``DataFrame``."""
        cols = ["code", "severity", "scope", "target", "value", "threshold", "message"]
        if not self.flags:
            return pd.DataFrame(columns=cols)
        return pd.DataFrame([f.to_dict() for f in self.flags])[cols]

    def to_dict(self) -> dict[str, Any]:
        """Serialize the report to a strict JSON-compatible plain dictionary."""
        import math

        import numpy as np

        def _sanitize(obj: Any) -> Any:
            if isinstance(obj, np.generic):
                obj = obj.item()
            if isinstance(obj, float):
                return None if not math.isfinite(obj) else obj
            if isinstance(obj, dict):
                return {str(k): _sanitize(v) for k, v in obj.items()}
            if isinstance(obj, (list, tuple)):
                return [_sanitize(v) for v in obj]
            return obj

        return _sanitize(
            {
                "model_status": self.model_status,
                "has_failures": self.has_failures,
                "has_warnings": self.has_warnings,
                "flagged_proteins": self.flagged_proteins,
                "passing_proteins": self.passing_proteins,
                "switched_off_proteins": self.switched_off_proteins,
                "metrics": dict(self.metrics),
                "thresholds": asdict(self.thresholds),
                "flags": [f.to_dict() for f in self.flags],
                "tables": {k: v.to_dict(orient="index") for k, v in self.tables.items()},
            }
        )

    def to_markdown(self) -> str:
        """Render a concise, human-readable Markdown summary of the report."""
        n_fail = sum(f.severity == "FAIL" for f in self.flags)
        n_warn = sum(f.severity == "WARN" for f in self.flags)
        n_ok = sum(f.severity == "OK" for f in self.flags)
        lines = [
            "# HDProVI Diagnostic Report",
            "",
            f"- **Model status:** {self.model_status} ({n_fail} FAIL, {n_warn} WARN, {n_ok} OK)",
            f"- **Flagged proteins:** {', '.join(self.flagged_proteins) or 'None'}",
            f"- **Switched-off proteins:** {', '.join(self.switched_off_proteins) or 'None'}",
        ]
        if self.metrics:
            lines.extend(["", "## Key Metrics", ""])
            for key, val in sorted(self.metrics.items()):
                if isinstance(val, float):
                    lines.append(f"- `{key}`: `{val:.4f}`")
                else:
                    lines.append(f"- `{key}`: `{val}`")
        if self.flags:
            lines.extend(
                [
                    "",
                    "## Flags",
                    "",
                    "| Severity | Code | Scope | Target | Value | Threshold | Message |",
                    "|---|---|---|---|---|---|---|",
                ]
            )
            for flag in self.flags:
                val_s = "" if flag.value is None else f"{flag.value:.4g}"
                thr_s = "" if flag.threshold is None else f"{flag.threshold:.4g}"
                tgt_s = "" if flag.target is None else str(flag.target)
                lines.append(
                    f"| {flag.severity} | `{flag.code}` | {flag.scope} | {tgt_s} | {val_s} | {thr_s} | {flag.message} |"
                )
        return "\n".join(lines) + "\n"

    def plot(self, *, save_path: str | None = None) -> Any:
        """Render a diagnostic summary figure (requires optional ``matplotlib``).

        Parameters
        ----------
        save_path
            Optional filesystem path where the rendered figure is saved.
        """
        from ._plots import plot_diagnostic_report

        return plot_diagnostic_report(self, save_path=save_path)

    def plot_decontamination(
        self,
        *,
        pct_diff_threshold: float = 25.0,
        num_features: int | None = None,
        label: bool = True,
        save_path: str | None = None,
    ) -> Any:
        """Render the pre/post decontamination scatter plot from ``tables['protein_feature_diff']``.

        Parameters
        ----------
        pct_diff_threshold
            Minimum percent-removed threshold for highlighting and labeling proteins.
        num_features
            Optional cap on the number of top-shifted proteins labeled on the plot.
        label
            Whether to annotate highlighted proteins with their names.
        save_path
            Optional filesystem path where the rendered figure is saved.
        """
        from ._plots import plot_decontamination_diff

        feat = self.tables.get("protein_feature_diff")
        if feat is None or len(feat) == 0:
            raise ValueError("DiagnosticReport does not contain a non-empty 'protein_feature_diff' table.")
        return plot_decontamination_diff(
            feat,
            pct_diff_threshold=pct_diff_threshold,
            num_features=num_features,
            label=label,
            save_path=save_path,
        )


def run_diagnostics(
    model: HDProVI,
    adata: AnnData | Any | None = None,
    *,
    cell_type_key: str | None = None,
    marker_pairs: Mapping[str, str] | None = None,
    seed_results: Mapping[Any, Any] | Sequence[Any] | None = None,
    thresholds: DiagnosticThresholds | None = None,
    n_draws: int = 10,
    batch_size: int = 256,
    include_ppc: bool = True,
) -> DiagnosticReport:
    """Run the unified HDProVI v2.0 diagnostic suite and return a :class:`~hdprovi.DiagnosticReport`.

    Parameters
    ----------
    model
        A trained :class:`~hdprovi.HDProVI` instance.
    adata
        Optional AnnData or MuData (defaults to ``model.adata``).
    cell_type_key
        Optional obs column used for silhouette and group-level donor PPC diagnostics.
    marker_pairs
        Optional mapping ``{protein_name: gene_name}`` for RNA-protein concordance checks.
    seed_results
        Optional multi-seed results (embeddings, decompositions, or ``xarray.Dataset`` objects)
        for cross-seed stability checks.
    thresholds
        Optional :class:`~hdprovi.DiagnosticThresholds` overriding defaults.
    n_draws
        Posterior MC draws for protein decomposition and PPC checks.
    batch_size
        Minibatch size for evaluation loaders.
    include_ppc
        Whether to run donor posterior predictive checks (default ``True``).

    Returns
    -------
    :class:`~hdprovi.DiagnosticReport`
        Aggregated report with flags, tables, and summary metrics.
    """
    from ._latent import check_donor_ppc, check_latent_disentanglement, check_seed_stability
    from ._protein import (
        check_ambient_isotype_calibration,
        check_protein_collapse,
        check_rna_protein_concordance,
        protein_cell_diff,
        protein_feature_diff,
        summarize_cell_diff_by_sample,
    )

    thr = DiagnosticThresholds() if thresholds is None else thresholds
    target = model.adata if adata is None else adata

    # Compute protein noise decomposition once (with isotypes retained) and reuse across all checks.
    full_decomp = model.get_protein_noise_decomposition(
        target,
        n_draws=n_draws,
        batch_size=batch_size,
        impute_unmeasured=False,
        drop_isotypes=False,
    )
    isotype_set = {str(x) for x in (getattr(model, "isotype_names", None) or ())}
    if isotype_set:
        target_cols = [c for c in full_decomp["native"].columns if str(c) not in isotype_set]
        decomp = {k: df[target_cols] for k, df in full_decomp.items()}
    else:
        decomp = full_decomp

    flags: list[DiagnosticFlag] = []
    tables: dict[str, pd.DataFrame] = {}
    metrics: dict[str, Any] = {
        "protein_noise_model": getattr(model.module, "protein_noise_model", "totalvi"),
        "n_samples": int(len(model.sample_order)),
        "n_cells": int(target.n_obs),
    }

    p_collapse = check_protein_collapse(
        model, target, decomp=decomp, thresholds=thr, n_draws=n_draws, batch_size=batch_size
    )
    flags.extend(p_collapse.flags)
    tables.update(p_collapse.tables)
    metrics.update(p_collapse.metrics)

    p_cal = check_ambient_isotype_calibration(
        model, target, decomp=full_decomp, thresholds=thr, n_draws=n_draws, batch_size=batch_size
    )
    flags.extend(p_cal.flags)
    tables.update(p_cal.tables)
    metrics.update(p_cal.metrics)

    # Pre/post decontamination diff tables (scCustomize-style feature & per-sample summaries)
    feat_diff = protein_feature_diff(model, target, decomp=decomp, n_draws=n_draws, batch_size=batch_size)
    cell_diff = protein_cell_diff(model, target, decomp=decomp, n_draws=n_draws, batch_size=batch_size)
    sample_diff = summarize_cell_diff_by_sample(model, cell_diff, target)
    tables["protein_feature_diff"] = feat_diff
    tables["protein_cell_diff_by_sample"] = sample_diff
    if len(feat_diff) and feat_diff["pct_diff"].notna().any():
        metrics["median_feature_pct_diff"] = float(feat_diff["pct_diff"].median())
    if len(cell_diff) and cell_diff["pct_adt_removed"].notna().any():
        metrics["median_cell_pct_adt_removed"] = float(cell_diff["pct_adt_removed"].median())

    if marker_pairs:
        p_conc = check_rna_protein_concordance(
            model,
            target,
            marker_pairs=marker_pairs,
            decomp=decomp,
            thresholds=thr,
            n_draws=n_draws,
            batch_size=batch_size,
        )
        flags.extend(p_conc.flags)
        tables.update(p_conc.tables)
        metrics.update(p_conc.metrics)

    l_dis = check_latent_disentanglement(
        model,
        target,
        cell_type_key=cell_type_key,
        thresholds=thr,
        batch_size=batch_size,
    )
    flags.extend(l_dis.flags)
    tables.update(l_dis.tables)
    metrics.update(l_dis.metrics)

    if include_ppc:
        ppc = check_donor_ppc(
            model,
            target,
            group_key=cell_type_key,
            decomp=decomp,
            n_draws=n_draws,
            batch_size=batch_size,
            thresholds=thr,
        )
        flags.extend(ppc.flags)
        tables.update(ppc.tables)
        metrics.update(ppc.metrics)

    if seed_results is not None:
        stab = check_seed_stability(seed_results, thresholds=thr)
        flags.extend(stab.flags)
        tables.update(stab.tables)
        metrics.update(stab.metrics)

    return DiagnosticReport(flags=flags, tables=tables, metrics=metrics, thresholds=thr)
