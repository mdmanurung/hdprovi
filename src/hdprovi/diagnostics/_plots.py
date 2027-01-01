"""Optional lazy matplotlib plotting helpers for HDProVI diagnostic reports."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pandas as pd

    from ._report import DiagnosticReport


def _require_pyplot() -> Any:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "Diagnostic plotting requires matplotlib; install it with `pip install matplotlib` "
            'or the optional extra `pip install "hdprovi[plots] @ git+https://github.com/mdmanurung/hdprovi.git"`.'
        ) from exc
    return plt


def plot_diagnostic_report(
    report: DiagnosticReport,
    *,
    save_path: str | None = None,
) -> Any:
    """Plot a concise multi-panel summary of a :class:`~hdprovi.DiagnosticReport`.

    Imports ``matplotlib`` lazily so core ``hdprovi`` stays free of plotting dependencies.
    The figure grows by 0.2 in per protein above 15, so every protein label stays readable.

    Parameters
    ----------
    report
        Output of :meth:`~hdprovi.HDProVI.run_diagnostics`.
    save_path
        File to save the figure to.
    """
    plt = _require_pyplot()

    collapse = report.tables.get("protein_collapse")
    n_rows = 0 if collapse is None else len(collapse)
    fig_height = min(40.0, max(4.0, 1.0 + 0.2 * n_rows))
    fig, axes = plt.subplots(1, 2, figsize=(10, fig_height))

    ax_prot, ax_ppc = axes
    if collapse is not None and len(collapse) and "native_fraction" in collapse.columns:
        vals = collapse["native_fraction"].fillna(0.0)
        colors = [
            "#d62728"
            if s == "FAIL"
            else ("#ff7f0e" if s == "WARN" else ("#7f7f7f" if s == "UNMEASURED" else "#2ca02c"))
            for s in collapse.get("status", ["OK"] * len(vals))
        ]
        ax_prot.barh(list(vals.index), vals.to_numpy(), color=colors)
        ax_prot.axvline(report.thresholds.switched_off_native_fraction, color="#d62728", linestyle="--", lw=1)
        ax_prot.set_xlabel("Native protein share")
        ax_prot.set_title("Protein signal health")
    else:
        ax_prot.text(0.5, 0.5, "No protein_collapse table", ha="center", va="center")
        ax_prot.set_axis_off()

    ppc = report.tables.get("donor_ppc")
    if ppc is not None and len(ppc) and {"observed_mean", "predicted_mean"}.issubset(ppc.columns):
        obs_vals = ppc["observed_mean"].to_numpy(dtype=np.float64)
        pred_vals = ppc["predicted_mean"].to_numpy(dtype=np.float64)
        fin = np.isfinite(obs_vals) & np.isfinite(pred_vals)
        obs_fin = np.clip(obs_vals[fin], 0.0, None)
        pred_fin = np.clip(pred_vals[fin], 0.0, None)
        ax_ppc.scatter(obs_fin, pred_fin, s=14, alpha=0.7)
        finite_vals = np.concatenate([obs_fin, pred_fin])
        lim = float(max(np.max(finite_vals), 1.0)) if finite_vals.size else 1.0
        ax_ppc.plot([0, lim], [0, lim], color="black", linestyle="--", lw=1)
        ax_ppc.set_xscale("symlog", linthresh=1.0)
        ax_ppc.set_yscale("symlog", linthresh=1.0)
        ax_ppc.set_xlabel("Observed mean (symlog)")
        ax_ppc.set_ylabel("Predicted mean (symlog)")
        ax_ppc.set_title("Donor PPC")
    else:
        ax_ppc.text(0.5, 0.5, "No donor_ppc table", ha="center", va="center")
        ax_ppc.set_axis_off()

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_decontamination_diff(
    feature_diff: pd.DataFrame,
    cell_diff: pd.DataFrame | None = None,
    *,
    sample_ids: Sequence[Any] | None = None,
    pct_diff_threshold: float = 25.0,
    num_features: int | None = None,
    label: bool = True,
    max_labels: int | None = 25,
    save_path: str | None = None,
) -> Any:
    """Plot pre- vs. post-denoising protein counts (analog of ``scCustomize::CellBender_Diff_Plot``).

    Panel A plots ``log1p(raw_sum)`` against ``log1p(native_sum)`` with the identity
    line and highlights proteins whose ``pct_diff`` exceeds ``pct_diff_threshold``
    (or the top ``num_features`` proteins by ``pct_diff``). When ``cell_diff`` is
    provided, Panel B shows the cell-level ``pct_adt_removed`` distribution
    (per sample if ``sample_ids`` is given, otherwise overall).

    Parameters
    ----------
    feature_diff
        Output of :func:`~hdprovi.diagnostics.protein_feature_diff` (unstratified).
    cell_diff
        Optional output of :func:`~hdprovi.diagnostics.protein_cell_diff`.
    sample_ids
        Optional per-cell sample labels aligned to ``cell_diff`` for per-sample boxplots.
    pct_diff_threshold
        Minimum ``pct_diff`` (%) to highlight and label a protein (default ``25.0``).
    num_features
        If set, highlight the top ``num_features`` proteins by ``pct_diff`` instead of
        applying ``pct_diff_threshold``.
    label
        Whether to annotate highlighted proteins on Panel A (default ``True``).
    max_labels
        Maximum number of highlighted points to annotate when ``label=True``, ranked
        by ``pct_diff`` (default ``25``; pass ``None`` to label all highlighted points).
    save_path
        Optional path to save the figure at 150 dpi.

    Returns
    -------
    :class:`matplotlib.figure.Figure`
    """
    plt = _require_pyplot()

    required_cols = {"raw_sum", "native_sum", "pct_diff"}
    if not required_cols.issubset(feature_diff.columns):
        missing = sorted(required_cols - set(feature_diff.columns))
        raise ValueError(f"feature_diff is missing required column(s): {missing}.")

    has_panel_b = cell_diff is not None and "pct_adt_removed" in cell_diff.columns
    if has_panel_b:
        fig, (ax_feat, ax_cell) = plt.subplots(1, 2, figsize=(12, 5))
    else:
        fig, ax_feat = plt.subplots(1, 1, figsize=(6.5, 5.5))
        ax_cell = None

    raw_col = feature_diff["raw_sum"].to_numpy(dtype=np.float64)
    nat_col = feature_diff["native_sum"].to_numpy(dtype=np.float64)
    finite_xy = np.isfinite(raw_col) & np.isfinite(nat_col)
    df = feature_diff.loc[finite_xy].copy()
    names = df["protein"].astype(str).tolist() if "protein" in df.columns else [str(i) for i in df.index]
    x_vals = np.log1p(np.clip(df["raw_sum"].to_numpy(dtype=np.float64), 0.0, None))
    y_vals = np.log1p(np.clip(df["native_sum"].to_numpy(dtype=np.float64), 0.0, None))
    pct_vals = df["pct_diff"].to_numpy(dtype=np.float64)

    if num_features is not None:
        if (
            isinstance(num_features, (bool, np.bool_))
            or not isinstance(num_features, (int, np.integer))
            or int(num_features) < 0
        ):
            raise ValueError(f"num_features must be a non-negative integer; got {num_features!r}.")
        finite_pct_idx = np.flatnonzero(np.isfinite(pct_vals))
        order = finite_pct_idx[np.argsort(pct_vals[finite_pct_idx])[::-1]]
        highlight = np.zeros(len(df), dtype=bool)
        highlight[order[: int(num_features)]] = True
    else:
        highlight = np.isfinite(pct_vals) & (pct_vals >= float(pct_diff_threshold))

    ax_feat.scatter(
        x_vals[~highlight],
        y_vals[~highlight],
        s=32,
        alpha=0.75,
        color="#4c78a8",
        label=f"< {pct_diff_threshold:.0f}% removed" if num_features is None else "Other proteins",
    )
    ax_feat.scatter(
        x_vals[highlight],
        y_vals[highlight],
        s=44,
        alpha=0.9,
        color="#e45756",
        label=(f">= {pct_diff_threshold:.0f}% removed" if num_features is None else f"Top {int(num_features)} removed"),
    )

    if len(x_vals):
        lo = float(min(np.min(x_vals), np.min(y_vals)))
        hi = float(max(np.max(x_vals), np.max(y_vals), lo + 1.0))
        ax_feat.plot([lo, hi], [lo, hi], color="black", linestyle="--", lw=1.0, alpha=0.7)

    if label:
        label_idx = np.flatnonzero(highlight)
        if max_labels is not None and len(label_idx) > int(max_labels):
            top_order = np.argsort(np.where(np.isfinite(pct_vals[label_idx]), pct_vals[label_idx], -np.inf))[::-1]
            label_idx = label_idx[top_order[: max(int(max_labels), 0)]]
        for idx_pt in label_idx:
            ax_feat.annotate(
                names[idx_pt],
                (x_vals[idx_pt], y_vals[idx_pt]),
                xytext=(4, 4),
                textcoords="offset points",
                fontsize=8,
                color="#222222",
            )

    ax_feat.set_xlabel("log1p(Raw ADT sum)")
    ax_feat.set_ylabel("log1p(Denoised native ADT sum)")
    ax_feat.set_title("Pre vs. Post Decontamination (Feature Sums)")
    ax_feat.legend(frameon=False, loc="upper left")

    if ax_cell is not None and cell_diff is not None:
        pct_cell = cell_diff["pct_adt_removed"].to_numpy(dtype=np.float64)
        valid = np.isfinite(pct_cell)
        if sample_ids is not None:
            if len(sample_ids) != len(cell_diff):
                raise ValueError(
                    f"sample_ids length ({len(sample_ids)}) must match cell_diff length ({len(cell_diff)})."
                )
            s_arr = np.asarray([str(s) for s in sample_ids])
            unique_s = list(dict.fromkeys(s_arr[valid]))
            groups = [pct_cell[valid & (s_arr == s)] for s in unique_s]
            if groups:
                ax_cell.boxplot(groups, showfliers=False)
                ax_cell.set_xticks(range(1, len(unique_s) + 1))
                ax_cell.set_xticklabels(unique_s, rotation=45, ha="right")
            ax_cell.set_xlabel("Sample")
            ax_cell.set_ylabel("% ADT counts removed per cell")
            ax_cell.set_title("Per-Sample Decontamination Distribution")
            ax_cell.axhline(0.0, color="black", linestyle="--", lw=0.8, alpha=0.6)
        else:
            if valid.any():
                ax_cell.hist(pct_cell[valid], bins=30, color="#4c78a8", alpha=0.8)
            ax_cell.set_xlabel("% ADT counts removed per cell")
            ax_cell.set_ylabel("Cells")
            ax_cell.set_title("Cell-Level Decontamination Distribution")
            ax_cell.axvline(0.0, color="black", linestyle="--", lw=0.8, alpha=0.6)

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_latent_dimension_stats(
    stats_df: pd.DataFrame,
    *,
    remove_vanished: bool = False,
    save_path: str | None = None,
) -> Any:
    """Plot DRVI latent-dimension activity, posterior collapse, and donor-variance share.

    Renders a 2x2 diagnostic panel ordered by dimension rank:
    (1) ``reconstruction_effect`` (or ``variance`` for MLP models),
    (2) ``max_value`` with the vanished/collapse threshold dashed line,
    (3) ``std`` and ``mean`` activation envelope, and
    (4) HDProVI ``donor_var_fraction`` (``eps_var / (z_base_var + eps_var)``).

    Parameters
    ----------
    stats_df
        DataFrame returned by :meth:`~hdprovi.HDProVI.get_latent_dimension_stats`.
    remove_vanished
        If ``True``, omit dimensions flagged ``vanished=True``.
    save_path
        Optional path to save the figure at 150 dpi.

    Returns
    -------
    :class:`matplotlib.figure.Figure`
    """
    plt = _require_pyplot()

    required = {"order", "max_value", "std", "mean", "vanished"}
    if not required.issubset(stats_df.columns):
        missing = sorted(required - set(stats_df.columns))
        raise ValueError(f"stats_df is missing required column(s): {missing}.")

    df = stats_df.sort_values("order", kind="mergesort").copy()
    if remove_vanished:
        df = df.loc[~df["vanished"].to_numpy(dtype=bool)]

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    if df.empty:
        for ax in axes.ravel():
            ax.text(0.5, 0.5, "No active dimensions", ha="center", va="center")
            ax.set_axis_off()
        fig.tight_layout()
        if save_path is not None:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
        return fig

    x = np.arange(1, len(df) + 1)
    van = df["vanished"].to_numpy(dtype=bool)
    colors = np.where(van, "#9e9e9e", "#2b6cb0")

    # Panel 1: reconstruction_effect (or variance fallback)
    ax0 = axes[0, 0]
    has_recon = "reconstruction_effect" in df.columns and df["reconstruction_effect"].notna().any()
    y0 = (
        df["reconstruction_effect"].to_numpy(dtype=np.float64)
        if has_recon
        else df["variance"].to_numpy(dtype=np.float64)
    )
    ax0.plot(x, y0, color="#a0aec0", lw=1.0, zorder=1)
    ax0.scatter(x[~van], y0[~van], s=28, color="#2b6cb0", label="Active", zorder=2)
    if van.any():
        ax0.scatter(x[van], y0[van], s=28, color="#9e9e9e", marker="x", label="Vanished", zorder=2)
    ax0.set_xlabel("Dimension rank")
    ax0.set_ylabel("Reconstruction effect" if has_recon else "Latent variance")
    ax0.set_title("Ranked Split Activity")
    ax0.legend(frameon=False, loc="upper right")

    # Panel 2: max |z| vs vanished threshold
    ax1 = axes[0, 1]
    y1 = df["max_value"].to_numpy(dtype=np.float64)
    ax1.bar(x, y1, color=colors, width=0.75)
    v_thr = stats_df.attrs.get("vanished_threshold", 0.5)
    ax1.axhline(float(v_thr), color="#d62728", linestyle="--", lw=1.0, label=f"vanished < {float(v_thr):.2f}")
    ax1.set_xlabel("Dimension rank")
    ax1.set_ylabel("max(|z|)")
    ax1.set_title("Posterior Collapse Audit")
    ax1.legend(frameon=False, loc="upper right")

    # Panel 3: std and mean
    ax2 = axes[1, 0]
    ax2.plot(x, df["std"].to_numpy(dtype=np.float64), "-o", ms=4, color="#2f855a", label="std(z)")
    ax2.plot(x, df["mean"].to_numpy(dtype=np.float64), "--s", ms=3.5, color="#dd6b20", label="mean(z)")
    ax2.axhline(0.0, color="black", lw=0.7, alpha=0.5)
    ax2.set_xlabel("Dimension rank")
    ax2.set_ylabel("Latent statistic")
    ax2.set_title("Activation Spread & Center")
    ax2.legend(frameon=False, loc="upper right")

    # Panel 4: HDProVI donor variance share (eps vs z_base)
    ax3 = axes[1, 1]
    if "donor_var_fraction" in df.columns:
        y3 = df["donor_var_fraction"].to_numpy(dtype=np.float64)
        ax3.bar(x, y3, color=colors, width=0.75)
        ax3.set_ylim(0.0, 1.05)
        ax3.set_ylabel("eps_var / (z_base_var + eps_var)")
        ax3.set_title("Donor vs. Cell-State Variance Share")
    else:
        ax3.text(0.5, 0.5, "No donor_var_fraction column", ha="center", va="center")
        ax3.set_axis_off()
    ax3.set_xlabel("Dimension rank")

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
