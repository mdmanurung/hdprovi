"""Optional lazy matplotlib plotting helpers for HDProVI diagnostic reports."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ._report import DiagnosticReport


def plot_diagnostic_report(
    report: DiagnosticReport,
    *,
    save_path: str | None = None,
) -> Any:
    """Plot a concise multi-panel summary of a :class:`DiagnosticReport`.

    Imports ``matplotlib`` lazily so core ``hdprovi`` stays free of plotting dependencies.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "Diagnostic plotting requires matplotlib; install with `pip install 'hdprovi[plots]'`."
        ) from exc

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    ax_prot, ax_ppc = axes
    collapse = report.tables.get("protein_collapse")
    if collapse is not None and len(collapse) and "native_fraction" in collapse.columns:
        vals = collapse["native_fraction"].fillna(0.0)
        colors = [
            "#d62728" if s == "FAIL" else ("#ff7f0e" if s == "WARN" else "#2ca02c")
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
        ax_ppc.scatter(ppc["observed_mean"], ppc["predicted_mean"], s=14, alpha=0.7)
        lim = max(float(ppc["observed_mean"].max()), float(ppc["predicted_mean"].max()), 1.0)
        ax_ppc.plot([0, lim], [0, lim], color="black", linestyle="--", lw=1)
        ax_ppc.set_xlabel("Observed mean")
        ax_ppc.set_ylabel("Predicted mean")
        ax_ppc.set_title("Donor PPC")
    else:
        ax_ppc.text(0.5, 0.5, "No donor_ppc table", ha="center", va="center")
        ax_ppc.set_axis_off()

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
