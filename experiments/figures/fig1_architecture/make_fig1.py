"""Render Publication Main Figure 1: HDProVI v4.2 Architecture & Unified Workflow."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from common.style import DOUBLE_COL_IN, apply_nature_style, save_pub_figure


def _box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str = "",
    *,
    fc: str = "#F7F9FC",
    ec: str = "#334155",
    lw: float = 0.75,
    title_size: float = 6.0,
    sub_size: float = 5.0,
    title_color: str = "#0F172A",
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.005,rounding_size=0.014",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
    )
    ax.add_patch(patch)
    if subtitle:
        ax.text(
            x + w / 2,
            y + h * 0.70,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
        )
        ax.text(
            x + w / 2,
            y + h * 0.30,
            subtitle,
            ha="center",
            va="center",
            fontsize=sub_size,
            color="#334155",
            linespacing=1.22,
        )
    else:
        ax.text(
            x + w / 2,
            y + h / 2,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
        )


def _arrow(
    ax: plt.Axes,
    p1: tuple[float, float],
    p2: tuple[float, float],
    *,
    color: str = "#334155",
    lw: float = 0.8,
) -> None:
    ax.add_patch(
        FancyArrowPatch(
            p1,
            p2,
            arrowstyle="-|>,head_length=2.8,head_width=1.8",
            color=color,
            linewidth=lw,
        )
    )


def main() -> None:
    apply_nature_style()
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 5.7))
    gs = fig.add_gridspec(3, 1, height_ratios=[0.88, 1.32, 0.96], hspace=0.28)

    # ------------------------------------------------------------------
    # Panel a: Problem framing (two side-by-side cards)
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0])
    ax_a.set_xlim(0, 1)
    ax_a.set_ylim(0, 1)
    ax_a.axis("off")
    ax_a.text(-0.015, 1.05, "A", fontsize=9, fontweight="bold", va="bottom", ha="left")
    ax_a.text(0.01, 1.05, "Limitations of existing multi-donor CITE-seq workflows", fontsize=7.0, fontweight="bold", va="bottom", ha="left")

    cards_a = [
        (
            0.005, 0.482,
            "Single-level VAEs (totalVI) & ADT-only denoisers",
            "• Single-level latent space; conflates batch & donor effects\n"
            "• Retains unsubtracted background β (totalVI) on count scale\n"
            "• Unanchored subtraction collapses dim ADTs\n"
            "  (HDProVI totalvi/ambient, scAR)",
            "#FFF6E8", "#E69F00",
        ),
        (
            0.513, 0.482,
            "RNA-only (MrVI) & two-stage (dsb/scAR + MrVI)",
            "• 3'-scRNA blind to protein states (CD45RA/RO, CD56/16, CD57)\n"
            "• Cannot impute partial panels or propagate ADT uncertainty\n"
            "• No unified counterfactual protein DE or query OOD tiers",
            "#FAF0F6", "#CC79A7",
        ),
    ]
    for cx, cw, title, body, fc, ec in cards_a:
        ax_a.add_patch(
            FancyBboxPatch((cx, 0.04), cw, 0.90, boxstyle="round,pad=0.006,rounding_size=0.016", facecolor=fc, edgecolor=ec, linewidth=0.85)
        )
        ax_a.text(cx + 0.014, 0.84, title, ha="left", va="top", fontsize=5.7, fontweight="bold", color="#0F172A")
        ax_a.text(cx + 0.014, 0.64, body, ha="left", va="top", fontsize=4.9, color="#1E293B", linespacing=1.42)

    # ------------------------------------------------------------------
    # Panel b: Unified HDProVI v4.2 generative & inference architecture
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[1])
    ax_b.set_xlim(0, 1)
    ax_b.set_ylim(0, 1)
    ax_b.axis("off")
    ax_b.text(-0.015, 1.04, "B", fontsize=9, fontweight="bold", va="bottom", ha="left")
    ax_b.text(0.01, 1.04, "HDProVI hierarchical multimodal & ambient-isotype architecture", fontsize=7.0, fontweight="bold", va="bottom", ha="left")

    # Inputs (x: 0.005 .. 0.145)
    _box(ax_b, 0.005, 0.68, 0.14, 0.24, "RNA x_i", "4,000 HVGs", fc="#E8EEF7", ec="#0072B2")
    _box(ax_b, 0.005, 0.37, 0.14, 0.24, "ADT y_i · M_sp", "Partial-panel mask", fc="#E8EEF7", ec="#0072B2")
    _box(ax_b, 0.005, 0.06, 0.145, 0.24, "Sample s, Batch b", "Empty droplets", fc="#E8EEF7", ec="#0072B2", title_size=5.4)

    # Encoders (x: 0.185 .. 0.355)
    _box(ax_b, 0.185, 0.56, 0.17, 0.35, "Encoder q(u | ·)", "p_drop(y) = 0.15\nMoG / Vamp prior", fc="#FDF1DC", ec="#D55E00")
    _box(ax_b, 0.185, 0.08, 0.17, 0.36, "Nuisance encoders", "q(log c_i | y, Σy)\nq(h_i | iso, Σy)", fc="#FDF1DC", ec="#D55E00")

    # Latents (x: 0.395 .. 0.605)
    _box(ax_b, 0.395, 0.66, 0.085, 0.23, "u", "Cell state", fc="#E3F3E6", ec="#009E73")
    _box(ax_b, 0.395, 0.36, 0.125, 0.22, "ε(u, s)", "Attn. residual", fc="#FDF1DC", ec="#009E73")
    _box(ax_b, 0.535, 0.62, 0.105, 0.27, "z", "z_base(u) + ε", fc="#E3F3E6", ec="#009E73")

    # Background A + N (x: 0.40 .. 0.64)
    _box(ax_b, 0.40, 0.06, 0.24, 0.23, "Background A + N", "A = c_i·a_bp (μ_emp)\nN = softplus(η + Λᵀh)", fc="#F3E8F5", ec="#882255")

    # Decoders & Bayes readout (x: 0.68 .. 0.995)
    _box(ax_b, 0.68, 0.56, 0.145, 0.35, "NB Decoders", "RNA NB (MLP / DRVI)\nADT NB-mix(π, S)", fc="#F3E8F5", ec="#0072B2")
    _box(ax_b, 0.855, 0.56, 0.14, 0.35, "Bayes Readout", "native_posterior\nGamma-Poisson E[N|y]", fc="#E6F4FA", ec="#0072B2")
    _box(ax_b, 0.68, 0.08, 0.315, 0.34, "Decontamination & Gating", "y ~ π·NB(e(A+N)) + (1−π)·NB(e(A+N+S))\ngate_proteins(min_native, min_fold)", fc="#E6F4FA", ec="#0072B2")

    _arrow(ax_b, (0.145, 0.80), (0.185, 0.77))
    _arrow(ax_b, (0.145, 0.49), (0.185, 0.67))
    _arrow(ax_b, (0.145, 0.45), (0.185, 0.30))
    _arrow(ax_b, (0.145, 0.18), (0.185, 0.18))
    _arrow(ax_b, (0.355, 0.77), (0.395, 0.77))
    _arrow(ax_b, (0.437, 0.66), (0.437, 0.58))
    _arrow(ax_b, (0.480, 0.77), (0.535, 0.77))
    _arrow(ax_b, (0.520, 0.47), (0.560, 0.62))
    _arrow(ax_b, (0.355, 0.18), (0.400, 0.18))
    _arrow(ax_b, (0.640, 0.75), (0.680, 0.75))
    _arrow(ax_b, (0.640, 0.18), (0.680, 0.18))
    _arrow(ax_b, (0.825, 0.75), (0.855, 0.75))
    _arrow(ax_b, (0.752, 0.56), (0.752, 0.42))

    # ------------------------------------------------------------------
    # Panel c: Unified downstream v4.2 workflow map (5 pillars, zero overflow)
    # ------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[2])
    ax_c.set_xlim(0, 1)
    ax_c.set_ylim(0, 1)
    ax_c.axis("off")
    ax_c.text(-0.015, 1.05, "C", fontsize=9, fontweight="bold", va="bottom", ha="left")
    ax_c.text(0.01, 1.05, "Unified downstream workflow from a single joint fit", fontsize=7.0, fontweight="bold", va="bottom", ha="left")

    cards_c = [
        (
            0.004, "1. Protein & WTD",
            "• native_posterior, A, N\n"
            "• gate_proteins() guard\n"
            "• calibrate_protein_intervals\n"
            "• WholeTranscriptomeDecoder\n"
            "  (sparse CSR on frozen z)",
            "#E6F4FA", "#0072B2",
        ),
        (
            0.204, "2. Diagnostics",
            "• run_diagnostics()\n"
            "• Two-tier WARN / FAIL\n"
            "• Rare-tail marker guard\n"
            "• Ambient & isotype QC\n"
            "• Donor PPC & stability",
            "#E3F3E6", "#009E73",
        ),
        (
            0.404, "3. Cohort & DE",
            "• check_design() & SNR\n"
            "• GloScope kNN divergence\n"
            "• qlf_nb + TMM DA\n"
            "• Philox EB-t counterfact. DE\n"
            "• export_pseudobulk()",
            "#FDF1DC", "#D55E00",
        ),
        (
            0.604, "4. MuData & Query",
            "• setup_mudata() + M_sp\n"
            "• Auto noise step-down\n"
            "• prepare_query_*()\n"
            "• load_query_data() freeze\n"
            "• OOD support tiers",
            "#F3E8F5", "#882255",
        ),
        (
            0.804, "5. DRVI Programs",
            "• decoder_mode='drvi'\n"
            "• Min-energy damped KO\n"
            "• consensus_drvi_programs()\n"
            "• Exact chunked matching\n"
            "• Donor & batch attribution",
            "#FFF6E8", "#E69F00",
        ),
    ]
    for i, (cx, title, body, fc, ec) in enumerate(cards_c):
        x0 = 0.006 + i * 0.199
        ax_c.add_patch(
            FancyBboxPatch((x0, 0.04), 0.182, 0.90, boxstyle="round,pad=0.004,rounding_size=0.014", facecolor=fc, edgecolor=ec, linewidth=0.85)
        )
        ax_c.text(x0 + 0.006, 0.87, title, ha="left", va="top", fontsize=5.1, fontweight="bold", color="#0F172A")
        ax_c.text(x0 + 0.006, 0.69, body, ha="left", va="top", fontsize=4.1, color="#1E293B", linespacing=1.42)

    save_pub_figure(fig, "fig1")
    print("Rendered fig1.{png,pdf}")


if __name__ == "__main__":
    main()
