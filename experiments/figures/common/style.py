"""Nature-style Matplotlib/Seaborn configuration, Okabe-Ito palette, and figure exporters."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_hdprovi_figs")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml

FIGURES_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = FIGURES_ROOT.parents[1]
CONFIG_PATH = FIGURES_ROOT / "config.yaml"
OUT_PNG = FIGURES_ROOT / "output" / "png"
OUT_PDF = FIGURES_ROOT / "output" / "pdf"
OUT_TABLES = FIGURES_ROOT / "output" / "tables"

for _d in (OUT_PNG, OUT_PDF, OUT_TABLES):
    _d.mkdir(parents=True, exist_ok=True)


def load_config() -> dict:
    """Load frozen manuscript configuration from ``config.yaml``."""
    return yaml.safe_load(CONFIG_PATH.read_text())


CFG = load_config()
STYLE = CFG["style"]
PALETTE: dict[str, str] = {
    **STYLE["palette"],
    "HDProVI (device_cache=True)": "#0072B2",
    "HDProVI (device_cache=False)": "#332288",
    "totalVI (subtracted)": "#C97B00",
    "Seurat WNN": "#661100",
    "dsb + MrVI (Harmony)": "#009E73",
    "scAR + MrVI (Harmony)": "#D55E00",
    "Raw": "#999999",
    "CLR": "#BBBBBB",
}
SEEDS: list[int] = [int(s) for s in CFG["manuscript"]["training_seeds"]]
MC_SAMPLES_EVAL: int = int(CFG["manuscript"]["mc_samples_eval"])
METRIC_DDOF: int = int(CFG["manuscript"]["metric_ddof"])

MM_TO_IN = 1.0 / 25.4
SINGLE_COL_IN = float(STYLE["single_col_mm"]) * MM_TO_IN
ONE_HALF_COL_IN = float(STYLE["one_half_col_mm"]) * MM_TO_IN
DOUBLE_COL_IN = float(STYLE["double_col_mm"]) * MM_TO_IN
MAX_HEIGHT_IN = float(STYLE["max_height_mm"]) * MM_TO_IN


def apply_nature_style() -> None:
    """Apply Nature Methods / Genome Biology typography and vector export defaults."""
    plt.rcParams.update(
        {
            "font.family": STYLE.get("font_family", "DejaVu Sans"),
            "font.size": float(STYLE.get("base_fontsize_pt", 7)),
            "axes.titlesize": float(STYLE.get("base_fontsize_pt", 7)) + 0.5,
            "axes.titleweight": "bold",
            "axes.labelsize": float(STYLE.get("base_fontsize_pt", 7)),
            "xtick.labelsize": float(STYLE.get("axis_fontsize_pt", 6)),
            "ytick.labelsize": float(STYLE.get("axis_fontsize_pt", 6)),
            "legend.fontsize": float(STYLE.get("axis_fontsize_pt", 6)),
            "legend.frameon": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "lines.linewidth": 1.0,
            "patch.linewidth": 0.5,
            "grid.linewidth": 0.4,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.dpi": int(STYLE.get("dpi", 300)),
            "savefig.dpi": int(STYLE.get("dpi", 300)),
            "pdf.fonttype": int(STYLE.get("pdf_fonttype", 42)),
            "ps.fonttype": int(STYLE.get("ps_fonttype", 42)),
        }
    )


def add_panel_label(ax: plt.Axes, letter: str, *, x: float = -0.14, y: float = 1.07) -> None:
    """Add bold uppercase Cell Genomics panel label (A, B, C, ...) outside top-left corner."""
    ax.text(
        x,
        y,
        letter.upper(),
        transform=ax.transAxes,
        fontsize=float(STYLE.get("panel_label_fontsize_pt", 9)),
        fontweight="bold",
        va="bottom",
        ha="left",
        color="#111111",
    )


def save_pub_figure(fig: plt.Figure, stem: str) -> tuple[Path, Path]:
    """Export figure to both 300-DPI PNG and TrueType vector PDF."""
    png_path = OUT_PNG / f"{stem}.png"
    pdf_path = OUT_PDF / f"{stem}.pdf"
    fig.savefig(png_path, dpi=int(STYLE.get("dpi", 300)), bbox_inches="tight", pad_inches=0.04)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    return png_path, pdf_path
