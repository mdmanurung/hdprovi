# `experiments/figures/` — Benchmark Suite & Manuscript Figures

This directory organizes all benchmark runners, evaluation tables, and publication figure scripts for **HDProVI**.

## Key Files

- [config.yaml](config.yaml) — Configuration for training seeds, publication styling (`300` DPI, Nature column widths, TrueType PDF fonts, Okabe-Ito palette), dataset manifest/hashes, and external tool paths (configured via `$HDPROVI_DATA_DIR` and environment variables).
- [rebuild.sh](rebuild.sh) — End-to-end rebuild script for the figure suite and user-guide PBMC showcase figures (`DRY_RUN=1 bash experiments/figures/rebuild.sh` to validate inputs).
- [output/tables/number_ledger.md](output/tables/number_ledger.md) — Generated ledger of benchmark values and seed summaries.

## Directory Layout

| Directory | Contents |
|---|---|
| `common/` | Shared plotting style (`style.py`), metrics (`metrics.py`), CITE-seq simulator (`simulate.py`), dataset loaders (`datasets.py`), and fit/cache runners (`runners.py`). |
| `fig1_architecture/` | Conceptual architecture & unified workflow schematic (Figure 1). |
| `fig2_denoising/` | Multi-cohort protein denoising and false-coexpression (`CD4`/`CD8` and cross-lineage double-positive) evaluations (`Mulè`, `PDC101`, `MALT`, simulations; Figure 2). |
| `fig3_hierarchical_latents/` | `u`/`z` hierarchical latent evaluations vs. single-level & two-stage pipelines (`dsb + MrVI`, `scAR + MrVI`; Figure 3). |
| `fig4_cohort_and_de/` | Cohort divergence, immunosenescence DA, and 100-split DE null calibration (Figure 4). |
| `fig5_mudata_and_query/` | Native `MuData` partial panels, modality-dropout alignment, 10x cross-chemistry & `MALT` OOD query mapping (Figure 5). |
| `fig6_clinical_gse194315/` | End-to-end 239-plex GSE194315 PSO vs. Healthy clinical showcase (Figure 6). |
| `supp/` | Extended Data Figures 1–8 and Supplementary Tables S1–S5. |
| `pbmc_showcase_refit.py` | Regenerates the 8 Mulè PBMC showcase figures in `docs/_static/user_guide/` (the DRVI consensus guide figure is generated separately by `experiments/2026-12-31-drvi-mofaflex-bench/plot_drvi_figures.py`). |
| `output/` | Generated publication outputs: `png/`, `pdf/`, and `tables/`. |
