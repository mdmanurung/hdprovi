# `experiments/figures/` — Methods Manuscript Benchmarks & Figures

This directory organizes all benchmark runners, cached evaluation tables, and publication-grade figure scripts for the **HDProVI v2.0** Methods manuscript.

## Key Documents

- [HANDOFF.md](file:///exports/para-lipg-hpc/mdmanurung/mrtotalvi/experiments/figures/HANDOFF.md) — Current handoff summary: completed deliverables (`fig1..6`, `ed_fig1..7`, `table_s1..5`), archive cache paths, fast re-render commands, and verified `R1–R5` numbers.
- [MANUSCRIPT_PLAN.md](file:///exports/para-lipg-hpc/mdmanurung/mrtotalvi/experiments/figures/MANUSCRIPT_PLAN.md) — Full blueprint of Main Figures 1–6, Extended Data Figures 1–7, Supplementary Tables S1–S5, statistical protocol, and phased GPU execution plan.
- [config.yaml](file:///exports/para-lipg-hpc/mdmanurung/mrtotalvi/experiments/figures/config.yaml) — Frozen configuration: training seeds, publication styling (`300` DPI, Nature column widths, TrueType PDF fonts, Okabe-Ito palette), dataset manifest/hashes, and baseline environments.

## Directory Layout

| Directory | Contents |
|---|---|
| `common/` | Shared plotting style (`style.py`), unified metrics (`metrics.py`), and fit/cache runners (`runners.py`). |
| `fig1_architecture/` | Conceptual architecture & unified workflow schematic (Figure 1). |
| `fig2_denoising/` | Multi-cohort protein denoising and false-coexpression (`CD4`/`CD8` and cross-lineage double-positive) benchmarks (`Mulè`, `PDC101`, `MALT`, simulations; Figure 2). |
| `fig3_hierarchical_latents/` | `u`/`z` hierarchical latent benchmarks vs. single-level & two-stage pipelines (`dsb + MrVI`, `scAR + MrVI`; Figure 3). |
| `fig4_cohort_and_de/` | Cohort divergence, immunosenescence DA, and 100-split DE null calibration (Figure 4). |
| `fig5_mudata_and_query/` | Native `MuData` partial panels, modality-dropout alignment, 10x cross-chemistry & `MALT` OOD query mapping (Figure 5). |
| `fig6_clinical_gse194315/` | End-to-end 239-plex GSE194315 PSO vs. Healthy clinical showcase (Figure 6). |
| `supp/` | Extended Data Figures 1–7 and Supplementary Tables S1–S5. |
| `output/` | Generated publication outputs: `png/`, `pdf/`, and `tables/`. |
