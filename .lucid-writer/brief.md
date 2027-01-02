# Lucid Writer — Project brief

## Artifact
- Working title: HDProVI: physically anchored protein denoising and sample-aware modeling for CITE-seq
- Artifact type: Full original technology manuscript (`manuscript/draft.md`)
- Story architecture (OCAR / Telegraphed OCAR / ABDCE / LDR / LD): Telegraphed OCAR (Methods/Technology archetype: Problem → Limitation of existing methods → Unified architecture + empirical verification across 15+ datasets)
- Target audience: Computational biologists, immunologists, and single-cell genomics researchers designing or analyzing multi-donor CITE-seq cohorts
- Target journal (Aims / Scope / Readership): *Cell Genomics* (Technology article: Title, Summary <=150 words, Highlights 3–4 bullets <=85 chars, Keywords, Introduction, Results, Discussion + Limitations of the study, Resource Availability, STAR Methods, Figure Legends, References)
- Venue / format: *Cell Genomics* Technology (Markdown working draft with LaTeX equations, figure legends, and Key Resources Table)
- Status: Active first full build (evidence-first from verified tables/figures)

## Governing question
- General problem: Multi-donor CITE-seq studies promise simultaneous transcriptional and surface-protein phenotyping across patient cohorts, but physical antibody background and donor-level batch/biological heterogeneity remain coupled in current computational workflows, distorting both cell-state annotation and cohort-level inference.
- Specific problem: Existing tools solve only isolated pieces of this workflow—protein-only denoisers (`dsb`, `scAR`, `DecontPro`, `scPDA`) lack a joint RNA–ADT latent representation and donor hierarchy; joint VAEs (`totalVI`) use an unanchored protein mixture that can retain background in foreground estimates and generate synthetic marker coexpression across sparse transcriptional boundaries; hierarchical RNA-only VAEs (`MrVI`) ignore surface proteins; and standalone gene-program tools (`cNMF`, `MOFA-FLEX`, `SPECTRA`, `Mowgli`, RNA-only `DRVI`) trade off multimodal coherence, batch control, or nonlinear count-space discovery.
- Question: Can a single hierarchical variational framework anchor surface-protein denoising directly to empty droplets and isotype controls, separate shared cell states (`u`) from donor-specific variation (`z`), guard cohort-level inference against cell-level pseudoreplication, and support partial-panel query transfer and multimodal gene-program discovery without degrading single-cell fidelity?
- Key conclusions (<=4):
  1. Physically anchored additive `ambient_isotype` modeling with count-conditioned Gamma-Poisson posteriors (`native_posterior`) removes ambient and nonspecific ADT counts across real and simulated cohorts while preserving within-lineage dynamic range (median Spearman `0.997` on Mulè PBMCs) and reducing false `CD4+CD8+` coexpression (`>=3` counts) from `58.4%` (`totalVI`) to `2.3%` (`1.5%` compound-gated).
  2. Coupling this protein model to a two-level sample hierarchy (`z = z_base(u) + eps(u, sample)`) preserves protein-defined immune subsets, scales linearly (`101 s`, `1.09 GiB` VRAM at 53,201 cells under `device_cache=True`), and prevents pseudoreplication through null-calibrated donor-level cohort testing (`0%` RNA / `0–1%` protein FWER across 100 null splits under composite-null EB-t vs. `100%` for cell-level Wilcoxon) while flagging partial-null shared-decoder spillover and separating exploratory counterfactual DE from formal raw pseudobulk GLMs.
  3. Native `MuData` masking, 15% encoder modality dropout (`25.0%` lower RNA-only-to-CITE-seq `u` L2 gap), surgical reference-to-query mapping (`ArchesMixin`) with distance-ratio OOD tiers (`86.0%` severe OOD on malignant MALT B cells vs. `1.0%` on held-out healthy donors), and executable diagnostics scale end-to-end to a 122,192-cell, 239-plex clinical cohort (`GSE194315`, `89.1%` held-out pool kNN transfer accuracy, `0` reference drift).
  4. An opt-in split-additive DRVI RNA decoder (`decoder_mode="drvi"`) paired with minimum-energy, count-damped multi-seed `consensus_drvi_programs()` recovers `7/7` planted biological programs (`1.000` precision, `1.000` gene AUPRC, `0` redundant splits) and leads 5 real CITE-seq cohorts in cross-modality surface-protein coherence (`0.584` `repro` / `0.558` `repro+partial`) and cell-type silhouette (`+0.083` `repro+partial`) with `3.7–6.2×` lower macro-mean batch leakage than non-negative `MOFA-FLEX`.

## Current shortest defensible answer
- HDProVI unifies physically anchored `ambient_isotype` protein denoising, two-level sample-aware latent representation (`u -> z`), replicate-honest donor inference, partial-panel/RNA-only query mapping, and opt-in multi-seed DRVI gene-program discovery in one `scvi-tools`-compatible framework, achieving superior count-scale denoising fidelity, competitive or superior multimodal integration, tight global-null cohort error control, and strong multimodal gene-program coherence across 13 unique benchmarked CITE-seq datasets (`381,475` unique cells) while making remaining failure modes (Fc-sticky monocytes, ubiquitous-marker non-identifiability, heavy-debris MALT AUROC, partial-null shared-decoder spillover, and single-donor outliers) explicitly auditable.

## Intended contribution
- A unified, open-source, diagnostic-first generative framework (`hdprovi` v4.2.0) and empirical evaluation suite demonstrating where physically anchored multimodal modeling succeeds—and explicitly bounding where formal pseudobulk GLMs, per-protein unstained calibration, or prior-guided linear models remain necessary.

## Evidence available
- `experiments/figures/output/tables/number_ledger.md` and component TSV/JSON tables (`fig2_*`–`fig6_*`, `ed1_*`–`ed_fig8_*`, `table_s1`–`table_s5`): 10-dataset core benchmark suite (Dec 29, 2026; v4.1 baseline).
- `experiments/figures/output/png/{fig1..fig6,ed_fig1..ed_fig8}.png` and `pdf/`.
- `manuscript/figures/fig_drvi_{6dataset_benchmark,rare_ablations,guide_summary}.{pdf,png,csv}`: 6-dataset × 6-method DRVI gene-program benchmark (`160,074` cells) and rare-cell ablations (Jan 1, 2027; v4.2.0).
- `manuscript/notes/{ambient_isotype_methods,archived_docs_case_studies,defaults_ablation_table,extracted_benchmarks_and_tables}.md`.
- `experiments/2026-12-31-drvi-mofaflex-bench/results/scfair_hvg_bench/` (`sln_full` + `bmmc_full` Stage 1 HVG empirical test).

## Evidence boundaries
- Core Figs. 2–6 and Supplemental Figs. S1–S8 were generated on 2026-12-29 (v4.1): Fig. 4 aging DA and Fig. 6 PSO DA used `knn_permutation` before v4.2.0 made `qlf_nb` + pooled TMM the default; Fig. 5 `fig5_ref_freeze_audit.json` included `buffer:n_obs_per_batch` (non-trainable sample-count buffer) in `max_ref_diff_any = 22848.0`. Both are flagged inline with `[AUTHOR CHECK]` for figure refresh before submission.
- All 6 DRVI gene-program benchmark cohorts ran HDProVI with `protein_noise_model="totalvi"` because empty-droplet profiles were not uniformly available across external public cohorts (`arm2_sln`–`arm6_longit`).
- `arm6_longit` lacks a separate capture-lane/site batch key, so `batch_eta2` reflects donor identity on that cohort.
- Core benchmarks span PBMC, bone marrow (BMMC), mouse spleen/lymph node, FACS-sorted lineages, and one dissociated MALT tumor; general solid-tissue performance with extreme debris is not exhaustively benchmarked.

## Explicit nonclaims
- No causal or mechanistic biological claims from observational clinical/aging contrasts (Mulè aging/sex, `GSE194315` PSO vs. Healthy).
- `HDProVI.differential_expression()` (`is_de_eb` and legacy `is_de_fdr`) is exploratory counterfactual screening, NOT a replacement for formal frequentist donor-level pseudobulk count GLMs (`edgeR` QL, `PyDESeq2`, `dreamlet`).
- `u` reduces donor differences rather than guaranteeing complete donor invariance; in sample-confounded FACS designs (`PDC101`), `u` removes lineage variance (`0.714` vs. `z` `0.989`).
- On equal-sensitivity 95% TPR thresholds, `totalVI` attains a lower `CD4+CD8+` FDP than `HDProVI` (`0.167` vs. `0.314`), and Fc-sticky `CD3+CD14+` pairs remain elevated across all tested methods (`43.5%` HDProVI, `45.5%` scAR, `77.5%` totalVI at `>=3` counts).
- On RNA-only factorization speed/NMI and predefined pathway-prior testing, GPU `cNMF`, `Vanilla DRVI`, `SPECTRA`, and `MOFA-FLEX` retain explicit niches.

## Known weaknesses
- Single-factor nonspecific model (`n_nuisance=1`) does not eliminate cell-type-specific Fc-receptor stickiness (`CD3+CD14+` on monocytes).
- Out-of-sample unstained removal (`74.0%`) is lower than in-sample (`81.7%` 5-seed mean) and under-covers abundant ubiquitous proteins (`CD18`, `HLA-ABC`, `CD5`) under a global calibration offset without `per_protein=True` calibration.
- Shared-decoder pleiotropy creates partial-null spillover at `N = 4` donors/group (`0.50` FDP for EB-t vs. `0.00` for `edgeR`/`PyDESeq2`), dropping to `0.00` at `N >= 6`.
- Small cohorts (`<5,000` cells) missed true donor effects in `3/24` simulated fits under default 150-epoch training (`0/24` at 400 epochs, at higher residual background).
- Multi-seed `consensus_drvi_programs()` requires `3–5×` single-fit training time and exhibits co-expressed program usage correlation on real cohorts (flagged via `max_peer_usage_corr`).

## Key terminology
- `ambient_isotype` (default protein noise model), `ambient` (empty-droplet-only mode), `totalvi` (unanchored mode)
- `u` (shared cell-state latent space), `z = z_base(u) + eps(u, sample)` (donor-aware latent space), `eps` (sample-specific attention residual)
- `native` (prior-weighted expectation), `native_posterior` (count-conditioned Gamma-Poisson foreground expectation), `positive_probability` (aggregate-robust Bayes posterior probability)
- `WholeTranscriptomeDecoder` (post-fit sparse CSR decoder on frozen `z`), `scran_logcounts` (exact zero-preserving pooling-deconvolution normalization)
- `decoder_mode="drvi"` (split-additive `logsumexp` RNA decoder), `consensus_drvi_programs()` (minimum-energy, count-damped multi-seed consensus)

## Fixed decisions
- Target venue: *Cell Genomics* (Technology format: Title, Summary <=150w, Highlights, Intro, Results, Discussion + Limitations of the study, Resource Availability, STAR Methods, Figure Legends, References).
- Scope: Full first draft with 7 main figures (Figs. 1–6 core suite + Fig. 7 DRVI gene-program benchmark) and Supplemental Figs. S1–S9 + Supplemental Tables S1–S5.
- Every unresolved gap, v4.1-vs-v4.2 figure discrepancy, missing DOI/citation, or author metadata slot gets an explicit inline marker (`[EVIDENCE NEEDED]`, `[CITATION NEEDED]`, `[AUTHOR CHECK]`).

## Source artifacts
- Manuscript: `manuscript/draft.md` (to be generated)
- Figures: `experiments/figures/output/png/{fig1..fig6,ed_fig1..ed_fig8}.png`, `manuscript/figures/fig_drvi_{6dataset_benchmark,rare_ablations,guide_summary}.{pdf,png,csv}`
- Tables: `experiments/figures/output/tables/number_ledger.md`, `experiments/figures/output/tables/*.tsv`, `experiments/figures/output/tables/*.json`
- Supplement: `manuscript/notes/{ambient_isotype_methods,archived_docs_case_studies,defaults_ablation_table,extracted_benchmarks_and_tables}.md`
- Analysis/code: `src/hdprovi/` (v4.2.0, commit `5045b3f`), `experiments/figures/`, `experiments/2026-12-31-drvi-mofaflex-bench/`
- Literature/source library: `docs/references.bib`, `CITATION.cff`

## Current priority
- Complete `.lucid-writer/{outline.md,claims.csv,evidence.csv,decisions.md}`, validate with `validate_ledger.py --strict`, draft full `manuscript/draft.md` evidence-first, and run deterministic lint + independent `lucid-evidence-auditor` and `lucid-skeptical-reviewer` reviews.
