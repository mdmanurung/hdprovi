# Lucid Writer — Extended outline

| Section | Paragraph ID | Reader function | Claim IDs | Authorized evidence | Inference ceiling | Bridge / next question | Status |
|---|---|---|---|---|---|---|---|
| Summary | S1 | <=150-word standalone summary | C001, C002, C006, C009, C013, C016 | Body Results (all verified) | DESCRIPTIVE/PREDICTIVE | — | planned |
| Introduction | I1 | General problem (multi-donor CITE-seq coupled barriers) | L001, L002 | Gayoso_2021, Mule_2022, Sheng_2022 | DESCRIPTIVE | Existing single-purpose tools | planned |
| Introduction | I2 | Literature grouping by approach (protein-only, flat multimodal VAEs, RNA-only hierarchical, gene-program factorizations) | L001–L006 | Gayoso_2021, Boyeau_2025, Sheng_2022, Mule_2022, Moinfar_2024, Qoku_2025 | DESCRIPTIVE | Open gap | planned |
| Introduction | I3 | Gap pivot + Question + Telegraphed HDProVI overview | C001 | Design + Results overview | DESCRIPTIVE | Section R1 | planned |
| Results R1 | R1.1–R1.2 | Model design & `ambient_isotype` decomposition (Fig. 1, Fig. S1) | C001, C002 | Plate diagram, `ed1_burden_anchoring.tsv`, `defaults_ablation_table.md` | DESCRIPTIVE | Empirical denoising benchmark | planned |
| Results R2 | R2.1–R2.4 | Multi-cohort protein denoising, false coexpression, interval calibration (Fig. 2, Figs. S2, S7, S8) | C002, C003, C004, C005 | `fig2_summary.tsv`, `fig2_heldout_iso.tsv`, `fig2_coexpression.tsv`, `ed7_ablation_ladder.tsv`, `ed_fig8_metrics.tsv` | DESCRIPTIVE | Hierarchical latent quality & scaling | planned |
| Results R3 | R3.1–R3.3 | Two-level `u->z` integration, protein subsets, whole-transcriptome & sparse RNA normalization, runtime scaling (Fig. 3, Figs. S3, S6) | C006, C007, C008 | `fig3_latent_metrics.tsv`, `fig3_protein_subsets.tsv`, `fig3_scaling.tsv`, `ed6_postfit_speedup.tsv`, `defaults_ablation_table.md` | DESCRIPTIVE | Donor-level cohort inference | planned |
| Results R4 | R4.1–R4.3 | Donor-level DA, sample-cloud divergence/null floor, exploratory EB-t DE vs formal pseudobulk GLMs (Fig. 4, Figs. S4, S5) | C009, C010, C011 | `fig4_aging_da.tsv`, `fig4_group_test.tsv`, `fig4_de_null_100.tsv`, `fig4_sex_de.tsv`, `ed5_de_power_fdr.tsv` | ASSOCIATIVE | Heterogeneous panels & query transfer | planned |
| Results R5 | R5.1–R5.2 | Native `MuData` partial panels, modality-dropout RNA-only queries, OOD tiers (Fig. 5) | C012, C013 | `fig5_mudata_imputation.tsv`, `fig5_modality_dropout_alignment.tsv`, `fig5_query_ood_tiers.tsv`, `fig5_ref_freeze_audit.json` | PREDICTIVE | Real-world 122k clinical cohort | planned |
| Results R6 | R6.1–R6.2 | 122k-cell 239-plex clinical cohort (`GSE194315`): per-lane soup, executable diagnostics, calibrated negative cohort screen, query transfer (Fig. 6, Fig. S4) | C014, C015 | `fig6_lane_qc.tsv`, `fig6_diagnostics_summary.json`, `fig6_group_test.json`, `number_ledger.md` | DESCRIPTIVE/PREDICTIVE | Interpretable multimodal gene programs | planned |
| Results R7 | R7.1–R7.3 | Opt-in DRVI decoder + multi-seed `consensus_drvi_programs()` across 6 datasets & rare-cell ablations (Fig. 7, Fig. S9) | C016, C017, C018 | `extracted_benchmarks_and_tables.md`, `fig_drvi_6dataset_benchmark.csv`, `fig_drvi_rare_ablations.csv`, `scfair_hvg_bench` | DESCRIPTIVE | Discussion | planned |
| Discussion | D1–D5 | Direct answer, methodological comparisons, Limitations of the study (mandatory Cell Genomics section), bounded outlook | C001–C018 | Verified Results + nonclaims | INFERENCE | STAR Methods | planned |
| STAR Methods | M1–M9 | 1-to-1 mirrored generative math, inference, RNA/WTD, cohort stats, MuData/Arches, DRVI consensus, benchmark protocols, KRT | C001–C018 | `ambient_isotype_methods.md`, `defaults_ablation_table.md`, `table_s1_datasets.tsv` | DESCRIPTIVE | Figure Legends | planned |

## Figure storyboard

| Fig # | Panels | 1-sentence Central Message | Conclusion # |
|---|---|---|---|
| Fig. 1 | Architecture schematic (`u`, `z = z_base(u) + eps`, modality dropout), `ambient_isotype` plate diagram (`A`, `N`, `S`, `e`), unified cohort/program workflow | HDProVI couples physically anchored protein denoising to a two-level donor-aware latent hierarchy in one end-to-end generative model. | 1, 2 |
| Fig. 2 | Multi-cohort background removal vs retention (`fig2_summary`), held-out isotype & unstained decomposition, `CD4/CD8` & cross-lineage coexpression grid, Bayes positivity separation | Additive empty-droplet and isotype anchoring with count-conditioned `native_posterior` removes off-target ADT background while preserving within-lineage rank order and reducing fixed-cutoff `CD4+CD8+` artifacts. | 1 |
| Fig. 3 | Multi-cohort `scIB` bio/batch/capture mixing, protein-defined subset purity (`CD45RA/RO`, `CD56/16 NK`, `CD57`), seed stability, wall-clock & VRAM scaling (`5k–100k` cells) | The two-level `u -> z` hierarchy matches or improves multimodal integration and protein-subset separation while training 2.4× faster than `totalVI` and `MrVI`. | 2 |
| Fig. 4 | Mulè aging DA & donor MDS/PERMANOVA with half-split null-floor audit, 100-split null FWER (Wilcoxon vs bootstrap vs EB-t), CD4 T-cell sex DE concordance (`EB-t` vs `edgeR`/`PyDESeq2`), Philox determinism | Donor-level cohort modeling controls global-null false positives at 0–1% while clarifying when exploratory counterfactual DE must defer to raw pseudobulk count GLMs. | 2 |
| Fig. 5 | Native `MuData` partial-panel & RNA-only imputation, 15% modality-dropout `u` alignment, cross-chemistry (`3' v3`, `5' v2`, `3' v3.1`) & malignant `MALT` OOD support tiers | Modality dropout and surgical query mapping align RNA-only queries onto a CITE-seq reference and flag biological out-of-distribution states cleanly. | 3 |
| Fig. 6 | `GSE194315` 16-lane empty-droplet soup shift, 234-protein executable diagnostics (`CD235ab`, `CD340` flags), PSO vs Healthy donor audit & calibrated null screen, held-out `PBMC-05` pool transfer (`89.1%` accuracy, `0` drift) | On a 122,192-cell, 239-plex clinical cohort, HDProVI calibrates lane-specific background, exposes absent antibodies automatically, avoids spurious clinical DE/DA hits, and transfers held-out donors with zero reference drift. | 3 |
| Fig. 7 | `arm1_sim` planted-truth recovery across 6 method families (precision, bio `r`, gene AUPRC, single-donor `P7`, ADT coherence) and 5-real-cohort multimodal coherence vs batch leakage & cell-type silhouette | Multi-seed `consensus_drvi_programs()` delivers zero-prior de novo multimodal gene programs with leading surface-protein coherence and 3.7–6.2× lower batch leakage than non-negative `MOFA-FLEX`. | 4 |

## Discussion topic matrix

| Topic | Type (Literature / Limitation / Implication / Outlook) | References |
|---|---|---|
| Opening synthesis answering the central question | Answer / Synthesis | — |
| Physical additive anchoring vs unanchored VAEs (`totalVI`) and protein-only denoisers (`dsb`, `scAR`, `scPDA`, `DecontPro`) | Literature comparison | Gayoso_2021, Mule_2022, Sheng_2022 |
| Donor-level error control, exploratory counterfactual DE vs formal pseudobulk GLMs, and honest negative clinical results (`GSE194315`) | Implication / Literature comparison | Boyeau_2025, Wang_2024 |
| Multimodal nonlinear gene-program discovery (`consensus_drvi_programs`) vs `Vanilla DRVI`, `cNMF`, `MOFA-FLEX`, `SPECTRA`, `Mowgli` | Literature comparison | Moinfar_2024, Qoku_2025 |
| Limitations of the study (Fc-sticky monocytes, held-out ubiquitous markers, partial-null spillover at `N=4`, `<5k` small-cohort sensitivity, sample-confounded FACS `u`, DRVI `totalvi`-mode benchmark & multi-seed cost, v4.1-to-v4.2 figure refresh items) | Limitation | — |
| Bounded outlook on diagnostic-first, replicate-aware multi-donor multi-omics | Outlook | — |
