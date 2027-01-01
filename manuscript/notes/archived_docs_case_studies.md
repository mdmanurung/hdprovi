# Archived Case-Study Results & Method Comparisons (Moved from `docs/`)

> **Provenance:** Archived on 2027-01-01 from `docs/guides/{pbmc_showcase,cohort_and_de,mudata_and_query,drvi_programs,outputs}.md` when trimming user documentation to concise package usage guides. Complements `manuscript/notes/extracted_benchmarks_and_tables.md` (which already stores the full benchmark tables, scaling timings, and 6-dataset DRVI comparison) and `manuscript/figures/` (canonical manuscript figures).

---

## 1. Mulè et al. (2022) PBMC Showcase Single-Fit Walkthrough Numbers

*(Archived from `docs/guides/pbmc_showcase.md`; dataset: 53,974 PBMCs, 20 healthy donors `d200`–`d279` + 1 `unstained` control, 2 batches, 4,000 HVGs, 87 proteins = 83 biological + 4 isotypes; clinical metadata: `sex`, `age_group` (`10 young` vs `10 old`, `9 M` vs `11 F`), vaccine `responder`.)*

- **Off-target median ADT count suppression (`raw -> native_posterior`, `pbmc_umap_markers.png`):**
  - `CD8_PROT` in non-CD8 T cells: `31.0 -> 0.0`
  - `CD16_PROT` in non-NK/non-monocyte cells: `10.0 -> 0.0`
  - `CD3_PROT` in non-T cells: `7.0 -> 0.3`
  - `CD14_PROT` in non-monocytes: `6.0 -> 0.1`
  - `CD19_PROT` in non-B cells: `3.0 -> 0.0`
  - Unstained control: `3.0 -> 0.0`
- **UMAP before vs. after total counts removed & overall medians (`pbmc_umap_before_after.png`):**
  - `CD57_PROT`: `67%` counts removed (median `10 -> 0.00`), preserving Temra CD8 T and NK signal.
  - `CD163_PROT`: `42%` counts removed (median `4 -> 0.00`), preserving monocyte signal.
  - `CD19_PROT`: `14%` counts removed (median `4 -> 0.00`), preserving B-cell signal.
  - `CD16_PROT`: `24%` counts removed (median `11 -> 0.00`), preserving CD16+ NK and non-classical monocytes.
- **False marker coexpression (`pbmc_coexpression.png`, stained Mulè PBMCs, `>= 3` counts cutoff):**
  - `CD4+CD8+`: `totalVI (scvi-tools 1.5.3)` `68.5%` overall (`73.9%` within T cells) vs. `HDProVI native_posterior` `1.8%` (`2.0%` within T cells) vs. `HDProVI compound-gated` `1.0%` (`1.3%` within T cells).
  - `CD19+CD14+`: `totalVI` `12.2%` -> `0.1%` (both HDProVI modes).
  - `CD3+CD19+`: `0.3%` (`native_posterior`), `0.2%` (compound-gated).
  - Obligate positive control `CD19+CD20+`: `11.1%` (`native_posterior`), `11.0%` (compound-gated), `11.7%` (`totalVI`), `22.0%` (`Raw ADT`).
- **Executable diagnostic report (`diagnostics.png`):**
  - `69/83` biological proteins `OK` (including rare pDC marker `CD303`, ~`0.5%` of PBMCs), `12` `WARN` (including rare markers `CD80`, `CD137`, `CD294`, `TCRgd` retained via rare-tail rule), `2` `FAIL` (`CD223`, `CD138`).
  - Donor PPC across 21 samples × 83 biological antibodies: raw donor-mean Pearson $r = 0.9955$ (`check_donor_ppc()` evaluates Spearman on `log1p` means).
- **Decontamination diff (`decontamination_diff.png`):**
  - 20 stained donors: ~`15–22%` of total ADT counts removed per donor (~`20%` overall).
  - `unstained` control (in-sample in showcase fit): ~`95%` of counts removed.
- **Weakly reversed panel diagnostic example (`docs/guides/outputs.md`):**
  - Reversing the Mulè PBMC antibody panel yielded a small positive Spearman correlation of `0.178`, motivating `AMBIENT_PROFILE_WEAK_ALIGNMENT` (`WARN`, `< 0.20`) and escalation to `AMBIENT_PROFILE_MISALIGNED` (`FAIL`) when `median_ambient_fraction < 0.05`.

---

## 2. Mulè Cohort Statistics, Sex DE Positive Control & Seed Stability

*(Archived from `docs/guides/cohort_and_de.md`; figures: `cohort_age_and_clouds.png`, `sex_de_and_stability.png`.)*

- **Age differential abundance & covariate imbalance (`cohort_age_and_clouds.png`):**
  - Univariable `old - young` DA showed depletion of MAIT and Tcm/Naive cytotoxic T cells in older donors. Note: `sex` is unbalanced across age groups (`3/10` young vs. `6/10` old donors are male), and the archived `cohort_age_and_clouds.png` x-axis label was inverted relative to `old - young`.
  - Classical MDS in `z` separated `young` and `old` donors: PERMANOVA $R^2 = 0.13$, $p = 0.004$; Procrustes bootstrap $r = 0.97$.
- **Sex DE positive control in CD4 T cells (`sex_de_and_stability.png`):**
  - Recovered `XIST` ($\log_2\text{FC} \approx -3.4$) and Y-chromosome transcripts (`RPS4Y1`, `DDX3Y`, `UTY`) at donor-bootstrap $P(|\text{LFC}| > 0.5) = 1.0$.
- **Two-seed cross-seed stability (`sex_de_and_stability.png`):**
  - `native_posterior` across two independent GPU fits on 83 biological proteins: median Spearman $r = 0.948$; latent `u` kNN overlap $= 0.42$.

---

## 3. Held-Out Query Mapping OOD Support Benchmark

*(Archived from `docs/guides/mudata_and_query.md`; figure: `query_ood.png`; held-out Mulè donors `d201`, `d256` projected onto an 18-donor reference trained with 15% modality dropout.)*

- **Full CITE-seq query:** `91.8%` `in_support`, `7.0%` `moderate_shift`, `1.1%` `severe_ood` (`8.2%` total `is_ood`).
- **RNA-only query (same cells):** `88.5%` `in_support`, `10.2%` `moderate_shift`, `1.3%` `severe_ood` (`11.5%` total `is_ood`).

---

## 4. DRVI Consensus vs. External Gene-Program Workflows (Qualitative Positioning Table)

*(Archived from `docs/guides/drvi_programs.md`; quantitative 6-dataset × 6-method results and rare-cell ablations are stored in `manuscript/notes/extracted_benchmarks_and_tables.md`, and publication figures in `manuscript/figures/fig_drvi_{6dataset_benchmark,rare_ablations,guide_summary}.{pdf,png,csv}`.)*

| Workflow | Best suited for | Strengths | Trade-offs |
| --- | --- | --- | --- |
| `HDProVI(decoder_mode="mlp")` *(default)* | Routine CITE-seq denoising, batch correction, query mapping, counterfactual DE | Fastest HDProVI training; strongest default integration and counterfactual fidelity | Latent coordinates are entangled (no per-dimension gene programs) |
| Single-seed `HDProVI(decoder_mode="drvi")` | Fast exploratory prototyping of split effects on one fit | 1× training cost; quick `get_split_effects()` / `test_split_effects()` screening | Seed-dependent recall, redundant splits, and inflated condition hits from raw `z` |
| Multi-seed `consensus_drvi_programs()` | De novo RNA gene-program discovery in count space for multi-donor CITE-seq | Highest precision and surface-protein coherence among consensus and external workflows with zero prior gene sets; eliminates redundant splits on planted-truth benchmarks and reduces raw-`z` redundancy on real cohorts; low batch leakage; flags single-donor and donor-shifted programs; pairs directly with `ambient_isotype` ADT denoising | Requires fitting 3–5 seeds (~3–5× single-fit wall time); co-expressed real-cohort programs can still correlate (`max_peer_usage_corr`) |
| `Vanilla DRVI` (Moinfar & Theis 2024) / `cNMF` | RNA-only program discovery or fastest GPU NMF screening | `cNMF` is fastest for RNA-only factorization and strong on RNA clustering NMI; `Vanilla DRVI` recovers many strict RNA splits under compact `n_latent` | RNA-only (much weaker surface-protein alignment); `cNMF` is sensitive to batch effects and lacks donor-level hierarchy |
| `MOFA-FLEX` (Qoku et al. 2025) / `SPECTRA` | Prior-informed pathway factor analysis or GP-smoothed spatial/temporal factors | Strong curated-pathway enrichment (`SPECTRA`) and explicit gene-set priors or spatial/temporal smoothers (`MOFA-FLEX`) | Linear or normalized likelihoods; lower cell-type specificity, lower sensitivity to rare single-donor programs, and higher batch leakage for non-negative `MOFA-FLEX` and `SPECTRA` (`mofaflex_signed` lowers batch leakage at the cost of lower specificity) |
| `Mowgli` | Paired RNA + ADT optimal-transport NMF on moderate-sized cohorts | Explicitly couples RNA and ADT via OT distances in a non-negative NMF basis | Slower scaling and greater sensitivity to optimizer and regularization choices on large multi-donor cohorts; weaker cell-type separation on heterogeneous atlases |
