# HDProVI

[![Tests][badge-tests]][tests]
[![Documentation][badge-docs]][documentation]

[badge-tests]: https://img.shields.io/github/actions/workflow/status/mdmanurung/hdprovi/test.yaml?branch=main
[badge-docs]: https://app.readthedocs.io/projects/hdprovi/badge/

**HDProVI** (*Hierarchical Denoising of Proteins via Variational Inference*) models multi-donor CITE-seq RNA and surface-protein counts in a two-level sample-aware latent space. Built on [scvi-tools][] (>= 1.5.2), it combines the totalVI multimodal likelihood ([Gayoso et al. 2021][totalvi]) with the MrVI sample hierarchy ([Boyeau et al. 2025][mrvi]) and empty-droplet / isotype-control protein denoising ([Sheng et al. 2022][scar]; [Mulè et al. 2022][dsb]):

- **`u`** is the cell state with donor differences reduced (for UMAPs, clustering, and reference mapping). It can still carry some donor information.
- **`z = z_base(u) + eps(u, sample)`** adds a sample-specific residual (for donor-level comparisons and counterfactual decoding).
- **`ambient_isotype`** (default) decomposes expected protein counts into `native` / `native_posterior`, `ambient`, and `nonspecific` parts with aggregate-robust Bayes foreground probabilities and optional unstained control anchoring.
- **Whole-transcriptome RNA denoising & batch correction** adds opt-in ambient RNA removal (`rna_ambient_profile`), a post-fit sparse `WholeTranscriptomeDecoder` for non-HVG genes (`O(nnz)` CSR), sparsity-preserving `get_batch_corrected_counts()` (with optional exact zero-preserving `scran_logcounts`, `pf_log1p_pf`, or `log1p_cp10k` normalization), and an opt-in interpretable split-additive RNA decoder (`decoder_mode="drvi"`) with multi-seed `consensus_drvi_programs()`.
- **Replicate-honest cohort inference** provides QLF-NB + pooled TMM differential abundance (`differential_abundance_test()`), covariate-adjusted donor-level Empirical-Bayes counterfactual DE (`differential_expression()`), and raw pseudobulk export (`export_pseudobulk()`).

## Installation

HDProVI requires Python 3.12+. Install from GitHub (see [installation][] for `uv`, GPU, and optional extras):

```bash
pip install git+https://github.com/mdmanurung/hdprovi.git
```

## Minimal example

```python
from hdprovi import HDProVI
from hdprovi.preprocessing import estimate_adt_ambient

# 1. Estimate ambient protein profile from unfiltered droplets (raw) and called cells (filtered)
ambient = estimate_adt_ambient(
    raw.X,
    raw_barcodes=raw.obs_names.to_numpy(),
    cell_barcodes=filtered.obs_names.to_numpy(),
    feature_names=raw.var_names.tolist(),
    adt_features=protein_names,
)

# 2. Register raw RNA counts (layer) and protein counts (obsm) — or use HDProVI.setup_mudata()
HDProVI.setup_anndata(
    adata,
    layer="counts",
    protein_expression_obsm_key="protein",
    sample_key="donor",
    batch_key="batch",
)

# 3. Fit the model (use protein_noise_model="totalvi" if you have neither empty droplets nor isotypes)
model = HDProVI(adata, sample_key="donor", ambient_profile=ambient, isotype_names=isotype_names)
model.train()

# 4. Write latents & denoised protein posteriors onto adata, get batch-corrected counts, and run diagnostics
model.populate_adata(adata)  # writes X_hdprovi_u, X_hdprovi_z, native_posterior, positive_probability
bc = model.get_batch_corrected_counts(adata)  # sparse CSR RNA + denoised protein
report = model.run_diagnostics(adata, marker_pairs={"CD3_PROT": "CD3D"})
```

## Documentation

| Guide | What it covers |
| --- | --- |
| [Quickstart][quickstart] | A no-download example (about 2 minutes), a single-sample fit on 10x 5k PBMCs, and choosing a protein noise model (`ambient_isotype`, `ambient`, `totalvi`). |
| [Scope and limits][scope] | What the package answers, modeling assumptions, when to choose another tool, and empirical limits. |
| [PBMC cohort showcase][pbmc] | End-to-end walkthrough on the public Mulè et al. (2022) human PBMC CITE-seq cohort (53,974 cells, 20 donors + unstained control, 87 proteins): denoising, Bayes gating, `run_diagnostics()`, and decontamination diffs. |
| [RNA denoising & batch correction][rna-bc] | Whole-transcriptome ambient RNA profiling, post-fit sparse `WholeTranscriptomeDecoder`, sparsity-preserving `get_batch_corrected_counts()`, and `get_rna_dispersion_diagnostics()`. |
| [Cohort statistics & DE][cohort] | Donor-aware differential abundance, sample-cloud MDS + PERMANOVA + null-floor audits, exploratory donor-bootstrapped DE, pseudobulk export, and multi-seed stability. |
| [Interpretable gene programs (DRVI)][drvi] | Opt-in `decoder_mode="drvi"`, multi-seed `consensus_drvi_programs()` with minimum-energy knockout, batch/sample-dominance diagnostics, and comparison with single-seed DRVI and MOFA-FLEX. |
| [MuData, partial panels & query mapping][query] | Multi-lane ambient profiling, native `MuData`, partial antibody panels / RNA-only donors, surgical query mapping (`ArchesMixin`), OOD diagnostics, and checkpoint save/load. |
| [API reference][api reference] | Complete reference for all public classes, methods, and preprocessing/diagnostic helpers. |

## Citation

An HDProVI paper is in preparation. Please cite the foundational methods:

- Gayoso A, Steier Z, Lopez R, et al. Joint probabilistic modeling of single-cell multi-omic data with totalVI. *Nature Methods* 18, 272–282 (2021). [doi:10.1038/s41592-020-01050-x][totalvi]
- Boyeau P, Hong J, Gayoso A, et al. Deep generative modeling of sample-level heterogeneity in single-cell genomics. *Nature Methods* 22, 2264–2274 (2025). [doi:10.1038/s41592-025-02808-x][mrvi]

If you use the `ambient` or default `ambient_isotype` protein noise models, also cite:

- Sheng C, Lopes R, Li G, et al. Probabilistic machine learning ensures accurate ambient denoising in droplet-based single-cell omics. *bioRxiv* (2022). [doi:10.1101/2022.01.14.476312][scar]
- Mulè MP, Martins AJ, Tsang JS. Normalizing and denoising protein expression data from droplet-based single cell profiling. *Nature Communications* 13, 2099 (2022). [doi:10.1038/s41467-022-29356-8][dsb]

## Support & license

Report bugs or feature requests on the [issue tracker][].

HDProVI is released under the BSD 3-Clause license. Derived in part from scvi-tools TOTALVI and MrVI; see `LICENSE`.

[totalvi]: https://doi.org/10.1038/s41592-020-01050-x
[mrvi]: https://doi.org/10.1038/s41592-025-02808-x
[scar]: https://doi.org/10.1101/2022.01.14.476312
[dsb]: https://doi.org/10.1038/s41467-022-29356-8
[scvi-tools]: https://scvi-tools.org/
[issue tracker]: https://github.com/mdmanurung/hdprovi/issues
[tests]: https://github.com/mdmanurung/hdprovi/actions/workflows/test.yaml
[documentation]: https://hdprovi.readthedocs.io
[installation]: https://hdprovi.readthedocs.io/en/latest/installation.html
[quickstart]: https://hdprovi.readthedocs.io/en/latest/quickstart.html
[scope]: https://hdprovi.readthedocs.io/en/latest/scope.html
[pbmc]: https://hdprovi.readthedocs.io/en/latest/guides/pbmc_showcase.html
[rna-bc]: https://hdprovi.readthedocs.io/en/latest/guides/rna_and_batch_correction.html
[cohort]: https://hdprovi.readthedocs.io/en/latest/guides/cohort_and_de.html
[drvi]: https://hdprovi.readthedocs.io/en/latest/guides/drvi_programs.html
[query]: https://hdprovi.readthedocs.io/en/latest/guides/mudata_and_query.html
[api reference]: https://hdprovi.readthedocs.io/en/latest/api.html
