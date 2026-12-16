# Quickstart

HDProVI models CITE-seq RNA and protein counts together with a sample-aware latent space. It combines the totalVI likelihood {cite:p}`Gayoso_2021` with the two-level latent space of MrVI {cite:p}`Boyeau_2025`.

- `u` is the cell state. Use it for maps, clustering and integration.
- `z = z_base(u) + eps(u, sample)` adds a sample-specific residual. Use it for questions about donors.

```{figure} _static/architecture.svg
:alt: Schematic of the HDProVI architecture, from counts and sample label through u and z to the RNA and protein likelihoods.
:width: 100%

The encoder reads RNA counts, protein counts and the sample label and gives `u`. An attention block over `u` and a learned sample embedding gives the residual `eps`. The totalVI decoder reads `z`, batch and library size. The box under Protein is the default `ambient_isotype` protein model. It needs an ambient profile and isotype names; without them, set `protein_noise_model="totalvi"`.
```

## Install

```bash
pip install git+https://github.com/mdmanurung/hdprovi.git
```

hdprovi is not on PyPI yet. It needs Python 3.12 or newer and scvi-tools 1.5.2. See [installation](installation.md) for uv and GPU setups.

## Fit a model

Register the sample and batch columns, then fit. RNA and protein inputs must be raw, non-negative, integer-like counts.

```python
from hdprovi import HDProVI

HDProVI.setup_anndata(
    adata,
    protein_expression_obsm_key="protein",
    sample_key="donor",
    batch_key="batch",
)
model = HDProVI(adata, sample_key="donor", protein_noise_model="totalvi")  # no empty droplets or isotype controls
model.train()

u = model.get_latent_representation()  # cell state, for maps and clustering
z = model.get_latent_representation(give_z=True)  # donor-aware
```

`z` separates donors far more than totalVI does, as upstream MrVI does, also in cell types with no donor effect. Do not read a distance in `z` as a donor difference by itself.

This fit uses the totalVI mixture, which needs no empty droplets. The next section shows the default `ambient_isotype` model.

## Denoise proteins: the ambient isotype default

The default `protein_noise_model="ambient_isotype"` needs two things: an ambient profile from the empty droplets and the names of the isotype controls. Without both the constructor raises `ValueError`; pass `protein_noise_model="totalvi"` to fit without them.

```python
from hdprovi.preprocessing import estimate_adt_ambient

# raw holds every unfiltered droplet with RNA and ADT features; cells are the called cells
profile = estimate_adt_ambient(
    raw.X, raw.obs_names.to_numpy(), cells.obs_names.to_numpy(), raw.var_names.tolist(), adt_features=adt_names
)
model = HDProVI(adata, sample_key="donor", ambient_profile=profile, isotype_names=isotype_names)
model.train()

native = model.get_protein_noise_decomposition()["native"]  # denoised counts, cells x proteins
```

```{figure} _static/architecture_ambient-isotype.svg
:alt: Schematic of the protein noise model with protein_noise_model="ambient_isotype": ambient, nonspecific and native parts of the protein mean.
:width: 100%

The `ambient_isotype` protein model. A burden encoder reads the protein counts and scales the ambient profile `a` into `A = c · a`. An isotype encoder gives a nonspecific term `N`. The native part `S` comes from the decoder. Isotype controls are fitted with background only.
```

`ambient_isotype` models each count as foreground plus ambient plus a nonspecific term. The ambient part comes from the empty-droplet profile. The nonspecific part is driven by the isotype controls, which are fitted with background only. [How the ambient isotype model works](ambient_isotype.md) gives the equations and a plate diagram. `docs/examples/first_fit.py` runs this end to end on one public 10x data set.

To gate proteins with exact Bayes posterior positivity ($P(\text{fg} \mid y, z, c, h)$) and inspect pre/post decontamination diffs:

```python
decomp = model.get_protein_noise_decomposition(n_samples=10)
pos_prob = decomp["positive_probability"]  # Bayes posterior positivity
calls = model.gate_proteins(threshold=0.5)  # nullable boolean DataFrame

# Unified executable diagnostic report & scCustomize-style decontamination diffs
# (cell_type_key and marker_pairs are optional; names must match your obs, protein, and var_names)
report = model.run_diagnostics(adata, cell_type_key="cell_type", marker_pairs={"CD3_TotalSeqB": "CD3E"})
print(report.to_markdown())
diff = model.get_decontamination_diff(adata, groupby="donor")
model.add_decontamination_diff(adata, inplace=True)  # writes hdprovi_* metrics to adata.obs

# Optional figures (requires matplotlib / `hdprovi[plots]`)
fig_diag = report.plot(save_path="diagnostics.png")
fig_diff = report.plot_decontamination(save_path="decontamination_diff.png")
```

The model can leave some proteins flat, so check `report.switched_off_proteins` and `diff["feature_diff"]` before you read a protein as absent. Note that the default `p95_fg_prob < 0.10` collapse rule is computed over all measured cells, so a marker restricted to a rare cell population (<5% of cells, e.g., pDCs) can be flagged even when positive cells are cleanly separated; inspect the flag message and `DiagnosticThresholds` if you have rare-population markers.

## Multi-donor MuData, per-lane ambient & partial panels

For multi-donor or hashed-lane CITE-seq cohorts — including cohorts with partial antibody panels or RNA-only donors — estimate per-sample or per-lane ambient profiles and register a `MuData` object directly:

```python
from hdprovi import HDProVI, LaneAmbientInput, estimate_adt_ambient_per_sample

lanes = {
    "lane_1": LaneAmbientInput(
        raw_counts=raw_1.X,
        raw_barcodes=raw_1.obs_names.to_numpy(),
        cell_barcodes=cells_1.obs_names.to_numpy(),
        feature_names=raw_1.var_names.tolist(),
        adt_features=adt_names,
    ),
    # ... one LaneAmbientInput per sample or hashed lane
}
# Use index_key="sample" for per-sample lanes or index_key="lane" for hashed multi-donor lanes;
# method="scar" (default, whole-transcriptome) or method="umi_window" (ADT-only matrices).
ambient = estimate_adt_ambient_per_sample(
    lanes, adt_features=adt_names, index_key="lane", shrinkage="empirical_bayes"
)

HDProVI.setup_mudata(
    mdata,
    rna_layer="counts",
    protein_layer="counts",
    sample_key="donor",
    batch_key="batch",
    modalities={"rna_layer": "rna", "protein_layer": "prot"},
)
model = HDProVI(
    mdata,
    sample_key="donor",
    ambient_profile=ambient,
    isotype_names=isotype_names,
    measured_proteins_by_sample=measured_by_donor,  # dict[donor -> measured protein names] (empty list for RNA-only)
)
print(model.sample_noise_modes_)  # resolved per-donor mode: ambient_isotype -> ambient -> rna_only
model.train()
```

Unmeasured proteins are returned as `NaN` by default (`mask_unmeasured=True`); pass `mask_unmeasured=False` to `get_protein_noise_decomposition()` to inspect imputed native protein counts. A complete runnable multi-donor script covering every v2.0 feature sits in `docs/examples/v2_multidonor_workflow.py`.

## Denoise proteins without empty droplets

Set `protein_noise_model="totalvi"`. With the default and no `ambient_profile` or `isotype_names`, the constructor raises `ValueError`.

With `totalvi`, `native` is the foreground excess over background and is exactly 0 for a protein whose foreground scale the fit left at 1. On one CITE-seq set it was about 0 in every cell for 6 to 11 proteins, on a second for 26 to 50 of 277, and on a third for 0 to 2. Check `report.switched_off_proteins` or `native.max() < 1e-3` per protein before you read a protein as absent.

## Compare samples

```python
from hdprovi import check_design, sample_group_test

design = check_design(
    adata.obs, sample_key="donor", covariate_keys=["condition"], donor_key="subject", batch_key="batch"
)
# Design-aware differential abundance (supports donor_key, strata_key, and sample_subset)
da = model.differential_abundance_test(
    sample_cov_key="condition", groupby="cell_type", donor_key="subject", strata_key="batch"
)
distances = model.get_local_sample_distances(space="protein_native", groupby="cell_type", keep_cell=False)
shifts = model.attribute_sample_shifts(group1="disease", group2="control", group_key="condition")
cov_effects = model.get_sample_covariate_effects(
    sample_cov_keys=["condition"], include_features=True, groupby="cell_type"
)
```

### Embed and test sample clouds

`get_sample_divergence` measures how far apart two samples’ cell clouds are in `z` (default) or `u` (`latent="u"`), `get_sample_embedding` turns the matrix into coordinates by classical MDS with optional Procrustes bootstrap stability (`stability_n_boot`), `sample_group_test` runs design-aware PERMANOVA/PERMDISP, `decompose_sample_divergence` separates composition from cell-state shifts, and `audit_sample_effects` estimates the half-sample null floor.

```python
# Adjust min_cells and k to your cohort's sample sizes (samples below min_cells are dropped)
divergence = model.get_sample_divergence(dens="KNN", k=50, min_cells=500, max_cells_per_sample=2000)
embedding = model.get_sample_embedding(divergence=divergence, stability_n_boot=25)
share = embedding.attrs["variance_share"]  # share of the whole configuration carried by each axis
perm = sample_group_test(divergence, adata.obs, sample_key="donor", group_key="condition", batch_key="batch")
# Split divergence into composition vs within-type cell-state shift (use method="knn" to avoid gaussian ridge sensitivity)
decomp_div = model.decompose_sample_divergence("cell_type", method="knn", k=20)
audit = model.audit_sample_effects()
```

Read the plot with these limits:

- **Axis shares.** Use `variance_share` on the axis labels. Two axes often carry well under half of the variance. `negative_share` is above 0 when the divergence is not a metric, as it is not.
- **Cells per sample.** The k-NN estimator uses distances to the k-th neighbour, which grow when a sample has few cells, so a small sample can look far from all the others. A sample needs more than `k` cells or it gets NaN and is left out, by name. Use `min_cells` to leave small samples out and `max_cells_per_sample` to put every sample on one footing; the `n_cells` column shows what each sample contributed.
- **Which latent.** The embedding defaults to `z`, which carries each sample's own effect. Pair it with `audit_sample_effects()` or compare against `latent="u"` before interpreting donor separation.
- **Design awareness.** Group tests require replicate donors; check `check_design()` for effective donor counts and batch aliasing.

### Differential expression & pseudobulk export

For formal replicate-aware hypothesis testing (PyDESeq2, edgeR, dreamlet), export donor-by-cell-type pseudobulk tables directly:

```python
pb = model.export_pseudobulk(
    groupby="cell_type"
)  # dict[cell_type, AnnData] with RNA in .X/.layers["counts"] and proteins in .obsm["protein_raw"|"protein_native"|"protein_gated"]
```

For quick exploratory donor-level contrasts directly from ambient-clean counterfactual decoding, pass explicit `group1` and `group2` to `model.differential_expression(group1=..., group2=..., group_key="condition", cell_subset_key="cell_type", cell_subset="T_cell")`. Note that default `expected_fdr` is not calibrated error control on real cohorts; pass `n_permutations` for empirical donor-label permutation p-values, or use `export_pseudobulk()` with PyDESeq2/edgeR/dreamlet. Ungrouped cell-level `differential_expression()` remains disabled to avoid cell-level pseudoreplication.

### Multi-seed uncertainty & stability

To quantify training-seed variability across multiple fits (`scvi.settings.seed = 0, 1, ...`), combine counterfactual draws and summarize protein/latent stability across seeds:

```python
from hdprovi import combine_hdprovi_seed_results, latent_stability, summarize_protein_seed_stability
from hdprovi.diagnostics import check_seed_stability

cf_by_seed = {
    seed: m.sample_counterfactual_expression(adata, target_samples=["D_0", "D_1"], n_samples=10, random_state=seed)
    for seed, m in models_by_seed.items()
}
combined = combine_hdprovi_seed_results(cf_by_seed)  # total variance = within-seed + between-seed
prot_stab = summarize_protein_seed_stability({s: m.get_protein_noise_decomposition() for s, m in models_by_seed.items()})
lat_stab = latent_stability({s: m.get_latent_representation() for s, m in models_by_seed.items()})
seed_report = check_seed_stability({s: m.get_latent_representation() for s, m in models_by_seed.items()})
```

## Map new query donors onto a reference

```python
prepared = HDProVI.prepare_query_anndata(query_adata, ref_model)
q_model = HDProVI.load_query_data(
    prepared, ref_model, ambient_profile=query_ambient
)  # omit ambient_profile for RNA-only queries; partial-panel queries can pass a profile over their own measured proteins
q_model.train(max_epochs=30)
ood = q_model.get_query_ood_diagnostics(prepared)
```

For `MuData` queries (including queries whose modality names differ from the reference), use `HDProVI.prepare_query_mudata(query_mdata, ref_model, rna_mod="gex", prot_mod="adt")` before `HDProVI.load_query_data()`. Unseen query batch, panel, or label values are mapped cleanly to a reference fallback with a warning while preserving the original query values in `obs[col + "_query"]`.

`is_ood` marks a cell farther from the reference in `u` than 95% of reference cells are from each other. RNA-only queries get more flags than the same cells with protein: on one PBMC set, hiding protein raised the flagged share from 7% to 22% and from 10% to 50% in two held-out donors. Do not compare the share between modalities.

`save()` writes the reference cells’ `u` to `ref_u_posterior.npy` (one row per cell) in the model folder, so a saved reference or query model gives the same flags after loading. `load_query_data()` gives the same query model from a loaded reference and from its folder, for the same seed.

A folder saved by 1.0.0 does not record its training cells. `prepare_query_anndata()` and `prepare_query_mudata()` do not read such a folder, so load it with its data and pass the model, or run `HDProVI.convert_legacy_save()` first. `get_query_ood_diagnostics()` raises unless the folder holds its own AnnData (`save_anndata=True`) and you load it without `adata`, or you train the reference again. For a 1.0.0 reference with one ambient profile per batch or lane, load it with its training data and pass the loaded model to `load_query_data()`.

A checkpoint written during training (for example by scvi’s `SaveCheckpoint`) holds no `ref_u_posterior.npy`. Load it with the training data and pass the model.

Legacy `v1.0` and pre-rename checkpoints can be upgraded to `v2.0` sidecar format via `HDProVI.convert_legacy_save(old_dir, new_dir)`.

## Save, load & hyperparameter search

Save and reload models with `v2.0` sidecar metadata (`hdprovi_meta.json`, `ambient_profile.json`, `sample_protein_mask.npz`, `ref_u_posterior.npy`):

```python
model.save("my_hdprovi_model", overwrite=True, save_anndata=True)
reloaded = HDProVI.load("my_hdprovi_model")
```

To tune hyperparameters with Ray Tune (requires the `autotune` extra; cap CPUs first on shared machines):

```python
import ray
from ray import tune
from hdprovi import run_autotune

ray.init(num_cpus=4, ignore_reinit_error=True)
exp = run_autotune(
    adata,
    metrics="validation_loss",
    mode="min",
    search_space={
        "model_params": {"sample_key": "donor", "n_latent": tune.choice([16, 30]), "n_latent_u": 10},
        "train_params": {"max_epochs": 50, "batch_size": 128},
    },
    num_samples=4,
    protein_noise_model="ambient_isotype",
    ambient_profile=profile,
    isotype_names=isotype_names,
    resources={"cpu": 2, "gpu": 0},
    ignore_reinit_error=True,
)
```
