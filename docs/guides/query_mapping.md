# Query mapping, OOD & checkpoints

## When to use

Use surgical query-to-reference mapping (`ArchesMixin`) to project new donors — whether full CITE-seq, partial antibody panel, or RNA-only — onto a trained HDProVI reference without altering reference weights or reference sample embeddings.

## Map an AnnData or MuData query

```python
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from hdprovi import HDProVI

# AnnData query (use prepare_query_mudata(q_mdata, ref_model, rna_mod="gex", prot_mod="adt") for MuData)
prepared = HDProVI.prepare_query_anndata(query_adata, ref_model)
q_model = HDProVI.load_query_data(
    prepared,
    ref_model,
    ambient_profile=query_ambient,  # omit for RNA-only queries; partial-panel queries can pass their own subset profile
)
q_model.train(max_epochs=30)
ood = q_model.get_query_ood_diagnostics(prepared)

# Visualize reference vs. query cells in u and inspect OOD distances
u_ref = ref_model.get_latent_representation()
u_q = q_model.get_latent_representation(prepared)
pca = PCA(n_components=2, random_state=0).fit(u_ref)
fig, ax = plt.subplots(figsize=(5.5, 4.2))
ax.scatter(*pca.transform(u_ref).T, s=15, c="#cccccc", label="Reference")
ax.scatter(*pca.transform(u_q).T, s=30, c=ood["is_ood"].map({False: "#1b9e77", True: "#e41a1c"}), label="Query")
ax.set_xlabel("u PC1")
ax.set_ylabel("u PC2")
ax.legend(frameon=False)
```

```{figure} ../_static/user_guide/query_ood.png
:alt: Query cells projected onto reference u PCA on the left and kNN distance to reference boxplots comparing CITE-seq vs. RNA-only queries on the right.
:width: 100%

Left: CITE-seq and RNA-only query cells projected into the reference cell-state space `u` (red circles mark cells flagged `is_ood`). Right: `knn_distance_to_ref` distributions against the 95th-percentile reference threshold, illustrating why RNA-only queries naturally show higher OOD shares than matched CITE-seq queries.
```

## Save, load & migrate legacy checkpoints

{meth}`~hdprovi.HDProVI.save` writes `v2.0` sidecar metadata (`hdprovi_meta.json`, `ambient_profile.json`, `sample_protein_mask.npz`, and `ref_u_posterior.npy`), so query mapping and OOD diagnostics give identical results from an in-memory reference or from a saved folder:

```python
# Save and reload a v2.0 model
model.save("my_hdprovi_model", overwrite=True, save_anndata=True)
reloaded = HDProVI.load("my_hdprovi_model")

# Upgrade a v1.0 or pre-rename MrTotalVI checkpoint to v2.0 sidecar format
HDProVI.convert_legacy_save("old_v1_dir", "upgraded_v2_dir", overwrite=True)
```

## How to read & caveats

- **Interpreting `is_ood` across modalities**: `is_ood` marks cells farther from the reference in `u` than 95% of reference cells are from each other. RNA-only queries get more flags than the same cells with protein (on one PBMC cohort, hiding protein raised the flagged share from 7% to 22% in one donor and from 10% to 50% in another). Do not compare OOD shares across different query modalities.
- **Unseen batch, panel, or label values**: Unseen query categories are mapped cleanly to a reference fallback with a warning while preserving the original query values in `obs[col + "_query"]`.
- **Legacy v1.0 folders**: A folder saved by `1.0.0` does not store `ref_u_posterior.npy`; load it with its training data and pass the loaded model to `load_query_data()`, or migrate it with `HDProVI.convert_legacy_save()` first.
