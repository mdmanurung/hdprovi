"""End-to-end HDProVI multi-donor CITE-seq workflow.

Demonstrates the complete HDProVI feature set in one self-contained script:
  1. Per-sample ambient ADT profiling (``estimate_adt_ambient_per_sample``)
  2. Native ``MuData`` setup with partial-panel and RNA-only donors
  3. ``ambient_isotype`` fit, ``populate_adata``, Bayes posterior protein gating,
     and decontamination diffs
  4. RNA posterior intervals, sparsity-preserving batch-corrected counts,
     RNA dispersion diagnostics, and post-fit sparse ``WholeTranscriptomeDecoder``
  5. Unified executable diagnostics (``run_diagnostics``) and summary plots
  6. Design auditing (``check_design``), donor-aware DA, PERMANOVA/PERMDISP,
     divergence decomposition, and half-sample null-floor audit
  7. Ambient-clean shift attribution, sample covariate effects, donor-bootstrapped DE,
     and pseudobulk export for PyDESeq2 / edgeR / dreamlet
  8. Surgical Arches query mapping of an unseen RNA-only donor + OOD diagnostics

Run:
    python docs/examples/v2_multidonor_workflow.py [--epochs 150] [--out-dir ./hdprovi_demo]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import anndata as ad
import mudata as md
import numpy as np
import pandas as pd
import scvi

from hdprovi import (
    HDProVI,
    LaneAmbientInput,
    check_design,
    estimate_adt_ambient_per_sample,
    plot_decontamination_diff,
    plot_diagnostic_report,
)


def _build_synthetic_cohort(seed: int = 0) -> tuple[md.MuData, dict[str, LaneAmbientInput], dict[str, list[str]]]:
    """Generate a compact 8-donor synthetic CITE-seq MuData (6 full, 1 partial, 1 RNA-only)."""
    rng = np.random.default_rng(seed)
    n_genes, n_bio, n_iso = 60, 8, 2
    gene_names = [f"G_{i}" for i in range(n_genes)]
    bio_prots = [f"P_{i}" for i in range(n_bio)]
    iso_prots = ["IgG1_control", "IgG2a_control"]
    prot_names = [*bio_prots, *iso_prots]

    samples = [f"D_{i}" for i in range(8)]
    conditions = {s: ("treated" if i >= 4 else "control") for i, s in enumerate(samples)}
    batches = {s: f"B_{i % 2}" for i, s in enumerate(samples)}
    cell_types = ["T_cell", "B_cell", "Monocyte"]

    # Sample D_6 lacks P_0; D_7 is RNA-only (no protein modality measurements)
    measured_by_sample: dict[str, list[str]] = {s: list(prot_names) for s in samples[:6]}
    measured_by_sample["D_6"] = [p for p in prot_names if p != "P_0"]
    measured_by_sample["D_7"] = []

    rna_blocks, prot_blocks, obs_rows = [], [], []
    lanes: dict[str, LaneAmbientInput] = {}

    for sid in samples:
        cond = conditions[sid]
        batch = batches[sid]
        n_cells = 60
        amb_rates = np.full(len(prot_names), 1.0 / len(prot_names), dtype=np.float64)
        # Plant higher ambient soup on P_2 in treated donors (confounder test)
        amb_rates[2] *= 4.0 if cond == "treated" else 1.0
        amb_rates /= amb_rates.sum()

        for c in range(n_cells):
            ct = cell_types[c % len(cell_types)]
            g_rate = np.full(n_genes, 1.5, dtype=np.float64)
            p_rate = np.full(len(prot_names), 0.3, dtype=np.float64)
            if ct == "T_cell":
                g_rate[:5] += 8.0 if cond == "treated" else 2.5
                p_rate[0] += 35.0 if cond == "treated" else 10.0
                p_rate[1] += 25.0
            elif ct == "B_cell":
                g_rate[5:10] += 8.0
                p_rate[3] += 30.0
            else:
                g_rate[10:15] += 8.0
                p_rate[4] += 30.0

            rna_counts = rng.poisson(g_rate).astype(np.float32)
            if measured_by_sample[sid]:
                amb_c = rng.poisson(20.0 * amb_rates)
                stick = rng.gamma(shape=2.0, scale=1.5) if ct == "Monocyte" else rng.gamma(shape=1.0, scale=0.5)
                nsp = rng.poisson(stick * np.ones(len(prot_names)))
                nat = rng.poisson(p_rate)
                nat[-n_iso:] = 0
                prot_counts = (nat + amb_c + nsp).astype(np.float32)
                for j, p in enumerate(prot_names):
                    if p not in measured_by_sample[sid]:
                        prot_counts[j] = 0.0
            else:
                prot_counts = np.zeros(len(prot_names), dtype=np.float32)

            rna_blocks.append(rna_counts)
            prot_blocks.append(prot_counts)
            obs_rows.append({"sample": sid, "condition": cond, "batch": batch, "cell_type": ct})

        # Synthesize empty droplets for every CITE-seq donor (RNA-only D_7 needs none)
        if measured_by_sample[sid]:
            n_empty = 120
            empty_adt = rng.poisson(18.0 * amb_rates[None, :], size=(n_empty, len(prot_names))).astype(np.float32)
            cell_adt = np.vstack(prot_blocks[-n_cells:])
            raw_counts = np.vstack([cell_adt, empty_adt])
            raw_bcs = np.array(
                [f"{sid}_cell_{i}" for i in range(n_cells)] + [f"{sid}_empty_{i}" for i in range(n_empty)]
            )
            lanes[sid] = LaneAmbientInput(
                raw_counts=raw_counts,
                raw_barcodes=raw_bcs,
                cell_barcodes=raw_bcs[:n_cells],
                feature_names=prot_names,
                adt_features=prot_names,
            )

    obs = pd.DataFrame(obs_rows, index=[f"cell_{i}" for i in range(len(obs_rows))])
    for col in ("sample", "condition", "batch", "cell_type"):
        obs[col] = obs[col].astype("category")

    rna_ad = ad.AnnData(X=np.vstack(rna_blocks), obs=obs.copy(), var=pd.DataFrame(index=gene_names))
    rna_ad.layers["counts"] = rna_ad.X.copy()
    prot_ad = ad.AnnData(
        X=np.vstack(prot_blocks), obs=pd.DataFrame(index=obs.index), var=pd.DataFrame(index=prot_names)
    )
    prot_ad.layers["counts"] = prot_ad.X.copy()
    mdata = md.MuData({"rna": rna_ad, "prot": prot_ad})
    mdata.obs = obs.copy()
    return mdata, lanes, measured_by_sample


def main() -> None:
    """Run the full HDProVI multi-donor workflow on a synthetic CITE-seq MuData."""
    parser = argparse.ArgumentParser(description="End-to-end HDProVI multi-donor workflow example.")
    parser.add_argument("--epochs", type=int, default=150, help="Training epochs for the reference fit.")
    parser.add_argument("--accelerator", type=str, default="auto", help="Lightning accelerator ('auto', 'gpu', 'cpu').")
    parser.add_argument(
        "--out-dir", type=Path, default=None, help="Optional directory for diagnostic plots and checkpoints."
    )
    args = parser.parse_args()

    scvi.settings.seed = 0
    mdata, lanes, measured_by_sample = _build_synthetic_cohort(seed=0)
    isotypes = ["IgG1_control", "IgG2a_control"]

    # 1. Design check + per-sample ambient calibration
    design = check_design(mdata, sample_key="sample", covariate_keys=["condition"], batch_key="batch")
    print("Cohort design:\n", design.to_string(index=False))

    ambient = estimate_adt_ambient_per_sample(
        lanes,
        adt_features=list(mdata.mod["prot"].var_names),
        index_key="sample",
        method="umi_window",
    )

    # 2. Setup MuData and fit ambient_isotype model with partial-panel & RNA-only masking
    HDProVI.setup_mudata(
        mdata,
        rna_layer="counts",
        protein_layer="counts",
        sample_key="sample",
        batch_key="batch",
        modalities={"rna_layer": "rna", "protein_layer": "prot"},
    )
    model = HDProVI(
        mdata,
        sample_key="sample",
        protein_noise_model="ambient_isotype",
        ambient_profile=ambient,
        isotype_names=isotypes,
        measured_proteins_by_sample=measured_by_sample,
        n_latent=8,
        n_latent_u=6,
        n_latent_sample=4,
    )
    model.train(max_epochs=args.epochs, accelerator=args.accelerator, batch_size=64)

    # 3. Populate latents/posteriors, gate proteins, inspect RNA/batch-corrected/WT readouts & diagnostics
    model.populate_adata(mdata, n_draws=5)
    calls = model.gate_proteins(mdata, threshold=0.5, n_draws=5)
    rna_post = model.get_rna_posterior(mdata, gene_list=["G_0", "G_5"], n_draws=5)
    bc = model.get_batch_corrected_counts(mdata, mode="ratio", n_draws=5)
    disp = model.get_rna_dispersion_diagnostics(mdata, min_mean=0.05)
    wt_dec = model.fit_whole_transcriptome_decoder(
        mdata,
        layer="counts",
        min_cells=5,
        epochs=15,
        batch_size=64,
        accelerator=args.accelerator,
    )
    wt_pred = wt_dec.predict(mdata, layer="counts", compute_batch_corrected=True)
    report = model.run_diagnostics(mdata, cell_type_key="cell_type", marker_pairs={"P_0": "G_0"}, n_draws=5)
    diff = model.get_decontamination_diff(mdata, group_key="sample", n_draws=5)
    print(
        f"Gated calls shape: {calls.shape} | BC RNA CSR nnz={bc['rna'].nnz} "
        f"| WT CSR nnz={wt_pred['bc_ratio'].nnz} | RNA post keys={sorted(rna_post.keys())} "
        f"| High-het genes={int(disp['high_heterogeneity_flag'].sum())} "
        f"| Diagnostic flags: {[f.code for f in report.flags]}"
    )
    print("Per-sample decontamination summary:")
    print(diff["sample_summary"].head(4).to_string())
    print("Top decontamination features (overall):")
    overall_feature_diff = model.get_decontamination_diff(mdata, group_key=None, n_draws=5)["feature_diff"]
    print(overall_feature_diff.head(4).to_string())

    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig1 = plot_diagnostic_report(report, save_path=str(args.out_dir / "diagnostics.png"))
        fig2 = plot_decontamination_diff(
            overall_feature_diff,
            diff["cell_diff"],
            sample_ids=mdata.obs["sample"].astype(str).to_numpy(),
            save_path=str(args.out_dir / "decontamination_diff.png"),
        )
        plt.close(fig1)
        plt.close(fig2)

    # 4. Cohort statistics: DA (QLF-NB + TMM), divergence, PERMANOVA/PERMDISP, decomposition, null-floor audit
    da = model.differential_abundance_test(
        "condition", "cell_type", mdata, covariates=["batch"], min_samples_per_group=4
    )
    div = model.get_sample_divergence(mdata, k=10, latent="z")
    emb = model.get_sample_embedding(divergence=div, n_bootstrap=5)
    perm = model.sample_group_test("condition", divergence=div, adata=mdata, batch_key="batch", min_samples_per_group=4)
    decomp_div = model.decompose_sample_divergence("cell_type", adata=mdata, k=10)
    audit = model.audit_sample_effects(adata=mdata, k=10, n_splits=2)
    print(
        f"DA min p={da['pvalue'].min():.3g} | PERMANOVA R2={perm['permanova']['R2']:.3f} "
        f"(p={perm['permanova']['pvalue']:.3g}) | Audit SNR={audit['signal_to_noise_ratio']:.2f} "
        f"| MDS dims={emb.shape} | Decomp vars={list(decomp_div.data_vars)} "
        f"| Decomp covered_mass={float(decomp_div['covered_mass'].min()):.2f}"
    )

    # 5. Ambient-clean shift attribution, sample covariate effects, donor-bootstrapped DE & pseudobulk
    shifts = model.attribute_sample_shifts(
        mdata,
        group1="treated",
        group2="control",
        group_key="condition",
        cell_type_key="cell_type",
        marker_pairs={"P_0": "G_0"},
    )
    cov_eff = model.get_sample_covariate_effects(
        mdata, sample_cov_keys=["condition"], include_features=True, cell_type_key="cell_type"
    )
    de = model.differential_expression(
        mdata,
        group1="treated",
        group2="control",
        group_key="condition",
        cell_type_key="cell_type",
        cell_type="T_cell",
        n_bootstrap=200,
    )
    pb = model.export_pseudobulk(mdata, cell_type_key="cell_type", min_cells=10, n_draws=5)
    top_prot = de["protein"].index[0]
    print(
        f"Shift summary rows={len(shifts['summary'])} | Covariate effects={list(cov_eff.data_vars)} "
        f"| DE T_cell top protein={top_prot} (eb_lfc={de['protein']['eb_lfc'].iloc[0]:.2f}, "
        f"is_de_eb={bool(de['protein']['is_de_eb'].iloc[0])}, lfc_mean={de['protein']['lfc_mean'].iloc[0]:.2f}) "
        f"| Pseudobulk cell types={sorted(pb.keys())}"
    )

    # 6. Surgical query mapping of an unseen RNA-only donor onto the trained reference
    q_rna = mdata.mod["rna"][:40].copy()
    q_rna.obs["sample"] = "Q_RNA_ONLY"
    q_md = md.MuData({"rna": q_rna})
    q_md.obs["sample"] = "Q_RNA_ONLY"
    q_md.obs["batch"] = "B_0"
    prepared_q = HDProVI.prepare_query_mudata(q_md, model)
    q_model = HDProVI.load_query_data(prepared_q, model)
    q_model.train(max_epochs=4, accelerator=args.accelerator, batch_size=32)
    ood = q_model.get_query_ood_diagnostics(q_model.adata)
    print(f"Query mapped cleanly: n_cells={len(ood)}, mean kNN dist to ref={ood['knn_distance_to_ref'].mean():.3f}")


if __name__ == "__main__":
    main()
