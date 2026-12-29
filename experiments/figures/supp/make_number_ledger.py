"""Purpose: write every number the manuscript text quotes from the live tables, with its basis, to one markdown file.
Run:     python experiments/figures/supp/make_number_ledger.py
Inputs:  output/tables/*.tsv|json [fig scripts and make_ed_and_tables.py]
Outputs: output/tables/number_ledger.md   [item, value, basis (denominator, unit, seeds, scope)]
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

T = Path(__file__).resolve().parents[1] / "output/tables"
rows: list[tuple[str, str, str]] = []


def add(item: str, value, basis: str) -> None:
    rows.append((item, value if isinstance(value, str) else f"{value:.4g}", basis))


def rd(name: str) -> pd.DataFrame:
    return pd.read_csv(T / name, sep="\t")


def ms(s: pd.Series) -> str:
    return f"{s.mean():.3g} ± {s.std(ddof=1):.2g} (n={s.notna().sum()})" if s.notna().sum() > 1 else f"{s.mean():.3g} (n={s.notna().sum()})"


# Fig. 2: per dataset and arm, mean ± SD over the 5 training seeds
f2 = rd("fig2_summary.tsv")
for (ds, arm), g in f2.groupby(["dataset", "arm"]):
    for col in ("removal", "positive_score", "pos_rank_rho", "n_dead", "lineage_auroc"):
        if g[col].notna().any():
            add(f"fig2 {ds} | {arm} | {col}", ms(g[col]), "mean ± SD(ddof=1) over training seeds; Raw/CLR/dsb are single fits")
ho = rd("fig2_heldout_iso.tsv")
for col in ho.columns[1:]:
    add(f"fig2 mule held-out isotype run | {col}", ms(ho[col]), "5 seeds, unstained cells kept out of training, isotype not declared")

co = rd("fig2_coexpression.tsv")
for (ds, pair, role, arm), g in co.groupby(["dataset", "pair", "role", "arm"]):
    if ds in ("mule", "pdc101"):
        add(f"fig2 coexp {ds} {pair} ({role}) | {arm}", f"fdp_tpr95 {ms(g['fdp_tpr95'])}; dp>=1 {ms(g['dp_ge1'])}; dp>=3 {ms(g['dp_ge3'])}; NaN fdp in {int(g['fdp_tpr95'].isna().sum())}/{len(g)} fits", "share of eligible cells; fdp_tpr95 is NaN where 95% TPR is not reachable")
gp = rd("fig2_gating_prob.tsv")
for (ds, role), g in gp.groupby(["dataset", "role"]):
    add(f"fig2 gating {ds} {role} median p_pos", ms(g["p_pos_median"]), "median over cells of the lineage, mean over seeds")

# Fig. 3
st = rd("fig3_seed_stability.tsv")
for _, r in st.iterrows():
    add(f"fig3 seed stability | {r['arm']}", f"u {r['u_dist_spearman_mean']:.3f}; native {r['native_spearman_mean']:.3f}", "pairwise Spearman over 10 seed pairs, Mulè stained cells")
lm = rd("fig3_latent_metrics.tsv")
for (ds, arm), g in lm.groupby(["dataset", "arm"]):
    add(f"fig3 latent {ds} | {arm}", f"bio {ms(g['scib_bio'])}; batch {ms(g['scib_batch'])}; capture mixing {ms(g['capture_mixing'])}", "scIB on 20,000 cells, 5 seeds")
if (T / "fig3_z_donor_slope.tsv").exists():
    zs = rd("fig3_z_donor_slope.tsv")
    for arm, g in zs.groupby("arm"):
        add(f"fig3 z donor-program slope | {arm}", ms(g["z_donor_slope"]), "sim_realistic, 5 seeds")
sc = rd("fig3_scaling.tsv")
for _, r in sc.iterrows():
    add(f"fig3 scaling {int(r['n_cells'])} cells | {r['arm']}", f"{r['elapsed_sec']:.0f} s; {r['peak_vram_mib']:.0f} MiB", "one seed, 150 epochs; " + str(r.get("note", "")))

# Fig. 4
em = rd("fig4_sample_embedding.tsv") if (T / "fig4_sample_embedding.tsv").exists() else pd.DataFrame()
if len(em):
    add("fig4 donors by sex", f"{int((em['sex'] == 'M').sum())} M / {int((em['sex'] == 'F').sum())} F", "Mulè stained donors in the embedding")
gt, au = rd("fig4_group_test.tsv").iloc[0], rd("fig4_audit_snr.tsv").iloc[0]
add("fig4 PERMANOVA age_group", f"R2 {gt['r2']:.3f}, p {gt['p_value']:.3g}", "Mulè, 999 permutations, not blocked by batch")
add("fig4 audit SNR", au["snr"], "between-donor over same-donor half-split divergence")
dn = rd("fig4_decompose_null.tsv")
for m, g in dn.groupby("method"):
    add(f"fig4 half-split null | {m}", ms(g["total_kl"]), "nats, one value per donor")
nl = rd("fig4_de_null_100.tsv")
for design, g in nl.groupby("split_design"):
    for col in ("rna_hits_wilcoxon", "rna_hits_wilcoxon_lfc", "rna_hits_pc001", "rna_hits_pc05", "rna_hits_eb", "protein_hits_pc05", "protein_hits_eb"):
        if col in g.columns:
            add(f"fig4 null splits with >=1 hit | {design} | {col}", f"{100 * (g[col] > 0).mean():.1f}% of {len(g)} splits; mean hits {g[col].mean():.2f}", "10-vs-10 donor-label splits, all reported")
sx = pd.read_csv(T / "fig4_sex_de.tsv", sep="\t", index_col=0)
called = sx[sx["is_de_fdr"].astype(bool)]
auto = [g for g in called.index if g not in {"XIST", "RPS4Y1", "DDX3Y", "UTY", "EIF1AY", "KDM5D", "ZFY", "USP9Y", "NLGN4Y", "TTTY14", "TXLNGY", "LINC00278"} ]
add("fig4 sex DE HDProVI calls", f"{len(called)} genes at FDR; {len(auto)} not on the short sex-gene list (check against edgeR)", "CD4 T cells, F vs M")
for eng in ("edger", "pydeseq2"):
    if f"{eng}_fdr" in sx:
        add(f"fig4 sex DE {eng} FDR<0.05", int((sx[f"{eng}_fdr"] < 0.05).sum()), "donor pseudobulk, genes tested by the engine")
ph = json.loads((T / "fig4_philox_invariance.json").read_text())
for k, v in ph.items():
    if "max_abs" in k:
        add(f"fig4 philox {k}", v, "counterfactual draws for 96 cells, 20 target samples")
e5 = rd("ed5_de_power_fdr.tsv")
for _, r in e5.iterrows():
    add(f"ed5 {r['method']} N={int(r['n_donors_per_group'])}", f"recall {r['tpr_planted_de']:.2f}; FDP {r['empirical_fdp']:.2f}; called {int(r['n_called'])}", "sim_realistic, planted donor program, balanced over condition")

# Fig. 5
ood = rd("fig5_query_ood_tiers.tsv")
for ds, g in ood.groupby("dataset"):
    add(f"fig5 OOD {ds}", f"median ratio {g['distance_ratio'].median():.2f}; severe {100 * (g['support_tier'] == 'severe_ood').mean():.1f}%; in_support {100 * (g['support_tier'] == 'in_support').mean():.1f}%", f"{len(g)} query cells")
al = rd("fig5_modality_dropout_alignment.tsv")
for _, r in al.iterrows():
    add(f"fig5 alignment {r['arm']}", f"L2 {r['u_l2_mean']:.3f}; cos {r['cosine_mean']:.4f}; OOD CITE {r['ood_cite_pct']:.2f}% vs RNA {r['ood_rna_pct']:.2f}%", "held-out donors d201, d256, one seed")
fz = json.loads((T / "fig5_ref_freeze_audit.json").read_text())
for ds, v in fz.items():
    add(f"fig5 freeze audit {ds}", f"max diff {v.get('max_ref_diff_any', v.get('max_ref_param_diff')):.3g} over {v.get('n_tensors_compared', 'n/a')} tensors", "reference rows of every shared tensor")

# Fig. 6
dg = json.loads((T / "fig6_diagnostics_summary.json").read_text())
add("fig6 diagnostics", f"{dg['status']}; {dg['n_flags']} flags; {dg['n_switched_off']} switched off; {dg['n_dead_proteins']} dead", dg.get("dead_protein_basis", "n/a"))
g6 = json.loads((T / "fig6_group_test.json").read_text())
add("fig6 PERMANOVA PSO vs Healthy", f"R2 {g6['permanova_r2']:.4f}, p {g6['permanova_p']:.3f}; PERMDISP p {g6['permdisp_p']:.3f}", f"{g6['n_pso']} PSO vs {g6['n_healthy']} Healthy donors, strata = donor_pool (modal run)")
da6 = rd("fig6_pso_vs_healthy_da.tsv")
add("fig6 DA", f"{int((da6['padj'] < 0.05).sum())} of {len(da6)} types at padj<0.05; min padj {da6['padj'].min():.3f}", "donor-level permutation test")
de6 = rd("fig6_pso_vs_healthy_de.tsv")
add("fig6 DE", f"{int(de6['is_de_fdr'].sum())} of {len(de6)} tests; protein tests NaN: {int(de6[de6['modality'] == 'Protein']['prob_de'].isna().sum())}", "5 cell types x (20,000 genes + proteins)")
q6 = json.loads((T / "fig6_query_freeze_audit.json").read_text())
add("fig6 PBMC-05 query", f"kNN label accuracy {q6['knn_celltype_accuracy']:.4f}; max reference drift {q6['max_ref_weight_drift']:.3g}", f"{q6['n_query_cells']} cells, {q6['n_query_donors']} donors held out")

out = ["# Number ledger (generated, do not edit)", "", "| item | value | basis |", "|---|---|---|"] + [f"| {a} | {b} | {c} |" for a, b, c in rows]
(T / "number_ledger.md").write_text("\n".join(out) + "\n")
print(f"{len(rows)} numbers written to {T / 'number_ledger.md'}")
