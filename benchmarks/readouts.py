"""Prior-gate readout of saved HDProVI fits (secondary, outside the decision rule).

Purpose: raw counts x foreground_probability, the readout that led the earlier
    all-metric ranking, for every candidate fitted on mule and pdc101.
Run:     sbatch benchmarks/readouts.sbatch ARM        (GPU; one noise arm and base)
         .venv/bin/python benchmarks/readouts.py score
Inputs:  <work>/fits/<ARM>/<mule|pdc101>/s<seed>/model/
Outputs: <work>/readouts/<ARM>/<set>/s<seed>/prior_gate.parquet
         benchmarks/readout_scores.tsv   removal, positive_score, lineage_auroc, n_dead, n_flat
"""

import sys
from pathlib import Path

import anndata as ad
import metrics as m
import pandas as pd
import yaml

# Parameters -------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
BENCH = HERE.parents[1] / "mrtotalvi_bench"
WORK = BENCH / "bench_default_20261208"
FROZEN = yaml.safe_load((HERE / "frozen.yaml").read_text())
SETS = ["mule", "pdc101"]  # frozen.yaml secondary_readouts
N_DRAWS = FROZEN["readout"]["n_samples"]


def compute(arm: str) -> None:
    """Write the readout for every finished fit of one arm."""
    import scvi

    import hdprovi

    for key in SETS:
        adata = ad.read_h5ad(BENCH / FROZEN["data"][key]["path"])
        for fit in sorted((WORK / "fits" / arm / key).glob("s*")):
            out = WORK / "readouts" / arm / key / fit.name
            if out.exists() or not (fit / "fit_info.json").exists():
                continue
            scvi.settings.seed = int(fit.name[1:])
            model = hdprovi.HDProVI.load(str(fit / "model"), adata=adata.copy())
            probability = model.get_protein_noise_decomposition(n_samples=N_DRAWS)["foreground_probability"]
            gated = probability * adata.obsm["protein"].loc[probability.index, probability.columns]
            out.mkdir(parents=True)
            gated.to_parquet(out / "prior_gate.parquet")
            print("wrote", out)


def score() -> None:
    """The denoising metrics and guards of every readout, one row per fit."""
    rows = []
    for key in SETS:
        adata = ad.read_h5ad(BENCH / FROZEN["data"][key]["path"])
        raw = adata.obsm["protein"]
        isotypes = m.ISOTYPES[key]
        proteins = [p for p in raw.columns if p not in isotypes]
        if key == "pdc101":
            group, contrasts = adata.obs["lineage"], m.SORTED_CONTRASTS
        else:
            unstained = adata.obs["sample"] == "unstained"
            group = adata.obs["celltypist"].astype(str).map(m.RNA_GROUPS).where(~unstained)
            contrasts = m.RNA_CONTRASTS
        positive, negative = m.marker_masks(proteins, group, contrasts)
        removal_mask = negative
        if key == "mule":
            removal_mask = pd.DataFrame(dict.fromkeys(proteins, unstained), index=adata.obs_names)
        for path in sorted((WORK / "readouts").glob(f"*/{key}/s*/prior_gate.parquet")):
            values = pd.read_parquet(path).loc[adata.obs_names, proteins]
            rows.append(
                {
                    "arm": path.parts[-4],
                    "dataset": key,
                    "train_seed": int(path.parts[-2][1:]),
                    "removal": m.removal(raw, values, removal_mask),
                    "positive_score": m.detection_rate(values, positive),
                    "lineage_auroc": m.lineage_auroc(values, positive, negative),
                    "n_dead": len(m.dead_proteins(values, isotypes)),
                    "n_flat": len(m.flat_proteins(raw, values, isotypes)),
                }
            )
    pd.DataFrame(rows).to_csv(HERE / "readout_scores.tsv", sep="\t", index=False)
    print(f"{len(rows)} readouts scored")


if __name__ == "__main__":
    score() if sys.argv[1] == "score" else compute(sys.argv[1])
