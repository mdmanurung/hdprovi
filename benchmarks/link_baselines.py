"""link_baselines.py

Purpose: put the finished scAR (0.7.0, per batch, defaults) and dsb (isotype controls) matrices of earlier runs in the
         fits layout. A matrix is placed only if its cell and protein names are those of the frozen data set.
Run:     <mrtotalvi .venv>/bin/python benchmarks/link_baselines.py      (CPU; a folder that exists is left as it is)
Inputs:  <bench>/tuso_dsb_20261202/ws/A_arbiter/arms/    mule and pdc101 scAR seeds 07-09, mule dsb    [armlib runners]
         <bench>/public_citeseq_20261124/fits/tenx/      tenx scAR seeds 07-09                         [05_scar.py]
         <bench>/public_citeseq_20261125/fits/           other 10x scAR seeds and 10x dsb              [06_scar.py, 05_dsb.R]
         <bench>/pdc101_confirm_20261130/fits/           pdc101 dsb                                    [03_dsb.R]
         The 10x scAR runs of both public_citeseq folders make the same scar calls on equal tenx counts and profiles.
Outputs: <work>/fits/{scar,dsb}/<dataset>/s<seed>/
           native.parquet     symlink (scAR) or converted from native.tsv.gz (dsb, folder s0)
           fit_info.json
         one printed line per matrix: placed, exists, or mismatch with the names that differ
"""

import json

from fit import BENCH, FROZEN
from run_baselines import place

# Sources ----------------------------------------------------------------------
ARBITER = BENCH / "tuso_dsb_20261202/ws/A_arbiter/arms"
P24 = BENCH / "public_citeseq_20261124/fits"
P25 = BENCH / "public_citeseq_20261125/fits"
SCAR = {  # dataset -> {seeds: folder that holds scar__per_batch__s<seed>}
    "mule": {(20261107, 20261108, 20261109): ARBITER / "mule_unstained/base_unstained"},
    "pdc101": {(20261107, 20261108, 20261109): ARBITER / "pdc101/base"},
    "tenx": {(20261107, 20261108, 20261109): P24 / "tenx", (20261110, 20261111): P25 / "tenx/base"},
    **{k: {tuple(FROZEN["training_seeds"]): P25 / k / "base"} for k in ("pbmc5p", "malt", "pbmc3p31")},
}
DSB = {
    "mule": ARBITER / "mule_unstained/base_unstained",
    "pdc101": BENCH / "pdc101_confirm_20261130/fits/pdc101/base",
    **{k: P25 / k / "base" for k in ("tenx", "pbmc5p", "malt", "pbmc3p31")},
}

ORIGINAL = BENCH / "tuso_dsb_20261202/ws/E_decontpro/fits_arbiter"
# Published scPDA and DecontPro runs of the earlier search (arbiter sets and the 10x sets).
PUBLISHED = {"scpda_original": "scpda__per_batch__s*", "decontpro_original": "decontpro_adtclust__per_batch__s*"}
PUBLISHED_FOLDERS = {
    "mule": ORIGINAL / "mule_unstained",
    "pdc101": ORIGINAL / "pdc101",
    **{k: P25 / k / "base" for k in ("tenx", "pbmc5p", "malt", "pbmc3p31")},
}


def main():
    """Place every finished matrix."""
    for arm, pattern in PUBLISHED.items():
        for dataset, folder in PUBLISHED_FOLDERS.items():
            for run in sorted(folder.glob(pattern)):
                if (run / "native.tsv.gz").exists():
                    place(arm, dataset, int(run.name.rsplit("_s", 1)[1]), run / "native.tsv.gz", None, {})
    for dataset, groups in SCAR.items():
        for seeds, folder in groups.items():
            for seed in seeds:
                run = folder / f"scar__per_batch__s{seed}"
                old = json.loads((run / "fit_info.json").read_text())
                extra = {k: old[k] for k in ("profiles_tsv", "profiles_tsv_sha256") if k in old}
                place("scar", dataset, seed, run / "native.parquet", old["runtime_s"] / 60, extra)
    for dataset, folder in DSB.items():
        run = folder / "dsb_iso__per_batch__s0"
        # only the mule run recorded a fit_info.json
        minutes = None
        if (run / "fit_info.json").exists():
            minutes = json.loads((run / "fit_info.json").read_text())["runtime_s"] / 60
        place("dsb", dataset, 0, run / "native.tsv.gz", minutes, {})


if __name__ == "__main__":
    main()
