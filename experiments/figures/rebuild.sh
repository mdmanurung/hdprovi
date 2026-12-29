#!/bin/bash
# Purpose: rebuild every figure and table of the figure suite, then the figures of the PBMC guide.
# Run:     bash experiments/figures/rebuild.sh        (GPU node, about 2 hours with cached fits)
#          DRY_RUN=1 bash experiments/figures/rebuild.sh   print the steps and check the inputs only
# Needs:   the packages in experiments/figures/requirements.lock, and the prepared data listed in
#          experiments/figures/output/tables/table_s1_datasets.tsv (paths and SHA-256 sums)
# Stops at the first step that fails. Figure 3 scoring needs the jax.clear_caches() call in run_fig3.py: without it,
# JAX runs into the limit on memory maps and stops with "Cannot allocate memory".
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-.venv/bin/python}
F=experiments/figures
export HDPROVI_DATA_DIR=${HDPROVI_DATA_DIR:-data}
export PYTHONPATH=src:$F JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

# Inputs -----------------------------------------------------------------------
# the sums in table S1 must match the files on disk
"$PY" - <<'PYTHON'
import hashlib
import os
import sys
from pathlib import Path

import pandas as pd

table = pd.read_csv("experiments/figures/output/tables/table_s1_datasets.tsv", sep="\t")
bad = []
for row in table.itertuples():
    for raw_path, want in ((row.h5ad_path, row.h5ad_sha256), (row.ambient_path, row.ambient_sha256)):
        path = Path(os.path.expandvars(str(raw_path)))
        if not path.exists():
            bad.append(f"missing: {path}")
            continue
        with open(path, "rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != want:
                bad.append(f"changed: {path}")
print("\n".join(bad) or f"inputs match table S1 ({len(table)} data sets)")
sys.exit(bool(bad))
PYTHON

# Steps ------------------------------------------------------------------------
steps=(
  "fig1_architecture/make_fig1.py"
  "fig2_denoising/run_fig2.py score"
  "fig2_denoising/run_fig2.py plot"
  "fig3_hierarchical_latents/run_fig3.py score"
  "fig3_hierarchical_latents/run_fig3.py plot"
  "fig4_cohort_and_de/run_fig4.py run --gpu 0"
  "fig4_cohort_and_de/run_fig4.py plot"
  "fig5_mudata_and_query/run_fig5.py run --gpu 0"
  "fig5_mudata_and_query/run_fig5.py plot"
  "fig6_clinical_gse194315/run_fig6.py run --gpu 0"
  "fig6_clinical_gse194315/run_fig6.py ed2 --gpu 0"
  "fig6_clinical_gse194315/run_fig6.py plot"
  "supp/make_ed_fig8.py"
  "supp/make_ed_and_tables.py"
  "supp/make_number_ledger.py"
  "pbmc_showcase_refit.py"
)
for step in "${steps[@]}"; do
  read -r script args <<<"$step"
  [ -f "$F/$script" ] || { echo "missing script: $F/$script" >&2; exit 1; }
  echo "== $step"
  # shellcheck disable=SC2086
  [ "${DRY_RUN:-0}" = 1 ] || "$PY" "$F/$script" $args
done
