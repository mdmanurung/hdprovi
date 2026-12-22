#!/bin/bash
#SBATCH --job-name=hdp_score --cpus-per-task=4 --mem=24G --exclude=res-hpc-gpu[01-02]
#SBATCH --output=/exports/para-lipg-hpc/mdmanurung/mrtotalvi/experiments/2026-12-22-mule-refit/logs/%x_%j.log
# Run: sbatch --export=ALL,STEP="fig2|fig3|finish" score.sbatch
set -euo pipefail
cd /exports/para-lipg-hpc/mdmanurung/mrtotalvi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 JAX_PLATFORMS=cpu PYTHONPATH=src:benchmarks:experiments/figures PYTHONDONTWRITEBYTECODE=1
F=experiments/figures; PY=".venv/bin/python -W ignore"
case $STEP in
  fig2) $PY $F/fig2_denoising/run_fig2.py score ;;
  fig3) $PY $F/fig3_hierarchical_latents/run_fig3.py score ;;
  finish) $PY $F/fig2_denoising/run_fig2.py plot; $PY $F/fig3_hierarchical_latents/run_fig3.py plot; $PY $F/supp/make_ed_and_tables.py; $PY $F/supp/make_number_ledger.py ;;
esac
