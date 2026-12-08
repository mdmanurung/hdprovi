#!/bin/bash
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu-mig-24g
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --job-name=hdp_umap
#SBATCH --output=/exports/para-lipg-hpc/mdmanurung/mrtotalvi_bench/bench_default_20261208/logs/umap_%j.log
# Purpose: z latents of the main candidates, then the u and z UMAP figures.
# Run:     sbatch benchmarks/umaps.sbatch   (from the repo root)
# Inputs:  see umaps.py
# Outputs: see umaps.py
set -euo pipefail
ROOT=/exports/para-lipg-hpc/mdmanurung
export PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
for arm in totalvi_pkg fore_scale_pkg ambient_isotype_pkg; do
  case "$arm" in fore_scale_*) clone=db18ad6_fore_scale ;; *) clone=db18ad6 ;; esac
  PYTHONPATH=$ROOT/mrtotalvi_pkg/$clone/src $ROOT/mrtotalvi/.venv/bin/python $ROOT/mrtotalvi/benchmarks/umaps.py $arm
done
/exports/archive/hg-funcgenom-research/mdmanurung/conda/envs/scvi-test/bin/python $ROOT/mrtotalvi/benchmarks/umaps.py plot
