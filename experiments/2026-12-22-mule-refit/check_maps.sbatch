#!/bin/bash
#SBATCH --job-name=hdp_maps --partition=short --cpus-per-task=4 --mem=16G --time=00:20:00 --exclude=res-hpc-gpu[01-02]
#SBATCH --output=/exports/para-lipg-hpc/mdmanurung/mrtotalvi/experiments/2026-12-22-mule-refit/logs/%x_%j.log
# Run: sbatch check_maps.sbatch keep|clear
cd /exports/para-lipg-hpc/mdmanurung/mrtotalvi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 JAX_PLATFORMS=cpu PYTHONPATH=src:benchmarks:experiments/figures PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -W ignore experiments/2026-12-22-mule-refit/02_check_jax_maps.py "$1"
