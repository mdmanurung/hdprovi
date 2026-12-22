#!/bin/bash
#SBATCH --job-name=hdp_lat --partition=short --cpus-per-task=1 --mem=10G --time=00:59:00 --array=0-5
#SBATCH --exclude=res-hpc-gpu[01-02] --output=/exports/para-lipg-hpc/mdmanurung/mrtotalvi/experiments/2026-12-22-release-checks/logs/latent_%a.log
cd /exports/para-lipg-hpc/mdmanurung/mrtotalvi; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= PYTHONPATH=src:benchmarks PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -W ignore experiments/2026-12-22-release-checks/01_latent-checks.py $SLURM_ARRAY_TASK_ID
