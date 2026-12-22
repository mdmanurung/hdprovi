#!/bin/bash
#SBATCH --job-name=hdp_uns --partition=gpu-short --gres=gpu:1 --constraint=gpu-mig-24g --cpus-per-task=4 --mem=48G --time=00:25:00 --array=0-5
#SBATCH --exclude=res-hpc-gpu[01-02] --output=/exports/para-lipg-hpc/mdmanurung/mrtotalvi/experiments/2026-12-22-release-checks/logs/unstained_%a.log
cd /exports/para-lipg-hpc/mdmanurung/mrtotalvi; export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4 PYTHONPATH=src:benchmarks:experiments/figures PYTHONDONTWRITEBYTECODE=1
arms=(held_out trained_on)
.venv/bin/python -W ignore experiments/2026-12-22-release-checks/04_unstained-holdout.py $((20261107 + SLURM_ARRAY_TASK_ID / 2)) ${arms[$((SLURM_ARRAY_TASK_ID % 2))]}
