#!/bin/bash
#SBATCH --job-name=hdp_refit --partition=gpu-short --gres=gpu:1 --constraint=gpu-mig-24g --cpus-per-task=4 --mem=48G --time=00:29:00 --array=0-6
#SBATCH --exclude=res-hpc-gpu[01-02] --output=/exports/para-lipg-hpc/mdmanurung/mrtotalvi/experiments/2026-12-22-mule-refit/logs/refit_%a.log
cd /exports/para-lipg-hpc/mdmanurung/mrtotalvi; export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4 PYTHONPATH=src:benchmarks:experiments/figures PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -W ignore experiments/2026-12-22-mule-refit/01_refit.py fit $SLURM_ARRAY_TASK_ID 7
