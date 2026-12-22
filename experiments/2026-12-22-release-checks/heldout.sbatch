#!/bin/bash
#SBATCH --job-name=hdp_ho --partition=gpu-short --gres=gpu:1 --constraint=gpu-mig-24g --cpus-per-task=4 --mem=48G --time=00:25:00
#SBATCH --exclude=res-hpc-gpu[01-02] --output=/exports/para-lipg-hpc/mdmanurung/mrtotalvi/experiments/2026-12-22-release-checks/logs/heldout_%A_%a.log
cd /exports/para-lipg-hpc/mdmanurung/mrtotalvi; export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4 PYTHONPATH=src:benchmarks:experiments/figures PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -W ignore experiments/2026-12-22-release-checks/06_heldout-seeds.py $STEP $((20261107 + ${SLURM_ARRAY_TASK_ID:-0}))
