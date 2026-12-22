#!/bin/bash
#SBATCH --job-name=hdp_small --partition=short --cpus-per-task=1 --mem=6G --time=00:59:00 --array=0-23%8
#SBATCH --exclude=res-hpc-gpu[01-02] --output=/exports/para-lipg-hpc/mdmanurung/mrtotalvi/experiments/2026-12-22-small-cohort-schedule/logs/fit_%a.log
cd /exports/para-lipg-hpc/mdmanurung/mrtotalvi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= PYTHONPATH=src:benchmarks PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -W ignore /exports/para-lipg-hpc/mdmanurung/mrtotalvi/experiments/2026-12-22-small-cohort-schedule/01_fit-schedules.py $SLURM_ARRAY_TASK_ID
