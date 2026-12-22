#!/bin/bash
#SBATCH --job-name=hdp_parity --partition=gpu-short --gres=gpu:1 --constraint=gpu-mig-24g --cpus-per-task=2 --mem=24G --time=00:29:00
#SBATCH --exclude=res-hpc-gpu[01-02] --output=/exports/para-lipg-hpc/mdmanurung/mrtotalvi/experiments/2026-12-22-default-schedule/runs/log_parity.txt
cd /exports/para-lipg-hpc/mdmanurung/mrtotalvi
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
PYTHONPATH=src:. .venv/bin/python -W ignore /exports/para-lipg-hpc/mdmanurung/mrtotalvi/experiments/2026-12-22-default-schedule/03_benchmark-parity.py
