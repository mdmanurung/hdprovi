#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu-mig-24g
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=/exports/para-lipg-hpc/mdmanurung/mrtotalvi_bench/bench_default_20261208/logs/scar_%x_%j.log
# Purpose: one scAR baseline fit (benchmarks/run_baselines.py scar).
# Run:     sbatch run_baselines_gpu.sbatch DATASET SEED     (sim and holdout: run_baselines_cpu.sbatch DATASET first)
# Inputs:  see run_baselines.py
# Outputs: see run_baselines.py; the SLURM log in <work>/logs/
set -euo pipefail
ROOT=/exports/para-lipg-hpc/mdmanurung/mrtotalvi
export PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
$ROOT/.venv/bin/python $ROOT/benchmarks/run_baselines.py scar "$@"
