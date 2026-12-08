#!/bin/bash
#SBATCH --partition=all
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/exports/para-lipg-hpc/mdmanurung/mrtotalvi_bench/bench_default_20261208/logs/dsb_%x_%j.log
# Purpose: baseline inputs, then dsb, of one simulation data set or the holdout (benchmarks/run_baselines.py).
# Run:     sbatch run_baselines_cpu.sbatch DATASET
# Inputs:  see run_baselines.py
# Outputs: see run_baselines.py; the SLURM log in <work>/logs/
set -euo pipefail
ROOT=/exports/para-lipg-hpc/mdmanurung/mrtotalvi
export PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/exports/para-lipg-hpc/mdmanurung/mrtotalvi_pkg/db18ad6/src
$ROOT/.venv/bin/python $ROOT/benchmarks/run_baselines.py inputs "$1"
$ROOT/.venv/bin/python $ROOT/benchmarks/run_baselines.py dsb "$1"
