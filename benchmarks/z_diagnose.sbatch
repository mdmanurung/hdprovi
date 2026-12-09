#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu-mig-24g
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/exports/para-lipg-hpc/mdmanurung/mrtotalvi_bench/bench_default_20261208/logs/zdiag_%j.log
# Purpose: run benchmarks/z_diagnose.py (saved fits, or one upstream MrVI seed per array task).
# Run:     sbatch z_diagnose.sbatch saved
#          sbatch --array=0-4 z_diagnose.sbatch mrvi
# Inputs:  see z_diagnose.py
# Outputs: see z_diagnose.py; the SLURM log in <work>/logs/
set -euo pipefail
ROOT=/exports/para-lipg-hpc/mdmanurung
export PYTHONPATH=$ROOT/mrtotalvi_pkg/db18ad6/src PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
$ROOT/mrtotalvi/.venv/bin/python $ROOT/mrtotalvi/benchmarks/z_diagnose.py "$1" $((20261107 + ${SLURM_ARRAY_TASK_ID:-0}))
