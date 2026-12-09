#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu-mig-24g
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/exports/para-lipg-hpc/mdmanurung/mrtotalvi_bench/bench_default_20261208/logs/fit_%x_%j.log
# Purpose: run benchmarks/fit.py with the package clone that the arm needs on PYTHONPATH.
# Run:     sbatch fit.sbatch ARM DATASET SEED        (bash fit.sbatch ... --smoke runs it in place)
# Inputs:  see fit.py
# Outputs: see fit.py; the SLURM log in <work>/logs/
set -euo pipefail
ROOT=/exports/para-lipg-hpc/mdmanurung
case "$1" in
  fore_scale_*) clone=db18ad6_fore_scale ;;
  decontpro_*) clone=db18ad6_decontpro ;;
  *) clone=db18ad6 ;;
esac
export PYTHONPATH=$ROOT/mrtotalvi_pkg/$clone/src PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
$ROOT/mrtotalvi/.venv/bin/python $ROOT/mrtotalvi/benchmarks/fit.py "$@"
