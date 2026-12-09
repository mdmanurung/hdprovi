#!/bin/bash
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu-mig-24g
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --job-name=hdp_readout
#SBATCH --output=/exports/para-lipg-hpc/mdmanurung/mrtotalvi_bench/bench_default_20261208/logs/readout_%x_%j.log
# Purpose: prior-gate readout of one arm's saved fits (benchmarks/readouts.py).
# Run:     sbatch benchmarks/readouts.sbatch ARM
# Inputs:  see readouts.py
# Outputs: see readouts.py
set -euo pipefail
ROOT=/exports/para-lipg-hpc/mdmanurung
case "$1" in
  fore_scale_*) clone=db18ad6_fore_scale ;;
  decontpro_*) clone=db18ad6_decontpro ;;
  *) clone=db18ad6 ;;
esac
export PYTHONPATH=$ROOT/mrtotalvi_pkg/$clone/src PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
$ROOT/mrtotalvi/.venv/bin/python $ROOT/mrtotalvi/benchmarks/readouts.py "$1"
