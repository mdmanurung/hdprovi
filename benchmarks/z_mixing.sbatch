#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu-mig-24g
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --array=0-4
#SBATCH --output=/exports/para-lipg-hpc/mdmanurung/mrtotalvi_bench/bench_default_20261208/logs/zmix_%A_%a.log
# Purpose: split-sample fit and mixing scores of benchmarks/z_mixing.py, one seed per task.
# Run:     sbatch z_mixing.sbatch              (split fits)
#          sbatch z_mixing.sbatch reference    (totalVI yardsticks)
# Inputs:  see z_mixing.py
# Outputs: see z_mixing.py; the SLURM log in <work>/logs/
set -euo pipefail
ROOT=/exports/para-lipg-hpc/mdmanurung
export PYTHONPATH=$ROOT/mrtotalvi_pkg/db18ad6/src PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
$ROOT/mrtotalvi/.venv/bin/python $ROOT/mrtotalvi/benchmarks/z_mixing.py "$@" $((20261107 + SLURM_ARRAY_TASK_ID))
