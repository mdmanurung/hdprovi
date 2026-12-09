#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu-mig-24g
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=/exports/para-lipg-hpc/mdmanurung/mrtotalvi_bench/bench_default_20261208/logs/zconfirm_%j.log
# Purpose: run one step of benchmarks/z_search/confirm.py.
# Run:     sbatch confirm.sbatch export | halves <seed> | score <dataset> | distances
set -euo pipefail
ROOT=/exports/para-lipg-hpc/mdmanurung
export PYTHONPATH=$ROOT/mrtotalvi_pkg/db18ad6/src PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu
$ROOT/mrtotalvi/.venv/bin/python -u $ROOT/mrtotalvi/benchmarks/z_search/confirm.py "$@"
