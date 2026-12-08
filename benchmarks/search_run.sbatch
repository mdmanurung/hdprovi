#!/bin/bash
#SBATCH --partition=all
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --job-name=hdp_search
#SBATCH --output=/exports/para-lipg-hpc/mdmanurung/mrtotalvi_bench/bench_default_20261208/logs/search_%j.log
# Purpose: run one search.py step on the CPU (score, round2 or select).
# Run:     sbatch benchmarks/search_run.sbatch score     (from the repo root)
# Inputs:  see search.py
# Outputs: see search.py
set -euo pipefail
cd /exports/para-lipg-hpc/mdmanurung/mrtotalvi/benchmarks
export PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
../.venv/bin/python search.py "$1"
