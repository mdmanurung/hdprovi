#!/bin/bash
# Purpose: score one data set of the default-configuration benchmark on CPU.
# Run: sbatch --job-name=score_<dataset> benchmarks/score.sbatch <dataset>
# Inputs: see benchmarks/score.py.
# Outputs: mrtotalvi_bench/bench_default_20261208/scores/<dataset>.tsv, and the log in .../logs/.
#SBATCH --partition=medium
#SBATCH --constraint=avx2
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=04:00:00
#SBATCH --output=/exports/para-lipg-hpc/mdmanurung/mrtotalvi_bench/bench_default_20261208/logs/%x_%j.log

set -euo pipefail
R=/exports/para-lipg-hpc/mdmanurung/mrtotalvi
export JAX_PLATFORMS=cpu
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
"$R/.venv/bin/python" -u "$R/benchmarks/score.py" "$1"
