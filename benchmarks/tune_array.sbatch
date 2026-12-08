#!/bin/bash
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu-mig-24g
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --job-name=hdp_tune
#SBATCH --output=/exports/para-lipg-hpc/mdmanurung/mrtotalvi_bench/bench_default_20261208/logs/tune_%A_%a.log
# Purpose: one tuning fit per array task.
# Run:     sbatch --array=1-N%6 benchmarks/tune_array.sbatch LIST   (from the repo root)
# Inputs:  LIST, one "ARM DATASET SEED" per line
# Outputs: see fit.py (<work>/tune/)
set -euo pipefail
read -r arm dataset seed < <(sed -n "${SLURM_ARRAY_TASK_ID}p" "$1")
bash benchmarks/fit.sbatch "$arm" "$dataset" "$seed"
