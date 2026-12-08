#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu-mig-24g
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --job-name=hdp_fit
#SBATCH --output=/exports/para-lipg-hpc/mdmanurung/mrtotalvi_bench/bench_default_20261208/logs/array_%A_%a.log
# Purpose: run the missing seeds of one (arm, data set) pair per array task.
# Run:     sbatch --array=1-N%5 benchmarks/fit_array.sbatch LIST   (from the repo root)
# Inputs:  LIST, one "ARM DATASET" per line
# Outputs: see fit.py; a finished or started seed folder is never rerun
set -uo pipefail
W=/exports/para-lipg-hpc/mdmanurung/mrtotalvi_bench/bench_default_20261208
read -r arm dataset < <(sed -n "${SLURM_ARRAY_TASK_ID}p" "$1")
for seed in 20261107 20261108 20261109 20261110 20261111; do
  [ -e "$W/fits/$arm/$dataset/s$seed" ] && continue
  bash benchmarks/fit.sbatch "$arm" "$dataset" "$seed" || echo "FAILED $arm $dataset $seed"
done
