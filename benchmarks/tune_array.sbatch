#!/bin/bash
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu-mig-24g
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --job-name=hdp_tune
#SBATCH --output=/exports/para-lipg-hpc/mdmanurung/mrtotalvi_bench/bench_default_20261208/logs/tune_%A_%a.log
# Purpose: several tuning fits per array task, to stay under the QOS limit on queued tasks.
# Run:     sbatch --array=1-K benchmarks/tune_array.sbatch LIST   (from the repo root)
#          task k runs lines k, k+K, k+2K, ... of LIST; keep (lines / K) x 2.5 min under the 30 min limit
# Inputs:  LIST, one "ARM DATASET SEED" per line
# Outputs: see fit.py (<work>/tune/); a started or finished fit folder is skipped
set -uo pipefail
W=/exports/para-lipg-hpc/mdmanurung/mrtotalvi_bench/bench_default_20261208
awk -v k="$SLURM_ARRAY_TASK_ID" -v n="$SLURM_ARRAY_TASK_COUNT" '(NR - 1) % n == k - 1' "$1" | while read -r arm dataset seed; do
  [ -e "$W/tune/$arm/$dataset/s$seed" ] && continue
  bash benchmarks/fit.sbatch "$arm" "$dataset" "$seed" < /dev/null || echo "FAILED $arm $dataset $seed"
done
