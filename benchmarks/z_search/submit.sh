#!/bin/bash
# Purpose: submit one z candidate as a SLURM job through tusoskill's dispatcher.
# Run:     [CLONE=db18ad6_zspan] submit.sh <id> [evaluate.py arguments...]   (exits 4 while 5 are active)
# Inputs:  see evaluate.py
# Outputs: see evaluate.py; <run>/candidates/<id>/slurm/
set -euo pipefail
ROOT=/exports/para-lipg-hpc/mdmanurung
RUN=$ROOT/mrtotalvi_bench/bench_default_20261208/tuso_z
id=$1
shift
args=$(printf ' %q' --id "$id" "$@")
$ROOT/mrtotalvi/.venv/bin/python ~/.claude/skills/tusoskill/scripts/slurm_dispatch.py submit --root $RUN \
  --candidate-id "$id" --time 02:00:00 --cpus 4 --mem 48G --gpus 1 --partition gpu --constraint gpu-mig-24g \
  --python $ROOT/mrtotalvi/.venv/bin/python \
  --setup "export PYTHONPATH=$ROOT/mrtotalvi_pkg/${CLONE:-db18ad6}/src PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1" \
  --command "$ROOT/mrtotalvi/.venv/bin/python $ROOT/mrtotalvi/benchmarks/z_search/evaluate.py$args"
