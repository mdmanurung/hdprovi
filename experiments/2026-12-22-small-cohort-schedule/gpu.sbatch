#!/bin/bash
#SBATCH --job-name=hdp_gpu --partition=gpu-short --gres=gpu:1 --constraint=gpu-mig-24g --cpus-per-task=2 --mem=24G --time=00:29:00
#SBATCH --exclude=res-hpc-gpu[01-02] --output=/exports/para-lipg-hpc/mdmanurung/mrtotalvi/experiments/2026-12-22-small-cohort-schedule/logs/gpu.log
cd /exports/para-lipg-hpc/mdmanurung/mrtotalvi
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
export HDPROVI_10X_DIR=/exports/archive/hg-funcgenom-research/mdmanurung/mrtotalvi_bench/raw_10x
PYTHONPATH=src:. .venv/bin/python -W ignore /exports/para-lipg-hpc/mdmanurung/mrtotalvi/experiments/2026-12-22-small-cohort-schedule/02_gpu-check.py
.venv/bin/python -m pytest -q -rs --tb=short --show-capture=no -p no:warnings tests/test_protein_components_device.py tests/test_search_a_speedups.py tests/test_standalone_regressions.py tests/test_readme_example.py tests/test_default_model_frozen.py
