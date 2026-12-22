#!/bin/bash
#SBATCH --job-name=hdp_ctl --partition=gpu-short --gres=gpu:1 --constraint=gpu-mig-24g --cpus-per-task=4 --mem=48G --time=00:29:00 --array=0-3
#SBATCH --exclude=res-hpc-gpu[01-02] --output=/exports/para-lipg-hpc/mdmanurung/mrtotalvi/experiments/2026-12-22-release-checks/logs/gpu_%a.log
cd /exports/para-lipg-hpc/mdmanurung/mrtotalvi; export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4 PYTHONPATH=src:benchmarks:experiments/figures PYTHONDONTWRITEBYTECODE=1
if [ $SLURM_ARRAY_TASK_ID = 0 ]; then .venv/bin/python -W ignore experiments/2026-12-22-release-checks/02_controls.py 20261112
else for n in 5000 15000 50000 100000; do .venv/bin/python -W ignore experiments/2026-12-22-release-checks/03_resources.py $n $SLURM_ARRAY_TASK_ID; done; fi
