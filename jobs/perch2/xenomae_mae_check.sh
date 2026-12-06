#!/usr/bin/env bash
# XenoMAE MAE-aux parity: our MAE port vs their MAE (commit 6c3c6fd) on real audio, bioacoustic-ssl venv, CPU.
#SBATCH --partition=t4
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output="/home/%u/logs/%A_xenomae_maechk.log"
#SBATCH --job-name=xenomae-maechk
set -euo pipefail
export PYTHONPYCACHEPREFIX=/scratch/$USER/pycache/$SLURM_JOB_ID
trap 'rm -rf /scratch/$USER/pycache/$SLURM_JOB_ID' EXIT


cd ~/xenomae_src && ~/xenomae_src/venv/bin/python ~/avex/scripts/perch2/check_xenomae_mae_aux.py
