#!/usr/bin/env bash
# XenoMAE backbone check: avex/models/xenomae_vit.py vs the published hf_model code (+ GPU timing) in the bioacoustic-ssl venv.
#SBATCH --partition=a100-40
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output="/home/%u/logs/%A_xenomae_check.log"
#SBATCH --job-name=xenomae-check
set -euo pipefail
export PYTHONPYCACHEPREFIX=/scratch/$USER/pycache/$SLURM_JOB_ID
trap 'rm -rf /scratch/$USER/pycache/$SLURM_JOB_ID' EXIT
A=~/esp-data-dev/perch2/xenomae/artifacts/base
[ -f $A/model.safetensors ] || A=~/esp-data-dev/perch2/xenomae/artifacts/xc-classifier  # same frozen encoder
cd ~/xenomae_src && ~/xenomae_src/venv/bin/python ~/avex/scripts/perch2/check_xenomae_backbone.py $A
