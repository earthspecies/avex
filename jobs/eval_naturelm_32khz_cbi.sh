#!/usr/bin/env bash

#SBATCH --partition=h100-80
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=16
#SBATCH --output="/home/%u/logs/%A.log"
#SBATCH --job-name="nlm32k-cbi"
#SBATCH --qos=naturelm

cd ~/avex
uv sync --group project-dev --group gpu

export CLOUDPATHLIB_FORCE_OVERWRITE_FROM_CLOUD=1

srun uv run avex evaluate \
    --config configs/evaluation_configs/naturelm_32khz_beats_cbi.yml
