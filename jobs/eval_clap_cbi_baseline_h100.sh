#!/usr/bin/env bash

#SBATCH --partition=h100-80
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=16
#SBATCH --output="/home/%u/logs/%A.log"
#SBATCH --job-name="clap-eval-cbi-baseline"
#SBATCH --qos=naturelm

cd ~/avex
uv sync --group project-dev --group gpu

export CLOUDPATHLIB_FORCE_OVERWRITE_FROM_CLOUD=1

CKPT_DIR=~/avex/runs/clap/clap_chain_animalspeak_audiosetcaps/2026-04-29_11-48-45
CKPT=$CKPT_DIR/checkpoint_epoch_015.pt
CONFIG=$CKPT_DIR/config.yml

srun uv run python scripts/eval_clap_cbi.py \
    --checkpoint "$CKPT" \
    --config "$CONFIG" \
    --batch-size 64 \
    --num-workers 16 \
    --output ~/logs/cbi_zeroshot_baseline_${SLURM_JOB_ID}.json
