#!/usr/bin/env bash
# CLAP2 wrapper parity vs official open_clip path + architecture / token shapes / throughput.
#SBATCH --partition=a100-40
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=8
#SBATCH --output="/home/%u/logs/%j_clap2_tokens.log"
#SBATCH --job-name="clap2-tokens"
#SBATCH --qos=naturelm
#SBATCH --time=01:00:00

source ~/avex/jobs/clap2_env.sh
srun uv run --no-sync python ~/tmp/clap2_eval/tokens.py
