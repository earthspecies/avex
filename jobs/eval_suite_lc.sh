#!/usr/bin/env bash

#SBATCH --partition=a100-40
#SBATCH --array=1-4%4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=16
#SBATCH --output="/home/%u/logs/%A_%a.log"
#SBATCH --job-name="lc-suite"
#SBATCH --qos=naturelm

cd ~/avex
uv sync --group project-dev --group gpu

case "$SLURM_ARRAY_TASK_ID" in
  1) DS=configs/data_configs/benchmark_beans_gcs.yml;            TAG=beans;         NW=8 ;;
  2) DS=configs/data_configs/benchmark_birdset_retrieval.yml;    TAG=birdset;       NW=6 ;;
  3) DS=configs/data_configs/benchmark_id_repertoire_48khz.yml;  TAG=repertoire;    NW=8 ;;
  4) DS=configs/data_configs/individual_id_gcs.yml;              TAG=individual_id; NW=8 ;;
esac

srun uv run avex evaluate \
    --config configs/evaluation_configs/suite_retrieval_lc.yml \
    --patch "dataset_config=${DS}" \
    --patch "save_dir=evaluation_results/suite_retrieval_lc_${TAG}" \
    --patch "results_csv_path=evaluation_results/suite_retrieval_lc_${TAG}/results.csv" \
    --patch "num_workers=${NW}"
