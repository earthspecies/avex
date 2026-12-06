#!/usr/bin/env bash
# Retrieval+clustering sweep for the LAION CLAP2 audio towers (large + small).
# One task per benchmark; results under evaluation_results/suite_retrieval_clap2_<tag>/.

#SBATCH --partition=a100-40
#SBATCH --array=1-4%4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=16
#SBATCH --output="/home/%u/logs/%A_%a.log"
#SBATCH --job-name="clap2-retr"
#SBATCH --qos=naturelm

source ~/avex/jobs/clap2_env.sh

case "$SLURM_ARRAY_TASK_ID" in
  1) DS=configs/data_configs/benchmark_beans_gcs.yml;           TAG=beans ;;
  2) DS=configs/data_configs/benchmark_birdset_retrieval.yml;   TAG=birdset ;;
  3) DS=configs/data_configs/benchmark_id_repertoire_48khz.yml; TAG=repertoire ;;
  4) DS=configs/data_configs/individual_id_gcs.yml;             TAG=individual_id ;;
esac

srun uv run --no-sync avex evaluate \
    --config configs/evaluation_configs/suite_retrieval_clap2.yml \
    --patch "dataset_config=${DS}" \
    --patch "save_dir=evaluation_results/suite_retrieval_clap2_${TAG}" \
    --patch "results_csv_path=evaluation_results/suite_retrieval_clap2_${TAG}/results.csv" \
    --patch "num_workers=4"
