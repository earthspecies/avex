#!/usr/bin/env bash
# Retrieval sweep for the n226 BEATs->Q-former cascade (4096-d) across the AVEX benchmark.
# One task per benchmark. Sequential data loading (run-config num_workers=0 +
# probe_num_workers=0) because the Q-former wrapper is not fork/spawn-safe.

#SBATCH --partition=h100-80
#SBATCH --array=1-4%4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=16
#SBATCH --mem=96G
#SBATCH --output="/home/%u/logs/%A_%a.log"
#SBATCH --job-name="qf-n226-retr"
#SBATCH --qos=naturelm
#SBATCH --exclude=slurm-8x-h100-1,slurm-8x-h100-2

cd ~/avex
# Auth to the private esp-pypi index via the node's attached service-account token.
TOK=$(curl -s -H 'Metadata-Flavor: Google' \
  http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token \
  | sed -E 's/.*"access_token":"([^"]+)".*/\1/')
export UV_KEYRING_PROVIDER=disabled
export UV_INDEX_ESP_PYPI_USERNAME=oauth2accesstoken
export UV_INDEX_ESP_PYPI_PASSWORD="$TOK"
uv sync --group project-dev --group gpu

case "$SLURM_ARRAY_TASK_ID" in
  1) DS=configs/data_configs/benchmark_beans_gcs.yml;           TAG=beans ;;
  2) DS=configs/data_configs/benchmark_birdset_retrieval.yml;   TAG=birdset ;;
  3) DS=configs/data_configs/benchmark_id_repertoire_48khz.yml; TAG=repertoire ;;
  4) DS=configs/data_configs/individual_id_gcs.yml;             TAG=individual_id ;;
esac

srun uv run avex evaluate \
    --config configs/evaluation_configs/suite_retrieval_qformer_n226.yml \
    --patch "dataset_config=${DS}" \
    --patch "save_dir=evaluation_results/suite_retrieval_qformer_n226_${TAG}" \
    --patch "results_csv_path=evaluation_results/suite_retrieval_qformer_n226_${TAG}/results.csv" \
    --patch "probe_num_workers=0"
