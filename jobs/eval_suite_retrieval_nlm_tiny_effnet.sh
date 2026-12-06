#!/usr/bin/env bash
# Retrieval+clustering sweep for the NatureLM-audio-tiny EfficientNet encoder vs effnet_32khz_v0.
# One task per benchmark; results under evaluation_results/suite_retrieval_nlm_tiny_effnet_<tag>/.

#SBATCH --partition=h100-80
#SBATCH --array=1-4%4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=16
#SBATCH --output="/home/%u/logs/%A_%a.log"
#SBATCH --job-name="tiny-eff-retr"
#SBATCH --qos=naturelm
#SBATCH --exclude=slurm-8x-h100-1,slurm-8x-h100-2

cd ~/avex
# esp-sweep (a base dep) is served from a private Google Artifact Registry index (esp-pypi).
# uv's keyring subprocess can't authenticate it on these nodes (the
# keyrings.google-artifactregistry-auth plugin isn't in uv's keyring tool env), so hand uv a
# token from the node's ATTACHED SERVICE ACCOUNT via the metadata server: no gcloud/ADC/XDG
# needed and no user-token expiry mid-run.
TOK=$(curl -s -H 'Metadata-Flavor: Google' \
  http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token \
  | sed -E 's/.*"access_token":"([^"]+)".*/\1/')
export UV_KEYRING_PROVIDER=disabled
export UV_INDEX_ESP_PYPI_USERNAME=oauth2accesstoken
export UV_INDEX_ESP_PYPI_PASSWORD="$TOK"
echo "GAR token length: ${#TOK}"
uv sync --group project-dev --group gpu

case "$SLURM_ARRAY_TASK_ID" in
  1) DS=configs/data_configs/benchmark_beans_gcs.yml;           TAG=beans ;;
  2) DS=configs/data_configs/benchmark_birdset_retrieval.yml;   TAG=birdset ;;
  3) DS=configs/data_configs/benchmark_id_repertoire_48khz.yml; TAG=repertoire ;;
  4) DS=configs/data_configs/individual_id_gcs.yml;             TAG=individual_id ;;
esac

srun uv run avex evaluate \
    --config configs/evaluation_configs/suite_retrieval_nlm_tiny_effnet.yml \
    --patch "dataset_config=${DS}" \
    --patch "save_dir=evaluation_results/suite_retrieval_nlm_tiny_effnet_${TAG}" \
    --patch "results_csv_path=evaluation_results/suite_retrieval_nlm_tiny_effnet_${TAG}/results.csv" \
    --patch "num_workers=4"
