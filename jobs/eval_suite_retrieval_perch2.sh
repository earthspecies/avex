#!/usr/bin/env bash
# Retrieval+clustering sweep for the Google Perch 2.0 (ONNX).
# One task per benchmark; results under evaluation_results/suite_retrieval_perch2_<tag>/.

#SBATCH --partition=a100-40
#SBATCH --array=1-4%4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=16
#SBATCH --output="/home/%u/logs/%A_%a.log"
#SBATCH --job-name="perch2-retr"
#SBATCH --qos=naturelm

# AVEX_SRC: source tree to run from. Default is the live repo; point it at a frozen copy when
# the repo is being edited concurrently (spawned dataloader workers re-import avex/data/dataset.py,
# so a mid-run edit crashes the eval). Results always go to ~/avex/evaluation_results.
OUT=$HOME/avex/evaluation_results
cd "${AVEX_SRC:-$HOME/avex}"
echo "Running from $(pwd)"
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

# onnxruntime (CPU build; torch here is CUDA 13, no matching onnxruntime-gpu) gets the
# allocation minus 4 CPUs, which serve the 4 dataloader workers.
export PERCH2_ORT_THREADS=$(( ${SLURM_CPUS_PER_GPU:-16} - 4 ))
srun uv run python jobs/perch2_avex_launcher.py evaluate \
    --config configs/evaluation_configs/suite_retrieval_perch2.yml \
    --patch "dataset_config=${DS}" \
    --patch "save_dir=${OUT}/suite_retrieval_perch2_${TAG}" \
    --patch "results_csv_path=${OUT}/suite_retrieval_perch2_${TAG}/results.csv" \
    --patch "num_workers=4"
