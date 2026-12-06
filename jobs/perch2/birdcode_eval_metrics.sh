#!/usr/bin/env bash
# Step 2 only of jobs/perch2/birdcode_eval_endpoints.sh (metrics + calibration), CPU only, on the A100 node because the
# step-1 scores live on its node-local /scratch.   sbatch jobs/perch2/birdcode_eval_metrics.sh
#SBATCH --partition=a100-40
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --output="/home/%u/logs/%A_birdcode_metrics.log"
#SBATCH --job-name="bc-metrics"

export PYTHONPYCACHEPREFIX=/scratch/$USER/pycache/$SLURM_JOB_ID
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
SC=${SC:-/scratch/$USER/birdcode_eval_scores}
set -e
ls "$SC" | head -30
cd ~/avex
export UV_PROJECT_ENVIRONMENT=/scratch/$USER/venvs/avex_$SLURM_JOB_ID
TOK=$(curl -s -H 'Metadata-Flavor: Google' \
  http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token \
  | sed -E 's/.*"access_token":"([^"]+)".*/\1/')
export UV_KEYRING_PROVIDER=disabled
export UV_INDEX_ESP_PYPI_USERNAME=oauth2accesstoken
export UV_INDEX_ESP_PYPI_PASSWORD="$TOK"
uv sync --group project-dev
uv run --no-sync python scripts/perch2/birdcode_eval_endpoints.py "$SC" runs/perch2/multihead_recipe_xmae/2026-11-28_04-26-57 \
  runs/perch2/multihead_recipe_xmae/2026-11-28_04-26-57/final_model.pt runs/perch2/multihead_recipe_xmae/2026-11-27_21-59-38/checkpoint_epoch_020.pt
echo "BC METRICS done=$(date +%s)"
