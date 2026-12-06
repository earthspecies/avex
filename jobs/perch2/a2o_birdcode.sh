#!/usr/bin/env bash
# BirdCODE (the pseudolabeller) on the A2O windows: step 1 scores (sound-event-detection env), step 2 metrics
# (avex env), same targets/metrics as eval_fastmode part a2o. Windows: the a2o cache, copied to node scratch.
# A100 partition: cancel as soon as another user has a job on a100-40.
#SBATCH --partition=a100-40
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=12
#SBATCH --mem=100G
#SBATCH --output="/home/%u/logs/%A_a2o_birdcode.log"
#SBATCH --job-name="a2o-bc"
set -e
export PYTHONPYCACHEPREFIX=/scratch/$USER/pycache/$SLURM_JOB_ID
export HF_HOME=/scratch/$USER/hf
SC=/scratch/$USER/a2o_birdcode_scores
NAME=a2o_v1_8520w
export AVEX_EVAL_CACHE=/scratch/$USER/a2o_eval_cache
OUT=~/esp-data-dev/perch2/eval_data/a2o_doohan/birdcode_a2o.json
trap 'rm -rf /scratch/$USER/venvs/sed_$SLURM_JOB_ID /scratch/$USER/venvs/avex_$SLURM_JOB_ID /scratch/$USER/pycache/$SLURM_JOB_ID' EXIT
mkdir -p "$AVEX_EVAL_CACHE"
if [ ! -s "$AVEX_EVAL_CACHE/${NAME}_32000_160000.npy" ]; then
  cp ~/esp-data-dev/perch2/eval_cache/${NAME}_32000_160000.npy ~/esp-data-dev/perch2/eval_cache/${NAME}_32000_160000.json "$AVEX_EVAL_CACHE/"
fi
cd ~/sound-event-detection
export UV_PROJECT_ENVIRONMENT=/scratch/$USER/venvs/sed_$SLURM_JOB_ID
uv sync --frozen --no-default-groups --group gpu
uv run --frozen --no-sync python ~/avex/scripts/perch2/birdcode_eval_scores.py "$SC" $NAME
cd ~/avex
export UV_PROJECT_ENVIRONMENT=/scratch/$USER/venvs/avex_$SLURM_JOB_ID
TOK=$(curl -s -H 'Metadata-Flavor: Google' \
  http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token \
  | sed -E 's/.*"access_token":"([^"]+)".*/\1/')
export UV_KEYRING_PROVIDER=disabled UV_INDEX_ESP_PYPI_USERNAME=oauth2accesstoken UV_INDEX_ESP_PYPI_PASSWORD="$TOK"
uv sync -q --group project-dev
uv run --no-sync python scripts/perch2/a2o/birdcode_a2o_metrics.py "$SC" runs/perch2/multihead_recipe_xmae/2026-11-28_04-26-57 \
  ~/esp-data-dev/perch2/eval_data/a2o_doohan/a2o_eval_manifest.json "$OUT"
echo "A2O_BC done=$(date +%s)"
