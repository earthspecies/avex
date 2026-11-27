#!/usr/bin/env bash
# BirdCODE frame scores -> events at a lower threshold (see scripts/perch2/build_birdcode_frame_events.py).
#   sbatch --export=ALL,THR=0.2,ALLOW=configs/data_configs/perch2/species_sets/pow48.json jobs/perch2/build_birdcode_frame_events.sh
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output="/home/%u/logs/%A_perch2_frames.log"
#SBATCH --job-name="perch2-frames"

cd ~/avex
export PYTHONPYCACHEPREFIX=/scratch/$USER/pycache/$SLURM_JOB_ID
TOK=$(curl -s -H 'Metadata-Flavor: Google' \
  http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token \
  | sed -E 's/.*"access_token":"([^"]+)".*/\1/')
export UV_KEYRING_PROVIDER=disabled
export UV_INDEX_ESP_PYPI_USERNAME=oauth2accesstoken
export UV_INDEX_ESP_PYPI_PASSWORD="$TOK"
uv sync --group project-dev
source jobs/perch2/alp_data_branch_env.sh
srun uv run --no-sync python scripts/perch2/build_birdcode_frame_events.py "${THR:-0.2}" ${ALLOW:-}
