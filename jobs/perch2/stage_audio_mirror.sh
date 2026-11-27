#!/usr/bin/env bash
# Mirror a run config's training audio from GCS to NFS (see scripts/perch2/stage_audio_mirror.py).
#   sbatch --export=ALL,CONFIG=<run config>,EXTRA="--also-val --noise" jobs/perch2/stage_audio_mirror.sh
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --output="/home/%u/logs/%A_perch2_stage.log"
#SBATCH --job-name="perch2-stage"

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
srun uv run --no-sync python scripts/perch2/stage_audio_mirror.py "${CONFIG}" ${EXTRA:-} --procs 8
