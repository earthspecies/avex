#!/usr/bin/env bash
# CPU profile of the data pipeline (scripts/perch2/profile_loader.py) on a CPU node.
#   sbatch --export=ALL,CONFIG=configs/run_configs/perch2/speed/b3_fast.yml,N=10 jobs/perch2/profile_loader.sh
#SBATCH --partition=t4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=40G
#SBATCH --output="/home/%u/logs/%A_speed_profloader.log"
#SBATCH --job-name="hc-speed-profloader"
#SBATCH --qos=normal
#SBATCH --time=47:00:00
cd ~/avex
export PYTHONPYCACHEPREFIX=/scratch/$USER/pycache/$SLURM_JOB_ID
trap 'rm -rf /scratch/$USER/pycache/$SLURM_JOB_ID /scratch/$USER/avex_batches/$SLURM_JOB_ID' EXIT
export AVEX_AUDIO_MIRROR=${AVEX_AUDIO_MIRROR-$HOME/esp-data-dev/perch2/audio_mirror}
TOK=$(curl -s -H 'Metadata-Flavor: Google' \
  http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token \
  | sed -E 's/.*"access_token":"([^"]+)".*/\1/')
export UV_KEYRING_PROVIDER=disabled
export UV_INDEX_ESP_PYPI_USERNAME=oauth2accesstoken
export UV_INDEX_ESP_PYPI_PASSWORD="$TOK"
uv sync -q --group project-dev
source jobs/perch2/alp_data_branch_env.sh
PYTHONUNBUFFERED=1 uv run --no-sync python scripts/perch2/profile_loader.py "$CONFIG" "${N:-10}"
