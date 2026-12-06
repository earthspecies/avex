#!/usr/bin/env bash
# Step-speed benchmark: a short `avex train` run with per-phase timing and a profiler window.
#   sbatch --job-name=hc-speed-<name> --export=ALL,CONFIG=configs/run_configs/perch2/speed/b3_fast.yml,STOP=450 \
#          jobs/perch2/speed_bench.sh
#   2 GPUs (DDP): add --ntasks-per-node=2 --gpus-per-node=2 --mem=300G
# Env: CONFIG, STOP (steps, default 450), PROF_START (default 400), PROF_N (default 10), PATCH (one --patch arg).
#SBATCH --partition=h100-80
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=24
#SBATCH --mem=120G
#SBATCH --output="/home/%u/logs/%A_speed_bench.log"
#SBATCH --job-name="hc-speed"
#SBATCH --qos=normal
#SBATCH --time=47:00:00

cd ~/avex
export PYTHONPYCACHEPREFIX=/scratch/$USER/pycache/$SLURM_JOB_ID
trap 'rm -rf /scratch/$USER/avex_batches/$SLURM_JOB_ID /scratch/$USER/pycache/$SLURM_JOB_ID' EXIT
export AVEX_AUDIO_MIRROR=${AVEX_AUDIO_MIRROR-$HOME/esp-data-dev/perch2/audio_mirror}
TOK=$(curl -s -H 'Metadata-Flavor: Google' \
  http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token \
  | sed -E 's/.*"access_token":"([^"]+)".*/\1/')
export UV_KEYRING_PROVIDER=disabled
export UV_INDEX_ESP_PYPI_USERNAME=oauth2accesstoken
export UV_INDEX_ESP_PYPI_PASSWORD="$TOK"
uv sync --group project-dev --group gpu
PY=$(uv run --no-sync python -c 'import sys; print(sys.executable)')
if [[ "$(hostname)" == *h100* ]]; then
  uv pip install --python "$PY" --reinstall-package torch --reinstall-package torchvision --reinstall-package torchaudio \
      torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu126
fi
source jobs/perch2/alp_data_branch_env.sh

export AVEX_STEP_TIMING=1
export AVEX_STOP_AFTER=${STOP:-450}
PROF_DIR=$HOME/avex/runs/perch2/speed/prof/$SLURM_JOB_ID
export AVEX_PROFILE=${PROF_START:-400}:${PROF_N:-10}:$PROF_DIR
echo "SPEED config=$CONFIG patch=${PATCH:-} host=$(hostname) start=$(date +%s)"
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used --format=csv
# What else runs on this node (CPU contention)
uptime
if [ -n "${PATCH:-}" ]; then
  srun uv run --no-sync avex train --config "$CONFIG" --patch "$PATCH"
else
  srun uv run --no-sync avex train --config "$CONFIG"
fi
echo "SPEED done=$(date +%s)"
