#!/usr/bin/env bash
# XenoMAE pseudolabels, step 2: worker K of W over the manifest shards (resumable; finished shards are skipped).
#   for k in 0 1 2; do sbatch --export=ALL,K=$k,W=3,P=3 jobs/perch2/xenomae_pseudolabels_infer.sh; done
# A100 partition: cancel as soon as another user has a job on a100-40.
#SBATCH --partition=a100-40
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=12
#SBATCH --mem=90G
#SBATCH --output="/home/%u/logs/%A_xm_pseudo_infer.log"
#SBATCH --job-name="xmpl-infer"

cd ~/avex
export PYTHONPYCACHEPREFIX=/scratch/$USER/pycache/$SLURM_JOB_ID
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
# P processes share the GPU (reading/decoding is the bottleneck, not the GPU); shards are claimed dynamically.
P=${P:-1}
for j in $(seq 0 $((P - 1))); do
  uv run --no-sync python scripts/perch2/xenomae_pseudolabels.py infer $(( ${K:-0} * P + j )) $(( ${W:-1} * P )) &
done
wait
echo "XMPL INFER done=$(date +%s)"
