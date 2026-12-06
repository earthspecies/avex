#!/usr/bin/env bash
# Size / FLOPs / throughput benchmark of B3 vs XenoMAE multi-head models (scripts/perch2/bench_model_size.py).
#   GPU (H100):  sbatch --gpus-per-node=1 --cpus-per-gpu=8 --job-name=hc-bench_size --export=ALL,MODE=gpu jobs/perch2/bench_model_size.sh
#   CPU (t4 partition, CPU only): sbatch --partition=t4 --cpus-per-task=8 --mem=16G \
#        --job-name=bench_size_cpu --export=ALL,MODE=cpu jobs/perch2/bench_model_size.sh
#SBATCH --partition=h100-80
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --mem=64G
#SBATCH --output="/home/%u/logs/%A_perch2_bench_size.log"
#SBATCH --qos=normal
#SBATCH --time=47:00:00

cd ~/avex
export PYTHONPYCACHEPREFIX=/scratch/$USER/pycache/$SLURM_JOB_ID
trap 'rm -rf /scratch/$USER/pycache/$SLURM_JOB_ID' EXIT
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
B3=${B3_RUN:-runs/perch2/fast/U_base_s1}
XM=${XM_RUN:-runs/perch2/fast/X_U_bb1_lme_ld85_s1}
lscpu | grep -E "Model name|^CPU\(s\)"
if [ "${MODE:-gpu}" = gpu ]; then
  nvidia-smi --query-gpu=name --format=csv,noheader
  uv run --no-sync python scripts/perch2/bench_model_size.py "$B3" --label b3 --gpu
  uv run --no-sync python scripts/perch2/bench_model_size.py "$XM" --label xenomae --gpu
else
  export CUDA_VISIBLE_DEVICES=""
  uv run --no-sync python scripts/perch2/bench_model_size.py "$B3" --label b3 --cpu-threads 1,2,4,8
  uv run --no-sync python scripts/perch2/bench_model_size.py "$XM" --label xenomae --cpu-threads 1,2,4,8
fi
