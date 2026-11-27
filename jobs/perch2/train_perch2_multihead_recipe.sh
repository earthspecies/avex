#!/usr/bin/env bash
# Recipe v1, 2 GPUs (DDP: one task per GPU). Submit: sbatch jobs/perch2/train_perch2_multihead_recipe.sh
#SBATCH --partition=h100-80
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-gpu=24
#SBATCH --mem=380G
#SBATCH --output="/home/%u/logs/%A_perch2_recipe.log"
#SBATCH --job-name="perch2-recipe-v1"
#SBATCH --qos=naturelm

cd ~/avex
# Per-job bytecode cache: right after an edit NFS can still report the old mtime, and Python
# then runs the stale .pyc from the shared __pycache__ (this mixed old and new code in one job).
export PYTHONPYCACHEPREFIX=/scratch/$USER/pycache/$SLURM_JOB_ID
# Batch files of the file transport (if enabled) and the bytecode cache are removed when the job ends.
trap 'rm -rf /scratch/$USER/avex_batches/$SLURM_JOB_ID /scratch/$USER/pycache/$SLURM_JOB_ID' EXIT
TOK=$(curl -s -H 'Metadata-Flavor: Google' \
  http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token \
  | sed -E 's/.*"access_token":"([^"]+)".*/\1/')
export UV_KEYRING_PROVIDER=disabled
export UV_INDEX_ESP_PYPI_USERNAME=oauth2accesstoken
export UV_INDEX_ESP_PYPI_PASSWORD="$TOK"
uv sync --group project-dev --group gpu

# The H100 nodes' NVIDIA driver only supports CUDA 12.x, but the locked torch 2.11 wheel is the
# CUDA 13 build ("The NVIDIA driver on your system is too old (found version 12040)"). Swap in
# the CUDA 12.6 builds of the SAME versions for this job's venv only, then run without re-sync.
PY=$(uv run --no-sync python -c 'import sys; print(sys.executable)')
uv pip install --python "$PY" --reinstall-package torch --reinstall-package torchvision --reinstall-package torchaudio \
    torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu126
# alp-data branch david-nlm-alp: larger xeno-canto (734,910) / iNaturalist (776,087) train sets.
source jobs/perch2/alp_data_branch_env.sh
uv run --no-sync python -c 'import torch; print("torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.get_device_name(0))' || exit 1

srun uv run --no-sync avex train \
    --config ${CONFIG:-configs/run_configs/perch2/perch2_multihead_recipe_v1.yml}
# Archive checkpoints to GCS when the run ends (jobs/perch2/archive_to_gcs.sh can be re-run meanwhile).
OUT=$(grep -E '^output_dir:' "${CONFIG:-configs/run_configs/perch2/perch2_multihead_recipe_v1.yml}" | sed -E 's/output_dir: *"?\.\/([^"]*)"?/\1/')
gsutil -q -m rsync -r "$OUT" "gs://foundation-models/perch2-recreation/$(basename "$OUT")" && echo "RECIPE archived $OUT"
