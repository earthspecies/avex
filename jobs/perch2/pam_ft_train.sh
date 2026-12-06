#!/usr/bin/env bash
# Regional PAM fine-tune of the src03 XenoMAE model (configs/run_configs/perch2/pam/*.yml), DDP one task per GPU.
# Default: 4 x A100-40 (batch 64 per GPU = 256). On H100: sbatch -p h100-80 --qos=normal --time=6:00:00 --cpus-per-gpu=24 --mem=380G ...
#   sbatch --export=ALL,CONFIG=configs/run_configs/perch2/pam/pam_ft_upper_waiakea_h0100.yml jobs/perch2/pam_ft_train.sh
# PAM audio: STAGE_PAM=1 copies the store's 32 kHz FLACs to node-local /scratch first (PAM_CACHE_DIR; fast local seeks),
# STAGE_PAM=0 reads windows from GCS (range requests), auto (default) stages when they fit in half the free space.
# A100 partition: cancel as soon as another user has a job on a100-40. Resume: set resume_from_checkpoint in the config.
#SBATCH --partition=a100-40
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-gpu=12
#SBATCH --mem=200G
#SBATCH --output="/home/%u/logs/%A_pam_ft.log"
#SBATCH --job-name="pam-ft"

cd ~/avex
export PYTHONPYCACHEPREFIX=/scratch/$USER/pycache/$SLURM_JOB_ID
source jobs/perch2/gcs_local_cache_env.sh
export UV_PROJECT_ENVIRONMENT=/scratch/$USER/venvs/avex_pamft_$SLURM_JOB_ID
trap 'rm -rf /scratch/$USER/avex_batches/$SLURM_JOB_ID /scratch/$USER/pycache/$SLURM_JOB_ID "$CLOUDPATHLIB_LOCAL_CACHE_DIR" "$ESP_CACHE_HOME" "$WANDB_DIR" "$UV_PROJECT_ENVIRONMENT"' EXIT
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
uv run --no-sync python -c 'import torch; print("torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.get_device_name(0))' || exit 1

# PAM store audio -> node-local cache (shared by later jobs on the node; files are immutable)
STORE=$(grep -E '^\s*ss_store:' "$CONFIG" | head -1 | sed -E 's/.*ss_store: *"?([^" #]*)"?.*/\1/')
STORE=${STORE/#\~/$HOME}
if [ -n "$STORE" ] && [ "${STAGE_PAM:-auto}" != 0 ]; then
  export PAM_CACHE_DIR=/scratch/$USER/pam_cache
  mkdir -p "$PAM_CACHE_DIR"
  NEED_GB=$(python3 -c "import json,sys; m=json.load(open(sys.argv[1]+'/meta.json')); print(int(m['hours']*3600*32000*2*0.7/1e9)+1)" "$STORE")
  FREE_GB=$(df -BG --output=avail /scratch | tail -1 | tr -dc 0-9)
  if [ "${STAGE_PAM:-auto}" = 1 ] || [ "$NEED_GB" -lt $((FREE_GB / 2)) ]; then
    echo "PAMFT staging ~${NEED_GB} GB of PAM audio to $PAM_CACHE_DIR (free ${FREE_GB} GB) start=$(date +%s)"
    python3 -c "
import json,os,sys
for p in json.load(open(sys.argv[1]+'/files.json')):
    if not os.path.exists(os.path.join(sys.argv[2], p[5:])): print(p)" "$STORE" "$PAM_CACHE_DIR" > /scratch/$USER/pam_stage_$SLURM_JOB_ID.txt
    while read -r p; do d="$PAM_CACHE_DIR/$(dirname "${p#gs://}")"; mkdir -p "$d"; echo "$p $d"; done < /scratch/$USER/pam_stage_$SLURM_JOB_ID.txt \
      | xargs -r -P 16 -n 2 sh -c 'gsutil -q cp "$0" "$1/" ' || echo "PAMFT staging incomplete: missing files are read from GCS"
    rm -f /scratch/$USER/pam_stage_$SLURM_JOB_ID.txt
    echo "PAMFT staging done=$(date +%s)"
  else
    echo "PAMFT not staging (${NEED_GB} GB needed, ${FREE_GB} GB free): windows are range-read from GCS"
  fi
fi

export AVEX_DDP_TIMEOUT_MIN=${AVEX_DDP_TIMEOUT_MIN:-60}
if [ -n "$STORE" ] && [ "${PAM_BENCH:-0}" = 1 ]; then  # window-read speed from GCS (no local copy) vs the local cache
  PAM_CACHE_DIR= uv run --no-sync python - "$STORE" <<'PYEOF'
import json, random, sys, time
from concurrent.futures import ThreadPoolExecutor
from avex.data import pam_store
st = pam_store.WindowStore(sys.argv[1], None, 0.0, 1.0)
idx = [int(random.choice(st.keep)) for _ in range(64)]
for th in (1, 16):
    t = time.time()
    with ThreadPoolExecutor(th) as ex:
        list(ex.map(lambda j: st.read(j, random.randrange(2), 32000), idx))
    print(f"PAMBENCH GCS: 64 random 5 s windows with {th} threads: {64 / (time.time() - t):.1f} windows/s", flush=True)
PYEOF
fi
# The venv python directly: under srun the task environment points uv at another venv (a per-task UV_PROJECT_ENVIRONMENT).
srun --export=ALL "$PY" -m avex.cli train --config "$CONFIG"
echo "PAMFT done=$(date +%s)"
