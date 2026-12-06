# Sourced by the CLAP2 jobs: project env from the lock + open_clip_torch into THIS job's venv only.
cd ~/avex
TOK=$(curl -s -H 'Metadata-Flavor: Google' \
  http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token \
  | sed -E 's/.*"access_token":"([^"]+)".*/\1/')
export UV_KEYRING_PROVIDER=disabled
export UV_INDEX_ESP_PYPI_USERNAME=oauth2accesstoken
export UV_INDEX_ESP_PYPI_PASSWORD="$TOK"
echo "GAR token length: ${#TOK}"
echo "UV_PROJECT_ENVIRONMENT=$UV_PROJECT_ENVIRONMENT"
uv sync --group project-dev --group gpu
# open_clip_torch>=4.2.1 (CLAP2 / NaFlex audio) is not in uv.lock and needs timm>=1.0.30 (lock: 1.0.26).
# The venv is per job (/scratch/$USER/venvs/<jobid>), so this does not touch other jobs; pyproject/uv.lock
# stay untouched. `uv run --no-sync` afterwards so uv does not put the locked timm back.
PY=$(uv run --no-sync python -c 'import sys; print(sys.executable)')
echo "venv python: $PY"
case "$PY" in /scratch/*) ;; *) echo "refusing to pip-install outside a node-local job venv"; exit 1 ;; esac
TORCH_BEFORE=$("$PY" -c 'import torch; print(torch.__version__)')
uv pip install --python "$PY" 'open_clip_torch>=4.2.1' "torch==${TORCH_BEFORE%%+*}"
"$PY" -c 'import torch, timm, open_clip, soundfile; print("torch", torch.__version__, "(before: '"$TORCH_BEFORE"')", "timm", timm.__version__, "open_clip", open_clip.__version__, "soundfile", soundfile.__version__, "cuda", torch.cuda.is_available())'
