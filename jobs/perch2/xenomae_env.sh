#!/usr/bin/env bash
# Build the venv for ESP's bioacoustic-ssl (XenoMAE) code: ~/xenomae_src/venv (shared by the XenoMAE
# export / evaluation jobs; it never touches ~/avex/.venv). Torch is the repo's own cu126 pin, which
# runs on both the A100 and the H100 nodes. transformers is not in their lock (hf_model needs it):
# installed into this venv only, at the version their docstrings name.
#   sbatch jobs/perch2/xenomae_env.sh
#SBATCH --partition=t4
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output="/home/%u/logs/%A_xenomae_env.log"
#SBATCH --job-name=xenomae-env
set -euo pipefail
cd ~/xenomae_src/bioacoustic-ssl
export UV_PROJECT_ENVIRONMENT=$HOME/xenomae_src/venv
export UV_KEYRING_PROVIDER=disabled
uv sync --no-default-groups --group gpu
uv pip install --python "$UV_PROJECT_ENVIRONMENT/bin/python" "transformers==4.57.1" scikit-learn
"$UV_PROJECT_ENVIRONMENT/bin/python" -c 'import torch, torchaudio, transformers, sklearn, bioacoustic_ssl; print("torch", torch.__version__, torch.version.cuda, "transformers", transformers.__version__)'
echo ENV DONE
