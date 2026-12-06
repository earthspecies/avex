#!/usr/bin/env bash
# Export the XenoMAE base encoder (XC_1M.ckpt) with their gated export script and check that it equals the encoder
# inside the exported xc-classifier artifact (the head was trained on a frozen copy of it). CPU only.
#   sbatch jobs/perch2/xenomae_export_base.sh
#SBATCH --partition=t4
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output="/home/%u/logs/%A_xenomae_export_base.log"
#SBATCH --job-name=xenomae-base
set -euo pipefail
PY=$HOME/xenomae_src/venv/bin/python
X=$HOME/esp-data-dev/perch2/xenomae
ART=$X/artifacts
cd ~/xenomae_src/bioacoustic-ssl
[ -f "$ART/base/model.safetensors" ] || $PY scripts/export_hf_model.py base \
    --ckpt "$X/moritz_earthspecies_org/soundscape_mae/checkpoints/XC_1M.ckpt" --out "$ART/base"
$PY - "$ART" <<'EOF'
import sys
from safetensors.torch import load_file
import torch
art = sys.argv[1]
b = load_file(f"{art}/base/model.safetensors")
c = {k.removeprefix("encoder."): v for k, v in load_file(f"{art}/xc-classifier/model.safetensors").items() if k.startswith("encoder.")}
same = [k for k in b if k in c and torch.equal(b[k], c[k])]
print(f"base tensors {len(b)}, classifier encoder tensors {len(c)}, identical {len(same)}; "
      f"differ: {[k for k in b if k in c and k not in same][:5]}; only in base: {[k for k in b if k not in c][:5]}")
EOF
gsutil -q -m cp -r "$ART/base" gs://foundation-models/perch2-recreation/xenomae/artifacts/ && echo "base artifact uploaded"
echo BASE DONE
