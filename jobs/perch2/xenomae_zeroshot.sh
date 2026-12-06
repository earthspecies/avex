#!/usr/bin/env bash
# XenoMAE: export the HF artifacts from the training checkpoints (their export script, bit-exact gate), then the
# zero-shot soundscape evaluation of the xc-classifier (scripts/perch2/eval_xenomae_soundscapes.py).
# Needs the venv from jobs/perch2/xenomae_env.sh and the checkpoints from jobs/perch2/extract_xenomae.sh.
#   sbatch jobs/perch2/xenomae_zeroshot.sh           (env PARTS=pow,dart,birdset by default)
#SBATCH --partition=a100-40
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=12
#SBATCH --mem=80G
#SBATCH --time=06:00:00
#SBATCH --output="/home/%u/logs/%A_xenomae_zeroshot.log"
#SBATCH --job-name=xenomae-zeroshot
set -euo pipefail
PY=$HOME/xenomae_src/venv/bin/python
SRC=$HOME/xenomae_src/bioacoustic-ssl
X=$HOME/esp-data-dev/perch2/xenomae
M=$X/moritz_earthspecies_org/soundscape_mae
HEAD=${HEAD:-$M/multirun/xc_classifier/vit_layerwise_resume_XC1M/0/checkpoints/XCall-XC_1M-1-layerwise/step_0100000.ckpt}
ART=$X/artifacts
export PYTHONPYCACHEPREFIX=/scratch/$USER/pycache/$SLURM_JOB_ID
trap 'rm -rf /scratch/$USER/pycache/$SLURM_JOB_ID' EXIT
cd "$SRC"
grep -h "resume_from_checkpoint\|resume_from_state" "$(dirname "$(dirname "$(dirname "$HEAD")")")"/.hydra/*.yaml 2>/dev/null | head -5 || true
if [ ! -f "$ART/base/model.safetensors" ] && [ -f "$M/checkpoints/XC_1M.ckpt" ]; then
  $PY scripts/export_hf_model.py base --ckpt "$M/checkpoints/XC_1M.ckpt" --out "$ART/base"
fi
if [ ! -f "$ART/xc-classifier/model.safetensors" ]; then
  # The step_0100000 head in the backup is the pre-rebuild one: 11,737 classes = metadata/xc_v0.2.0_classes.parquet
  # (commit 71e10dd), not the released 10,799. That parquet has no common_name, which the export requires: add it
  # from gbif_names.parquet, plus has_train_audio (False for the 946 units absent from the XC v0.1.0 `all` split
  # the head trained on).
  CLASSES=$X/xc_v0.2.0_classes_named.parquet
  $PY - "$CLASSES" <<'EOF'
import sys, pandas as pd
a = pd.read_parquet("metadata/xc_v0.2.0_classes.parquet")
g = pd.read_parquet("metadata/gbif_names.parquet")[["gbifID", "common_name"]]
v1 = set(pd.read_parquet("metadata/xc_v0.1.0_all_classes.parquet").gbifID)
a = a.merge(g, on="gbifID", how="left").sort_values("label_index")
a["has_train_audio"] = a.gbifID.isin(v1)
print("classes", len(a), "| with common name", int(a.common_name.notna().sum()), "| with training audio", int(a.has_train_audio.sum()))
a.to_parquet(sys.argv[1], index=False)
EOF
  # The checkpoint is in the flat ViTProtoLayerwise layout of the code it was trained with: export (and gate) with
  # that code, commit 6c3c6fd (its published modeling code is identical to the release's up to docstrings).
  OLD=$HOME/xenomae_src/bioacoustic-ssl-6c3c6fd
  $PY -c "import timm" 2>/dev/null || uv pip install --python "$PY" -q timm  # imported by that code's models/__init__
  (cd "$OLD" && PYTHONPATH=$OLD/src $PY scripts/export_hf_model.py xc-classifier --ckpt "$HEAD" \
      --out "$ART/xc-classifier" --classes "$CLASSES")
fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
$PY ~/avex/scripts/perch2/eval_xenomae_soundscapes.py "$ART/xc-classifier" "$HEAD" \
    "${BASE_RUN:-$HOME/avex/runs/perch2/multihead_phase1_pseudo_bce/2026-11-26_07-36-22}"
gsutil -q -m cp -r "$ART" gs://foundation-models/perch2-recreation/xenomae/ && echo "artifacts uploaded"
echo ZEROSHOT DONE
