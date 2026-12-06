#!/bin/bash
#SBATCH --job-name=xenomae-extract
#SBATCH --partition=t4
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output="/home/%u/logs/%A_xenomae_extract.log"
# Stream the backup tarball and extract the bioacoustic-ssl (XenoMAE / BirdMAE) checkpoints + code.
set -euo pipefail
TAR=gs://esp-okapi-backups/nfs-home/moritz-nfs-home/home-moritz_earthspecies_org-esp-nfs-server-20260911T090855Z.tar.gz
DEST=$HOME/esp-data-dev/perch2/xenomae
mkdir -p "$DEST"
P=moritz_earthspecies_org/soundscape_mae
DEC="gzip -dc"; command -v pigz >/dev/null && DEC="pigz -dc -p 6"
date
gsutil cat "$TAR" | $DEC | tar -x -C "$DEST" --wildcards --no-anchored \
  "$P/checkpoints/XC_1M.ckpt" "$P/checkpoints/xc_head_XC_1M_step_0075000.ckpt" "$P/checkpoints/birdmae_base.ckpt" \
  "$P/checkpoints/XC_nasa_1M.ckpt" \
  "$P/multirun/xc_classifier/vit_layerwise_resume_XC1M/0/checkpoints/XCall-XC_1M-1-layerwise/step_0100000.ckpt" \
  "$P/hf_model/*" "$P/src/*.py" "$P/configs/*" "$P/metadata/*" "$P/pyproject.toml" "$P/README.md" \
  "$P/multirun/xc_classifier/vit_layerwise_resume_XC1M/0/.hydra/*"
date
find "$DEST" -name "*.ckpt" -exec ls -la {} \;
gsutil -m cp -r "$DEST/$P/checkpoints" "$DEST/$P/multirun" gs://foundation-models/perch2-recreation/xenomae/ && echo "GCS copy OK"
echo ALL DONE
