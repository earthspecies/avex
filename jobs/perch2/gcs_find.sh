#!/bin/bash
#SBATCH --job-name=gcs-find
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output="/home/%u/logs/%A_gcs_find.log"
# Lists a GCS prefix and greps for patterns. PREFIX, PAT (egrep) via --export.
set -u
echo "PREFIX=$PREFIX PAT=$PAT"
gsutil ls "$PREFIX" | head -100
echo "== matches"
gsutil ls -l -r "$PREFIX**" 2>/dev/null | grep -iE "$PAT" | head -400
