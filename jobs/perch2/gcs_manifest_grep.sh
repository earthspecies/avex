#!/bin/bash
#SBATCH --job-name=gcs-manifest
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output="/home/%u/logs/%A_gcs_manifest.log"
# grep a gzipped tar manifest in GCS. MANIFEST, PAT via --export.
set -u
gsutil ls -l "${MANIFEST%.manifest.txt.gz}.tar.gz"
gsutil cat "$MANIFEST" | zcat > /scratch/$USER/manifest_$SLURM_JOB_ID.txt
wc -l /scratch/$USER/manifest_$SLURM_JOB_ID.txt; head -3 /scratch/$USER/manifest_$SLURM_JOB_ID.txt
echo "== matches"
grep -iE "$PAT" /scratch/$USER/manifest_$SLURM_JOB_ID.txt | grep -viE "/\.venv/|site-packages|/wandb/|\.pyc$" | head -500
cp /scratch/$USER/manifest_$SLURM_JOB_ID.txt /home/$USER/logs/moritz_manifest.txt
