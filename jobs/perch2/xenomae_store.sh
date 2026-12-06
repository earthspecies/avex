#!/usr/bin/env bash
# XenoMAE xc-classifier as soundscape pseudolabel teacher (scripts/perch2/xenomae_soundscape_labels.py), in the
# bioacoustic-ssl venv. Range-mask the result afterwards with jobs/perch2/range_mask_store.sh as for BirdCODE.
#   sbatch --export=ALL,SRC=dart_holdout_ens8,OUT=dart_holdout_xenomae jobs/perch2/xenomae_store.sh
#SBATCH --partition=a100-40
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=12
#SBATCH --mem=60G
#SBATCH --time=04:00:00
#SBATCH --output="/home/%u/logs/%A_xenomae_store.log"
#SBATCH --job-name=xenomae-store
set -euo pipefail
export PYTHONPYCACHEPREFIX=/scratch/$USER/pycache/$SLURM_JOB_ID
trap 'rm -rf /scratch/$USER/pycache/$SLURM_JOB_ID' EXIT
cd ~/xenomae_src
~/xenomae_src/venv/bin/python ~/avex/scripts/perch2/xenomae_soundscape_labels.py \
    ~/esp-data-dev/perch2/xenomae/artifacts/xc-classifier "$SRC" "$OUT"
echo "XENOMAE STORE done=$(date +%s)"
