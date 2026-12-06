#!/usr/bin/env bash
# BirdCODE (EarthSpeciesProject/sed-birdcode) as soundscape pseudolabel teacher. Runs in the
# sound-event-detection checkout's own environment (node-local venv; that repo is not modified).
# sbatch --export=ALL,SRC=dart_holdout_ens8,OUT=dart_holdout_birdcode jobs/perch2/birdcode_soundscape_labels.sh
#SBATCH --partition=h100-80
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=24
#SBATCH --mem=120G
#SBATCH --output="/home/%u/logs/%A_perch2_birdcode.log"
#SBATCH --job-name="hc-birdcode"
#SBATCH --qos=normal
#SBATCH --time=47:00:00

cd ~/sound-event-detection
export PYTHONPYCACHEPREFIX=/scratch/$USER/pycache/$SLURM_JOB_ID
export HF_HOME=/scratch/$USER/hf
set -e
uv sync --frozen --no-default-groups --group gpu
srun uv run --frozen --no-sync python ~/avex/scripts/perch2/birdcode_soundscape_labels.py "$SRC" "$OUT"
echo "BIRDCODE done=$(date +%s)"
