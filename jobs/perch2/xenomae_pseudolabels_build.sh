#!/usr/bin/env bash
# XenoMAE pseudolabels, step 3: events at threshold(s), geo filter, BirdCODE merge, stats (CPU; runs in the
# sound-event-detection env for geopandas + alp-data's GBIFConverter; that repo is not modified).
#   sbatch --export=ALL,THRS="0.5" jobs/perch2/xenomae_pseudolabels_build.sh
#SBATCH --partition=a100-40
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=120G
#SBATCH --output="/home/%u/logs/%A_xm_pseudo_build.log"
#SBATCH --job-name="xmpl-build"

cd ~/sound-event-detection
export PYTHONPYCACHEPREFIX=/scratch/$USER/pycache/$SLURM_JOB_ID
set -e
export UV_PROJECT_ENVIRONMENT=/scratch/$USER/venvs/sed_$SLURM_JOB_ID
uv sync --frozen --no-default-groups
cd ~/avex
VENV=/scratch/$USER/venvs/sed_$SLURM_JOB_ID
"$VENV/bin/python" scripts/perch2/xenomae_pseudolabels.py build ${THRS:-0.17}
