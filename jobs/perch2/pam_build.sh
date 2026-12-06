#!/usr/bin/env bash
# PAM pipeline build step: geo prior, events, statistics and training stores (scripts/perch2/pam_pipeline.py build),
# in the sound-event-detection env (geopandas + alp-data GBIFConverter; that repo is not modified).
#   sbatch --export=ALL,ARGS="build upper_waiakea 0.17",ARMS=100+500+all jobs/perch2/pam_build.sh   (ARMS: "+"-separated)
#SBATCH --partition=t4
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --output="/home/%u/logs/%A_pam_build.log"
#SBATCH --job-name="pam-build"
set -e
export PYTHONPYCACHEPREFIX=/scratch/$USER/pycache/$SLURM_JOB_ID
export UV_PROJECT_ENVIRONMENT=/scratch/$USER/venvs/sed_$SLURM_JOB_ID
trap 'rm -rf /scratch/$USER/pycache/$SLURM_JOB_ID $UV_PROJECT_ENVIRONMENT' EXIT
cd ~/sound-event-detection
uv sync --frozen --no-default-groups --python 3.12
cd ~/avex
"$UV_PROJECT_ENVIRONMENT/bin/python" scripts/perch2/pam_pipeline.py $ARGS
