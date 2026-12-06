#!/usr/bin/env bash
# BirdCODE scores for the PAM pipeline (scripts/perch2/pam_birdcode_infer.py), sound-event-detection env, one A100.
#   sbatch --export=ALL,ARGS="upper_waiakea 0 1" jobs/perch2/pam_birdcode.sh      (LIMIT_HOURS=10 for a slice)
# A100 partition: cancel as soon as another user has a job on a100-40.
#SBATCH --partition=a100-40
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=12
#SBATCH --mem=60G
#SBATCH --output="/home/%u/logs/%A_pam_birdcode.log"
#SBATCH --job-name="pam-bc"
set -e
export PYTHONPYCACHEPREFIX=/scratch/$USER/pycache/$SLURM_JOB_ID
export HF_HOME=/scratch/$USER/hf
export UV_PROJECT_ENVIRONMENT=/scratch/$USER/venvs/sed_$SLURM_JOB_ID
trap 'rm -rf /scratch/$USER/pycache/$SLURM_JOB_ID $UV_PROJECT_ENVIRONMENT' EXIT
cd ~/sound-event-detection
uv sync --frozen --no-default-groups --python 3.12 --group gpu
cd ~/avex
"$UV_PROJECT_ENVIRONMENT/bin/python" scripts/perch2/pam_birdcode_infer.py $ARGS
echo "PAMBC done=$(date +%s)"
