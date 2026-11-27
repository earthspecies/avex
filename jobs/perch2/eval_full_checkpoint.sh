#!/usr/bin/env bash
# Evaluate a checkpoint of the full multi-head run.
#   MODE=birdset   : zero-shot BirdSet (8 soundscape test sets) + POW + Dartmouth + Giant Otters (eval_fastmode.py)
#   MODE=retrieval : avex retrieval/clustering suite (beans, birdset, repertoire, individual_id), one GPU, sequential
# sbatch --export=ALL,MODE=birdset,RUN=runs/perch2/multihead_phase1_pseudo_bce/<ts>,CKPT=checkpoint_epoch_028.pt jobs/perch2/eval_full_checkpoint.sh
#SBATCH --partition=h100-80
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=24
#SBATCH --mem=150G
#SBATCH --output="/home/%u/logs/%A_perch2_fulleval.log"
#SBATCH --job-name="hc-fulleval"
#SBATCH --qos=naturelm

cd ~/avex
export PYTHONPYCACHEPREFIX=/scratch/$USER/pycache/$SLURM_JOB_ID
TOK=$(curl -s -H 'Metadata-Flavor: Google' \
  http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token \
  | sed -E 's/.*"access_token":"([^"]+)".*/\1/')
export UV_KEYRING_PROVIDER=disabled
export UV_INDEX_ESP_PYPI_USERNAME=oauth2accesstoken
export UV_INDEX_ESP_PYPI_PASSWORD="$TOK"
uv sync --group project-dev --group gpu
PY=$(uv run --no-sync python -c 'import sys; print(sys.executable)')
if [[ "$(hostname)" == *h100* ]]; then
  uv pip install --python "$PY" --reinstall-package torch --reinstall-package torchvision --reinstall-package torchaudio \
      torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu126
fi
source jobs/perch2/alp_data_branch_env.sh

if [ "${MODE:-birdset}" = birdset ]; then
  # sbatch --export splits on commas: pass several parts as EVAL_PARTS=birdset+pow+dart
  EVAL_PARTS=${EVAL_PARTS:-birdset,pow,dart,otters}
  export EVAL_PARTS=${EVAL_PARTS//+/,}
  srun uv run --no-sync python scripts/perch2/eval_fastmode.py "$RUN" "$CKPT"
else
  CFG=${CFG:-configs/evaluation_configs/suite_retrieval_perch2_recreation.yml}
  NAME=${NAME:-suite_retrieval_perch2_recreation}
  # BENCH=repertoire+individual_id restricts the list; NUM_WORKERS=0 avoids DataLoader worker processes, which die
  # whenever another job of the same user ends on the node (shared-memory wipe) - slower but it finishes.
  ALL="beans:benchmark_beans_gcs birdset:benchmark_birdset_retrieval repertoire:benchmark_id_repertoire_48khz individual_id:individual_id_gcs"
  for pair in $ALL; do
    case "+${BENCH:-beans+birdset+repertoire+individual_id}+" in *"+${pair%%:*}+"*) ;; *) continue ;; esac
    TAG=${pair%%:*}; DS=configs/data_configs/${pair##*:}.yml
    echo "FULLEVAL retrieval $TAG start=$(date +%s)"
    # Retry: a job of the same user ending on the node wipes /dev/shm and kills freshly started workers.
    for attempt in 1 2 3; do
      srun uv run --no-sync avex evaluate --config "$CFG" \
          --patch "dataset_config=${DS}" \
          --patch "save_dir=evaluation_results/${NAME}_${TAG}" \
          --patch "results_csv_path=evaluation_results/${NAME}_${TAG}/results.csv" \
          --patch "num_workers=${NUM_WORKERS:-8}" && break
      echo "FULLEVAL retrieval $TAG FAILED (attempt $attempt)"; sleep 20
    done
  done
fi
echo "FULLEVAL done=$(date +%s)"
