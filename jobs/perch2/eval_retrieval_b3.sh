#!/usr/bin/env bash
# avex retrieval/clustering suite for a multi-head EfficientNet-B3 checkpoint (efficientnet_multihead), one GPU.
# Same embedding as the earlier B3 suite runs (model.features, mean-pooled; configs/run_configs/perch2/perch2_multihead_eval.yml).
# Copies the checkpoint to node-local /scratch (from GCS when RUN is gs://), then runs `avex evaluate` per benchmark
# with configs/evaluation_configs/suite_retrieval_perch2_recreation.yml (checkpoint_path / run_name patched).
# Embedding caches (*.h5) stay on /scratch; results (csv/jsonl/summaries) go to evaluation_results/${NAME}_<bench>/.
#   sbatch --export=ALL,RUN=gs://.../<run>/<ts>,NAME=suite_retrieval_perch2_b3kd,BENCH=watkins jobs/perch2/eval_retrieval_b3.sh  (sanity)
# Env: RUN (run dir), CKPT (file in RUN), NAME (results prefix), BENCH (a+b+...), NUM_WORKERS (0 = no worker
# processes, use when workers die with SemLock._rebuild FileNotFoundError).
#SBATCH --partition=h100-80
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=24
#SBATCH --mem=150G
#SBATCH --output="/home/%u/logs/%A_perch2_b3_retrieval.log"
#SBATCH --job-name="hc-b3-retrieval"
#SBATCH --qos=normal
#SBATCH --time=47:00:00

cd ~/avex
RUN=${RUN:?set RUN to the run directory}
CKPT=${CKPT:-final_model.pt}
NAME=${NAME:-suite_retrieval_perch2_b3}
CFG=configs/evaluation_configs/suite_retrieval_perch2_recreation.yml
WORK=/scratch/$USER/b3_eval/$SLURM_JOB_ID
mkdir -p "$WORK"
trap 'rm -rf "$WORK" /scratch/$USER/pycache/$SLURM_JOB_ID' EXIT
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

# ---- checkpoint on node-local /scratch (downloaded when RUN is a gs:// run dir), patched into the B3 suite config
SRC="$RUN/$CKPT"
if [[ "$RUN" == gs://* ]]; then
  gsutil -q cp "$SRC" "$WORK/$(basename "$CKPT")" || { echo "FULLEVAL checkpoint download FAILED"; exit 1; }
  SRC="$WORK/$(basename "$CKPT")"
fi
ls -la "$SRC"
sed -e "s#^\(\s*checkpoint_path:\).*#\1 ${SRC}#" -e "s#^\(  - run_name:\).*#\1 ${NAME}#" "$CFG" > "$WORK/suite.yml"
grep -nE "checkpoint_path|run_name" "$WORK/suite.yml"

ALL="beans:benchmark_beans_gcs birdset:benchmark_birdset_retrieval repertoire:benchmark_id_repertoire_48khz individual_id:individual_id_gcs watkins:benchmark_watkins cbi:benchmark_cbi"
for pair in $ALL; do
  case "+${BENCH:-beans+birdset+repertoire+individual_id}+" in *"+${pair%%:*}+"*) ;; *) continue ;; esac
  TAG=${pair%%:*}; DS=configs/data_configs/${pair##*:}.yml
  OUT=$WORK/${NAME}_${TAG}
  echo "FULLEVAL retrieval $TAG start=$(date +%s)"
  for attempt in 1 2 3; do
    srun uv run --no-sync avex evaluate --config "$WORK/suite.yml" \
        --patch "dataset_config=${DS}" \
        --patch "save_dir=${OUT}" \
        --patch "results_csv_path=${OUT}/results.csv" \
        --patch "num_workers=${NUM_WORKERS:-8}" && break
    echo "FULLEVAL retrieval $TAG FAILED (attempt $attempt)"; sleep 20
  done
  mkdir -p "evaluation_results/${NAME}_${TAG}"
  tar -C "$OUT" --exclude='*.h5' -cf - . | tar -C "evaluation_results/${NAME}_${TAG}" -xf -
  echo "FULLEVAL retrieval $TAG done=$(date +%s) -> evaluation_results/${NAME}_${TAG}"
done
echo "FULLEVAL done=$(date +%s)"
