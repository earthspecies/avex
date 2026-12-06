#!/usr/bin/env bash
# avex retrieval/clustering suite for a multi-head XenoMAE checkpoint (multihead.backbone: xenomae), one GPU.
# Writes a backbone-only copy of the checkpoint (frontend.* + encoder.*) to node-local /scratch (checking the
# backbone loads with no missing keys), then runs `avex evaluate` per benchmark with
# configs/evaluation_configs/suite_retrieval_perch2_xmae.yml. Embedding caches (*.h5) stay on /scratch; the
# results (csv/jsonl/summaries) are copied to evaluation_results/${NAME}_<bench>/.
#   sbatch --export=ALL,BENCH=watkins jobs/perch2/eval_retrieval_xmae.sh               (sanity: 1 dataset)
#   sbatch jobs/perch2/eval_retrieval_xmae.sh                                          (beans+birdset+repertoire+individual_id)
# Env: RUN (run dir), CKPT (file in RUN), NAME (results prefix), BENCH (a+b+...), NUM_WORKERS (0 = no worker
# processes, use when workers die with SemLock._rebuild FileNotFoundError).
#SBATCH --partition=h100-80
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=24
#SBATCH --mem=150G
#SBATCH --output="/home/%u/logs/%A_perch2_xmae_retrieval.log"
#SBATCH --job-name="hc-xmae-retrieval"
#SBATCH --qos=normal
#SBATCH --time=47:00:00

cd ~/avex
RUN=${RUN:-runs/perch2/multihead_recipe_xmae/2026-11-28_04-26-57}
CKPT=${CKPT:-final_model.pt}
NAME=${NAME:-suite_retrieval_perch2_xmae}
CFG=configs/evaluation_configs/suite_retrieval_perch2_xmae.yml
WORK=/scratch/$USER/xmae_eval/$SLURM_JOB_ID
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

# ---- backbone-only checkpoint on /scratch (strict load into the eval wrapper = no missing / unexpected keys)
SLIM=$WORK/backbone_$(basename "$CKPT")
SRC="$RUN/$CKPT"
if [[ "$RUN" == gs://* ]]; then  # run dir in GCS: copy the checkpoint to node-local scratch first
  gsutil -q cp "$SRC" "$WORK/full_$(basename "$CKPT")" || { echo "FULLEVAL checkpoint download FAILED"; exit 1; }
  SRC="$WORK/full_$(basename "$CKPT")"
fi
uv run --no-sync python - "$SRC" "$SLIM" <<'EOF' || { echo "FULLEVAL slim checkpoint FAILED"; exit 1; }
import sys, torch
from avex.models.xenomae_eval import Model
src, dst = sys.argv[1], sys.argv[2]
sd = torch.load(src, map_location="cpu", weights_only=False, mmap=True)
print("checkpoint epoch:", sd.get("epoch") if isinstance(sd, dict) else None)
sd = sd.get("model_state_dict", sd)
clean = {k.removeprefix("module.").replace("_orig_mod.", ""): v for k, v in sd.items()}
slim = {k: v.clone() for k, v in clean.items() if k.startswith(("encoder.", "frontend."))}
dropped = sorted({k.split(".")[0] for k in clean if k not in slim})
m = Model(device="cpu", pretrained=False)
res = m.load_state_dict(slim, strict=True)
print(f"backbone tensors kept: {len(slim)} / {len(clean)}; strict load into xenomae_eval OK; dropped top-level: {dropped}")
torch.save({"model_state_dict": slim}, dst)
EOF
ls -la "$SLIM"
sed "s#^\(\s*checkpoint_path:\).*#\1 ${SLIM}#" "$CFG" > "$WORK/suite.yml"
grep -n checkpoint_path "$WORK/suite.yml"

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
