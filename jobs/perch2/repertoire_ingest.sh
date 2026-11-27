#!/usr/bin/env bash
# Call-type ("repertoire") validation sets: monk parakeet (Edmond) and plains zebra (GCS / Dryad).
# CPU only. Uses its own venv on node-local scratch (the shared ~/avex/.venv is not touched).
#   sbatch --export=ALL,STAGE=probe|zlist|monk|zebra|both|capprobe|capuchin   (probe first: it fetches the raw files into $RAW) jobs/perch2/repertoire_ingest.sh
#SBATCH --partition=cpu
#SBATCH --qos=naturelm
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=2:00:00
#SBATCH --job-name=perch2-rep-ingest
#SBATCH --output=/home/%u/logs/%j_perch2_rep_ingest.log

set -u
SCRIPTS=~/avex/scripts/perch2/repertoire
OUT=~/esp-data-dev/perch2/repertoire_val
RAW=$OUT/_raw
VENV=/scratch/$USER/rep_ingest_venv_$SLURM_JOB_ID
export PYTHONPYCACHEPREFIX=/scratch/$USER/pycache/$SLURM_JOB_ID
export UV_KEYRING_PROVIDER=disabled
trap 'rm -rf "$VENV" /scratch/$USER/pycache/$SLURM_JOB_ID /scratch/$USER/rep_ingest_tmp_$SLURM_JOB_ID' EXIT
mkdir -p "$RAW/monk_parakeet" "$RAW/plains_zebra" /scratch/$USER/rep_ingest_tmp_$SLURM_JOB_ID
cd /scratch/$USER/rep_ingest_tmp_$SLURM_JOB_ID
uv venv --python 3.13 "$VENV" || exit 1
PY=$VENV/bin/python
uv pip install --python "$PY" --default-index https://pypi.org/simple \
    numpy scipy pandas soundfile soxr rdata openpyxl requests || exit 1
echo "REP stage=${STAGE:-probe} node=$(hostname) $(date -Is)"
case "${STAGE:-probe}" in
  probe)
    "$PY" -I "$SCRIPTS/probe.py" "$RAW/monk_parakeet"
    bash "$SCRIPTS/probe_zebra.sh" "$RAW/plains_zebra"
    ;;
  zlist) "$PY" -I "$SCRIPTS/list_zebra_zip.py" "$RAW/plains_zebra" ;;
  monk)  "$PY" -I "$SCRIPTS/build_monk_parakeet.py" "$RAW/monk_parakeet" "$OUT/monk_parakeet" ;;
  capprobe)
    C=$RAW/bearded_capuchin; mkdir -p "$C"
    if [ ! -s "$C/dryad_155085.zip" ]; then
      code=$(curl -s -L --max-time 1500 -A "python-requests (dataset ingest)" -o "$C/dryad_155085.bin" \
             -w '%{http_code} %{size_download} %{content_type}' "https://datadryad.org/api/v2/versions/155085/download")
      echo "CPROBE dryad version download -> $code ; $(file -b "$C/dryad_155085.bin" | cut -c1-80)"
      if file -b "$C/dryad_155085.bin" | grep -qi "zip archive"; then mv "$C/dryad_155085.bin" "$C/dryad_155085.zip"
      else head -c 400 "$C/dryad_155085.bin"; echo; rm -f "$C/dryad_155085.bin"; echo "CPROBE download FAILED"; exit 1; fi
    fi
    uv pip install --python "$PY" --default-index https://pypi.org/simple libarchive-c py7zz || echo "CPROBE optional rar backends not installed"
    "$PY" -I "$SCRIPTS/probe_capuchin.py" "$C" ;;
  capuchin) "$PY" -I "$SCRIPTS/build_bearded_capuchin.py" "$RAW/bearded_capuchin" "$OUT/bearded_capuchin" ;;
  both)  "$PY" -I "$SCRIPTS/build_monk_parakeet.py" "$RAW/monk_parakeet" "$OUT/monk_parakeet"
         "$PY" -I "$SCRIPTS/build_plains_zebra.py" "$RAW/plains_zebra" "$OUT/plains_zebra" ;;
  zebra) "$PY" -I "$SCRIPTS/build_plains_zebra.py" "$RAW/plains_zebra" "$OUT/plains_zebra" ;;
esac
echo "REP_JOB_END rc=$? $(date -Is)"
