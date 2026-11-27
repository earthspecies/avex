# Source AFTER `uv sync`: switch this job's venv to alp-data branch `david-nlm-alp` (local
# checkout ~/esp-data-dev/alp-data), which adds time-range audio reads (ffmpeg GCS range
# requests) and observation.org. Installed as a snapshot into the job venv only; the lock file
# and other jobs are untouched. On that branch `version:` in xeno-canto / inaturalist configs
# is IGNORED unless ALP_DATA_XC_INAT_VERSION is set, so pin it to the release we train on.
ALP_SRC=${ALP_SRC:-$HOME/esp-data-dev/alp-data}
PY=$(uv run --no-sync python -c 'import sys; print(sys.executable)')
echo "alp-data source: $ALP_SRC @ $(git -C "$ALP_SRC" rev-parse --short HEAD) ($(git -C "$ALP_SRC" rev-parse --abbrev-ref HEAD))"
uv pip install --python "$PY" --no-deps --reinstall-package alp-data "$ALP_SRC"
uv pip install --python "$PY" "psutil>=7.1.3"
export ALP_DATA_XC_INAT_VERSION=0.2.0
