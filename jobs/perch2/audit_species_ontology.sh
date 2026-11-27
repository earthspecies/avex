#!/usr/bin/env bash
# Metadata audit for the Perch-2.0-style multi-head run (CPU only, reads CSVs, no audio).
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --output="/home/%u/logs/%A_perch2_ontology.log"
#SBATCH --job-name="perch2-onto"

cd ~/avex
TOK=$(curl -s -H 'Metadata-Flavor: Google' \
  http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token \
  | sed -E 's/.*"access_token":"([^"]+)".*/\1/')
export UV_KEYRING_PROVIDER=disabled
export UV_INDEX_ESP_PYPI_USERNAME=oauth2accesstoken
export UV_INDEX_ESP_PYPI_PASSWORD="$TOK"
uv sync --group project-dev
srun uv run python scripts/perch2/audit_species_ontology.py
