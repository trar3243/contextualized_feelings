#!/usr/bin/env bash
# USAGE: bash scripts/01_download.sh [destination]
# Input: Zenodo record 15616911. Default destination: data/raw/POLITISKY24/.
# Output: The two raw Parquet datasets. Steps: choose destination, resume downloads.
set -euo pipefail
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  echo "USAGE: bash scripts/01_download.sh [destination]"
  echo "Default destination: <repository>/data/raw/POLITISKY24/"
  echo "Downloads stance labels and post history; resumes partial downloads."
  exit 0
fi
# Locate the repository so the command works from any working directory.
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd -- "$script_dir/.." && pwd)"
destination="${1:-$repo_dir/data/raw/POLITISKY24}"

# Use the same Logger class as the Python stages.
log() {
  PYTHONPATH="$repo_dir" "$repo_dir/.venv/bin/python" -c \
    'import sys; from lib.Logger import Logger; Logger("01_download").print(sys.argv[1])' "$1"
}
log "Preparing download directory: $destination"

# Create the destination and list the two inputs required by stage 2.
mkdir -p "$destination"
base_url="https://zenodo.org/records/15616911/files"
files=(
  "user_post_history_dataset.parquet"
  "llm_annotated_full_user_stance_dataset.parquet"
)

# Resume each download if it was interrupted.
for file in "${files[@]}"; do
  log "Reading $base_url/$file?download=1; writing $destination/$file"
  wget -nv -c -O "$destination/$file" "$base_url/$file?download=1"
done

log "Download stage complete: $destination"
