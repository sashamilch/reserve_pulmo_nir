#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 2 || $# -gt 3 ]]; then
    echo "Usage: bash scripts/train.sh CONFIG DATA_ROOT [OUTPUT_DIR]" >&2
    exit 2
fi
config=$1
root=$2
run_dir=${3:-"$root/runs/$(basename "$config" .yaml)"}
mkdir -p "$run_dir"
uv run --frozen --group experiment python -m pneumonia.train \
    --config "$config" --root "$root" --output "$run_dir"
