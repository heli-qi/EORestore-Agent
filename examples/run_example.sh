#!/usr/bin/env bash
# Restore one degraded tile from start to end: tile 10 of the synthetic benchmark chain cloud_noise_sr
# (cloud, then noise, then 4x downsampling), downloaded from the Hugging Face dataset.
#
#   examples/run_example.sh [OUT]          # OUT defaults to results/example
#
# Before running: the setup of the README, the perception model served by
# scripts/serve_perception.sh in another shell, and the environment eorestore active.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:-$ROOT/results/example}"
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"
FILE="synthetic_benchmark/images/cloud_noise_sr/10.png"

python - "$FILE" "$OUT/input" <<'PY'
import sys
from huggingface_hub import hf_hub_download

hf_hub_download("qiheli1998/EORestore-Agent", sys.argv[1], repo_type="dataset", local_dir=sys.argv[2])
PY

cd "$ROOT"
python scripts/run_agent.py "$OUT/input/$FILE" --out "$OUT"
echo "degraded input: $OUT/input/$FILE"
echo "trajectory log: $OUT/runs/10/trajectory.json"
echo "restored image: $OUT/final/10.png"
