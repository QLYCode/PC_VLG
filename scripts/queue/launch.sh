#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-python}
export TOKENIZERS_PARALLELISM=false
mkdir -p runs/queue_gpu3
exec "$PY" -u -m scripts.queue.queue_pc_vlg --gpu 3 "$@"
