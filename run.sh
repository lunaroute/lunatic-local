#!/bin/bash
# Launch llama-server with the tuned config for this iGPU.
#   ./run.sh            -> http://127.0.0.1:8080
#   CTX=16384 ./run.sh  -> custom context
set -euo pipefail
cd "$(dirname "$0")"

CTX=${CTX:-8192}
PORT=${PORT:-8080}
BIN=./build-vulkan/bin/llama-server
MODEL=models/Qwen3.8-27B-UD-IQ4_XS.gguf

exec "$BIN" \
  -m "$MODEL" \
  -ngl 99 \
  -fa 1 \
  -t 8 \
  -ub 1024 \
  -c "$CTX" \
  --spec-type draft-mtp \
  --spec-draft-n-max 3 \
  --host 127.0.0.1 --port "$PORT"
