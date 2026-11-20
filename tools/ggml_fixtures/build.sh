#!/bin/sh
# Builds the fixture generator against the llama.cpp build in this repo.
set -e
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
OUT=${OUT:-$ROOT/tools/ggml_fixtures}
gcc -O2 -std=c11 -o "$OUT/ggml_fixtures" "$OUT/main.c" \
    -I "$ROOT/llama.cpp/ggml/include" -I "$ROOT/llama.cpp/ggml/src" \
    -L "$ROOT/build-vulkan/bin" -lggml-base -lggml \
    -Wl,-rpath,"$ROOT/build-vulkan/bin" -lm
