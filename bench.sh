#!/bin/bash
# Reproduce the benchmark matrix for Qwen3.8-27B IQ4_XS on Arc B390 (Panther Lake).
set -uo pipefail
cd "$(dirname "$0")"

B=./build-vulkan/bin/llama-bench
M=models/Qwen3.8-27B-UD-IQ4_XS.gguf

# IMPORTANT: the GGUF is mmap'd and read by the iGPU directly. If its 14.3 GB
# fall out of page cache, prompt processing drops from ~284 to ~185 t/s.
# With 30 GB RAM that happens easily -- warm the cache before every run.
echo "warming page cache..."
cat "$M" > /dev/null

echo "=== llama-bench: CPU vs Vulkan (pp512 / tg128) ==="
$B -m $M -ngl 0  -t 16 -p 512 -n 128 -r 3 2>/dev/null | grep -E '^\|.*(pp512|tg128)'
$B -m $M -ngl 99 -t 8  -p 512 -n 128 -r 3 2>/dev/null | grep -E '^\|.*(pp512|tg128)'

echo
echo "=== prompt processing vs ubatch ==="
for ub in 256 512 1024 2048; do
  printf "ub=%-5s " $ub
  $B -m $M -ngl 99 -fa 1 -t 8 -p 512 -n 0 -ub $ub -r 2 2>/dev/null \
    | grep pp512 | awk -F'|' '{print $NF}'
done

echo
echo "=== generation: plain vs MTP speculative decoding ==="
for spec in "" "--spec-type draft-mtp"; do
  label=${spec:-plain}
  ./bench_server.sh "tg[$label]" $spec -ub 1024
done
