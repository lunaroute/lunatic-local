# Muse Glimmer 1.5 30B Q4_K on RTX 3090 CUDA

Use one, two or four RTX 3090s on Linux. NVLink and peer access are not required. Use the **INT4-Q4_K** target and matching DFlash-2 drafter from [Meta's GGUF export](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF), not a mixed K-quant or [Blackwell NVFP4](muse-glimmer-1.5-rtxpro6000.md) checkpoint. The first load builds two sibling `.qsc` caches. Allow about 18 GiB of extra disk space and keep the caches between runs.

```bash
CUDA_SM=sm_86 cargo build --release --locked --no-default-features --features cuda \
  --bin lunatic-local --bin perf_glimmer
b=target/release
dir=models/glimmer
model=$dir/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
draft=$dir/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
tp=1                        # or 2 or 4
"$b/lunatic-local" probe --ctx 8192
"$b/lunatic-local" info "$model" --ctx 8192 --tp "$tp" --draft "$draft"
"$b/perf_glimmer" --model "$model" --ctx 8192 --chunk 512 --tp "$tp" \
  --no-draft --gpu-parity --bench-verify --pp 512 --iters 5 --n-gen 0
"$b/lunatic-local" serve "$model" --ctx 8192 --chunk 512 --tp "$tp" \
  --draft "$draft" --host 127.0.0.1 --port 8080
```

The engine uses one text slot with FP16 KV. `--devices 0,1` pins a TP=2 pair; otherwise the picker prefers P2P, then wider PCIe links for host staging. Check actual free VRAM on **every** device: the draft and its shortlist live on rank zero. At `--ctx 8192`, measured VRAM in GiB was **17.88** at TP=1, **11.74 / 7.37** at TP=2 and **8.51 / 4.14 / 3.83 / 3.83** at TP=4. `info` is an estimate, not a per-rank peak measurement.

After `GET /v1/models` returns HTTP 200, try:

```bash
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"default","temperature":0,"reasoning_effort":"none","max_tokens":512,"messages":[{"role":"user","content":"Write a Python binary search tree with type hints and tests."}]}'
```

Temperature zero uses DFlash-2 tree verification with up to 15 proposals plus the anchor. Use `--no-draft` for ordinary decode or `LUNATIC_GLIMMER_TREE=0` for linear verification. Positive temperatures sample directly from the target. See the [benchmark commands, prompt sensitivity and output comparisons](../../docs/BENCHMARKS.md#glimmer-cuda) before comparing throughput.
