# Recipe: Meta Muse Glimmer 1.5 30B (`NVFP4` + `DFlash-2`) on `1× NVIDIA RTX 5090` (`32 GB`)

Run Meta Muse Glimmer 1.5 30B (`muse-glimmer`, 52 layers: 39 SWA-2048 + 13 Global NoPE + Gated 16:1 GQA) with its non-causal block-16 `DFlash-2` drafter in native Blackwell `NVFP4` on a single **NVIDIA RTX 5090 (`sm_120a`, 32 GB GDDR7, 170 SMs)** — **`12.0–12.8k tok/s`** prefill (`2K–8K`), **`10.3k tok/s`** `32K` prefill, **`6.6k tok/s`** `128K` prefill, **`45–454 tok/s`** end-to-end HTTP (`code`/`prose`/`copy`), **`337–373 tok/s`** standard DFlash-2 decode, **`42.5 ms`** warm `32K` multi-turn TTFT, and full **`1,048,576` (`1M`)** context allocation (`27.94 GiB` VRAM with automatic `Q8_0` Global KV).

Verified on a `550 W`-capped Vast.ai RTX 5090 (`32,607 MiB`, driver `595.112.07`) against `unsloth/Muse-Glimmer-1.5-30B-GGUF` (`Muse-Glimmer-1.5-30B-NVFP4.gguf` + `dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf`). Full tables, A/Bs and artifacts: [`../../docs/superpowers/specs/2026-12-20-glimmer-rtx5090-benchmarks.md`](../../docs/superpowers/specs/2026-12-20-glimmer-rtx5090-benchmarks.md).

## 1. Build (CUDA 13.1, portable Linux)

```bash
CUDA_ARCHS=sm_120a,sm_86 cargo build --release --locked --no-default-features --features cuda \
  -p lunatic-local --bin lunatic-local --bin perf_glimmer
```

## 2. Download Checkpoints (~18.2 GB)

```bash
mkdir -p models/glimmer-nvfp4/dflash
curl -sSL -o models/glimmer-nvfp4/Muse-Glimmer-1.5-30B-NVFP4.gguf \
  https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/resolve/main/Muse-Glimmer-1.5-30B-NVFP4.gguf
curl -sSL -o models/glimmer-nvfp4/dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf \
  https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/resolve/main/dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf
```

The first run builds sibling `.qsc` caches (`~40 s` each; subsequent startups ~20 s).

## 3. Serve (`128K` or full `1M` Context)

`lunatic-local` auto-selects `chunk = 4096`, `4` SWA `PrefixSlot`s and **uncompressed FP16 Global KV** on 32 GB cards up to ~512K context (`23.25 GiB` VRAM @ `128K`), falling back to `Q8_0` Global KV only when FP16 does not fit (`27.94 GiB` VRAM @ full `1M` context):

```bash
# 128K context (auto FP16 SWA+Global KV, auto-discovered DFlash-2)
./target/release/lunatic-local serve models/glimmer-nvfp4/Muse-Glimmer-1.5-30B-NVFP4.gguf \
  --host 127.0.0.1 --port 8080 --ctx 131072

# Full 1M (1,048,576) context (auto Q8_0 Global KV -> 27.94 GiB VRAM)
./target/release/lunatic-local serve models/glimmer-nvfp4/Muse-Glimmer-1.5-30B-NVFP4.gguf \
  --host 127.0.0.1 --port 8080 --ctx 1048576
```

- Direct answers (`reasoning_effort: "none"`), recipient reasoning (`low`/`medium`/`high`) and `"prediction"` `BurstEdit` work as on RTX PRO 6000. Force `Q8_0` with `--kv-q8` / `LUNATIC_GLIMMER_KV_Q8=1`.

## 4. Direct Benchmarks & Verification (`perf_glimmer`)

```bash
./target/release/perf_glimmer --model models/glimmer-nvfp4/Muse-Glimmer-1.5-30B-NVFP4.gguf \
  --dflash models/glimmer-nvfp4/dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf --gpu-parity

./target/release/perf_glimmer --model models/glimmer-nvfp4/Muse-Glimmer-1.5-30B-NVFP4.gguf \
  --dflash models/glimmer-nvfp4/dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf \
  --n-draft 15 --ctx 135168 --n-gen 128 --context-sweep 128,512,2048,8192,32768,131072
```

Verified on the rented RTX 5090: `--gpu-parity` `max_abs = 0.00000` prefill vs decode and `16/16` verify argmax matches; `glimmer_cuda_parity` `5/5`; `scripts/glimmer_quality.py` `24/24` identical greedy replies vs `--no-draft`.
