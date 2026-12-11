# RecursiveSI Flint v1.1 on AMD RDNA 3.5 (`gfx1150` Strix Point & `gfx1151` Strix Halo)

Native AMD RDNA 3.5 (`16×16×16` Wave32 FP16 WMMA + bandwidth-saturated Wave32 `dp4a`) Vulkan support
for **RecursiveSI Flint v1.1** (`ggml-org/Flint-v1.1-GGUF/Flint-v1.1-NVFP4.gguf`, 39.8B total / ~2.5B active MoE)
in `lunatic-local` — running unmodified GGUF weights with automatic `.qsc` sidecar relayout and zero
ROCm/HIP runtime dependencies.

## Live Verified Results on AMD RDNA 3.5 (`Ryzen AI 9 HX 370 / Radeon 890M`, `gfx1150`, 16 CUs, ~75 GB/s UMA)

Measured live with `ggml-org/Flint-v1.1-GGUF/Flint-v1.1-NVFP4.gguf` (`kv=q8_0`, 49 layers: 35 SWA-513 RoPE + 14 Global NoPE + learned `attn_sinks`):

| Workload | Live Measured (`gfx1150`, 16 CU) | Projected Strix Halo (`gfx1151`, 40 CU, 256 GB/s) | Notes |
|---|---:|---:|---|
| **Prefill `pp512` (RDNA 3.5 `16×16×16` WMMA)** | **`985.2 tok/s`** (`519.7 ms`) | **`~2,500–3,000 tok/s`** | `128×256` (`wg=512`) dense + grouped-MoE WMMA + `flint_attn_wmma` FA2 |
| **Prefill `pp1024` (RDNA 3.5 `16×16×16` WMMA)** | **`1,014.2 tok/s`** (`1,009.7 ms`) | **`~2,800–3,800+ tok/s`** (`pp2048`: `~4,000–4,500+`) | **+43% faster** than ArifiLabs `llama.cpp` v1.2.2 on Radeon 890M (`708.8 tok/s`) |
| **Plain `c=1` Decode (`pos=512`, `Q8_0` KV)** | **`38.76 tok/s`** (`25.80 ms/tok`) | **`~116–130 tok/s`** | Auto-Wave32 `gemv_nvfp4_id` (branchless `ue4m3_half`, `TWO_ROWS=1` LM head), `one_row` F16 router (`1.07 ms`) |
| **Multi-Slot `c=16` Batched Decode (`LUNATIC_SLOTS=16`)** | **`86.95 tok/s`** (`184.0 ms/step`) | **`~260–295+ tok/s`** | 100% `slot_parity=true` across all 16 slots in 1 recorded Vulkan command buffer |
| **4K & 8K Needle-in-a-Haystack** | **PASS (`"AMBER-QUARTZ-94812"`)** — `550.1 t/s` pf, **`36.92 t/s` dec @ 4K** | **PASS** | `LOG2E`/`exp2` + conditional `O`-rescale skip + interior-tile mask elision (**+26.9% 4K decode**) |
| **`/v1/decisions` & `/v1/systemone` (3 Qs, shared weights)** | **`1.33 s` / `1.32 s`** (`61–64%` KV prefix hit) | **`~0.5 s`** | Zero extra VRAM; interleaves cleanly with `/v1/chat/completions` |
| **Kernel Parity Suite (`flint_ops`, `qwen4_mm`, `qwen4_ops`, `vit_ops`)** | **100% PASS** | **PASS** | `flint_attn_wmma` `max_abs=0.00005`, `qwen4_mm` all 7 formats `<=0.00010` (`6.46 TFLOP/s` Q5_K), `vit_fa_xmx` `0.000000` |

## Quick Start

### 1. Build (Vulkan)

```bash
cargo build --release --bin lunatic-local --bin perf_flint
```

### 2. Serve OpenAI / Anthropic HTTP API

```bash
./target/release/lunatic-local serve ./Flint-v1.1-NVFP4.gguf --ctx 32768 --port 8080
```

On 40-CU Strix Halo (`gfx1151`), increase the prefill chunk size to `1024` or `2048` for peak WMMA throughput:

```bash
FLINT_PF_CHUNK=1024 ./target/release/lunatic-local serve ./Flint-v1.1-NVFP4.gguf --ctx 32768 --port 8080
```

### 3. Benchmark & Verify

```bash
# Decode + prefill per-category profile
FLINT_PF_CHUNK=1024 ./target/release/perf_flint --model ./Flint-v1.1-NVFP4.gguf --ctx 4096 --profile --prompt-len 1024 --iters 32

# Multi-slot batched decode (c=16) with slot-parity check
./target/release/perf_flint --model ./Flint-v1.1-NVFP4.gguf --ctx 4096 --batch 16 --iters 48

# Long-context NIAH
./target/release/perf_flint --model ./Flint-v1.1-NVFP4.gguf --ctx 16384 --niah --prompt-len 8192 --iters 24
```

## RDNA 3.5 Architecture Highlights

- **`crates/vk/shaders/flint_attn_wmma.comp`:** Native Wave32 Split-K GQA-8 decode attention (`OP 0` supporting both `B = 1` and multi-slot `grid.z = B`), zero-barrier Wave32 `Q8_0` (`OP 1`) / packed `F16` (`OP 3`) Split-K reduction with learned `attn_sinks`, and `16×16×16` FP16 WMMA Causal FA2 prefill (`OP 2`, `BQ = 64`, `BK = 32`, in-register RDNA 3.5 row-layout `o_mat` rescaling).
- **`crates/vk/shaders/qwen4_mm.comp` & `qwen4_moe_mm.comp` (`-DRDNA3_WMMA=1`):** Compiled into `qwen4_mm_wmma.spv` and `qwen4_moe_mm_wmma.spv` with Wave32 shuffle leaders, branchless `ue4m3_half`, zero-SLM `subgroupShuffleXor(v0, 16u)` F16/BF16 epilogues, and `128×256` (`wg = 512`) prefill / `64×16` (`wg = 128`) batched-decode tiles.
- **Auto-Wave32 Enforcement:** Automatically requests `required_subgroup_size = 32` on AMD RADV for `pipe_flint_op`, `pipe_flint_attn`, `pipe_nvfp4_id_m_opt`, and `pipe_q4_op7` (no `LUNATIC_VK_SUBGROUP_SIZE=32` env var required).
