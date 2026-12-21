# Tencent Hy-MT3-1.8B on AMD RDNA 3.5 (`gfx1150` Strix Point & `gfx1151` Strix Halo)

Native AMD RDNA 3 / 3.5 / 4 Vulkan (`RADV`, Wave32 `16×16×16` INT8/FP16 WMMA + `Q6KP` bit-plane
screened LM head + opt-in `LUNATIC_HY_BATCH=16` concurrent multi-row batching) support for
**Tencent Hy-MT3-1.8B** ([`tencent/Hy-MT3-1.8B-GGUF`](https://huggingface.co/tencent/Hy-MT3-1.8B-GGUF),
`hunyuan-dense` architecture, official `Q4_K_M` and `Q8_0` checkpoints) in `lunatic-local` — running
unmodified GGUF weights with automatic `.qsc` sidecar relayout and zero ROCm/HIP dependencies.

---

## 1. Live Measured Results on AMD RDNA 3.5 (`Ryzen AI 9 HX 370 w/ Radeon 890M`, `gfx1150`)

Host: **AMD Ryzen AI 9 HX 370 w/ Radeon 890M** (`gfx1150`, RDNA 3.5, 16 CUs, DDR5-5600 UMA,
`79.10 GB/s` measured GPU streaming read ceiling via `vk::probe_bw`, Mesa `RADV STRIX1` Vulkan
`1.4.363`), official `Hy-MT3-1.8B-Q4_K_M.gguf` (`1.343 GB` weights, `1.98 GiB` total footprint at
`--ctx 4096` with FP16 KV):

| Workload | Live Measured (`gfx1150`, 16 CU) | Notes |
|---|---:|---|
| **Cold Prefill @ 98 tok (`rdna_bench`)** | **`1,119 tok/s`** (`87.6 ms` TTFT) | 2-run mean (`87.5 ms` / `1,121 tok/s` best) |
| **Cold Prefill @ 482 tok (`rdna_bench`)** | **`1,808 tok/s`** (`266.6 ms` TTFT) | 2-run mean (`265.6 ms` / `1,815 tok/s` best); RDNA3 `16×16×16` `s8×s8→s32` INT8 WMMA + `flint_attn_wmma` Causal FA2 |
| **Cold Prefill @ 2,018 tok (`rdna_bench`)** | **`1,689 tok/s`** (`1,194.7 ms` TTFT) | 2-run mean (`1,182.5 ms` / `1,707 tok/s` best) |
| **Warm `c=1` Decode @ 80 prompt tok** | **`54.38 tok/s`** (`18.39 ms/tok`) | **`73.4 GB/s` = `92.8%`** of `79.10 GB/s` ceiling (`bench_hy_mt3.py`, 5-run median, `172c7708d71fb592`) |
| **Warm `c=1` Decode @ 465 prompt tok** | **`53.61 tok/s`** (`18.65 ms/tok`) | **`73.7 GB/s` = `93.2%`** of `79.10 GB/s` ceiling (`87eb6b5dc102d58e`) |
| **Warm `c=1` Decode @ 1,785 prompt tok** | **`49.88 tok/s`** (`20.05 ms/tok`) | **`72.9 GB/s` = `92.1%`** of `79.10 GB/s` ceiling (`87eb6b5dc102d58e`) |
| **Warm `c=1` Decode @ 3,545 prompt tok** | **`46.64 tok/s`** (`21.44 ms/tok`) | **`73.5 GB/s` = `93.0%`** of `79.10 GB/s` ceiling (`32bc2ed4399812c7`) |
| **Concurrent `c=16` (`LUNATIC_HY_BATCH=16`, 8 langs)** | **`286.08 aggregate tok/s`** | 3-run median incl. HTTP, queueing & packed INT8-WMMA prefill *(Apple M4 `96.4 GB/s` ref: `241.11 tok/s`)* |
| **Concurrent `c=16` (`LUNATIC_HY_BATCH=16`, `--same-target`)** | **`300.50 aggregate tok/s`** | Shared French instruction prefilled once at `[0..shared)` *(Apple M4 `96.4 GB/s` ref: `278.31 tok/s`)* |
| **`/v1/decisions` (3 questions, 297 input tok)** | **`200.0 ms`** cold · **`105.4 ms`** warm | Segmented `eval_logits_batch` (`BAT = 100.0`, `0.000000` order-invariance delta) |

> **Strix Halo (`gfx1151`, Radeon 8060S, 40 CUs, `~230 GB/s` streaming read) scaling note:**
> Radeon 8060S has `2.9×` higher sustained read bandwidth and `2.5×` more CUs than Radeon 890M,
> projecting to **`~140–155 tok/s`** single-stream warm decode, **`~4,500+ tok/s`** `pp512` prefill,
> and **`~750–850+ aggregate tok/s`** at `LUNATIC_HY_BATCH=16`.

---

## 2. Quick Start

### Build & Download

```bash
cargo build --release --locked --bin lunatic-local

mkdir -p models/hy-mt3-1.8b
curl -fL "https://huggingface.co/tencent/Hy-MT3-1.8B-GGUF/resolve/main/Hy-MT3-1.8B-Q4_K_M.gguf" \
  -o models/hy-mt3-1.8b/Hy-MT3-1.8B-Q4_K_M.gguf

./target/release/lunatic-local probe
./target/release/lunatic-local info models/hy-mt3-1.8b/Hy-MT3-1.8B-Q4_K_M.gguf --ctx 4096
```

### Interactive / Single-Stream Translation (Shared-KV Prefix Reuse)

Keep your translation instruction and glossary at the beginning of the prompt and put the changing
source segment last. `HunyuanGpu` retains the active KV rows across consecutive requests and reports
hits in `usage.prompt_tokens_details.cached_tokens`.

```bash
./target/release/lunatic-local serve models/hy-mt3-1.8b/Hy-MT3-1.8B-Q4_K_M.gguf \
  --host 127.0.0.1 --port 8080 --ctx 4096
```

```bash
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "default",
    "temperature": 0.0,
    "max_tokens": 128,
    "messages": [
      {
        "role": "user",
        "content": "Translate the following text into French. Note that you should only output the translated result without any additional explanation:\n\nThe mountains of northern Italy are a popular destination for hikers and climbers."
      }
    ]
  }'
```

### High-Throughput Concurrent Batching (`LUNATIC_HY_BATCH=16`)

For batch document/subtitle translation, set `LUNATIC_HY_BATCH=16` before starting `serve` and send
concurrent greedy (`"temperature": 0`) requests with realistic `"max_tokens"`. The sum of prompt and
reserved output tokens across a batch is budgeted within `--ctx` (use `--ctx 4096` or `--ctx 8192`
for 16 concurrent segments).

```bash
LUNATIC_HY_BATCH=16 ./target/release/lunatic-local serve \
  models/hy-mt3-1.8b/Hy-MT3-1.8B-Q4_K_M.gguf \
  --host 127.0.0.1 --port 8080 --ctx 4096
```

---

## 3. Engine Architecture (`HunyuanGpu`, `crates/model/src/hunyuan_gpu.rs`)

Hy-MT3-1.8B (`general.architecture = "hunyuan-dense"`) consists of 32 identical pure-attention
blocks (`n_embd = 2048`, `n_ff = 6144`, `n_head = 16`, `n_kv = 4`, `head_dim = 128`, packed Q without
a sigmoid gate half, per-head Q/K RMSNorm, NeoX RoPE `freq_base = 11,158,840`, `ffn_norm`, and a
tied `120,818 × 2048` `Q6_K` / `Q8_0` `token_embd.weight` LM head):

1. **Pre-recorded static `M = 1` decode (`RecordedCmd`)**:
   - Eliminates all per-token `VkCommandBuffer` recording, descriptor-set rebinding, and `logits`
     (`483 KB`) host readbacks on greedy requests.
   - Fuses residual addition, RMSNorm, and `Q8_0` activation quantization across layer boundaries
     (`FL_OP_RES_ADD_RMSNORM_Q`, including fusing layer 31's residual add with `output_norm`).
   - Fuses per-head Q/K RMSNorm, NeoX RoPE, and packed-FP16 unified KV writes (`FL_OP_QK_NORM_ROPE_KV`,
     2 heads per 256-thread workgroup = `10` WGs/layer).
   - **`hunyuan_attn.comp` (`OP 0` + `OP 1`)**: split-K (`HY_SPLIT_K = 8`) GQA-4 decode attention
     reading each FP16 K/V row **once per KV head** for all four query heads (`LOG2E`-prescaled `exp2`),
     with Wave32 `Q8_0` activation quantization fused directly into the `OP 1` merge epilogue.
   - **`Q6KP` planar screened LM head (`q6kp_screen.comp`)**: repacks the `203 MB` `Q6_K`
     `token_embd.weight` at load time (`0` extra VRAM), screening `hi4` (`139 MB`) and rescoring only
     exact interval survivors from `lo2` for **100% bit-exact greedy argmax** (`LUNATIC_NO_Q6KP=1`
     disables screening).
2. **RDNA3 INT8 WMMA Batched Prefill (`HY_PF_CHUNK = 512`) & Segmented `eval_logits_batch`**:
   - Uses `16×16×16` `s8×s8→s32` cooperative matrices (`gemm_q8_wmma` for `Q8_0` attention projections,
     `gemm_kq_wmma` for `Q4_K`/`Q6_K` FFN projections) paired with `flint_attn_wmma` `OP 2` Causal
     FlashAttention-2 (`LUNATIC_HY_FP16_MM=1` selects the universal 23-format `qwen4_mm` FP16 WMMA/XMX
     fallback).
   - Multi-question `/v1/decisions` and `/v1/systemone` evaluate all suffixes in a single read-only
     segmented pass with locked `64×64` / `128×128` tiles (`0.000000` order-invariance delta).
3. **`LUNATIC_HY_BATCH=2..16` Multi-Row Translation (`translate_batch`)**:
   - Shares common instruction/glossary prefixes (`>= 16` tokens across `>= 3` requests) at physical
     KV `[0..shared)`, packs distinct suffixes into `<= 512`-token INT8 WMMA groups (`hunyuan_attn.comp`
     `OP 2` + `OP 3`), and runs lockstep `B = 1..16` decode through a single zero-SLM `M = B`
     `gemv_{q8,kq}` weight sweep + `M = 4` `Q6KP` head.

---

## 4. Reproducing Benchmarks & Parity Tests

```bash
# 1. Full GPU parity & batch-invariance regression test (WMMA vs serial M=1, prefix reuse,
#    all 5 eval_logits_batch invariants, 9-row translate_batch relocation/retirement/reordering):
HY_MT3_GGUF=models/hy-mt3-1.8b/Hy-MT3-1.8B-Q4_K_M.gguf \
  cargo test --release --locked --features vulkan -p serve --lib hunyuan_vulkan_translation -- --ignored --nocapture

# 2. Per-depth TTFT/prefill + decode benchmark:
python3 scripts/rdna_bench.py models/hy-mt3-1.8b/Hy-MT3-1.8B-Q4_K_M.gguf \
  --depths 128,512,2048 --tokens 48 --runs 2 --task count

# 3. Single-stream warm decode & effective DRAM bandwidth (against 79.10 GB/s Radeon 890M stream ceiling):
./target/release/lunatic-local serve models/hy-mt3-1.8b/Hy-MT3-1.8B-Q4_K_M.gguf --ctx 4096 --port 8080
python3 scripts/bench_hy_mt3.py --port 8080 --quant Q4_K_M --stream-gbs 79.1 --runs 5 --long

# 4. 16-stream concurrent translation throughput (8 languages & shared French instruction):
LUNATIC_HY_BATCH=16 ./target/release/lunatic-local serve models/hy-mt3-1.8b/Hy-MT3-1.8B-Q4_K_M.gguf --ctx 4096 --port 8080
python3 scripts/bench_hy_mt3.py --port 8080 --concurrency 16 --runs 3
python3 scripts/bench_hy_mt3.py --port 8080 --concurrency 16 --same-target --runs 3
```
