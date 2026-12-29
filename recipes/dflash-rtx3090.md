# Native Zero-`cuBLAS` CUDA `DFlash` & `DFlash 2` Speculative Decoding on NVIDIA RTX 3090 (`sm_86`)

Unified native zero-`cuBLAS` CUDA (`sm_86` RTX 3090 + `sm_120a`) block-diffusion speculative decoding engine (`crates/cuda/cu/dflash_ops.cu`, `crates/cuda/src/dflash.rs`) supporting **both** `DFlash` (v1, non-causal block diffusion with top-2 confidence gating) and **`DFlash 2`** (causal/non-causal SWA + 2-tap grouped dynamic causal convolution + single-CTA 256-rank bilinear Markov path selector over zero-VRAM pinned host codebooks) across three production architectures on a **single `1×` RTX 3090 (24 GiB)**:

- **`Qwen4-35B-A3B` (`UD-IQ4_XS`) + `DFlash 2` (`Q8_0` / `Q4_K_M`, `B = 8`)** -> up to **`509.4 tok/s`** (`2.99×` over `170.1 tok/s` plain, `19.40 GiB` VRAM)
- **`Qwen3.5-27B` (`IQ4_XS` Dense/GDN Hybrid) + `DFlash` (`Q4_K_M`, `B = 16`)** -> up to **`168.1 tok/s`** (`2.67×` over `62.9 tok/s` plain, `17.74 GiB` VRAM)
- **`NVIDIA-Nemotron-3.5-Transcribe-30B-A4B` (`IQ4_NL` + `F16` PEE) + `DFlash 2` (`BF16`, `B = 16`)** -> up to **`77.7×` RTFx** (`330.4 ms` for `25.68 s` EN audio, `8.83–9.67 tok/rnd`, `20.97 GiB` VRAM)

---

## Architecture & `sm_86` Optimizations

- **Unified Zero-`cuBLAS` Drafter (`crates/cuda/cu/dflash_ops.cu` — 14 kernels, ALL `STACK:0 LOCAL:0`, `0` `racecheck` hazards):**
  - `df_pack_tap_bf16`, `df_init_block_f32`, `df_rows_to_bf16_q8`, `df_conv_op_q8` (2-tap grouped dynamic causal conv for DFlash 2), `df_kv_commit_f16` (with ring-wrap overwrite guard), `df_attn_qk_prep_f16`, `df_attn_attend_d128_q8` (causal & non-causal context+block attention), `df_swiglu_q8`, `df_top2_softmax_{stage1,stage2}` (DFlash v1), `df_topk_{stage1,stage2}` + `df_selector_walk` (DFlash 2 single-CTA 256-rank bilinear Markov path walk reading BF16 codebooks directly from pinned host-mapped RAM at `0 MiB` VRAM), and `df_gather_shortlist_rows` (dynamic 57,344-row GPU shortlist LM head for large-vocab models, cutting draft LM-head traffic by `4.3×`).
- **Coalesced `M = 5..=16` Verify GEMV & Swap-AB `IMMA32` Tensor-Core GEMM (`qsc_gemv.cu`, `qsc_gemm_imma.cu`, `qsc_cuda.rs`):**
  - Zero-SMEM `L2::256B` streaming `qsc_gemv_{iq4xs,q4k,q5k,q6k,q8,iq4nl,q5_0}_m{8,16}_coal` (`STACK:0 LOCAL:0`) + `qsc_gemv_bf16_m16_coal` (eliminating 87.5% M-padding waste of `128×128` HMMA on BF16 DFlash 2 `B = 16` -> `-30%` draft latency).
  - Hybrid Swap-AB `IMMA.16832.S32.S8` `qsc_gemm_imma32_{iq4xs,q4k,q5k,q8,iq4nl,q5_0}_m16_tc` (`9 <= M <= 16`, `rows >= 1024`, `STACK:0 LOCAL:0`).
- **Read-Only Recurrent Replay & Full CUDA Graph Verify (`qwen4_ops.cu`, `qwen4.rs`, `qwen35.rs`, `nemotron_transcribe.rs`):**
  - `frame[3] & 2` (`ro_scratch`) mode in GDN & PLE kernels writes speculative end states to `(live_slot + 1) % n_slots` without mutating `live_slot`: full accept flips `live_slot` in `O(1)` (`0 µs`), partial accept replays ONLY the `n_keep` accepted tokens from compact saved inputs (`~0.25 ms`, zero GEMMs!).
  - Full per-`M` CUDA Graph capture (`verify_graphs: HashMap<usize, GraphExec>`) eliminates `500–770` host kernel launches per verify round across `Qwen4Cuda`, `Qwen35Cuda`, and `Nemotron35TranscribeCuda`.
  - Exact 32-element `Q8_1` MoE parity in `Nemotron35TranscribeCuda` (`nh_moe_up_relu2_*_m1` + `qsc_moe_w2_*_{m1_8l,o1_8l_lpt}`).

---

## Measured Benchmarks on `1×` NVIDIA RTX 3090 (`sm_86`, 24 GiB GDDR6X, `TP=1`)

Measured live on GPU 2 (`NVIDIA GeForce RTX 3090`, CUDA `13.5`, driver `620.70.10`):

### 1. `Qwen4-35B-A3B` (`UD-IQ4_XS`) + `DFlash 2` (`Q8_0` / `Q4_K_M`, `B = 8`)

| Workload (`gen = 128`, `1×` RTX 3090) | Plain (`M=1`) | **DFlash 2 `Q8_0` (`B=8`, Graphed)** | Speedup | Accept / Tok per Round | Draft / Verify | VRAM |
|---|---:|---:|---:|---|---:|---:|
| **Parity Fixture (`Paris`, 24 tok)** | `24/24` vs `llama.cpp` | **`24/24` vs plain** | — | `37.0%` | — | `19.36 GiB` |
| **Math Derivation** (`sum of squares`) | `168.80 t/s` | **`322.04 t/s`** | **1.91×** | `51.3%` (`4.57 tok/rnd`) | `42.2 ms / 351.3 ms` | `19.40 GiB` |
| **Python Code** (`quicksort`) | `168.80 t/s` | **`453.21 t/s`** | **2.68×** | `78.3%` (`6.40 tok/rnd`) | `29.5 ms / 249.9 ms` | `19.40 GiB` |
| **Structured JSON** (`10 planets`, `128/128` exact) | `170.08 t/s` | **`509.36 t/s`** | **2.99×** | **`89.4%` (`7.11 tok/rnd` / 8)** | **`26.4 ms / 222.2 ms`** | **`19.40 GiB`** |
| **Live HTTP `/v1/chat/completions`** (`128 tok` JSON) | `~518 ms` (MTP) | **`301 ms` E2E (`425 t/s` HTTP!)** | **1.72× vs MTP** | `qwen4exp dflash2 bs=8` | includes prefill+HTTP | `19.40 GiB` |

*(With `dflash-Qwen4-35B-A3B-Q4_K_M.gguf` (`19.25 GiB` VRAM): `247.6 t/s` math, `386.8 t/s` python, `454.2 t/s` JSON (`128/128` exact) ungraphed.)*

### 2. `Qwen3.5-27B` (`IQ4_XS` Dense/GDN Hybrid) + `DFlash` (`Q4_K_M`, `B = 16`, auto `p_min = 0.25`)

| Workload (`1×` RTX 3090) | Plain (`M=1`) | **DFlash `Q4_K_M` (`B=16`, Graphed)** | Speedup | Accept / Tok per Round | Exact Parity | VRAM |
|---|---:|---:|---:|---|---|---:|
| **Math** | `55.58 t/s` | **`117.97 t/s`** | **2.12×** | `67.1%` (`5.82 tok/rnd`) | **64/64 exact** | `17.74 GiB` |
| **Python Code** | `53.62 t/s` | **`84.03 t/s`** | **1.57×** | `48.4%` (`3.56 tok/rnd`) | 36/64 (near-tie) | `17.74 GiB` |
| **Structured JSON** | `62.87 t/s` | **`168.08 t/s`** | **2.67×** | **`68.7%` (`10.50 tok/rnd` / 16)** | **64/64 exact** | **`17.74 GiB`** |
| **Live HTTP `/v1/chat/completions`** (`128 tok` JSON) | `~2,100 ms` | **`813 ms` E2E (`157 t/s` HTTP!)** | **2.58×** | `qwen35 dflash bs=16` | includes prefill+HTTP | `17.74 GiB` |

**`2×` RTX 3090 (`--tp 2 --devices 0,1`, `HostMappedPush`, `Qwen3.5-27B-DFlash.Q8_0.gguf`, `B = 16`, `256` tok, `--ctx 4096`):**

| Workload (`256` tok, `2×` RTX 3090) | Plain (`TP=2`) | Linear DFlash (`TREE=0`) | **4-Branch Tree + Split-K + 16-CTA GDN** | Speedup vs Plain | Exact Parity | Max Rank VRAM |
|---|---:|---:|---:|---:|---|---:|
| **Math** | `83.8 t/s` | `184.4 t/s` (`8.00 tok/rnd`) | **`197.5 t/s`** (`8.00 tok/rnd`) | **2.36×** | **256/256 exact** | `11.85 GiB` |
| **Code** | `83.7 t/s` | `160.6 t/s` (`6.10 tok/rnd`) | **`200.2 t/s`** (`7.31 tok/rnd`) | **2.39×** | near-tie | `11.85 GiB` |
| **JSON** | `83.7 t/s` | `267.8 t/s` (`11.13 tok/rnd`) | **`302.5 t/s`** (`12.19 tok/rnd`) | **3.62×** | **256/256 exact** | **`11.85 GiB`** |

*(At `1×` RTX 3090 `TP=1` with `LUNATIC_Q35_TREE=4` + Split-K + 16-CTA GDN: Math `137.7 → 159.3 t/s` (`256/256`), Code `133.5 → 150.6 t/s`, JSON `168.8 → 225.6 t/s` (`256/256`, `3.12×` vs plain), `20.44 GiB` VRAM. Set `LUNATIC_Q35_TREE=0` to force linear chains, `LUNATIC_NO_Q35_VERIFY_SK=1` to disable verify Split-K; `LUNATIC_Q35_TREE_PMIN` / `LUNATIC_Q35_TREE_{BETA0,BETA_DEEP,GAMMA}` tune pruning and calibration.)*

### 3. `NVIDIA-Nemotron-3.5-Transcribe-30B-A4B` (`IQ4_NL` + `F16` PEE) + `DFlash 2` (`BF16`, `B = 16`)

| FLEURS Clip (`1×` RTX 3090, `--warmup 1 --runs 3`) | Plain (`M=1` Graphed) | **DFlash 2 `BF16` (`B=16`, Graphed)** | E2E Speedup | Accept / Tok per Round | Draft / Verify | VRAM |
|---|---:|---:|---:|---|---:|---:|
| **`10.02 s` EN** (`en_us-1671`, 28 tok) | `238.27 ms` (`42.1×`) | **`172.84 ms` (`58.0×`)** *(B=8: **`164.28 ms / 61.0×`**!)* | **1.38×–1.44×** | **`57.8%` (`9.67 tok/rnd`)** *(B=8: `89.3%`, `7.25 tok/rnd`)* | `19.2 ms / 57.3 ms` | **`20.97 GiB`** (`exact=true`) |
| **`25.68 s` EN** (`en_us-1852`, 52–53 tok) | `449.69 ms` (`57.1×`) | **`330.40 ms` (`77.7×`)** *(~`333 tok/s` pure decode!)* | **1.36×** | **`52.2%` (`8.83 tok/rnd`)** | `41.8 ms / 114.8 ms` | **`20.97 GiB`** |
| **`10.02 s` AR** (`ar_eg-1672`, 30–31 tok) | `253.77 ms` (`39.5×`) | **`223.76 ms` (`44.8×`)** | **1.13×** | `34.7%` (`6.20 tok/rnd`) | `32.9 ms / 93.8 ms` | **`20.97 GiB`** |

---

## Quick Start

```bash
# Build native dual-arch (sm_86 + sm_120a) zero-cuBLAS CUDA binaries
cargo build --release --no-default-features --features cuda \
  --bin lunatic-local --bin perf_qwen4 --bin perf_qwen35 --bin perf_nemotron_transcribe

# 1. Serve Qwen4-35B-A3B + DFlash 2 (or drop dflash-*.gguf in the same dir for auto-discovery!)
./target/release/lunatic-local serve models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --draft /path/to/dflash-Qwen4-35B-A3B-Q8_0.gguf --devices 0 --ctx 4096 --port 8080

# 2. Serve Qwen3.5-27B + DFlash
./target/release/lunatic-local serve models/Qwen3.5-27B-IQ4_XS/Qwen3.5-27B-IQ4_XS.gguf \
  --draft /path/to/Qwen3.5-27B-DFlash-Q4_K_M.gguf --devices 0 --ctx 4096 --port 8080

# 3. Benchmark Nemotron-3.5-Transcribe-30B-A4B + DFlash 2 (auto-discovers DFlash2*.gguf if placed alongside LLM GGUF)
./target/release/perf_nemotron_transcribe \
  --model /path/to/nemotron-3.5-transcribe-30b-a4b \
  --dflash /path/to/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-DFlash2-BF16.gguf \
  --wav audio.wav --lang en --device 0 --runs 3 --warmup 1 --parity
```

## Runtime Tuning Knobs

| Env Variable | Default | Effect |
|---|---|---|
| `LUNATIC_DFLASH_BLOCK` | draft `block_size` (`8` or `16`) | Override max speculative verify block size (`2..=block_size`). |
| `LUNATIC_DFLASH_PMIN` | `0.25` (`bs > 8`), `0.0` (`bs <= 8`) | Confidence cutoff for DFlash v1 adaptive block truncation on `Qwen35Cuda`. |
| `LUNATIC_DFLASH_VOCAB` | `57344` (`vocab > 160K`), `0` (full) | Dynamic GPU shortlist LM head capacity (`0` forces full vocab). |
| `LUNATIC_NO_DFLASH` | unset | Set to `1` to disable automatic DFlash 2 discovery on `Nemotron35TranscribeCuda`. |
| `LUNATIC_COAL_M16` / `LUNATIC_COAL_TC_M16` | `1` | Toggle coalesced `M = 5..=16` verify GEMV / Swap-AB `IMMA32` `M = 9..=16` verify GEMM. |
