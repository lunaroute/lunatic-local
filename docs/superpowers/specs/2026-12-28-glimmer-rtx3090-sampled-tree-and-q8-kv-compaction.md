# Muse Glimmer 1.5 RTX 3090 (`sm_86`): Depth-Seeded `T > 0` DFlash-2 Tree-16, Edge Calibration & `Q8_0` Global KV Compaction

## Motivation
Commit `a192db0` (#245) ported vLLM PR #78331's depth-seeded `T > 0` DFlash-2 tree verification and `(beta0, beta_deep, gamma)` edge calibration to `GlimmerCuda` for GB10 (`sm_121a`), but left three RTX 3090 (`sm_86`) performance gaps:
1. **`GlimmerQ4kCuda` (`TP=1`) and `TpNGlimmer` (`TP=2|4`) bypassed DFlash-2 completely for `T > 0`** (including `serve`'s default `temperature = 1.0`), falling back to plain `M = 1` host-sampled decode (`~50.7 tok/s` TP=1, `~58.6 tok/s` TP=2).
2. **`df_selector_tree` (`crates/cuda/cu/dflash_ops.cu`) hardcoded `beta0 = beta_deep = 1.0` and `gamma = 1.0`** without runtime calibration overrides.
3. **`GlimmerCuda` (`crates/cuda/src/glimmer.rs`) gated Tree-16 off `sm_86` and `Q8_0` global KV** (`!sm.has_nvfp4_hw() || self.glob_kv_q8`), forcing linear-chain DFlash-2 on 24 GiB RTX 3090s for NVFP4, vision (`--mmproj`), and multi-slot (`--slots > 1`) serving.

## Design & Implementation
1. **GPU Depth-Seeded `T > 0` Tree-16 Verification on `GlimmerQ4kCuda` (`TP=1`) and `TpNGlimmer` (`TP=2|4`):**
   - `GlimmerScratch` adds `sample_temps`, `sample_seeds`, `sample_ids` (448 B).
   - `GlimmerRank::verify_rows_head` CUDA-graphs `GlimmerHead::AllLogits` separately from `AllArgmax` (`gkey = m | (capture_taps << 8) | (is_logits << 9)`), applies `logit_scale` + `final_logit_softcapping` in place via `gl_logit_softcap_argmax` (`apply_in_place = 2`), and runs `ink2_sample_rows_f32` directly in VRAM with depth-indexed seeds `inkling_sample_seed(base_seed, start_out_idx + depth[i])`.
   - `TpNGlimmer` scales/softcaps each rank's `[m, local_vocab]` shard in VRAM, DMAs worker shards into a shared pinned `HostMappedBuffer` (`12.9 MiB`) in parallel, gathers them into a `12.9 MiB` device buffer on rank 0 (`copy_dtod_async` for rank 0 + `copy_htod_raw_async` for workers), and runs `ink2_sample_rows_f32` on GPU 0 (~1.2 ms total vs ~20 ms CPU sampling).
   - `crates/cli/src/glimmer_bench_cuda.rs` adds `--sampled`, `--temp`, `--top-k`, `--top-p`, and `--seed` support to `perf_glimmer`'s Q4_K/TP runner.
2. **Backward-Compatible Edge Calibration in `df_selector_tree`:**
   - `crates/cuda/cu/dflash_ops.cu` unpacks FP16 `beta0` (`a2 >> 16`), FP16 `beta_deep` (`a3 >> 16`), and `log_gamma` (`f1`) when `(a1 & 0x8000_0000) != 0` — zero `AsrOpArgs` ABI change and exact support for explicit `0.0` beta.
   - `crates/cuda/src/dflash.rs` reads `LUNATIC_GLIMMER_TREE_{BETA0,BETA_DEEP,GAMMA,TEMP}` (defaulting to `beta0 = beta_deep = 1.0`, `gamma = 1.0`, `inv_temp = 0.55 / 0.575`).
3. **`GlimmerCuda` Tree-16 on `sm_86` + Race-Free `Q8_0` Global KV Compaction:**
   - `tree_decode_nodes()` and `select_batched_tree_v()` check `sm.has_imma_s8()` instead of `sm.has_nvfp4_hw()` and allow `self.glob_kv_q8`.
   - `gl_commit_path` (`dflash_ops.cu`) and `gl_commit_path_paged_batched` (`glimmer_ops.cu`) accept `f0 = 1.0` to compact `34`-u32/head (`17` naturally 8-byte aligned `uint2`s) `Q8_0` global KV rows race-free across `__syncthreads()`, including 256-token page-boundary crossings in paged multi-slot mode.

## Measured RTX 3090 (`sm_86`) Results (`ctx=4096`, `n_gen=256`)

### 1. `Muse-Glimmer-1.5-30B-INT4-Q4_K` + `dflash-INT4-Q4_K` (`T=0.7, top_k=40, top_p=0.9, seed=42`)

| Config / Prompt | Old `T > 0` (`--no-draft`) | Chain (`TREE=0`) | **New `Tree-16`** | Speedup vs Old | Tree vs Chain |
|---|---:|---:|---:|---:|---:|
| TP=1 Prose | `50.73 tok/s` | `86.12 tok/s` (`2.00`) | **`143.99 tok/s`** (`3.36 tok/step`) | **2.84×** | **+67.2%** |
| TP=1 Code | `50.71 tok/s` | `137.76 tok/s` (`3.20`) | **`173.86 tok/s`** (`4.06`; `192.11` @ `b=0.5`) | **3.43×** | **+26.2%** |
| TP=1 JSON | `50.69 tok/s` | `233.98 tok/s` (`5.45`) | **`260.37 tok/s`** (`6.10`) | **5.14×** | **+11.3%** |
| TP=1 Math | `50.53 tok/s` | `284.70 tok/s` (`6.92`) | **`365.75 tok/s`** (`8.53`) | **7.24×** | **+28.5%** |
| TP=2 Prose | `58.78 tok/s` | `230.63 tok/s` (`4.65`) | **`267.40 tok/s`** (`5.45`) | **4.55×** | **+15.9%** |
| TP=2 Code | `58.72 tok/s` | `155.57 tok/s` (`3.12`) | **`200.19 tok/s`** (`4.06`) | **3.41×** | **+28.7%** |
| TP=2 JSON | `58.43 tok/s` | `249.17 tok/s` (`5.02`) | **`284.68 tok/s`** (`5.82`) | **4.87×** | **+14.3%** |
| TP=2 Math | `58.51 tok/s` | `339.70 tok/s` (`6.92`) | **`419.21 tok/s`** (`8.53`) | **7.16×** | **+23.4%** |
| TP=4 Prose/Code/JSON/Math | — | — | **`144.9 / 163.4 / 271.8 / 371.1 tok/s`** | — | — |

### 2. Edge Calibration A/B (`Q4_K` TP=1): `b=1.0, inv_temp=0.55` vs `b=0.5, tau=1.5` (`inv_temp=0.667`)
- **Greedy `T=0`:** Prose `162.2` vs `124.0` (`+30.9%`), Code `190.2` vs `203.9` (`-6.7%`), JSON `256.3` vs `250.2` (`+2.4%`), Math `380.0` vs `367.3` (`+3.4%`).
- **Sampled `T=0.7`:** Prose `144.0` vs `106.4` (`+35.3%`), Code `173.9` vs `192.1` (`-9.5%`), JSON `260.4` vs `254.1` (`+2.5%`).
- Keeping default `beta=1.0, inv_temp=0.55/0.575` wins 3/4 categories decisively; env vars remain available for workload-specific tuning.

### 3. `Muse-Glimmer-1.5-30B-NVFP4` + `dflash-NVFP4` (`GlimmerCuda`, `1×` RTX 3090, `kv=swa_f16+glob_q8_0`)
- Greedy Prose: `16.63` → **`22.11 tok/s`** (**+33.0%**, `1.90 → 2.52 tok/rnd`)
- Sampled (`T=0.6`) Prose: `16.51` → **`20.41 tok/s`** (**+23.6%**, `1.89 → 2.34 tok/rnd`)
- Greedy Code: `27.47` → **`33.18 tok/s`** (**+20.8%**, `3.15 → 3.86 tok/rnd`)
- Sampled (`T=0.6`) Code: `30.78` → **`36.42 tok/s`** (**+18.3%**, `3.59 → 4.18 tok/rnd`)

## Verification
- `dflash_cuda_parity` (4/4, calibrated `(beta0, beta_deep, gamma)` + explicit `0.0` vs CPU oracle), `glimmer_cuda_parity` (29/29, incl. `gl_commit_path_glob_q8_and_paged_match_cpu_oracle`), `glimmer_multislot_parity` (8/8), and real-checkpoint `glimmer_dflash_reset_parity` (512-tok greedy + 128-tok `T=0.7` determinism & acceptance): all pass.
- Multi-arch compile check `CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo check --locked --no-default-features --features cuda --workspace --tests` passes; `0` `ptxas` stack spills on `df_selector_tree`, `gl_commit_path`, and `gl_commit_path_paged_batched` across `sm_86`, `sm_120a`, and `sm_121a`.
