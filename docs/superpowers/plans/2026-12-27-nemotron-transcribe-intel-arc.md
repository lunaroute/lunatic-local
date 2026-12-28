# Nemotron 3.5 Transcribe 30B-A4B on Intel Arc B390 — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run `nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B` (F16 PEE encoder GGUF + IQ4_NL LLM GGUF) on this machine's Intel Arc B390 (Vulkan/ANV, `f16_m == 8` XMX) so it transcribes correctly against the CPU PEE oracle, at usable speed.

**Architecture:** The 52-layer `nemotron_h_moe` LLM half already has an Intel XMX path. The blocked part is the 63-layer PEE encoder, whose two Vulkan kernels are RDNA Wave32 `16x16x16` coopmat only. Stage 1 makes the PEE run with a generic threadwise attention plus the existing Intel XMX F16 GEMM (`pipe_q4_mm_acc`, the call the macOS branch of `pipe_pee_mm` already makes); stage 2 adds a generic threadwise GEMM shader so the two GEMMs can be A/B'd and the faster one that clears the oracle gate becomes the default.

**Tech Stack:** Rust workspace, Vulkan compute (GLSL via `glslc` in `crates/kernels/build.rs`), Mesa ANV on Intel Arc B390, `perf_nemotron_transcribe` / `lunatic-local transcribe`, a CPU PyTorch PEE oracle (`tools/transcribe_reference/run_pee_reference.py`).

**Spec:** `docs/superpowers/specs/2026-12-27-nemotron-transcribe-intel-arc-design.md`

## Global Constraints

- Human partner's rule, verbatim: "lets do generic fallback first, and then try the XMX directly. we saw in the past that XMX is not necessarily faster" — so the generic path is written and measured, not skipped.
- Only `f16_m == 16` (AMD RDNA) and `f16_m == 8` (Intel Xe2/Xe3 XMX) are supported under `gpu.supports_asr()`; anything else keeps the existing refusal.
- F16 PEE encoder + IQ4_NL LLM only. No `--ctx` on the ASR engine; the knob is `NEMOTRON35_MAX_CTX` (default 16 384).
- RDNA `16x16x16` behaviour stays byte-identical; the RDNA kernel body is moved verbatim under `#ifdef RDNA3_WMMA`.
- macOS builds must still compile and still load `pee_attn_d128.spv` from `crates/vk/metal/pee_attn_d128.metal`.
- F16 storage points that the oracle emulates and the kernels must reproduce: F16 GEMM = F32 accumulate → RNE F16 out; attention = **unnormalized** softmax weights rounded to F16 before `P·V`, normalised by the **F32** weight sum, output rounded to F16 (`run_pee_reference.py:162-164`).
- Hard parity gate: `run_pee_reference.py --compare` per-frame cosine ≥ `0.9999` for every PEE path that can be the default. Transcript equality with the RDNA anchors is reported, not required.

## Review Focus

- Encoder-frame tails: clips whose `t_enc` is not a multiple of 16/32/64 (the recipe anchor is `126`; also `1`, `17`, `33`) — a tile kernel must neither read/write past `n` nor drop rows; expect the same exact handling as the existing `T=130` test.
- Short/silent audio: a clip encoding to 1–7 frames or silence must return finite embeddings (no NaN from an all-masked attention row).
- Long-form audio (80–240 s, PEE windows up to 600 frames, LLM prefills 1071–3071 tokens): must not trip Xe's 5 s compute timeout (device reset).
- `LUNATIC_PEE_MM` unset or bogus: unset/`auto` selects the default path, a bogus value errors with a clear message, never a panic.
- Device without `supports_asr()` (16-lane-only subgroups): load must fail with the existing clear error rather than running a 32-lane-strided kernel.

---

### Task 1: PEE device gate accepts Intel XMX, and the tests stop skipping on Intel

**Files:**
- Modify: `crates/model/src/nemotron_transcribe_gpu.rs` (`NemotronTranscribeGpu::load` gate at ~702-706; `try_gpu` in the test module at ~907-916)
- Modify: `crates/model/tests/nemotron_pee_ops.rs` (`try_gpu` at 16-27)
- Modify: `crates/model/tests/nemotron_transcribe_bench.rs` (`try_gpu`, same `f16_m == 16` predicate)

**Interfaces:**
- Produces: `pub fn pee_device_ok(asr: bool, f16_m: u32) -> bool` in `crates/model/src/nemotron_transcribe_gpu.rs` — `asr && matches!(f16_m, 8 | 16)`.

- [ ] **Step 1: Write the failing test** — `crates/model/src/nemotron_transcribe_gpu.rs`, in the existing `tests` module:

```rust
#[test]
fn pee_device_ok_accepts_rdna_and_intel_xmx_only() {
    assert!(pee_device_ok(true, 16));   // AMD RDNA Wave32 16x16x16
    assert!(pee_device_ok(true, 8));    // Intel Xe2/Xe3 XMX 8x16x16
    assert!(!pee_device_ok(true, 0));   // no cooperative matrix
    assert!(!pee_device_ok(false, 8));  // no subgroup-size control / ASR support
    assert!(!pee_device_ok(false, 16));
}
```

- [ ] **Step 2: Run it, expect FAIL (function missing)**

`cargo test --release --locked -p model --lib nemotron_transcribe_gpu::tests::pee_device_ok -- --nocapture`

- [ ] **Step 3: Implement** `pub fn pee_device_ok(asr: bool, f16_m: u32) -> bool { asr && matches!(f16_m, 8 | 16) }` and use it in `load()`: `anyhow::ensure!(pee_device_ok(gpu.supports_asr(), gpu.coopmat.f16_m), "Nemotron 3.5 Transcribe on Vulkan requires Intel Arc XMX (8x16x16) or AMD RDNA 3/3.5 Wave32 WMMA (16x16x16) with FP16 cooperative matrix and subgroup-size control");`

Widen both test gates to `asr && matches!(f16_m, 8 | 16)`:
- `nemotron_transcribe_gpu.rs` `try_gpu`: `if !pee_device_ok(g.supports_asr(), g.coopmat.f16_m) { return None; }`
- `crates/model/tests/nemotron_pee_ops.rs` `try_gpu`: `Ok(g) if cfg!(target_os = "macos") || (g.supports_asr() && matches!(g.coopmat.f16_m, 8 | 16)) => Some(g)`, and update its `eprintln!` to mention Intel Arc XMX.
- `crates/model/tests/nemotron_transcribe_bench.rs` `try_gpu`: the same predicate.

- [ ] **Step 4: Run tests to verify they pass** (the unit test plus confirm the PEE op tests now *run* on this machine and fail on the still-RDNA-only kernel instead of printing "skipping"):

`cargo test --release --locked -p model --lib nemotron_transcribe_gpu::tests -- --nocapture`  → PASS
`cargo test --release --locked -p model --test nemotron_pee_ops pee_attn_d128_matches_cpu -- --nocapture`  → runs (no "skipping") and FAILS on the shader/pipeline (expected until Task 2)

- [ ] **Step 5: Commit** `git add` the three files; `git commit -m "feat(transcribe): accept Intel Arc XMX in the PEE device gate; unskip PEE tests on Intel"`.

---

### Task 2: Generic threadwise bidirectional PEE attention (`pee_attn_d128.comp` split)

**Files:**
- Modify: `crates/vk/shaders/pee_attn_d128.comp`
- Modify: `crates/kernels/build.rs` (Linux variant list ~55-70; macOS stub loop ~282 and the two `validate_vulkan_glsl_defines` sites)
- Modify: `crates/kernels/src/nemotron_pee.rs` (new `PEE_ATTN_D128_WMMA_SPV`, selection in `pipe_pee_attn`)
- Test: `crates/model/tests/nemotron_pee_ops.rs` (`pee_attn_d128_matches_cpu`, `pee_attn_d128_edge_cases_match_cpu`, new `pee_attn_d128_f16_weights_match_emulation`)

**Interfaces:**
- Consumes: `pipe_pee_attn(gpu: &Gpu, q: &Buf, k: &Buf, v: &Buf, y: &Buf) -> Result<Pipe>` (push `PcWhisper`: `a0=L, a1=H, a2=d (0→128), a3=keys (0→L), f0=softmax scale`; grid `(L.div_ceil(PEE_ATTN_ROWS), H, 1)`, `PEE_ATTN_ROWS = 32`, wg 64, required subgroup 32, spec `(2, 64)` — unchanged for both variants).
- Produces: `pub const PEE_ATTN_D128_WMMA_SPV: &[u8]` (RDNA variant) next to the existing `PEE_ATTN_D128_SPV` (generic on Linux, the Metal blob on macOS).

- [ ] **Step 1: Write the failing test** — in `crates/model/tests/nemotron_pee_ops.rs`, same shape as `pee_attn_d128_matches_cpu` (`h_heads 10, t_len 130, dh 128`) but the CPU reference emulates the oracle's F16 storage:

```rust
// weights rounded to f16 before P@V, normalized by the f32 weight sum, output rounded to f16
for kt in 0..t_len { scores[kt] = ((scores[kt] - mx).exp()) as f32; }
let sum_f32: f32 = scores.iter().sum();
let w16: Vec<f32> = scores.iter().map(|&w| f16::from_f32(w).to_f32()).collect();
// acc[d] = sum_k w16[k] * v[k][d]; out = f16::from_f32(acc / sum_f32)
```
assert `cosine > 0.9999` and `max_abs < 4e-3`, and add a tail case `t_len = 17` in the edge-case test's tuple list.

- [ ] **Step 2: Run it, expect FAIL** — `cargo test --release --locked -p model --test nemotron_pee_ops pee_attn_d128 -- --nocapture` (RDNA-only shader on this device).

- [ ] **Step 3: Implement**
  - `crates/vk/shaders/pee_attn_d128.comp`: wrap everything from `void main()` in `#ifdef RDNA3_WMMA … #else … #endif`. Refactor `shortAttention(uint n, uint keys, uint d)` into `void shortAttentionRange(uint t0, uint t1, uint keys, uint d)` with `for (uint t = t0 + sg; t < t1; t += gl_NumSubgroups)`; the RDNA branch calls `shortAttentionRange(0, n, keys, d)` when `n < 16` (unchanged behaviour).
  - The `#else` body: same `n/keys/d` guards, then `uint start = gx * 32u; shortAttentionRange(start, min(start + 32u, n), keys, d);` — no cooperative matrix, keeps required subgroup 32 so `WIDTH = HEAD / 32` and the `32*i` strides stay valid.
  - Round the **unnormalized** weights and normalise by the F32 sum, per the Global Constraints: three passes over keys per query (max, `z += exp(s - max)` in f32, then `w = float(float16_t(exp(s - max))); acc[i] += w * float(h2[off + 32*i])`, `out = float16_t(acc[i] / z)`).
  - `crates/kernels/build.rs`: add `("pee_attn_d128", "wmma", &["-DRDNA3_WMMA=1"][..])` to the variant list; on macOS add `"pee_attn_d128_wmma"` to the stub loop (line ~282) and `validate_vulkan_glsl_defines("pee_attn_d128_wmma", &combined, &[("RDNA3_WMMA", Some("1"))])` next to the two `nemotron_h_moe_mm` ones so the generic branch is parse-checked on macOS.
  - `crates/kernels/src/nemotron_pee.rs`: add the `const`, and in `pipe_pee_attn` on `not(macos)` pick `PEE_ATTN_D128_WMMA_SPV` when `gpu.coopmat.f16_m == 16` else `PEE_ATTN_D128_SPV`; identical pipe parameters.

- [ ] **Step 4: Run tests, expect PASS** — `cargo test --release --locked -p model --test nemotron_pee_ops -- --nocapture` (all attention tests run on Intel now). Then confirm the RDNA branch is unchanged by reading the diff (moved lines only).

- [ ] **Step 5: Commit** `git add crates/vk/shaders/pee_attn_d128.comp crates/kernels/build.rs crates/kernels/src/nemotron_pee.rs crates/model/tests/nemotron_pee_ops.rs`; `git commit -m "feat(transcribe): generic threadwise PEE attention for Intel XMX; RDNA behind RDNA3_WMMA"`.

---

### Task 3: Intel XMX PEE F16 GEMM via `pipe_q4_mm_acc`, layout from the GPU

**Files:**
- Modify: `crates/kernels/src/nemotron_pee.rs` (`pee_mm_layout`, `pipe_pee_mm`)
- Modify: `crates/model/src/nemotron_transcribe_gpu.rs` (3 call sites of `pee_mm_layout()` at 233, 273, 429 → `pee_mm_layout(gpu)`)
- Modify: `crates/model/tests/nemotron_pee_ops.rs` (`pee_mm_layout()` at 379, 424 → `pee_mm_layout(&gpu)`), `crates/model/tests/nemotron_transcribe_bench.rs` if it calls it

**Interfaces:**
- Consumes: `pipe_q4_mm_acc(gpu: &Gpu, fmt: u32, x_f16: bool, out_mode: u32, bm: u32, bn: u32, f16_acc: bool, codes: &Buf, params: &Buf, x: &Buf, y: &Buf, aux_in: &Buf, aux_out: &Buf) -> Result<Pipe>` (`kernels::qwen4`, `Q4_MM_F16 = 6`; on `f16_m == 8` it derives wg/sg_m itself: `64x64 → wg 128, sg_m 4`).
- Produces: `pub fn pee_mm_layout(gpu: &Gpu) -> DiarMmL` — macOS `{64,64,128,2,false}`, `f16_m == 16` `{64,128,256,4,true}`, else `{64,64,128,4,false}`; `pipe_pee_mm` unchanged signature.

- [ ] **Step 1: Write the failing test** — extend `pee_mm_rne_matches_cpu` in `crates/model/tests/nemotron_pee_ops.rs` with the tail shapes `(m, k, n)` = `(192, 1280, 17)` and `(64, 512, 1)` (upstream of the existing `(1280,5120,64)` case) and keep the `f16` RNE tolerance check (`max_abs <= 1e-3` of the CPU f32→f16-RNE reference).

- [ ] **Step 2: Run it, expect FAIL** on this device (`pipe_pee_mm` selects the RDNA blob and the RDNA layout).

- [ ] **Step 3: Implement**
  - `pee_mm_layout(gpu: &Gpu)` per the Interfaces block; update all callers.
  - `pipe_pee_mm`: on `not(macos)`, when `gpu.coopmat.f16_m != 16` call `crate::qwen4::pipe_q4_mm_acc(gpu, Q4_MM_F16, true, 1, l.bm, l.bn, false, w, dummy, x, y, dummy, dummy)` (identical to the macOS branch, which stays as is); RDNA branch keeps `PEE_MM_RNE_SPV` and its spec constants.

- [ ] **Step 4: Run tests, expect PASS** — `cargo test --release --locked -p model --test nemotron_pee_ops -- --nocapture 2>&1 | tail -20`. If the `f16` RNE tolerance fails only on this device, the Intel `#else` epilogue is writing `packHalf2x16(v)` with a rounding mode the oracle does not emulate (`qwen4_mm.comp:1122`): add the `#ifdef DIAR_F16_RNE` round-to-nearest-even branch there (mirroring the `#ifdef RDNA3_WMMA` epilogue at `:809-812`) and a `("qwen4_mm", "f16_rne", &["-DDIAR_F16_RNE=1"])` entry in `build.rs`, then point the Intel `pipe_pee_mm` at `qwen4_mm_f16_rne.spv`. Do not change the RDNA `f16_rne_wmma` entry.

- [ ] **Step 5: Commit** `git commit -m "feat(transcribe): Intel XMX PEE F16 GEMM via pipe_q4_mm_acc; per-device PEE layout"`.

---

### Task 4: Assets, first light on the Arc B390 (`NEMOTRON_MTP=0`), memory print, oracle parity

**Files:**
- Modify: `crates/model/src/nemotron_transcribe_gpu.rs` (`NEMOTRON_PEE_DUMP=<path>` after `encode_audio` in `transcribe`)
- Modify: `crates/model/src/nemotron_h_gpu.rs` (one `NT_DEBUG=1` line in `load`: `device_local_heap_bytes`, `has_20gb`, `n_cap`, `n_banks`, `m_max`)

**Interfaces:**
- Produces: env `NEMOTRON_PEE_DUMP` = raw little-endian f32 `[t_enc, 2688]` rows (the `Vec<f32>` `encode_audio` returns), written only when the variable is set.

- [ ] **Step 1: Fetch assets** (~20 GB, 301 GiB free):

```bash
cd /home/eran/work/lunatic-qwen-intel
hf download nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-GGUF \
  NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-Encoder-F16.gguf \
  NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-IQ4_NL.gguf \
  --local-dir models/nemotron-3.5-transcribe-30b-a4b
hf download CohereLabs/cohere-transcribe-2.0 --include "tests/*" --local-dir models/cohere-transcribe-2.0
uv venv .venv-tx && uv pip install --python .venv-tx/bin/python torch numpy soundfile gguf
```

- [ ] **Step 2: Build and measure the LLM half first** (with the PEE now loadable from Tasks 2-3):

```bash
cargo build --release --locked --bin lunatic-local --bin perf_nemotron_transcribe
NEMOTRON_MTP=0 NT_DEBUG=1 ./target/release/perf_nemotron_transcribe \
  --model models/nemotron-3.5-transcribe-30b-a4b \
  --wav models/cohere-transcribe-2.0/tests/audio/en_us-1671__row_000110.wav \
  --lang en --runs 1 --warmup 1 2>&1 | tee /tmp/intel-tx-first.log
```
Expected: a transcript and an `NT_PROFILE` line with `mel=`, `enc=`, `llm_prefill=`, `llm_decode=`; note peak RSS/heap from the new debug line and the system monitor. That number decides the MTP default (weights 20.9 GiB + ~1.7–2 GiB scratch vs the 23.2 GiB budget).

- [ ] **Step 3: Add `NEMOTRON_PEE_DUMP` and the `NT_DEBUG` plan line** per the Interfaces block; rebuild.

- [ ] **Step 4: Oracle parity** on the recipe's clip:

```bash
NEMOTRON_PEE_DUMP=/tmp/fr.pee.f32 ./target/release/perf_nemotron_transcribe \
  --model models/nemotron-3.5-transcribe-30b-a4b \
  --wav models/cohere-transcribe-2.0/tests/audio/fr_fr-1765__row_000184.wav \
  --lang fr --runs 1 --warmup 0
.venv-tx/bin/python tools/transcribe_reference/run_pee_reference.py \
  --encoder models/nemotron-3.5-transcribe-30b-a4b/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-Encoder-F16.gguf \
  --wav models/cohere-transcribe-2.0/tests/audio/fr_fr-1765__row_000184.wav \
  --compare /tmp/fr.pee.f32
```
Expected: per-frame cosine ≥ `0.9999` (RDNA 890M reference: `0.9999994`, min `0.999995`, max abs `0.0044`, mean abs `2.8e-4`). If the cosine is below the bar, bisect the PEE branch (ASR vs diarizer, GEMM vs attention) before moving on.

- [ ] **Step 5: Commit** the two source edits; `git commit -m "feat(transcribe): NEMOTRON_PEE_DUMP oracle dump; NT_DEBUG load plan line"`.

---

### Task 5: Generic threadwise PEE GEMM shader + `LUNATIC_PEE_MM` A/B switch

**Files:**
- Create: `crates/vk/shaders/pee_mm_generic.comp`
- Modify: `crates/kernels/build.rs` (`OWNED` list → the new shader is compiled and parse-checked on macOS too; LMTL compile on macOS needs no coopmat)
- Modify: `crates/kernels/src/nemotron_pee.rs` (`PEE_MM_GENERIC_SPV`, env selection)
- Test: `crates/model/tests/nemotron_pee_ops.rs` (new `pee_mm_generic_matches_cpu`)

**Interfaces:**
- Consumes: `DiarMmL { bm, bn, wg, sg_m, swap }`, `pee_mm_grid(l, m, n)`, `PcQ4Mm { m, n, k, split_k, hc }` (`kernels::qwen4`) — the generic shader takes the same push constants and bindings as `qwen4_mm` F16 (`b0 = weights f16 [M, K]`, `b2 = x f16 [N, K]`, `b3 = y f16 [N, M]` row-major per token, `a0 = M, a1 = N, a2 = K`).
- Produces: `pub fn pipe_pee_mm_generic(gpu: &Gpu, l: DiarMmL, w: &Buf, x: &Buf, y: &Buf, dummy: &Buf) -> Result<Pipe>` (same bindings/push constants as `pipe_pee_mm`), and `pub fn pee_mm_use_generic(v: Option<&str>) -> Result<bool>` (`None | Some("auto" | "")` → `false`, `Some("generic")` → `true`, anything else → `Err`).

- [ ] **Step 1: Write the failing tests**
  - `crates/kernels/src/nemotron_pee.rs` unit test: `assert!(!pee_mm_use_generic(None).unwrap()); assert!(!pee_mm_use_generic(Some("auto")).unwrap()); assert!(pee_mm_use_generic(Some("generic")).unwrap()); assert!(pee_mm_use_generic(Some("bogus")).is_err());`
  - `pee_mm_generic_matches_cpu` in `crates/model/tests/nemotron_pee_ops.rs`: builds the generic pipe **explicitly** with `pipe_pee_mm_generic(&gpu, lay, &bw, &bx, &by, &dm)` (so it also runs on RDNA), shapes `(m,k,n)` = `(1280,5120,64)`, `(192,1280,17)`, `(64,512,1)`, asserts against the Rust f32 matmul → f16 RNE reference (`max_abs <= 1e-3`), same helper as `pee_mm_rne_matches_cpu`.

- [ ] **Step 2: Run it, expect FAIL** (shader/pipe missing).

- [ ] **Step 3: Implement**
  - `pee_mm_generic.comp`: plain shared-memory tiled F16 GEMM — 64×64 tile, wg 128 (16×8 thread grid, each thread a 4×8 f32 accumulator block), F32 accumulate, `float16_t(acc)` RNE store, bounds `row < pc.M && tok < pc.N`; no cooperative matrix, no subgroup-specific shuffle. Keep `K % 32 == 0` as a documented precondition (all PEE shapes satisfy it).
  - `pipe_pee_mm`: `let use_generic = pee_mm_use_generic(std::env::var("LUNATIC_PEE_MM").ok().as_deref())?;` → `generic` builds the new blob with the generic layout, otherwise the Task 3 selection.
  - Add the shader to `crates/kernels/build.rs` `OWNED`.

- [ ] **Step 4: A/B on the real model + oracle** — run the Task 4 Step 4 command twice, `LUNATIC_PEE_MM=generic` and default, recording `enc=` ms from `NT_DEBUG=1` and the oracle cosine for each. Keep both in the results; the default stays the XMX path unless generic is faster **and** clears the cosine gate (if generic wins, change the default in `pipe_pee_mm` and re-run Task 4 Step 4 on the default).

- [ ] **Step 5: Commit** `git commit -m "feat(transcribe): generic threadwise PEE F16 GEMM + LUNATIC_PEE_MM A/B"`.

---

### Task 6: End-to-end transcripts, MTP parity, long-form, speed table

**Files:** none (measurement and, if a defect shows up, the owning kernel).

- [ ] **Step 1: Anchors** (recipe `recipes/nemotron-3.5-transcribe/nemotron-3.5-transcribe-rdna35.md`):

```bash
for spec in "en_us-1671__row_000110.wav en" "en_us-1852__row_000300.wav en" "de_de-1756__row_000453.wav de"; do
  set -- $spec
  ./target/release/perf_nemotron_transcribe --model models/nemotron-3.5-transcribe-30b-a4b \
    --wav models/cohere-transcribe-2.0/tests/audio/$1 --lang $2 --runs 1 --warmup 0
done
./target/release/perf_nemotron_transcribe --model models/nemotron-3.5-transcribe-30b-a4b \
  --wav models/cohere-transcribe-2.0/tests/audio/de_de-1756__row_000453.wav --lang en --task translate --runs 1 --warmup 0
```
Record transcripts next to the recipe anchors; report diffs. Hard gate is Task 4 Step 4 (oracle), plus Step 2 below.

- [ ] **Step 2: MTP on/off parity** — same clip with and without `NEMOTRON_MTP=0`; transcripts must be identical on this device (10 s EN and 25.68 s EN), and record `mtp: accepted N/M`.

- [ ] **Step 3: Long-form watchdog and silence** — (a) 80 s+ clip (16 kHz mono WAV, e.g. repeat/concatenate the 25.68 s clip three times): run with MTP on and off, expect completion with identical output and no device reset (`dmesg | tail` clean). If a 600-frame PEE window exceeds ~4 s, split `encode_window`'s recorded submission in chunks (contingency in the spec; keep the split behind the existing recorded-cmd cache). (b) a 1 s silence WAV: transcribe completes, no NaN, empty/blank transcript.

- [ ] **Step 4: Speed table** — capture `NT_DEBUG=1` for the 10 s and 25.68 s EN clips and the DE→EN translate: mel ms, PEE encode ms, LLM prefill tok/s, decode tok/s, MTP acceptance, total, RTFx; 5-run median (`--runs 5 --warmup 1`) as the recipe does.

- [ ] **Step 5: Commit** any kernel fix this step produced.

---

### Task 7: Catalog, probe, docs, recipe

**Files:**
- Modify: `crates/cli/src/catalog.rs` (`TRANSCRIBE_30B_HW` at 282-290 += `"intel-arc"`, and the comment above it; the `nemotron-3.5-transcribe-30b-a4b` spec's `features` string and quant notes at ~1507)
- Modify: `crates/cli/src/probe.rs` (add `transcribe_30b_is_runnable_on_intel_arc` next to `transcribe_30b_is_runnable_on_amd_rdna` at 1751)
- Modify: `docs/SPEECH.md:52` ("Intel Arc refuses this model" → Intel Arc XMX supported, with the measured number)
- Modify: `AGENTS.md` (the Nemotron 3.5 Transcribe 30B-A4B bullet: targets list + a one-line Intel Arc entry with the measured numbers)
- Create: `recipes/nemotron-3.5-transcribe/nemotron-3.5-transcribe-intel-arc.md`

**Interfaces:** none (docs + catalog rows).

- [ ] **Step 1: Failing test first** — `crates/cli/src/probe.rs`, next to `transcribe_30b_is_runnable_on_amd_rdna`:

```rust
#[test]
fn transcribe_30b_is_runnable_on_intel_arc() {
    let mut host = mock_mac(32.0, 23.0);
    host.matched_target_id = Some("intel-arc");
    host.gpus[0].vendor = GpuVendor::Intel;
    host.gpus[0].backend = BackendKind::Vulkan;
    host.gpus[0].name = "Intel(R) Arc(tm) B390 (PTL)".into();
    host.gpus[0].is_integrated = true;
    host.gpus[0].supports_asr = true;
    let opts = ProbeOptions { kind: Some(ModelKind::Asr), show_all: true, ..Default::default() };
    let row = evaluate_fit(&host, &opts)
        .into_iter()
        .find(|e| e.model.id == "nemotron-3.5-transcribe-30b-a4b")
        .expect("Nemotron 3.5 Transcribe 30B must be listed on Intel Arc");
    assert_eq!(row.quant.name, "IQ4_NL");
    host.gpus[0].supports_asr = false;
    assert!(!evaluate_fit(&host, &opts).iter().any(|e| e.model.id == "nemotron-3.5-transcribe-30b-a4b"));
}
```
(Same stub shape as `vulkan_asr_needs_more_than_a_memory_fit`; check `row.status` once the catalog row is in — if the estimator puts 30B above the 23 GiB budget the row will be non-runnable there, in which case assert its presence and `status` text instead of `runnable()`.)

- [ ] **Step 2: Run it, expect FAIL** (`cargo test --release --locked -p cli --lib probe::tests::transcribe_30b_is_runnable_on_intel_arc`).

- [ ] **Step 3: Implement** — add `"intel-arc"` to `TRANSCRIBE_30B_HW`, update the spec's features/notes text, then the docs and the recipe (structure it like the RDNA recipe: what it is, kernels, measured table from Task 6, parity results from Task 4/6, commands, notes on `LUNATIC_PEE_MM` and `NEMOTRON_PEE_DUMP`).

- [ ] **Step 4: Run tests** — `cargo test --release --locked -p cli --lib catalog -- --nocapture` and `probe::tests`, plus `cargo test --release --locked -p model --test nemotron_pee_ops -- --nocapture`; all PASS. Then re-run `./target/release/lunatic-local probe --type asr` and confirm the row is listed.

- [ ] **Step 5: Commit** `git commit -m "docs(recipe,catalog): Nemotron 3.5 Transcribe 30B-A4B on Intel Arc B390"`.
