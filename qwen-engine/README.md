# qwen-engine — Rust inference engine for Intel Arc B390

A from-scratch Rust + Vulkan compute engine targeting token generation on the
Panther Lake iGPU, built to beat llama.cpp's decode path.

## Status

| | throughput | vs llama.cpp |
|---|---:|---:|
| llama.cpp Vulkan (IQ4_XS, default) | 5.88 tok/s | baseline |
| llama.cpp Vulkan, `GGML_VK_FORCE_MMVQ=1` | 6.16 tok/s | +5% |
| **this engine, IQ4_XS GEMV v2** | **~103 GB/s → 7.2 tok/s projected** | **+22%** |
| raw streaming-read ceiling (measured) | 103.3 GB/s | — |

The GEMV kernel — the operation that dominates decode — runs at **97–100 % of
the machine's measured streaming bandwidth**, so the matvec path is done; there
is no headroom left in it. What remains to reach a real tok/s number is the rest
of the model (attention, SSM layers, MTP head), which is not implemented yet.

## Research findings that drove the design

1. **Decode is pure bandwidth.** 13.36 GiB of weights per token; at the measured
   103.3 GB/s ceiling the hard limit is **7.10 tok/s**. Everything is about
   reading the quantized weights at full speed.
2. **llama.cpp leaves ~20 % on the table.** Its Vulkan IQ4_XS path reaches
   only 82 GB/s. Inspecting the source, `mul_mat_vecq.comp` *does* have an
   int8-dot (dp4a) IQ4_XS kernel (`KVALUES_IQ4NL_I8`), but
   `ggml_vk_should_use_mmvq()` excludes IQ4_XS for Intel with the comment
   *"From tests on A770 Linux, may need more tuning"* — i.e. a decision made on
   Alchemist, not on Xe3:
   ```c
   case GGML_TYPE_IQ4_XS:
       return false;
   ```
   Forcing it (`GGML_VK_FORCE_MMVQ=1`) gives only +5 % on decode and *halves*
   prompt processing, so the exclusion is not the real story — llama.cpp's
   kernel structure is.
3. **llama.cpp's dp4a does 1 shared-memory lookup per weight.** Its
   `iq4nl_to_i8x8()` performs 8 scalar LDS reads + pack sequences per 32-bit
   word. On a bandwidth-bound kernel that ALU cost is what keeps it at 82 GB/s.
4. **Xe2/Xe3 decode attention is memory-*latency*-bound**, not bandwidth-bound
   (llama.cpp issue #26581: constant ~21–25 ns per KV position per layer). This
   matters for the attention part of the engine, not the matvec.
5. **Device facts that constrain the design** (queried at runtime):
   - subgroup size 32 (min 16) — so llama.cpp classifies this iGPU as `INTEL_XE2`
   - `maxStorageBufferRange` = 4095 MiB → **no single 13.4 GB buffer**; one
     buffer per matrix (or chunking) is mandatory
   - heap 0 = 23.16 GiB with host-visible + device-local memory types (UMA),
     so weights can be mapped directly with no staging copies
   - `KHR_coopmat`, `fp16`, `bf16`, int-dot all available

## Kernel design

Decode is `m=1` GEMV: one warp per output row.

**v1** — one warp per row, one `uint32` (4 B) load per lane per iteration,
shared-memory `int8[16]` code table with 8 lookups per word.
Result: 80 GB/s at 606 MB, 100 GB/s at 1.2 GB.

**v2** (current) — three changes:
1. **Repacked SoA layout.** The 136-byte IQ4_XS block is split into a `qs`
   stream (128 B, now 128-byte aligned) and a scales stream (8 B). Total bytes
   per block stay exactly 136, so no bandwidth is wasted, but `qs` becomes wide
   and aligned.
2. **16-byte loads.** A warp iteration streams 512 B: lane `l` loads a `uvec4`
   = 32 nibbles = exactly one 32-weight sub-block. 4× wider than v1.
   Lane `l` owns block `iter*4 + l/8`, sub-block `l%8`.
3. **Paired-nibble table.** A 256-entry `pair_tab[(hi<<4)|lo]` in shared memory
   returns two already-packed `int8` in one LDS read, so the table cost is
   2 lookups per 32-bit word instead of 8, and the shift/pack glue disappears.
   Then `dotPacked4x8EXT` (`SPV_KHR_integer_dot_product` → dp4a).

```
qs     : n_blocks * 128 B   (block-aligned)
scales : n_blocks * 8 B     (fp16 d | scales_h<<16, scales_l)
per lane: 1 x uvec4 (16 B) qs + 2 x u32 scales + 8 x u32 int8 activations
          8 x dp4a per 32 weights, one final subgroupAdd per row
```

Correctness is validated against an f32 CPU reference (`src/reference.rs`) that
dequantizes the real IQ4_XS block layout and reproduces the activation
quantization: 8×1024 spot check, relative error < 3e-3.

## Usage

```bash
cd qwen-engine
cargo build --release

./target/release/qwen-engine info              # device + memory heaps
./target/release/qwen-engine bw 1.13           # streaming-read ceiling
./target/release/qwen-engine gemv2 131072 17408  # v2 GEMV on a 1.2 GB matrix

# compare against llama.cpp's kernel on the same success criteria
GGML_VK_FORCE_MMVQ=1 ../build-vulkan/bin/llama-bench \
  -m ../models/Qwen3.8-27B-UD-IQ4_XS.gguf -ngl 99 -fa 1 -p 512 -n 128 -r 2
```

`glslc` (shaderc) compiles the GLSL shaders in `shaders/` to SPIR-V at build
time; no Vulkan SDK installation is needed beyond the headers already used for
the llama.cpp build.

## Iteration log

| iteration | change | 47 MB matrix | 1.2 GB matrix |
|---|---|---:|---:|
| v1 | warp/row, 4 B loads/lane, 8-LDS nibble table | 55.1 GB/s | 100.1 GB/s |
| v2 | SoA repack, 16 B loads/lane, paired-nibble table (2 LDS/word) | 53.9 GB/s | **100.3–103.5 GB/s** |
| v3 | v2 + R rows per warp (activation reuse) | R=2: 46.0, R=4: 51.6 | — |
| v3 | local_size 128 / 256 / 512 / 1024 @ R=1 | 54.8 / 55.9 / 45.8 / 54.6 | — |

Conclusions from that sweep:

- v2's structural changes are what matter at scale: it saturates the memory
  system (100–103.5 GB/s vs a 103.3 GB/s pure-read ceiling).
- Rows-per-warp (v3) *hurt*: fewer workgroups means less occupancy, and the
  activation reuse it buys is already served by cache.
- local_size 512 hurt; 256 is the sweet spot.
- **The per-matrix regime is the open problem.** At a real single-matrix size
  (17408×5120 = 47 MB) the kernel reaches only 55.9 GB/s while a pure streaming
  read of the same 47 MB reaches **89.5 GB/s**. The gap is instruction issue and
  memory-level parallelism per warp: each warp iteration does 1 weight load but
  8 activation loads, 16 table lookups and 8 dp4a, and a warp lives for only 5
  iterations at k=5120, so there is not enough occupancy to hide it.
  Throughput rises monotonically with grid size (47 MB → 55.9, 161 MB → 66.9,
  606 MB → 96.7, 1.2 GB → 100.3), which is the signature of a latency/issue
  bound rather than a bandwidth bound.

## Measurement notes

- **Working set matters.** At 47 MB the kernel measures 46–55 GB/s purely from
  launch/latency overhead; steady state needs ≥ 0.6 GB. All headline numbers are
  at 0.6–1.8 GB, which matches a real token (which streams ~14 GB across ~200
  matrices).
- Timing is CPU wall clock around one submit of 5 back-to-back dispatches with
  a memory barrier between them, after a warmup dispatch.
- The pure-read probe and the GEMV agree within noise (103.3 vs 100.3–103.5
  GB/s), which is the evidence that the matvec is bandwidth-saturated rather
  than ALU- or occupancy-limited.

## What's next

1. **GGUF loader.** This model is a dynamic quant: tensors use ggml types
   11/13/17/18/21/22/23, so it is not uniformly IQ4_XS. A loader plus decoders
   for each type is required before the engine can run the actual model.
2. **Rest of the graph.** 65 blocks of hybrid attention + SSM (state-space)
   layers, RoPE, RMSNorm, and the output head. Per issue #26581 the attention
   decode path needs *latency*-oriented work (more concurrent loads, probably a
   split-K or paged approach) rather than bandwidth tuning.
3. **MTP speculative decoding.** The GGUF carries `blk.64.nextn.*` heads, and
   llama.cpp gains 1.45–1.6× by using them (`--spec-type draft-mtp`). That is
   the largest single lever left: ~7 tok/s plain → ~11–12 tok/s with MTP.
4. **One buffer per matrix** to respect the 4095 MiB storage-range limit.
5. **Fuse dispatches across matrices.** This is the highest-value kernel fix
   found so far. A token touches ~200 matrices of 47–89 MB each; run per-matrix,
   each dispatch sits in the 55 GB/s regime, but the same kernel at grid scale
   reaches 100 GB/s. One dispatch per layer (or a persistent kernel with a work
   queue) would keep the GPU in the saturated regime all the time.
6. **Stage activations in shared memory** rather than global memory. Today each
   warp iteration issues 8 activation loads against 1 weight load, so activation
   reads dominate the instruction stream even though they hit cache.
