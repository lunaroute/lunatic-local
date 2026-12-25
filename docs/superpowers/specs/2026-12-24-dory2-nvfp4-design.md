# Dory 2.0 4B NVFP4 checkpoint on Apple Silicon Metal — design

## Intent

Run NVIDIA's mixed-precision `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4`
checkpoint (3.26 GiB, HF safetensors) on Apple Silicon through the existing
Dory 2 Metal engine, keeping the file's per-tensor allocation (NVFP4 / MXFP8 /
BF16) instead of re-quantizing it.

The published GGUF repo only carries a BF16 file (7.68 GiB). The NVFP4
checkpoint is the small one, so loading it is what makes Dory 2 cheap to hold
in memory on a Mac and roughly halves the bytes read per decoded token.

## Goals

- `lunatic-local serve <dory2-nvfp4-hf-dir>` and `info <dir>` work on the
  NVIDIA NVFP4 HF directory, on the Apple Silicon Metal build.
- NVFP4 tensors stay NVFP4: loaded as canonical `NVFP4` codes/params plus a
  per-tensor `F32` global scale, decoded on the GPU in the Dory 2 matmul
  kernels, never up-converted on the host.
- MXFP8 tensors become `Q8_0` (32-wide blocks, same as the BF16 →
  `Q8_0` path), BF16 tensors stay BF16.
- `--bf16` dequantizes the whole checkpoint to BF16 (a second cache pair);
  that import is the numeric oracle for the NVFP4 path.
- The existing BF16 GGUF path (`serve model.gguf`, `--quant bf16|q8_0|q4_1`)
  is unchanged.

## Non-goals

- No CUDA or Vulkan Dory 2 engine.
- No reading of quantized GGUFs (community `Q4_K_M` etc.); the Dory 2 GGUF
  reader stays F32/F16/BF16-only. A later piece of work.
- No `last_loop` cache mode, no `--slots > 1`, no vision, no drafter — all
  unchanged from today.
- No re-quantization of the checkpoint to `q8_0` / `q4_1`; those two `--quant`
  values are refused for an NVFP4 directory.

## Anti-goals

- Importing the NVFP4 directory by dequantizing everything to BF16 and calling
  it done (that is the 7.68 GiB model again).
- Folding `weight_scale_2` into the F8 block scales at import (loses mantissa).
- Changing the shared kernels or the `dory2` GGUF path to accommodate this.

## Constraints found in the code

- The Dory 2 engine is one Metal engine: `crates/model/src/dory2_gpu.rs`
  with `crates/model/src/dory2.metal`. It is selected in
  `crates/serve/src/lib.rs` by `arch == "dory2"` inside the macOS block.
- Weight formats today are `Wfmt::{Bf16, Q8_0, Q4_1}` (`dory2_gpu.rs:349`),
  chosen per tensor by `Dory2Quant` (`trunk_wf` / `fine_wf`,
  `dory2_gpu.rs:1147-1156`). `MatW::upload` reads the sidecar entry and
  needs `Canonical::{Bf16, Q8, Q4_1}`; anything else errors with "the Dory 2
  engine reads BF16, Q8_0 or Q4_1 weights".
- All weight decoding funnels through `d2_unpack_w8_f32` in `dory2.metal`
  (one `#if WFMT` arm per format, 8 weights per call), shared by OP 12
  (GEMV), OP 13 (GEMM), OP 15 (sparse transposed GEMV), OP 17 (W8A8 GEMM).
- A `Proj` (`dory2_gpu.rs:635`) fuses 1–6 matrices sharing one `k`: one
  `#define WFMT` per pipeline and one `r[0..5]` cumulative-row table. All
  members must have the same `wfmt` today (`dory2_gpu.rs:684`).
- `ffn_down` is uploaded transposed for the `ReLU²`-sparse decode path
  (`sparse_mlp`, OP 14/15). Transposition goes through
  `transpose_bf16_bytes`, which requires a BF16 sidecar entry — a
  pre-quantized source cannot be transposed without re-quantizing.
- The engine reads several tensors **from the GGUF payload, not the sidecar**:
  `token_embd.weight` (host mapping), and through `tensor_f32` (F32/F16/BF16
  only, `dory2.rs:622`) every 1-D tensor (`*_norm.weight`, `ssm_a`,
  `ssm_dt.bias`, biases, `state_alpha.weight`) plus the whole conditioning
  set: `loop_cond_{up,down}.{weight,bias}`, per-layer
  `loop_{gamma,beta,gate}.{weight,bias}`, `loop_adapter_gate.{weight,bias}`,
  and `loop_{entry_gamma,entry_beta,exit_gate,input_mix}.{weight,bias}`
  (`Dory2CondTables::build`, `dory2.rs:808-836`).
- `Dory2Config::from_gguf` needs `tokenizer.ggml.tokens` (it takes `n_vocab`
  from it and finds `</s>` / `<|im_end|>` for `eos_ids`).
- Precedents to copy: `crates/cuda/src/glimmer_hf.rs` (ModelOpt NVFP4 →
  canonical packing in `pack_modelopt_nvfp4_row_streams`, global scale as an
  F32 GGUF tensor `<stem>.scale`, header-only GGUF + sidecar cache pair,
  fingerprint check on open, `read_optional_tokenizer_tokens`) and
  `crates/cuda/src/qwen35_hf.rs` (same shape). `model::safetensors` already
  reads HF directories in the `model` crate, which is where this importer
  must live (the CUDA importer modules are CUDA-only).
- Metal already decodes canonical NVFP4 including the per-tensor scale:
  `crates/vk/metal_shaders/gemv_nvfp4_id.metal` (`dp16_nvfp4`, `asc`).
  CPU reference decode is `quant::dequant_row(Canonical::Nvfp4, ..)`
  (`crates/quant/src/dequant.rs:229`): 64 weights = 4 F8-scale bytes + 32
  code bytes, group of 16 = 8 code bytes, low nibble `j`, high nibble `j+8`.

## The checkpoint

`nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4`: 2 shards, 1382 tensors,
3.26 GiB. `config.json` has `model_type: "dory2"`, `architectures:
["Dory2ForCausalLM"]`, no `quantization_config`; the plan is in
`quantization_allocation.json` (`"searched-3p5gb"`): 208 NVFP4, 192 MXFP8,
374 BF16 tensors, mixed inside one layer (layer 11: `b_proj` NVFP4,
`k_proj` MXFP8).

Per-tensor storage, by dtype:

| Kind | `weight` | scale tensor(s) |
|---|---|---|
| NVFP4 | U8 `[rows, cols/2]` | `weight_scale` F8_E4M3 `[rows, cols/16]`, `weight_scale_2` F32 scalar |
| MXFP8 | F8_E4M3 `[rows, cols]` | `weight_scale` U8 `[rows, cols/32]` (UE8M0 exponent) |
| BF16 | BF16 `[rows, cols]` | none |

The dtypes in the safetensors header are authoritative; the allocation JSON is
not read. `lm_head` is MXFP8, `embed_tokens` BF16, norms/`conv1d`/`A_log`/
`dt_bias`/biases/F32 scalars BF16, the big `mixer.*` and conditioning
matrices are a per-layer mix of all three (one `v_proj` is BF16).

The full HF → GGUF tensor name map and the GGUF metadata each key comes from
are in the appendix.

## Approaches (chosen in conversation)

1. Dequantize NVFP4 to a BF16 sidecar at import. Smallest diff, but 7.5 GiB
   and BF16 decode speed — none of the checkpoint's point.
2. **NVFP4 kept as canonical `Canonical::Nvfp4` plus per-tensor `F32` scale,
   MXFP8 → Q8_0, BF16 passed through, and `Wfmt::Nvfp4` added to the Dory 2
   kernels. Chosen.**
3. Requantize NVFP4 → Q8_0 at import. Reuses today's kernels but
   double-quantizes 16-wide blocks into 32-wide and loses NVIDIA's allocation.

Note: Apple GPUs have no FP4 MMA, so the NVFP4 win here is memory
(≈3.3 GiB vs 7.7 GiB) and bytes read per token, not arithmetic — the kernels
decode to float and FMA, exactly like Qwen 4's Metal NVFP4 path.

## Design

### 1. Importer — `crates/model/src/dory2_hf.rs` (new)

Public surface, mirroring `glimmer_hf`:

- `pub fn is_dory2_hf_dir(dir: &Path) -> bool` — `dir` is a directory whose
  `config.json` has `model_type == "dory2"` or `architectures` containing
  `Dory2ForCausalLM`.
- `pub fn open_or_build_dory2_hf_cache(dir: &Path, bf16: bool) -> Result<(Gguf, Sidecar)>`
  — returns the synthetic GGUF + sidecar pair, building it when the cache is
  missing or its `lunatic.hf_fingerprint` does not match.
- `pub fn estimate_dory2_hf_budget(dir: &Path, ctx: usize, max_loops: usize) -> Result<Dory2HfBudget>`
  — weight bytes from the shard headers alone (no conversion), KV/state/scratch
  from the existing `dory2::dory2_memory_bytes*` pieces, for `info`.

Cache files, next to the checkpoint when writable, else `$LUNATIC_QSC_CACHE_DIR`
/ `$XDG_CACHE_HOME/lunatic-local/qsc-cache/<dir_hash>` / `/tmp/lunatic-qsc-cache-<uid>/<dir_hash>`
(same resolution as `glimmer_hf::resolve_cache_dir`, `LUNATIC_QSC_CACHE=0`
bypasses): `.lunatic-dory2-v1.{gguf,qsc}` and, for `--bf16`,
`.lunatic-dory2-v1-bf16.{gguf,qsc}`. Written via pid-unique temp siblings and
renamed, as the two CUDA importers do. Fingerprint: sha256 of `config.json`,
`tokenizer.json` (the cache embeds the vocabulary) and every shard's name,
size and raw header bytes, plus a format tag (`native` / `bf16`) — the same
inputs `glimmer_hf::cache_fingerprint` uses; stored as GGUF metadata
`lunatic.hf_fingerprint` and checked on open. The importer needs `sha2`
added to `crates/model/Cargo.toml` (not a dependency there today).

The directory is the only public input. The cache files are an implementation
detail: the Native `.gguf` is header-only and cannot be served as a plain
GGUF; opening it as a file fails in `MatW::upload` with the sidecar format
mismatch, which is acceptable.

Per-tensor planning from the safetensors headers:

| Source | Sidecar canonical | GGUF tensor written |
|---|---|---|
| U8 `weight` + F8_E4M3 `weight_scale` + F32 `weight_scale_2` | `Nvfp4` | header-only entry (`payload_len = None`) + F32 tensor `<stem>.scale` with the `weight_scale_2` value |
| F8_E4M3 `weight` + U8 `weight_scale` | `Q8` | header-only entry |
| BF16 `weight` | `Bf16` | header-only entry |
| any tensor the engine reads from the GGUF (below) | not in sidecar | real payload in the GGUF |

Rule for the two kinds (state it once, apply uniformly):

- **Sidecar tensors** are exactly the ones `MatW::upload` reads: the per-layer
  `attn_q/k/v/output`, `attn_gate`, `ssm_out`, `ssm_alpha`, `ssm_beta`,
  `ffn_up`, `ffn_down`, `loop_adapter_{down,up}`, `state_update`,
  `output.weight`. (The *biases* `state_update.bias`,
  `loop_adapter_gate.{weight,bias}`, the conditioning matrices
  `loop_{gamma,beta,gate,entry_gamma,entry_beta,exit_gate,input_mix}`,
  `loop_cond_{up,down}` and `state_alpha.weight` are GGUF payloads: the engine
  reads them through `tensor_f32` (`dory2.rs:808-836`,
  `dory2_gpu.rs:1164-1332`).) Everything else is written as an ordinary GGUF
  payload:
  - `token_embd.weight` — BF16 payload (the engine reads it from the host
    mapping).
  - All 1-D tensors, biases, `ssm_conv1d.weight`, `state_alpha.weight` —
    F32 payload (`tensor_f32` reads BF16 too; write BF16 when the source is
    BF16 to halve the file, F32 for the rest; either is accepted).
  - The conditioning set (`loop_cond_*`, per-layer `loop_{gamma,beta,gate}`,
    `loop_adapter_gate`, `loop_entry_*`, `loop_exit_gate`, `loop_input_mix`) —
    these are quantized in the checkpoint, so **dequantize them to BF16** when
    writing the GGUF payload (`tensor_f32` accepts BF16). Cost: ≈179 MB
    instead of ≈50 MB; the engine's host-side `Dory2CondTables` is unchanged.

- **NVFP4 packing** copies `glimmer_hf::pack_modelopt_nvfp4_row_streams`
  (ModelOpt → canonical 64-weight blocks: 4 F8 scale bytes with the sign bit
  masked, 32 code bytes) and emits the sidecar entry with GGUF dims
  `[cols, rows]`. The global `weight_scale_2` is *not* folded; it becomes the
  F32 `<stem>.scale` tensor, matching `dory2`'s existing `companion_scales`
  convention (`qwen35.rs:251`).
- **MXFP8 → Q8_0**: decode each row to f32 (`f8_e4m3 * 2^(ue8m0 − 127)`),
  then quantize per 32 as the existing `quantize_bf16_bytes` does, producing
  `Canonical::Q8` codes (i8) and f16 scales. Keep the same rounding
  (round-to-nearest-even, f16 scale = amax/127) so it matches what
  `sidecar::build` does for GGUF `F8_E4M3` tensors.
- **`--bf16`**: dequantize NVFP4 and MXFP8 to BF16 (f32 → BF16 rounding), all
  tensors BF16. It uses the same layout as the Native pair: matrices stay
  header-only in the GGUF and their payloads live in the `.qsc` sidecar (that
  is the only place `MatW::upload` reads them), with the existing
  `Dory2Quant::Bf16` path running unchanged. This pair is the numeric oracle
  and never needs `Wfmt::Nvfp4`. The importer writes both files itself; it
  never calls `sidecar::build`.

Synthetic GGUF metadata: `general.architecture = "dory2"`, all `dory2.*` keys
and `tokenizer.ggml.{tokens,eos_token_id}` derived as in the appendix;
`general.name` from `config.json` when present; `tokenizer.ggml.tokens`
rebuilt from `tokenizer.json` (`added_tokens` appended, as
`glimmer_hf::read_optional_tokenizer_tokens` does). GGUF tensor dims are
`[in, out]` (`[cols, rows]`), matching the official BF16 GGUF.

### 2. Engine — `dory2_gpu.rs` + `dory2.metal`

- `Wfmt::Nvfp4 = 3`. `MatW` gains `scale: f32` (1.0 unless the tensor has a
  `<stem>.scale` F32 companion, read with the existing `companion_scales`
  helper).
- `MatW::upload` accepts `(Canonical::Nvfp4, Wfmt::Nvfp4)` by zero-copy
  sidecar import (codes + params, like the `Q8`/`Q4_1` branches) and rejects
  other combinations with the existing message extended to NVFP4. Upload via
  the transpose/quantize path is not supported for NVFP4.
- `MmPush` gains `y_off: u32` (row offset for the output epilogue) and
  `scales: [f32; 6]` (one per matrix slot). `d2_pick_wp_row` and
  `d2_single_matrix_tile` also return the matrix index, so the kernel picks
  the right global scale.
- `d2_unpack_w8_f32` gains `#elif WFMT == 3u`, copying the decode of
  `gemv_nvfp4_id.metal` (`ue4m3` scale byte, e2m1 nibble table, group of 16 =
  8 code bytes with low nibble `j` / high nibble `j+8`), multiplied by
  `pc.scales[m]`. OP 15 (sparse transposed GEMV) has no NVFP4 arm and is not
  reachable for NVFP4 (see below).
- **Mixed formats in a fused group.** `Proj::build` keeps its single-`wfmt`
  contract and its cumulative `r[0..5]` row table. The call sites build a
  *set*: split the named matrices into **maximal contiguous runs of equal
  `wfmt`**, in the order the group already fuses them (`[v|k|q|z|a|b]` for the
  Gdp projection, `[q|k|v]` for attention). Each run becomes one `Proj` with
  `y_off` = the run's first output row and `r[0..5]` restarting at 0, so parts
  write disjoint row slices of the same output buffers and consumers keep
  reading the same rows at the same offsets. A group whose members all share a
  format stays exactly one `Proj` and one dispatch.

  The allocation is not contiguous per format: measured on the real checkpoint,
  the two fused groups split into 1–5 runs (Gdp: 1 run ×1, 2 ×6, 3 ×5, 4 ×5,
  5 ×6 layers; attention: 1 ×1, 2 ×1, 3 ×4), never 6, so a layer visit grows by
  at most 4 dispatches for the Gdp group and 2 for attention.
- **NVFP4 alignment.** An NVFP4 sidecar tensor needs a stored width that is a
  multiple of 64 (block = 64 weights). The current `MatW::upload` check is
  `% 32`; extend it to `% 64` when either side is NVFP4. All real Dory matrix
  widths (3072, 12288, 1024, 512, 1536, 9216, 256) qualify.
- **`ffn_down` stays untransposed** for a pre-quantized source:
  `sparse_mlp` is false whenever the sidecar entry is not BF16, so OP 14/15
  are skipped and `ffn_down` runs OP 12/13. Say so in the recipe; the cost
  (losing the ~90 %-zero skip in decode) is measured, not assumed.
- `Dory2Quant` gains a variant `Native` meaning "each matrix keeps the format
  its sidecar entry has" (`Bf16 → Bf16`, `Q8 → Q8_0`, `Nvfp4 → Nvfp4`,
  `<stem>.scale` applied). `trunk_wf`/`fine_wf` become per-tensor lookups.
  `Dory2Quant::from_lookup` still parses `bf16|q8_0|q4_1`;
  `LUNATIC_DORY_QUANT=bf16|q8_0|q4_1` on a `Native` engine (imported NVFP4
  cache) is an error naming the two allowed choices.
- W8A8 (`OP 16/17`) stays `Q8_0`-only: `use_w8a8` requires every matrix in the
  part to be `Wfmt::Q8_0`, which the per-part `Proj` already gives.
- `dory2_memory_bytes_quant`: NVFP4 weights are counted from the sidecar entry
  sizes (or the `Dory2HfBudget` figure from `info`), not from a `Dory2Quant`
  formula.

### 3. CLI, serve, catalog, docs

- `crates/serve/src/lib.rs`, macOS block, before the GGUF open:
  `if model.is_dir() && model::dory2_hf::is_dory2_hf_dir(model)` → build/get
  `(g, sc)` with `open_or_build_dory2_hf_cache(model, bf16)`, tokenizer from
  `Tokenizer::from_hf_dir(model)`, and fall into the existing `arch == "dory2"`
  branch. Which quant a directory gets:

  | Invocation (directory input) | Cache | Engine quant |
  |---|---|---|
  | no flag, no `LUNATIC_DORY_QUANT` | native | `Native` |
  | `--bf16` | bf16 | `Bf16` |
  | `--quant bf16` | bf16 | `Bf16` |
  | `--quant native` / `LUNATIC_DORY_QUANT=native` | native | `Native` |
  | `--quant q8_0` / `q4_1` | error | — |

  `Dory2Quant::from_lookup` gains the `native` spelling and a default that
  depends on the input: `Native` when the model is a directory, `Bf16` for a
  GGUF file (so the existing `serve model.gguf` behaviour is untouched). The
  error for `q8_0`/`q4_1` on a directory names the allowed choices: `--bf16`
  (or `--quant bf16`) and `native` / omit. `--bf16` still wins over
  `LUNATIC_DORY_QUANT` and `--quant bf16`, as it does today.
- `crates/cli/src/main.rs` `info`: a `model.is_dir() && is_dory2_hf_dir` branch
  printing the existing `dory2_info` shape with the HF weight figure.
- `crates/cli/src/catalog.rs`: add a `BF16 → NVFP4 (mixed)` entry for
  `dory2-4b` (≈3.3 GiB weights, `APPLE_ONLY_HW`), keep the existing BF16 row.
  `probe.rs` needs no logic change but its catalog-parity test must pass.
- `recipes/dory2-4b/`: add the NVFP4 download + serve commands and the two
  caveats (no FP4 MMA, `ffn_down` not sparse). `AGENTS.md` Dory section: one
  paragraph, same caveats.

### 4. Caching and correctness of the cache

A stale or partial cache must never be used: fingerprint mismatch or a failed
`Sidecar::open` rebuilds. The importer reads shards through
`model::safetensors::Safetensors::open_dir` and `advise_dontneed_except` after
each shard's tensors are converted, so peak host memory stays near one
matrix, not the whole checkpoint.

## Verification

1. **Toy NVFP4 round trip (default suite, no downloads).** Extend `dory2.rs`'s
   toy writer with a toy HF directory: `config.json` (`model_type: "dory2"`,
   the toy layer pattern) plus a safetensors file whose matrices carry NVFP4,
   MXFP8 and BF16 tensors (the smallest sizes the engine accepts, width 128
   for the NVFP4 toy, attention head 16, GDP 2×8 keys / 24×4 values). Quantize the toy BF16
   weights with a test-only ModelOpt packer and decode them in the test with
   an independent decoder written from the format description. Then:
   - the importer's sidecar NVFP4 values decode to the same f32 as the
     reference decoder, and the MXFP8 → Q8_0 path is within 1e-2 relative;
   - `Dory2Config::from_gguf` on the synthetic GGUF equals the config derived
     from the toy `config.json` (including the `layer_pattern` derived from
     tensor names matching the toy pattern);
   - `--bf16` import + the existing CPU reference produces the logits the
     NVFP4 import must match in the GPU test below.
2. **Metal parity (existing dory2 GPU tests, run when a GPU is present).**
   Toy NVFP4 import, engine with `Dory2Quant::Native`, logits compared with
   that of the `--bf16` import on the same toy weights: max abs diff under a
   tolerance set from the BF16 rounding of the oracle (a few 1e-3 on logits).
   The NVFP4 toy needs a width that is a multiple of 64 (e.g. 128); the
   existing width-96 toy is not usable with NVFP4 blocks. The per-tensor scale
   may be applied per weight or to the accumulator (`gemv_nvfp4_id.metal`'s
   rounding) — both are in range; the test states which one it pins;
   greedy tokens identical at `K` 1–4; chunked prefill then decode; reverse
   loop counts; mixed-format `Proj` sets exercised (at least one fused group
   split into NVFP4 + Q8 parts, and one NVFP4 + BF16).
3. **Real checkpoint (`#[ignore]`, `DORY2_NVFP4_DIR`).** Greedy tokens of the
   NVFP4 import against the BF16 GGUF at `K` 2 and 4 on the same prompt, with
   the near-tie margin rule the existing llama.cpp fixtures use; report the
   match rate. Compare tokens with the CUDA/oracle reference only via the
   existing recorded fixtures, not by running a second engine.
4. **Cache.** A second open does not rebuild (assert mtime unchanged); a
   `config.json` edit triggers a rebuild; `--bf16` and default caches are
   distinct files.
5. **CLI/serve.** `info` on the directory prints the HF weight figure; `serve`
   answers `/v1/models`, one chat turn with `num_loops` 1–4 and one with
   thinking off; `--quant q8_0` on the directory exits with the error.
6. **No regression.** The full existing Dory 2 tests (GGUF BF16, on-load
   `q8_0`/`q4_1`, BurstEdit, anchors) pass unchanged.

## Size and delivery

A project-sized change, two pull requests to `lunaroute/lunatic-local`:

1. Importer + `--bf16` cache + CLI/`info`/catalog + checks 1, 4, 5 — the model
   loads and runs through the existing BF16 engine path.
2. `Wfmt::Nvfp4` (Metal decode, per-tensor scale, mixed-`Proj` sets) +
   `Dory2Quant::Native` + checks 2, 3, 6, plus measured prefill and decode
   speed at `K` 1–4 next to the BF16 GGUF and `--quant q8_0`.

## Left to the builder

- Exact index math for `y_off` in OP 12/13/17 epilogues; whether `scales` goes
  in `MmPush` or a small device buffer (push constants preferred).
- The f32 decode of `weight_scale` bytes in `d2_unpack_w8_f32`: copy the
  `gemv_nvfp4_id.metal` helpers rather than re-deriving them; confirm
  bit-identity with `quant::dequant_row(Canonical::Nvfp4, ..)` on a toy row.
- Whether the conditioning set is written BF16 or F32 in the synthetic GGUF
  (file size vs no change).
- The `--bf16` tolerance for check 2, set from the observed spread and stated
  in the test.
- Whether the NVFP4 `ffn_down` non-sparse path is slow enough to justify a
  later transposed Q8_0 sparse copy; not in this change.
- Which existing `catalog` quant row shape fits the new NVFP4 entry.

## Appendix A — HF → GGUF tensor names

Global:

| HF | GGUF | dims (in → out) |
|---|---|---|
| `model.embed_tokens.weight` | `token_embd.weight` | 3072 → 131072 |
| `model.norm_f.weight` | `output_norm.weight` | 3072 |
| `lm_head.weight` | `output.weight` | 3072 → 131072 |
| `model.loop_conditioner.mlp.0.weight` (+ `.bias`) | `loop_cond_up.weight` (+ `.bias`) | 512 → 256 |
| `model.loop_conditioner.mlp.2.weight` (+ `.bias`) | `loop_cond_down.weight` (+ `.bias`) | 256 → 256 |
| `model.loop_seam.entry_norm.weight` | `loop_entry_norm.weight` | 3072 |
| `model.loop_seam.{entry_gamma,entry_beta,exit_gate,input_mix}.weight` (+ `.bias`) | `loop_{entry_gamma,entry_beta,exit_gate,input_mix}.weight` (+ `.bias`) | 256 → 3072 |
| `model.state_update.proj.weight` (+ `.bias`) | `state_update.weight` (+ `.bias`) | 3072 → 3072 |
| `model.state_update.base_alpha_raw` | `state_alpha.weight` | 3072 |

Per layer `p` (kind from the derived `layer_pattern`):

| Kind | HF | GGUF |
|---|---|---|
| all | `model.layers.p.norm.weight` | `blk.p.attn_norm.weight` |
| Attn `*` | `mixer.{q,k,v}_proj.weight` | `blk.p.attn_{q,k,v}.weight` (3072→3072, →1024, →1024) |
| Attn `*` | `mixer.o_proj.weight` | `blk.p.attn_output.weight` (3072→3072) |
| Mlp `-` | `mixer.up_proj.weight`, `mixer.down_proj.weight` | `blk.p.ffn_up.weight` (3072→12288), `blk.p.ffn_down.weight` (12288→3072) |
| Gdp `M` | `mixer.{q,k,v}_proj.weight` | `blk.p.attn_{q,k,v}.weight` (3072→512, →1536, →9216) |
| Gdp `M` | `mixer.z_proj.weight` | `blk.p.attn_gate.weight` (3072→3072) |
| Gdp `M` | `mixer.out_proj.weight` | `blk.p.ssm_out.weight` (3072→3072) |
| Gdp `M` | `mixer.a_proj.weight`, `mixer.b_proj.weight` | `blk.p.ssm_alpha.weight` (3072→96), `blk.p.ssm_beta.weight` (3072→288) |
| Gdp `M` | `mixer.A_log`, `mixer.dt_bias` | `blk.p.ssm_a`, `blk.p.ssm_dt.bias` (96) |
| Gdp `M` | `mixer.conv1d.weight` `[11264, 1, 4]` | `blk.p.ssm_conv1d.weight` `[4, 11264]` |
| Gdp `M` | `mixer.norm.weight` | `blk.p.ssm_norm.weight` (3072) |
| `p ≥ n_input` | `loop_conditioning.{gamma_head,beta_head,gate_head}.weight` (+ `.bias`) | `blk.p.loop_{gamma,beta,gate}.weight` (+ `.bias`) (256→3072) |
| `p ≥ n_input` | `loop_conditioning.adapter_gate.weight` (+ `.bias`) | `blk.p.loop_adapter_gate.weight` (+ `.bias`) (256→256) |
| `p ≥ n_input` | `loop_conditioning.down_proj.weight` | `blk.p.loop_adapter_down.weight` (3072→256) |
| `p ≥ n_input` | `loop_conditioning.up_proj.weight` | `blk.p.loop_adapter_up.weight` (256→3072) |

`layer_pattern` is not in `config.json`; derive one character per layer from
the layer's tensor names (`mixer.a_proj` or `mixer.A_log` → `M`,
`mixer.o_proj` → `*`, `mixer.up_proj` → `-`), and fail if a layer has none or
more than one.

## Appendix B — GGUF metadata from `config.json`

| GGUF key | source |
|---|---|
| `general.architecture` | `"dory2"` |
| `dory2.block_count` | `num_hidden_layers` |
| `dory2.context_length` | `max_position_embeddings` |
| `dory2.embedding_length` | `hidden_size` |
| `dory2.feed_forward_length` | `intermediate_size` |
| `dory2.attention.head_count` / `head_count_kv` | `num_attention_heads` / `num_key_value_heads` |
| `dory2.attention.key_length` / `value_length` | `head_dim` / `head_dim` |
| `dory2.attention.layer_norm_rms_epsilon` | `rms_norm_eps` |
| `dory2.input_layer_count` / `recurrent_layer_count` / `output_layer_count` | `n_input_layers` / `n_recurrent_layers` / `n_output_layers` |
| `dory2.num_loops` | `n_recurrent_loops` |
| `dory2.layer_pattern` | derived (Appendix A) |
| `dory2.recurrent_kv_cache_mode` | `recurrent_kv_cache_mode` |
| `dory2.loop_conditioning.hidden_size` / `max_loops` | `loop_conditioning_hidden_size` / `loop_conditioning_max_loops` |
| `dory2.loop_adapter_rank` | `loop_adapter_rank` |
| `dory2.loop_input_mixing` | `loop_input_mixing` |
| `dory2.ssm.conv_kernel` | `linear_conv_kernel_dim` |
| `dory2.ssm.inner_size` | `linear_num_value_heads * linear_value_head_dim` (3072) |
| `dory2.ssm.state_size` | `linear_key_head_dim` (64) |
| `dory2.ssm.time_step_rank` | `linear_num_value_heads` (96) |
| `dory2.ssm.group_count` | `linear_num_key_heads` (8) |
| `dory2.ssm.householder_count` | `linear_num_householder` (3) |
| `tokenizer.ggml.tokens` | `tokenizer.json` vocab (+ `added_tokens`) |
| `tokenizer.ggml.eos_token_id` | `eos_token_id` (11) |
| `lunatic.hf_fingerprint` | cache fingerprint hex |

Every value above was checked against the official BF16 GGUF's metadata
(49 KV pairs) and against the NVFP4 directory's `config.json`.
