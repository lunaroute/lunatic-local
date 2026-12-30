# External MTP donor for dense Qwen3.5/3.8 on Vulkan — design (2026-12-28)

## Intent

Make the Linux Vulkan `qwen35` engine load an MTP head from an external donor GGUF when the trunk
GGUF has no inline `blk.N.nextn.*` block — specifically `ggml-org/Qwen3.8-27B-GGUF`'s
`mtp-Qwen3.8-27B-Q8_0.gguf` next to `Qwen3.8-27B-NVFP4.gguf` — so the 27B stops running plain
`M=1` at 5.3 tok/s and gets lossless MTP speculative decoding. CUDA already does this
(`discover_qwen35_external_mtp` + `load_mtp_block`); Qwen4's Vulkan engine already does it for its
own donors. This mirrors the CUDA behaviour for the Vulkan `qwen35` engine.

## What exists / what is missing

- **Donor shape**: `mtp-Qwen3.8-27B-Q8_0.gguf` holds a mini-Qwen35 block under `blk.64.*` (same
  tensor names the engine already reads for inline MTP: `nextn.{enorm,hnorm,eh_proj,
  shared_head_norm}`, `attn_{norm,q,k,v,q_norm,k_norm,output}`, `post_attention_norm`,
  `ffn_{gate,up,down}`), plus unused `token_embd`/`output`/`output_norm` (Q8_0).
- **Vulkan engine** (`crates/model/src/qwen35_gpu.rs`): `build()` sets
  `has_mtp = load_mtp && cfg.has_mtp_block() && sc.tensor("blk.{n_layer}.nextn.eh_proj.weight")`
  and loads the block from `(g, sc, n_layer)`. Everything downstream (`m_cap`, MTP KV layer, state
  slots, MTP graphs, draft LM head from the **trunk**'s output weight via
  `upload_mtp_lm_head_q4k`) keys off `has_mtp` and needs no change.
- **Serve** (`crates/serve/src/lib.rs`, Vulkan `qwen35` branch): automatic `mtp_nd = 1` only when
  `cfg.has_mtp_block()` (inline), so the 27B gets `mtp_nd = 0` even with the donor present.
- **Discovery rule** (CUDA): candidate `*mtp*.gguf` files in the model's directory and `MTP/`,
  accepted when the header has `blk.{i}.nextn.eh_proj.weight` with dims `[2·e, e]`.

## Approaches

1. **(picked) Mirror CUDA in the Vulkan engine, default-on**: discover a donor in `build()` when
   `load_mtp &&` no inline block, load the block from the donor, and let serve's automatic mode see
   a discoverable donor. Any donor failure logs a warning and falls back to plain `M=1`.
2. Opt-in only (`--n-draft 1` required): smaller behaviour change, but leaves the 27B slow for
   anyone who just runs `serve model.gguf` even though they downloaded the donor.
3. Duplicate the CUDA loader at the serve layer: rejected — the block loading lives in the engine.

## Decisions

- **Discovery**: `find_qwen35_mtp_block(g, embd) -> Option<usize>` and
  `discover_qwen35_external_mtp(model_path, embd) -> Option<PathBuf>` in `crates/model/src/qwen35.rs`
  (header-only `Gguf::open_header_only` checks; candidates `*mtp*.gguf` in the model dir and `MTP/`,
  skipping the model itself and `.lunatic-*`). CUDA keeps its own copy untouched.
- **Loading**: in `Qwen35Gpu::build`, when `load_mtp` and the trunk has no inline block, open the
  donor with `weight_image::open` (reuses/builds its `.qsc`), and upload only the donor's
  `blk.{mi}.*` tensors via the existing `DenseW::upload` / `dequant_gguf_f32` / `upload_f32`; the
  MTP FFN is built as `Q35FfnW::Dense` from `ffn_{gate,up,down}.weight` (MoE MTP donors are not
  supported on Vulkan — clear error, serve falls back). Trunk `output.weight`/draft head unchanged;
  `i_shared_head_norm` falls back to the trunk `i_output_norm` when the donor lacks it.
- **Failure policy**: any error while opening/loading a donor (missing tensor, allocation over the
  heap, MoE donor) prints one `lunatic-local:` warning and continues with `has_mtp = false` (the
  same fallback the Vulkan branch already uses for an auto-discovered DFlash that fails to open).
  An explicitly requested donor that cannot load does not abort `serve`.
- **Serve**: automatic (`--n-draft` unset) enables `mtp_nd = 1` when the trunk has an inline block
  **or** a donor is discoverable; keeps the dense-`IQ4_XS` `M=1` default; `--no-draft` opts out;
  `--n-draft N` still sets the draft depth.
- **Default-on is provisional**: measurement decides. If MTP-2 is neutral on the 27B NVFP4 on this
  DRAM-bound Arc (as the 9B's inline MTP turned out to be), automatic mode is flipped to opt-in
  (`--n-draft 1` only) and the docs say so.
- **Memory**: only the donor's block tensors go to VRAM (`0.42 GiB` Q8_0 for the 27B donor — measured,
  the estimate above was high; the `65,536`-row Q4_K draft LM head copy adds `0.18 GiB`); the
  donor's 2.5 GiB `token_embd`/`output` are never uploaded. 18.53 + ~0.6 GiB + 1 KV layer vs the
  23.16 GiB heap.
- **Non-goals**: CUDA/TP changes, MoE MTP donors, DFlash changes, 9B/4B behaviour (no sibling donor →
  identical code path), model-agnostic `--mtp` flag.

## Verification

1. Unit tests (`crates/model/src/qwen35.rs`): `find_qwen35_mtp_block` picks `blk.64` for a synthetic
   `[2·e, e]` block and rejects wrong dims; `discover_qwen35_external_mtp` finds a matching
   `mtp-*.gguf` sibling, ignores the model itself / non-matching names / wrong-embd donors.
2. Real 27B NVFP4 + donor on the Arc: load with donor, greedy text identical to `--no-draft`
   (MTP verifies against trunk logits), decode speedup measured (≥ 1.3× expected for M=2); the
   decode numbers and the default decision recorded in the docs.
3. Fallback path: a directory with a bogus `mtp-*.gguf` (wrong dims or truncated) loads plain
   `M=1` with a warning, no error.
4. Suites: `cargo test -p model --lib`, `-p lunatic-local --lib`, `-p model --test nemotron_pee_ops`
   green; docs (recipe, BENCHMARKS, AGENTS) updated with the measured numbers.
