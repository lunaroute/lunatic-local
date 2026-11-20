# M1 — Load and Speak the Model: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn a Qwen `.gguf` into a validated sidecar cache plus per-format decode kernels that match `llama.cpp`'s numbers block for block, with a tokenizer and chat template that reproduce llama.cpp's output exactly.

**Architecture:** A Cargo workspace. `gguf` mmaps and indexes the source; `quant` decodes every ggml type to canonical block layouts, changing layout only and never values; `sidecar` writes and reads the repacked cache; `vk` owns the Vulkan device and compute harness; `kernels` holds the GLSL and its pipeline wrappers; `qwen` is the binary. No model graph, no server — those are later plans.

**Tech Stack:** Rust 1.100, `ash` 0.38, `glslc` (shaderc 2026.4), `memmap2`, `bytemuck`, `half`, `minijinja`, `serde_json`, `sha2`, `tempfile`, `fancy-regex`, `libc` (for `posix_fadvise`).

**Spec:** `docs/superpowers/specs/2026-11-19-local-qwen-server-design.md`

## Global Constraints

- Weight **values never change**, in any format, at any stage. Layout changes only. No re-quantization anywhere.
- Sidecar is a cache: missing, stale, or corrupt means rebuild, never an error and never authoritative.
- `maxStorageBufferRange` = 4095 MiB: one Vulkan buffer per tensor, never one large buffer.
- Sidecar `align = max(4096, minImportedHostPointerAlignment, 128)`; both values recorded in the header.
- Canonical formats: `L4T, Q4K, Q5K, Q6K, Q3S, Q3X, Q2S, Q2K3K, Q8, F16, F32`.
- Tests must run without the 27B model present. Integration tests that need it are `#[ignore]`d and named `*_real_model`.
- GEMV tolerance: max absolute error ≤ 6e-3 per element against the CPU reference, recorded per canonical format in the test.
- Binary target < 10 MB stripped. No Python, no CUDA.
- Reference model: `models/Qwen3.8-27B-UD-IQ4_XS.gguf` (65 blocks, hidden 5120, 12 ggml types).

## Review Focus

- **A GGUF with an unknown ggml type** (e.g. MXFP4 in some other Qwen): must fail with a message naming the type and tensor, never a panic or silently wrong output.
- **A truncated or half-written sidecar** (process killed mid-build): must be detected and rebuilt, never read as valid.
- **Sidecar on a filesystem where `mtime` is coarse or absent**: freshness must fall back to size+inode rather than looping rebuilds.
- **`--ctx` or `--slots` beyond the budget**: must warn and proceed (the GTT limit is soft), never refuse or die at load.
- **Streaming detok across a chunk boundary mid-UTF-8**: must emit no replacement characters.

---

### Task 1: Workspace and GGUF parser

**Files:**
- Create: `Cargo.toml` (workspace), `crates/gguf/Cargo.toml`, `crates/gguf/src/lib.rs`, `crates/gguf/src/meta.rs`, `crates/gguf/src/vocab.rs`
- Delete/replace: existing single crate becomes `crates/cli/`
- Test: `crates/gguf/tests/parse.rs`

**Interfaces:**
- Consumes: nothing.
- Produces: `Gguf::open(path: &Path) -> anyhow::Result<Gguf>`, `Gguf { pub meta: Meta, pub tensors: Vec<TensorInfo>, pub vocab: Vocab, pub path: PathBuf }`, `Gguf::tensor_bytes(&self, name: &str) -> anyhow::Result<&[u8]>`, `TensorInfo { name: String, dims: Vec<u64>, ty: GgmlType, offset: u64, nbytes: u64 }`, `Meta::get_u32(&str) -> Option<u32>`, `Meta::get_str(&str) -> Option<&str>`, `Vocab { tokens: Vec<String>, scores: Vec<f32>, merges: Vec<String>, bos: u32, eos: u32 }`.

- [ ] **Step 1: Write the failing test**

```rust
// crates/gguf/tests/parse.rs
#[test]
fn parses_real_model_metadata() {
    let path = std::path::Path::new("../../models/Qwen3.8-27B-UD-IQ4_XS.gguf");
    if !path.exists() { return; }              // skipped without the model
    let g = gguf::Gguf::open(path).unwrap();
    assert_eq!(g.meta.get_str("general.architecture"), Some("qwen35"));
    assert_eq!(g.meta.get_u32("qwen35.block_count"), Some(65));
    assert_eq!(g.meta.get_u32("qwen35.embedding_length"), Some(5120));
    assert_eq!(g.tensors.len(), 866);
    assert_eq!(g.vocab.tokens.len(), 248320);
    assert_eq!(g.vocab.bos, 248044);
    assert_eq!(g.tensor_bytes("blk.0.ssm_norm.weight").unwrap().len(), 128 * 4);
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test -p gguf --test parse`
Expected: FAIL — `no such crate`.

- [ ] **Step 3: Implement the parser**

`Gguf::open` mmaps the file and walks the header: magic `GGUF`, version 3, metadata KV pairs (types B/b/H/h/I/i/f/?/string/array/Q/q/d), tensor infos (name, n_dims, dims, type, offset). `tensor_bytes` slices the mmap at `data_start + offset`. Reject a version it does not understand with a clear error.

- [ ] **Step 4: Run test to verify it passes**

Run: `cargo test -p gguf --test parse`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add Cargo.toml crates/gguf
git commit -m "feat(gguf): mmap parser for metadata, tensor index and vocab"
```

---

### Task 2: ggml type table and canonical mapping

**Files:**
- Create: `crates/quant/src/lib.rs`, `crates/quant/src/types.rs`, `crates/quant/src/canonical.rs`
- Test: `crates/quant/tests/canonical.rs`

**Interfaces:**
- Consumes: `gguf::TensorInfo`.
- Produces: `GgmlType` (variants `F32, F16, Q8_0, Q4K, Q5K, Q6K, Q2K, Q3K, Iq2Xs, Iq2S, Iq3Xxs, Iq3S, Iq4Nl, Iq4Xs`) with `from_u32(u32) -> Option<GgmlType>`, `block_elems(&self) -> u64`, `type_size(&self) -> u64`, `name(&self) -> &'static str`; `Canonical` enum with `from_ggml(GgmlType) -> Option<Canonical>`, `block_elems() -> u64`, `block_bytes() -> u64`, `is_fusible() -> bool`; `fn type_histogram(tensors: &[TensorInfo]) -> BTreeMap<GgmlType, u64>` returning bytes per type.

- [ ] **Step 1: Write the failing test**

```rust
#[test]
fn maps_every_type_in_the_real_model() {
    let g = gguf::Gguf::open("../../models/Qwen3.8-27B-UD-IQ4_XS.gguf").unwrap();
    let hist = quant::type_histogram(&g.tensors);
    assert_eq!(hist.len(), 12);                                  // 12 ggml types used
    assert_eq!(*hist.get(&quant::GgmlType::Iq4Xs).unwrap() / 1_000_000, 8060); // ±few MB
    for t in &g.tensors {
        assert!(quant::Canonical::from_ggml(t.ty).is_some(), "unmapped {:?}", t.ty);
    }
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test -p quant --test canonical`
Expected: FAIL — `quant::GgmlType` not found.

- [ ] **Step 3: Implement the table**

Enumerate the ggml type ids 0–30 with block element counts and byte sizes from `ggml.h`. Map: IQ4_XS/IQ4_NL → `L4T`; Q4_K → `Q4K`; Q5_K → `Q5K`; Q6_K → `Q6K`; IQ3_S → `Q3S`; IQ3_XXS → `Q3X`; IQ2_S/IQ2_XS → `Q2S`; Q2_K/Q3_K → `Q2K3K`; Q8_0 → `Q8`; F16 → `F16`; F32 → `F32`; **anything else → `None`**. Add this second test, which pins the Review Focus case:

```rust
#[test]
fn unmapped_type_is_none_not_a_guess() {
    assert_eq!(quant::GgmlType::from_u32(39), None);   // MXFP4 and friends
    assert_eq!(quant::GgmlType::from_u32(9999), None);
}
```

(The user-facing half of this Review Focus case — an error naming both the tensor and
the type — is tested in Task 4, where `sidecar::build` exists.)

- [ ] **Step 4: Run test to verify it passes**

Run: `cargo test -p quant --test canonical`
Expected: PASS, histogram byte counts within 1 %.

- [ ] **Step 5: Commit**

```bash
git add crates/quant
git commit -m "feat(quant): ggml type table and canonical format mapping"
```

---

### Task 3: Exact decoders, proven by golden fixtures from ggml

**Files:**
- Create: `crates/quant/src/dequant.rs`, `crates/quant/tests/dequant_golden.rs`, `tools/ggml_fixtures/main.c`, `tools/ggml_fixtures/build.sh`
- Create: `crates/quant/tests/fixtures/*.bin` (checked in, small)

**Interfaces:**
- Consumes: `Canonical`, `GgmlType`.
- Produces: `quant::dequant_block(c: Canonical, src: &[u8], out: &mut [f32])` dequantizing exactly `c.block_elems()` values; `quant::dequant_row(c: Canonical, src: &[u8], out: &mut [f32])` for whole rows; and `quant::gemv_ref(c: Canonical, codes: &[u8], params: &[u8], rows: u64, k: u64, x: &[f32]) -> Vec<f32>` — the CPU reference Tasks 8–10 compare against. It takes byte slices, so it carries no sidecar dependency.

- [ ] **Step 1: Write the fixture generator**

```c
// tools/ggml_fixtures/main.c — links llama.cpp's ggml, dumps dequantized blocks
// usage: ggml_fixtures <type-id> <out.bin>
// layout: "QGFIX" | u8 canonical_id | u32 n_blocks | raw source blocks
//         | n_blocks * block_elems f32 of ggml's dequantize_row output
```

Uses `ggml_get_type_traits(t)->dequantize_row`. Build with `gcc -I ../../llama.cpp/ggml/include -I ../../llama.cpp/ggml/src main.c ...`; commit the resulting `.bin` files (one per type, ≤ 32 KB each) so CI needs no C toolchain.

- [ ] **Step 2: Write the failing test**

```rust
#[test]
fn decoders_match_ggml_bit_exactly() {
    for (canon, bytes) in fixtures() {                       // one committed .bin per type
        assert_eq!(&bytes[0..5], b"QGFIX");
        let n_blocks = u32::from_le_bytes(bytes[6..10].try_into().unwrap()) as usize;
        let bb = canon.block_bytes() as usize;
        let raw = &bytes[10..10 + n_blocks * bb];
        let expected: Vec<f32> =
            bytemuck::pod_collect_to_vec(&bytes[10 + n_blocks * bb..]);
        assert_eq!(expected.len(), n_blocks * canon.block_elems() as usize);

        let mut got = vec![0f32; expected.len()];
        quant::dequant_row(canon, raw, &mut got);
        for (a, b) in got.iter().zip(&expected) {
            assert_eq!(a.to_bits(), b.to_bits(), "{canon:?} mismatch {a} vs {b}");
        }
    }
}
```

- [ ] **Step 3: Run test to verify it fails**

Run: `cargo test -p quant --test dequant_golden`
Expected: FAIL — `dequant_row` not found.

- [ ] **Step 4: Implement decoders**

One function per canonical format, written against the source layout documented in `ggml-common.h` (e.g. `L4T`: `d`, `scales_h`, `scales_l`, `qs`, table `{-127,…,113}`; `Q4K`: `d`, `dmin`, 6-bit scales **and mins**, `qs`). Bit-exact means reproduce ggml's arithmetic order, including its use of `float` intermediates.

- [ ] **Step 5: Run test to verify it passes**

Run: `cargo test -p quant --test dequant_golden`
Expected: PASS, all 12 formats bit-exact.

- [ ] **Step 6: Commit**

```bash
git add crates/quant tools/ggml_fixtures
git commit -m "feat(quant): bit-exact decoders for all 12 ggml types, proven against ggml fixtures"
```

---

### Task 4: Sidecar writer

**Files:**
- Create: `crates/sidecar/src/lib.rs`, `crates/sidecar/src/header.rs`, `crates/sidecar/src/write.rs`
- Test: `crates/sidecar/tests/roundtrip.rs`

**Interfaces:**
- Consumes: `gguf::Gguf`, `quant::{Canonical, GgmlType}`.
- Produces: `SidecarHeader { magic: [u8;8], version: u32, align: u64, src_size: u64, src_mtime_ns: u128, src_inode: u64, src_sha256: [u8;32], hparams_fp: [u8;32], tensors: Vec<Entry> }`, `Entry { name: String, canonical: Canonical, dims: Vec<u64>, rows: u64, codes_off: u64, params_off: u64, codes_len: u64, params_len: u64 }`, `sidecar::build(g: &Gguf, out: &Path, align: u64) -> anyhow::Result<SidecarHeader>`.

- [ ] **Step 1: Write the failing test**

```rust
#[test]
fn writes_two_streams_with_import_safe_alignment() {
    let tmp = tempdir();
    let h = sidecar::build(&synthetic_gguf(), &tmp.join("s.qsc"), 4096).unwrap();
    assert_eq!(h.magic, *b"QWENSIDE");
    for e in &h.tensors {
        assert_eq!(e.codes_off % 4096, 0);
        assert_eq!(e.params_off % 4096, 0);
    }
    // fusible tensors are physically adjacent and row-contiguous
    let (q, k) = (find(&h.tensors, "blk.3.attn_q"), find(&h.tensors, "blk.3.attn_k"));
    assert_eq!(q.codes_off + q.codes_len, k.codes_off);
}

#[test]
fn unknown_tensor_type_names_the_tensor_and_type() {
    let err = sidecar::build(&gguf_with_one_mxfp4_tensor(), &tmp("s.qsc"), 4096)
        .unwrap_err().to_string();
    assert!(err.contains("blk.0.ffn_up"), "must name the tensor: {err}");
    assert!(err.contains("MXFP4") || err.contains("39"), "must name the type: {err}");
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test -p sidecar --test roundtrip`
Expected: FAIL — `build` not found.

- [ ] **Step 3: Implement the writer**

Write to `<out>.tmp`, then `rename`. Per tensor: codes stream (`qs`/low bits, row-aligned) then params stream (`d`, scales, mins). Concatenate `attn_q|attn_k|attn_v` and `ffn_gate|ffn_up` per block in row order so a fused GEMV reads one contiguous range. Compute SHA-256 while streaming; `posix_fadvise(DONTNEED)` the source after the pass.

- [ ] **Step 4: Run test to verify it passes**

Run: `cargo test -p sidecar --test roundtrip`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add crates/sidecar
git commit -m "feat(sidecar): writer with import-safe alignment and fused matrix ranges"
```

---

### Task 5: Sidecar reader and freshness

**Files:**
- Create: `crates/sidecar/src/read.rs`
- Test: `crates/sidecar/tests/freshness.rs`

**Interfaces:**
- Consumes: Task 4's header.
- Produces: `Sidecar::open(path: &Path) -> anyhow::Result<Sidecar>`, `Sidecar::header(&self) -> &SidecarHeader`, `Sidecar::tensor(&self, name: &str) -> Option<&Entry>`, `Sidecar::codes(&self, e: &Entry) -> &[u8]`, `Sidecar::params(&self, e: &Entry) -> &[u8]`, `Sidecar::needs_rebuild(&self, g: &Gguf) -> bool`.

- [ ] **Step 1: Write the failing tests**

```rust
#[test]
fn rebuild_on_mtime_change_but_not_on_sha() {
    let (src, sc) = build_pair();
    assert!(!sc.needs_rebuild(&src));
    touch_mtime(&src);                       // content unchanged
    assert!(sc.needs_rebuild(&src));         // mtime is the trigger
}

#[test]
fn truncated_sidecar_is_detected() {
    let (_, sc) = build_pair();
    truncate_last(sc.path(), 4096);
    assert!(sidecar::Sidecar::open(sc.path()).is_err());
}

#[test]
fn forced_stale_mtime_does_not_cause_a_rebuild_loop() {
    let (src, sc) = build_pair();
    overwrite_keeping_mtime(&src);                  // size changes, mtime forced back
    assert!(sc.needs_rebuild(&src));                // size/inode still catch it
    let rebuilt = rebuild(&src);
    assert!(!rebuilt.needs_rebuild(&src));          // exactly one rebuild, no loop
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test -p sidecar --test freshness`
Expected: FAIL — `needs_rebuild` not found.

- [ ] **Step 3: Implement reader + freshness**

Freshness compares size, `mtime_ns`, and inode only — never re-hashes. A header whose tensor table runs past EOF, or whose magic/version mismatches, is a hard error that callers turn into a rebuild.

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test -p sidecar --test freshness`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add crates/sidecar/src/read.rs crates/sidecar/tests/freshness.rs
git commit -m "feat(sidecar): reader with size+mtime+inode freshness and truncation detection"
```

---

### Task 6: `qwen` binary — build, info, budget

**Files:**
- Create: `crates/cli/src/main.rs`, `crates/cli/src/budget.rs`
- Test: `crates/cli/tests/budget.rs`, `crates/cli/tests/sidecar_real_model.rs` (`#[ignore]`)

**Interfaces:**
- Consumes: `gguf`, `sidecar`, `quant`.
- Produces: `qwen sidecar build <model.gguf>` (writes `<model>.qsc`, prints entry count and alignment), `qwen info <model.gguf>` (prints the budget table), `budget::report(&Meta, ctx: u32, slots: u32) -> Budget`, `Budget { rows: Vec<(String, u64)>, total_gib: f64, warn: bool }`.

- [ ] **Step 1: Write the failing tests**

```rust
#[test]
fn budget_matches_the_design_table() {
    let m = real_or_synthetic_meta();
    let b = budget::report(&m, 8192, 1);
    assert!((b.total_gib - 14.52).abs() < 0.1);
    assert!(!b.warn);
    assert!(budget::report(&m, 32768, 1).warn);      // over the soft limit: warn, not refuse
    assert!(budget::report(&m, 8192, 2).warn);
}

#[test]
#[ignore = "needs the 27B model"]
fn sidecar_build_real_model() {
    // build is ≤ 60 s, sidecar size within 2 % of source, warm open < 2 s
}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test -p cli`
Expected: FAIL — `budget::report` not found.

- [ ] **Step 3: Implement the CLI**

Wire clap-free argument parsing (2 subcommands, 6 flags) and print the table from Task 6's maths; `warn` is advisory text only. Auto-build the sidecar when `needs_rebuild` is true, after printing what it is about to do.

- [ ] **Step 4: Run tests, then the real-model check**

Run: `cargo test -p cli && cargo test -p cli -- --ignored --nocapture`
Expected: unit tests PASS; real-model test PASS with sidecar ≈ 14.3 GB and warm open < 2 s.

- [ ] **Step 5: Commit**

```bash
git add crates/cli
git commit -m "feat(cli): sidecar build, info and memory budget report"
```

---

### Task 7: Vulkan harness and bandwidth probe

**Files:**
- Create: `crates/vk/src/lib.rs`, `crates/vk/src/device.rs`, `crates/vk/src/pipe.rs`, `crates/vk/shaders/bw_read.comp`
- Move: `qwen-engine/src/vk.rs`, `qwen-engine/src/compute.rs` into `crates/vk/src/`
- Test: `crates/vk/tests/probe.rs` (`#[ignore]` — hardware)

**Interfaces:**
- Consumes: nothing.
- Produces: `Gpu::new() -> Result<Gpu>`, `Gpu::alloc(size: u64) -> Result<Buf>`, `Gpu::import(&self, ptr: *const u8, len: u64) -> Result<Buf>` (host-memory import, falling back per `ImportSupport`), `Gpu::new_pipe(spv, bufs, push, local_size, spec) -> Result<Pipe>`, `Gpu::run(&Pipe, push, groups, iters) -> Result<f64>`, `Gpu::min_import_align() -> u64`.

- [ ] **Step 1: Write the failing test**

```rust
#[test]
#[ignore = "requires the Arc B390"]
fn streaming_read_reaches_the_measured_ceiling() {
    let gpu = vk::Gpu::new().unwrap();
    let secs = vk::probe_bw(&gpu, 1 << 30, 1_048_576).unwrap();
    let gbs = (1u64 << 30) as f64 / secs / 1e9;
    assert!(gbs > 95.0, "got {gbs:.1} GB/s; expected ~100");
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test -p vk -- --ignored`
Expected: FAIL — `probe_bw` not found.

- [ ] **Step 3: Port and extend the harness**

Carry over the existing device/pipeline/dispatch code unchanged where possible; add `import` via `VK_EXT_external_memory_host` and `min_import_align()`, and log which path was taken at startup.

- [ ] **Step 4: Run test to verify it passes**

Run: `cargo test -p vk -- --ignored --nocapture`
Expected: PASS, ≥ 95 GB/s, import alignment printed.

- [ ] **Step 5: Commit**

```bash
git add crates/vk
git commit -m "feat(vk): compute harness with host-memory import and bandwidth probe"
```

---

### Task 8: `L4T` decode GEMV on real sidecar tensors

**Files:**
- Create: `crates/kernels/src/lib.rs`, `crates/kernels/src/gemv.rs`, `crates/kernels/shaders/gemv_l4t.comp`
- Move: `qwen-engine/shaders/gemv_iq4xs_v2.comp` (the measured 100 GB/s kernel)
- Test: `crates/kernels/tests/gemv_l4t.rs`

**Interfaces:**
- Consumes: `vk::{Gpu, Buf}`, `sidecar::{Sidecar, Entry}`.
- Produces: `kernels::gemv(gpu: &Gpu, sc: &Sidecar, name: &str, x: &[f32]) -> Result<Vec<f32>>` — dispatches the kernel for the entry's canonical format; `kernels::gemv_tol(c: Canonical) -> f32`.

- [ ] **Step 1: Write the failing test**

```rust
#[test]
#[ignore = "needs the 27B sidecar"]
fn l4t_gemv_matches_reference() {
    let (gpu, sc) = real_model();
    let x: Vec<f32> = (0..5120).map(|i| ((i as f32) * 0.37).sin() * 2.5).collect();
    let got = kernels::gemv(&gpu, &sc, "blk.0.attn_gate.weight", &x).unwrap();
    let e = sc.tensor("blk.0.attn_gate.weight").unwrap();
    let want = quant::gemv_ref(e.canonical, sc.codes(e), sc.params(e), e.rows, 5120, &x);
    let max = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    assert!(max <= kernels::gemv_tol(quant::Canonical::L4T), "max abs err {max}");
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test -p kernels -- --ignored`
Expected: FAIL — `kernels::gemv` not found.

- [ ] **Step 3: Wire the kernel to the sidecar**

Bind `codes` and `params` streams from the sidecar as separate buffers (one per tensor, under the 4095 MiB limit), pass the row count and stream offsets via push constants, keep the measured warp-per-row / `uvec4`-per-lane structure.

- [ ] **Step 4: Run test to verify it passes**

Run: `cargo test -p kernels -- --ignored --nocapture`
Expected: PASS within `gemv_tol(L4T)`.

- [ ] **Step 5: Commit**

```bash
git add crates/kernels
git commit -m "feat(kernels): L4T decode GEMV wired to sidecar streams"
```

---

### Task 9: K-quant and 8/16/32-bit decode GEMV

**Files:**
- Create: `crates/kernels/shaders/gemv_q4k.comp`, `gemv_q5k.comp`, `gemv_q6k.comp`, `gemv_q8.comp`, `gemv_f16.comp`
- Modify: `crates/kernels/src/gemv.rs` (dispatch table)
- Test: `crates/kernels/tests/gemv_formats.rs`

**Interfaces:**
- Consumes: Task 8's `kernels::gemv`.
- Produces: the same entry point, now covering `Q4K, Q5K, Q6K, Q8, F16, F32`; `gemv_tol` returns per-format values (recorded in this test).

- [ ] **Step 1: Write the failing test**

```rust
#[test]
#[ignore = "needs the 27B sidecar"]
fn every_large_tensor_format_matches_reference() {
    // one real tensor per format, chosen from the sidecar: this model is a dynamic
    // quant, so which tensor has which type is data, not something to hard-code
    for canon in [Canonical::Q4K, Canonical::Q5K, Canonical::Q6K,
                  Canonical::Q8, Canonical::F16, Canonical::F32] {
        let name = first_tensor_with(&sc, canon).unwrap();
        let max = max_abs_err(&sc, &name);
        assert!(max <= kernels::gemv_tol(canon), "{name} ({canon:?}): {max}");
    }
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test -p kernels --test gemv_formats -- --ignored`
Expected: FAIL — `gemv_tol` missing new variants.

- [ ] **Step 3: Implement the kernels**

Each keeps the decoders from Task 3 verbatim in structure, including mins (Q4K/Q5K) and per-16-group scales (Q6K). Reuse the `L4T` shell: parse the params stream, expand, dot.

- [ ] **Step 4: Run test to verify it passes**

Run: `cargo test -p kernels --test gemv_formats -- --ignored --nocapture`
Expected: PASS for every format, tolerances recorded per format.

- [ ] **Step 5: Commit**

```bash
git add crates/kernels
git commit -m "feat(kernels): decode GEMV for K-quant, Q8, F16 and F32"
```

---

### Task 10: Sub-4-bit decode GEMV (2.86 GB of the model)

**Files:**
- Create: `crates/kernels/shaders/gemv_iq3s.comp`, `gemv_iq3xxs.comp`, `gemv_iq2s.comp`, `gemv_q2k3k.comp`
- Modify: `crates/kernels/src/gemv.rs` (grid/sign-table loading)
- Test: `crates/kernels/tests/gemv_lowbit.rs`

**Interfaces:**
- Consumes: Task 8's entry point, Task 3's decoders.
- Produces: `Q3S, Q3X, Q2S, Q2K3K` in the dispatch table; the IQ grids loaded into shared memory once per workgroup.

- [ ] **Step 1: Write the failing test**

```rust
#[test]
#[ignore = "needs the 27B sidecar"]
fn low_bit_formats_match_reference() {
    for canon in [Canonical::Q3S, Canonical::Q3X, Canonical::Q2S, Canonical::Q2K3K] {
        let name = first_tensor_with(&sc, canon).unwrap();
        let max = max_abs_err(&sc, &name);
        assert!(max <= kernels::gemv_tol(canon), "{name} ({canon:?}): {max}");
    }
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test -p kernels --test gemv_lowbit -- --ignored`
Expected: FAIL — unsupported canonical format.

- [ ] **Step 3: Implement**

These are lookup-table formats (IQ grids + sign bits), so the kernel follows llama.cpp's `mul_mat_vec_iq3_*.comp` structure rather than the `L4T` shell. No F16 expansion: the sidecar keeps them at source precision.

- [ ] **Step 4: Run test to verify it passes**

Run: `cargo test -p kernels --test gemv_lowbit -- --ignored --nocapture`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add crates/kernels
git commit -m "feat(kernels): sub-4-bit decode GEMV for IQ2/IQ3/Q2_K/Q3_K"
```

---

### Task 11: Tokenizer and streaming detokenizer

**Files:**
- Create: `crates/tokenizer/src/lib.rs`, `crates/tokenizer/src/bpe.rs`, `crates/tokenizer/src/pretok.rs`, `crates/tokenizer/src/stream.rs`
- Test: `crates/tokenizer/tests/fixtures.rs`, `crates/tokenizer/tests/streaming.rs`, `crates/tokenizer/tests/fixtures/corpus.txt`

**Interfaces:**
- Consumes: `gguf::Vocab`.
- Produces: `Tokenizer::from_vocab(&Vocab) -> Tokenizer`, `Tokenizer::encode(&self, text: &str, add_bos: bool) -> Vec<u32>`, `Tokenizer::decode(&self, ids: &[u32]) -> String`, `Detokenizer::push(&mut self, ids: &[u32]) -> String` (holds back incomplete UTF-8 across calls).

- [ ] **Step 1: Generate the fixture corpus**

`tools/make_token_fixtures.sh` calls the running `llama-server`'s `/tokenize` on `corpus.txt` (code, CJK, emoji, tool-call JSON, CRLF, empty string, 4 KB of repeated text) and writes `fixtures/tokens.json`.

- [ ] **Step 2: Write the failing tests**

```rust
#[test]
fn encode_matches_llama_cpp_over_corpus() {
    let (tok, cases) = load();
    for c in cases {
        assert_eq!(tok.encode(&c.text, c.add_bos), c.ids, "input {:?}", c.text);
    }
}

#[test]
fn streaming_decode_never_emits_replacement_chars() {
    let (tok, _) = load();
    let mut d = tokenizer::Detokenizer::new(&tok);
    let ids = tok.encode("日本語テキスト🙂", false);
    let mut out = String::new();
    for chunk in ids.chunks(1) { out.push_str(&d.push(chunk)); }   // one token at a time
    assert_eq!(out, "日本語テキスト🙂");
    assert!(!out.contains('\u{FFFD}'));
}
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `cargo test -p tokenizer`
Expected: FAIL — `Tokenizer` not found.

- [ ] **Step 4: Implement BPE, the `qwen35` pre-tokenizer, and the streaming detokenizer**

Pre-tokenizer rules ported from llama.cpp's `unicode.cpp`/`qwen35` path using `fancy-regex` where lookbehind is required. Byte-level BPE with merges from the GGUF.

- [ ] **Step 5: Run tests to verify they pass**

Run: `cargo test -p tokenizer`
Expected: PASS, 100 % of corpus cases identical.

- [ ] **Step 6: Commit**

```bash
git add crates/tokenizer tools/make_token_fixtures.sh
git commit -m "feat(tokenizer): ggml-compatible BPE with streaming-safe detokenizer"
```

---

### Task 12: Chat template rendering

**Files:**
- Create: `crates/tokenizer/src/template.rs`
- Test: `crates/tokenizer/tests/template.rs`, `crates/tokenizer/tests/fixtures/templates.json`

**Interfaces:**
- Consumes: `gguf::Meta::get_str("tokenizer.chat_template")`.
- Produces: `Template::new(&str) -> Result<Template>`, `Template::render(&self, msgs: &[Msg], tools: &[Tool], thinking: bool) -> Result<String>`, `Msg { role: Role, content: String }`.

- [ ] **Step 1: Write the failing test**

```rust
#[test]
fn render_matches_llama_server() {
    let t = real_template();                       // from the GGUF
    let cases = fixture_cases();                    // generated via /apply-template
    for c in cases {
        assert_eq!(t.render(&c.msgs, &c.tools, c.thinking).unwrap(), c.expected);
    }
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test -p tokenizer --test template`
Expected: FAIL — `Template` not found.

- [ ] **Step 3: Implement with minijinja**

Register stubs so the vision branches never execute for text-only input, and expose `raise_exception`-style behaviour llama.cpp relies on. Fixtures come from `llama-server`'s `/apply-template` over system/tool/assistant/turn combinations.

- [ ] **Step 4: Run test to verify it passes**

Run: `cargo test -p tokenizer --test template`
Expected: PASS byte-identical for every fixture.

- [ ] **Step 5: Commit**

```bash
git add crates/tokenizer/src/template.rs crates/tokenizer/tests
git commit -m "feat(tokenizer): chat template rendering matching llama-server"
```

---

## M1 Exit Gate

- [ ] `cargo test --workspace` passes with no model present.
- [ ] `cargo test --workspace -- --ignored` passes with the 27B present.
- [ ] `qwen sidecar build models/Qwen3.8-27B-UD-IQ4_XS.gguf` completes in ≤ 60 s; the result opens warm in < 2 s.
- [ ] Every canonical format in the real model has a passing GEMV parity test.
- [ ] Tokenize and detokenize match llama.cpp on the corpus; template rendering matches byte for byte.
- [ ] `cargo build --release` binary is < 10 MB stripped.

M2 (the graph) gets its own plan once the numbers from Task 8–10 are known.
