# External MTP donor for dense Qwen3.5/3.8 on Vulkan — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The Linux Vulkan `qwen35` engine loads an MTP head from an external `mtp-*.gguf` donor when the trunk has no inline `blk.N.nextn.*` block, and `serve` enables it automatically (provisional on the measurement).

**Architecture:** Mirror CUDA's `discover_qwen35_external_mtp` + `load_mtp_block` in `crates/model/src/qwen35.rs` / `qwen35_gpu.rs`; the donor's `blk.{mi}.*` tensors replace `(g, sc, n_layer)` as the MTP source. Everything downstream already keys off `has_mtp`.

**Tech Stack:** Rust, Vulkan/ANV on Arc B390, `lunatic-local serve` + `/v1/completions`, `llama.cpp` Vulkan for the oracle.

**Spec:** `docs/superpowers/specs/2026-12-28-qwen35-external-mtp-vulkan-design.md`

## Global Constraints

- CUDA, Metal and DFlash paths untouched; MoE MTP donors out of scope (clear error → fallback).
- Donor failures never abort a load: one warning, continue with `has_mtp = false`.
- MTP must be lossless: greedy text with MTP on and `--no-draft` identical on the 27B NVFP4.
- Default-on only if the measurement shows a real speedup; otherwise opt-in (`--n-draft 1`).
- Assets on disk: `models/qwen3.8-27b-nvfp4/Qwen3.8-27B-NVFP4.gguf` + `mtp-Qwen3.8-27B-Q8_0.gguf`.

## Review Focus

- A donor with matching name but wrong dims / truncated header must be skipped silently and the model must still load plain `M=1`.
- The donor's `token_embd`/`output` (2.5 GiB) must not be uploaded to VRAM (only `blk.{mi}.*`).
- `i_shared_head_norm` absent in the donor → must fall back to the trunk `output_norm`, not crash.
- Two donors in the directory (one valid, one bogus) → the valid one is picked.
- The donor `.qsc` sidecar must be built/reused beside the donor (`weight_image::open`), not beside the trunk, and a read-only model dir must not break the load.

---

### Task 1: Discovery helpers + unit tests

**Files:**
- Modify: `crates/model/src/qwen35.rs` (new `pub fn find_qwen35_mtp_block`, `pub fn discover_qwen35_external_mtp`, `#[cfg(test)] mod tests`)
- Test: same file

**Interfaces:**
- Produces:
  - `pub fn find_qwen35_mtp_block(g: &Gguf, embd: u32) -> Option<usize>` — index `i` of a tensor `blk.{i}.nextn.eh_proj.weight` with `dims == [2*embd, embd]`.
  - `pub fn discover_qwen35_external_mtp(model_path: &Path, embd: u32) -> Option<PathBuf>` — scans `model_path.parent()` and `MTP/`, candidates whose lowercase name contains `mtp` and ends `.gguf`, skipping `model_path` and `.lunatic-*`; returns the first (sorted) with a matching block via `Gguf::open_header_only`.

- [ ] **Step 1: Write the failing tests** — `crates/model/src/qwen35.rs`:

```rust
#[cfg(test)]
mod tests {
    use super::*;

    /// Minimal GGUF v3 with only the tensor table (header-only reads need no data section).
    fn write_gguf(path: &Path, tensors: &[(&str, Vec<u64>, u32)]) {
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes()); // 0 kv
        for (name, dims, ty) in tensors {
            b.extend_from_slice(&(name.len() as u64).to_le_bytes());
            b.extend_from_slice(name.as_bytes());
            b.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in dims { b.extend_from_slice(&d.to_le_bytes()); }
            b.extend_from_slice(&ty.to_le_bytes()); // GGML type: 0 = F32
            b.extend_from_slice(&0u64.to_le_bytes()); // offset
        }
        std::fs::write(path, b).unwrap();
    }

    #[test]
    fn find_mtp_block_matches_dims() {
        let dir = std::env::temp_dir().join(format!("q35_mtp_block_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir); std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("m.gguf");
        write_gguf(&p, &[("blk.64.nextn.eh_proj.weight", vec![2048, 1024], 0)]);
        let g = Gguf::open_header_only(&p).unwrap();
        assert_eq!(find_qwen35_mtp_block_from(&g.1, 1024), Some(64));
        assert_eq!(find_qwen35_mtp_block_from(&g.1, 512), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn discover_picks_matching_donor() {
        let dir = std::env::temp_dir().join(format!("q35_mtp_disc_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir); std::fs::create_dir_all(&dir).unwrap();
        let trunk = dir.join("Qwen3.8-27B-NVFP4.gguf");
        write_gguf(&trunk, &[("blk.0.attn_q.weight", vec![5120, 5120], 0)]);
        write_gguf(&dir.join("mtp-bogus.gguf"), &[("blk.64.nextn.eh_proj.weight", vec![10, 10], 0)]);
        write_gguf(&dir.join("mtp-good.gguf"), &[("blk.64.nextn.eh_proj.weight", vec![10240, 5120], 0)]);
        assert_eq!(discover_qwen35_external_mtp(&trunk, 5120), Some(dir.join("mtp-good.gguf")));
        assert_eq!(discover_qwen35_external_mtp(&trunk, 998), None);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
```
(`find_qwen35_mtp_block` takes `&Gguf`; the test uses the header tuple, so either gate via a tiny
`fn find_qwen35_mtp_block_from(tensors: &[gguf::TensorInfo], embd: u32) -> Option<usize>` helper
that the public fn calls with `&g.tensors`, or open with `Gguf::open` after writing zero data —
pick the helper, it keeps header-only paths clean.)

- [ ] **Step 2: Run, expect FAIL** — `cargo test --release --locked -p model --lib qwen35::tests -- --nocapture` (functions missing).
- [ ] **Step 3: Implement** both functions in `crates/model/src/qwen35.rs` per the Interfaces block (the CUDA rule from `crates/cuda/src/qwen35.rs:1051-1095`).
- [ ] **Step 4: Run, expect PASS** — same command.
- [ ] **Step 5: Commit** `git commit -m "feat(qwen35): discover external MTP donors (header-only)"`.

---

### Task 2: Load the MTP block from the donor in `Qwen35Gpu::build`

**Files:**
- Modify: `crates/model/src/qwen35_gpu.rs` (`build()` around the `has_mtp` compute at ~1697 and the MTP weight block at ~1994-2032)

**Interfaces:**
- Consumes: `discover_qwen35_external_mtp`, `find_qwen35_mtp_block`, `weight_image::open(g, gpu, align, reserved) -> Result<Sidecar>`, `DenseW::upload`, `dequant_gguf_f32`, `upload_f32`, `Q35FfnW::Dense { w_gate, w_up, w_down }`.
- Produces: `has_mtp` true with donor weights; logs `lunatic-local: external MTP <path> (blk.{mi})` on success and `lunatic-local: skipping external MTP <path>: {err:#}` on failure.

- [ ] **Step 1: Implement**:
```rust
// MTP source: inline `blk.{n_layer}.nextn.*` in the trunk, else an external donor
// (`mtp-*.gguf` sibling / `MTP/`) loaded on demand.
let inline_mtp = cfg.has_mtp_block() && sc.tensor(&format!("blk.{n_layer}.nextn.eh_proj.weight")).is_some();
let mut mtp_src: Option<(Gguf, Sidecar, usize)> = None;
if load_mtp && inline_mtp {
    // trunk (g, sc, n_layer) — existing path
} else if load_mtp {
    let path = crate::qwen35::discover_qwen35_external_mtp(&g.path, cfg.n_embd);
    match path.map(|p| -> Result<_> {
        let gm = Gguf::open(&p)?;
        let mi = crate::qwen35::find_qwen35_mtp_block(&gm, cfg.n_embd)
            .with_context(|| format!("no blk.*.nextn.eh_proj.weight in {}", p.display()))?;
        let req_align: u64 = if cfg!(target_os = "macos") { 16384 } else { 4096 };
        let scm = crate::weight_image::open(&gm, gpu, req_align, sc.working_set())?;
        eprintln!("lunatic-local: external MTP {} (blk.{mi})", p.display());
        Ok((gm, scm, mi))
    }).transpose() {
        Ok(v) => mtp_src = v,
        Err(err) => eprintln!("lunatic-local: skipping external MTP: {err:#}"),
    }
}
let has_mtp = inline_mtp || mtp_src.is_some();
```
then in the MTP weight block bind `(g_m, sc_m, mi) = match &mtp_src { Some((gm, scm, mi)) => (gm, scm, *mi), None => (g, sc, n_layer) }` and build every tensor from `blk.{mi}.*` of `(g_m, sc_m)`; FFN:
```rust
let ffn = if sc_m.tensor(&pfx_m("ffn_gate.weight")).is_some() {
    Q35FfnW::Dense {
        w_gate: DenseW::upload(gpu, g_m, sc_m, &mut keep, i_dummy, &pfx_m("ffn_gate.weight"))?,
        w_up: DenseW::upload(gpu, g_m, sc_m, &mut keep, i_dummy, &pfx_m("ffn_up.weight"))?,
        w_down: DenseW::upload(gpu, g_m, sc_m, &mut keep, i_dummy, &pfx_m("ffn_down.weight"))?,
    }
} else {
    anyhow::bail!("external MTP donor with a MoE block is not supported on Vulkan")
};
```
(For the inline path keep `load_ffn(&mut keep, &pfx)` as is — dense/MoE inline blocks keep working.)

- [ ] **Step 2: Build + existing tests** — `cargo build --release --locked --bin lunatic-local` and `cargo test --release --locked -p model --lib qwen35` (no regressions).
- [ ] **Step 3: Commit** `git commit -m "feat(qwen35,vulkan): load MTP weights from an external donor"`.

---

### Task 3: Serve enables it in automatic mode

**Files:**
- Modify: `crates/serve/src/lib.rs` (Vulkan `qwen35` branch, ~2958-3005)

**Interfaces:** consumes `model::qwen35::discover_qwen35_external_mtp` (existence check only) and `cfg.has_mtp_block()`.

- [ ] **Step 1: Implement**:
```rust
let has_inline_mtp = cfg.has_mtp_block();
let has_donor = !has_inline_mtp
    && model::qwen35::discover_qwen35_external_mtp(&g.path, cfg.n_embd).is_some();
let mtp_avail = has_inline_mtp || has_donor;
let mtp_nd = if n_draft == usize::MAX {
    if mtp_avail && !dense_iq4xs { 1 } else { 0 }
} else {
    n_draft
};
...
let load_mtp = mtp_nd > 0 && mtp_avail;
```
(replace the two `cfg.has_mtp_block()` uses in the `mtp_nd`/`load_mtp`/`batch_m` lines).

- [ ] **Step 2: Real run** — `./target/release/lunatic-local serve models/qwen3.8-27b-nvfp4/Qwen3.8-27B-NVFP4.gguf --ctx 4096`:
expect the `lunatic-local: external MTP … (blk.64)` line, `/v1/completions` on `/tmp/p2.txt`
(20 tokens) == `' Paris.\nThe capital of Germany is Berlin.\nThe capital of Italy is Rome.\nThe'`,
and the log `gen=`/`total_ms=` showing the speedup. Then the same with `--no-draft` (identical
text) and with a bogus donor dir (plain load + warning).
- [ ] **Step 3: Commit** `git commit -m "feat(serve): automatic external MTP on Vulkan qwen35"`.

---

### Task 4: Measurement checkpoint — default vs opt-in

- [ ] **Step 1:** Measure 27B NVFP4 decode (64 greedy tokens, short prompt, 3 runs each): default (donor MTP, M=2) vs `--no-draft`. Record ms/tok and the text identity.
- [ ] **Step 2:** Ruling: if default ≥ 1.3× faster than `--no-draft` → default-on stays; if neutral → change serve's automatic `mtp_nd` back to `has_inline_mtp` only (opt-in via `--n-draft 1`) and note it in the docs. Re-run to confirm.

---

### Task 5: Docs + suites

**Files:**
- Modify: `recipes/qwen35-qwen36/qwen35-qwen36-arc-b390.md` (dense NVFP4 section: donor discovery, measured 27B MTP numbers, `--no-draft`)
- Modify: `docs/BENCHMARKS.md` (Arc dense NVFP4 section: MTP row/note with numbers)
- Modify: `AGENTS.md` (the dense NVFP4 sentence: external `mtp-*.gguf` donor now auto-discovered on Vulkan)

- [ ] **Step 1:** Write the numbers from Task 4 into the three docs.
- [ ] **Step 2:** Suites — `cargo test --release --locked -p model --lib`, `-p lunatic-local --lib`, `-p kernels --lib`, `-p model --test nemotron_pee_ops`; all green.
- [ ] **Step 3: Commit** `git commit -m "docs(recipe,benchmarks): external MTP for dense Qwen3.8-27B on Arc B390"`.
