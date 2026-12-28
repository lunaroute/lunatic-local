# Qwen3.5 / 3.8 dense NVFP4 on Intel Arc B390 — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Dense Qwen3.5/3.8 NVFP4 GGUFs load and produce `llama.cpp`-matching greedy text on the Intel Arc B390's Vulkan engine, and the `intel-arc` catalog lists them.

**Architecture:** No new kernels expected: the NVFP4 dense path (decode `gemv_nvfp4_id`, prefill `qwen4_mm` FMT 7, `.scale` companions) is already device-agnostic and `flint_ops` covers the XMX kernel. Work is verification against local oracles, test-first fixes if something breaks, then catalog/probe/docs.

**Tech Stack:** Rust, Vulkan/ANV on Arc B390 (`f16_m == 8`), `lunatic-local serve` + `/v1/completions`, `build-vulkan/bin/llama-cli` (llama.cpp Vulkan) as greedy oracle.

**Spec:** `docs/superpowers/specs/2026-12-28-qwen35-nvfp4-intel-arc-design.md`

## Global Constraints

- Dense only: no MoE NVFP4 (`gemm_nvfp4_moe.comp` has no Intel XMX branch), no HF NVFP4 dirs, no DFlash.
- Any bug fix gets its test first (kernel parity test / loader test); shared code only — do not change CUDA or Metal paths.
- Greedy comparison must be apples to apples: identical raw ChatML prompt string, `temperature: 0`, same token cap; a divergence is investigated, never waved through.
- One model instance at a time (~23 GiB heap on 30.9 GiB RAM); always kill the server between runs.
- Model assets go under `models/` (gitignored): 9B NVFP4 in `models/qwen35-9b-mtp-nvfp4/`, 27B NVFP4 in `models/qwen3.8-27b-nvfp4/`.

## Review Focus

- NVFP4 `.scale` companions (mixed `F8_E4M3` + NVFP4 27B file): forgetting the scalar multiplies the output by ~1e4 and yields garbage — the greedy text vs llama-cli must catch that.
- Inline MTP on the 9B NVFP4 (`blk.*.nextn.*` in NVFP4): MTP on/off greedy text must be identical.
- `F8_E4M3 -> Q8_0` sidecar fold on the 27B file: a double-applied scale (Q8 with `tensor_scale`) shows up as degraded text.
- Long prompt (~900 tokens): prefill chunking on Intel must not diverge or reset the device.
- Memory: 27B NVFP4 (~17.7 GiB) + KV + scratch at `--ctx 4096` must fit the 23.16 GiB heap; a tight fit should degrade clearly (load error), not OOM the driver.

---

### Task 1: Qwen3.5-9B NVFP4 first light on the Arc + greedy oracle

**Files:** none expected; if something breaks, the owning file plus a test:
- Test: `crates/kernels/tests/flint_ops.rs` (dense NVFP4 XMX FMT 7 — extend if the kernel is at fault) or `crates/model/src/qwen35.rs` unit test (scale/loader)

**Interfaces:**
- Consumes: `lunatic-local serve <gguf> --ctx 4096` → `POST /v1/completions` with a raw prompt, `temperature: 0`; `build-vulkan/bin/llama-cli -m <gguf> -no-cnv --temp 0 -ngl 99 -fa 1 -n <N> -p "<raw prompt>"`.

- [ ] **Step 1: Fetch and inspect the 9B NVFP4**

```bash
cd /home/eran/work/lunatic-qwen-intel
hf download FreedomAISVR/Qwen3.5-9B-MTP-NVFP4-GGUF qwen35-9b-mtp-nvfp4.gguf \
  --local-dir models/qwen35-9b-mtp-nvfp4
./target/release/lunatic-local info models/qwen35-9b-mtp-nvfp4/qwen35-9b-mtp-nvfp4.gguf --ctx 4096
```
(Make sure nothing else is running: `pgrep -f lunatic-local`.)

- [ ] **Step 2: Greedy oracle from llama.cpp**

```bash
P='<|im_start|>user
What is the capital of France?<|im_end|>
<|im_start|>assistant
<think>

</think>

'
./build-vulkan/bin/llama-cli -m models/qwen35-9b-mtp-nvfp4/qwen35-9b-mtp-nvfp4.gguf \
  -no-cnv --temp 0 -ngl 99 -fa 1 -n 32 -p "$P" > /tmp/9b-llama.txt 2>/tmp/9b-llama.err
grep -A 30 "capital" /tmp/9b-llama.txt | head -12
```
Expected: coherent answer containing "Paris".

- [ ] **Step 3: Same prompt through our Vulkan engine**

```bash
./target/release/lunatic-local serve models/qwen35-9b-mtp-nvfp4/qwen35-9b-mtp-nvfp4.gguf \
  --host 127.0.0.1 --port 18080 --ctx 4096 > /tmp/9b-serve.log 2>&1 &
until curl -fsS http://127.0.0.1:18080/v1/models >/dev/null 2>&1; do sleep 0.5; done
curl -fsS http://127.0.0.1:18080/v1/completions -H 'Content-Type: application/json' \
  -d "$(python3 -c 'import json;print(json.dumps({"model":"default","prompt":"<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n","temperature":0,"max_tokens":32}))')" 
pkill -f "lunatic-local serve" ; sleep 1; cat /tmp/9b-serve.log | head -20
```
Expected: coherent answer containing "Paris" (if the load fails or the text is garbage: find the cause
with superpowers:systematic-debugging, write a failing unit test first, fix, re-run).

- [ ] **Step 4: MTP on/off identity** — restart the server with `--no-draft` and repeat the request;
the generated text must be identical to the default (inline MTP) run.

- [ ] **Step 5: Commit** any fix + test from this task (`git commit -m "fix(qwen35,vulkan): …"`); if no
fix was needed, nothing to commit here.

---

### Task 2: Qwen3.8-27B NVFP4 (mixed `F8_E4M3` + NVFP4, `.scale` companions) on the Arc

**Files:** as Task 1 if something breaks.

**Interfaces:** same as Task 1 with `models/qwen3.8-27b-nvfp4/Qwen3.8-27B-NVFP4.gguf`.

- [ ] **Step 1: Fetch** `hf download ggml-org/Qwen3.8-27B-GGUF --include "*NVFP4*" --include "mtp-Qwen3.8-27B-*" --local-dir models/qwen3.8-27b-nvfp4` (and list what landed; note any `mtp-*` sibling).

- [ ] **Step 2: `info` then greedy oracle vs llama-cli** exactly as Task 1 Steps 2-3 with the 27B GGUF.
Expected: coherent text; matching first tokens against llama-cli; garbage output means `.scale` is
not applied (write the failing loader test first — `qwen35::nvfp4_weight_scale` — then fix).

- [ ] **Step 3: Long prompt** (~900 tokens of repeated text) through `/v1/completions` with
`max_tokens: 16`; expect coherent continuation, no device reset, no error.

- [ ] **Step 4: Record numbers** — from the serve log / responses: load time, prefill tok/s (or TTFT),
decode tok/s at `--ctx 4096`, and the `/v1/models` `meta` memory if present.

- [ ] **Step 5: Commit** any fix + test.

---

### Task 3: Catalog, probe, notes

**Files:**
- Modify: `crates/cli/src/catalog.rs` (`QWEN35_DENSE_NVFP4_HW` ~line 316 += `"intel-arc"`; update the comment and the 27B/9B/4B NVFP4 quant notes)
- Modify: `crates/cli/src/probe.rs` (new test `qwen35_nvfp4_runnable_on_intel_arc`)

**Interfaces:** none.

- [ ] **Step 1: Failing test first**

```rust
#[test]
fn qwen35_nvfp4_runnable_on_intel_arc() {
    let mut host = mock_mac(32.0, 23.0);
    host.matched_target_id = Some("intel-arc");
    host.gpus[0].vendor = GpuVendor::Intel;
    host.gpus[0].backend = BackendKind::Vulkan;
    host.gpus[0].supports_asr = true;
    let opts = ProbeOptions { kind: Some(ModelKind::Llm), show_all: true, ..Default::default() };
    let row = evaluate_fit(&host, &opts)
        .into_iter()
        .find(|e| e.model.id == "qwen35-27b")
        .expect("qwen35-27b row");
    assert!(row.quants.iter().any(|q| q.quant.name == "NVFP4"),
        "NVFP4 must be listed for Qwen3.5/3.8-27B on Intel Arc");
}
```
(Use the existing probe helper shapes — the row struct is whatever `evaluate_fit` returns; check an
existing test like `transcribe_30b_is_runnable_on_intel_arc` for the field names and adapt.)

- [ ] **Step 2: Run it, expect FAIL** — `cargo test --release --locked -p lunatic-local --lib probe::tests::qwen35_nvfp4_runnable_on_intel_arc`.

- [ ] **Step 3: Implement** `"intel-arc"` in `QWEN35_DENSE_NVFP4_HW` + comment/notes text.

- [ ] **Step 4: Run** `cargo test --release --locked -p lunatic-local --lib` (all pass) and
`./target/release/lunatic-local catalog --json | python3 -c "…"` to confirm the NVFP4 row appears
under `intel-arc`.

- [ ] **Step 5: Commit** `git commit -m "feat(catalog,probe): dense Qwen3.5/3.8 NVFP4 on Intel Arc Vulkan"`.

---

### Task 4: Docs + numbers

**Files:**
- Modify: `recipes/qwen35-qwen36/qwen35-qwen36-arc-b390.md` (NVFP4 section: assets, commands, measured numbers, oracle vs llama.cpp, MTP note)
- Modify: `docs/BENCHMARKS.md` (Intel Arc B390 Qwen 3.x NVFP4 row/section)
- Modify: `AGENTS.md` (the NVFP4 dense bullet: Intel Arc verified)
- Modify: `docs/SPEECH.md` — no (ASR doc; skip)

- [ ] **Step 1: Write the recipe/BENCHMARKS/AGENTS updates** with the measured numbers from Task 2 Step 4 and the oracle results.

- [ ] **Step 2: Run the suites** — `cargo test --release --locked -p lunatic-local --lib`, `cargo test --release --locked -p kernels --lib`, `cargo test --release --locked -p model --lib`; all green.

- [ ] **Step 3: Commit** `git commit -m "docs(recipe,benchmarks): Qwen3.5/3.8 dense NVFP4 on Intel Arc B390"`.
