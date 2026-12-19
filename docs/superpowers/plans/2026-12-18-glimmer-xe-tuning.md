# Glimmer Intel Xe performance pass

Goal: improve delivered single-user throughput on B390, relative to 6c06efb. Keep target Q8 arithmetic, independent optional FP16 XMX prefill, original QSC and other backends. Run one inference job at a time with the CLI heap and physical headroom guards.

- [x] `crates/model/src/glimmer_gpu.rs` and `crates/cli/tests/glimmer.rs`: test post-rejection continuation logits against independent target before optimizing. Compare the three previous verbatim prompts including cold and warm shortlist behavior. Run `cargo test --release --locked -p model --lib glimmer -- --include-ignored --test-threads=1`.
- [x] `crates/model/src/qwen4_dflash2_gpu.rs`, `crates/model/src/glimmer_gpu.rs`: reuse validated QAT compression for draft and record verification, keep anchor and greedy reduction on GPU if profitable. Confirm DFlash2 acceptance and token traces with the live target. Compare against saved `fin` executable and fastest llama.cpp settings.
- [x] `crates/vk/shaders/{gemv_kq,glimmer,qwen4_mm}.comp`: benchmark exact activation-sum reuse and XMX tile/packing variants. Exercise partial tails. Compare long-context attention with prior binary and reject changes to greedy semantics, including unsafe cache quantization.
- [x] Verify locked regressions against known upstream Nemotron-H failures. Update `recipes/glimmer-1.5-arc-b390.md` with measured rates and unresolved gaps. No remote changes.

Rejected activation-sum reuse, separate QK score dispatch and unconditional eight-row verification. Retained 128×256 XMX tiles with shared packed inputs. After an Xe job timeout on the unpacked control, split XMX prefill into 96-item command buffers; no further timeout observed. Locked suite: 273 passed, 51 ignored, two unchanged Nemotron-H failures. Explicit live model and CLI suites: 6 and 3 passed. See the recipe for cold and warm results.
