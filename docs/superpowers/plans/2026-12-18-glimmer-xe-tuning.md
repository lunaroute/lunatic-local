# Glimmer Intel Xe performance pass

Goal: improve delivered single-user throughput on B390, relative to 6c06efb. Keep target Q8 arithmetic, independent optional FP16 XMX prefill, original QSC and other backends. Run one inference job at a time with the CLI heap and physical headroom guards.

- [ ] `crates/model/src/glimmer_gpu.rs` and `crates/cli/tests/glimmer.rs`: test post-rejection continuation logits against independent target before optimizing. Compare the three previous verbatim prompts including cold and warm shortlist behavior. Run `cargo test --release --locked -p model --lib glimmer -- --include-ignored --test-threads=1`.
- [ ] `crates/model/src/qwen4_dflash2_gpu.rs`, `crates/model/src/glimmer_gpu.rs`: reuse validated QAT compression for draft and record verification, keep anchor and greedy reduction on GPU if profitable. Confirm DFlash2 acceptance and token traces with the live target. Compare against saved `fin` executable and fastest llama.cpp settings.
- [ ] `crates/vk/shaders/{gemv_kq,glimmer,qwen4_mm}.comp`: benchmark exact activation-sum reuse and XMX tile/packing variants. Exercise partial tails. Compare long-context attention with prior binary and reject changes to greedy semantics, including unsafe cache quantization.
- [ ] Verify locked regressions against known upstream Nemotron-H failures. Update `recipes/glimmer-1.5-arc-b390.md` with measured rates and unresolved gaps. No remote changes.
