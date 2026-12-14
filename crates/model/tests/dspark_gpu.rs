#![cfg(feature = "vulkan")]
//! End-to-end GPU parity gate for DSpark (3-layer drafter + Inkling 2 Mini batched verify).
//! Run: cargo test --release -p model --test dspark_gpu -- --ignored --nocapture --test-threads=1
use gguf::Gguf;
use model::dspark::{dspark_draft_cpu, dspark_inject_cpu, DsparkConfig, DsparkCpuState};
use model::dspark_gpu::DsparkGpu;
use model::inkling::{forward_token_cpu_with_taps, InklingConfig, InklingCpuState};
use model::inkling_gpu::InklingGpu;
use std::path::Path;

#[derive(serde::Deserialize)]
struct Fixture {
    prompt: String,
    prompt_tokens: Vec<u32>,
    generated: Vec<u32>,
}

#[test]
#[ignore = "requires Inkling-2-Mini + dspark-Inkling-2-Mini-Q8_0 GGUFs and Arc B390 GPU"]
fn dspark_gpu_matches_dspark_cpu_and_target_exact() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let tgt_path = root.join("models/Inkling-2-Mini-UD-IQ4_XS.gguf");
    let dft_path = root.join("models/dspark-Inkling-2-Mini-Q8_0.gguf");
    let g_tgt = Gguf::open(&tgt_path).unwrap();
    let g_dft = Gguf::open(&dft_path).unwrap();
    let cfg_tgt = InklingConfig::from_gguf(&g_tgt).unwrap();
    let cfg_dft = DsparkConfig::from_gguf(&g_dft).unwrap();
    let sc = sidecar::Sidecar::open(&tgt_path.with_extension("qsc")).unwrap();

    let n_draft = 3usize;
    let gpu = vk::Gpu::new().unwrap();
    let target = InklingGpu::new_with_batch(&g_tgt, &cfg_tgt, &sc, &gpu, 2048, n_draft + 1).unwrap();
    let mut draft = DsparkGpu::new(&g_dft, &cfg_dft, &target, &gpu, 2048, n_draft).unwrap();
    let total_gib = gpu.allocated.load(std::sync::atomic::Ordering::Relaxed) as f64 / (1u64 << 30) as f64;
    println!("InklingGpu + DsparkGpu total GPU alloc = {total_gib:.2} GiB");
    let max_gib = if gpu.device_local_heap_bytes() >= (24u64 << 30) { 15.8 } else { 15.1 };
    assert!(total_gib < max_gib, "total GPU alloc {total_gib:.2} GiB exceeds {max_gib:.1} GiB GTT budget");

    let fixtures: Vec<Fixture> =
        serde_json::from_str(include_str!("fixtures/inkling_llama_parity.json")).unwrap();

    // 1. Verify DsparkGpu::draft matches DsparkCpu on fixture 2 ("def fibonacci(n):")
    {
        let fx = &fixtures[1];
        target.reset_state(&gpu).unwrap();
        draft.reset(&gpu).unwrap();
        let mut st_cpu = InklingCpuState::new(&cfg_tgt);
        let mut st_dft_cpu = DsparkCpuState::new(&cfg_dft);
        let mut anchor = 0u32;
        for (pos, &tok) in fx.prompt_tokens.iter().enumerate() {
            let (taps, _) = forward_token_cpu_with_taps(&g_tgt, &cfg_tgt, &mut st_cpu, tok, pos).unwrap();
            let refs = [&taps[0][..], &taps[1][..], &taps[2][..], &taps[3][..]];
            dspark_inject_cpu(&g_dft, &cfg_dft, &mut st_dft_cpu, pos, &refs).unwrap();
            let (nt, _) = target.step(&gpu, &g_tgt, tok, pos as u32).unwrap();
            draft.inject(&gpu, pos as u32, 1).unwrap();
            anchor = nt;
        }
        assert_eq!(anchor, fx.generated[0]);
        let cpu_drafts = dspark_draft_cpu(&g_tgt, &g_dft, &cfg_dft, &st_dft_cpu, anchor, fx.prompt_tokens.len(), n_draft).unwrap();
        let (gpu_drafts, draft_secs) = draft.draft(&gpu, &target, anchor, fx.prompt_tokens.len()).unwrap();
        println!(
            "fibonacci drafts: GPU={gpu_drafts:?} ({:.2} ms) vs CPU={cpu_drafts:?} (golden={:?})",
            draft_secs * 1000.0,
            &fx.generated[1..1 + n_draft]
        );
        assert_eq!(gpu_drafts, cpu_drafts, "DsparkGpu drafts diverged from DsparkCpu");
    }

    // 2. Full lossless speculative greedy decode across all 3 fixtures -> 24/24 bit-identical!
    let mut total_drafted = 0usize;
    let mut total_accepted = 0usize;
    let mut saw_partial_or_zero = false;
    let mut saw_multi = false;
    for fx in &fixtures {
        target.reset_state(&gpu).unwrap();
        draft.reset(&gpu).unwrap();
        let mut pos = 0usize;
        let mut anchor = 0u32;
        // Prefill prompt (batched + inject)
        while pos + target.batch_m <= fx.prompt_tokens.len() {
            let (preds, _) = target.step_batch(&gpu, &fx.prompt_tokens[pos..pos + target.batch_m], pos as u32).unwrap();
            target.commit_conv(&gpu, target.batch_m).unwrap();
            draft.inject(&gpu, pos as u32, target.batch_m).unwrap();
            anchor = preds[target.batch_m - 1];
            pos += target.batch_m;
        }
        while pos < fx.prompt_tokens.len() {
            let (tok, _) = target.step(&gpu, &g_tgt, fx.prompt_tokens[pos], pos as u32).unwrap();
            draft.inject(&gpu, pos as u32, 1).unwrap();
            anchor = tok;
            pos += 1;
        }

        let mut got = vec![anchor];
        while got.len() < fx.generated.len() {
            let (drafts, _) = draft.draft(&gpu, &target, anchor, pos).unwrap();
            let mut batch = Vec::with_capacity(n_draft + 1);
            batch.push(anchor);
            batch.extend_from_slice(&drafts);
            let (preds, _) = target.step_batch(&gpu, &batch, pos as u32).unwrap();
            // Lossless greedy verification: compare preds[i] against drafts[i]
            let mut n_acc = 0usize;
            for i in 0..n_draft {
                if preds[i] == drafts[i] {
                    n_acc += 1;
                } else {
                    break;
                }
            }
            total_drafted += n_draft;
            total_accepted += n_acc;
            if n_acc < n_draft { saw_partial_or_zero = true; }
            if n_acc >= 2 { saw_multi = true; }

            let n_commit = n_acc + 1; // anchor + accepted drafts
            target.commit_conv(&gpu, n_commit).unwrap();
            draft.inject(&gpu, pos as u32, n_commit).unwrap();
            for &d in &drafts[..n_acc] {
                if got.len() < fx.generated.len() { got.push(d); }
            }
            let bonus = preds[n_acc];
            if got.len() < fx.generated.len() { got.push(bonus); }
            anchor = bonus;
            pos += n_commit;
        }
        println!("spec {}: got={got:?} vs want={:?}", fx.prompt, fx.generated);
        assert_eq!(got, fx.generated, "speculative decode diverged on {}", fx.prompt);
    }
    println!(
        "ALL 3 SPEC FIXTURES 24/24 EXACT MATCH! draft accept = {total_accepted}/{total_drafted} ({:.1}%)",
        100.0 * total_accepted as f64 / total_drafted as f64
    );
    assert!(saw_partial_or_zero && saw_multi, "expected both partial/zero and multi-token accepts");
}

#[test]
#[ignore = "requires Inkling-2-Mini + dspark-Inkling-2-Mini-Q8_0 GGUFs and Arc B390 GPU"]
fn dspark_spec_boundary_and_eos_cases() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let tgt_path = root.join("models/Inkling-2-Mini-UD-IQ4_XS.gguf");
    let dft_path = root.join("models/dspark-Inkling-2-Mini-Q8_0.gguf");
    let g_tgt = Gguf::open(&tgt_path).unwrap();
    let g_dft = Gguf::open(&dft_path).unwrap();
    let cfg_tgt = InklingConfig::from_gguf(&g_tgt).unwrap();
    let cfg_dft = DsparkConfig::from_gguf(&g_dft).unwrap();
    let sc = sidecar::Sidecar::open(&tgt_path.with_extension("qsc")).unwrap();

    let gpu = vk::Gpu::new().unwrap();
    let target = InklingGpu::new_with_batch(&g_tgt, &cfg_tgt, &sc, &gpu, 2048, 4).unwrap();
    let mut draft = DsparkGpu::new(&g_dft, &cfg_dft, &target, &gpu, 2048, 3).unwrap();
    let fixtures: Vec<Fixture> =
        serde_json::from_str(include_str!("fixtures/inkling_llama_parity.json")).unwrap();
    let fx = &fixtures[1]; // def fibonacci(n):

    // 1. max_new = 1, 2, 7 (non-multiples of n_draft=3) must emit exact length & tokens
    for max_new in [1usize, 2, 7] {
        target.reset_state(&gpu).unwrap();
        draft.reset(&gpu).unwrap();
        let mut streamed = Vec::new();
        let (out, _stats) = target
            .generate_stream_spec(&gpu, &g_tgt, &mut draft, &fx.prompt_tokens, max_new, None, &mut |t| {
                streamed.push(t);
                true
            })
            .unwrap();
        assert_eq!(out, fx.generated[..max_new], "max_new={max_new} mismatch");
        assert_eq!(streamed, out, "max_new={max_new} sink mismatch");
    }

    // 2. Mid-block sink stop (return false on token index 2 = golden[2]) must stop immediately
    target.reset_state(&gpu).unwrap();
    draft.reset(&gpu).unwrap();
    let stop_tok = fx.generated[2];
    let mut streamed = Vec::new();
    let (out, _stats) = target
        .generate_stream_spec(&gpu, &g_tgt, &mut draft, &fx.prompt_tokens, 8, None, &mut |t| {
            streamed.push(t);
            t != stop_tok
        })
        .unwrap();
    assert_eq!(out, fx.generated[..3], "mid-block stop emitted extra tokens past stop_tok");
    assert_eq!(streamed, out);
}
