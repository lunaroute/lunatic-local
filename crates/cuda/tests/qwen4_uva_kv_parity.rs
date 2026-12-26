//! GPU parity tests verifying bit-exact token output between device-VRAM KV (`ForceOff`)
//! and UVA pinned host-RAM KV (`ForceOn`) on both CUDA Qwen4 engines:
//!   - `qwen4_hf_uva_host_kv_matches_vram_exact` (HF NVFP4/FP8: M=1, DFlash-2, clone_slot, 4-slot batch)
//!   - `qwen4_gguf_uva_host_kv_matches_vram_exact` (GGUF `.qsc`: M=1, MTP, prefix-cache Turn-2 restore)
//!
//! Run on a Blackwell / Ampere GPU with `--ignored --nocapture --test-threads=1`:
//!   QWEN4_HF_DIR=/path/to/Qwen4-35B-A3B-NVFP4 QWEN4_DF2_DIR=/path/to/Qwen4-35B-A3B-Dflash2 \
//!     cargo test --release --locked --no-default-features --features cuda -p cuda \
//!     --test qwen4_uva_kv_parity qwen4_hf_uva_host_kv_matches_vram_exact -- --ignored --nocapture --test-threads=1
//!   QWEN4_GGUF_PATH=/path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
//!     cargo test --release --locked --no-default-features --features cuda -p cuda \
//!     --test qwen4_uva_kv_parity qwen4_gguf_uva_host_kv_matches_vram_exact -- --ignored --nocapture --test-threads=1

#![cfg(feature = "cuda")]

use anyhow::Result;
use cuda::runtime::HostKvMode;
use std::path::PathBuf;

fn env_path(key: &str) -> Option<PathBuf> {
    std::env::var(key).ok().filter(|s| !s.trim().is_empty()).map(PathBuf::from)
}

#[test]
#[ignore = "requires CUDA Blackwell GPU and QWEN4_HF_DIR checkpoint"]
fn qwen4_hf_uva_host_kv_matches_vram_exact() -> Result<()> {
    let dir = env_path("QWEN4_HF_DIR")
        .ok_or_else(|| anyhow::anyhow!("set QWEN4_HF_DIR=/path/to/Qwen4-35B-A3B-NVFP4"))?;
    let draft = env_path("QWEN4_DF2_DIR");
    let tok = tokenizer::Tokenizer::from_hf_dir(&dir)?;
    let prompt = tok.tokenize_segment(
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nWrite a short Python function that computes the nth Fibonacci number iteratively.<|im_end|>\n<|im_start|>assistant\n<think></think>",
        true,
    )?;

    // 1. Single-slot M=1 plain & DFlash-2 parity (VRAM vs UVA Host-RAM KV)
    for (label, with_draft) in [("plain_m1", false), ("dflash2", draft.is_some())] {
        if label == "dflash2" && !with_draft {
            continue;
        }
        let run_once = |mode: HostKvMode| -> Result<(Vec<u32>, bool, usize)> {
            unsafe { std::env::set_var("LUNATIC_SLOTS", "1") };
            let mut opts = cuda::CudaOpts::fast(with_draft);
            opts.host_kv_mode = mode;
            let mut r = cuda::Qwen4Cuda::open(
                &dir,
                if with_draft { draft.as_deref() } else { None },
                8192,
                1024,
                opts,
            )?;
            let enabled = r.host_kv_enabled();
            let hbytes = r.host_kv_bytes();
            r.reset()?;
            let mut out = Vec::new();
            let _ = r.generate_stream(&prompt, 64, None, &mut |t| {
                if t == tok.eos() || tok.extra_stops().contains(&t) {
                    return false;
                }
                out.push(t);
                true
            })?;
            Ok((out, enabled, hbytes))
        };

        let (vram_out, vram_flag, vram_hb) = run_once(HostKvMode::ForceOff)?;
        assert!(!vram_flag && vram_hb == 0);
        let (host_out, host_flag, host_hb) = run_once(HostKvMode::ForceOn)?;
        assert!(host_flag && host_hb > 0);
        assert_eq!(
            vram_out, host_out,
            "HF {label} token mismatch between VRAM and UVA host-RAM KV"
        );
        eprintln!(
            "HF {label}: 100% bit-exact ({} tok, host_kv={:.2} MiB)",
            host_out.len(),
            host_hb as f64 / (1u64 << 20) as f64
        );
    }

    // 1b. Exercise hot-ring wrap-around (`hot_cap=128` on a ~300-token prompt) + prefill staging + prefix rollback!
    {
        let hay = tok.encode("Telemetry log entry: Subsystem thermal nominal at 41.2C, coolant pressure 2.4 bar, bus voltage 12.08V, CRC parity verified.\n")?;
        let mut long_p = tok.tokenize_segment("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n", true)?;
        let tail = tok.tokenize_segment("\nSummarize the bus voltage and coolant pressure in one sentence.<|im_end|>\n<|im_start|>assistant\n<think></think>", true)?;
        while long_p.len() + tail.len() < 320 {
            long_p.extend_from_slice(&hay[..hay.len().min(320 - tail.len() - long_p.len())]);
        }
        long_p.extend_from_slice(&tail);

        let run_wrap = |mode: HostKvMode, no_stage: bool| -> Result<(Vec<u32>, Vec<u32>)> {
            unsafe {
                std::env::set_var("LUNATIC_SLOTS", "1");
                std::env::set_var("LUNATIC_HOST_KV_HOT_CAP", "128");
                if no_stage {
                    std::env::set_var("LUNATIC_NO_KV_PREFILL_STAGE", "1");
                } else {
                    std::env::remove_var("LUNATIC_NO_KV_PREFILL_STAGE");
                }
            }
            let mut opts = cuda::CudaOpts::fast(draft.is_some());
            opts.host_kv_mode = mode;
            let chunk = if no_stage { 256 } else { 128 };
            let mut r = cuda::Qwen4Cuda::open(&dir, draft.as_deref(), 4096, chunk, opts)?;
            r.reset()?;
            let mut o1 = Vec::new();
            let _ = r.generate_stream(&long_p, 48, None, &mut |t| {
                if t == tok.eos() || tok.extra_stops().contains(&t) { return false; }
                o1.push(t);
                true
            })?;
            // Turn 2 shares the chunk-aligned prefix (exercises `begin_prompt` hot-ring refresh on rollback!)
            let mut p2 = long_p[..256].to_vec();
            p2.extend_from_slice(&tok.tokenize_segment("\nWhat was the temperature in Celsius?<|im_end|>\n<|im_start|>assistant\n<think></think>", true)?);
            let mut o2 = Vec::new();
            let _ = r.generate_stream(&p2, 32, None, &mut |t| {
                if t == tok.eos() || tok.extra_stops().contains(&t) { return false; }
                o2.push(t);
                true
            })?;
            unsafe {
                std::env::remove_var("LUNATIC_HOST_KV_HOT_CAP");
                std::env::remove_var("LUNATIC_NO_KV_PREFILL_STAGE");
            }
            Ok((o1, o2))
        };

        for no_stage in [false, true] {
            let (v1, v2) = run_wrap(HostKvMode::ForceOff, no_stage)?;
            let (h1, h2) = run_wrap(HostKvMode::ForceOn, no_stage)?;
            assert_eq!(v1, h1, "HF hot-ring wrap-around Turn-1 mismatch (no_stage={no_stage})");
            assert_eq!(v2, h2, "HF hot-ring rollback Turn-2 mismatch (no_stage={no_stage})");
            eprintln!(
                "HF hot-ring wrap-around (hot_cap=128, no_stage={no_stage}, prompt={}) + rollback: 100% bit-exact (t1={}, t2={})",
                long_p.len(),
                h1.len(),
                h2.len()
            );
        }
    }

    // 2. Multi-slot (`slots=4`) including `clone_slot` (2 identical prompts + 2 distinct)
    let p_alt1 = tok.tokenize_segment(
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nWhat is 17 * 19? Reply with just the number.<|im_end|>\n<|im_start|>assistant\n<think></think>",
        true,
    )?;
    let p_alt2 = tok.tokenize_segment(
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nList the first 5 prime numbers separated by commas.<|im_end|>\n<|im_start|>assistant\n<think></think>",
        true,
    )?;

    let run_batched = |mode: HostKvMode| -> Result<Vec<Vec<u32>>> {
        unsafe { std::env::set_var("LUNATIC_SLOTS", "4") };
        let mut opts = cuda::CudaOpts::fast(false);
        opts.host_kv_mode = mode;
        let mut r = cuda::Qwen4Cuda::open(&dir, None, 4096, 1024, opts)?;
        assert_eq!(r.host_kv_enabled(), mode == HostKvMode::ForceOn);
        for s in 0..4 {
            r.reset_seq_slot(s)?;
        }
        // Slots 0 & 1 share identical `prompt` -> exercises `clone_slot` over `copy_uva_async`!
        let reqs = [
            (0usize, prompt.as_slice(), None),
            (1usize, prompt.as_slice(), None),
            (2usize, p_alt1.as_slice(), None),
            (3usize, p_alt2.as_slice(), None),
        ];
        let mut cur = r.prefill_ragged_slots(&reqs)?;
        let mut pos = vec![prompt.len(), prompt.len(), p_alt1.len(), p_alt2.len()];
        let mut outs: Vec<Vec<u32>> = cur.iter().map(|&t| vec![t]).collect();
        let slot_ids = [0, 1, 2, 3];
        let no_sample = [None, None, None, None];
        for _ in 0..31 {
            let next = r.step_batched_slots(&slot_ids, &cur, &pos, &no_sample)?;
            for i in 0..4 {
                outs[i].push(next[i]);
                pos[i] += 1;
            }
            cur = next;
        }
        unsafe { std::env::remove_var("LUNATIC_SLOTS") };
        Ok(outs)
    };

    let vram_b = run_batched(HostKvMode::ForceOff)?;
    let host_b = run_batched(HostKvMode::ForceOn)?;
    assert_eq!(vram_b[0], vram_b[1], "cloned slot 1 diverged from slot 0 in VRAM");
    assert_eq!(host_b[0], host_b[1], "cloned slot 1 diverged from slot 0 in UVA host KV");
    assert_eq!(vram_b, host_b, "4-slot batched outputs diverged between VRAM and UVA host KV");
    eprintln!("HF 4-slot batched + clone_slot: 100% bit-exact (4 x 32 tok)");
    Ok(())
}

#[test]
#[ignore = "requires CUDA GPU and QWEN4_GGUF_PATH checkpoint"]
fn qwen4_gguf_uva_host_kv_matches_vram_exact() -> Result<()> {
    let gguf_path = env_path("QWEN4_GGUF_PATH")
        .ok_or_else(|| anyhow::anyhow!("set QWEN4_GGUF_PATH=/path/to/Qwen4-35B-A3B-*.gguf"))?;
    let g = gguf::Gguf::open(&gguf_path)?;
    let tok = tokenizer::Tokenizer::from_gguf(&g)?;
    let sc_path = gguf_path.with_extension("qsc");
    let sc = match sidecar::Sidecar::open(&sc_path) {
        Ok(s) if !s.needs_rebuild(&g) => s,
        _ => {
            sidecar::build(&g, &sc_path, 4096)?;
            sidecar::Sidecar::open(&sc_path)?
        }
    };
    let prompt = tok.encode(
        "<|im_start|>user\nWrite a short Python function that computes the nth Fibonacci number iteratively.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n",
    )?;
    let followup = tok.encode(
        "<|im_end|>\n<|im_start|>user\nNow add type hints.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n",
    )?;

    let run_once = |env_val: &str| -> Result<(Vec<u32>, Vec<u32>, usize, bool, usize)> {
        unsafe { std::env::set_var("LUNATIC_HOST_KV", env_val) };
        let mut eng = cuda::CudaEngine::open_qwen4_pp_tp_from_loaded(
            &g,
            &sc,
            8192,
            1024,
            2,
            None,
            cuda::PleModePref::Auto,
            1,
            1,
            None,
        )?;
        let enabled = eng.host_kv_enabled();
        let hbytes = eng.host_kv_bytes();
        eng.reset()?;
        let (out1, _) = eng.generate_stream(&prompt, 64, None, &mut |t| t != 248046 && t != 151645)?;
        // Turn 2: exercise prefix-cache restore + host KV bank sync with UVA live KV!
        let mut prompt2 = prompt.clone();
        prompt2.extend_from_slice(&out1);
        prompt2.extend_from_slice(&followup);
        let hit = eng.restore_prefix_or_reset(&prompt2, eng.has_mtp())?;
        let (out2, _) = eng.generate_stream(&prompt2[hit..], 32, None, &mut |t| t != 248046 && t != 151645)?;
        unsafe { std::env::remove_var("LUNATIC_HOST_KV") };
        Ok((out1, out2, hit, enabled, hbytes))
    };

    let (v1, v2, v_hit, v_flag, v_hb) = run_once("0")?;
    assert!(!v_flag && v_hb == 0);
    let (h1, h2, h_hit, h_flag, h_hb) = run_once("1")?;
    assert!(h_flag && h_hb > 0);
    assert_eq!(v1, h1, "GGUF Turn-1 token mismatch between VRAM and UVA host-RAM KV");
    assert_eq!(v_hit, h_hit, "GGUF Turn-2 prefix-cache hit length diverged");
    assert_eq!(v2, h2, "GGUF Turn-2 token mismatch between VRAM and UVA host-RAM KV");
    eprintln!(
        "GGUF M=1/MTP + prefix-cache Turn-2: 100% bit-exact (t1={} tok, t2={} tok, hit={}, host_kv={:.2} MiB)",
        h1.len(),
        h2.len(),
        h_hit,
        h_hb as f64 / (1u64 << 20) as f64
    );
    Ok(())
}
