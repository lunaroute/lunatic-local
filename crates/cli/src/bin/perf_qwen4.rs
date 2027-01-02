//! Benchmark, greedy parity, PPL, and long-context Sparse-QSA NIAH harness for Qwen4 (`qwen4exp`)
//! across both native CUDA (`TP=1` & PCIe `TP=2` + `VramSharded` PLE) and Vulkan.

use anyhow::{Context, Result};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Stable output fingerprint for comparing like benchmark configurations across builds.
#[cfg(feature = "cuda")]
fn report_tokens(label: &str, tokens: &[u32]) {
    let hash = tokens.iter().flat_map(|t| t.to_le_bytes()).fold(
        0xcbf29ce484222325u64,
        |h, b| (h ^ u64::from(b)).wrapping_mul(0x100000001b3),
    );
    println!("[tokens {label}] count={} fnv1a64={hash:016x}", tokens.len());
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn run_cuda(
    model_path: &Path,
    ple_path: Option<&Path>,
    ple_pref: cuda::PleModePref,
    pp_size: usize,
    tp_size: usize,
    devices_spec: Option<&str>,
    peer_spec: Option<&cuda::cluster::PeerSpec>,
    ctx: usize,
    chunk: usize,
    n_draft: usize,
    n_gen: usize,
    explicit_gen: bool,
    pp_len: usize,
    long_test: usize,
    do_parity: bool,
    do_sampled: bool,
    sample_top_k: usize,
    coding: bool,
    ppl_file: Option<String>,
    max_ppl_toks: usize,
    dflash_path: Option<&Path>,
) -> Result<()> {
    if do_sampled {
        println!("[sample-config] temperature=0.6 top_k={sample_top_k} top_p=0.95 seed=7632647173703958409");
    }
    let t0 = Instant::now();
    let g = gguf::Gguf::open(model_path)?;
    let sc_path = model_path.with_extension("qsc");
    let sc_align: u64 = if cfg!(target_os = "macos") { 16384 } else { 4096 };
    let stale = match sidecar::Sidecar::open(&sc_path) {
        Ok(s) => s.needs_rebuild(&g) || s.header().align < sc_align,
        Err(_) => true,
    };
    if stale {
        println!("building sidecar {} (align {sc_align}) ...", sc_path.display());
        let h = sidecar::build(&g, &sc_path, sc_align)?;
        println!("sidecar built: {} tensors in {:.1}s", h.tensors.len(), t0.elapsed().as_secs_f64());
    }
    let sc = sidecar::Sidecar::open(&sc_path)?;
    let tok = tokenizer::Tokenizer::from_gguf(&g)?;

    let t_load = Instant::now();
    let eff_n_draft = if dflash_path.is_some() { 0 } else { n_draft };
    // `LUNATIC_SLOTS=N` (as `serve --slots N`) allocates the GGUF batched arena so `VRAM=` reflects it.
    let n_slots: usize = std::env::var("LUNATIC_SLOTS").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    let mut eng = if let Some(peer) = peer_spec {
        anyhow::ensure!(pp_size == 1, "--peer does not support --pp-stages {pp_size}");
        anyhow::ensure!(n_slots == 1, "--peer requires LUNATIC_SLOTS=1 (got {n_slots})");
        cuda::CudaEngine::open_qwen4_cluster(
            model_path,
            dflash_path,
            ple_path,
            ctx,
            chunk,
            None,
            ple_pref,
            eff_n_draft,
            peer,
        )?
    } else {
        let mut eng = cuda::CudaEngine::open_qwen4_pp_tp_from_loaded_with_slots(
            &g,
            &sc,
            ctx,
            chunk,
            eff_n_draft,
            ple_path,
            ple_pref,
            pp_size,
            tp_size,
            devices_spec,
            n_slots,
        )?;
        if let Some(dp) = dflash_path {
            eng.attach_dflash(dp, &g, &sc)?;
        }
        eng
    };
    let vram_gib = eng.vram_used_bytes() as f64 / (1u64 << 30) as f64;
    println!(
        "loaded qwen4exp CUDA ({}) | ctx={} chunk={} | max_rank_VRAM={:.2} GiB in {:.2}s",
        eng.backend_summary(),
        eng.slot_ctx_cap(),
        eng.chunk(),
        vram_gib,
        t_load.elapsed().as_secs_f64()
    );

    if long_test > 0 {
        let filler_src = std::fs::read_to_string("README.md")
            .unwrap_or_else(|_| "The quick brown fox jumps over the lazy dog in the quiet valley. ".repeat(400));
        let filler_toks = tok.encode(&filler_src)?;
        let header = "<|im_start|>user\nYou are reading a hardware engineering log. Answer the question at the end directly and concisely.\n\n";
        let needle = "\n\nHardware calibration log entry #402: The reference calibration ID for sensor array Orion is 582139 (verified on bench 4).\n\n";
        let question = "\n\nQuestion: According to hardware calibration log entry #402 above, what is the 6-digit reference calibration ID for sensor array Orion? Reply with ONLY the 6 digits.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n";

        let h_ids = tok.encode(header)?;
        let n_ids = tok.encode(needle)?;
        let q_ids = tok.encode(question)?;
        let budget = long_test.saturating_sub(h_ids.len() + n_ids.len() + q_ids.len());
        let pre_n = budget / 3;
        let post_n = budget - pre_n;

        let mut prompt = Vec::with_capacity(long_test + 64);
        prompt.extend_from_slice(&h_ids);
        while prompt.len() < h_ids.len() + pre_n {
            let take = (h_ids.len() + pre_n - prompt.len()).min(filler_toks.len());
            prompt.extend_from_slice(&filler_toks[..take]);
        }
        prompt.extend_from_slice(&n_ids);
        let target_post = prompt.len() + post_n;
        while prompt.len() < target_post {
            let take = (target_post - prompt.len()).min(filler_toks.len());
            prompt.extend_from_slice(&filler_toks[..take]);
        }
        prompt.extend_from_slice(&q_ids);

        eng.reset()?;
        let t1 = Instant::now();
        let (out1, st1) = eng.generate_stream(&prompt, 48, None, &mut |t| t != 248046 && t != 151645)?;
        let dt1 = t1.elapsed().as_secs_f64();
        let dec1_s = (dt1 - st1.prefill_secs).max(1e-9);
        let text1 = tok.decode(&out1).unwrap_or_default();
        let recalled = text1.contains("582139");
        println!(
            "[long @{:6} tok] prefill={:.1} t/s ({:.2}s) | decode={:.2} t/s ({} tok, acc={}/{}) | needle_582139={} | VRAM={:.2} GiB | reply={:?}",
            prompt.len(),
            prompt.len() as f64 / st1.prefill_secs.max(1e-9),
            st1.prefill_secs,
            out1.len().saturating_sub(1) as f64 / dec1_s,
            out1.len(),
            st1.accepted,
            st1.drafted,
            recalled,
            eng.vram_used_bytes() as f64 / (1u64 << 30) as f64,
            text1.trim()
        );

        let followup = tok.encode("<|im_end|>\n<|im_start|>user\nWrite the 6 digits of that calibration ID in reverse order, then explain in two concise sentences what bench number verified it and what sensor array it belongs to.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n")?;
        let mut prompt2 = prompt.clone();
        prompt2.extend_from_slice(&out1);
        prompt2.extend_from_slice(&followup);

        let use_mtp = eng.has_mtp();
        let t2 = Instant::now();
        let hit = eng.restore_prefix_or_reset(&prompt2, use_mtp)?;
        let suffix2 = &prompt2[hit..];
        let (out2, st2) = eng.generate_stream(suffix2, 64, None, &mut |t| t != 248046 && t != 151645)?;
        let dt2 = t2.elapsed().as_secs_f64();
        let dec2_s = (dt2 - st2.prefill_secs).max(1e-9);
        println!(
            "[prefix-cache turn2 @{}] hit={} ({:.1}%), suffix={} tok | cached_TTFT={:.1} ms | depth_decode={:.2} t/s ({} tok, acc={}/{}) | reply={:?}",
            prompt2.len(),
            hit,
            100.0 * hit as f64 / prompt2.len() as f64,
            suffix2.len(),
            st2.prefill_secs * 1e3,
            out2.len().saturating_sub(1) as f64 / dec2_s,
            out2.len(),
            st2.accepted,
            st2.drafted,
            tok.decode(&out2).unwrap_or_default().trim()
        );
        return Ok(());
    }

    if pp_len > 0 {
        let text = std::fs::read_to_string("README.md")
            .unwrap_or_else(|_| "The quick brown fox jumps over the lazy dog. ".repeat(100));
        let mut ids = tok.encode(&text)?;
        while ids.len() < pp_len {
            let ext = ids.clone();
            ids.extend_from_slice(&ext);
        }
        ids.truncate(pp_len);

        eng.reset()?;
        let _ = eng.prefill(&ids, false)?; // warmup
        let mut wall_s = 0.0;
        for _ in 0..3 {
            eng.reset()?;
            let t0 = Instant::now();
            let _ = eng.prefill(&ids, false)?;
            wall_s += t0.elapsed().as_secs_f64();
        }
        wall_s /= 3.0;
        println!(
            "[pp{pp_len} CUDA {}] {:.2} t/s ({:.1} ms, VRAM={:.2} GiB)",
            eng.device_summary(),
            pp_len as f64 / wall_s,
            wall_s * 1e3,
            eng.vram_used_bytes() as f64 / (1u64 << 30) as f64
        );
        if !explicit_gen {
            return Ok(());
        }
    }

    if do_parity || ppl_file.is_none() {
        let prompt = "The capital of France is";
        let ids = tok.encode(prompt)?;
        let expected_24: Vec<u32> = vec![
            11751, 13, 561, 6511, 314, 9564, 369, 19241, 13, 561, 6511, 314,
            14898, 369, 21047, 13, 561, 6511, 314, 17163, 369, 23327, 13, 561,
        ];

        eng.reset()?;
        let (plain_toks, _st_p) = eng.generate_stream_plain_qwen4(&ids, 24, &mut |_| true)?;
        let plain_match = plain_toks.iter().zip(&expected_24).filter(|(a, b)| a == b).count();
        println!("[plain] 24-tok parity vs llama.cpp: {plain_match}/24 | text={:?}", tok.decode(&plain_toks));
        if plain_match < 24 {
            println!("  got : {plain_toks:?}");
            println!("  want: {expected_24:?}");
        }

        if eng.has_mtp() || eng.has_dflash() {
            let lbl = if eng.has_dflash() { "df2  " } else { "mtp  " };
            eng.reset()?;
            let (mtp_toks, st_m) = eng.generate_stream(&ids, 24, None, &mut |_| true)?;
            let mtp_match = mtp_toks.iter().zip(&plain_toks).filter(|(a, b)| a == b).count();
            println!(
                "[{lbl}] 24-tok vs plain: {mtp_match}/24 | drafted={} acc={} ({:.1}%) | text={:?}",
                st_m.drafted,
                st_m.accepted,
                if st_m.drafted > 0 { 100.0 * st_m.accepted as f64 / st_m.drafted as f64 } else { 0.0 },
                tok.decode(&mtp_toks)
            );
            if mtp_match < 24 {
                println!("  spec : {mtp_toks:?}");
                println!("  plain: {plain_toks:?}");
            }
        }
    }

    if ppl_file.is_none() {
        let bench_prompt = if coding {
            "<|im_start|>user\nImplement a Python LRU cache with a configurable TTL, an injectable monotonic clock, and thread safety. Include unit tests for expiry, eviction, and replacing an existing key. Return code only.<|im_end|>\n<|im_start|>assistant\n<think></think>"
        } else {
            "Write a clear technical explanation of how transformer attention works, covering queries, keys, values, and multi-head attention."
        };
        let ids = tok.encode(bench_prompt)?;

        eng.reset()?;
        let t_p = Instant::now();
        let (out_plain, st_p) = eng.generate_stream_plain_qwen4(&ids, n_gen, &mut |_| true)?;
        let dt_p = t_p.elapsed().as_secs_f64();
        let dec_p = (dt_p - st_p.prefill_secs).max(1e-9);
        let wall_p = (out_plain.len().saturating_sub(1)) as f64 / dec_p;
        println!(
            "[bench plain] prompt={} tok ({:.1} t/s), gen={} tok | wall_tg={:.2} t/s ({:.2} ms/tok) | VRAM={:.2} GiB",
            ids.len(),
            ids.len() as f64 / st_p.prefill_secs.max(1e-9),
            out_plain.len(),
            wall_p,
            1000.0 / wall_p.max(1e-9),
            eng.vram_used_bytes() as f64 / (1u64 << 30) as f64
        );

        report_tokens("plain", &out_plain);
        if eng.has_dflash() {
            let prompts = if coding {
                [
                    ("code_async", "<|im_start|>user\nWrite a Python asyncio worker pool with bounded concurrency, retries with exponential backoff, cancellation propagation, and ordered results. Include tests with unittest.IsolatedAsyncioTestCase. Return code only.<|im_end|>\n<|im_start|>assistant\n<think></think>"),
                    ("code_patch", "<|im_start|>user\nReview this Python code and return a unified diff fixing the mutable default, path traversal and missing validation. Include regression tests in the diff.\nfrom pathlib import Path\ndef save(root, name, items=[]):\n    items.append(name)\n    Path(root, name).write_text(str(items))\n    return items\n<|im_end|>\n<|im_start|>assistant\n<think></think>"),
                    ("tool_json", "<|im_start|>user\nReturn only a JSON array of 12 coding-agent tool calls to investigate and repair a flaky worker-pool test in a repository. Each object has id, tool (read, search, edit or test), arguments, and depends_on listing earlier ids. Use realistic paths and detailed arguments, including an edit and a final regression-test run.<|im_end|>\n<|im_start|>assistant\n<think></think>"),
                ]
            } else {
                [
                    ("math", "<|im_start|>user\nDerive the sum of the first n squares concisely.<|im_end|>\n<|im_start|>assistant\n<think></think>"),
                    ("python", "<|im_start|>user\nWrite a Python function `quicksort(xs)` cleanly.<|im_end|>\n<|im_start|>assistant\n<think></think>"),
                    ("json", "<|im_start|>user\nReturn a JSON array of 10 planets with name, mass_earth, and moons.<|im_end|>\n<|im_start|>assistant\n<think></think>"),
                ]
            };
            eng.reset()?;
            let t_m = Instant::now();
            let (out_spec, st_m) = eng.generate_stream(&ids, n_gen, None, &mut |_| true)?;
            let dt_m = t_m.elapsed().as_secs_f64();
            let dec_m = (dt_m - st_m.prefill_secs).max(1e-9);
            let wall_m = (out_spec.len().saturating_sub(1)) as f64 / dec_m;
            let exact = out_spec.iter().zip(&out_plain).take_while(|(a, b)| a == b).count();
            let avg_tok = if st_m.rounds > 0 { (st_m.accepted + st_m.rounds) as f64 / st_m.rounds as f64 } else { 1.0 };
            println!(
                "[bench df2  ] gen={} tok | wall_tg={:.2} t/s ({:.2} ms/tok, {:.2}x) | exact={exact}/{} | acc={}/{} ({:.1}%, {avg_tok:.2} tok/rnd) | draft={:.1}ms ver={:.1}ms | tree={} | VRAM={:.2} GiB",
                out_spec.len(),
                wall_m,
                1000.0 / wall_m.max(1e-9),
                wall_m / wall_p.max(1e-9),
                out_plain.len(),
                st_m.accepted,
                st_m.drafted,
                100.0 * st_m.accepted as f64 / st_m.drafted.max(1) as f64,
                st_m.draft_secs * 1e3,
                st_m.verify_secs * 1e3,
                if cuda::draft_tree::tree_enabled() { "on" } else { "off" },
                eng.vram_used_bytes() as f64 / (1u64 << 30) as f64
            );
            report_tokens("df2", &out_spec);
            for &(name, p) in &prompts {
                let pids = tok.encode(p)?;
                eng.reset()?;
                let tp = Instant::now();
                let (op, sp) = eng.generate_stream_plain_qwen4(&pids, n_gen, &mut |_| true)?;
                let tps_p = op.len().saturating_sub(1) as f64 / (tp.elapsed().as_secs_f64() - sp.prefill_secs).max(1e-9);
                eng.reset()?;
                let td = Instant::now();
                let (od, sd) = eng.generate_stream(&pids, n_gen, None, &mut |_| true)?;
                let tps_d = od.len().saturating_sub(1) as f64 / (td.elapsed().as_secs_f64() - sd.prefill_secs).max(1e-9);
                let ex = od.iter().zip(&op).take_while(|(a, b)| a == b).count();
                let atr = if sd.rounds > 0 { (sd.accepted + sd.rounds) as f64 / sd.rounds as f64 } else { 1.0 };
                println!(
                    "  [df2 {name:6}] exact={ex:3}/{} | plain={tps_p:6.2} t/s -> df2={tps_d:6.2} t/s ({:.2}x) | acc={}/{} ({:.1}%, {atr:.2} tok/rnd) | draft={:.1}ms ver={:.1}ms",
                    op.len(),
                    tps_d / tps_p.max(1e-9),
                    sd.accepted,
                    sd.drafted,
                    100.0 * sd.accepted as f64 / sd.drafted.max(1) as f64,
                    sd.draft_secs * 1e3,
                    sd.verify_secs * 1e3,
                );
                report_tokens(&format!("plain_{name}"), &op);
                report_tokens(&format!("df2_{name}"), &od);
                if ex < op.len() && do_parity {
                    let lo = ex.saturating_sub(2);
                    let hi = (ex + 6).min(op.len()).min(od.len());
                    println!(
                        "    diverge @{ex}: plain={:?} ({:?}) | df2={:?} ({:?})",
                        &op[lo..hi],
                        tok.decode(&op[lo..hi]).unwrap_or_default(),
                        &od[lo..hi],
                        tok.decode(&od[lo..hi]).unwrap_or_default(),
                    );
                }
            }
            if do_sampled {
                let scfg = cuda::CudaSampleCfg { temp: 0.6, top_k: sample_top_k, top_p: 0.95, min_p: 0.0, presence_penalty: 0.0 };
                let sarg = Some((&scfg, 7_632_647_173_703_958_409u64));
                if do_parity {
                    let s_ids = tok.encode("The capital of France is")?;
                    eng.reset()?;
                    let (sp24, _) = eng.generate_stream_plain_qwen4_sampled(&s_ids, 24, sarg, &mut |_| true)?;
                    eng.reset()?;
                    let (sd24, st24) = eng.generate_stream(&s_ids, 24, sarg, &mut |_| true)?;
                    let m24 = sd24.iter().zip(&sp24).take_while(|(a, b)| a == b).count();
                    println!(
                        "[df2 T=0.6] 24-tok vs plain: {m24}/24 | drafted={} acc={} ({:.1}%) | text={:?}",
                        st24.drafted,
                        st24.accepted,
                        100.0 * st24.accepted as f64 / st24.drafted.max(1) as f64,
                        tok.decode(&sd24)
                    );
                }
                for &(name, p) in &prompts {
                    let pids = tok.encode(p)?;
                    eng.reset()?;
                    let tp = Instant::now();
                    let (op, sp) = eng.generate_stream_plain_qwen4_sampled(&pids, n_gen, sarg, &mut |_| true)?;
                    let tps_p = op.len().saturating_sub(1) as f64 / (tp.elapsed().as_secs_f64() - sp.prefill_secs).max(1e-9);
                    eng.reset()?;
                    let td = Instant::now();
                    let (od, sd) = eng.generate_stream(&pids, n_gen, sarg, &mut |_| true)?;
                    let tps_d = od.len().saturating_sub(1) as f64 / (td.elapsed().as_secs_f64() - sd.prefill_secs).max(1e-9);
                    let ex = od.iter().zip(&op).take_while(|(a, b)| a == b).count();
                    let atr = if sd.rounds > 0 { (sd.accepted + sd.rounds) as f64 / sd.rounds as f64 } else { 1.0 };
                    println!(
                        "  [df2 T=0.6 {name:6}] exact={ex:3}/{} | plain={tps_p:6.2} t/s -> df2={tps_d:6.2} t/s ({:.2}x) | acc={}/{} ({:.1}%, {atr:.2} tok/rnd) | draft={:.1}ms ver={:.1}ms",
                        op.len(),
                        tps_d / tps_p.max(1e-9),
                        sd.accepted,
                        sd.drafted,
                        100.0 * sd.accepted as f64 / sd.drafted.max(1) as f64,
                        sd.draft_secs * 1e3,
                        sd.verify_secs * 1e3,
                    );
                    report_tokens(&format!("sample_plain_{name}"), &op);
                    report_tokens(&format!("sample_df2_{name}"), &od);
                    if ex < op.len() && do_parity {
                        let lo = ex.saturating_sub(2);
                        let hi = (ex + 6).min(op.len()).min(od.len());
                        println!(
                            "    diverge @{ex}: plain={:?} ({:?}) | df2={:?} ({:?})",
                            &op[lo..hi],
                            tok.decode(&op[lo..hi]).unwrap_or_default(),
                            &od[lo..hi],
                            tok.decode(&od[lo..hi]).unwrap_or_default(),
                        );
                    }
                }
            }
            return Ok(());
        }

        if eng.has_mtp() {
            eng.reset()?;
            let t_m = Instant::now();
            let (out_mtp, st_m) = eng.generate_stream(&ids, n_gen, None, &mut |_| true)?;
            let dt_m = t_m.elapsed().as_secs_f64();
            let dec_m = (dt_m - st_m.prefill_secs).max(1e-9);
            let wall_m = (out_mtp.len().saturating_sub(1)) as f64 / dec_m;
            let exact = out_mtp.iter().zip(&out_plain).filter(|(a, b)| a == b).count();
            println!(
                "[bench mtp  ] prompt={} tok ({:.1} t/s), gen={} tok | wall_tg={:.2} t/s ({:.2} ms/tok) | rounds={} drafted={} acc={} ({:.1}%, {:.2} tok/rnd) | draft={:.2}s verify={:.2}s | parity={}/{} | VRAM={:.2} GiB",
                ids.len(),
                ids.len() as f64 / st_m.prefill_secs.max(1e-9),
                out_mtp.len(),
                wall_m,
                1000.0 / wall_m.max(1e-9),
                st_m.rounds,
                st_m.drafted,
                st_m.accepted,
                if st_m.drafted > 0 { 100.0 * st_m.accepted as f64 / st_m.drafted as f64 } else { 0.0 },
                (out_mtp.len().saturating_sub(1)) as f64 / st_m.rounds.max(1) as f64,
                st_m.draft_secs,
                st_m.verify_secs,
                exact,
                out_plain.len().min(out_mtp.len()),
                eng.vram_used_bytes() as f64 / (1u64 << 30) as f64
            );
            report_tokens("mtp", &out_mtp);
            if do_sampled {
                let scfg = cuda::CudaSampleCfg { temp: 0.6, top_k: sample_top_k, top_p: 0.95, min_p: 0.0, presence_penalty: 0.0 };
                let sarg = Some((&scfg, 7_632_647_173_703_958_409u64));
                eng.reset()?;
                let tp = Instant::now();
                let (op, sp) = eng.generate_stream_plain_qwen4_sampled(&ids, n_gen, sarg, &mut |_| true)?;
                let tps_p = op.len().saturating_sub(1) as f64 / (tp.elapsed().as_secs_f64() - sp.prefill_secs).max(1e-9);
                eng.reset()?;
                let tm = Instant::now();
                let (om, sm) = eng.generate_stream(&ids, n_gen, sarg, &mut |_| true)?;
                let tps_m = om.len().saturating_sub(1) as f64 / (tm.elapsed().as_secs_f64() - sm.prefill_secs).max(1e-9);
                let ex = om.iter().zip(&op).take_while(|(a, b)| a == b).count();
                println!(
                    "[bench mtp T=0.6] exact={ex}/{} | plain={tps_p:.2} t/s -> mtp={tps_m:.2} t/s ({:.2}x) | acc={}/{} ({:.1}%)",
                    op.len(),
                    tps_m / tps_p.max(1e-9),
                    sm.accepted,
                    sm.drafted,
                    100.0 * sm.accepted as f64 / sm.drafted.max(1) as f64,
                );
                if do_parity {
                    anyhow::ensure!(ex == op.len() && om.len() == op.len(), "sampled MTP parity mismatch at {ex}/{}", op.len());
                }
            }
        }
    }

    if let Some(ref fpath) = ppl_file {
        let text = std::fs::read_to_string(Path::new(fpath)).context("read ppl file")?;
        let mut ids = tok.encode(&text)?;
        let limit = (ctx - 1).min(max_ppl_toks);
        ids.truncate(limit + 1);
        eng.reset()?;
        let mut nll = 0.0f64;
        let mut n_tok = 0usize;
        let mut top1_hits = 0usize;
        for pos in 0..ids.len() - 1 {
            let (pred, logits) = eng.step_logits(ids[pos], pos)?;
            let target = ids[pos + 1] as usize;
            if pred as usize == target {
                top1_hits += 1;
            }
            let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let lse = max_l as f64 + logits.iter().map(|&v| ((v - max_l) as f64).exp()).sum::<f64>().ln();
            nll += lse - logits[target] as f64;
            n_tok += 1;
        }
        println!(
            "PPL CUDA ({fpath}, {n_tok} tok, {}): ppl={:.4}, avg_nll={:.4}, top1={:.2}%",
            eng.device_summary(),
            (nll / n_tok as f64).exp(),
            nll / n_tok as f64,
            100.0 * top1_hits as f64 / n_tok as f64
        );
    }

    Ok(())
}

/// `--lanes N [--gen TOKENS] [--runs R] [--temp T]`: decode N different prompts together and one after the other, by
/// turns. Prints both rates and where the rounds of the former spend their time.
#[cfg(all(feature = "vulkan", target_os = "macos"))]
#[allow(clippy::too_many_arguments)]
fn time_lanes(
    q4: &mut model::qwen4_gpu::Qwen4Gpu, gpu: &vk::Gpu, sc: &sidecar::Sidecar, tok: &tokenizer::Tokenizer, lanes: usize, n_gen: usize, runs: usize, temp: f32,
) -> Result<()> {
    use model::qwen4_gpu::lanes::{Admission, LaneRequest};
    const TASKS: [&str; 4] = [
        "Write a Python class for an LRU cache with O(1) get and put, type hints and a small test.",
        "Explain step by step how a B-tree splits a full node on insertion, then show it in C.",
        "Write a Rust function that parses an ISO 8601 date without any crates, and explain its error cases.",
        "Compare optimistic and pessimistic locking in SQL databases and give an example query for each.",
    ];
    let bytes = || gpu.allocated.load(std::sync::atomic::Ordering::Relaxed) as f64 / (1u64 << 20) as f64;
    q4.enable_auto_history_banks(gpu, 6)?;
    anyhow::ensure!(q4.max_lanes() >= 2, "this Mac or model has no lanes");
    let before = bytes();
    let t0 = std::time::Instant::now();
    q4.lanes_prepare(gpu)?;
    println!("{} lanes: {:.0} MiB of state, set up in {:.0} ms", q4.max_lanes(), bytes() - before, t0.elapsed().as_secs_f64() * 1e3);
    let prompts = (0..lanes.min(q4.max_lanes()))
        .map(|i| tok.encode(&format!("<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n", TASKS[i % TASKS.len()])))
        .collect::<Result<Vec<_>, _>>()?;
    let cfg = model::sample::SampleCfg { temp, top_k: 40, top_p: 1.0, min_p: 0.0, presence_penalty: 0.0 };
    let eos = |t: u32| t == 248046 || t == 248044;
    for run in 0..runs {
        let sample = (temp > 0.0).then_some((&cfg, 7 + run as u64));
        // Decoding only, from the last first token on.
        q4.reset_state(gpu)?;
        let mut texts = vec![Vec::new(); prompts.len()];
        for (i, prompt) in prompts.iter().enumerate() {
            let req = LaneRequest { prompt, max_new: n_gen, n_draft: 7, sample, prediction: None, shadow_views: &[] };
            let a = q4.lane_admit(gpu, Some(sc), &req, &mut |_| Ok(true))?;
            anyhow::ensure!(a.outcome == Admission::Lane(i), "lane {i}: {:?}", a.outcome);
            texts[i].extend(a.first);
        }
        let (t0, was) = (std::time::Instant::now(), q4.lane_totals());
        while q4.running_lanes() == prompts.len() {
            q4.lanes_round(gpu, Some(sc), &mut |lane, t| {
                texts[lane].push(t);
                !eos(t)
            })?;
        }
        let secs = t0.elapsed().as_secs_f64();
        let now = q4.lane_totals();
        for i in 0..prompts.len() {
            q4.lane_end(gpu, i)?;
        }
        let n = (now.rounds - was.rounds) as f64;
        let (tokens, rows) = ((now.tokens - was.tokens) as f64, (now.rows - was.rows) as f64);
        let ms = |a: f64, b: f64| 1e3 * (a - b) / n;
        let (round, draft, pass) = (ms(now.round_secs, was.round_secs), ms(now.draft_secs, was.draft_secs), ms(now.pass_secs, was.pass_secs));
        println!(
            "[lanes] {:.1} tok/s | {n} rounds of {round:.2} ms: draft {draft:.2} (GPU {:.2}), pass {pass:.2} (GPU {:.2}), other {:.2} | {:.2} rows, {:.2} tokens a round",
            tokens / secs, ms(now.draft_gpu_secs, was.draft_gpu_secs), ms(now.pass_gpu_secs, was.pass_gpu_secs), round - draft - pass, rows / n, tokens / n
        );
        if run == 0 {
            for t in &texts {
                println!("  {:?}", tok.decode(t).unwrap_or_default().chars().take(160).collect::<String>());
            }
        }

        let (mut secs, mut tokens) = (0.0, 0);
        for (prompt, text) in prompts.iter().zip(&texts) {
            q4.reset_state(gpu)?;
            let mut first = None;
            q4.generate_stream_spec(gpu, Some(sc), prompt, text.len(), 7, sample, None, &[], &mut |t| {
                first.get_or_insert_with(std::time::Instant::now);
                tokens += 1;
                !eos(t)
            })?;
            secs += first.map_or(0.0, |t: std::time::Instant| t.elapsed().as_secs_f64());
            tokens -= 1;
        }
        println!("[alone] {:.1} tok/s", tokens as f64 / secs);
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag_str = |name: &str| -> Option<String> {
        args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
    };
    let flag_u64 = |name: &str, default: u64| -> u64 {
        flag_str(name).and_then(|v| v.parse().ok()).unwrap_or(default)
    };
    #[cfg(target_os = "macos")]
    let flag_f32 = |name: &str, default: f32| -> f32 {
        flag_str(name).and_then(|v| v.parse().ok()).unwrap_or(default)
    };
    let has = |name: &str| args.iter().any(|a| a == name);

    let model_path = PathBuf::from(flag_str("--model").unwrap_or_else(|| {
        "models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf".to_string()
    }));
    let ple_path = flag_str("--ple").map(PathBuf::from);
    let draft_path = flag_str("--draft").map(PathBuf::from);
    let ctx = flag_u64("--ctx", 4096) as u32;
    let n_draft = if has("--no-draft") { 0 } else { flag_u64("--n-draft", 1) as usize };
    let explicit_gen = has("--n-gen") || has("--gen");
    let n_gen = flag_str("--n-gen")
        .or_else(|| flag_str("--gen"))
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(128);
    let pp_len = flag_u64("--pp", 0) as usize;
    let long_test = flag_u64("--long-test", 0) as usize;
    let prof_pos = flag_u64("--pos", 0) as u32;
    let do_profile = has("--profile");
    let do_profile_pp = has("--profile-pp");
    let do_parity = has("--parity");
    let do_sampled = has("--sampled");
    let host_kv = has("--host-kv");
    let no_host_kv = has("--no-host-kv");
    anyhow::ensure!(
        !(host_kv && no_host_kv),
        "--host-kv and --no-host-kv cannot both be set"
    );
    if host_kv {
        unsafe { std::env::set_var("LUNATIC_HOST_KV", "1") };
    } else if no_host_kv {
        unsafe { std::env::set_var("LUNATIC_HOST_KV", "0") };
    }
    let ppl_file = flag_str("--ppl");
    let peer_raw = flag_str("--peer").or_else(|| {
        std::env::var("LUNATIC_PEER")
            .ok()
            .filter(|s| !s.trim().is_empty())
    });
    let tp_size = if peer_raw.is_some() {
        let t = flag_u64("--tp", 2) as usize;
        anyhow::ensure!(t == 2, "--peer requires --tp 2 (got --tp {t})");
        2
    } else {
        flag_u64("--tp", 1).max(1) as usize
    };
    let pp_size = flag_u64(
        "--pp-stages",
        std::env::var("LUNATIC_PP").ok().and_then(|s| s.parse::<u64>().ok()).unwrap_or(1),
    )
    .max(1) as usize;
    let devices_spec = flag_str("--devices");
    let dflash_path = flag_str("--dflash").map(PathBuf::from).or_else(|| draft_path.clone());

    let use_cuda = {
        #[cfg(feature = "cuda")]
        {
            !cfg!(feature = "vulkan") || peer_raw.is_some() || tp_size > 1 || pp_size > 1 || cuda::runtime::has_cuda_gpu()
        }
        #[cfg(not(feature = "cuda"))]
        {
            false
        }
    };

    if use_cuda {
        #[cfg(feature = "cuda")]
        {
            let peer_spec = peer_raw
                .as_deref()
                .map(cuda::cluster::PeerSpec::parse)
                .transpose()?;
            if peer_spec.is_some()
                && std::env::var("LUNATIC_PEER_BIN").ok().map_or(true, |v| v.trim().is_empty())
            {
                if let Ok(exe) = std::env::current_exe() {
                    let sib = exe.with_file_name("lunatic-local");
                    if sib.is_file() {
                        unsafe { std::env::set_var("LUNATIC_PEER_BIN", &sib) };
                    }
                }
            }
            let ple_pref = if has("--ple-gpu") {
                cuda::PleModePref::GpuVram
            } else if has("--ple-cpu") {
                cuda::PleModePref::CpuPread
            } else {
                cuda::PleModePref::from_env()
            };
            let local_tp = if peer_spec.is_some() { 1 } else { tp_size };
            let vram0 = cuda::runtime::min_device_total_vram_bytes_pp_tp(pp_size, local_tp, devices_spec.as_deref());
            let def_chunk = cuda::qwen4::default_qwen4_prefill_chunk(pp_size * tp_size, vram0, ctx as usize) as u64;
            let chunk = flag_u64("--chunk", def_chunk) as usize;
            let max_ppl = flag_u64("--max-tokens", 512) as usize;
            return run_cuda(
                &model_path,
                ple_path.as_deref(),
                ple_pref,
                pp_size,
                tp_size,
                devices_spec.as_deref(),
                peer_spec.as_ref(),
                ctx as usize,
                chunk,
                n_draft,
                n_gen,
                explicit_gen,
                pp_len,
                long_test,
                do_parity,
                do_sampled,
                flag_str("--sample-top-k").map(|v| v.parse::<usize>()).transpose()?.unwrap_or(20),
                has("--coding"),
                ppl_file,
                max_ppl,
                dflash_path.as_deref(),
            );
        }
    }

    #[cfg(feature = "vulkan")]
    {
        if let Some(ms) = flag_str("--moe-stream") {
            unsafe { std::env::set_var("LUNATIC_MOE_STREAM", ms) };
        }
        if let Some(mc) = flag_str("--moe-cache-mb") {
            unsafe { std::env::set_var("LUNATIC_MOE_CACHE_MB", mc) };
        }
        if let Some(cb) = flag_str("--moe-cache-bias") {
            unsafe { std::env::set_var("LUNATIC_MOE_CACHE_BIAS", cb) };
        }
        let _ = (pp_size, tp_size, devices_spec);
        let g = gguf::Gguf::open(&model_path)?;
        let gpu = vk::Gpu::new()?;
        let slots = std::env::var("LUNATIC_SLOTS").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
        #[cfg(target_os = "linux")]
        let plan = serve::plan_vulkan_moe(&g, &gpu, ctx, slots,
            if n_draft > 0 && flag_str("--n-draft").is_none() { usize::MAX } else { n_draft },
            draft_path.as_deref(), None, true, false, ple_path.as_deref())?;
        #[cfg(target_os = "linux")]
        let planned_sc = plan.as_ref().map(|p| model::moe_stream::linux::open_planned_sidecar(&g, p)).transpose()?;
        #[cfg(not(target_os = "linux"))]
        let planned_sc: Option<sidecar::Sidecar> = None;
        let sc = if let Some(sc) = planned_sc { sc } else if model::moe_stream::should_stream_moe_gguf(
            &g,
            gpu.device_local_heap_bytes(),
            (ctx as u64) * 16_384,
        ) {
            model::moe_stream::open_or_build_moe_sidecar(&g, 16_384, gpu.device_local_heap_bytes())?
        } else {
            let align = if cfg!(target_os = "macos") { 16_384 } else { 4096 };
            model::weight_image::open(&g, &gpu, align, (ctx as u64) * 16_384)?
        };
        let cfg = model::qwen4::Qwen4Config::from_gguf(&g)?;
        let tok = tokenizer::Tokenizer::from_gguf(&g)?;
        let load_mtp = n_draft > 0 || draft_path.is_some();
        let batch_m = if load_mtp { (n_draft + 1).max(8) } else { 1 };
        let t_load = Instant::now();
        #[cfg(target_os = "macos")]
        let lanes = flag_u64("--lanes", 0) as usize;
        #[cfg(target_os = "macos")]
        let mut q4 = model::qwen4_gpu::Qwen4Gpu::new_with_lanes(
            &g, &cfg, &sc, &gpu, ctx, batch_m, ple_path.as_deref(), load_mtp, draft_path.as_deref(), slots, lanes,
        )?;
        #[cfg(not(target_os = "macos"))]
        let mut q4 = model::qwen4_gpu::Qwen4Gpu::new_planned(
            &g,
            &cfg,
            &sc,
            &gpu,
            ctx,
            batch_m,
            ple_path.as_deref(),
            load_mtp,
            draft_path.as_deref(),
            slots,
            #[cfg(target_os = "linux")] plan.as_ref(),
        )?;
        let gpu_gib = gpu.allocated.load(std::sync::atomic::Ordering::Relaxed) as f64 / (1u64 << 30) as f64;
        println!(
            "loaded qwen4exp ({} trunk + {} mtp + {} df2 layers, {} steps/tok, ctx={}, kv={}, gdn={}, replay_ssm={}, batch_m={}, GPU={:.2} GiB) in {:.2}s",
            cfg.n_layer(),
            if q4.has_mtp { 1 } else { 0 },
            q4.dflash2.as_ref().map(|d| d.cfg.n_layer).unwrap_or(0),
            q4.num_steps(),
            q4.ctx,
            q4.kv_fmt.label(),
            if q4.gdn_f16 { "f16" } else { "f32" },
            q4.replay_ssm,
            q4.batch_m,
            gpu_gib,
            t_load.elapsed().as_secs_f64()
        );

        #[cfg(target_os = "macos")]
        if lanes > 0 {
            if do_profile {
                q4.enable_auto_history_banks(&gpu, 6)?;
                const TASKS: [&str; 4] = [
                    "Write a Python class for an LRU cache with O(1) get and put, type hints and a small test.",
                    "Explain step by step how a B-tree splits a full node on insertion, then show it in C.",
                    "Write a Rust function that parses an ISO 8601 date without any crates, and explain its error cases.",
                    "Compare optimistic and pessimistic locking in SQL databases and give an example query for each.",
                ];
                let prompts = (0..lanes.min(q4.max_lanes()))
                    .map(|i| tok.encode(&format!("<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n", TASKS[i % TASKS.len()])))
                    .collect::<Result<Vec<_>, _>>()?;
                return q4.profile_lanes_pass(&gpu, Some(&sc), &prompts, 12, flag_f32("--temp", 1.0));
            }
            return time_lanes(&mut q4, &gpu, &sc, &tok, lanes, n_gen, flag_u64("--runs", 3) as usize, flag_f32("--temp", 0.0));
        }

        if long_test > 0 {
            let filler_src = std::fs::read_to_string("README.md")
                .unwrap_or_else(|_| "The quick brown fox jumps over the lazy dog in the quiet valley. ".repeat(400));
            let filler_toks = tok.encode(&filler_src)?;
            let header = "<|im_start|>user\nYou are reading a hardware engineering log. Answer the question at the end directly and concisely.\n\n";
            let needle = "\n\nHardware calibration log entry #402: The reference calibration ID for sensor array Orion is 582139 (verified on bench 4).\n\n";
            let question = "\n\nQuestion: According to hardware calibration log entry #402 above, what is the 6-digit reference calibration ID for sensor array Orion? Reply with ONLY the 6 digits.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n";

            let h_ids = tok.encode(header)?;
            let n_ids = tok.encode(needle)?;
            let q_ids = tok.encode(question)?;
            let budget = long_test.saturating_sub(h_ids.len() + n_ids.len() + q_ids.len());
            let pre_n = budget / 3;
            let post_n = budget - pre_n;

            let mut prompt = Vec::with_capacity(long_test + 64);
            prompt.extend_from_slice(&h_ids);
            while prompt.len() < h_ids.len() + pre_n {
                let take = (h_ids.len() + pre_n - prompt.len()).min(filler_toks.len());
                prompt.extend_from_slice(&filler_toks[..take]);
            }
            prompt.extend_from_slice(&n_ids);
            let target_post = prompt.len() + post_n;
            while prompt.len() < target_post {
                let take = (target_post - prompt.len()).min(filler_toks.len());
                prompt.extend_from_slice(&filler_toks[..take]);
            }
            prompt.extend_from_slice(&q_ids);

            q4.reset_state(&gpu)?;
            let mut out1 = Vec::new();
            let t1 = Instant::now();
            let st1 = if q4.has_mtp && n_draft > 0 {
                q4.generate_stream_mtp(&gpu, &prompt, 48, n_draft, &mut |t| {
                    out1.push(t);
                    t != 248046 && t != 151645
                })?
            } else {
                q4.generate_stream(&gpu, &prompt, 48, None, &mut |t| {
                    out1.push(t);
                    t != 248046 && t != 151645
                })?
            };
            let dt1 = t1.elapsed().as_secs_f64();
            let dec1_s = (dt1 - st1.prefill_secs).max(1e-9);
            let text1 = tok.decode(&out1).unwrap_or_default();
            println!(
                "[long @{:6} tok] prefill={:.1} t/s ({:.2}s) | decode={:.2} t/s ({} tok, acc={}/{}) | needle_582139={} | reply={:?}",
                prompt.len(),
                prompt.len() as f64 / st1.prefill_secs.max(1e-9),
                st1.prefill_secs,
                out1.len().saturating_sub(1) as f64 / dec1_s,
                out1.len(),
                st1.accepted,
                st1.drafted,
                text1.contains("582139"),
                text1.trim()
            );
            return Ok(());
        }

        if pp_len > 0 || do_profile_pp {
            let n = if pp_len > 0 { pp_len } else { 512 };
            let text = std::fs::read_to_string("README.md").unwrap_or_else(|_| "The quick brown fox jumps over the lazy dog. ".repeat(100));
            let mut ids = tok.encode(&text)?;
            while ids.len() < n {
                let ext = ids.clone();
                ids.extend_from_slice(&ext);
            }
            if do_profile_pp {
                // `--pos 0,16384,32768` profiles several positions in one load, `--only gdn,moe` only those
                // categories, and `--fill` prefills real tokens up to the last position first: without it the
                // history is empty there, and sparse attention picks unrealistic blocks.
                let list = |name: &str| flag_str(name).unwrap_or_default();
                let positions = list("--pos").split(',').filter(|s| !s.is_empty()).map(|s| s.parse::<usize>())
                    .collect::<std::result::Result<Vec<_>, _>>().map_err(|e| anyhow::anyhow!("--pos: {e}"))?;
                let positions = if positions.is_empty() { vec![0] } else { positions };
                let only = list("--only");
                let only: Vec<&str> = only.split(',').filter(|s| !s.is_empty()).collect();
                let last = positions.iter().max().unwrap() + n;
                anyhow::ensure!(last < ctx as usize, "--pos + --pp must stay below --ctx {ctx}");
                let fill = if has("--fill") { last } else { n };
                let ids: Vec<u32> = ids.iter().copied().cycle().take(fill).collect();
                q4.reset_state(&gpu)?;
                let t_fill = Instant::now();
                let _ = q4.prefill_fast(&gpu, &ids, false)?;
                println!("prefilled {fill} tokens in {:.2} s", t_fill.elapsed().as_secs_f64());
                q4.reset_state(&gpu)?;
                for &pos in &positions {
                    q4.profile_prefill_only(&gpu, pos, n, &only)?;
                }
                return Ok(());
            }
            ids.truncate(n);
            q4.reset_state(&gpu)?;
            let _ = q4.prefill_fast(&gpu, &ids, false)?;
            let mut wall_s = 0.0;
            for _ in 0..3 {
                q4.reset_state(&gpu)?;
                let t0 = Instant::now();
                let _ = q4.prefill_fast(&gpu, &ids, false)?;
                wall_s += t0.elapsed().as_secs_f64();
            }
            wall_s /= 3.0;
            println!("[pp{n} Vulkan] wall={:.2} t/s ({:.1} ms)", n as f64 / wall_s, wall_s * 1e3);
            return Ok(());
        }

        if do_parity || !do_profile && ppl_file.is_none() {
            let ids = tok.encode(&flag_str("--text").unwrap_or_else(|| "The capital of France is".to_string()))?;
            q4.reset_state(&gpu)?;
            let mut plain_toks = Vec::new();
            let t_pl = Instant::now();
            let p_st = q4.generate_stream(&gpu, &ids, n_gen, None, &mut |t| {
                plain_toks.push(t);
                true
            })?;
            let pl_dec_s = (t_pl.elapsed().as_secs_f64() - p_st.prefill_secs).max(1e-9);
            println!(
                "[plain] {:.2} tok/s | gen={} | text={:?}",
                plain_toks.len() as f64 / pl_dec_s,
                plain_toks.len(),
                tok.decode(&plain_toks)
            );
            if q4.dflash2.is_some() || (q4.has_mtp && n_draft > 0) {
                q4.reset_state(&gpu)?;
                let mut spec_toks = Vec::new();
                let eff_nd = q4
                    .dflash2
                    .as_ref()
                    .map(|d| d.cfg.block_size - 1)
                    .unwrap_or(n_draft);
                let t_sp = Instant::now();
                let s_st = q4.generate_stream_spec(
                    &gpu,
                    Some(&sc),
                    &ids,
                    n_gen,
                    eff_nd,
                    None,
                    None,
                    &[],
                    &mut |t| {
                        spec_toks.push(t);
                        true
                    },
                )?;
                let sp_dec_s = (t_sp.elapsed().as_secs_f64() - s_st.prefill_secs).max(1e-9);
                println!(
                    "[spec ] {:.2} tok/s (acc {}/{} = {:.1}%, {:.2} tok/round) | parity={} | gen={} draft={:.3}s verify={:.3}s | text={:?}",
                    spec_toks.len() as f64 / sp_dec_s,
                    s_st.accepted,
                    s_st.drafted,
                    100.0 * s_st.accepted as f64 / s_st.drafted.max(1) as f64,
                    spec_toks.len() as f64 / s_st.rounds.max(1) as f64,
                    plain_toks == spec_toks,
                    spec_toks.len(),
                    s_st.draft_secs,
                    s_st.verify_secs,
                    tok.decode(&spec_toks)
                );
            }
        }

        if do_profile {
            q4.reset_state(&gpu)?;
            q4.profile_categories(&gpu, 760, prof_pos)?;
            if q4.replay_ssm && q4.batch_m >= 2 {
                // One-draft MTP commits either the input alone or the input and accepted draft.
                for kept in [1, 2] {
                    let mut secs = 0.0;
                    for _ in 0..4 {
                        q4.step_verify_slice(&gpu, &[760, 760], prof_pos, None)?;
                        secs += q4.commit_state(&gpu, kept)?;
                    }
                    println!("[replay kept={kept}] {:.3} ms/round", secs * 1000.0 / 4.0);
                }
            }
        }

        if let Some(ref fpath) = ppl_file {
            let text = std::fs::read_to_string(Path::new(fpath)).context("read ppl file")?;
            let mut ids = tok.encode(&text)?;
            let limit = (ctx as usize - 1).min(flag_u64("--max-tokens", 512) as usize);
            ids.truncate(limit + 1);
            q4.reset_state(&gpu)?;
            let mut nll = 0.0f64;
            let mut n_tok = 0usize;
            for pos in 0..ids.len() - 1 {
                let (_, logits, _) = q4.step_logits(&gpu, ids[pos], pos as u32)?;
                let target = ids[pos + 1] as usize;
                let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let lse = max_l as f64 + logits.iter().map(|&v| ((v - max_l) as f64).exp()).sum::<f64>().ln();
                nll += lse - logits[target] as f64;
                n_tok += 1;
            }
            println!("PPL Vulkan ({fpath}, {n_tok} tok): ppl={:.4}", (nll / n_tok as f64).exp());
        }
        if let Some(st) = q4.moe_stream_stats() {
            println!(
                "moe-stream: hit_rate={:.2}% (hits={} misses={}) read={:.1} MiB slots={}/{} full_layer_pf={}",
                st.hit_rate() * 100.0,
                st.hits,
                st.misses,
                st.bytes_read as f64 / (1u64 << 20) as f64,
                st.resident_slots,
                st.total_slots,
                st.full_layer_prefills
            );
        }
        let _ = q4.flush_moe_profile();
        return Ok(());
    }

    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (prof_pos, do_profile, do_profile_pp, model_path, ple_path, draft_path, dflash_path, peer_raw, ctx, n_draft, n_gen, explicit_gen, pp_len, long_test, do_parity, do_sampled, ppl_file, pp_size, tp_size, devices_spec);
        anyhow::bail!("perf_qwen4 requires `--features cuda` or `--features vulkan`")
    }
}
