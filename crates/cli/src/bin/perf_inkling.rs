//! GPU benchmark & accuracy harness for Inkling 2 Mini in `lunatic-local` (Vulkan `.gguf` & CUDA HF safetensors).
//! Run (CUDA `sm_120a` / RTX 5090):
//!   ./target/release/perf_inkling --model /models/Inkling-2-Mini [--iters 128] [--no-draft]
//!   ./target/release/perf_inkling --model /models/Inkling-2-Mini --pp 512 [--pp 4096]
//!   ./target/release/perf_inkling --model /models/Inkling-2-Mini --ppl README.md
//!   ./target/release/perf_inkling --model /models/Inkling-2-Mini --verify-parity
use anyhow::{bail, Result};
use std::path::Path;
#[cfg(any(feature = "vulkan", feature = "cuda"))]
use tokenizer::Tokenizer;

#[cfg(feature = "cuda")]
fn open_plain_for_parity(
    model_path: &Path,
    ctx: usize,
    chunk: usize,
    opts: cuda::CudaOpts,
    tp: usize,
    devices: Option<&str>,
    peer: Option<&cuda::cluster::PeerSpec>,
) -> Result<cuda::CudaEngine> {
    if let Some(p) = peer {
        cuda::CudaEngine::open_inkling_cluster(model_path, None, ctx, chunk, opts.with_mtp(false), p)
    } else {
        cuda::CudaEngine::open_auto(model_path, None, ctx, chunk, opts.with_mtp(false), 1, tp, devices)
    }
}

#[cfg(feature = "cuda")]
fn verify_host_rejection_marginal(cfg: &cuda::CudaSampleCfg) -> Result<()> {
    let mut logits = [0.0f32; 32];
    for (i, slot) in logits.iter_mut().enumerate() {
        *slot = 3.2 - (i as f32) * 0.27;
    }
    let trials = 30_000usize;
    let mut base_counts = [0usize; 32];
    let mut rng_base = 0x9E37_79B9_7F4A_7C15_u64;
    for _ in 0..trials {
        let t = cuda::runner::sample_host_logits(&logits, cfg, &mut rng_base) as usize;
        base_counts[t] += 1;
    }
    for draft_tok in [0u32, 4, 29] {
        let mut spec_counts = [0usize; 32];
        let mut rng_spec = 0xD1B5_4A32_D192_ED03_u64 ^ (draft_tok as u64 + 1);
        for _ in 0..trials {
            let (_, t) = cuda::runner::accept_or_resample_host(&logits, draft_tok, cfg, &mut rng_spec);
            spec_counts[t as usize] += 1;
        }
        for i in 0..logits.len() {
            if base_counts[i] == 0 && spec_counts[i] != 0 {
                bail!(
                    "sampled marginal check leaked out-of-support token {i} for draft={draft_tok}"
                );
            }
            let p_base = base_counts[i] as f64 / trials as f64;
            let p_spec = spec_counts[i] as f64 / trials as f64;
            if (p_base - p_spec).abs() > 0.015 {
                bail!(
                    "sampled marginal mismatch for draft={draft_tok} tok={i}: base={p_base:.4} vs spec={p_spec:.4}"
                );
            }
        }
    }
    Ok(())
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;

    #[test]
    fn verify_parity_plain_runner_preserves_all_cuda_opts_and_chunk() -> Result<()> {
        if !cuda::runtime::has_cuda_gpu() {
            return Ok(());
        }
        let dir = tempfile::tempdir()?;
        cuda::toy_ckpt::write_toy_checkpoint(dir.path(), false, true)?;
        let opts = cuda::CudaOpts::fast(true);
        let plain = open_plain_for_parity(dir.path(), 512, 64, opts, 1, None, None)?;
        assert!(!plain.has_mtp());
        assert_eq!(plain.opts(), opts.with_mtp(false));
        assert!(plain.kv_fp8());
        assert_eq!(plain.chunk(), 64);
        Ok(())
    }

    #[test]
    fn verify_sampled_marginal_check_holds_for_parity_sample_cfg() -> Result<()> {
        let cfg = cuda::CudaSampleCfg {
            temp: 0.6,
            top_k: 20,
            top_p: 0.95,
            min_p: 0.0,
            presence_penalty: 0.0,
        };
        verify_host_rejection_marginal(&cfg)
    }
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn run_cuda(
    model_path: &Path,
    draft_path: Option<&Path>,
    tp_size: usize,
    devices_spec: Option<&str>,
    peer_spec: Option<&cuda::cluster::PeerSpec>,
    n_iters: u32,
    no_draft: bool,
    bf16: bool,
    kv_bf16: bool,
    ctx: usize,
    chunk: usize,
    pp_len: usize,
    niah_len: usize,
    ppl_path: Option<String>,
    verify_parity: bool,
    prompt_override: Option<String>,
    effort_override: Option<String>,
    verify_sampled: bool,
    cuda_sample: Option<(cuda::CudaSampleCfg, u64)>,
) -> Result<()> {
    let tok = if model_path.is_dir() {
        Tokenizer::from_hf_dir(model_path)?
    } else {
        let sc_path = model_path.with_extension("qsc");
        let g = gguf::Gguf::open(model_path)?;
        let stale = sidecar::Sidecar::open(&sc_path).map_or(true, |s| s.needs_rebuild(&g));
        if stale {
            println!("building sidecar {}...", sc_path.display());
            sidecar::build(&g, &sc_path, 4096)?;
        }
        Tokenizer::from_gguf(&g)?
    };
    let t0 = std::time::Instant::now();
    let want_mtp = !no_draft && (model_path.is_dir() || draft_path.is_some());
    let mut opts = cuda::CudaOpts::fast(want_mtp);
    if bf16 {
        opts.disable_fp8_weights();
    }
    if kv_bf16 {
        opts.kv_fp8 = false;
        opts.fp8_prefill_attn_auto = false;
    }
    let mut runner = if let Some(peer) = peer_spec {
        cuda::CudaEngine::open_inkling_cluster(model_path, draft_path, ctx, chunk, opts, peer)?
    } else {
        cuda::CudaEngine::open_auto(
            model_path,
            draft_path,
            ctx,
            chunk,
            opts,
            1,
            tp_size,
            devices_spec,
        )?
    };
    let draft_name = if !runner.has_mtp() {
        "plain"
    } else if model_path.is_dir() && draft_path.is_some() {
        "DFlash2"
    } else {
        "DSpark"
    };
    let load_s = t0.elapsed().as_secs_f64();
    let vram_gib = runner.vram_used_bytes() as f64 / (1u64 << 30) as f64;
    println!(
        "CudaEngine loaded in {:.2}s on {} ({:?}) | ctx={} chunk={} mtp={} fp8_in={} kv_fp8={} | max_rank_VRAM={:.2} GiB",
        load_s,
        runner.device_summary(),
        runner.sm(),
        ctx,
        chunk,
        runner.has_mtp(),
        runner.opts().fp8_dense_in,
        runner.kv_fp8(),
        vram_gib
    );

    if niah_len > 0 {
        let prefix_str = "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>Read the archival telemetry log below carefully and answer the question at the end.\n";
        let hay_str = "Telemetry log entry: Subsystem thermal nominal at 41.2C, coolant pressure 2.4 bar, bus voltage 12.08V, packet loss 0.00%, CRC parity verified across all active lanes.\n";
        let needle_str = "\n[CALIBRATION NOTE] The primary sensor calibration serial number for Station Vega is 739184. Record serial number 739184.\n";
        let suffix_str = "\nQuestion: What is the primary sensor calibration serial number for Station Vega? State the exact 6-digit number.<|end_message|><|message_model|><|content_text|>";

        let p_ids = tok.encode(prefix_str)?;
        let h_ids = tok.encode(hay_str)?;
        let n_ids = tok.encode(needle_str)?;
        let s_ids = tok.encode(suffix_str)?;

        let overhead = p_ids.len() + n_ids.len() + s_ids.len();
        let hay_budget = niah_len.saturating_sub(overhead);
        let needle_before = hay_budget / 4; // 25% depth!
        let mut full_ids = Vec::with_capacity(niah_len + 64);
        full_ids.extend_from_slice(&p_ids);
        while full_ids.len() < p_ids.len() + needle_before {
            let take = (p_ids.len() + needle_before - full_ids.len()).min(h_ids.len());
            full_ids.extend_from_slice(&h_ids[..take]);
        }
        let needle_pos = full_ids.len();
        full_ids.extend_from_slice(&n_ids);
        while full_ids.len() + s_ids.len() < niah_len {
            let take = (niah_len - s_ids.len() - full_ids.len()).min(h_ids.len());
            full_ids.extend_from_slice(&h_ids[..take]);
        }
        full_ids.extend_from_slice(&s_ids);
        let total_prompt = full_ids.len();
        println!(
            "NIAH long-context eval: prompt={} tokens (needle '739184' at pos={}, {:.1}% depth), ctx={ctx}, kv_fp8={}",
            total_prompt,
            needle_pos,
            100.0 * needle_pos as f64 / total_prompt as f64,
            runner.kv_fp8()
        );

        // Warmup CUDA graphs on a tiny 32-token prompt first so long-context decode starts with hot graphs!
        runner.reset()?;
        let warm_ids = tok.encode(&serve::Engine::render_chat_inkling(None, &[("user".into(), "Count 1 to 10.".into())]))?;
        let _ = runner.generate_stream(&warm_ids, 24, None, &mut |_| true)?;
        runner.reset()?;

        // Prefill all but final chunk in 65,536-token progress bands, then generate_stream on the final slice!
        let tail_len = total_prompt.min(chunk);
        let head_len = total_prompt - tail_len;
        let t_pre_all = std::time::Instant::now();
        let mut cur = 0usize;
        let band = 65_536usize;
        while cur < head_len {
            let next = (cur + band).min(head_len);
            let tb = std::time::Instant::now();
            let _ = runner.prefill(&full_ids[cur..next], runner.has_mtp())?;
            let bs_s = tb.elapsed().as_secs_f64();
            println!(
                "  prefill {:6}..{:6}: {:7.1} tok/s ({:.2}s, cum {:.1}s, VRAM {:.2} GiB)",
                cur,
                next,
                (next - cur) as f64 / bs_s,
                bs_s,
                t_pre_all.elapsed().as_secs_f64(),
                runner.vram_used_bytes() as f64 / (1u64 << 30) as f64
            );
            cur = next;
        }

        let t_gen = std::time::Instant::now();
        let eos = tok.eos();
        let mut is_content = |t| t != eos && t != 200_010;
        let (ans_ids, stats) = runner.generate_stream(&full_ids[head_len..], 64, None, &mut is_content)?;
        let gen_wall = t_gen.elapsed().as_secs_f64();
        let prefill_total = t_pre_all.elapsed().as_secs_f64() - (gen_wall - stats.prefill_secs);
        let dec_wall = (gen_wall - stats.prefill_secs).max(1e-6);
        let ans_txt = tok.decode(&ans_ids)?;
        let pass = ans_txt.contains("739184");
        let acc_pct = if stats.drafted > 0 { 100.0 * stats.accepted as f64 / stats.drafted as f64 } else { 0.0 };
        println!("NIAH answer ({} tok): {:?}", ans_ids.len(), ans_txt);
        println!(
            "NIAH PASS={} | prefill {} tok in {:.2}s ({:.1} tok/s) | decode = {:.2} tok/s ({:.2} ms/tok, accept {}/{} = {:.1}%) | VRAM = {:.2} GiB",
            pass,
            total_prompt,
            prefill_total,
            total_prompt as f64 / prefill_total,
            ans_ids.len() as f64 / dec_wall,
            1000.0 * dec_wall / ans_ids.len().max(1) as f64,
            stats.accepted,
            stats.drafted,
            acc_pct,
            runner.vram_used_bytes() as f64 / (1u64 << 30) as f64
        );
        if !pass {
            bail!("NIAH failed: expected '739184' in {:?}", ans_txt);
        }

        full_ids.extend(ans_ids.iter().copied().take_while(|&t| is_content(t)));
        full_ids.extend(tok.encode(concat!(
            "<|end_message|><|content_model_end_sampling|><|message_user|><|content_text|>",
            "Now write a concise Python binary search function and explain its complexity.",
            "<|end_message|><|message_model|><|content_text|>",
        ))?);
        const FOLLOW: usize = 128;
        const PLAIN: usize = 32;
        if full_ids.len() + (FOLLOW - 1) + PLAIN <= ctx {
            runner.reset()?;
            let t_ds = std::time::Instant::now();
            let (ds_out, ds_stats) = runner.generate_stream(&full_ids, FOLLOW, None, &mut |_| true)?;
            let ds_dec = (t_ds.elapsed().as_secs_f64() - ds_stats.prefill_secs).max(1e-6);
            let ds_acc = if ds_stats.drafted > 0 { 100.0 * ds_stats.accepted as f64 / ds_stats.drafted as f64 } else { 0.0 };
            println!(
                "Long-ctx ({}K) {draft_name} tg{FOLLOW}: {:.2} tok/s ({:.2} ms/tok, accept {}/{} = {:.1}%)",
                total_prompt / 1024,
                ds_out.len() as f64 / ds_dec,
                1000.0 * ds_dec / ds_out.len() as f64,
                ds_stats.accepted,
                ds_stats.drafted,
                ds_acc
            );
            let mut m1_tok = *ds_out.last().unwrap_or(&371);
            let t_m1 = std::time::Instant::now();
            for _ in 0..PLAIN {
                let p = runner.pos();
                m1_tok = runner.step_m1(m1_tok, p)?;
            }
            let m1_s = t_m1.elapsed().as_secs_f64();
            println!(
                "Long-ctx ({}K) plain m=1 tg{PLAIN}: {:.2} tok/s ({:.2} ms/tok)",
                total_prompt / 1024,
                PLAIN as f64 / m1_s,
                1000.0 * m1_s / PLAIN as f64
            );
        }
        return Ok(());
    }

    if let Some(pf) = ppl_path {
        let text = std::fs::read_to_string(&pf)?;
        let mut ids = tok.encode(&text)?;
        if ids.len() > 1400 {
            ids.truncate(1400);
        }
        let n = ids.len();
        println!("PPL eval on {pf}: {n} tokens (crossing SWA-1024 + tau boundary!)");
        runner.reset()?;
        let mut nll_all = 0.0f64;
        let mut nll_pre = 0.0f64;
        let mut c_pre = 0usize;
        let mut nll_post = 0.0f64;
        let mut c_post = 0usize;
        let mut top1_hits = 0usize;

        for pos in 0..n - 1 {
            let (pred, logits) = runner.step_logits(ids[pos], pos)?;
            let target_id = ids[pos + 1] as usize;
            if pred as usize == target_id {
                top1_hits += 1;
            }
            let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let lse: f64 = logits.iter().map(|&v| ((v - mx) as f64).exp()).sum::<f64>().ln() + mx as f64;
            let nll = lse - logits[target_id] as f64;
            nll_all += nll;
            if pos < 1024 {
                nll_pre += nll;
                c_pre += 1;
            } else {
                nll_post += nll;
                c_post += 1;
            }
            if pos == 511 {
                let mut pairs: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
                pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
                let top5: Vec<(usize, f64)> = pairs[..5]
                    .iter()
                    .map(|&(i, v)| (i, ((v as f64 - lse) * 1e4).round() / 1e4))
                    .collect();
                println!("lunatic-local CUDA pos=511  top-5: {top5:?}");
            }
        }
        println!(
            "lunatic-local CUDA PPL ({} predicted toks): overall = {:.4} | pos<1024 ({c_pre}) = {:.4} | pos>=1024 ({c_post}) = {:.4} | top1 = {:.2}%",
            n - 1,
            (nll_all / (n - 1) as f64).exp(),
            (nll_pre / c_pre.max(1) as f64).exp(),
            (nll_post / c_post.max(1) as f64).exp(),
            100.0 * top1_hits as f64 / (n - 1) as f64,
        );

        let (last_tok, logits) = runner.step_logits(ids[n - 1], n - 1)?;
        {
            let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let lse: f64 = logits.iter().map(|&v| ((v - mx) as f64).exp()).sum::<f64>().ln() + mx as f64;
            let mut pairs: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
            pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
            let top5: Vec<(usize, f64)> = pairs[..5]
                .iter()
                .map(|&(i, v)| (i, ((v as f64 - lse) * 1e4).round() / 1e4))
                .collect();
            println!("lunatic-local CUDA pos={} top-5: {top5:?}", n - 1);
        }
        let mut plain_cont = vec![last_tok];
        let mut cur = last_tok;
        for i in 0..31usize {
            cur = runner.step_m1(cur, n + i)?;
            plain_cont.push(cur);
        }
        println!("post-{n} plain continuation (32 tok): {:?}", tok.decode(&plain_cont)?);
        if runner.has_mtp() {
            runner.reset()?;
            let (spec_cont, stats) = runner.generate_stream(&ids, 32, None, &mut |_| true)?;
            println!(
                "post-{n} {draft_name} continuation match: {} (accept {}/{} = {:.1}%)",
                spec_cont == plain_cont,
                stats.accepted,
                stats.drafted,
                if stats.drafted > 0 { 100.0 * stats.accepted as f64 / stats.drafted as f64 } else { 0.0 }
            );
        }
        return Ok(());
    }

    if verify_parity {
        let prompts = [
            "What is 17 * 23? Reply with just the number and a one-sentence check.",
            "Write a concise Python implementation of binary search and explain its time complexity.",
            "Explain how TLS 1.3 handshakes achieve 1-RTT key exchange in three short bullet points.",
            "Write a Rust function that merges two sorted slices into a Vec<i32> without extra sorting.",
            "Summarize the trade-off between B-trees and LSM-trees for write-heavy storage engines.",
        ];
        let had_mtp = runner.has_mtp();
        let vocab_cap = tok.vocab_size();
        let eos_id = tok.eos();
        let mut spec_outs = Vec::with_capacity(prompts.len());
        let sample_ref = if verify_sampled {
            Some((
                cuda::CudaSampleCfg { temp: 0.6, top_k: 20, top_p: 0.95, min_p: 0.0, presence_penalty: 0.0 },
                42u64,
            ))
        } else {
            None
        };
        for p in &prompts {
            let rendered = serve::Engine::render_chat_inkling(None, &[("user".into(), (*p).into())]);
            let ids = tok.encode(&rendered)?;
            runner.reset()?;
            let sref = sample_ref.as_ref().map(|(c, s)| (c, *s));
            spec_outs.push(runner.generate_stream(&ids, 96, sref, &mut |t| t != eos_id && t != 200_010)?);
        }
        drop(runner);

        let mut plain_runner = open_plain_for_parity(model_path, ctx, chunk, opts, tp_size, devices_spec, peer_spec)?;
        let mut exact_matches = 0usize;
        let mut total_rounds = 0usize;
        let mut total_drafted = 0usize;
        let mut total_accepted = 0usize;
        for (pi, (p, (s_out, stats))) in prompts.iter().zip(spec_outs).enumerate() {
            let rendered = serve::Engine::render_chat_inkling(None, &[("user".into(), (*p).into())]);
            let ids = tok.encode(&rendered)?;
            plain_runner.reset()?;
            let sref = sample_ref.as_ref().map(|(c, s)| (c, *s));
            let (p_out, _) = plain_runner.generate_stream(&ids, 96, sref, &mut |t| t != eos_id && t != 200_010)?;
            let same = p_out == s_out;
            if same {
                exact_matches += 1;
            }
            let common = p_out.iter().zip(&s_out).take_while(|(a, b)| a == b).count();
            if !same && !verify_sampled {
                println!(
                    "prompt #{pi}: first mismatch at output {common} (zero based), plain={:?} speculative={:?}",
                    p_out.get(common), s_out.get(common)
                );
            }
            if verify_sampled {
                if s_out.is_empty() || p_out.is_empty() {
                    bail!(
                        "sampled verification produced empty output on prompt #{pi} (plain={}, spec={})",
                        p_out.len(),
                        s_out.len()
                    );
                }
                for (lbl, seq) in [("plain", &p_out), ("speculative", &s_out)] {
                    let interior = &seq[..seq.len().saturating_sub(1)];
                    if let Some(&bad) = seq
                        .iter()
                        .find(|&&t| (t as usize) >= vocab_cap)
                        .or_else(|| interior.iter().find(|&&t| t == eos_id || t == 200_010))
                    {
                        bail!("sampled verification {lbl} emitted invalid/stop token {bad} on prompt #{pi}");
                    }
                    let _ = tok.decode(seq)?;
                }
                if stats.accepted > stats.drafted {
                    bail!(
                        "sampled verification invalid stats on prompt #{pi}: accepted {} > drafted {}",
                        stats.accepted,
                        stats.drafted
                    );
                }
                total_rounds += stats.rounds;
                total_drafted += stats.drafted;
                total_accepted += stats.accepted;
            }
            let acc_pct = if stats.drafted > 0 { 100.0 * stats.accepted as f64 / stats.drafted as f64 } else { 0.0 };
            println!(
                "prompt #{pi}: exact={same} common={}/{} accept={}/{} ({acc_pct:.1}%)",
                common,
                p_out.len(),
                stats.accepted,
                stats.drafted
            );
        }
        if verify_sampled {
            let no_spec_sampled = std::env::var("INK_NO_SPEC_SAMPLED")
                .is_ok_and(|v| matches!(v.as_str(), "1" | "true" | "yes"));
            if had_mtp && opts.adaptive_spec && !no_spec_sampled {
                if total_rounds == 0 || total_drafted == 0 {
                    bail!(
                        "sampled verification expected active speculative drafting, got rounds={total_rounds} drafted={total_drafted}"
                    );
                }
            }
            verify_host_rejection_marginal(&sample_ref.as_ref().unwrap().0)?;
            if tp_size == 1 && exact_matches != prompts.len() {
                bail!("sampled TP=1 verification disagreed with plain decoding ({exact_matches}/{})", prompts.len());
            }
            let tot_acc_pct = if total_drafted > 0 {
                100.0 * total_accepted as f64 / total_drafted as f64
            } else {
                0.0
            };
            println!(
                "5-prompt plain vs {draft_name} sampled summary: {}/{} valid outputs, accept={total_accepted}/{total_drafted} ({tot_acc_pct:.1}%), host rejection marginal verified ({exact_matches}/{} exact; CPU xorshift vs GPU Philox)",
                prompts.len(),
                prompts.len(),
                prompts.len(),
            );
        } else {
            println!("5-prompt plain vs {draft_name} greedy summary: {exact_matches}/5 exact");
            if exact_matches != prompts.len() {
                bail!("greedy verification disagreed with plain decoding");
            }
        }
        return Ok(());
    }

    if pp_len > 0 {
        let mut prompt: Vec<u32> = (0..pp_len).map(|i| 371 + (i as u32 % 100)).collect();
        runner.reset()?;
        let _ = runner.prefill(&prompt, false)?;
        runner.reset()?;
        let n_reps = 3usize;
        let t_pp = std::time::Instant::now();
        for _ in 0..n_reps {
            prompt[0] += 1;
            runner.reset()?;
            let _ = runner.prefill(&prompt, false)?;
        }
        let secs = t_pp.elapsed().as_secs_f64() / n_reps as f64;
        println!(
            "lunatic-local CUDA prefill (pp{pp_len}, chunk={chunk}): {:.2} tok/s ({:.2} ms total, VRAM={:.2} GiB)",
            pp_len as f64 / secs,
            secs * 1000.0,
            runner.vram_used_bytes() as f64 / (1u64 << 30) as f64
        );
        return Ok(());
    }

    let prompt_str = match prompt_override {
        Some(p) => serve::Engine::render_chat_inkling_effort(
            None,
            &[("user".to_string(), p)],
            effort_override.as_deref(),
        ),
        None => serve::Engine::render_chat_inkling(
            None,
            &[(
                "user".to_string(),
                "Write a concise Python implementation of binary search and explain its time complexity step by step.".to_string(),
            )],
        ),
    };
    let prompt = tok.encode(&prompt_str)?;

    let sref = cuda_sample.as_ref().map(|(c, s)| (c, *s));
    // Warmup pass (captures both m=1 and bs=8 CUDA Graphs!)
    runner.reset()?;
    let _ = runner.generate_stream(&prompt, 24, sref, &mut |_| true)?;

    // Timed steady-state pass (CUDA Graphs hot)
    runner.reset()?;
    let t_wall = std::time::Instant::now();
    let (out, stats) = runner.generate_stream(&prompt, n_iters as usize, sref, &mut |_| true)?;
    let wall = t_wall.elapsed().as_secs_f64();
    let decode_wall = (wall - stats.prefill_secs).max(1e-6);
    let n_gen = out.len();
    let vram_after = runner.vram_used_bytes() as f64 / (1u64 << 30) as f64;
    if std::env::args().any(|a| a == "--dump-tokens") {
        println!("tokens: {}", out.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(" "));
        if let Ok(text) = tok.decode(&out) {
            println!("text: {text}");
        }
    }

    if runner.has_mtp() {
        let acc_pct = if stats.drafted > 0 { 100.0 * stats.accepted as f64 / stats.drafted as f64 } else { 0.0 };
        let mean_len = if stats.rounds > 0 { (stats.accepted + stats.rounds) as f64 / stats.rounds as f64 } else { 1.0 };
        println!(
            "lunatic-local CUDA {draft_name} (bs=8, {n_gen} tok, prompt={} tok): decode = {:.2} tok/s ({:.2} ms/tok) | total = {:.2} tok/s | VRAM = {:.2} GiB",
            prompt.len(),
            n_gen as f64 / decode_wall,
            1000.0 * decode_wall / n_gen as f64,
            n_gen as f64 / wall,
            vram_after
        );
        println!(
            "  accept = {}/{} ({:.1}%, mean {:.2} tok/round, {} rounds) | verify={:.1}ms draft={:.1}ms prefill={:.1}ms",
            stats.accepted,
            stats.drafted,
            acc_pct,
            mean_len,
            stats.rounds,
            stats.verify_secs * 1000.0,
            stats.draft_secs * 1000.0,
            stats.prefill_secs * 1000.0,
        );
    } else {
        println!(
            "lunatic-local CUDA plain (m=1, {n_gen} tok, prompt={} tok): decode = {:.2} tok/s ({:.2} ms/tok) | total = {:.2} tok/s | prefill = {:.1}ms | VRAM = {:.2} GiB",
            prompt.len(),
            n_gen as f64 / decode_wall,
            1000.0 * decode_wall / n_gen as f64,
            n_gen as f64 / wall,
            stats.prefill_secs * 1000.0,
            vram_after
        );
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().skip(1).any(|a| a == "--help" || a == "-h") {
        println!(
            "perf_inkling ({}) — Inkling-2-Mini CUDA / Vulkan / Metal benchmark, parity & perplexity harness

USAGE:
  perf_inkling --model <MODEL.gguf | CKPT_DIR> [OPTIONS]

OPTIONS:
  --model <PATH>                  Path to Inkling-2 GGUF or HuggingFace safetensors directory
  --draft <PATH>                  Inco DFlash2 directory for native Inkling, or DSpark GGUF for GGUF
  --no-draft                      Disable speculative decoding (`M=1` baseline)
  --n-draft <N>                   Draft tokens per round
  --spec-margin <FLOAT>           Near-lossless top-1 logit margin (e.g. 0.7)
  --iters <N>                     Tokens to decode [default: 128]
  --pp <N>                        Prompt prefill benchmark token count
  --ctx <TOKENS>                  Context capacity [default: 32768 on CUDA]
  --tp <1|2|4>                    CUDA tensor-parallel GPU count [default: 1]
  --devices <d0[,d1]>             CUDA device ordinals
  --ppl <TEXT_FILE>               Evaluate perplexity over a text file
  --niah <TOKENS>                 Run long-context Needle-In-A-Haystack evaluation
  --verify-parity                 Run greedy parity verification fixtures
  --temp <F>                      Sampling temperature (0 = greedy) [default: 0]
  --seed <N>                      Sampling seed [default: 1]
  --dump-tokens                   Print generated token ids (space-separated)
  --prompt <TEXT>                 Override the bench prompt (diagnostic)
  --effort <LEVEL>                reasoning_effort for --prompt (e.g. low|medium|high|max)",
            env!("CARGO_PKG_VERSION")
        );
        return Ok(());
    }
    let flag_u32 = |name: &str, default: u32| -> u32 {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    };
    let flag_str = |name: &str| -> Option<String> {
        args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
    };

    let model_str = flag_str("--model").unwrap_or_else(|| "models/Inkling-2-Mini-UD-IQ4_XS.gguf".into());
    let model = Path::new(&model_str);
    let n_iters = flag_u32("--iters", 128);
    let no_draft = args.iter().any(|a| a == "--no-draft");
    let bf16 = args.iter().any(|a| a == "--bf16");
    let kv_bf16 = args.iter().any(|a| a == "--kv-bf16");
    let _kv_fp8 = args.iter().any(|a| a == "--kv-fp8");
    let ppl_path = flag_str("--ppl");
    let pp_len = flag_u32("--pp", 0) as usize;
    let niah_len = flag_u32("--niah", 0) as usize;
    let verify_sampled = args.iter().any(|a| a == "--verify-sampled");
    let verify_parity = args.iter().any(|a| a == "--verify-parity") || verify_sampled;
    let sampled_flag = args.iter().any(|a| a == "--sampled");
    let temp = flag_str("--temp")
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(if sampled_flag { 0.6 } else { 0.0 });
    let seed = flag_u32("--seed", if sampled_flag { 42 } else { 1 }) as u64;
    let dump_tokens = args.iter().any(|a| a == "--dump-tokens");
    let sample_cfg = if temp > 0.0 {
        Some(model::sample::SampleCfg { temp, top_k: 40, top_p: 0.95, min_p: 0.0, presence_penalty: 0.0 })
    } else {
        None
    };
    let peer_raw = flag_str("--peer").or_else(|| {
        std::env::var("LUNATIC_PEER")
            .ok()
            .filter(|s| !s.trim().is_empty())
    });
    let tp_size = if peer_raw.is_some() {
        let t = flag_u32("--tp", 2) as usize;
        anyhow::ensure!(t == 2, "--peer requires --tp 2 (got --tp {t})");
        2
    } else {
        flag_u32("--tp", 1).max(1) as usize
    };
    let devices_spec = flag_str("--devices");
    let draft_opt = flag_str("--draft");
    let prompt_override = flag_str("--prompt");
    let effort_override = flag_str("--effort");
    if let Some(sm) = flag_str("--spec-margin") {
        // FIXME: Audit that the environment access only happens in single-threaded code.
        unsafe { std::env::set_var("INK_SPEC_MARGIN", sm) };
    }

    let use_cuda_for_model = {
        #[cfg(feature = "cuda")]
        {
            model.is_dir() || !cfg!(feature = "vulkan") || tp_size > 1 || cuda::runtime::has_cuda_gpu()
        }
        #[cfg(not(feature = "cuda"))]
        {
            false
        }
    };

    if model.is_dir() || use_cuda_for_model {
        let _ = (seed, dump_tokens, &sample_cfg);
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
            let default_ctx = (niah_len + 4096).max(32_768);
            let ctx = flag_u32("--ctx", default_ctx as u32) as usize;
            let local_tp = if peer_spec.is_some() { 1 } else { tp_size };
            let min_vram = cuda::runtime::min_device_total_vram_bytes(local_tp, devices_spec.as_deref());
            let default_chunk = if min_vram > 0 && min_vram <= 18 * (1usize << 30) {
                if tp_size <= 1 { 512 } else { 1024 }
            } else if tp_size <= 1 && ctx > cuda::runner::AUTO_FP8_KV_CTX_THRESHOLD {
                1024
            } else {
                4096
            };
            let chunk = flag_u32("--chunk", default_chunk as u32) as usize;
            let cuda_sample = (temp > 0.0).then_some((
                cuda::CudaSampleCfg { temp, top_k: 20, top_p: 0.95, min_p: 0.0, presence_penalty: 0.0 },
                seed,
            ));
            return run_cuda(
                model,
                draft_opt.as_deref().map(Path::new),
                tp_size,
                devices_spec.as_deref(),
                peer_spec.as_ref(),
                n_iters,
                no_draft,
                bf16,
                kv_bf16,
                ctx,
                chunk,
                pp_len,
                niah_len,
                ppl_path,
                verify_parity,
                prompt_override,
                effort_override,
                verify_sampled,
                cuda_sample,
            );
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (tp_size, devices_spec, draft_opt, n_iters, no_draft, bf16, kv_bf16, ppl_path, pp_len, niah_len, verify_parity, verify_sampled, &prompt_override, &effort_override);
            bail!("{} requires `--features cuda`", model.display());
        }
    }

    #[cfg(feature = "vulkan")]
    {
        use gguf::Gguf;
        use model::dspark::DsparkConfig;
        use model::dspark_gpu::DsparkGpu;
        use model::inkling::InklingConfig;
        use model::inkling_gpu::InklingGpu;

        let n_draft = if no_draft { 0 } else { flag_u32("--n-draft", 3) as usize };
        let draft_path = if no_draft { None } else { flag_str("--draft") };
        let default_ctx = if niah_len > 0 {
            (niah_len + 4096) as u32
        } else if pp_len > 2048 {
            (pp_len + 256) as u32
        } else {
            8192
        };
        let ctx = flag_u32("--ctx", default_ctx);
        let batch_m = flag_u32("--batch-m", if draft_path.is_some() { (n_draft + 1) as u32 } else { 4 }) as usize;
        let do_prof = args.iter().any(|a| a == "--profile");

        let g = Gguf::open(model)?;
        let cfg = InklingConfig::from_gguf(&g)?;
        let sc_align: u64 = if cfg!(target_os = "macos") { 16384 } else { 4096 };
        let gpu = vk::Gpu::new()?;
        let sc = model::weight_image::open(&g, &gpu, sc_align, 0)?;

        let t0 = std::time::Instant::now();
        let mut graph = InklingGpu::new_with_batch(&g, &cfg, &sc, &gpu, ctx, batch_m)?;
        if std::env::var_os("INK_FULL_BAR").is_some() {
            graph.elide_barriers = false;
        }

        if niah_len > 0 {
            let tok = Tokenizer::from_gguf(&g)?;
            let prefix_str = "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>Read the archival telemetry log below carefully and answer the question at the end.\n";
            let hay_str = "Telemetry log entry: Subsystem thermal nominal at 41.2C, coolant pressure 2.4 bar, bus voltage 12.08V, packet loss 0.00%, CRC parity verified across all active lanes.\n";
            let needle_str = "\n[CALIBRATION NOTE] The primary sensor calibration serial number for Station Vega is 739184. Record serial number 739184.\n";
            let suffix_str = "\nQuestion: What is the primary sensor calibration serial number for Station Vega? State the exact 6-digit number.<|end_message|><|message_model|><|content_text|>";
            let p_ids = tok.encode(prefix_str)?;
            let h_ids = tok.encode(hay_str)?;
            let n_ids = tok.encode(needle_str)?;
            let s_ids = tok.encode(suffix_str)?;
            let overhead = p_ids.len() + n_ids.len() + s_ids.len();
            let hay_budget = niah_len.saturating_sub(overhead);
            let needle_before = hay_budget / 4;
            let mut full_ids = Vec::with_capacity(niah_len + 64);
            full_ids.extend_from_slice(&p_ids);
            while full_ids.len() < p_ids.len() + needle_before {
                let take = (p_ids.len() + needle_before - full_ids.len()).min(h_ids.len());
                full_ids.extend_from_slice(&h_ids[..take]);
            }
            let needle_pos = full_ids.len();
            full_ids.extend_from_slice(&n_ids);
            while full_ids.len() + s_ids.len() < niah_len {
                let take = (niah_len - s_ids.len() - full_ids.len()).min(h_ids.len());
                full_ids.extend_from_slice(&h_ids[..take]);
            }
            full_ids.extend_from_slice(&s_ids);
            let total_prompt = full_ids.len();
            println!(
                "NIAH long-context eval: prompt={} tokens (needle '739184' at pos={}, {:.1}% depth), ctx={ctx}, {:.2} GiB GPU",
                total_prompt,
                needle_pos,
                100.0 * needle_pos as f64 / total_prompt as f64,
                gpu.allocated.load(std::sync::atomic::Ordering::Relaxed) as f64 / (1u64 << 30) as f64,
            );
            let eos = tok.eos();
            let t_niah = std::time::Instant::now();
            let (ans_ids, prefill_s, dec_s, accepted, drafted) = if let Some(dp) = draft_path {
                let g_dft = Gguf::open(Path::new(&dp))?;
                let dcfg = DsparkConfig::from_gguf(&g_dft)?;
                let mut dspark = DsparkGpu::new(&g_dft, &dcfg, &graph, &gpu, ctx, n_draft)?;
                graph.reset_state(&gpu)?;
                dspark.reset(&gpu)?;
                let (out, stats) = graph.generate_stream_spec(
                    &gpu,
                    &g,
                    &mut dspark,
                    &full_ids,
                    64,
                    None,
                    &mut |t| t != eos && t != 200_010,
                )?;
                let wall = t_niah.elapsed().as_secs_f64();
                (out, stats.prefill_secs, (wall - stats.prefill_secs).max(1e-6), stats.accepted, stats.drafted)
            } else {
                graph.reset_state(&gpu)?;
                let t_pf = std::time::Instant::now();
                let (first_opt, _) = graph.prefill(&gpu, &full_ids, 0, true)?;
                let pf_s = t_pf.elapsed().as_secs_f64();
                let t_dec = std::time::Instant::now();
                let mut out = Vec::new();
                let mut cur = first_opt.unwrap();
                let mut pos = total_prompt as u32;
                for _ in 0..64usize {
                    if cur == eos || cur == 200_010 {
                        break;
                    }
                    out.push(cur);
                    if pos >= ctx {
                        break;
                    }
                    let (nt, _) = graph.step(&gpu, &g, cur, pos)?;
                    cur = nt;
                    pos += 1;
                }
                (out, pf_s, t_dec.elapsed().as_secs_f64().max(1e-6), 0, 0)
            };
            let ans_txt = tok.decode(&ans_ids)?;
            let pass = ans_txt.contains("739184");
            println!("NIAH answer ({} tok): {:?}", ans_ids.len(), ans_txt);
            println!(
                "NIAH PASS={} | prefill {} tok in {:.2}s ({:.1} tok/s) | decode = {:.2} tok/s ({:.2} ms/tok, accept {}/{})",
                pass,
                total_prompt,
                prefill_s,
                total_prompt as f64 / prefill_s.max(1e-6),
                ans_ids.len() as f64 / dec_s,
                1000.0 * dec_s / ans_ids.len().max(1) as f64,
                accepted,
                drafted,
            );
            if !pass {
                bail!("NIAH failed: expected '739184' in {:?}", ans_txt);
            }
            return Ok(());
        }

        if verify_parity {
            let tok = Tokenizer::from_gguf(&g)?;
            let eos = tok.eos();
            let prompts = [
                "What is 17 * 23? Reply with just the number and a one-sentence check.",
                "Write a concise Python implementation of binary search and explain its time complexity.",
                "Explain how TLS 1.3 handshakes achieve 1-RTT key exchange in three short bullet points.",
                "Write a Rust function that merges two sorted slices into a Vec<i32> without extra sorting.",
                "Summarize the trade-off between B-trees and LSM-trees for write-heavy storage engines.",
            ];
            let mut dspark = if let Some(ref dp) = draft_path {
                let g_dft = Gguf::open(Path::new(dp))?;
                let dcfg = DsparkConfig::from_gguf(&g_dft)?;
                Some(DsparkGpu::new(&g_dft, &dcfg, &graph, &gpu, ctx, n_draft)?)
            } else {
                None
            };
            let mut exact_matches = 0usize;
            for (pi, p) in prompts.iter().enumerate() {
                let rendered = serve::Engine::render_chat_inkling(None, &[("user".into(), (*p).into())]);
                let ids = tok.encode(&rendered)?;
                // Plain prefill + M=1 greedy reference
                graph.reset_state(&gpu)?;
                let mut plain_out = Vec::new();
                let _ = graph.generate_stream(&gpu, &g, &ids, 96, None, &mut |t| {
                    if t == eos || t == 200_010 {
                        return false;
                    }
                    plain_out.push(t);
                    true
                })?;

                if let Some(ref mut ds) = dspark {
                    graph.reset_state(&gpu)?;
                    ds.reset(&gpu)?;
                    let mut spec_out = Vec::new();
                    let (_, stats) = graph.generate_stream_spec(&gpu, &g, ds, &ids, 96, None, &mut |t| {
                        if t == eos || t == 200_010 {
                            return false;
                        }
                        spec_out.push(t);
                        true
                    })?;
                    let same = plain_out == spec_out;
                    if same {
                        exact_matches += 1;
                    }
                    let common = plain_out.iter().zip(&spec_out).take_while(|(a, b)| a == b).count();
                    let acc_pct = if stats.drafted > 0 { 100.0 * stats.accepted as f64 / stats.drafted as f64 } else { 0.0 };
                    println!(
                        "prompt #{pi}: exact={same} common={}/{} accept={}/{} ({acc_pct:.1}%)",
                        common,
                        plain_out.len(),
                        stats.accepted,
                        stats.drafted,
                    );
                } else {
                    // Compare M=1 step-by-step prefill vs tiled GEMM prefill
                    graph.reset_state(&gpu)?;
                    let mut last = 0u32;
                    for (i, &id) in ids.iter().enumerate() {
                        let (nt, _) = graph.step(&gpu, &g, id, i as u32)?;
                        last = nt;
                    }
                    let mut m1_out = Vec::new();
                    let mut cur = last;
                    for i in 0..96usize {
                        if cur == eos || cur == 200_010 {
                            break;
                        }
                        m1_out.push(cur);
                        let (nt, _) = graph.step(&gpu, &g, cur, (ids.len() + i) as u32)?;
                        cur = nt;
                    }
                    let same = plain_out == m1_out;
                    if same {
                        exact_matches += 1;
                    }
                    let common = plain_out.iter().zip(&m1_out).take_while(|(a, b)| a == b).count();
                    println!("prompt #{pi} (prefill vs M=1): exact={same} common={}/{}", common, plain_out.len());
                }
            }
            println!(
                "5-prompt {} parity summary: {exact_matches}/5 exact",
                if dspark.is_some() { "plain vs DSpark greedy" } else { "prefill vs M=1 greedy" }
            );
            if exact_matches != prompts.len() {
                bail!("parity check failed: {exact_matches}/5 exact");
            }
            return Ok(());
        }

        if let Some(pf) = ppl_path {
            let text = std::fs::read_to_string(&pf)?;
            let tok = Tokenizer::from_gguf(&g)?;
            let mut ids = tok.encode(&text)?;
            if ids.len() > 1400 {
                ids.truncate(1400);
            }
            let n = ids.len();
            println!("PPL eval on {pf}: {n} tokens (crossing SWA-1024 + tau boundary!)");
            graph.reset_state(&gpu)?;
            let mut nll_all = 0.0f64;
            let mut nll_pre = 0.0f64;
            let mut c_pre = 0usize;
            let mut nll_post = 0.0f64;
            let mut c_post = 0usize;
            let mut top1_hits = 0usize;
            for pos in 0..n - 1 {
                let (pred, _) = graph.step(&gpu, &g, ids[pos], pos as u32)?;
                let logits = graph.read_softcapped_logits(&gpu)?;
                let target_id = ids[pos + 1] as usize;
                if pred as usize == target_id {
                    top1_hits += 1;
                }
                let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let lse: f64 = logits.iter().map(|&v| ((v - mx) as f64).exp()).sum::<f64>().ln() + mx as f64;
                let nll = lse - logits[target_id] as f64;
                nll_all += nll;
                if pos < 1024 {
                    nll_pre += nll;
                    c_pre += 1;
                } else {
                    nll_post += nll;
                    c_post += 1;
                }
                if pos == 511 {
                    let mut pairs: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
                    pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
                    let top5: Vec<(usize, f64)> = pairs[..5].iter().map(|&(i, v)| (i, ((v as f64 - lse) * 1e4).round() / 1e4)).collect();
                    println!("lunatic-local pos=511  top-5: {top5:?}");
                }
            }
            println!(
                "lunatic-local PPL ({} predicted toks): overall = {:.4} | pos<1024 ({c_pre}) = {:.4} | pos>=1024 ({c_post}) = {:.4} | top1 = {:.2}%",
                n - 1,
                (nll_all / (n - 1) as f64).exp(),
                (nll_pre / c_pre.max(1) as f64).exp(),
                (nll_post / c_post.max(1) as f64).exp(),
                100.0 * top1_hits as f64 / (n - 1) as f64,
            );
            // Plain reference: fresh prefill + M=1 greedy continuation, matching the spec path's
            // prefill exactly (reusing the PPL-eval M=1 state would conflate prefill-vs-M=1 numerics
            // with DSpark correctness).
            graph.reset_state(&gpu)?;
            let (last_tok_opt, _) = graph.prefill(&gpu, &ids, 0, true)?;
            let mut cur = last_tok_opt.unwrap();
            let mut plain_cont = vec![cur];
            for i in 0..31usize {
                let (nt, _) = graph.step(&gpu, &g, cur, (n + i) as u32)?;
                plain_cont.push(nt);
                cur = nt;
            }
            if let Some(dp) = draft_path {
                let g_dft = Gguf::open(Path::new(&dp))?;
                let dcfg = DsparkConfig::from_gguf(&g_dft)?;
                let mut dspark = DsparkGpu::new(&g_dft, &dcfg, &graph, &gpu, ctx, n_draft)?;
                graph.reset_state(&gpu)?;
                dspark.reset(&gpu)?;
                let (spec_cont, stats) = graph.generate_stream_spec(&gpu, &g, &mut dspark, &ids, 32, None, &mut |_| true)?;
                let common = spec_cont.iter().zip(&plain_cont).take_while(|(a, b)| a == b).count();
                println!(
                    "post-{n} DSpark continuation match: {} (common={common}/32, accept {}/{} = {:.1}%, prefill {:.1} tok/s)",
                    spec_cont == plain_cont,
                    stats.accepted,
                    stats.drafted,
                    if stats.drafted > 0 { 100.0 * stats.accepted as f64 / stats.drafted as f64 } else { 0.0 },
                    n as f64 / stats.prefill_secs.max(1e-6),
                );
                if spec_cont != plain_cont {
                    println!("  plain: {:?}", tok.decode(&plain_cont)?);
                    println!("  spec : {:?}", tok.decode(&spec_cont)?);
                }
            }
            return Ok(());
        }

        if let Some(dp) = draft_path {
            let g_dft = Gguf::open(Path::new(&dp))?;
            let dcfg = DsparkConfig::from_gguf(&g_dft)?;
            let mut dspark = DsparkGpu::new(&g_dft, &dcfg, &graph, &gpu, ctx, n_draft)?;
            println!(
                "InklingGpu + DsparkGpu built in {:?} (n_draft={n_draft}, batch_m={batch_m}, {:.2} GiB GPU)",
                t0.elapsed(),
                gpu.allocated.load(std::sync::atomic::Ordering::Relaxed) as f64 / (1u64 << 30) as f64,
            );
            let tok = Tokenizer::from_gguf(&g)?;
            let prompt_str = serve::Engine::render_chat_inkling(
                None,
                &[(
                    "user".to_string(),
                    "Write a concise Python implementation of binary search and explain its time complexity step by step.".to_string(),
                )],
            );
            let prompt = tok.encode(&prompt_str)?;
            graph.reset_state(&gpu)?;
            dspark.reset(&gpu)?;
            let sample_arg = sample_cfg.as_ref().map(|sc| (sc, seed));
            let _ = graph.generate_stream_spec(&gpu, &g, &mut dspark, &prompt, 16, sample_arg, &mut |_| true)?;
            graph.reset_state(&gpu)?;
            dspark.reset(&gpu)?;
            let t_wall = std::time::Instant::now();
            let (out, stats) = graph.generate_stream_spec(&gpu, &g, &mut dspark, &prompt, n_iters as usize, sample_arg, &mut |_| true)?;
            let wall = t_wall.elapsed().as_secs_f64();
            let decode_wall = (wall - stats.prefill_secs).max(1e-6);
            let n_gen = out.len();
            let acc_pct = if stats.drafted > 0 { 100.0 * stats.accepted as f64 / stats.drafted as f64 } else { 0.0 };
            let mean_len = if stats.rounds > 0 { (stats.accepted + stats.rounds) as f64 / stats.rounds as f64 } else { 1.0 };
            if dump_tokens {
                println!("tokens: {}", out.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(" "));
            }
            let mode = if sample_cfg.is_some() { format!("sampled temp={temp} seed={seed}") } else { "greedy".to_string() };
            println!(
                "lunatic-local DSpark ({mode}, n_draft={n_draft}, {n_gen} tok, prompt={} tok): decode = {:.2} tok/s ({:.2} ms/tok) | total = {:.2} tok/s",
                prompt.len(),
                n_gen as f64 / decode_wall,
                1000.0 * decode_wall / n_gen as f64,
                n_gen as f64 / wall,
            );
            println!(
                "  accept = {}/{} ({:.1}%, mean {:.2} tok/round, {} rounds) | verify={:.1}ms draft={:.1}ms inject={:.1}ms prefill={:.1}ms",
                stats.accepted,
                stats.drafted,
                acc_pct,
                mean_len,
                stats.rounds,
                stats.verify_secs * 1000.0,
                stats.draft_secs * 1000.0,
                stats.inject_secs * 1000.0,
                stats.prefill_secs * 1000.0,
            );
            if do_prof {
                graph.profile_batch_categories(&gpu, &g, out[0], prompt.len() as u32)?;
            }
            return Ok(());
        }

        if pp_len > 0 {
            let prompt: Vec<u32> = (0..pp_len).map(|i| 371 + (i as u32 % 100)).collect();
            graph.reset_state(&gpu)?;
            let _ = graph.prefill(&gpu, &prompt[..pp_len.min(64)], 0, false)?;
            graph.reset_state(&gpu)?;
            let t_pp = std::time::Instant::now();
            let (_, gpu_secs) = graph.prefill(&gpu, &prompt, 0, true)?;
            let secs = t_pp.elapsed().as_secs_f64();
            println!(
                "lunatic-local prefill (pp{pp_len}, tiled GEMM): {:.2} tok/s ({:.2} ms/tok, {:.1} ms wall / {:.1} ms gpu)",
                pp_len as f64 / secs,
                1000.0 * secs / pp_len as f64,
                secs * 1000.0,
                gpu_secs * 1000.0
            );
            if do_prof {
                graph.reset_state(&gpu)?;
                graph.profile_prefill(&gpu, &prompt)?;
            }
            return Ok(());
        }

        if let Some(ref sc) = sample_cfg {
            // Sampled plain path: generate_stream handles temp > 0 (M=1, no speculation).
            // Same chat prompt as the DSpark bench so the distributions are comparable.
            let tok = Tokenizer::from_gguf(&g)?;
            let prompt_str = serve::Engine::render_chat_inkling(
                None,
                &[(
                    "user".to_string(),
                    "Write a concise Python implementation of binary search and explain its time complexity step by step.".to_string(),
                )],
            );
            let prompt = tok.encode(&prompt_str)?;
            graph.reset_state(&gpu)?;
            let t_wall = std::time::Instant::now();
            let out = graph.generate_stream(&gpu, &g, &prompt, n_iters as usize, Some((sc, seed)), &mut |_| true)?;
            let wall = t_wall.elapsed().as_secs_f64();
            println!(
                "lunatic-local decode (sampled temp={temp}, seed={seed}, {n_iters} tok): wall = {:.2} ms/tok ({:.2} tok/s)",
                1000.0 * wall / out.len() as f64,
                out.len() as f64 / wall,
            );
            if dump_tokens {
                println!("tokens: {}", out.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(" "));
            }
            return Ok(());
        }
        let mut tok = 371u32;
        for pos in 0..16u32 {
            let (nt, _) = graph.step(&gpu, &g, tok, pos)?;
            tok = nt;
        }
        let t_wall = std::time::Instant::now();
        let mut gpu_secs = 0.0f64;
        for i in 0..n_iters {
            let (nt, s) = graph.step(&gpu, &g, tok, 16 + i)?;
            tok = nt;
            gpu_secs += s;
        }
        let wall = t_wall.elapsed().as_secs_f64();
        println!(
            "lunatic-local decode ({n_iters} tok): wall = {:.2} ms/tok ({:.2} tok/s) | gpu = {:.2} ms/tok ({:.2} tok/s)",
            1000.0 * wall / n_iters as f64,
            n_iters as f64 / wall,
            1000.0 * gpu_secs / n_iters as f64,
            n_iters as f64 / gpu_secs,
        );
        if do_prof {
            graph.profile_categories(&gpu, &g, tok, 16 + n_iters)?;
        }
        return Ok(());
    }
    #[cfg(not(feature = "vulkan"))]
    bail!("{} is a GGUF file; rebuild perf_inkling with `--features vulkan`", model.display());
}
