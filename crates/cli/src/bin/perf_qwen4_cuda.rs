//! CUDA benchmark & bit-exact parity harness for Qwen4 (`Qwen4-35B-A3B`).
//!
//! Usage:
//!   ./target/release/perf_qwen4_cuda --model /path/to/Qwen4-35B-A3B-NVFP4 [--draft /path/to/Qwen4-35B-A3B-Dflash2]
//!       [--iters 128] [--ctx 32768] [--chunk 1024] [--no-draft] [--bf16] [--kv-bf16] [--nvfp4-moe]
//!       [--sampled] [--print-ids] [--pp 4096] [--verify-parity | --verify-sampled] [--niah 65536]

use anyhow::Result;
#[cfg(feature = "cuda")]
use std::path::Path;

fn main() -> Result<()> {
    #[cfg(not(feature = "cuda"))]
    {
        anyhow::bail!("perf_qwen4 requires `--features cuda` (e.g. CUDA_SM=sm_120a cargo build --release --no-default-features --features cuda --bin perf_qwen4)");
    }

    #[cfg(feature = "cuda")]
    {
        let args: Vec<String> = std::env::args().skip(1).collect();
        let flag_str = |name: &str| -> Option<String> {
            args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
        };
        let flag_usize = |name: &str, def: usize| -> usize {
            flag_str(name).and_then(|v| v.parse().ok()).unwrap_or(def)
        };
        let has = |name: &str| args.iter().any(|a| a == name);

        let model_str = flag_str("--model").ok_or_else(|| anyhow::anyhow!("--model <dir> required"))?;
        let draft_str = flag_str("--draft");
        let iters = flag_usize("--iters", 128);
        let ctx = flag_usize("--ctx", 32768);
        let tp_size = flag_usize("--tp", 1).max(1);
        let devices_spec = flag_str("--devices");
        let def_chunk = cuda::runtime::default_prefill_chunk(
            tp_size,
            cuda::runtime::min_device_total_vram_bytes(tp_size, devices_spec.as_deref()),
        );
        let chunk = flag_usize("--chunk", def_chunk);
        let pp_len = flag_usize("--pp", 0);
        let niah_len = flag_usize("--niah", 0);
        let no_draft = has("--no-draft");
        let bf16 = has("--bf16");
        let kv_bf16 = has("--kv-bf16");
        let host_kv = has("--host-kv");
        let no_host_kv = has("--no-host-kv");
        anyhow::ensure!(
            !(host_kv && no_host_kv),
            "--host-kv and --no-host-kv cannot both be set"
        );
        let slots = flag_usize("--slots", 1).max(1);
        let prompt_len = flag_usize("--prompt-len", 0);
        let shared_prefix = has("--shared-prefix");
        if slots > 1 {
            unsafe { std::env::set_var("LUNATIC_SLOTS", slots.to_string()) };
        }
        let verify_sampled = has("--verify-sampled");
        let verify_parity = has("--verify-parity") || verify_sampled;

        let model_dir = Path::new(&model_str);
        let draft_path = draft_str.as_deref().map(Path::new);
        let tok = tokenizer::Tokenizer::from_hf_dir(model_dir)?;

        let mut opts = cuda::CudaOpts::fast(!no_draft);
        opts.qwen4_nvfp4_moe |= has("--nvfp4-moe");
        if host_kv {
            opts.host_kv_mode = cuda::runtime::HostKvMode::ForceOn;
        } else if no_host_kv {
            opts.host_kv_mode = cuda::runtime::HostKvMode::ForceOff;
        }
        if bf16 {
            opts.disable_fp8_weights();
        }
        if kv_bf16 {
            opts.kv_fp8 = false;
        }

        enum Runner {
            Tp1(Box<cuda::Qwen4Cuda>),
            Tp2(Box<cuda::engine::Tp2Qwen4Hf>),
        }
        impl Runner {
            fn open(dir: &Path, draft: Option<&Path>, ctx: usize, chunk: usize, opts: cuda::CudaOpts, tp: usize, devs: Option<&str>) -> Result<Self> {
                if tp > 1 {
                    anyhow::ensure!(tp == 2, "perf_qwen4_cuda supports --tp 1 or --tp 2");
                    Ok(Self::Tp2(Box::new(cuda::engine::Tp2Qwen4Hf::open(dir, draft, ctx, chunk, opts, devs)?)))
                } else {
                    Ok(Self::Tp1(Box::new(cuda::Qwen4Cuda::open(dir, draft, ctx, chunk, opts)?)))
                }
            }
            fn summary(&self) -> String {
                match self {
                    Self::Tp1(r) => {
                        let hkv = if r.host_kv_enabled() {
                            format!(" host_kv={:.2}GiB", r.host_kv_bytes() as f64 / (1u64 << 30) as f64)
                        } else {
                            String::new()
                        };
                        format!("TP=1 ({}, {:?}) | slots={} chunk={} dflash2={} dev_ple={} kv_fp8={} experts={}{hkv} | VRAM={:.2} GiB",
                            r.device_name(), r.sm(), r.num_slots(), r.chunk, r.has_draft(), r.has_device_ple(), r.kv_fp8(), r.experts_precision().label(), r.vram_used_bytes() as f64 / (1u64 << 30) as f64)
                    }
                    Self::Tp2(r) => {
                        let [v0, v1] = r.vram_used_bytes_per_rank().unwrap_or([0, 0]);
                        let hkv = if r.host_kv_enabled() {
                            format!(" host_kv={:.2}GiB", r.host_kv_bytes() as f64 / (1u64 << 30) as f64)
                        } else {
                            String::new()
                        };
                        format!("TP=2 ({} + {}, {:?}) | dflash2={} kv_fp8={} experts={}{hkv} | max_rank_VRAM={:.2} GiB",
                            r.device_names()[0], r.device_names()[1], r.transport_mode(), r.has_draft(), r.kv_fp8(), r.experts_precision().label(), v0.max(v1) as f64 / (1u64 << 30) as f64)
                    }
                }
            }
            fn slot_ctx_cap(&self) -> usize {
                match self { Self::Tp1(r) => r.slot_ctx_cap(), Self::Tp2(r) => r.slot_ctx_cap() }
            }
            fn reset(&mut self) -> Result<()> {
                match self { Self::Tp1(r) => r.reset(), Self::Tp2(r) => r.reset() }
            }
            fn generate_stream(&mut self, ids: &[u32], max_new: usize, sample: Option<(&cuda::CudaSampleCfg, u64)>, on_tok: &mut dyn FnMut(u32) -> bool) -> Result<cuda::CudaSpecStats> {
                match self {
                    Self::Tp1(r) => r.generate_stream(ids, max_new, sample, on_tok),
                    Self::Tp2(r) => r.generate_stream(ids, max_new, sample, on_tok),
                }
            }
        }

        let t0 = std::time::Instant::now();
        let mut runner = Runner::open(model_dir, draft_path, ctx, chunk, opts, tp_size, devices_spec.as_deref())?;
        let load_s = t0.elapsed().as_secs_f64();
        println!(
            "Qwen4Cuda loaded in {:.2}s | ctx={} | {}",
            load_s,
            runner.slot_ctx_cap(),
            runner.summary(),
        );

        let render = |user: &str, effort: &str| -> Result<Vec<u32>> {
            let msgs = vec![serve::qwen4_chat::Qwen4Message {
                role: "user".into(),
                content: vec![serve::qwen4_chat::Qwen4ContentPart::Text(user.into())],
                ..Default::default()
            }];
            let (ids, _) = serve::qwen4_chat::render_qwen4_tokens(&tok, &msgs, None, None, Some(effort))?;
            Ok(ids)
        };

        let cfg = cuda::CudaSampleCfg { temp: 0.6, top_k: 20, top_p: 0.95, min_p: 0.0, presence_penalty: 0.0 };
        let sampled = (&cfg, 7632647173703958409u64);
        if verify_parity {
            let sample = verify_sampled.then_some(sampled);
            let mut rounds = 0;
            let prompts = [
                ("math", "What is 17 * 19? Reply with just the number.", "off"),
                ("code", "Write a clean Python LRU cache class with get and put in O(1).", "off"),
                ("prose", "Explain why the sky is blue in two short paragraphs.", "off"),
            ];
            let mut spec_outputs = Vec::new();
            for (name, p, eff) in &prompts {
                let ids = render(p, eff)?;
                runner.reset()?;
                let mut out = Vec::new();
                let st = runner.generate_stream(&ids, 64, sample, &mut |t| {
                    if t == tok.eos() || tok.extra_stops().contains(&t) {
                        return false;
                    }
                    out.push(t);
                    true
                })?;
                rounds += st.rounds;
                println!(
                    "[spec]  {name:<6}: {} tok, {:.1} tok/s (acc={}/{}, {:.2} tok/rnd)",
                    out.len(),
                    out.len() as f64 / st.verify_secs.max(1e-6),
                    st.accepted,
                    st.drafted,
                    if st.rounds > 0 { (st.accepted + st.rounds) as f64 / st.rounds as f64 } else { 1.0 }
                );
                spec_outputs.push(out);
            }
            drop(runner);

            let mut plain_opts = opts;
            plain_opts.load_mtp = false;
            let mut plain = Runner::open(model_dir, None, ctx, chunk, plain_opts, tp_size, devices_spec.as_deref())?;
            let mut exact = 0usize;
            for ((name, p, eff), spec_toks) in prompts.iter().zip(&spec_outputs) {
                let ids = render(p, eff)?;
                plain.reset()?;
                let mut out = Vec::new();
                let st = plain.generate_stream(&ids, 64, sample, &mut |t| {
                    if t == tok.eos() || tok.extra_stops().contains(&t) {
                        return false;
                    }
                    out.push(t);
                    true
                })?;
                let matched = out == *spec_toks;
                if matched {
                    exact += 1;
                }
                println!(
                    "[plain] {name:<6}: {} tok, {:.1} tok/s | parity={}",
                    out.len(),
                    out.len() as f64 / st.verify_secs.max(1e-6),
                    if matched { "EXACT" } else { "MISMATCH" }
                );
                if !matched {
                    println!("  spec : {:?}", tok.decode(spec_toks).unwrap_or_default());
                    println!("  plain: {:?}", tok.decode(&out).unwrap_or_default());
                }
            }
            println!("Parity summary: {exact}/{} exact", prompts.len());
            anyhow::ensure!(rounds > 0, "no DFlash2 rounds ran during verification");
            anyhow::ensure!(exact == prompts.len(), "DFlash2 token parity mismatch");
            return Ok(());
        }

        if pp_len > 0 {
            let base = tok.encode("Telemetry log entry: Subsystem thermal nominal at 41.2C, coolant pressure 2.4 bar, bus voltage 12.08V, CRC parity verified.\n")?;
            let mut ids = Vec::with_capacity(pp_len);
            while ids.len() < pp_len {
                let take = (pp_len - ids.len()).min(base.len());
                ids.extend_from_slice(&base[..take]);
            }
            runner.reset()?;
            let st = runner.generate_stream(&ids, 1, None, &mut |_| false)?;
            let dt = st.prefill_secs.max(1e-6);
            println!("pp{pp_len}: {:.2}s -> {:.1} tok/s", dt, pp_len as f64 / dt);
            return Ok(());
        }

        if niah_len > 0 {
            let hay = tok.encode("Telemetry log entry: Subsystem thermal nominal at 41.2C, coolant pressure 2.4 bar, bus voltage 12.08V, CRC parity verified.\n")?;
            let needle = tok.encode("\n[CALIBRATION NOTE] The secret passcode for Station Vega is 739184. Remember 739184.\n")?;
            let mut ids = tok.tokenize_segment("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n", true)?;
            let suffix = tok.tokenize_segment("\nQuestion: What is the secret passcode for Station Vega? Reply with just the 6-digit number.<|im_end|>\n<|im_start|>assistant\n<think></think>", true)?;
            let budget = niah_len.saturating_sub(ids.len() + needle.len() + suffix.len());
            let before = budget / 4;
            while ids.len() < before {
                let take = (before - ids.len()).min(hay.len());
                ids.extend_from_slice(&hay[..take]);
            }
            ids.extend_from_slice(&needle);
            while ids.len() + suffix.len() < niah_len {
                let take = (niah_len - suffix.len() - ids.len()).min(hay.len());
                ids.extend_from_slice(&hay[..take]);
            }
            ids.extend_from_slice(&suffix);
            runner.reset()?;
            let mut out = Vec::new();
            let st = runner.generate_stream(&ids, 32, None, &mut |t| {
                if t == tok.eos() || tok.extra_stops().contains(&t) {
                    return false;
                }
                out.push(t);
                true
            })?;
            let txt = tok.decode(&out)?;
            let pass = txt.contains("739184");
            println!(
                "NIAH {}: prefill={:.1} tok/s ({:.2}s), decode={:.1} tok/s, PASS={} | out={:?}",
                ids.len(),
                ids.len() as f64 / st.prefill_secs.max(1e-6),
                st.prefill_secs,
                out.len() as f64 / st.verify_secs.max(1e-6),
                pass,
                txt.trim()
            );
            anyhow::ensure!(pass, "NIAH failed");
            return Ok(());
        }

        // Multi-slot batched benchmark (`--slots N [--prompt-len L] [--shared-prefix]`)
        if slots > 1 {
            let Runner::Tp1(ref mut r) = runner else {
                anyhow::bail!("--slots > 1 benchmark is supported on --tp 1 only");
            };
            let target_plen = if prompt_len > 0 { prompt_len } else { 256 };
            anyhow::ensure!(
                target_plen + iters + 32 < r.slot_ctx_cap(),
                "prompt_len ({target_plen}) + iters ({iters}) exceeds slot_ctx_cap ({})",
                r.slot_ctx_cap()
            );
            let hay = tok.encode("Telemetry log entry: Subsystem thermal nominal at 41.2C, coolant pressure 2.4 bar, bus voltage 12.08V, CRC parity verified.\n")?;
            let mut prompts: Vec<Vec<u32>> = Vec::with_capacity(slots);
            for s in 0..slots {
                let mut ids = if shared_prefix {
                    tok.tokenize_segment("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n", true)?
                } else {
                    tok.tokenize_segment(
                        &format!("<|im_start|>system\nReasoning effort is set to off. Session #{s}.<|im_end|>\n<|im_start|>user\n"),
                        true,
                    )?
                };
                let tail = tok.tokenize_segment(
                    "\nWrite a concise structured summary of this telemetry log.<|im_end|>\n<|im_start|>assistant\n<think></think>",
                    true,
                )?;
                while ids.len() + tail.len() < target_plen {
                    let take = (target_plen - tail.len() - ids.len()).min(hay.len());
                    ids.extend_from_slice(&hay[..take]);
                }
                ids.extend_from_slice(&tail);
                prompts.push(ids);
            }
            for s in 0..slots {
                r.reset_seq_slot(s)?;
            }
            let sample_opt = has("--sampled").then_some((cfg, 7632647173703958409u64));
            let reqs: Vec<(usize, &[u32], Option<(cuda::CudaSampleCfg, u64)>)> = (0..slots)
                .map(|s| (s, prompts[s].as_slice(), sample_opt.map(|(c, seed)| (c, seed.wrapping_add(s as u64)))))
                .collect();
            let t_pf = std::time::Instant::now();
            let mut cur_toks = r.prefill_ragged_slots(&reqs)?;
            let pf_s = t_pf.elapsed().as_secs_f64().max(1e-6);
            let total_pf_toks: usize = prompts.iter().map(|p| p.len()).sum();
            let slot_ids: Vec<usize> = (0..slots).collect();
            let mut positions: Vec<usize> = prompts.iter().map(|p| p.len()).collect();
            let mut emitted = vec![1usize; slots];
            let use_spec = r.has_draft() && sample_opt.is_none();
            let t_dec = std::time::Instant::now();
            let mut rounds = 0usize;
            while emitted.iter().any(|&e| e < iters) {
                rounds += 1;
                if use_spec {
                    let batch_out = r.step_batched_spec_slots(&slot_ids, &cur_toks, &positions)?;
                    for i in 0..slots {
                        let toks = &batch_out[i];
                        positions[i] += toks.len();
                        emitted[i] += toks.len();
                        if let Some(&last) = toks.last() {
                            cur_toks[i] = last;
                        }
                    }
                } else {
                    let samples: Vec<Option<(cuda::CudaSampleCfg, u64)>> = (0..slots)
                        .map(|s| sample_opt.map(|(c, seed)| (c, seed.wrapping_add((s as u64) ^ ((rounds as u64) << 16)))))
                        .collect();
                    let next = r.step_batched_slots(&slot_ids, &cur_toks, &positions, &samples)?;
                    for i in 0..slots {
                        positions[i] += 1;
                        emitted[i] += 1;
                        cur_toks[i] = next[i];
                    }
                }
            }
            let dec_s = t_dec.elapsed().as_secs_f64().max(1e-6);
            let total_gen: usize = emitted.iter().map(|&e| e.saturating_sub(1)).sum();
            println!(
                "BATCH slots={slots} prompt_len={} shared={} spec={} | prefill={:.1} tok/s ({:.2}s, {} tok) | decode={:.1} tok/s agg ({:.1} tok/s/slot, {} tok in {:.2}s, {} rounds)",
                prompts[0].len(),
                shared_prefix,
                use_spec,
                total_pf_toks as f64 / pf_s,
                pf_s,
                total_pf_toks,
                total_gen as f64 / dec_s,
                (total_gen as f64 / dec_s) / slots as f64,
                total_gen,
                dec_s,
                rounds,
            );
            return Ok(());
        }

        // Standard decode benchmark across 3 representative workloads (code, structured JSON, prose)
        let workloads = [
            ("code", "Write a complete, well-structured Python LRU cache class with get, put, and 5 unit tests.", "off"),
            ("struct", "Generate a JSON array of 15 customer records with id, name, email, tier, and balance fields.", "off"),
            ("prose", "Write a thoughtful essay about how local AI inference changes personal computing.", "off"),
        ];
        let sample = has("--sampled").then_some(sampled);
        // Warmup CUDA graphs
        {
            let warm_ids = render("Count 1 to 10.", "off")?;
            runner.reset()?;
            let _ = runner.generate_stream(&warm_ids, 24, sample, &mut |_| true)?;
        }
        for (name, prompt, eff) in &workloads {
            let ids = render(prompt, eff)?;
            runner.reset()?;
            let mut out = Vec::new();
            let st = runner.generate_stream(&ids, iters, sample, &mut |t| {
                if t == tok.eos() || tok.extra_stops().contains(&t) {
                    return false;
                }
                out.push(t);
                true
            })?;
            let tps = out.len().saturating_sub(1) as f64 / st.verify_secs.max(1e-6);
            let mean_len = if st.rounds > 0 {
                (st.accepted + st.rounds) as f64 / st.rounds as f64
            } else {
                1.0
            };
            println!(
                "{name:<8} | n={:>3} | ttft={:>6.1} ms | decode={:>7.1} tok/s | acc={:>3}/{:<3} ({:.1}%, {:.2} tok/rnd)",
                out.len(),
                st.prefill_secs * 1e3,
                tps,
                st.accepted,
                st.drafted,
                if st.drafted > 0 { 100.0 * st.accepted as f64 / st.drafted as f64 } else { 0.0 },
                mean_len
            );
            if has("--print-ids") {
                println!("ids {name} rounds={} seconds={:.9} {out:?}", st.rounds, st.verify_secs);
            }
            let preview = tok.decode(&out[..out.len().min(32)]).unwrap_or_default();
            println!("  preview: {:?}", preview);
        }
        Ok(())
    }
}
