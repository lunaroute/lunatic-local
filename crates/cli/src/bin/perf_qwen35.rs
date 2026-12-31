//! Benchmark, parity, NIAH, and prefix-cache harness for Qwen3.5-27B / Qwen3.8-27B (`qwen35`)
//! on native CUDA (`TP=1` & PCIe `TP=2`).

use anyhow::{Context, Result};
use std::path::{Path, PathBuf};
use std::time::Instant;

fn main() -> Result<()> {
    #[cfg(not(feature = "cuda"))]
    {
        anyhow::bail!("perf_qwen35 requires `--features cuda`");
    }

    #[cfg(feature = "cuda")]
    {
        let args: Vec<String> = std::env::args().skip(1).collect();
        let flag_u = |name: &str, def: usize| -> usize {
            args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(def)
        };
        let flag_s = |name: &str| -> Option<String> {
            args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
        };
        let has = |name: &str| args.iter().any(|a| a == name);

        let model_path = PathBuf::from(flag_s("--model").unwrap_or_else(|| {
            "models/Qwen3.5-27B-IQ4_XS/Qwen3.5-27B-IQ4_XS.gguf".into()
        }));
        let peer_raw = flag_s("--peer").or_else(|| {
            std::env::var("LUNATIC_PEER")
                .ok()
                .filter(|s| !s.trim().is_empty())
        });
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
        let tp_size = if peer_spec.is_some() {
            let t = flag_u("--tp", 2);
            anyhow::ensure!(t == 2, "--peer requires --tp 2 (got --tp {t})");
            2
        } else {
            flag_u("--tp", 1).max(1)
        };
        let devices_spec = flag_s("--devices");
        let ctx = flag_u("--ctx", 4096);
        let local_tp = if peer_spec.is_some() { 1 } else { tp_size };
        let def_chunk = cuda::runtime::default_prefill_chunk(
            tp_size,
            cuda::runtime::min_device_total_vram_bytes(local_tp, devices_spec.as_deref()),
        );
        let chunk = flag_u("--chunk", def_chunk);
        let iters = flag_u("--iters", 64);
        let prompt_len = flag_u("--prompt-len", 0);
        let prompt_text = flag_s("--prompt").unwrap_or_else(|| {
            "<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n".into()
        });
        let n_draft = if has("--no-draft") { 0 } else { flag_u("--n-draft", 1) };
        let dflash_path = flag_s("--dflash").or_else(|| flag_s("--draft")).map(PathBuf::from);
        let bf16 = has("--bf16");
        let verify_dflash = has("--verify-dflash-parity");
        let do_prefix_test = has("--prefix-test");
        let do_niah = has("--niah");
        let ppl_file = flag_s("--ppl");
        let max_ppl = flag_u("--max-tokens", 256);
        let do_sampled = has("--sampled");
        let verify_mtp = has("--verify-mtp-parity");
        let sample_cfg = cuda::CudaSampleCfg { temp: 0.6, top_k: 20, top_p: 0.95, min_p: 0.0, presence_penalty: 0.0 };
        let sample = do_sampled.then_some((&sample_cfg, 42u64));

        let t0 = Instant::now();
        let is_hf_dir = model_path.is_dir();
        let (g, sc) = if is_hf_dir {
            let (g, sc) = cuda::qwen35_hf::open_or_build_hf_cache(&model_path, bf16)?;
            (g, sc)
        } else {
            let g = gguf::Gguf::open(&model_path)?;
            let sc_path = model_path.with_extension("qsc");
            let sc = match sidecar::Sidecar::open(&sc_path) {
                Ok(s) if !s.needs_rebuild(&g) => s,
                _ => {
                    println!("building sidecar {} ...", sc_path.display());
                    let ts = Instant::now();
                    let h = sidecar::build(&g, &sc_path, 4096)?;
                    println!("built sidecar: {} tensors in {:.1}s", h.tensors.len(), ts.elapsed().as_secs_f64());
                    sidecar::Sidecar::open(&sc_path)?
                }
            };
            (g, sc)
        };
        let tok = if is_hf_dir {
            tokenizer::Tokenizer::from_hf_dir(&model_path)?
        } else {
            tokenizer::Tokenizer::from_gguf(&g)?
        };
        // Qwen 3.x ChatML prompts carry protocol markers; `<think>` / `</think>` are
        // `"special": false` in the HF tokenizers, so only the protocol-segment encoder maps
        // them to their single IDs (raw `encode` splits them into BPE subtokens).
        let enc_proto = |s: &str| if tok.is_qwen35() { tok.tokenize_protocol_segment(s) } else { tok.encode(s) };
        let open_eng = |nd: usize, df: Option<&Path>| -> Result<cuda::CudaEngine> {
            if let Some(ref peer) = peer_spec {
                if is_hf_dir {
                    cuda::CudaEngine::open_qwen35_hf_cluster(&model_path, df, ctx, chunk, nd, bf16, peer)
                } else {
                    cuda::CudaEngine::open_qwen35_cluster(&model_path, df, ctx, chunk, nd, peer)
                }
            } else {
                let mut e = cuda::CudaEngine::open_qwen35_from_loaded(&g, &sc, ctx, chunk, nd, tp_size, devices_spec.as_deref())?;
                if let Some(dp) = df {
                    e.attach_dflash(dp, &g, &sc)?;
                }
                Ok(e)
            }
        };
        let init_df = if verify_dflash { None } else { dflash_path.as_deref() };
        let mut eng = open_eng(n_draft, init_df)?;
        println!(
            "loaded {} CUDA ({}) | ctx={} chunk={} | max_rank_VRAM={:.2} GiB in {:.2}s",
            g.meta.get_str("general.architecture").unwrap_or("qwen35"),
            eng.backend_summary(),
            eng.slot_ctx_cap(),
            eng.chunk(),
            eng.vram_used_bytes() as f64 / (1u64 << 30) as f64,
            t0.elapsed().as_secs_f64()
        );

        if verify_dflash {
            let dp = dflash_path.as_ref().context("--verify-dflash-parity requires --dflash <path>")?;
            let prompts = [
                "<|im_start|>user\nDerive the sum of the first n squares concisely.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                "<|im_start|>user\nWrite a Python function `quicksort(xs)` cleanly.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                "<|im_start|>user\nReturn a JSON array of 10 planets with name, mass_earth, and moons.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
            ];
            let mut plain_outs = Vec::new();
            let mut plain_tps = Vec::new();
            for p in &prompts {
                let ids = enc_proto(p)?;
                eng.reset()?;
                let _ = eng.generate_stream(&ids[..ids.len().min(8)], 2, None, &mut |_| true)?;
                eng.reset()?;
                let tw0 = Instant::now();
                let (out_ids, st) = eng.generate_stream(&ids, iters, sample, &mut |_| true)?;
                let wall_dec = (tw0.elapsed().as_secs_f64() - st.prefill_secs).max(1e-9);
                plain_tps.push(out_ids.len().saturating_sub(1) as f64 / wall_dec);
                plain_outs.push(out_ids);
            }
            eng.attach_dflash(dp, &g, &sc)?;
            println!("Attached DFlash: {} | VRAM={:.2} GiB", eng.backend_summary(), eng.vram_used_bytes() as f64 / (1u64 << 30) as f64);
            for (pi, p) in prompts.iter().enumerate() {
                let ids = enc_proto(p)?;
                eng.reset()?;
                let _ = eng.generate_stream(&ids[..ids.len().min(8)], 2, None, &mut |_| true)?;
                eng.reset()?;
                let tw0 = Instant::now();
                let (df_ids, st) = eng.generate_stream(&ids, iters, sample, &mut |_| true)?;
                let wall_dec = (tw0.elapsed().as_secs_f64() - st.prefill_secs).max(1e-9);
                let df_tps = df_ids.len().saturating_sub(1) as f64 / wall_dec;
                let exact = df_ids.iter().zip(&plain_outs[pi]).take_while(|(a, b)| a == b).count();
                let avg_tok = if st.rounds > 0 { (st.accepted + st.rounds) as f64 / st.rounds as f64 } else { 1.0 };
                let draft_ms = st.draft_secs * 1e3;
                let verify_ms = st.verify_secs * 1e3;
                let other_ms = (wall_dec * 1e3 - draft_ms - verify_ms).max(0.0);
                println!(
                    "DFlash Parity #{pi}: prefix_exact={exact}/{} | plain={:.2} tok/s | dflash={df_tps:.2} tok/s ({:.2}x) | acc={}/{} ({:.1}%, {avg_tok:.2} tok/rnd) | rnd={} draft={draft_ms:.1}ms verify={verify_ms:.1}ms commit={other_ms:.1}ms",
                    plain_outs[pi].len(),
                    plain_tps[pi],
                    df_tps / plain_tps[pi].max(1e-9),
                    st.accepted,
                    st.drafted,
                    100.0 * st.accepted as f64 / st.drafted.max(1) as f64,
                    st.rounds,
                );
                if exact < plain_outs[pi].len() {
                    println!("  plain[..32] = {:?}", &plain_outs[pi][..plain_outs[pi].len().min(32)]);
                    println!("  dflash[..32]= {:?}", &df_ids[..df_ids.len().min(32)]);
                }
            }
            return Ok(());
        }

        if verify_mtp {
            anyhow::ensure!(
                eng.has_mtp(),
                "--verify-mtp-parity requires a model with MTP (`blk.*.nextn.*` or external `mtp*.gguf`)"
            );
            let prompts = [
                "<|im_start|>user\nDerive the sum of the first n squares concisely.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                "<|im_start|>user\nWrite a Python function `quicksort(xs)` cleanly.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                "<|im_start|>user\nReturn a JSON array of 10 planets with name, mass_earth, and moons.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
            ];
            let n_gen = iters.min(64);
            let mut spec_outs = Vec::new();
            let mut spec_tps = Vec::new();
            for p in &prompts {
                let ids = enc_proto(p)?;
                eng.reset()?;
                let tw0 = Instant::now();
                let (out_ids, st) = eng.generate_stream(&ids, n_gen, sample, &mut |t| t != tok.eos())?;
                let wall_dec = (tw0.elapsed().as_secs_f64() - st.prefill_secs).max(1e-9);
                spec_tps.push(out_ids.len().saturating_sub(1) as f64 / wall_dec);
                spec_outs.push(out_ids);
            }
            drop(eng);
            let mut plain = open_eng(0, None)?;
            for (pi, p) in prompts.iter().enumerate() {
                let ids = enc_proto(p)?;
                plain.reset()?;
                let tw0 = Instant::now();
                let (plain_ids, st) = plain.generate_stream(&ids, n_gen, sample, &mut |t| t != tok.eos())?;
                let wall_dec = (tw0.elapsed().as_secs_f64() - st.prefill_secs).max(1e-9);
                let plain_tps = plain_ids.len().saturating_sub(1) as f64 / wall_dec;
                let exact = plain_ids == spec_outs[pi];
                println!(
                    "MTP Parity #{pi}: exact={exact} ({}/{}) | plain={plain_tps:.2} tok/s | mtp={:.2} tok/s ({:.2}x)",
                    spec_outs[pi].len(),
                    plain_ids.len(),
                    spec_tps[pi],
                    spec_tps[pi] / plain_tps.max(1e-9)
                );
                anyhow::ensure!(exact, "MTP parity diverged on prompt #{pi}");
            }
            return Ok(());
        }

        if has("--chat-cache-test") {
            // Emulate the `serve` chat sequence: restore -> generate (MTP) -> save -> restore, with a
            // shared long prefix and a different trailing question per turn (like multi-turn chat).
            let filler = tok.encode("In software systems engineering, caching intermediate representations avoids redundant computation across multi-turn sessions. ")?;
            let plen = prompt_len.max(1024);
            let mut base = enc_proto("<|im_start|>user\nRead this technical background carefully.\n")?;
            while base.len() < plen { base.extend_from_slice(&filler); }
            base.truncate(plen);
            let t1 = tok.encode("What is the capital of France? One sentence.<|im_end|>\n<|im_start|>assistant\n")?;
            let t2 = tok.encode("What is the capital of Germany? One sentence.<|im_end|>\n<|im_start|>assistant\n")?;
            let mut p1 = base.clone(); p1.extend_from_slice(&t1);
            let mut p2 = base.clone(); p2.extend_from_slice(&t2);
            eng.reset()?;
            let (_, st1) = eng.generate_stream(&p1, 16, None, &mut |_| true)?;
            println!("turn1 pf {:.1} ms", st1.prefill_secs * 1e3);
            let reuse = eng.reusable_prefix_len(&p2);
            let hit = eng.restore_prefix_or_reset(&p2, true)?;
            let (_, st2) = eng.chat_stream(&p2, 16, None, &mut |_| true)?;
            println!("chat-cache test (len {} -> reusable {} restore hit {}): turn2 pf {:.1} ms", p2.len(), reuse, hit, st2.prefill_secs * 1e3);
            eng.reset()?;
            let (_, st3) = eng.generate_stream(&p2, 16, None, &mut |_| true)?;
            println!("cold turn2 pf {:.1} ms ({:.1}x)", st3.prefill_secs * 1e3, st3.prefill_secs / st2.prefill_secs.max(1e-9));
            return Ok(());
        }

        if do_niah {
            let target_len = prompt_len.max(4096);
            let needle = " [ARCHIVE RECORD 7741: The secret project passphrase is AMBER-QUARTZ-94812.] ";
            let hay_unit = "Standard engineering log entry: thermal telemetry nominal, memory channels balanced, compute queues drained cleanly without stalls. ";
            let prefix = "<|im_start|>user\nRead the long archive log below and answer the question at the end.\n\n";
            let suffix = "\n\nWhat is the exact secret project passphrase mentioned in ARCHIVE RECORD 7741? Reply with only the passphrase.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
            let hay_toks = tok.encode(hay_unit)?;
            let n_hay_half = (target_len / 2) / hay_toks.len().max(1);
            let mut text = String::from(prefix);
            for _ in 0..n_hay_half { text.push_str(hay_unit); }
            text.push_str(needle);
            for _ in 0..n_hay_half { text.push_str(hay_unit); }
            text.push_str(suffix);
            let ids = enc_proto(&text)?;

            eng.reset()?;
            let tw0 = Instant::now();
            let (out_ids, st) = eng.generate_stream(&ids, iters.min(32), None, &mut |t| t != tok.eos())?;
            let wall_dec = (tw0.elapsed().as_secs_f64() - st.prefill_secs).max(1e-9);
            let dec_toks = out_ids.len().saturating_sub(1);
            let ans = tok.decode(&out_ids).unwrap_or_default();
            let ok = ans.contains("AMBER-QUARTZ-94812");
            println!(
                "NIAH CUDA ({} toks, {}): pass={} | pf {:.2}s ({:.1} tok/s) | dec {:.2} t/s | VRAM={:.2} GiB | ans={:?}",
                ids.len(),
                eng.device_summary(),
                ok,
                st.prefill_secs,
                ids.len() as f64 / st.prefill_secs.max(1e-9),
                if dec_toks > 0 { dec_toks as f64 / wall_dec } else { 0.0 },
                eng.vram_used_bytes() as f64 / (1u64 << 30) as f64,
                ans.trim()
            );
            if !ok { anyhow::bail!("NIAH failed: {ans:?}"); }
            return Ok(());
        }

        if do_prefix_test {
            let filler = tok.encode("In software systems engineering, caching intermediate representations avoids redundant computation across multi-turn sessions. ")?;
            let plen = prompt_len.max(1024);
            let mut base = enc_proto("<|im_start|>user\nRead this technical background carefully.\n")?;
            while base.len() < plen { base.extend_from_slice(&filler); }
            base.truncate(plen);
            let q1 = enc_proto("\nSummarize the topic in five words.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")?;
            let q2 = enc_proto("<|im_start|>user\nNow repeat the single most important term.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")?;
            let mut p1 = base.clone(); p1.extend_from_slice(&q1);

            eng.reset()?;
            let (_, st1) = eng.generate_stream(&p1, 4, None, &mut |_| true)?;
            let mut p2 = p1.clone();
            p2.extend_from_slice(&q2);
            let hit = eng.restore_prefix_or_reset(&p2, false)?;
            let (cached_out, st_hit) = eng.generate_stream(&p2[hit..], 16, None, &mut |_| true)?;

            eng.reset()?;
            let (cold_out, st_cold) = eng.generate_stream(&p2, 16, None, &mut |_| true)?;
            let eq = cached_out.iter().zip(&cold_out).filter(|(a, b)| a == b).count();
            println!(
                "prefix-cache test (len {} -> hit {} [{:.1}%]): cold pf {:.1} ms | cached pf {:.1} ms ({:.1}x faster TTFT) | turn1 pf {:.1} ms | parity {}/16",
                p2.len(),
                hit,
                100.0 * hit as f64 / p2.len() as f64,
                st_cold.prefill_secs * 1e3,
                st_hit.prefill_secs * 1e3,
                st_cold.prefill_secs / st_hit.prefill_secs.max(1e-6),
                st1.prefill_secs * 1e3,
                eq
            );
            return Ok(());
        }

        if let Some(ref fpath) = ppl_file {
            let text = std::fs::read_to_string(Path::new(fpath)).context("read ppl file")?;
            let mut ids = tok.encode(&text)?;
            ids.truncate((ctx - 1).min(max_ppl) + 1);
            eng.reset()?;
            let mut nll = 0.0f64;
            let mut n_tok = 0usize;
            let mut top1_hits = 0usize;
            for pos in 0..ids.len() - 1 {
                let (pred, logits) = eng.step_logits(ids[pos], pos)?;
                let target = ids[pos + 1] as usize;
                if pred as usize == target { top1_hits += 1; }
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
            return Ok(());
        }

        let ids: Vec<u32> = if prompt_len > 0 {
            let base_ids = tok.encode("The quick brown fox jumps over the lazy dog near the sunlit river bank while birds sing softly in the tall oak trees above the quiet valley. ")?;
            let mut v = Vec::with_capacity(prompt_len);
            while v.len() < prompt_len { v.extend_from_slice(&base_ids); }
            v.truncate(prompt_len);
            v
        } else {
            enc_proto(&prompt_text)?
        };
        eng.reset()?;
        let _ = eng.generate_stream(&ids[..ids.len().min(16)], 4, sample, &mut |_| true)?;

        eng.reset()?;
        let tw0 = Instant::now();
        let (out_ids, st) = eng.generate_stream(&ids, iters, sample, &mut |_| true)?;
        let wall_s = tw0.elapsed().as_secs_f64();
        let dec_toks = out_ids.len().saturating_sub(1);
        let wall_dec = (wall_s - st.prefill_secs).max(1e-9);
        let avg_tok = if st.rounds > 0 { (st.accepted + st.rounds) as f64 / st.rounds as f64 } else { 1.0 };
        println!(
            "Qwen35 CUDA ({}): prompt={} tok -> pf={:.1} t/s ({:.1} ms) | tg{}={:.2} t/s ({:.2} ms/tok) | spec={}/{} ({:.1}%, {avg_tok:.2} tok/rnd) | VRAM={:.2} GiB",
            eng.device_summary(),
            ids.len(),
            ids.len() as f64 / st.prefill_secs.max(1e-9),
            st.prefill_secs * 1e3,
            iters,
            dec_toks as f64 / wall_dec,
            1e3 * wall_dec / dec_toks.max(1) as f64,
            st.accepted,
            st.drafted,
            100.0 * st.accepted as f64 / st.drafted.max(1) as f64,
            eng.vram_used_bytes() as f64 / (1u64 << 30) as f64
        );
        if prompt_len == 0 || std::env::var("Q35_SHOW_OUT").ok().as_deref() == Some("1") {
            println!("out_ids ({}): {:?}", out_ids.len(), &out_ids[..out_ids.len().min(48)]);
            println!("text: {:?}", tok.decode(&out_ids).unwrap_or_default());
        }
        Ok(())
    }
}
