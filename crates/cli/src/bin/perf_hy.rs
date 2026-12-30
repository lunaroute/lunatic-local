//! Benchmark, parity, NIAH and prefix-cache harness for Tencent **Hy-MT3-1.8B** (`hunyuan-dense`)
//! on native zero-`cuBLAS` CUDA (`sm_86` RTX 3090 / `sm_120a` Blackwell, TP=1).

use anyhow::Result;
use std::path::{Path, PathBuf};
use std::time::Instant;

fn main() -> Result<()> {
    #[cfg(not(feature = "cuda"))]
    {
        anyhow::bail!("perf_hy requires `--features cuda`");
    }

    #[cfg(feature = "cuda")]
    {
        let args: Vec<String> = std::env::args().skip(1).collect();
        let flag_u = |name: &str, def: usize| -> usize {
            args.iter()
                .position(|a| a == name)
                .and_then(|i| args.get(i + 1))
                .and_then(|v| v.parse().ok())
                .unwrap_or(def)
        };
        let flag_f = |name: &str, def: f32| -> f32 {
            args.iter()
                .position(|a| a == name)
                .and_then(|i| args.get(i + 1))
                .and_then(|v| v.parse().ok())
                .unwrap_or(def)
        };
        let flag_s = |name: &str| -> Option<String> {
            args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
        };
        let has = |name: &str| args.iter().any(|a| a == name);

        let model_path = PathBuf::from(flag_s("--model").unwrap_or_else(|| {
            "models/Hy-MT3-1.8B/Hy-MT3-1.8B-Q4_K_M.gguf".into()
        }));
        let device = flag_s("--device").and_then(|s| s.parse::<usize>().ok());
        let ctx = flag_u("--ctx", 8192);
        let chunk = flag_u("--chunk", 512);
        let iters = flag_u("--iters", 192);
        let prompt_len = flag_u("--prompt-len", 0);
        let prompt_text = flag_s("--prompt").unwrap_or_else(|| {
            "Translate the following segment into English, keeping all the meaning and nuance:\n\n\
             近年来，随着深度学习和大语言模型技术的飞速发展，机器翻译在准确性和流畅度方面都取得了显著进步，\
             但低资源语言仍然是当前的难点。我们提出了一个新方法，通过共享编码器与解码器的表示空间，\
             显著降低了参数量，同时保持了翻译质量。"
                .into()
        });
        let do_sweep = has("--ctx-sweep");
        let do_niah = has("--niah");
        let do_prefix_test = has("--prefix-test");
        let do_parity = has("--parity");
        let do_prefill_only = has("--prefill");
        let do_no_burst = has("--no-burst");
        if do_no_burst {
            unsafe { std::env::set_var("LUNATIC_NO_BURST", "1") };
        }
        let sample_temp = flag_f("--temp", 0.0);

        let t0 = Instant::now();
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
        let tok = tokenizer::Tokenizer::from_gguf(&g)?;
        let weights_bytes: u64 = g.tensors.iter().map(|t| t.nbytes).sum();
        let mut eng = cuda::HunyuanCuda::open_default(&g, &sc, ctx, chunk, device)?;
        println!(
            "loaded Hy-MT3 CUDA ({}) | ctx={} chunk={} kv={} | weights={:.2} GiB | VRAM={:.2} GiB | load={:.2}s",
            eng.backend_summary(),
            eng.slot_ctx_cap(),
            eng.chunk,
            if eng.kv_q8 { "q8_0" } else { "f16" },
            weights_bytes as f64 / (1u64 << 30) as f64,
            eng.vram_used_bytes() as f64 / (1u64 << 30) as f64,
            t0.elapsed().as_secs_f64()
        );

        if do_parity {
            // Greedy prefill vs M=1 sequential decode parity on real weights.
            let ids = tok.encode(&prompt_text)?;
            let (l_pf, _) = eng.eval_logits(&ids)?;
            eng.reset()?;
            let mut l_seq = Vec::new();
            for (pos, &t) in ids.iter().enumerate() {
                l_seq = eng.step_logits(t, pos)?.1;
            }
            let cos = cosine(&l_pf, &l_seq);
            let am = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
            println!(
                "parity: prompt={} tok | cos(prefill,decode)={:.6} | argmax {} vs {}",
                ids.len(),
                cos,
                am(&l_pf),
                am(&l_seq)
            );
            anyhow::ensure!(cos > 0.999, "prefill vs decode parity failed: cos={cos}");
            anyhow::ensure!(am(&l_pf) == am(&l_seq), "argmax mismatch");
        }

        if do_niah {
            let target_len = prompt_len.max(4096);
            let needle = " [ARCHIVE RECORD 7741: The secret project passphrase is AMBER-QUARTZ-94812.] ";
            let hay_unit = "Standard engineering log entry: thermal telemetry nominal, memory channels balanced, compute queues drained cleanly without stalls. ";
            let prefix = "Translate the following segment into English, keeping all the meaning and nuance:\n\n";
            let suffix = "\n\nWhich archive record's passphrase appears above? Reply with only the passphrase.";
            let hay_toks = tok.encode(hay_unit)?;
            let n_hay_half = (target_len / 2) / hay_toks.len().max(1);
            let mut text = String::from(prefix);
            for _ in 0..n_hay_half { text.push_str(hay_unit); }
            text.push_str(needle);
            for _ in 0..n_hay_half { text.push_str(hay_unit); }
            text.push_str(suffix);
            let ids = tok.encode(&text)?;
            eng.reset()?;
            let tw0 = Instant::now();
            let (out, st) = eng.generate_stream(&ids, iters.min(32), None, &mut |t| t != tok.eos())?;
            let wall = tw0.elapsed().as_secs_f64();
            let dec = out.len().saturating_sub(1);
            let dec_t = (wall - st.prefill_secs).max(1e-9);
            let ans = tok.decode(&out).unwrap_or_default();
            println!(
                "NIAH ({} toks): pass={} | pf {:.2}s ({:.1} t/s) | dec {:.2} t/s | VRAM={:.2} GiB | ans={:?}",
                ids.len(),
                ans.contains("AMBER-QUARTZ-94812"),
                st.prefill_secs,
                ids.len() as f64 / st.prefill_secs.max(1e-9),
                if dec > 0 { dec as f64 / dec_t } else { 0.0 },
                eng.vram_used_bytes() as f64 / (1u64 << 30) as f64,
                ans.trim()
            );
            return Ok(());
        }

        if do_prefix_test {
            let filler = tok.encode("In software systems engineering, caching intermediate representations avoids redundant computation across multi-turn sessions. ")?;
            let plen = prompt_len.max(1024);
            let mut base = tok.encode("Translate the following segment into English:\n\n")?;
            while base.len() < plen { base.extend_from_slice(&filler); }
            base.truncate(plen);
            let q1 = tok.encode("\n\nTranslate the first sentence.")?;
            let q2 = tok.encode("\n\nNow translate the last sentence.")?;
            let mut p1 = base.clone();
            p1.extend_from_slice(&q1);
            eng.reset()?;
            let (_, st1) = eng.generate_stream(&p1, 4, None, &mut |_| true)?;
            let mut p2 = p1.clone();
            p2.extend_from_slice(&q2);
            // `generate_stream` restores the longest matching prefix internally and reports it.
            let (warm, st_hit) = eng.generate_stream(&p2, 16, None, &mut |_| true)?;
            let hit = st_hit.cached_tokens;
            eng.reset()?;
            let (cold, st_cold) = eng.generate_stream(&p2, 16, None, &mut |_| true)?;
            let eq = warm.iter().zip(&cold).filter(|(a, b)| a == b).count();
            // Logits parity of the restored-prefix prefill vs a cold prefill (through the same prompt).
            let (l_warm, _) = eng.eval_logits(&p2)?;
            eng.reset()?;
            let (l_cold, _) = eng.eval_logits(&p2)?;
            let dot: f64 = l_warm.iter().zip(&l_cold).map(|(a, b)| *a as f64 * *b as f64).sum();
            let na: f64 = l_warm.iter().map(|a| (*a as f64).powi(2)).sum::<f64>().sqrt();
            let nb: f64 = l_cold.iter().map(|b| (*b as f64).powi(2)).sum::<f64>().sqrt();
            let cos = dot / (na * nb).max(1e-12);
            println!("  logits cos(warm, cold) = {cos:.6}");
            if eq < cold.len() {
                println!("  warm = {:?}", &warm[..warm.len().min(24)]);
                println!("  cold = {:?}", &cold[..cold.len().min(24)]);
                println!("  warm txt = {}", tok.decode(&warm).unwrap_or_default().chars().take(200).collect::<String>());
                println!("  cold txt = {}", tok.decode(&cold).unwrap_or_default().chars().take(200).collect::<String>());
            }
            println!(
                "prefix-cache (len {} -> hit {} [{:.1}%]): cold pf {:.1} ms | cached pf {:.1} ms ({:.1}x TTFT) | turn1 pf {:.1} ms | parity {}/{}",
                p2.len(),
                hit,
                100.0 * hit as f64 / p2.len() as f64,
                st_cold.prefill_secs * 1e3,
                st_hit.prefill_secs * 1e3,
                st_cold.prefill_secs / st_hit.prefill_secs.max(1e-6),
                st1.prefill_secs * 1e3,
                eq,
                cold.len()
            );
            return Ok(());
        }

        if do_sweep {
            // Prefill / decode speed across context sizes.
            let filler = tok.encode("The quick brown fox jumps over the lazy dog near the sunlit river bank while birds sing softly in the tall oak trees above the quiet valley. ")?;
            for &plen in &[16usize, 64, 256, 512, 1024, 2048, 4096, 8192] {
                if plen + 8 > eng.slot_ctx_cap() { continue; }
                let mut ids = Vec::with_capacity(plen);
                while ids.len() < plen { ids.extend_from_slice(&filler); }
                ids.truncate(plen);
                eng.reset()?;
                let tw = Instant::now();
                let (out, st) = eng.generate_stream(&ids, 24, None, &mut |_| true)?;
                let wall = tw.elapsed().as_secs_f64();
                let dec = out.len().saturating_sub(1);
                let dec_t = (wall - st.prefill_secs).max(1e-9);
                println!(
                    "sweep pp{plen:>5}: prefill {:>7.1} t/s ({:>6.1} ms) | decode {:>6.1} t/s | VRAM {:.2} GiB",
                    plen as f64 / st.prefill_secs.max(1e-9),
                    st.prefill_secs * 1e3,
                    if dec > 0 { dec as f64 / dec_t } else { 0.0 },
                    eng.vram_used_bytes() as f64 / (1u64 << 30) as f64
                );
            }
            return Ok(());
        }

        if do_prefill_only {
            let filler = tok.encode("The quick brown fox jumps over the lazy dog near the sunlit river bank while birds sing softly in the tall oak trees above the quiet valley. ")?;
            let mut ids = Vec::new();
            let target = if prompt_len > 0 { prompt_len } else { 512 };
            while ids.len() < target { ids.extend_from_slice(&filler); }
            ids.truncate(target);
            // warmup
            eng.reset()?;
            let _ = eng.generate_stream(&ids[..16.min(ids.len())], 2, None, &mut |_| true)?;
            eng.reset()?;
            let tw = Instant::now();
            let (_, st) = eng.generate_stream(&ids, 1, None, &mut |_| true)?;
            let el = tw.elapsed().as_secs_f64();
            println!(
                "Hy-MT3 prefill pp{}: pf={:.1} t/s ({:.2} ms) | VRAM {:.2} GiB",
                ids.len(),
                ids.len() as f64 / st.prefill_secs.max(1e-9),
                st.prefill_secs * 1e3,
                eng.vram_used_bytes() as f64 / (1u64 << 30) as f64
            );
            let _ = el;
            return Ok(());
        }

        let ids: Vec<u32> = if prompt_len > 0 {
            let base_ids = tok.encode("The quick brown fox jumps over the lazy dog near the sunlit river bank while birds sing softly in the tall oak trees above the quiet valley. ")?;
            let mut v = Vec::with_capacity(prompt_len);
            while v.len() < prompt_len { v.extend_from_slice(&base_ids); }
            v.truncate(prompt_len);
            v
        } else {
            tok.encode(&prompt_text)?
        };
        let cuda_sample = if sample_temp > 0.0 {
            Some(cuda::CudaSampleCfg { temp: sample_temp, top_k: 0, top_p: 0.95, min_p: 0.0, presence_penalty: 0.0 })
        } else {
            None
        };
        let sample = cuda_sample.as_ref().map(|c| (c, 42u64));

        // Warmup (prefill + 4 decode steps), then timed run.
        eng.reset()?;
        let _ = eng.generate_stream(&ids[..ids.len().min(16)], 4, None, &mut |_| true)?;
        eng.reset()?;
        let tw0 = Instant::now();
        let (out, st) = eng.generate_stream(&ids, iters, sample, &mut |t| t != tok.eos())?;
        let wall = tw0.elapsed().as_secs_f64();
        let dec_toks = out.len().saturating_sub(1);
        let wall_dec = (wall - st.prefill_secs).max(1e-9);
        let tps = dec_toks as f64 / wall_dec;
        let eff_gbs = weights_bytes as f64 * tps / 1e9;
        println!(
            "Hy-MT3 CUDA ({}): prompt={} tok -> pf={:.1} t/s ({:.1} ms) | tg{}={:.2} t/s ({:.2} ms/tok) | run={:.2} t/s | eff={:.0} GB/s (weights-once) | VRAM={:.2} GiB",
            eng.backend_summary(),
            ids.len(),
            ids.len() as f64 / st.prefill_secs.max(1e-9),
            st.prefill_secs * 1e3,
            iters,
            tps,
            1e3 / tps.max(1e-9),
            dec_toks as f64 / wall,
            eff_gbs,
            eng.vram_used_bytes() as f64 / (1u64 << 30) as f64
        );
        if prompt_len == 0 {
            println!("text: {:?}", tok.decode(&out).unwrap_or_default());
        }
        let _ = Path::new("");
        Ok(())
    }
}

#[cfg(feature = "cuda")]
fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum();
    let na: f64 = a.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
    let nb: f64 = b.iter().map(|&y| (y as f64).powi(2)).sum::<f64>().sqrt();
    if na == 0.0 || nb == 0.0 { 0.0 } else { dot / (na * nb) }
}
