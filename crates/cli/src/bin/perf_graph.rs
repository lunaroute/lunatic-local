//! Decode-graph benchmark: full token step vs matvecs-only vs small ops,
//! warm GPU. Run: ./target/release/perf_graph [--model PATH]
use gguf::Gguf;
use model::gpu::GpuDecode;
use model::Config;
use std::path::Path;

fn main() -> anyhow::Result<()> {
    if std::env::args().skip(1).any(|a| a == "--help" || a == "-h") {
        println!(
            "perf_graph ({}) — Native Metal 4 / Vulkan prefill, M=1 decode & speculative benchmark harness

USAGE:
  perf_graph --model <MODEL.gguf> [MODE OPTIONS]

MODES:
  (default)                       Warm M=1 decode latency, RecordedCmd breakdown & bandwidth report
  --pp <N>                        Hardware matrix prompt-prefill benchmark (e.g. `--pp 512`) + greedy check
  --dflash <DFLASH.gguf>          Native DFlash + 2-branch Weaver block-diffusion speculative decoding
  --lookup <PROMPT>               Empirical n-gram Prompt-Lookup (`PLD`) speculative decoding
  --matvec-bench                  Time each distinct matvec shape alone (with/without buffer barrier)
  --breakdown [OUT.json]          Interleaved dispatch-class & per-op ablation breakdown of a decode token

SPECULATIVE OPTIONS (`--dflash` / `--lookup`):
  --prompt <TEXT>                 Raw prompt string (for `--dflash`, pass formatted ChatML prompt)
  --n-gen <N>                     Tokens to generate [default: 128]
  --p-min <FLOAT>                 Draft confidence threshold for main trunk vs Weaver alt-branch [default: 0.26]
  --blk <2..16>                   Override DFlash block size [default: 16]

EXAMPLES:
  ./perf_graph --model Qwen3.5-4B-IQ4_XS.gguf --pp 512
  ./perf_graph --model Qwen3.5-4B-IQ4_XS.gguf
  ./perf_graph --model Qwen3.5-4B-IQ4_XS.gguf --dflash qwen35-4b-dflash-Q4_K_M.gguf --n-gen 256 --prompt \"<|im_start|>user\\nExplain induction.<|im_end|>\\n<|im_start|>assistant\\n<think>\\n</think>\\n\\n\"",
            env!("CARGO_PKG_VERSION")
        );
        return Ok(());
    }
    let mut model = Path::new("models/Qwen3.8-27B-UD-IQ4_XS.gguf").to_path_buf();
    if let Some(i) = std::env::args().position(|a| a == "--model") {
        model = Path::new(
            &std::env::args()
                .nth(i + 1)
                .ok_or_else(|| anyhow::anyhow!("--model requires a <MODEL.gguf> path"))?,
        )
        .to_path_buf();
    }
    let g = Gguf::open(&model)?;
    let cfg = Config::from_gguf(&g)?;
    let req_align: u64 = if cfg!(target_os = "macos") { 16384 } else { 4096 };
    let gpu = vk::Gpu::new()?;
    let sc = model::weight_image::open(&g, &gpu, req_align, 0)?;

    let t0 = std::time::Instant::now();
    let has_spec_cli = std::env::args().any(|a| a == "--lookup" || a == "--dflash");
    let ctx_cap: u32 = std::env::args()
        .position(|a| a == "--pp")
        .and_then(|i| std::env::args().nth(i + 1))
        .and_then(|s| s.parse::<u32>().ok())
        .map(|p| (p + 256).max(1024))
        .unwrap_or(if has_spec_cli { 2048 } else { 512 });
    let graph = GpuDecode::new(&g, &cfg, &sc, &gpu, ctx_cap)?;
    println!("graph built in {:?} ({} dispatches/token)", t0.elapsed(), graph.steps());

    // Per-matvec-shape kernel timing: back-to-back dispatches of one matvec
    // without a barrier (throughput) and with one (drained, as in the graph).
    if std::env::args().any(|a| a == "--matvec-bench") {
        let shapes = graph.matvec_shapes(&sc);
        // `blk.7.ffn_down.weight` and `blk.12.ffn_down.weight` are the same shape: time one of each
        let stem = |n: &str| {
            n.strip_prefix("blk.")
                .and_then(|r| r.split_once('.'))
                .map(|(_, rest)| format!("blk.N.{rest}"))
                .unwrap_or_else(|| n.to_string())
        };
        let mut reps: Vec<(String, u32, u64, usize, usize)> = Vec::new(); // (stem, groups, bytes, first index, count per token)
        for (i, (name, groups, bytes)) in shapes.iter().enumerate() {
            let s = stem(name);
            if let Some(r) = reps.iter_mut().find(|r| r.0 == s && r.1 == *groups && r.2 == *bytes) {
                r.4 += 1;
            } else {
                reps.push((s, *groups, *bytes, i, 1));
            }
        }
        let iters = 12u32;
        let mut rows = Vec::new();
        for (s, groups, bytes, i, count) in &reps {
            let nb = graph.bench_matvec(&gpu, *i, iters, 3, false)? * 1e6;
            let bar = graph.bench_matvec(&gpu, *i, iters, 3, true)? * 1e6;
            rows.push(serde_json::json!({
                "tensor": s, "groups": groups, "bytes": bytes, "count": count,
                "us_nobar": nb, "us_bar": bar,
                "gbs_nobar": *bytes as f64 / nb / 1e3, "gbs_bar": *bytes as f64 / bar / 1e3,
                "ms_per_token": bar * *count as f64 / 1e3,
            }));
        }
        rows.sort_by(|a, b| b["ms_per_token"].as_f64().unwrap_or(0.0).total_cmp(&a["ms_per_token"].as_f64().unwrap_or(0.0)));
        let total: f64 = rows.iter().map(|r| r["ms_per_token"].as_f64().unwrap_or(0.0)).sum();
        println!("matvecs drained one by one: {total:.3} ms/token over {} dispatches", shapes.len());
        println!("  {:<28} {:>5} {:>9} {:>7} {:>8} {:>9} {:>10}", "tensor", "x", "MiB", "g", "us/bar", "GB/s bar", "ms/token");
        for r in rows.iter().take(40) {
            println!(
                "  {:<28} {:>5} {:>9.2} {:>7} {:>8.1} {:>9.0} {:>10.3}",
                r["tensor"].as_str().unwrap_or(""),
                r["count"],
                r["bytes"].as_f64().unwrap_or(0.0) / 1048576.0,
                r["groups"],
                r["us_bar"],
                r["gbs_bar"],
                r["ms_per_token"]
            );
        }
        let out_path = std::env::var("PERF_MATVEC_BENCH_OUT").unwrap_or_else(|_| "tmp/matvec-bench.json".to_string());
        if let Some(parent) = Path::new(&out_path).parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&out_path, serde_json::to_vec_pretty(&serde_json::json!({"model": model.display().to_string(), "drained_ms_per_token": total, "rows": rows}))?)?;
        println!("wrote {out_path}");
        if !std::env::args().any(|a| a == "--breakdown") {
            return Ok(());
        }
    }

    if let Some(ppi) = std::env::args().position(|a| a == "--pp") {
        let n_pp: usize = std::env::args()
            .nth(ppi + 1)
            .and_then(|s| s.parse().ok())
            .unwrap_or(512);
        let pf = model::gpu_prefill::GpuPrefill::new(&graph, &g, &sc, &gpu, n_pp.min(512))?;
        // 1. Verify exact greedy continuation on real text prompt first!
        let tk = tokenizer::Tokenizer::from_gguf(&g)?;
        let test_p = "The capital of France is";
        let test_ids = tk.encode(test_p)?;
        graph.reset_state(&gpu)?;
        let (mut next, _) = pf.run(&graph, &gpu, &g, &test_ids, 0)?;
        let mut pos = test_ids.len() as u32;
        let mut r#gen = vec![next];
        for _ in 0..15 {
            next = graph.step(&gpu, &g, next, pos)?.0;
            pos += 1;
            r#gen.push(next);
        }
        println!("prefill->decode greedy verify: {}{}", test_p, tk.decode(&r#gen)?);

        // 2. Warmup + 3 timed `pp{n_pp}` trials (matching `llama-bench -p 512 -r 3` / `mlx_lm.benchmark -p 512 -n 3`)
        let pp_tokens: Vec<u32> = (0..n_pp).map(|i| ((i % 1000) + 10) as u32).collect();
        graph.reset_state(&gpu)?;
        let _ = pf.run(&graph, &gpu, &g, &pp_tokens, 0)?;
        let mut wall_tps = Vec::new();
        let mut gpu_tps = Vec::new();
        for tr in 1..=3 {
            graph.reset_state(&gpu)?;
            let tw = std::time::Instant::now();
            let (_, gs) = pf.run(&graph, &gpu, &g, &pp_tokens, 0)?;
            let ws = tw.elapsed().as_secs_f64();
            let wt = n_pp as f64 / ws;
            let gt = n_pp as f64 / gs;
            wall_tps.push(wt);
            gpu_tps.push(gt);
            println!(
                "pp{n_pp} trial {tr}: wall {:.1} ms ({wt:.2} tok/s) | gpu {:.1} ms ({gt:.2} tok/s)",
                ws * 1e3,
                gs * 1e3
            );
        }
        let avg_w = wall_tps.iter().sum::<f64>() / wall_tps.len() as f64;
        let avg_g = gpu_tps.iter().sum::<f64>() / gpu_tps.len() as f64;
        println!("pp{n_pp} avg: wall {avg_w:.2} tok/s | gpu {avg_g:.2} tok/s");
        return Ok(());
    }

    let mut tok = 1u32;
    if let Some(di) = std::env::args().position(|a| a == "--dflash") {
        let dft_path = Path::new(&std::env::args().nth(di + 1).expect("--dflash <DRAFT.gguf>")).to_path_buf();
        let prompt = std::env::args()
            .position(|a| a == "--prompt")
            .and_then(|i| std::env::args().nth(i + 1))
            .unwrap_or_else(|| "<|im_start|>user\nExplain how Apple Silicon unified memory and hardware matrix engines accelerate local LLM inference.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n".to_string());
        let n_gen: usize = std::env::args()
            .position(|a| a == "--n-gen")
            .and_then(|i| std::env::args().nth(i + 1))
            .and_then(|s| s.parse().ok())
            .unwrap_or(128);
        let blk_override: Option<usize> = std::env::args()
            .position(|a| a == "--block-size")
            .and_then(|i| std::env::args().nth(i + 1))
            .and_then(|s| s.parse().ok());
        let p_min: f32 = std::env::args()
            .position(|a| a == "--p-min")
            .and_then(|i| std::env::args().nth(i + 1))
            .and_then(|s| s.parse().ok())
            .unwrap_or(0.26);

        let g_dft = Gguf::open(&dft_path)?;
        let sc_dft = model::weight_image::open(&g_dft, &gpu, 16384, sc.working_set())?;
        let df_cfg = model::dflash_gpu::DFlashConfig::from_gguf(&g_dft)?;
        let blk_sz = blk_override.unwrap_or(df_cfg.block_size).clamp(2, 16);

        let tk = tokenizer::Tokenizer::from_gguf(&g)?;
        let ids = tk.encode(&prompt)?;
        let max_pf = ids.len().max(64).min(512);
        let mut pf = model::gpu_prefill::GpuPrefill::new(&graph, &g, &sc, &gpu, max_pf)?;
        pf.init_dflash_taps(&gpu, cfg.n_embd as usize, &df_cfg.target_layers, ids.len().max(64))?;
        let mut dflash = model::dflash_gpu::DFlashGpu::new(
            &graph,
            pf.taps_buf().unwrap(),
            &g,
            &sc,
            &g_dft,
            &sc_dft,
            &gpu,
            ids.len().max(64),
        )?;

        // Warm clocks
        let _ = pf.run(&graph, &gpu, &g, &ids[..ids.len().min(8)], 0)?;
        graph.reset_state(&gpu)?;

        let t_pp = std::time::Instant::now();
        let (mut pending, gpu_pp) = pf.run(&graph, &gpu, &g, &ids, 0)?;
        // Stage any rare prompt + initial bonus tokens into the dynamic GPU shortlist ring inside the initial inject pass!
        let mut init_sync = ids.clone();
        init_sync.push(pending);
        let init_sl = dflash.stage_shortlist_tokens(&init_sync);
        let gpu_inj0 = {
            use model::gpu_prefill::PfCmd;
            let mut pushes = Vec::with_capacity(32);
            let mut pcmds = Vec::with_capacity(32 + init_sl.len() * 2);
            dflash.append_shortlist_copies(&graph, &init_sl, &mut pcmds);
            dflash.append_inject(&mut pushes, &mut pcmds, 0, ids.len(), !init_sl.is_empty())?;
            let items: Vec<vk::Item> = pcmds
                .iter()
                .map(|c| match *c {
                    PfCmd::Copy(src, so, dst, doff, len) => vk::Item::Copy(src, so, dst, doff, len),
                    PfCmd::Dispatch(pipe, pi, gx, gy, bar) => vk::Item::Dispatch2(pipe, &pushes[pi], gx, gy, bar),
                })
                .collect();
            gpu.run_items(&items, 1)?
        };
        let pp_s = t_pp.elapsed().as_secs_f64();
        let mut pos = ids.len() as u32;

        let mut out: Vec<u32> = Vec::with_capacity(n_gen);
        let mut steps = 0usize;
        let mut accepted = 0usize;
        let mut alt_hits = 0usize;
        let mut alt_toks = 0usize;
        let mut gpu_dft = 0.0f64;
        let mut gpu_ver = 0.0f64;
        let gpu_inj = 0.0f64;
        let mut prev_acc = blk_sz;

        let t_gen = std::time::Instant::now();
        let mut cur_db: Option<model::dflash_gpu::DraftBlockOut> = None;
        while out.len() < n_gen {
            let rem = n_gen - out.len();
            if rem == 1 {
                out.push(pending);
                break;
            }
            let db = if let Some(ready) = cur_db.take() {
                ready
            } else {
                let adapt_b = if blk_override.is_some() || prev_acc >= 4 { blk_sz } else { 8.min(blk_sz) };
                let b_cur = adapt_b.min(rem + 1).max(2);
                let (d0, gd0) = dflash.draft_block(&graph, &gpu, &g, pending, pos, b_cur)?;
                gpu_dft += gd0;
                d0
            };

            let (req, d_main, branch) = db.plan_weaver_tree(pending, p_min, cfg!(target_os = "macos"));
            let l_main = 1 + d_main;

            let ver_len = req.len();
            let (preds, gv) = pf.verify_batch_tree(&graph, &gpu, &g, &req, pos, branch)?;
            gpu_ver += gv;
            steps += 1;

            let mut k_acc = 0usize;
            for j in 0..d_main {
                if req[1 + j] == preds[j] {
                    k_acc += 1;
                } else {
                    break;
                }
            }

            let restore_args: Option<(usize, Option<(usize, usize, usize)>)>;
            let (produced, next_pending, step_acc) = if let Some((lm, pb)) = branch {
                if k_acc == pb && preds[pb] == req[lm] {
                    let l_alt = ver_len - lm;
                    let mut k_alt = 1usize;
                    for aj in 0..l_alt.saturating_sub(1) {
                        if req[lm + 1 + aj] == preds[lm + aj] {
                            k_alt += 1;
                        } else {
                            break;
                        }
                    }
                    alt_hits += 1;
                    alt_toks += k_alt;
                    out.push(pending);
                    for &dt in &req[1..1 + pb] {
                        if out.len() < n_gen {
                            out.push(dt);
                        }
                    }
                    for &dt in &req[lm..lm + k_alt] {
                        if out.len() < n_gen {
                            out.push(dt);
                        }
                    }
                    let prod = 1 + pb + k_alt;
                    restore_args = Some((ver_len, Some((lm, pb, k_alt))));
                    (prod, preds[lm + k_alt - 1], pb + k_alt)
                } else {
                    out.push(pending);
                    for &dt in &req[1..1 + k_acc] {
                        if out.len() < n_gen {
                            out.push(dt);
                        }
                    }
                    let prod = 1 + k_acc;
                    restore_args = Some((l_main, None));
                    (prod, preds[k_acc], k_acc)
                }
            } else {
                out.push(pending);
                for &dt in &req[1..1 + k_acc] {
                    if out.len() < n_gen {
                        out.push(dt);
                    }
                }
                let prod = 1 + k_acc;
                restore_args = Some((l_main, None));
                (prod, preds[k_acc], k_acc)
            };

            accepted += step_acc;
            prev_acc = step_acc;
            let old_pos = pos;
            pending = next_pending;
            pos += produced as u32;

            let next_rem = n_gen.saturating_sub(out.len());
            if next_rem <= 1 {
                if let Some((tot, alt)) = restore_args {
                    pf.restore_accepted_tree(&graph, &gpu, produced, tot, old_pos, alt)?;
                }
            } else {
                // Fused single-command-buffer `[restore_accepted_tree || shortlist_sync || dflash.inject] -> dflash.draft_block`!
                use model::gpu_prefill::PfCmd;
                let next_adapt = if blk_override.is_some() || prev_acc >= 4 { blk_sz } else { 8.min(blk_sz) };
                let next_b = next_adapt.min(next_rem + 1).max(2);
                let sl_copies = dflash.stage_shortlist_tokens(&[pending]);
                dflash.prepare_draft_input(&gpu, &g, pending, next_b)?;

                let mut pushes: Vec<Vec<u8>> = Vec::with_capacity(160);
                let mut pcmds: Vec<PfCmd> = Vec::with_capacity(224);
                dflash.append_shortlist_copies(&graph, &sl_copies, &mut pcmds);
                let mut need_bar = !sl_copies.is_empty();
                if let Some((tot, alt)) = restore_args {
                    if pf.append_restore_tree(&graph, &mut pushes, &mut pcmds, produced, tot, old_pos, alt) {
                        need_bar = true;
                    } else {
                        // `append_restore_tree` emitted a post-blit barrier before `p_conv_spec[0]` (which also flushes `sl_copies`!),
                        // so `dflash.inject` runs 100% concurrently in parallel with target GDN replay!
                        need_bar = false;
                    }
                }
                dflash.append_inject(&mut pushes, &mut pcmds, old_pos, produced, need_bar)?;
                dflash.append_draft(&mut pushes, &mut pcmds, pos, next_b, true)?;

                let items: Vec<vk::Item> = pcmds
                    .iter()
                    .map(|c| match *c {
                        PfCmd::Copy(src, so, dst, doff, len) => vk::Item::Copy(src, so, dst, doff, len),
                        PfCmd::Dispatch(pipe, pi, gx, gy, bar) => vk::Item::Dispatch2(pipe, &pushes[pi], gx, gy, bar),
                    })
                    .collect();
                gpu_dft += gpu.run_items(&items, 1)?;
                cur_db = Some(dflash.read_draft_out(&gpu, next_b)?);
            }
        }
        let gen_s = t_gen.elapsed().as_secs_f64();
        let st = steps.max(1) as f64;
        println!(
            "dflash+weaver(B={blk_sz}) prefill: {} tok in {:.1} ms (tgt {:.1} ms + inj {:.1} ms, {:.2} tok/s) | decode: {} tok in {:.1} ms = {:.2} tok/s ({:.2} tok/step, steps={steps}, acc={accepted}, weaver={alt_hits}/+{alt_toks}t, dft {:.2} ms + ver {:.2} ms + inj {:.2} ms/step)",
            ids.len(),
            pp_s * 1e3,
            gpu_pp * 1e3,
            gpu_inj0 * 1e3,
            ids.len() as f64 / pp_s,
            out.len(),
            gen_s * 1e3,
            out.len() as f64 / gen_s,
            out.len() as f64 / st,
            (gpu_dft * 1e3) / st,
            (gpu_ver * 1e3) / st,
            (gpu_inj * 1e3) / st,
        );
        println!("dflash text: {:?}", tk.decode(&out[..out.len().min(48)])?);
        return Ok(());
    }
    if let Some(li) = std::env::args().position(|a| a == "--lookup") {
        let prompt = std::env::args().nth(li + 1).unwrap_or_default();
        let n_gen: usize = std::env::args()
            .position(|a| a == "--n-gen")
            .and_then(|i| std::env::args().nth(i + 1))
            .and_then(|s| s.parse().ok())
            .unwrap_or(128);
        let tk = tokenizer::Tokenizer::from_gguf(&g)?;
        let ids = tk.encode(&prompt)?;
        let lanes = 16usize;
        let n_draft = lanes - 1;
        let pf = model::gpu_prefill::GpuPrefill::new(&graph, &g, &sc, &gpu, ids.len().max(64).min(512))?;
        let _ = pf.run(&graph, &gpu, &g, &ids[..ids.len().min(8)], 0)?;
        graph.reset_state(&gpu)?;
        let t_pp = std::time::Instant::now();
        let (mut pending, gpu_pp) = pf.run(&graph, &gpu, &g, &ids, 0)?;
        let mut pos = ids.len() as u32;
        let pp_s = t_pp.elapsed().as_secs_f64();

        let mut hist: Vec<u32> = ids.clone();
        let mut out: Vec<u32> = Vec::with_capacity(n_gen);
        let mut rejected_2gram: std::collections::HashSet<(u32, u32)> = std::collections::HashSet::new();
        let mut m1_steps = 0usize;
        let mut v8_steps = 0usize;
        let mut accepted = 0usize;
        let mut gpu_v8 = 0.0f64;
        let t_gen = std::time::Instant::now();
        while out.len() < n_gen {
            // Empirical n-gram consistency drafter (`ngram >= 3` to trigger a draft, `p_min >= 0.75` to extend up to 15 tokens):
            let mut cand: Vec<u32> = Vec::with_capacity(n_draft);
            let mut ctx_tail: Vec<u32> = Vec::with_capacity(hist.len() + 1 + n_draft);
            ctx_tail.extend_from_slice(&hist);
            ctx_tail.push(pending);
            let search_len = hist.len();

            while cand.len() < n_draft {
                let clen = ctx_tail.len();
                let prv = ctx_tail[clen - 1];
                let mut picked: Option<u32> = None;
                for ngram in [5usize, 4, 3, 2] {
                    if cand.is_empty() && ngram < 3 {
                        continue;
                    }
                    if clen < ngram || search_len <= ngram {
                        continue;
                    }
                    let needle = &ctx_tail[clen - ngram..clen];
                    let mut total = 0u32;
                    let mut counts: Vec<(u32, u32)> = Vec::new();
                    for i in (0..search_len - ngram).rev() {
                        if &hist[i..i + ngram] == needle {
                            let nxt = hist[i + ngram];
                            total += 1;
                            if let Some(entry) = counts.iter_mut().find(|e| e.0 == nxt) {
                                entry.1 += 1;
                            } else {
                                counts.push((nxt, 1));
                            }
                        }
                    }
                    if total == 0 {
                        continue;
                    }
                    let (best_tok, best_cnt) = counts.into_iter().max_by_key(|e| e.1).unwrap();
                    // Require >= 75% empirical continuation consistency (and for 2-grams, either >= 2 consistent hits or already extending a >= 3-gram draft):
                    let confident = best_cnt * 4 >= total * 3
                        && (ngram >= 4 || (ngram == 3 && (best_cnt >= 2 || !cand.is_empty())) || (ngram == 2 && best_cnt >= 2));
                    if confident && !rejected_2gram.contains(&(prv, best_tok)) {
                        picked = Some(best_tok);
                    }
                    break;
                }
                if let Some(nt) = picked {
                    cand.push(nt);
                    ctx_tail.push(nt);
                } else {
                    break;
                }
            }
            let draft = if cand.len() >= 2 { Some(cand) } else { None };
            if let Some(d) = draft {
                v8_steps += 1;
                let d_len = d.len();
                let (preds, gs, used_v8) = if 1 + d_len <= 8 && graph.v8.is_some() {
                    let mut req8 = vec![pending; 8];
                    req8[1..1 + d_len].copy_from_slice(&d);
                    let (p8, gs) = graph.verify8_step(&gpu, &g, &req8, pos, true)?;
                    (p8, gs, true)
                } else {
                    let mut req = Vec::with_capacity(1 + d_len);
                    req.push(pending);
                    req.extend_from_slice(&d);
                    let (p16, gs) = pf.verify_batch(&graph, &gpu, &g, &req, pos)?;
                    (p16, gs, false)
                };
                gpu_v8 += gs;
                let mut k_acc = 0usize;
                for j in 0..d_len {
                    if d[j] == preds[j] {
                        k_acc += 1;
                    } else {
                        let prev = if j == 0 { pending } else { d[j - 1] };
                        rejected_2gram.insert((prev, d[j]));
                        break;
                    }
                }
                out.push(pending);
                hist.push(pending);
                for &dtok in &d[..k_acc] {
                    if out.len() < n_gen {
                        out.push(dtok);
                        hist.push(dtok);
                    }
                }
                accepted += k_acc;
                pending = preds[k_acc];
                pos += (1 + k_acc) as u32;
                if used_v8 {
                    if 1 + k_acc < 8 {
                        graph.reject8_restore(&gpu, 1 + k_acc)?;
                    }
                } else {
                    pf.restore_accepted(&graph, &gpu, 1 + k_acc, 1 + d_len)?;
                }
            } else {
                m1_steps += 1;
                out.push(pending);
                hist.push(pending);
                pending = graph.step(&gpu, &g, pending, pos)?.0;
                pos += 1;
            }
        }
        let gen_s = t_gen.elapsed().as_secs_f64();
        println!(
            "lookup prefill: {} tok in {:.1} ms (gpu {:.1} ms, {:.2} tok/s) | lookup decode: {} tok in {:.1} ms = {:.2} tok/s (verify gpu avg {:.2} ms/step, m1={m1_steps}, v_steps={v8_steps}, acc={accepted})",
            ids.len(),
            pp_s * 1e3,
            gpu_pp * 1e3,
            ids.len() as f64 / pp_s,
            out.len(),
            gen_s * 1e3,
            out.len() as f64 / gen_s,
            (gpu_v8 * 1e3) / (v8_steps.max(1) as f64),
        );
        println!("lookup sample: {:?}", &tk.decode(&out[..out.len().min(40)])?);
        return Ok(());
    }
    if let Some(pi) = std::env::args().position(|a| a == "--prompt") {
        let prompt = std::env::args().nth(pi + 1).unwrap_or_default();
        let tk = tokenizer::Tokenizer::from_gguf(&g)?;
        let ids = tk.encode(&prompt)?;
        let mut pos = 0u32;
        let mut next = 0u32;
        for &id in &ids {
            next = graph.step(&gpu, &g, id, pos)?.0;
            pos += 1;
        }
        let mut r#gen = vec![next];
        for _ in 0..23 {
            next = graph.step(&gpu, &g, next, pos)?.0;
            pos += 1;
            r#gen.push(next);
        }
        println!("greedy text: {}{}", prompt, tk.decode(&r#gen)?);
        tok = pos + 1;
    }
    // warm the GPU clocks, then measure
    for _ in 0..6 {
        let _ = graph.step(&gpu, &g, tok, tok);
        tok += 1;
    }
    let n = 32u32;
    let mut gpu_sum = 0.0f64;
    let t = std::time::Instant::now();
    for _ in 0..n {
        let (_, gs) = graph.step(&gpu, &g, tok, tok)?;
        gpu_sum += gs;
        tok += 1;
    }
    let full = t.elapsed().as_secs_f64() / n as f64;
    let full_gpu = gpu_sum / n as f64;
    println!(
        "full (wall): {:.2} ms/token = {:.2} tok/s | full (gpu): {:.2} ms/token = {:.2} tok/s",
        full * 1e3,
        1.0 / full,
        full_gpu * 1e3,
        1.0 / full_gpu
    );
    println!("llama.cpp plain decode: 5.88 tok/s");

    // reuse the same graph: flip the flag on a second build? No — the graph
    // owns its pipelines; the flag lives on the struct, so take it by value
    // via a second (cheap, cached-drivers) build... simplest: mutate the
    // original since we are done with full timing.
    let mut mv = graph;
    mv.debug_only_matvecs = true;

    let t = std::time::Instant::now();
    for _ in 0..n {
        let _ = mv.step(&gpu, &g, tok, tok);
        tok += 1;
    }
    let mv_ms = t.elapsed().as_secs_f64() / n as f64 * 1e3;
    println!("matvecs only: {mv_ms:.1} ms/token ({} dispatches)", mv.steps());
    println!("small ops: {:.1} ms/token", (full * 1e3) - mv_ms);

    // Per-dispatch cost by ablation. Each arm re-runs the whole graph with one
    // class of non-matvec dispatches omitted (`debug_skip_ops`); the rise in
    // ms/token when the class is present is that class's serial cost, barrier
    // and dispatch overhead included. Arms are interleaved round by round at a
    // fixed position so drift from clocks or neighbours hits every arm alike.
    if let Some(bi) = std::env::args().position(|a| a == "--breakdown") {
        let out_path = std::env::args()
            .nth(bi + 1)
            .filter(|s| !s.starts_with('-'))
            .unwrap_or_else(|| "tmp/breakdown.json".to_string());
        let env_u32 = |k: &str, d: u32| {
            std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
        };
        let rounds = env_u32("PERF_BREAKDOWN_ROUNDS", 9).max(1);
        let per = env_u32("PERF_BREAKDOWN_TOKENS", 4).max(1) as usize;
        let pos = tok.min(ctx_cap.saturating_sub(64));
        let steps = mv.steps();
        let table = mv.step_table();
        let mut ops: Vec<u32> = table.iter().filter(|r| !r.0).map(|r| r.2).collect();
        ops.sort_unstable();
        ops.dedup();
        // An arm is one way to run the graph: `items` takes the item-list path
        // instead of the recorded command (ablations must, the recorded command
        // cannot skip dispatches), `mv_only` drops every non-matvec dispatch,
        // `force_bar` keeps the barrier between consecutive matvecs that the
        // graph normally omits, `skip` omits those non-matvec op ids.
        struct Arm {
            name: &'static str,
            items: bool,
            mv_only: bool,
            force_bar: bool,
            skip: Vec<u32>,
        }
        let mut arms: Vec<Arm> = vec![
            Arm { name: "recorded", items: false, mv_only: false, force_bar: false, skip: vec![] },
            Arm { name: "items", items: true, mv_only: false, force_bar: false, skip: vec![] },
            Arm { name: "matvecs", items: true, mv_only: true, force_bar: false, skip: vec![] },
            Arm { name: "matvecs_bar", items: true, mv_only: true, force_bar: true, skip: vec![] },
            Arm { name: "full_bar", items: true, mv_only: false, force_bar: true, skip: vec![] },
        ];
        // PERF_BREAKDOWN_NAMED_ONLY=1 skips the per-op ablations (the five arms above).
        let named_only = matches!(
            std::env::var("PERF_BREAKDOWN_NAMED_ONLY").ok().as_deref(),
            Some("1" | "true" | "TRUE" | "yes")
        );
        if !named_only {
            for op in &ops {
                arms.push(Arm { name: "ablate", items: true, mv_only: false, force_bar: false, skip: vec![*op] });
            }
        }
        let run_arm = |graph: &mut GpuDecode, arm: &Arm| -> anyhow::Result<(f64, f64)> {
            graph.debug_max_steps = if arm.items { Some(steps) } else { None };
            graph.debug_only_matvecs = arm.mv_only;
            graph.debug_force_barriers = arm.force_bar;
            graph.debug_skip_ops = arm.skip.clone();
            let _ = graph.step(&gpu, &g, pos, pos)?;
            let t = std::time::Instant::now();
            let mut gpu_sum = 0.0f64;
            for _ in 0..per {
                let (_, gs) = graph.step(&gpu, &g, pos, pos)?;
                gpu_sum += gs;
            }
            Ok((t.elapsed().as_secs_f64() / per as f64 * 1e3, gpu_sum / per as f64 * 1e3))
        };
        let mut samples: Vec<Vec<(f64, f64)>> = arms.iter().map(|_| Vec::new()).collect();
        for r in 0..rounds {
            for (a, arm) in arms.iter().enumerate() {
                samples[a].push(run_arm(&mut mv, arm)?);
            }
            eprintln!("breakdown round {}/{}", r + 1, rounds);
        }
        let med = |v: &[(f64, f64)]| -> (f64, f64) {
            let m = |f: &dyn Fn(&(f64, f64)) -> f64| {
                let mut x: Vec<f64> = v.iter().map(f).collect();
                x.sort_by(|a, b| a.total_cmp(b));
                x[x.len() / 2]
            };
            (m(&|s| s.0), m(&|s| s.1))
        };
        let mut named = Vec::new();
        for (a, arm) in arms.iter().enumerate().take(5) {
            let (wall, gpu_ms) = med(&samples[a]);
            named.push(serde_json::json!({ "arm": arm.name, "wall_ms": wall, "gpu_ms": gpu_ms }));
            println!("{:<12} {:.3} ms/token (gpu {:.3})", arm.name, wall, gpu_ms);
        }
        let (rec_wall, rec_gpu) = med(&samples[0]);
        let (items_wall, items_gpu) = med(&samples[1]);
        println!(
            "recorded path {:.3} ms/token (gpu {:.3}) | item path {:.3} ms/token (gpu {:.3}); {rounds} rounds x {per} tokens at pos {pos}",
            rec_wall, rec_gpu, items_wall, items_gpu
        );
        let mut rows = Vec::new();
        for (a, op) in ops.iter().enumerate() {
            if 5 + a >= samples.len() {
                break; // named-arms-only run
            }
            let (wall, gpu_ms) = med(&samples[5 + a]);
            let count = table.iter().filter(|r| !r.0 && r.2 == *op).count();
            rows.push(serde_json::json!({
                "op": op,
                "count": count,
                "ablated_wall_ms": wall,
                "ablated_gpu_ms": gpu_ms,
                "cost_ms": items_wall - wall,
                "cost_us_each": (items_wall - wall) / count as f64 * 1e3,
            }));
        }
        rows.sort_by(|a, b| b["cost_ms"].as_f64().unwrap_or(0.0).total_cmp(&a["cost_ms"].as_f64().unwrap_or(0.0)));
        let small_total: f64 = rows.iter().map(|r| r["cost_ms"].as_f64().unwrap_or(0.0)).sum();
        println!(
            "item path {:.3} ms/token: matvecs + fixed {:.3} ms | ablated small ops {:.3} ms across {} classes",
            items_wall,
            items_wall - small_total,
            small_total,
            rows.len()
        );
        for r in rows.iter().take(30) {
            let op_label = match r["op"].as_u64().map(|v| v as u32) {
                Some(model::gpu::OP_DELTA) => "delta".to_string(),
                Some(model::gpu::OP_ATTEND_FUSED) => "attend".to_string(),
                Some(model::gpu::OP_ARGMAX_STAGE1) => "argmax1".to_string(),
                Some(model::gpu::OP_ARGMAX_STAGE2) => "argmax2".to_string(),
                Some(model::gpu::OP_CONSUME) => "consume".to_string(),
                Some(model::gpu::OP_DYN) => "dyn".to_string(),
                Some(id) => id.to_string(),
                None => "?".to_string(),
            };
            println!(
                "  op {:<10} x{:<3} {:8.3} ms  ({:7.1} us each)",
                op_label,
                r["count"],
                r["cost_ms"].as_f64().unwrap_or(0.0),
                r["cost_us_each"].as_f64().unwrap_or(0.0)
            );
        }
        let json = serde_json::json!({
            "model": model.display().to_string(),
            "steps": steps,
            "rounds": rounds,
            "per_round_tokens": per,
            "pos": pos,
            "recorded_wall_ms": rec_wall, "recorded_gpu_ms": rec_gpu,
            "items_wall_ms": items_wall, "items_gpu_ms": items_gpu,
            "arms": named,
            "small_ops_ms": small_total,
            // (is_matvec, pipe index, op class id, groups) in dispatch order
            "table": table.iter().map(|r| serde_json::json!([r.0, r.1 as u64, r.2, r.3])).collect::<Vec<_>>(),
            "rows": rows,
        });
        if let Some(parent) = Path::new(&out_path).parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&out_path, serde_json::to_vec_pretty(&json)?)?;
        println!("wrote {out_path}");
    }

    Ok(())
}
