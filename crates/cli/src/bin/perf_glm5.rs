//! Benchmark & parity harness for GLM-5.3-Flash (`glm5_next`) on CUDA `TP=1|2` & 2× DGX Spark (`--peer`).

use anyhow::{ensure, Result};
use cuda::cluster::PeerSpec;
use cuda::{CudaOpts, CudaSampleCfg, Glm5Engine};
use std::path::PathBuf;
use std::time::Instant;
use tokenizer::Tokenizer;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let mut model_dir: Option<PathBuf> = None;
    let mut peer_str: Option<String> = None;
    let mut tp_size: usize = 1;
    let mut devices_str: Option<String> = None;
    let mut ctx_len: usize = 32_768;
    let mut chunk: usize = 1024;
    let mut pp_len: usize = 0;
    let mut n_gen: usize = 128;
    let mut prompt_text = String::from(
        "[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>Explain unified memory in two sentences.<|assistant|><think></think>",
    );
    let mut niah_len: usize = 0;
    let mut prefix_test = false;
    let mut agentic_ctxs: Vec<usize> = Vec::new();
    let mut draft_dir: Option<PathBuf> = None;
    let mut no_draft = false;
    let mut temp: f32 = 0.0;
    let mut seed: u64 = 42;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => { i += 1; model_dir = Some(PathBuf::from(&args[i])); }
            "--peer" => { i += 1; peer_str = Some(args[i].clone()); }
            "--tp" => { i += 1; tp_size = args[i].parse()?; }
            "--devices" => { i += 1; devices_str = Some(args[i].clone()); }
            "--ctx" => { i += 1; ctx_len = args[i].parse()?; }
            "--chunk" => { i += 1; chunk = args[i].parse()?; }
            "--pp" => { i += 1; pp_len = args[i].parse()?; }
            "--n-gen" => { i += 1; n_gen = args[i].parse()?; }
            "--prompt" => { i += 1; prompt_text = args[i].clone(); }
            "--niah" => { i += 1; niah_len = args[i].parse()?; }
            "--prefix-test" => { prefix_test = true; }
            "--draft" => { i += 1; draft_dir = Some(PathBuf::from(&args[i])); }
            "--no-draft" => { no_draft = true; }
            "--temp" => { i += 1; temp = args[i].parse()?; }
            "--seed" => { i += 1; seed = args[i].parse()?; }
            "--quant" => {
                i += 1;
                match args[i].to_ascii_lowercase().as_str() {
                    "q8" | "q8_0" => unsafe { std::env::set_var("LUNATIC_GLM5_DENSE_Q8", "1") },
                    "bf16" | "native" => unsafe { std::env::remove_var("LUNATIC_GLM5_DENSE_Q8") },
                    other => anyhow::bail!("unsupported --quant {other} (expected bf16|q8_0)"),
                }
            }
            "--agentic-bench" => {
                i += 1;
                agentic_ctxs = args[i]
                    .split(',')
                    .filter_map(|s| s.trim().parse::<usize>().ok())
                    .collect();
            }
            other => anyhow::bail!("unknown arg: {other}"),
        }
        i += 1;
    }

    let model_dir = model_dir.ok_or_else(|| anyhow::anyhow!("--model <dir> required"))?;
    let t_load = Instant::now();
    let tok = Tokenizer::from_hf_dir(&model_dir)?;
    let opts = CudaOpts::fast(!no_draft);
    let mut engine = if let Some(ref p) = peer_str {
        let spec = PeerSpec::parse(p)?;
        Glm5Engine::open_cluster(&model_dir, ctx_len, chunk, opts, &spec)?
    } else {
        let devs: Option<Vec<i32>> = devices_str.as_ref().map(|s| {
            s.split(',').filter_map(|x| x.trim().parse().ok()).collect()
        });
        Glm5Engine::open(&model_dir, ctx_len, chunk, opts, tp_size, devs.as_deref())?
    };
    if let Some(ref dd) = draft_dir {
        engine.attach_dflash2(dd)?;
    }
    eprintln!(
        "Loaded {} in {:.2}s (ctx={ctx_len}, chunk={chunk})",
        engine.backend_summary(),
        t_load.elapsed().as_secs_f64()
    );

    let eos_ids = engine.cfg().eos_token_ids.clone();
    if pp_len > 0 {
        ensure!(pp_len <= ctx_len, "--pp {pp_len} > --ctx {ctx_len}");
        let ids: Vec<u32> = (0..pp_len).map(|k| ((k * 31 + 7) % 10_000 + 100) as u32).collect();
        engine.reset()?;
        let t0 = Instant::now();
        let _ = engine.eval_logits(&ids)?;
        let dt = t0.elapsed().as_secs_f64();
        println!("pp{pp_len}: {:.1} tok/s ({:.2} ms)", pp_len as f64 / dt, dt * 1e3);
    }

    if prefix_test {
        let base: Vec<u32> = (0..2048).map(|k| ((k * 17 + 3) % 10_000 + 100) as u32).collect();
        let mut full = base.clone();
        full.extend_from_slice(&[500, 501, 502, 503, 504, 505, 506, 507]);
        engine.reset()?;
        let _ = engine.prime_prefix(&base)?;
        let t0 = Instant::now();
        let _ = engine.eval_logits(&full)?;
        let dt_ms = t0.elapsed().as_secs_f64() * 1e3;
        println!("prefix-test: cached={} / {}  warm TTFT={dt_ms:.2} ms", engine.last_prefix_hit(), full.len());
    }

    if !agentic_ctxs.is_empty() {
        for &base_len in &agentic_ctxs {
            ensure!(base_len + 512 <= ctx_len, "--agentic-bench {base_len} + 512 > --ctx {ctx_len}");
            let base: Vec<u32> = (0..base_len).map(|k| ((k * 37 + 11) % 10_000 + 200) as u32).collect();
            let t2_delta: Vec<u32> = (0..128).map(|k| ((k * 53 + 19) % 10_000 + 300) as u32).collect();
            let t3_delta: Vec<u32> = (0..256).map(|k| ((k * 71 + 29) % 10_000 + 400) as u32).collect();

            // Turn 1: Cold prefill + prime prefix
            engine.reset()?;
            let t0 = Instant::now();
            let _ = engine.prime_prefix(&base)?;
            let cold_s = t0.elapsed().as_secs_f64();

            // Turn 2: Warm append (+128 tok tool result) + decode
            let mut t2_prompt = base.clone();
            t2_prompt.extend_from_slice(&t2_delta);
            let t1 = Instant::now();
            let mut t2_first = None;
            let mut t2_out = Vec::new();
            let _ = engine.generate_stream(&t2_prompt, n_gen.min(64), CudaSampleCfg::default(), |t| {
                if t2_first.is_none() {
                    t2_first = Some(t1.elapsed().as_secs_f64());
                }
                t2_out.push(t);
                !eos_ids.contains(&t)
            })?;
            let t2_tot = t1.elapsed().as_secs_f64();
            let t2_ttft = t2_first.unwrap_or(t2_tot);
            let t2_dec = t2_out.len().saturating_sub(1) as f64 / (t2_tot - t2_ttft).max(1e-6);
            let t2_cached = engine.last_prefix_hit();

            // Turn 3: Warm branch (+256 tok follow-up) + decode
            let mut t3_prompt = base.clone();
            t3_prompt.extend_from_slice(&t3_delta);
            let t2 = Instant::now();
            let mut t3_first = None;
            let mut t3_out = Vec::new();
            let _ = engine.generate_stream(&t3_prompt, n_gen.min(64), CudaSampleCfg::default(), |t| {
                if t3_first.is_none() {
                    t3_first = Some(t2.elapsed().as_secs_f64());
                }
                t3_out.push(t);
                !eos_ids.contains(&t)
            })?;
            let t3_tot = t2.elapsed().as_secs_f64();
            let t3_ttft = t3_first.unwrap_or(t3_tot);
            let t3_dec = t3_out.len().saturating_sub(1) as f64 / (t3_tot - t3_ttft).max(1e-6);
            let t3_cached = engine.last_prefix_hit();

            println!(
                "agentic@{base_len}: cold_pf={:.1} tok/s ({:.2}s) | T2(+128): cached={t2_cached}/{} ttft={:.1} ms dec={:.2} tok/s ({} tok) | T3(+256): cached={t3_cached}/{} ttft={:.1} ms dec={:.2} tok/s ({} tok)",
                base_len as f64 / cold_s,
                cold_s,
                t2_prompt.len(),
                t2_ttft * 1e3,
                t2_dec,
                t2_out.len(),
                t3_prompt.len(),
                t3_ttft * 1e3,
                t3_dec,
                t3_out.len(),
            );
        }
    }

    if niah_len > 0 {
        let needle = "The secret passkey for the vault is 739184.";
        let filler = "The quick brown fox jumps over the lazy dog near the quiet river bank. ";
        let mut text = String::from("[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>Read the passage and answer the question.\n\n");
        let half_chars = (niah_len * 3) / 2;
        while text.len() < half_chars {
            text.push_str(filler);
        }
        text.push_str(needle);
        text.push('\n');
        while text.len() < half_chars * 2 {
            text.push_str(filler);
        }
        text.push_str("\nQuestion: What is the secret passkey for the vault?<|assistant|><think></think>");
        let mut ids = tok.tokenize_protocol_segment(&text)?;
        if ids.len() > niah_len {
            ids.truncate(niah_len);
        }
        engine.reset()?;
        let t0 = Instant::now();
        let mut out_ids = Vec::new();
        let _ = engine.generate_stream(&ids, 32, CudaSampleCfg::default(), |t| {
            out_ids.push(t);
            !eos_ids.contains(&t)
        })?;
        let reply = tok.decode(&out_ids)?;
        let pass = reply.contains("739184");
        println!(
            "NIAH@{} ({} tok, {:.2}s): {}  reply={:?}",
            niah_len,
            ids.len(),
            t0.elapsed().as_secs_f64(),
            if pass { "PASS" } else { "FAIL" },
            reply.trim()
        );
    }

    if n_gen > 0 {
        let ids = tok.encode(&prompt_text)?;
        engine.reset()?;
        let t0 = Instant::now();
        let mut first_t = None;
        let mut out_ids = Vec::new();
        let scfg = if temp > 0.0 {
            let _ = seed;
            CudaSampleCfg {
                temp,
                top_p: 0.95,
                top_k: 40,
                min_p: 0.0,
                presence_penalty: 0.0,
            }
        } else {
            CudaSampleCfg::default()
        };
        let stats = engine.generate_stream(&ids, n_gen, scfg, |t| {
            if first_t.is_none() {
                first_t = Some(t0.elapsed().as_secs_f64());
            }
            out_ids.push(t);
            !eos_ids.contains(&t)
        })?;
        let total = t0.elapsed().as_secs_f64();
        let ttft = first_t.unwrap_or(total);
        let dec_t = (total - ttft).max(1e-6);
        let dec_toks = out_ids.len().saturating_sub(1);
        let accept_str = if stats.drafted > 0 && stats.rounds > 0 {
            format!(", accept={:.2} tok/rnd ({} rounds)", 1.0 + stats.accepted as f64 / stats.rounds as f64, stats.rounds)
        } else {
            String::new()
        };
        println!(
            "tg{}: {:.2} tok/s (ttft={:.1} ms, {} tokens{accept_str})",
            out_ids.len(),
            dec_toks as f64 / dec_t,
            ttft * 1e3,
            out_ids.len()
        );
        println!("output: {}", tok.decode(&out_ids)?);
    }

    engine.shutdown_cluster();
    Ok(())
}
