//! Benchmark, CPU parity, MTP speculative equivalence, and perplexity harness for
//! NVIDIA Nemotron 3 / 3.5 Hybrid (`nemotron_h`, `nemotron_h_moe`) across CUDA and Vulkan/Metal.

use anyhow::{Context, Result};
use gguf::Gguf;
use model::nemotron_h::{discover_mtp_gguf, NemotronHConfig, NemotronHCpu};
use sidecar::Sidecar;
use std::path::{Path, PathBuf};
use std::time::Instant;
use tokenizer::Tokenizer;

fn cos_and_mad(a: &[f32], b: &[f32]) -> (f64, f32) {
    let (mut dot, mut na, mut nb, mut mad) = (0.0f64, 0.0f64, 0.0f64, 0.0f32);
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += f64::from(x) * f64::from(y);
        na += f64::from(x) * f64::from(x);
        nb += f64::from(y) * f64::from(y);
        mad = mad.max((x - y).abs());
    }
    let cos = if na > 0.0 && nb > 0.0 {
        dot / (na.sqrt() * nb.sqrt())
    } else {
        1.0
    };
    (cos, mad)
}

#[cfg(all(target_os = "macos", feature = "vulkan"))]
fn open_sidecar(g: &Gguf, _path: &Path) -> Result<Sidecar> {
    model::weight_image::open(g, &vk::Gpu::new()?, 16_384, 0)
}

#[cfg(not(all(target_os = "macos", feature = "vulkan")))]
fn open_sidecar(g: &Gguf, path: &Path) -> Result<Sidecar> {
    let sc_path = path.with_extension("qsc");
    let align: u64 = if cfg!(target_os = "macos") { 16384 } else { 4096 };
    match Sidecar::open(&sc_path) {
        Ok(s) if !s.needs_rebuild(g) && s.header().align >= align => Ok(s),
        _ => {
            println!("building sidecar {} (align {align})...", sc_path.display());
            let t0 = Instant::now();
            let hdr = sidecar::build(g, &sc_path, align)?;
            println!(
                "built sidecar: {} tensors in {:.1}s",
                hdr.tensors.len(),
                t0.elapsed().as_secs_f64()
            );
            Sidecar::open(&sc_path)
        }
    }
}

fn usage() -> ! {
    eprintln!(
        "Usage: perf_nemotron --model <MODEL.gguf> [--mtp <MTP.gguf> | --no-mtp] [--ctx 8192] [--chunk 512] [--tp 1|2] [--devices 0,1] [--peer host[:port]] [--pp 512] [--n-gen 128] [--device N] [--vulkan] [--prompt TEXT] [--check-cpu-parity] [--verify-mtp-parity] [--ppl FILE] [--max-ppl-tokens 512]"
    );
    std::process::exit(2);
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn run_cuda(
    model_path: &Path,
    g: &Gguf,
    sc: &Sidecar,
    cfg: &NemotronHConfig,
    tok: &Tokenizer,
    ext_mtp: Option<&(Gguf, Sidecar)>,
    ctx: u32,
    chunk: usize,
    pp_len: usize,
    n_gen: usize,
    use_spec: bool,
    device_ord: Option<usize>,
    tp_size: usize,
    devices_spec: Option<&str>,
    peer_spec: Option<&cuda::cluster::PeerSpec>,
    prompt_arg: Option<&str>,
    ppl_file: Option<&str>,
    max_ppl: usize,
    check_cpu: bool,
    verify_mtp: bool,
    t_load: Instant,
) -> Result<()> {
    let mut rt = if let Some(peer) = peer_spec {
        let dev0 = cuda::runtime::Device::get(device_ord.unwrap_or(0))?;
        cuda::NemotronHRunner::open_cluster(
            dev0,
            g,
            sc,
            ctx as usize,
            chunk,
            ext_mtp.map(|(mg, msc)| (mg, msc)),
            use_spec,
            peer,
        )?
    } else if tp_size > 1 {
        anyhow::ensure!(tp_size == 2, "perf_nemotron supports --tp 1 or --tp 2");
        let devs = cuda::tp::resolve_tp_devices(2, devices_spec)?;
        let devs: [cuda::runtime::Device; 2] = devs.try_into().map_err(|_| anyhow::anyhow!("--tp 2 requires 2 CUDA devices"))?;
        cuda::NemotronHRunner::open_tp2(
            devs,
            g,
            sc,
            ctx as usize,
            chunk,
            ext_mtp.map(|(mg, msc)| (mg, msc)),
            use_spec,
        )?
    } else {
        cuda::NemotronHRunner::open_default(
            g,
            sc,
            ctx as usize,
            chunk,
            ext_mtp.map(|(mg, msc)| (mg, msc)),
            use_spec,
            device_ord,
        )?
    };
    println!(
        "Loaded {} (arch={}, trunk={}L, mamba={}, attn={}, moe={}, latent={}, mtp={} [spec={use_spec}]) in {:.2}s | CUDA {}",
        model_path.file_name().and_then(|s| s.to_str()).unwrap_or("model"),
        cfg.arch,
        cfg.n_trunk_layers,
        cfg.n_mamba_layers,
        cfg.n_attn_layers,
        cfg.is_moe(),
        cfg.moe_latent_size,
        if ext_mtp.is_some() { "external" } else if cfg.has_inline_mtp { "inline" } else { "none" },
        t_load.elapsed().as_secs_f64(),
        rt.device_name(),
    );

    if check_cpu {
        let p_ids = tok.encode("<|im_start|>user\nExplain 2+2 briefly.<|im_end|>\n<|im_start|>assistant\n<think></think>")?;
        let short = &p_ids[..p_ids.len().min(8)];
        let t_cpu = Instant::now();
        let cpu = NemotronHCpu::new(cfg.clone());
        let (cpu_logits, _, _) = cpu.eval_sequence(g, None, short, None)?;
        let pf_logits = rt.eval_logits(short)?.0;
        rt.reset()?;
        let mut st_logits = Vec::new();
        for (i, &t) in short.iter().enumerate() {
            st_logits = rt.step_logits(t, i)?.1;
        }
        let (cp, mp) = cos_and_mad(&cpu_logits, &pf_logits);
        let (cs, ms) = cos_and_mad(&cpu_logits, &st_logits);
        let cpu_top = model::sample::argmax(&cpu_logits);
        let pf_top = model::sample::argmax(&pf_logits);
        let st_top = model::sample::argmax(&st_logits);
        println!(
            "CPU Parity (n={}, {:.1}s): prefill cos={cp:.6} mad={mp:.6} top1={pf_top} | step cos={cs:.6} mad={ms:.6} top1={st_top} (cpu top1={cpu_top})",
            short.len(),
            t_cpu.elapsed().as_secs_f64()
        );
        if rt.has_mtp {
            let mut mtp_next = short[1..].to_vec();
            mtp_next.push(cpu_top);
            let (_, _, cpu_mtp_opt) = cpu.eval_sequence(g, ext_mtp.map(|(mg, _)| mg), short, Some(&mtp_next))?;
            let cpu_mtp = cpu_mtp_opt.context("missing cpu mtp")?;
            let gpu_mtp = rt.eval_mtp_after_prompt(short, cpu_top)?;
            let (cm, mm) = cos_and_mad(&cpu_mtp, &gpu_mtp);
            println!(
                "MTP CPU Parity: cos={cm:.6} mad={mm:.6} gpu_top1={} cpu_top1={}",
                model::sample::argmax(&gpu_mtp),
                model::sample::argmax(&cpu_mtp)
            );
        }
    }

    if verify_mtp {
        anyhow::ensure!(rt.has_mtp, "--verify-mtp-parity requires a model with MTP (`blk.*.nextn.*` or `--mtp`)");
        let prompts = [
            "<|im_start|>user\nDerive the sum of the first n squares concisely.<|im_end|>\n<|im_start|>assistant\n<think></think>",
            "<|im_start|>user\nWrite a Python function `quicksort(xs)` cleanly.<|im_end|>\n<|im_start|>assistant\n<think></think>",
            "<|im_start|>user\nReturn a JSON array of 10 planets with name, mass_earth, and moons.<|im_end|>\n<|im_start|>assistant\n<think></think>",
        ];
        for (pi, p) in prompts.iter().enumerate() {
            let ids = tok.encode(p)?;
            rt.reset()?;
            let (base_out, st0) = rt.generate_stream(&ids, n_gen, None, false, &mut |_| true)?;
            rt.reset()?;
            let (mtp_out, st1) = rt.generate_stream(&ids, n_gen, None, true, &mut |_| true)?;
            anyhow::ensure!(
                base_out == mtp_out,
                "MTP parity diverged on prompt #{pi}! plain={base_out:?} vs mtp={mtp_out:?}"
            );
            let tps0 = base_out.len().saturating_sub(1) as f64 / st0.verify_secs.max(1e-9);
            let tps1 = mtp_out.len().saturating_sub(1) as f64 / st1.verify_secs.max(1e-9);
            let rate = 100.0 * st1.accepted as f64 / st1.drafted.max(1) as f64;
            println!(
                "MTP Parity #{pi} (exact {}/{}): plain={tps0:.2} tok/s | mtp+burst={tps1:.2} tok/s ({:.2}x) | accept={}/{} ({rate:.1}%)",
                mtp_out.len(),
                base_out.len(),
                tps1 / tps0.max(1e-9),
                st1.accepted,
                st1.drafted,
            );
        }
    }

    if let Some(fpath) = ppl_file {
        let text = std::fs::read_to_string(fpath).with_context(|| format!("read {fpath}"))?;
        let mut ids = tok.encode(&text)?;
        let limit = ((ctx as usize) - 1).min(max_ppl);
        ids.truncate(limit + 1);
        anyhow::ensure!(ids.len() >= 4, "ppl file too short");
        rt.reset()?;
        let mut nll_all = 0.0f64;
        let mut nll_half = 0.0f64;
        let mut n_all = 0usize;
        let mut n_half = 0usize;
        let mut top1_hits = 0usize;
        let half_start = (ids.len() - 1) / 2;
        let t0 = Instant::now();
        for pos in 0..ids.len() - 1 {
            let (pred, logits) = rt.step_logits(ids[pos], pos)?;
            let target = ids[pos + 1] as usize;
            if pred as usize == target {
                top1_hits += 1;
            }
            let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let lse = max_l as f64 + logits.iter().map(|&v| ((v - max_l) as f64).exp()).sum::<f64>().ln();
            let loss = lse - logits[target] as f64;
            nll_all += loss;
            n_all += 1;
            if pos >= half_start {
                nll_half += loss;
                n_half += 1;
            }
        }
        println!(
            "PPL ({fpath}, {n_all} tok, {:.2}s): ppl_all={:.4} | ppl_2nd_half={:.4} | top1={:.2}%",
            t0.elapsed().as_secs_f64(),
            (nll_all / n_all as f64).exp(),
            (nll_half / n_half.max(1) as f64).exp(),
            100.0 * top1_hits as f64 / n_all as f64
        );
    }

    if prompt_arg.is_some() || (!check_cpu && !verify_mtp && ppl_file.is_none()) || pp_len > 0 {
        let ids: Vec<u32> = if let Some(p) = prompt_arg {
            tok.encode(p)?
        } else {
            let unit = tok.encode(
                "The quick brown fox jumps over the lazy dog near the sunlit river bank while birds sing softly in the tall oak trees above the quiet valley. ",
            )?;
            let mut v = Vec::with_capacity(pp_len);
            while v.len() < pp_len {
                v.extend_from_slice(&unit);
            }
            v.truncate(pp_len);
            v
        };

        // Warmup
        rt.reset()?;
        let _ = rt.generate_stream(&ids[..ids.len().min(16)], 4, None, use_spec, &mut |_| true)?;

        // Pure prefill
        rt.reset()?;
        let tp0 = Instant::now();
        let _ = rt.prefill(&ids, false)?;
        let pf_s = tp0.elapsed().as_secs_f64();

        // End-to-end generate_stream
        rt.reset()?;
        let t_tot0 = Instant::now();
        let (out_ids, st) = rt.generate_stream(&ids, n_gen, None, use_spec, &mut |_| true)?;
        let wall_s = t_tot0.elapsed().as_secs_f64();
        let emitted = out_ids.len();
        let tg_tps = if emitted > 1 && st.verify_secs > 0.0 {
            (emitted - 1) as f64 / st.verify_secs
        } else {
            0.0
        };
        println!(
            "Nemotron-H CUDA: pp{} -> pf={:.1} t/s ({:.1} ms) | tg{}={:.2} t/s ({:.2} ms/tok) | wall={:.2}s | spec={}/{} ({:.1}%) | vram={:.2} GiB | sample={:?}",
            ids.len(),
            ids.len() as f64 / pf_s.max(1e-9),
            pf_s * 1e3,
            emitted,
            tg_tps,
            if tg_tps > 0.0 { 1000.0 / tg_tps } else { 0.0 },
            wall_s,
            st.accepted,
            st.drafted,
            100.0 * st.accepted as f64 / st.drafted.max(1) as f64,
            rt.vram_used_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
            tok.decode(&out_ids[..out_ids.len().min(48)]).unwrap_or_default(),
        );
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let has = |k: &str| args.iter().any(|a| a == k);
    let flag_s = |k: &str| -> Option<String> {
        args.windows(2).find(|w| w[0] == k).map(|w| w[1].clone())
    };
    let flag_u = |k: &str, def: usize| -> usize {
        flag_s(k).and_then(|s| s.parse().ok()).unwrap_or(def)
    };

    if has("--help") || has("-h") {
        usage();
    }
    let model_path = PathBuf::from(flag_s("--model").unwrap_or_else(|| usage()));
    let ctx = flag_u("--ctx", 8192) as u32;
    let chunk_opt = flag_s("--chunk").and_then(|s| s.parse::<usize>().ok());
    let chunk = chunk_opt.unwrap_or(512);
    let pp_len = flag_u("--pp", 512);
    let n_gen = flag_u("--n-gen", 128);
    let no_mtp = has("--no-mtp");
    let force_vulkan = has("--vulkan");
    let device_ord = flag_s("--device").and_then(|s| s.parse::<usize>().ok());
    let explicit_mtp = flag_s("--mtp").map(PathBuf::from);
    let prompt_arg = flag_s("--prompt");
    let ppl_file = flag_s("--ppl");
    let max_ppl = flag_u("--max-ppl-tokens", 512);
    let check_cpu = has("--check-cpu-parity");
    let verify_mtp = has("--verify-mtp-parity");
    let peer_raw = flag_s("--peer").or_else(|| {
        std::env::var("LUNATIC_PEER")
            .ok()
            .filter(|s| !s.trim().is_empty())
    });
    let tp_size: usize = if peer_raw.is_some() {
        let t = flag_s("--tp").and_then(|s| s.parse().ok()).unwrap_or(2);
        anyhow::ensure!(t == 2, "--peer requires --tp 2 (got --tp {t})");
        2
    } else {
        flag_s("--tp").and_then(|s| s.parse().ok()).unwrap_or(1)
    };
    let devices_spec = flag_s("--devices");

    let t_load = Instant::now();
    let g = Gguf::open(&model_path)?;
    let sc = open_sidecar(&g, &model_path)?;
    let cfg = NemotronHConfig::from_gguf(&g)?;
    let tok = Tokenizer::from_gguf(&g)?;

    let ext_mtp_path = if no_mtp {
        None
    } else if explicit_mtp.is_some() {
        explicit_mtp
    } else if cfg.has_inline_mtp {
        None
    } else {
        discover_mtp_gguf(&model_path)
    };
    let ext_mtp = if let Some(ref mp) = ext_mtp_path {
        let mg = Gguf::open(mp)?;
        let msc = open_sidecar(&mg, mp)?;
        Some((mg, msc))
    } else {
        None
    };
    let use_spec = !no_mtp;

    #[cfg(feature = "cuda")]
    if !force_vulkan && (!cfg!(feature = "vulkan") || cuda::runtime::has_cuda_gpu()) {
        let peer_spec = peer_raw
            .as_deref()
            .map(cuda::cluster::PeerSpec::parse)
            .transpose()?;
        if peer_spec.is_some()
            && std::env::var("LUNATIC_PEER_BIN")
                .ok()
                .map_or(true, |v| v.trim().is_empty())
        {
            if let Ok(exe) = std::env::current_exe() {
                let sib = exe.with_file_name("lunatic-local");
                if sib.is_file() {
                    unsafe { std::env::set_var("LUNATIC_PEER_BIN", &sib) };
                }
            }
        }
        let local_tp = if peer_spec.is_some() { 1 } else { tp_size.max(1) };
        let cuda_chunk = chunk_opt.unwrap_or_else(|| {
            let vram0 = cuda::runtime::min_device_total_vram_bytes(local_tp, devices_spec.as_deref());
            if vram0 >= 40 * (1usize << 30) { 2048 } else { 512 }
        });
        return run_cuda(
            &model_path,
            &g,
            &sc,
            &cfg,
            &tok,
            ext_mtp.as_ref(),
            ctx,
            cuda_chunk,
            pp_len,
            n_gen,
            use_spec,
            device_ord,
            tp_size,
            devices_spec.as_deref(),
            peer_spec.as_ref(),
            prompt_arg.as_deref(),
            ppl_file.as_deref(),
            max_ppl,
            check_cpu,
            verify_mtp,
            t_load,
        );
    }

    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (chunk, force_vulkan, device_ord, prompt_arg, ppl_file, max_ppl, check_cpu, verify_mtp, pp_len, n_gen, use_spec, t_load, ext_mtp);
        anyhow::bail!("perf_nemotron requires a CUDA GPU or Vulkan feature enabled");
    }

    #[cfg(feature = "vulkan")]
    {
        let _ = (chunk, force_vulkan, device_ord);
        use model::nemotron_h_gpu::NemotronHGpu;
        let gpu = vk::Gpu::new()?;
        let mut rt = NemotronHGpu::new(
            &g,
            &cfg,
            &sc,
            &gpu,
            ctx,
            ext_mtp.as_ref().map(|(mg, msc)| (mg, msc)),
        )?;
        println!(
            "Loaded {} (arch={}, trunk={}L, mamba={}, attn={}, moe={}, latent={}, mtp={} [spec={use_spec}]) in {:.2}s | {}",
            model_path.file_name().and_then(|s| s.to_str()).unwrap_or("model"),
            cfg.arch,
            cfg.n_trunk_layers,
            cfg.n_mamba_layers,
            cfg.n_attn_layers,
            cfg.is_moe(),
            cfg.moe_latent_size,
            if cfg.has_inline_mtp { "inline" } else if ext_mtp.is_some() { "external" } else { "none" },
            t_load.elapsed().as_secs_f64(),
            gpu.info().lines().next().unwrap_or("GPU"),
        );

        if check_cpu {
            let p_ids = tok.encode("<|im_start|>user\nExplain 2+2 briefly.<|im_end|>\n<|im_start|>assistant\n<think></think>")?;
            let short = &p_ids[..p_ids.len().min(8)];
            let t_cpu = Instant::now();
            let cpu = NemotronHCpu::new(cfg.clone());
            let (cpu_logits, _, _) = cpu.eval_sequence(&g, None, short, None)?;
            let pf_logits = rt.eval_logits(&gpu, short)?.0;
            rt.reset_state(&gpu)?;
            let mut st_logits = Vec::new();
            for (i, &t) in short.iter().enumerate() {
                st_logits = rt.step(&gpu, t, i as u32)?.1;
            }
            let (cp, mp) = cos_and_mad(&cpu_logits, &pf_logits);
            let (cs, ms) = cos_and_mad(&cpu_logits, &st_logits);
            let cpu_top = model::sample::argmax(&cpu_logits);
            let pf_top = model::sample::argmax(&pf_logits);
            let st_top = model::sample::argmax(&st_logits);
            println!(
                "CPU Parity (n={}, {:.1}s): prefill cos={cp:.6} mad={mp:.6} top1={pf_top} | step cos={cs:.6} mad={ms:.6} top1={st_top} (cpu top1={cpu_top})",
                short.len(),
                t_cpu.elapsed().as_secs_f64()
            );
        }

        if verify_mtp {
            anyhow::ensure!(rt.has_mtp(), "--verify-mtp-parity requires a model with MTP (`blk.*.nextn.*` or `--mtp`)");
            let prompts = [
                "<|im_start|>user\nDerive the sum of the first n squares concisely.<|im_end|>\n<|im_start|>assistant\n<think></think>",
                "<|im_start|>user\nWrite a Python function `quicksort(xs)` cleanly.<|im_end|>\n<|im_start|>assistant\n<think></think>",
                "<|im_start|>user\nReturn a JSON array of 10 planets with name, mass_earth, and moons.<|im_end|>\n<|im_start|>assistant\n<think></think>",
            ];
            for (pi, p) in prompts.iter().enumerate() {
                let ids = tok.encode(p)?;
                rt.reset_state(&gpu)?;
                let t0 = Instant::now();
                let (base_out, _, _) = rt.generate_greedy(&gpu, &ids, n_gen, false)?;
                let dt0 = t0.elapsed().as_secs_f64();

                rt.reset_state(&gpu)?;
                let t1 = Instant::now();
                let (mtp_out, acc, draft) = rt.generate_greedy(&gpu, &ids, n_gen, true)?;
                let dt1 = t1.elapsed().as_secs_f64();

                anyhow::ensure!(
                    base_out == mtp_out,
                    "MTP parity diverged on prompt #{pi}! plain={base_out:?} vs mtp={mtp_out:?}"
                );
                let tps0 = base_out.len() as f64 / dt0.max(1e-9);
                let tps1 = mtp_out.len() as f64 / dt1.max(1e-9);
                let rate = 100.0 * acc as f64 / draft.max(1) as f64;
                println!(
                    "MTP Parity #{pi} (exact {}/{}): plain={tps0:.2} tok/s | mtp={tps1:.2} tok/s ({:.2}x) | accept={acc}/{draft} ({rate:.1}%)",
                    mtp_out.len(),
                    base_out.len(),
                    tps1 / tps0.max(1e-9)
                );
            }
        }

        if let Some(ref fpath) = ppl_file {
            let text = std::fs::read_to_string(fpath).with_context(|| format!("read {fpath}"))?;
            let mut ids = tok.encode(&text)?;
            let limit = ((ctx as usize) - 1).min(max_ppl);
            ids.truncate(limit + 1);
            anyhow::ensure!(ids.len() >= 4, "ppl file too short");
            rt.reset_state(&gpu)?;
            let mut nll_all = 0.0f64;
            let mut nll_half = 0.0f64;
            let mut n_all = 0usize;
            let mut n_half = 0usize;
            let mut top1_hits = 0usize;
            let half_start = (ids.len() - 1) / 2;
            let t0 = Instant::now();
            for pos in 0..ids.len() - 1 {
                let (pred, logits) = rt.step(&gpu, ids[pos], pos as u32)?;
                let target = ids[pos + 1] as usize;
                if pred as usize == target {
                    top1_hits += 1;
                }
                let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let lse = max_l as f64 + logits.iter().map(|&v| ((v - max_l) as f64).exp()).sum::<f64>().ln();
                let loss = lse - logits[target] as f64;
                nll_all += loss;
                n_all += 1;
                if pos >= half_start {
                    nll_half += loss;
                    n_half += 1;
                }
            }
            println!(
                "PPL ({fpath}, {n_all} tok, {:.2}s): ppl_all={:.4} | ppl_2nd_half={:.4} | top1={:.2}%",
                t0.elapsed().as_secs_f64(),
                (nll_all / n_all as f64).exp(),
                (nll_half / n_half.max(1) as f64).exp(),
                100.0 * top1_hits as f64 / n_all as f64
            );
        }

        if prompt_arg.is_some() || (!check_cpu && !verify_mtp && ppl_file.is_none()) || pp_len > 0 {
            let ids: Vec<u32> = if let Some(ref p) = prompt_arg {
                tok.encode(p)?
            } else {
                let unit = tok.encode(
                    "The quick brown fox jumps over the lazy dog near the sunlit river bank while birds sing softly in the tall oak trees above the quiet valley. ",
                )?;
                let mut v = Vec::with_capacity(pp_len);
                while v.len() < pp_len {
                    v.extend_from_slice(&unit);
                }
                v.truncate(pp_len);
                v
            };

            rt.reset_state(&gpu)?;
            let _ = rt.generate_stream(&gpu, &ids[..ids.len().min(16)], 4, use_spec, None, &mut |_| true)?;

            rt.reset_state(&gpu)?;
            let tp0 = Instant::now();
            let _ = rt.prefill_range(&gpu, &ids, 0, true)?;
            let pf_s = tp0.elapsed().as_secs_f64();

            rt.reset_state(&gpu)?;
            let mut out_ids = Vec::with_capacity(n_gen);
            let mut first_at: Option<Instant> = None;
            let t_tot0 = Instant::now();
            let (emitted, _) = rt.generate_stream(&gpu, &ids, n_gen, use_spec, None, &mut |t| {
                first_at.get_or_insert_with(Instant::now);
                out_ids.push(t);
                true
            })?;
            let end_at = Instant::now();
            let dec_s = first_at
                .map(|f| end_at.duration_since(f).as_secs_f64())
                .unwrap_or(0.0);
            let wall_s = end_at.duration_since(t_tot0).as_secs_f64();
            let (acc, draft) = rt.last_mtp_stats();
            let tg_tps = if emitted > 1 && dec_s > 0.0 {
                (emitted - 1) as f64 / dec_s
            } else {
                0.0
            };
            println!(
                "Nemotron-H: pp{} -> pf={:.1} t/s ({:.1} ms) | tg{}={:.2} t/s ({:.2} ms/tok) | wall={:.2}s | mtp={acc}/{draft} ({:.1}%) | sample={:?}",
                ids.len(),
                ids.len() as f64 / pf_s.max(1e-9),
                pf_s * 1e3,
                emitted,
                tg_tps,
                if tg_tps > 0.0 { 1000.0 / tg_tps } else { 0.0 },
                wall_s,
                100.0 * acc as f64 / draft.max(1) as f64,
                tok.decode(&out_ids[..out_ids.len().min(48)]).unwrap_or_default(),
            );
        }
        Ok(())
    }
}
