//! Replay an identical sequence on both runtimes, even after greedy disagreement.
//! stdin carries one JSON [prompt_ids, continuation_ids] pair per line.
//!
//! CUDA (`--features cuda`): `perf_neutrino --weights <neutrino-2-mac.weights> [--draft FILE]
//! [--ctx N] [--tp 1|2] [--devices a,b] [--peer host[:port]]`
//! Metal (macOS): `perf_neutrino <neutrino-2-mac.weights>`
#[cfg(feature = "cuda")]
fn main() -> anyhow::Result<()> {
    use anyhow::{ensure, Context};
    use std::{
        io::{self, BufRead},
        path::PathBuf,
        time::Instant,
    };
    let args: Vec<String> = std::env::args().collect();
    let mut weights: Option<PathBuf> = None;
    let mut draft: Option<PathBuf> = None;
    let mut ctx: usize = 2048;
    let mut tp_opt: Option<usize> = None;
    let mut devices: Option<String> = None;
    let mut peer_raw: Option<String> = None;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--weights" | "--model" => {
                i += 1;
                weights = Some(PathBuf::from(args.get(i).context("missing --weights value")?));
            }
            "--draft" => {
                i += 1;
                draft = Some(PathBuf::from(args.get(i).context("missing --draft value")?));
            }
            "--ctx" => {
                i += 1;
                ctx = args.get(i).context("missing --ctx value")?.parse()?;
            }
            "--tp" => {
                i += 1;
                tp_opt = Some(args.get(i).context("missing --tp value")?.parse()?);
            }
            "--devices" => {
                i += 1;
                devices = Some(args.get(i).context("missing --devices value")?.clone());
            }
            "--peer" => {
                i += 1;
                peer_raw = Some(args.get(i).context("missing --peer value")?.clone());
            }
            other => {
                if weights.is_none() && !other.starts_with('-') {
                    weights = Some(PathBuf::from(other));
                } else {
                    anyhow::bail!("unknown argument {other}");
                }
            }
        }
        i += 1;
    }
    let path = weights.context(
        "usage: perf_neutrino --weights <neutrino-2-mac.weights> [--draft FILE] [--ctx N] [--tp 1|2] [--devices a,b] [--peer host[:port]]",
    )?;
    if peer_raw.is_none() {
        peer_raw = std::env::var("LUNATIC_PEER")
            .ok()
            .filter(|s| !s.trim().is_empty());
    }
    let tp = if peer_raw.is_some() {
        let t = tp_opt.unwrap_or(2);
        ensure!(t == 2, "--peer requires --tp 2 (got --tp {t})");
        2
    } else {
        tp_opt.unwrap_or(1)
    };
    ensure!(tp == 1 || tp == 2, "Neutrino-2 CUDA supports --tp 1 or --tp 2 (got --tp {tp})");
    ensure!((1..=131_072).contains(&ctx), "invalid Neutrino-2 context {ctx}");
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
    cuda::runtime::init()?;
    let t = Instant::now();
    let mut engine = if let Some(ref spec) = peer_spec {
        let dev0 = cuda::tp::resolve_tp_devices(1, devices.as_deref())?[0];
        cuda::neutrino::NeutrinoCuda::open_cluster_on_device(
            dev0,
            &path,
            draft.as_deref(),
            ctx,
            spec,
        )?
    } else {
        let devs = cuda::tp::resolve_tp_devices(tp, devices.as_deref())?;
        cuda::neutrino::NeutrinoCuda::open_tp(&devs, &path, ctx, draft.as_deref())?
    };
    eprintln!(
        "Powered by Neutrino, Fermion Research. Loaded in {:.2}s ({})",
        t.elapsed().as_secs_f64(),
        engine.backend_summary()
    );
    let (mut correct, mut total) = (0, 0);
    for line in io::stdin().lock().lines() {
        let (prompt, expected): (Vec<u32>, Vec<u32>) = serde_json::from_str(&line?)?;
        ensure!(
            !prompt.is_empty() && expected.len() >= 2 && prompt.len() + expected.len() <= ctx,
            "invalid replay length"
        );
        let start = Instant::now();
        let (mut scores, _) = engine.eval_logits(&prompt)?;
        ensure!(scores.iter().all(|v| v.is_finite()), "non-finite scores");
        let argmax = |s: &[f32]| {
            s.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i as u32)
                .unwrap_or(0)
        };
        let mut predicted = vec![argmax(&scores)];
        let prefill_s = start.elapsed().as_secs_f64();
        let start = Instant::now();
        for &id in &expected[..expected.len() - 1] {
            scores = engine.step_logits(id)?;
            ensure!(scores.iter().all(|v| v.is_finite()), "non-finite scores");
            predicted.push(argmax(&scores));
        }
        let seconds = start.elapsed().as_secs_f64();
        let matches = predicted
            .iter()
            .zip(&expected)
            .filter(|(a, b)| a == b)
            .count();
        correct += matches;
        total += expected.len();
        println!(
            "{}",
            serde_json::json!({"predicted":predicted,"matches":matches,"tokens":expected.len(),
            "prefill_s":prefill_s,"decode_tps":(expected.len()-1)as f64/seconds})
        );
    }
    ensure!(total > 0, "empty replay");
    eprintln!("{correct} / {total} greedy decisions match");
    engine.shutdown_cluster();
    Ok(())
}

#[cfg(all(target_os = "macos", feature = "vulkan", not(feature = "cuda")))]
fn main() -> anyhow::Result<()> {
    use anyhow::{ensure, Context};
    use model::{neutrino::metal::Engine, sample::argmax};
    use std::{
        io::{self, BufRead},
        path::PathBuf,
        time::Instant,
    };
    if std::env::args().any(|a| a == "--peer" || a.starts_with("--peer="))
        || std::env::var("LUNATIC_PEER")
            .ok()
            .is_some_and(|s| !s.trim().is_empty())
    {
        anyhow::bail!("--peer cluster TP=2 requires a CUDA build (--features cuda)");
    }
    let path = PathBuf::from(
        std::env::args_os()
            .nth(1)
            .context("usage: perf_neutrino <neutrino-2-mac.weights>")?,
    );
    let gpu = vk::Gpu::new()?;
    let t = Instant::now();
    let mut engine = Engine::new(&gpu, &path, 2048)?;
    eprintln!(
        "Powered by Neutrino, Fermion Research. Loaded in {:.2}s",
        t.elapsed().as_secs_f64()
    );
    let (mut correct, mut total) = (0, 0);
    for line in io::stdin().lock().lines() {
        let (prompt, expected): (Vec<u32>, Vec<u32>) = serde_json::from_str(&line?)?;
        ensure!(
            !prompt.is_empty() && expected.len() >= 2 && prompt.len() + expected.len() <= 2048,
            "invalid replay length"
        );
        let start = Instant::now();
        let (mut scores, _) = engine.eval_logits(&gpu, &prompt)?;
        ensure!(scores.iter().all(|v| v.is_finite()), "non-finite scores");
        let mut predicted = vec![argmax(&scores)];
        let prefill_s = start.elapsed().as_secs_f64();
        let start = Instant::now();
        for &id in &expected[..expected.len() - 1] {
            scores = engine.step_logits(&gpu, id)?;
            ensure!(scores.iter().all(|v| v.is_finite()), "non-finite scores");
            predicted.push(argmax(&scores));
        }
        let seconds = start.elapsed().as_secs_f64();
        let matches = predicted
            .iter()
            .zip(&expected)
            .filter(|(a, b)| a == b)
            .count();
        correct += matches;
        total += expected.len();
        println!(
            "{}",
            serde_json::json!({"predicted":predicted,"matches":matches,"tokens":expected.len(),
            "prefill_s":prefill_s,"decode_tps":(expected.len()-1)as f64/seconds})
        );
    }
    ensure!(total > 0, "empty replay");
    eprintln!("{correct} / {total} greedy decisions match");
    Ok(())
}

#[cfg(not(any(feature = "cuda", all(target_os = "macos", feature = "vulkan"))))]
fn main() -> anyhow::Result<()> {
    anyhow::bail!("perf_neutrino requires the CUDA or the macOS Metal backend")
}
