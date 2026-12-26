//! Replay an identical sequence on both runtimes, even after greedy disagreement.
//! stdin carries one JSON [prompt_ids, continuation_ids] pair per line.
#[cfg(all(target_os = "macos", feature = "vulkan"))]
fn main() -> anyhow::Result<()> {
    use anyhow::{ensure, Context};
    use model::{neutrino::metal::Engine, sample::argmax};
    use std::{
        io::{self, BufRead},
        path::PathBuf,
        time::Instant,
    };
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
#[cfg(not(all(target_os = "macos", feature = "vulkan")))]
fn main() -> anyhow::Result<()> {
    anyhow::bail!("perf_neutrino requires macOS and the Metal backend")
}
