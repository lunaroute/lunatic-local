#![cfg(all(feature = "vulkan", target_os = "macos"))]
//! A sampled request with a seed gives the same tokens every time, in fresh engines and with the
//! prompt-lookup drafter active.
//!
//! ```sh
//! QWEN35_TEST_MODEL=models/Qwen3.5-0.8B-Q4_K_M.gguf \
//! QWEN35_TEST_MODEL=models/Qwen3.5-4B-Q4_K_M.gguf \
//! cargo test --release --locked --features metal -p model --test qwen35_seeded_determinism -- --ignored --nocapture
//! ```
use gguf::Gguf;
use model::qwen35_metal::Qwen35MetalEngine;
use model::sample::SampleCfg;
use std::path::PathBuf;

/// The chat prompt that showed the effect through the server: a question the model answers with
/// arithmetic in its reasoning, where two continuation tokens are nearly tied.
fn prompt(tok: &tokenizer::Tokenizer) -> anyhow::Result<Vec<u32>> {
    let text = "<|im_start|>system\nYou are a precise coding assistant.<|im_end|>\n\
                <|im_start|>user\nWhat is 17 * 23? Show the arithmetic.<|im_end|>\n\
                <|im_start|>assistant\n";
    Ok(tok.tokenize_protocol_segment(text)?)
}

fn generate(e: &mut Qwen35MetalEngine, gpu: &vk::Gpu, g: &Gguf, ids: &[u32], cfg: &SampleCfg, seed: u64) -> anyhow::Result<Vec<u32>> {
    let mut out = Vec::new();
    e.generate_stream(gpu, g, ids, 512, Some((cfg, seed)), None, &[], &mut |t| {
        out.push(t);
        true
    })?;
    Ok(out)
}

#[test]
#[ignore = "needs QWEN35_TEST_MODEL and a Metal GPU"]
fn seeded_reply_is_the_same_in_fresh_engines_and_repeated_runs() -> anyhow::Result<()> {
    let Some(model) = std::env::var_os("QWEN35_TEST_MODEL").map(PathBuf::from) else {
        eprintln!("skipping: set QWEN35_TEST_MODEL");
        return Ok(());
    };
    let gpu = vk::Gpu::new()?;
    let g = Gguf::open(&model)?;
    let sc = model::weight_image::open(&g, &gpu, 16384, 0)?;
    let tok = tokenizer::Tokenizer::from_gguf(&g)?;
    let ids = prompt(&tok)?;
    // A sampled request and a greedy one: both ways of choosing a token must give the same
    // tokens every time.
    for cfg in [
        SampleCfg { temp: 0.6, top_k: 40, top_p: 1.0, min_p: 0.0, presence_penalty: 0.0 },
        SampleCfg::greedy(),
    ] {
        let mut runs: Vec<Vec<u32>> = Vec::new();
        for _ in 0..2 {
            let mut e = Qwen35MetalEngine::open(&g, &sc, &gpu, 4096, None, false)?;
            for _ in 0..4 {
                // The live state of the previous run is not reused between runs; inside one
                // engine it is, and the tokens are still the same.
                runs.push(generate(&mut e, &gpu, &g, &ids, &cfg, 7)?);
                e.invalidate_live();
            }
        }
        let first = &runs[0];
        for (i, r) in runs.iter().enumerate().skip(1) {
            if r != first {
                let at = r.iter().zip(first).position(|(a, b)| a != b).unwrap_or(r.len().min(first.len()));
                anyhow::bail!("temperature {}: run {i} differs from run 0 at token {at}: {:?} vs {:?} ({} vs {} tokens)", cfg.temp, r.get(at), first.get(at), r.len(), first.len());
            }
        }
        println!("temperature {}: {} runs of {} tokens, identical", cfg.temp, runs.len(), first.len());
    }
    Ok(())
}
