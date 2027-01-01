#![cfg(all(feature = "vulkan", target_os = "macos"))]
//! A saved-conversation budget of zero must leave the engine serving short and long requests
//! and save nothing, and the default budget must save them again with the same logits.
//!
//! ```sh
//! QWEN35_TEST_MODEL=models/Qwen3.5-0.8B-Q4_K_M.gguf \
//! cargo test --release --locked --features metal -p model --test qwen35_bank_budget -- --ignored --nocapture
//! ```
use gguf::Gguf;
use model::qwen35_metal::Qwen35MetalEngine;
use std::path::PathBuf;

#[test]
#[ignore = "needs QWEN35_TEST_MODEL and a Metal GPU"]
fn zero_budget_serves_without_saving_and_the_default_budget_saves() -> anyhow::Result<()> {
    let Some(model) = std::env::var_os("QWEN35_TEST_MODEL").map(PathBuf::from) else {
        eprintln!("skipping: set QWEN35_TEST_MODEL");
        return Ok(());
    };
    let gpu = vk::Gpu::new()?;
    let g = Gguf::open(&model)?;
    // The weights laid out in memory, so the test needs no .qsc sidecar.
    let sc = model::weight_image::open(&g, &gpu, 16384, 0)?;
    let open = |budget_mb: Option<&str>| -> anyhow::Result<Qwen35MetalEngine> {
        // Single-threaded here: nothing else reads the environment while the engine opens.
        unsafe {
            match budget_mb {
                Some(v) => std::env::set_var("LUNATIC_BANK_BUDGET_MB", v),
                None => std::env::remove_var("LUNATIC_BANK_BUDGET_MB"),
            }
        }
        Ok(Qwen35MetalEngine::open(&g, &sc, &gpu, 8192, None, false)?)
    };
    let short: Vec<u32> = (0..300).map(|i| ((i as u64 * 7919 + 13) % 100_000) as u32).collect();
    let long: Vec<u32> = (0..2200).map(|i| ((i as u64 * 104_729 + 7) % 100_000) as u32).collect();

    let mut zero = open(Some("0"))?;
    let mut reference = Vec::new();
    for ids in [&short, &long] {
        let (first, hit) = zero.eval_logits(&gpu, &g, ids)?;
        assert_eq!(hit, 0);
        // Drop the live state so a restored row can only come from a saved conversation.
        zero.invalidate_live();
        let (again, hit) = zero.eval_logits(&gpu, &g, ids)?;
        assert_eq!(hit, 0, "a zero budget saves nothing: {} tokens", ids.len());
        assert!(first.iter().zip(&again).all(|(a, b)| a.to_bits() == b.to_bits()), "the two cold passes differ");
        reference.push(first);
    }

    let mut default = open(None)?;
    for (ids, expected) in [&short, &long].iter().zip(&reference) {
        let (_, hit) = default.eval_logits(&gpu, &g, ids)?;
        assert_eq!(hit, 0);
        default.invalidate_live();
        let (cached, hit) = default.eval_logits(&gpu, &g, ids)?;
        assert!(hit > 0, "the default budget saves a {}-token conversation", ids.len());
        assert!(cached.iter().zip(expected).all(|(a, b)| a.to_bits() == b.to_bits()), "cached logits differ from the cold pass under the zero budget");
    }
    println!("zero budget: {} and {} tokens served twice each, nothing saved; default budget: saved, logits identical", short.len(), long.len());
    Ok(())
}
