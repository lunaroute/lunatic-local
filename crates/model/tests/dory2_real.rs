//! Reads the real Dory 2.0 4B GGUF header. Needs `DORY2_GGUF`; no GPU.

use gguf::Gguf;
use model::dory2::Dory2Config;
use std::path::PathBuf;

#[test]
#[ignore = "needs the real model: set DORY2_GGUF"]
fn dory2_real_config() {
    let path = PathBuf::from(std::env::var("DORY2_GGUF").expect("DORY2_GGUF"));
    let g = Gguf::open(&path).unwrap();
    let c = Dory2Config::from_gguf(&g).unwrap();
    assert_eq!(c.n_embd, 3072);
    assert_eq!(c.n_vocab, 131072);
    assert_eq!(c.max_loops, 4);
    assert!(c.eos_ids.contains(&2) && c.eos_ids.contains(&11), "eos_ids {:?}", c.eos_ids);
    assert_eq!(g.tensors.len(), 774);
    assert_eq!(c.conv_dim(), 11264);
    assert_eq!(c.schedule(4).len(), 124);
}
