//! Tokenizer data carried in the GGUF.

use crate::Meta;
use anyhow::Result;

pub struct Vocab {
    pub tokens: Vec<String>,
    pub scores: Vec<f32>,
    pub merges: Vec<String>,
    pub bos: u32,
    pub eos: u32,
}

impl Vocab {
    pub fn from_meta(meta: &Meta) -> Result<Self> {
        Ok(Vocab {
            tokens: meta.get_str_array("tokenizer.ggml.tokens").unwrap_or_default(),
            scores: meta.get_f32_array("tokenizer.ggml.scores").unwrap_or_default(),
            merges: meta.get_str_array("tokenizer.ggml.merges").unwrap_or_default(),
            bos: meta.get_u32("tokenizer.ggml.bos_token_id").unwrap_or(0),
            eos: meta.get_u32("tokenizer.ggml.eos_token_id").unwrap_or(0),
        })
    }
}
