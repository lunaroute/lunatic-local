//! ggml tensor types as they appear on disk: id, block shape, and byte size.
//! Layout/decoding lives in the `quant` crate; this is only what the file format needs.

use anyhow::{anyhow, Result};

pub(crate) fn element_count(dims: &[u64]) -> Result<u64> {
    if dims.contains(&0) {
        return Ok(0);
    }
    dims.iter()
        .try_fold(1u64, |count, &dim| count.checked_mul(dim))
        .ok_or_else(|| anyhow!("GGUF tensor element count overflows"))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum GgufType {
    F32, F16,
    Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1,
    Q2K, Q3K, Q4K, Q5K, Q6K, Q8K,
    Iq1S, Iq1M, Iq2Xxs, Iq2Xs, Iq2S, Iq3Xxs, Iq3S, Iq4Nl, Iq4Xs,
    Bf16, Mxfp4, Nvfp4, F8E4m3,
}

impl GgufType {
    pub fn from_u32(id: u32) -> Option<GgufType> {
        use GgufType::*;
        Some(match id {
            0 => F32, 1 => F16,
            2 => Q4_0, 3 => Q4_1, 6 => Q5_0, 7 => Q5_1, 8 => Q8_0, 9 => Q8_1,
            10 => Q2K, 11 => Q3K, 12 => Q4K, 13 => Q5K, 14 => Q6K, 15 => Q8K,
            19 => Iq1S, 29 => Iq1M, 16 => Iq2Xxs, 17 => Iq2Xs, 22 => Iq2S,
            18 => Iq3Xxs, 21 => Iq3S, 20 => Iq4Nl, 23 => Iq4Xs,
            30 => Bf16, 39 => Mxfp4, 40 => Nvfp4, 43 => F8E4m3,
            _ => return None,
        })
    }

    /// Elements per block (1 for scalar formats).
    pub fn block_elems(self) -> u64 {
        use GgufType::*;
        match self {
            F32 | F16 | Bf16 | F8E4m3 => 1,
            Q4_0 | Q4_1 | Q5_0 | Q5_1 | Q8_0 | Q8_1 | Iq4Nl | Mxfp4 => 32,
            Nvfp4 => 64,
            _ => 256,
        }
    }

    /// Bytes per block.
    pub fn block_bytes(self) -> u64 {
        use GgufType::*;
        match self {
            F32 => 4, F16 | Bf16 => 2, F8E4m3 => 1,
            Q4_0 => 18, Q4_1 => 20, Q5_0 => 22, Q5_1 => 24, Q8_0 => 34, Q8_1 => 36,
            Q2K => 84, Q3K => 110, Q4K => 144, Q5K => 176, Q6K => 210, Q8K => 292,
            Iq1S => 50, Iq1M => 56, Iq2Xxs => 66, Iq2Xs => 74, Iq2S => 82,
            Iq3Xxs => 98, Iq3S => 110, Iq4Nl => 18, Iq4Xs => 136,
            Mxfp4 => 17, Nvfp4 => 36,
        }
    }

    pub fn nbytes(self, dims: &[u64]) -> u64 {
        self.nbytes_checked(dims).unwrap_or(u64::MAX)
    }

    pub fn nbytes_checked(&self, dims: &[u64]) -> Result<u64> {
        element_count(dims)?
            .div_ceil(self.block_elems())
            .checked_mul(self.block_bytes())
            .ok_or_else(|| anyhow!("GGUF tensor byte size overflows"))
    }

    pub fn name(self) -> &'static str {
        use GgufType::*;
        match self {
            F32 => "F32", F16 => "F16", Bf16 => "BF16", Q4_0 => "Q4_0", Q4_1 => "Q4_1", Q5_0 => "Q5_0",
            Q5_1 => "Q5_1", Q8_0 => "Q8_0", Q8_1 => "Q8_1", Q2K => "Q2_K", Q3K => "Q3_K",
            Q4K => "Q4_K", Q5K => "Q5_K", Q6K => "Q6_K", Q8K => "Q8_K",
            Iq1S => "IQ1_S", Iq1M => "IQ1_M",
            Iq2Xxs => "IQ2_XXS", Iq2Xs => "IQ2_XS", Iq2S => "IQ2_S", Iq3Xxs => "IQ3_XXS",
            Iq3S => "IQ3_S", Iq4Nl => "IQ4_NL", Iq4Xs => "IQ4_XS",
            Mxfp4 => "MXFP4", Nvfp4 => "NVFP4", F8E4m3 => "F8_E4M3",
        }
    }
}
