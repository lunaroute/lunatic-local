//! Canonical block formats: one per ggml block layout, as a *faithful relayout*.
//! Same values, split into a codes stream and a params stream. Nothing here
//! re-quantizes: merging two ggml types into one layout would change values.

use gguf::GgufType;

pub const STREAM_CODES: u8 = 0;
pub const STREAM_PARAMS: u8 = 1;

/// How one block of a canonical format splits between the two streams.
/// Pure byte moves: values never change, only their address.
pub fn segments(c: Canonical) -> &'static [(u8, u16, u16)] {
    use Canonical::*;
    match c {
        F32 => &[(STREAM_CODES, 0, 4)],
        F16 => &[(STREAM_CODES, 0, 2)],
        Q8 => &[(STREAM_PARAMS, 0, 2), (STREAM_CODES, 2, 32)],
        Q2K => &[(STREAM_PARAMS, 0, 16), (STREAM_CODES, 16, 64), (STREAM_PARAMS, 80, 4)],
        Q3K => &[(STREAM_CODES, 0, 96), (STREAM_PARAMS, 96, 14)],
        Q4K => &[(STREAM_PARAMS, 0, 16), (STREAM_CODES, 16, 128)],
        Q5K => &[(STREAM_PARAMS, 0, 16), (STREAM_CODES, 16, 160)],
        Q6K => &[(STREAM_CODES, 0, 192), (STREAM_PARAMS, 192, 18)],
        Iq2Xxs => &[(STREAM_PARAMS, 0, 2), (STREAM_CODES, 2, 64)],
        Iq2Xs => &[(STREAM_PARAMS, 0, 2), (STREAM_CODES, 2, 64), (STREAM_PARAMS, 66, 8)],
        Iq2S => &[(STREAM_PARAMS, 0, 2), (STREAM_CODES, 2, 64), (STREAM_PARAMS, 66, 16)],
        Iq3Xxs => &[(STREAM_PARAMS, 0, 2), (STREAM_CODES, 2, 96)],
        Iq3S => &[(STREAM_PARAMS, 0, 2), (STREAM_CODES, 2, 64), (STREAM_PARAMS, 66, 44)],
        Iq4Nl => &[(STREAM_PARAMS, 0, 2), (STREAM_CODES, 2, 16)],
        Iq4Xs => &[(STREAM_PARAMS, 0, 8), (STREAM_CODES, 8, 128)],
        Bf16 => &[(STREAM_CODES, 0, 2)],
        Q5_0 => &[(STREAM_PARAMS, 0, 6), (STREAM_CODES, 6, 16)],
        Nvfp4 => &[(STREAM_PARAMS, 0, 4), (STREAM_CODES, 4, 32)],
        Q4_0 => &[(STREAM_PARAMS, 0, 2), (STREAM_CODES, 2, 16)],
        Q4_1 => &[(STREAM_PARAMS, 0, 4), (STREAM_CODES, 4, 16)],
        Q5_1 => &[(STREAM_PARAMS, 0, 8), (STREAM_CODES, 8, 16)],
        Iq1S => &[(STREAM_PARAMS, 0, 2), (STREAM_CODES, 2, 32), (STREAM_PARAMS, 34, 16)],
        Iq1M => &[(STREAM_CODES, 0, 32), (STREAM_PARAMS, 32, 24)],
        Mxfp4 => &[(STREAM_PARAMS, 0, 1), (STREAM_CODES, 1, 16)],
    }
}



#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Canonical {
    F32, F16, Q8,
    Q2K, Q3K, Q4K, Q5K, Q6K,
    Iq2Xxs, Iq2Xs, Iq2S, Iq3Xxs, Iq3S,
    Iq4Nl, Iq4Xs,
    Bf16, Q5_0, Nvfp4,
    Q4_0, Q4_1, Q5_1, Iq1S, Iq1M, Mxfp4,
}

/// Which decoder/kernel shape a format needs. Kernels are written per family,
/// not per ggml type, so a new model that uses a variant costs no new kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    Scalar,
    Q8,
    KQuant,
    IqGrid,
    Table4,
}

impl Canonical {
    pub fn from_ggml(t: GgufType) -> Option<Canonical> {
        use Canonical::*;
        use GgufType as G;
        Some(match t {
            G::F32 => F32,
            G::F16 => F16,
            G::Q8_0 => Q8,
            G::Q4_0 => Q4_0, G::Q4_1 => Q4_1, G::Q5_0 => Q5_0, G::Q5_1 => Q5_1,
            G::Q2K => Q2K, G::Q3K => Q3K, G::Q4K => Q4K, G::Q5K => Q5K, G::Q6K => Q6K,
            G::Iq1S => Iq1S, G::Iq1M => Iq1M,
            G::Iq2Xxs => Iq2Xxs, G::Iq2Xs => Iq2Xs, G::Iq2S => Iq2S,
            G::Iq3Xxs => Iq3Xxs, G::Iq3S => Iq3S,
            G::Iq4Nl => Iq4Nl, G::Iq4Xs => Iq4Xs,
            G::Bf16 => Bf16, G::Mxfp4 => Mxfp4, G::Nvfp4 => Nvfp4,
            // Q8_1/Q8_K are legal ggml types this build does not decode.
            _ => return None,
        })
    }

    pub fn family(self) -> Family {
        use Canonical::*;
        match self {
            F32 | F16 | Bf16 => Family::Scalar,
            Q8 | Q4_0 | Q4_1 | Q5_0 | Q5_1 => Family::Q8,
            Q2K | Q3K | Q4K | Q5K | Q6K => Family::KQuant,
            Iq1S | Iq1M | Iq2Xxs | Iq2Xs | Iq2S | Iq3Xxs | Iq3S => Family::IqGrid,
            Iq4Nl | Iq4Xs | Mxfp4 | Nvfp4 => Family::Table4,
        }
    }

    /// Elements per block, and the ggml type whose layout this mirrors.
    pub fn ggml(self) -> GgufType {
        use Canonical::*;
        use GgufType as G;
        match self {
            F32 => G::F32, F16 => G::F16, Bf16 => G::Bf16, Q8 => G::Q8_0,
            Q4_0 => G::Q4_0, Q4_1 => G::Q4_1, Q5_0 => G::Q5_0, Q5_1 => G::Q5_1,
            Q2K => G::Q2K, Q3K => G::Q3K, Q4K => G::Q4K, Q5K => G::Q5K, Q6K => G::Q6K,
            Iq1S => G::Iq1S, Iq1M => G::Iq1M,
            Iq2Xxs => G::Iq2Xxs, Iq2Xs => G::Iq2Xs, Iq2S => G::Iq2S,
            Iq3Xxs => G::Iq3Xxs, Iq3S => G::Iq3S,
            Iq4Nl => G::Iq4Nl, Iq4Xs => G::Iq4Xs, Mxfp4 => G::Mxfp4, Nvfp4 => G::Nvfp4,
        }
    }

    pub fn block_elems(self) -> u64 { self.ggml().block_elems() }
    pub fn block_bytes(self) -> u64 { self.ggml().block_bytes() }

    pub fn name(self) -> &'static str { self.ggml().name() }
}

/// Bytes per ggml type across a whole model.
pub fn type_histogram(tensors: &[gguf::TensorInfo]) -> std::collections::BTreeMap<GgufType, u64> {
    let mut hist = std::collections::BTreeMap::new();
    for t in tensors {
        if let Some(ty) = t.ty {
            *hist.entry(ty).or_insert(0u64) += t.nbytes;
        }
    }
    hist
}
