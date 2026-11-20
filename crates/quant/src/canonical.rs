//! Canonical block formats. These are *faithful relayouts* of the ggml formats:
//! same values, split into a codes stream and a params stream. Nothing here
//! re-quantizes.

use gguf::GgufType;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Canonical {
    /// 4-bit codes + signed 16-entry table, 6-bit sub-scales, fp16 super-scale.
    L4T,
    Q4K, Q5K, Q6K,
    Q3S, Q3X, Q2S, Q2K3K,
    Q8, F16, F32,
}

impl Canonical {
    pub fn from_ggml(t: GgufType) -> Option<Canonical> {
        use Canonical::*;
        use GgufType as G;
        Some(match t {
            G::Iq4Xs | G::Iq4Nl => L4T,
            G::Q4K => Q4K,
            G::Q5K => Q5K,
            G::Q6K => Q6K,
            G::Iq3S => Q3S,
            G::Iq3Xxs => Q3X,
            G::Iq2S | G::Iq2Xs => Q2S,
            G::Q2K | G::Q3K => Q2K3K,
            G::Q8_0 => Q8,
            G::F16 => F16,
            G::F32 => F32,
            // Q4_0/Q4_1/Q5_0/Q5_1/Q8_1/Q8_K/IQ1_S are legal ggml types this
            // build does not decode; refusing beats guessing.
            _ => return None,
        })
    }

    pub fn block_elems(self) -> u64 {
        match self {
            Canonical::F32 | Canonical::F16 => 1,
            Canonical::L4T => 256,
            _ => 256,
        }
    }

    pub fn block_bytes(self) -> u64 {
        use Canonical::*;
        match self {
            F32 => 4, F16 => 2,
            L4T => 136,
            Q4K => 144, Q5K => 176, Q6K => 210,
            Q3S => 110, Q3X => 98, Q2S => 82,
            Q2K3K => 84,
            Q8 => 34,
        }
    }

    /// True when several tensors of this format may be concatenated into one
    /// dispatch (q|k|v, gate|up).
    pub fn is_fusible(self) -> bool {
        !matches!(self, Canonical::F32 | Canonical::F16)
    }
}

/// Bytes per ggml type across a whole model, largest first.
pub fn type_histogram(tensors: &[gguf::TensorInfo]) -> std::collections::BTreeMap<GgufType, u64> {
    let mut hist = std::collections::BTreeMap::new();
    for t in tensors {
        if let Some(ty) = t.ty {
            *hist.entry(ty).or_insert(0u64) += t.nbytes;
        }
    }
    hist
}
