//! Placeholder MTP module completed in Task 4.

use crate::config::Inkling2Config;
use crate::cublas::Blas;
use crate::runner::SingleSlot;
use crate::runtime::{Context, DeviceBuffer, Kernels, Stream};
use anyhow::Result;
use std::path::Path;

pub struct MtpCuda;

impl MtpCuda {
    #[allow(clippy::too_many_arguments)]
    pub fn load_optional(
        _ckpt_dir: &Path,
        _ctx: &Context,
        _stream: &Stream,
        _blas: &Blas,
        _kernels: &Kernels,
        _cfg: &Inkling2Config,
        _unembed_bf16: &DeviceBuffer,
        _max_rows: usize,
        _fp8_mtp: bool,
    ) -> Result<Option<Self>> {
        Ok(None)
    }

    pub(crate) fn commit_taps(
        &self,
        _slot: &mut SingleSlot,
        _taps: &[DeviceBuffer],
        _n_rows: usize,
        _stream: &Stream,
        _blas: &Blas,
        _kernels: &Kernels,
    ) -> Result<()> {
        Ok(())
    }
}
