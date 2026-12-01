//! RAII cuBLAS handle bound to a CUDA `Stream` for BF16 Tensor Core GEMMs (`CUBLAS_COMPUTE_32F`).

use crate::runtime::{Context, DeviceBuffer, Stream};
use anyhow::{anyhow, Result};
use cudarc::cublas::sys as cb;

const WORKSPACE_BYTES: usize = 32 << 20; // 32 MiB cuBLASLt workspace

fn check_cb(st: cb::cublasStatus_t, what: &str) -> Result<()> {
    if st == cb::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
        Ok(())
    } else {
        Err(anyhow!("{what}: {st:?}"))
    }
}

pub struct Blas {
    handle: cb::cublasHandle_t,
    _ws: DeviceBuffer,
}

unsafe impl Send for Blas {}

impl Drop for Blas {
    fn drop(&mut self) {
        unsafe {
            let _ = cb::cublasDestroy_v2(self.handle);
        }
    }
}

impl Blas {
    pub fn new(ctx: &Context, stream: &Stream) -> Result<Self> {
        ctx.bind()?;
        let ws = DeviceBuffer::alloc(ctx, WORKSPACE_BYTES)?;
        let mut handle: cb::cublasHandle_t = std::ptr::null_mut();
        check_cb(unsafe { cb::cublasCreate_v2(&mut handle) }, "cublasCreate_v2")?;
        unsafe {
            check_cb(cb::cublasSetStream_v2(handle, stream.raw() as cb::cudaStream_t), "cublasSetStream_v2")?;
            check_cb(cb::cublasSetWorkspace_v2(handle, ws.ptr() as *mut _, WORKSPACE_BYTES), "cublasSetWorkspace_v2")?;
        }
        Ok(Self { handle, _ws: ws })
    }

    /// `C[rows, out_dim] = X[rows, in_dim] * W[out_dim, in_dim]^T` (BF16 -> BF16, FP32 accumulate).
    pub fn gemm_bf16_to_bf16(&self, x_ptr: u64, w_ptr: u64, c_ptr: u64, rows: usize, out_dim: usize, in_dim: usize) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let (alpha, beta) = (1.0_f32, 0.0_f32);
        use cb::cudaDataType::CUDA_R_16BF;
        check_cb(
            unsafe {
                cb::cublasGemmEx(
                    self.handle,
                    cb::cublasOperation_t::CUBLAS_OP_T,
                    cb::cublasOperation_t::CUBLAS_OP_N,
                    out_dim as i32,
                    rows as i32,
                    in_dim as i32,
                    &alpha as *const f32 as *const _,
                    w_ptr as *const _,
                    CUDA_R_16BF,
                    in_dim as i32,
                    x_ptr as *const _,
                    CUDA_R_16BF,
                    in_dim as i32,
                    &beta as *const f32 as *const _,
                    c_ptr as *mut _,
                    CUDA_R_16BF,
                    out_dim as i32,
                    cb::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                    cb::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
                )
            },
            "cublasGemmEx(bf16->bf16)",
        )
    }

    /// `C[rows, out_dim] = X[rows, in_dim] * W[out_dim, in_dim]^T` (BF16 -> F32).
    pub fn gemm_bf16_to_f32(&self, x_ptr: u64, w_ptr: u64, c_ptr: u64, rows: usize, out_dim: usize, in_dim: usize) -> Result<()> {
        self.gemm_bf16_to_f32_accum(x_ptr, w_ptr, c_ptr, rows, out_dim, in_dim, 0.0)
    }

    /// `C[rows, out_dim] = X * W^T + beta * C` (BF16 -> F32).
    pub fn gemm_bf16_to_f32_accum(
        &self,
        x_ptr: u64,
        w_ptr: u64,
        c_ptr: u64,
        rows: usize,
        out_dim: usize,
        in_dim: usize,
        beta: f32,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let alpha = 1.0_f32;
        use cb::cudaDataType::{CUDA_R_16BF, CUDA_R_32F};
        check_cb(
            unsafe {
                cb::cublasGemmEx(
                    self.handle,
                    cb::cublasOperation_t::CUBLAS_OP_T,
                    cb::cublasOperation_t::CUBLAS_OP_N,
                    out_dim as i32,
                    rows as i32,
                    in_dim as i32,
                    &alpha as *const f32 as *const _,
                    w_ptr as *const _,
                    CUDA_R_16BF,
                    in_dim as i32,
                    x_ptr as *const _,
                    CUDA_R_16BF,
                    in_dim as i32,
                    &beta as *const f32 as *const _,
                    c_ptr as *mut _,
                    CUDA_R_32F,
                    out_dim as i32,
                    cb::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                    cb::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
                )
            },
            "cublasGemmEx(bf16->f32)",
        )
    }
}
