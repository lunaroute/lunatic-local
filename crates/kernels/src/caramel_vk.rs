//! Vulkan compute kernel blob for the Caramel-2 engine (`crates/vk/shaders/caramel_vk.comp`,
//! `crates/model/src/caramel_vk/`). One SPIR-V module; `OP` and the workgroup size are
//! specialization constants (0 and 1). Fixed 4-buffer bindings (arena + 3 typeless views).

pub const CARAMEL_VK_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/caramel_vk.spv"));
/// Vocoder ops (16..20) live in their own module with no shared memory (occupancy).
pub const CARAMEL_VOC_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/caramel_voc.spv"));
/// Linear on Intel XMX (8x16x16 F16 cooperative matrices, SIMD16 subgroups).
pub const CARAMEL_XMX_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/caramel_xmx.spv"));
/// Linear on AMD RDNA 3/3.5 WMMA (16x16x16 F16 cooperative matrices, Wave32 subgroups).
pub const CARAMEL_WMMA_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/caramel_wmma.spv"));
