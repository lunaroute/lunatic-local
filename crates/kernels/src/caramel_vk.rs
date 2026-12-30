//! Vulkan compute kernel blob for the Caramel-2 engine (`crates/vk/shaders/caramel_vk.comp`,
//! `crates/model/src/caramel_vk/`). One SPIR-V module; `OP` and the workgroup size are
//! specialization constants (0 and 1). Fixed 4-buffer bindings (arena + 3 typeless views).

pub const CARAMEL_VK_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/caramel_vk.spv"));
