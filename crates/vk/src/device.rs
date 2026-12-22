use anyhow::{anyhow, Result};
use ash::vk;
use crate::pipe::Buf;
use std::collections::HashMap;
use std::ffi::{c_char, CStr};
use std::sync::Mutex;

pub(crate) type PipeKey = (u64, usize, u32, u32, Option<u32>, Vec<(u32, u32)>);

#[derive(Debug, Clone, Copy, Default)]
pub struct CoopMatCaps {
    pub supported: bool,
    pub f16_m: u32,
    pub f16_n: u32,
    pub f16_k: u32,
    pub i8_m: u32,
    pub i8_n: u32,
    pub i8_k: u32,
}

pub struct Gpu {
    pub entry: ash::Entry,
    pub instance: ash::Instance,
    pub device: ash::Device,
    pub physical: vk::PhysicalDevice,
    pub queue: vk::Queue,
    pub queue_family: u32,
    pub cmd_pool: vk::CommandPool,
    pub props: vk::PhysicalDeviceProperties,
    pub mem_props: vk::PhysicalDeviceMemoryProperties,
    pub subgroup: (u32, u32, u32),
    pub has_ssc: bool,
    pub required_subgroup_size: Option<u32>,
    pub compute_full_subgroups: bool,
    /// True when VK_KHR_cooperative_matrix supports 16x16x16 F16xF16+F32->F32 at Subgroup scope.
    pub coop_mat_f16: bool,
    /// True on AMD RDNA 3 / 3.5 GPUs when VK_KHR_cooperative_matrix supports 16x16x16 S8xS8+S32->S32 (Wave32).
    pub coop_mat_i8_rdna3: bool,
    /// True when VK_EXT_shader_atomic_float supports shaderBufferFloat32AtomicAdd.
    pub atomic_f32_add: bool,
    pub max_mem_alloc_size: u64,
    memory_budget: bool,
    pub coopmat: CoopMatCaps,
    pub coopmat_modes: Vec<String>,
    /// total bytes requested through alloc() — the footprint we own
    pub allocated: std::sync::atomic::AtomicU64,
    /// shared compiled compute pipelines (1 per unique shader+spec instead of 1 per tensor!)
    pub(crate) pipe_cache: Mutex<HashMap<PipeKey, (vk::DescriptorSetLayout, vk::PipelineLayout, vk::Pipeline)>>,
}

unsafe impl Send for Gpu {}

fn cstr(buf: &[c_char]) -> String {
    unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

impl Gpu {
    pub fn new() -> Result<Self> {
        unsafe {
            let entry = ash::Entry::load()?;
            let app_info = vk::ApplicationInfo::default()
                .application_name(c"lunatic-local")
                .api_version(vk::make_api_version(0, 1, 3, 0));
            let instance = entry.create_instance(
                &vk::InstanceCreateInfo::default().application_info(&app_info),
                None,
            )?;

            let physicals = instance.enumerate_physical_devices()?;
            if physicals.is_empty() {
                return Err(anyhow!("no Vulkan devices"));
            }
            // pick first (only) device
            let physical = physicals[0];

            let props = instance.get_physical_device_properties(physical);
            let mem_props = instance.get_physical_device_memory_properties(physical);

            let mut sub = vk::PhysicalDeviceSubgroupProperties::default();
            {
                let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut sub);
                instance.get_physical_device_properties2(physical, &mut p2);
            }
            let mut ssc = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
            {
                let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut ssc);
                instance.get_physical_device_properties2(physical, &mut p2);
            }
            let mut m3 = vk::PhysicalDeviceMaintenance3Properties::default();
            {
                let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut m3);
                instance.get_physical_device_properties2(physical, &mut p2);
            }
            let subgroup = (sub.subgroup_size, ssc.min_subgroup_size, ssc.max_subgroup_size);

            let exts = instance.enumerate_device_extension_properties(physical)?;
            let has_ext = |target: &CStr| {
                exts.iter().any(|e| {
                    CStr::from_ptr(e.extension_name.as_ptr()) == target
                })
            };
            let has_coop_ext = has_ext(ash::khr::cooperative_matrix::NAME);
            let has_atomic_f32_ext = has_ext(ash::ext::shader_atomic_float::NAME);

            let mut v11_avail = vk::PhysicalDeviceVulkan11Features::default();
            let mut v12_avail = vk::PhysicalDeviceVulkan12Features::default();
            let mut v13_avail = vk::PhysicalDeviceVulkan13Features::default();
            let mut cm_avail = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
            let mut af_avail = vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT::default();
            if props.api_version >= vk::API_VERSION_1_3 {
                let mut f2 = vk::PhysicalDeviceFeatures2::default()
                    .push_next(&mut v11_avail)
                    .push_next(&mut v12_avail)
                    .push_next(&mut v13_avail);
                if has_coop_ext {
                    f2 = f2.push_next(&mut cm_avail);
                }
                if has_atomic_f32_ext {
                    f2 = f2.push_next(&mut af_avail);
                }
                instance.get_physical_device_features2(physical, &mut f2);
            }
            let atomic_f32_add = has_atomic_f32_ext
                && af_avail.shader_buffer_float32_atomic_add == vk::TRUE
                && std::env::var("LUNATIC_ATOMIC_F32").ok().as_deref() != Some("0");
            let has_ssc = v13_avail.subgroup_size_control == vk::TRUE
                && ssc.required_subgroup_size_stages.contains(vk::ShaderStageFlags::COMPUTE);
            let has_full_sg = has_ssc && v13_avail.compute_full_subgroups == vk::TRUE;
            let has_f16 = v12_avail.shader_float16 == vk::TRUE
                && v11_avail.storage_buffer16_bit_access == vk::TRUE
                && v12_avail.vulkan_memory_model == vk::TRUE
                && v12_avail.vulkan_memory_model_device_scope == vk::TRUE;
            let has_i8 = v12_avail.shader_int8 == vk::TRUE
                && v12_avail.storage_buffer8_bit_access == vk::TRUE
                && v12_avail.vulkan_memory_model == vk::TRUE
                && v12_avail.vulkan_memory_model_device_scope == vk::TRUE;
            let enable_coop = has_coop_ext
                && (has_f16 || has_i8)
                && cm_avail.cooperative_matrix == vk::TRUE
                && std::env::var("LUNATIC_WMMA").ok().as_deref() != Some("0");

            let (coop_mat_f16, coop_mat_i8_rdna3) = if enable_coop {
                let cm_inst = ash::khr::cooperative_matrix::Instance::new(&entry, &instance);
                let cprops = cm_inst
                    .get_physical_device_cooperative_matrix_properties(physical)
                    .unwrap_or_default();
                let f16_ok = has_f16
                    && cprops.iter().any(|p| {
                        p.m_size == 16
                            && p.n_size == 16
                            && p.k_size == 16
                            && p.a_type == vk::ComponentTypeKHR::FLOAT16
                            && p.b_type == vk::ComponentTypeKHR::FLOAT16
                            && p.c_type == vk::ComponentTypeKHR::FLOAT32
                            && p.result_type == vk::ComponentTypeKHR::FLOAT32
                            && p.scope == vk::ScopeKHR::SUBGROUP
                    });
                let dev_name = cstr(&props.device_name);
                let is_rdna4 = dev_name.contains("GFX12")
                    || dev_name.contains("gfx12")
                    || dev_name.contains("9070")
                    || dev_name.contains("9060");
                let i8_ok = has_i8
                    && props.vendor_id == 0x1002
                    && !is_rdna4
                    && has_ssc
                    && ssc.min_subgroup_size <= 32
                    && cprops.iter().any(|p| {
                        p.m_size == 16
                            && p.n_size == 16
                            && p.k_size == 16
                            && p.a_type == vk::ComponentTypeKHR::SINT8
                            && p.b_type == vk::ComponentTypeKHR::SINT8
                            && p.c_type == vk::ComponentTypeKHR::SINT32
                            && p.result_type == vk::ComponentTypeKHR::SINT32
                            && p.scope == vk::ScopeKHR::SUBGROUP
                    });
                (f16_ok, i8_ok)
            } else {
                (false, false)
            };

            // Use driver native subgroup size by default on GPUs with min_subgroup_size >= 32
            // (Wave64 on AMD RDNA 3/3.5 gives +8-15% higher throughput than forced Wave32, and all
            // shaders use Wave64-safe 32-lane butterfly reductions). On GPUs that can drop below 32
            // (e.g. Intel Xe2/Xe3 SIMD16+SIMD32), require SIMD32 by default so heavy shaders (M=8 GEMVs)
            // never silently compile as SIMD16 and corrupt `subgroupShuffleXor(..., 16u)`.
            // LUNATIC_VK_SUBGROUP_SIZE={16,32,64} overrides for A/B tuning.
            let wanted_sg: Option<u32> = match std::env::var("LUNATIC_VK_SUBGROUP_SIZE").ok().as_deref() {
                Some("0") | Some("auto") | None => {
                    if has_ssc && ssc.min_subgroup_size < 32 && ssc.max_subgroup_size >= 32 {
                        Some(32)
                    } else {
                        None
                    }
                }
                Some(v) => v.parse::<u32>().ok(),
            };
            let required_subgroup_size = wanted_sg.filter(|&sz| {
                has_ssc && sz >= ssc.min_subgroup_size && sz <= ssc.max_subgroup_size && sz.is_power_of_two()
            });

            let families = instance.get_physical_device_queue_family_properties(physical);
            let prefer_ace = std::env::var("LUNATIC_VK_GFX_QUEUE").ok().as_deref() != Some("1");
            let ace_family = if prefer_ace {
                families.iter().enumerate().position(|(_, f)| {
                    f.queue_flags.contains(vk::QueueFlags::COMPUTE)
                        && !f.queue_flags.contains(vk::QueueFlags::GRAPHICS)
                })
            } else {
                None
            };
            let queue_family = ace_family
                .or_else(|| {
                    families
                        .iter()
                        .enumerate()
                        .position(|(_, f)| f.queue_flags.contains(vk::QueueFlags::COMPUTE))
                })
                .ok_or_else(|| anyhow!("no compute queue"))? as u32;

            // Remove duplicate probe block (already probed above) — just populate `coopmat` / `coopmat_modes`
            let mut coopmat = CoopMatCaps::default();
            let mut coopmat_modes = Vec::new();
            if has_coop_ext && cm_avail.cooperative_matrix == vk::TRUE {
                let cm_inst = ash::khr::cooperative_matrix::Instance::new(&entry, &instance);
                if let Ok(modes) = cm_inst.get_physical_device_cooperative_matrix_properties(physical) {
                    for p in &modes {
                        if p.scope == vk::ScopeKHR::SUBGROUP {
                            let ctn = |t: vk::ComponentTypeKHR| -> String {
                                match t {
                                    vk::ComponentTypeKHR::FLOAT16 => "f16".into(),
                                    vk::ComponentTypeKHR::FLOAT32 => "f32".into(),
                                    vk::ComponentTypeKHR::SINT8 => "i8".into(),
                                    vk::ComponentTypeKHR::UINT8 => "u8".into(),
                                    vk::ComponentTypeKHR::SINT32 => "i32".into(),
                                    vk::ComponentTypeKHR::UINT32 => "u32".into(),
                                    o => format!("t{}", o.as_raw()),
                                }
                            };
                            coopmat_modes.push(format!(
                                "{}x{}x{} {}x{}+{}->{}",
                                p.m_size, p.n_size, p.k_size, ctn(p.a_type), ctn(p.b_type), ctn(p.c_type), ctn(p.result_type)
                            ));
                            if is_f16_matrix(p) && coopmat.f16_m == 0 {
                                coopmat.supported = true;
                                coopmat.f16_m = p.m_size;
                                coopmat.f16_n = p.n_size;
                                coopmat.f16_k = p.k_size;
                            }
                            if p.a_type == vk::ComponentTypeKHR::SINT8
                                && p.b_type == vk::ComponentTypeKHR::SINT8
                                && p.c_type == vk::ComponentTypeKHR::SINT32
                                && p.result_type == vk::ComponentTypeKHR::SINT32
                                && coopmat.i8_m == 0
                            {
                                coopmat.supported = true;
                                coopmat.i8_m = p.m_size;
                                coopmat.i8_n = p.n_size;
                                coopmat.i8_k = p.k_size;
                            }
                        }
                    }
                }
            }

            let priorities = [1.0f32];
            let queue_info = vk::DeviceQueueCreateInfo::default()
                .queue_family_index(queue_family)
                .queue_priorities(&priorities);
            let want_coop_ext = coop_mat_f16 || coop_mat_i8_rdna3 || coopmat.supported;
            let mut enabled_exts: Vec<*const c_char> = Vec::new();
            let memory_budget = has_ext(ash::ext::memory_budget::NAME);
            if memory_budget {
                enabled_exts.push(ash::ext::memory_budget::NAME.as_ptr());
            }
            if want_coop_ext {
                enabled_exts.push(ash::khr::cooperative_matrix::NAME.as_ptr());
            }
            if atomic_f32_add {
                enabled_exts.push(ash::ext::shader_atomic_float::NAME.as_ptr());
            }
            let mut v11_enable = vk::PhysicalDeviceVulkan11Features::default()
                .storage_buffer16_bit_access(v11_avail.storage_buffer16_bit_access == vk::TRUE);
            let mut v12_enable = vk::PhysicalDeviceVulkan12Features::default()
                .shader_float16(v12_avail.shader_float16 == vk::TRUE)
                .shader_int8(v12_avail.shader_int8 == vk::TRUE)
                .storage_buffer8_bit_access(v12_avail.storage_buffer8_bit_access == vk::TRUE)
                .vulkan_memory_model(v12_avail.vulkan_memory_model == vk::TRUE)
                .vulkan_memory_model_device_scope(v12_avail.vulkan_memory_model_device_scope == vk::TRUE);
            let mut v13_enable = vk::PhysicalDeviceVulkan13Features::default()
                .subgroup_size_control(has_ssc)
                .compute_full_subgroups(has_full_sg)
                .shader_integer_dot_product(v13_avail.shader_integer_dot_product == vk::TRUE);
            let mut cm_enable = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default()
                .cooperative_matrix(true);
            let mut af_enable = vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT::default()
                .shader_buffer_float32_atomic_add(true);
            let mut dev_info = vk::DeviceCreateInfo::default()
                .queue_create_infos(std::slice::from_ref(&queue_info))
                .enabled_extension_names(&enabled_exts);
            if props.api_version >= vk::API_VERSION_1_3 {
                dev_info = dev_info
                    .push_next(&mut v11_enable)
                    .push_next(&mut v12_enable)
                    .push_next(&mut v13_enable);
                if want_coop_ext {
                    dev_info = dev_info.push_next(&mut cm_enable);
                }
                if atomic_f32_add {
                    dev_info = dev_info.push_next(&mut af_enable);
                }
            }
            let device = instance.create_device(physical, &dev_info, None)?;
            let queue = device.get_device_queue(queue_family, 0);

            let cmd_pool = device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(queue_family)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )?;

            Ok(Gpu {
                entry,
                instance,
                device,
                physical,
                queue,
                queue_family,
                cmd_pool,
                props,
                mem_props,
                subgroup,
                has_ssc,
                required_subgroup_size,
                compute_full_subgroups: has_full_sg,
                coop_mat_f16,
                coop_mat_i8_rdna3,
                atomic_f32_add,
                max_mem_alloc_size: m3.max_memory_allocation_size,
                memory_budget,
                coopmat,
                coopmat_modes,
                allocated: std::sync::atomic::AtomicU64::new(0),
                pipe_cache: Mutex::new(HashMap::new()),
            })
        }
    }

    pub fn supports_asr(&self) -> bool {
        let caps = &self.coopmat;
        asr_supported(self.props.vendor_id, self.has_ssc, self.subgroup.1, self.subgroup.2,
            (caps.f16_m, caps.f16_n, caps.f16_k))
    }

    pub fn remaining_local_budget(&self) -> Option<u64> {
        if !self.memory_budget { return None; }
        let heap = (0..self.mem_props.memory_heap_count as usize)
            .filter(|&i| self.mem_props.memory_heaps[i].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .max_by_key(|&i| self.mem_props.memory_heaps[i].size)?;
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut props = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
        unsafe { self.instance.get_physical_device_memory_properties2(self.physical, &mut props); }
        Some(budget.heap_budget[heap].saturating_sub(budget.heap_usage[heap]))
    }

    pub fn is_integrated(&self) -> bool {
        self.props.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU
    }

    pub fn info(&self) -> String {
        let mut s = String::new();
        s += &format!("device: {}\n", cstr(&self.props.device_name));
        s += &format!("api: {}.{}.{}\n",
            vk::api_version_major(self.props.api_version),
            vk::api_version_minor(self.props.api_version),
            vk::api_version_patch(self.props.api_version));
        s += &format!("subgroup: size={} min={} max={} required={:?} full={} coop_mat_f16={} coop_mat_i8_rdna3={}\n",
            self.subgroup.0, self.subgroup.1, self.subgroup.2,
            self.required_subgroup_size, self.compute_full_subgroups, self.coop_mat_f16, self.coop_mat_i8_rdna3);
        s += &format!("compute units / mp: {}\n", self.props.limits.max_compute_work_group_count[0]);
        s += &format!("max workgroup: {:?} invocations={}\n",
            self.props.limits.max_compute_work_group_size, self.props.limits.max_compute_work_group_invocations);
        s += &format!("max storage range: {} MiB, max mem alloc: {:.2} GiB, shared: {} KiB\n",
            self.props.limits.max_storage_buffer_range / (1 << 20),
            self.max_mem_alloc_size as f64 / (1u64 << 30) as f64,
            self.props.limits.max_compute_shared_memory_size / 1024);
        s += &format!("coopmat: {:?}\n", self.coopmat);
        for m in &self.coopmat_modes {
            s += &format!("  cm: {m}\n");
        }
        for (i, h) in self.mem_props.memory_heaps.iter().enumerate() {
            if h.size > 0 {
                s += &format!("heap[{}]: {:.2} GiB flags=0x{:x}\n", i, h.size as f64 / (1u64 << 30) as f64, h.flags.as_raw());
            }
        }
        for (i, t) in self.mem_props.memory_types.iter().enumerate() {
            if t.heap_index as usize >= self.mem_props.memory_heap_count as usize { continue; }
            if self.mem_props.memory_heaps[t.heap_index as usize].size == 0 { continue; }
            s += &format!("  type[{}] heap={} flags=0x{:x}\n", i, t.heap_index, t.property_flags.as_raw());
        }
        s
    }

    /// Largest DEVICE_LOCAL memory heap in bytes (used for dynamic memory budgeting).
    pub fn device_local_heap_bytes(&self) -> u64 {
        (0..self.mem_props.memory_heap_count as usize)
            .map(|i| self.mem_props.memory_heaps[i])
            .filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .map(|h| h.size)
            .max()
            .unwrap_or(0)
    }

    /// Total GPU-addressable memory across all Vulkan heaps in bytes.
    /// Non-Metal backends do not have Apple M5+ Metal 4 `matmul2d` Neural Accelerators.
    pub fn has_nax(&self) -> bool {
        false
    }

    /// Metal-only: Apple GPU family (7=M1, 8=M2, 9=M3/M4, 10=M5, 11=M6+). 0 on non-Metal backends.
    pub fn apple_family(&self) -> u32 {
        0
    }

    /// Non-Metal backends have no MTLResidencySet eviction path.
    pub fn ensure_imports_resident(&self, _owner: &str) -> Result<()> {
        Ok(())
    }

    pub fn total_heap_bytes(&self) -> u64 {
        (0..self.mem_props.memory_heap_count as usize)
            .map(|i| self.mem_props.memory_heaps[i].size)
            .sum()
    }

    pub fn find_memory_type(&self, type_bits: u32, want: vk::MemoryPropertyFlags, avoid: vk::MemoryPropertyFlags) -> Result<u32> {
        for i in 0..self.mem_props.memory_type_count {
            let supported = type_bits & (1 << i) != 0;
            let flags = self.mem_props.memory_types[i as usize].property_flags;
            if supported && flags.contains(want) && !flags.intersects(avoid) {
                return Ok(i);
            }
        }
        // relax the "avoid" constraint
        for i in 0..self.mem_props.memory_type_count {
            let supported = type_bits & (1 << i) != 0;
            if supported && self.mem_props.memory_types[i as usize].property_flags.contains(want) {
                return Ok(i);
            }
        }
        Err(anyhow!("no memory type for flags 0x{:x}", want.as_raw()))
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe {
            self.device.device_wait_idle().ok();
            if let Ok(mut cache) = self.pipe_cache.lock() {
                for (_, (ds_layout, layout, pipeline)) in cache.drain() {
                    self.device.destroy_pipeline(pipeline, None);
                    self.device.destroy_pipeline_layout(layout, None);
                    self.device.destroy_descriptor_set_layout(ds_layout, None);
                }
            }
            self.device.destroy_command_pool(self.cmd_pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

// ---- host-memory import (VK_EXT_external_memory_host) -----------------------
// Lets the kernels read the mmap'd sidecar in place instead of copying 14 GB
// into a separate allocation at every start.

impl Gpu {
    /// Minimum alignment an imported host pointer must satisfy on this driver.
    pub fn min_import_align(&self) -> u64 {
        unsafe {
            let name = c"VK_EXT_external_memory_host";
            let mut props = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut props);
            self.instance.get_physical_device_properties2(self.physical, &mut p2);
            let _ = name;
            let _ = vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT;
            props.min_imported_host_pointer_alignment.max(1)
        }
    }

    /// Try to make `len` bytes at `ptr` readable by the GPU without copying.
    /// Returns `Err` when the driver refuses; callers then upload instead.
    pub fn import(&self, ptr: *const u8, len: u64) -> Result<Buf> {
        unsafe {
            let info = vk::BufferCreateInfo::default()
                .size(len)
                .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            let buffer = self.device.create_buffer(&info, None)?;
            let req = self.device.get_buffer_memory_requirements(buffer);
            let idx = self.find_memory_type(
                req.memory_type_bits,
                vk::MemoryPropertyFlags::empty(),
                vk::MemoryPropertyFlags::empty(),
            )?;
            let mut import = vk::ImportMemoryHostPointerInfoEXT::default()
                .handle_type(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT)
                .host_pointer(ptr as *mut _);
            let alloc = vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(idx)
                .push_next(&mut import);
            let mem = self
                .device
                .allocate_memory(&alloc, None)
                .map_err(|e| anyhow!("host import rejected: {e:?}"))?;
            self.device.bind_buffer_memory(buffer, mem, 0)?;
            Ok(Buf {
                buffer,
                mem,
                byte_offset: 0,
                size: len,
                ptr: ptr as *mut u8,
                host_visible: true,
                owns_memory: true,
                device: self.device.clone(),
            })
        }
    }

    pub fn import_from_mmap(&self, _mmap_bytes: &[u8], _sub_off: u64, _sub_len: u64) -> Result<Buf> {
        Err(anyhow!("subview mmap import only supported on Metal UMA"))
    }

    pub fn note_buf_hotness(&self, _touches: &[(&Buf, u32)], _decay_shift: u32) {}

    pub fn open_expert_io(&self, path: &std::path::Path) -> Result<GpuExpertIo> {
        use std::os::unix::io::AsRawFd;
        let file = std::fs::File::open(path)
            .map_err(|e| anyhow!("cannot open MoE bundle file {}: {e}", path.display()))?;
        #[cfg(target_os = "linux")]
        unsafe {
            let _ = libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_RANDOM);
        }
        Ok(GpuExpertIo { file })
    }
}

pub struct GpuExpertIo {
    file: std::fs::File,
}

impl GpuExpertIo {
    pub fn submit_reads(
        &self,
        dst: &Buf,
        ops: &[crate::LbaIoOp],
        _high_priority: bool,
    ) -> Result<crate::GpuIoTicket> {
        use std::os::unix::fs::FileExt;
        if ops.is_empty() {
            return Ok(crate::GpuIoTicket(0));
        }
        if !dst.host_visible || dst.ptr.is_null() {
            return Err(anyhow!("Vulkan GpuExpertIo requires host-visible UMA or Tier-2 staging buffer"));
        }
        for op in ops {
            if op.byte_len == 0 {
                continue;
            }
            if op.dst_off.saturating_add(op.byte_len as u64) > dst.size {
                return Err(anyhow!("Vulkan GpuExpertIo pread out of destination buffer bounds"));
            }
            let dst_slice = unsafe {
                std::slice::from_raw_parts_mut(dst.ptr.add(op.dst_off as usize), op.byte_len)
            };
            self.file.read_exact_at(dst_slice, op.file_off)?;
        }
        Ok(crate::GpuIoTicket(0))
    }

    pub fn is_ready(&self, _ticket: crate::GpuIoTicket) -> bool {
        true
    }

    pub fn wait(&self, _ticket: crate::GpuIoTicket) -> Result<()> {
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VkDeviceKind {
    Discrete,
    Integrated,
    Virtual,
    Cpu,
    Other,
}

fn is_f16_matrix(p: &vk::CooperativeMatrixPropertiesKHR<'_>) -> bool {
    p.scope == vk::ScopeKHR::SUBGROUP
        && p.a_type == vk::ComponentTypeKHR::FLOAT16 && p.b_type == vk::ComponentTypeKHR::FLOAT16
        && p.c_type == vk::ComponentTypeKHR::FLOAT32 && p.result_type == vk::ComponentTypeKHR::FLOAT32
}

// Reductions need SIMD32. Xe matrix operations additionally need SIMD16.
fn asr_supported(vendor: u32, ssc: bool, min: u32, max: u32, tile: (u32, u32, u32)) -> bool {
    ssc && max >= 32 && match tile {
        (8, 16, 16) => vendor == 0x8086 && min <= 16,
        (16, 16, 16) => vendor == 0x1002 && min <= 32,
        _ => false,
    }
}

#[test]
fn asr_requires_matching_subgroups_and_matrix_shape() {
    assert!(!asr_supported(0x10de, true, 16, 32, (8, 16, 16)));
    assert!(asr_supported(0x8086, true, 16, 32, (8, 16, 16)));
    assert!(asr_supported(0x1002, true, 32, 64, (16, 16, 16)));
    assert!(!asr_supported(0x10de, true, 32, 32, (16, 16, 16)));
    assert!(!asr_supported(0x8086, true, 32, 32, (8, 16, 16)));
    assert!(!asr_supported(0x8086, true, 8, 16, (8, 16, 16)));
    assert!(!asr_supported(0x8086, false, 16, 32, (8, 16, 16)));
    assert!(!asr_supported(0x8086, true, 16, 32, (8, 8, 16)));
}

#[derive(Debug, Clone)]
pub struct VkDeviceProbe {
    pub name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub device_type: VkDeviceKind,
    pub api_version: (u32, u32, u32),
    pub device_local_bytes: u64,
    pub host_visible_bytes: u64,
    pub total_heap_bytes: u64,
    pub max_mem_alloc_bytes: u64,
    pub has_coopmat_ext: bool,
    pub supports_asr: bool,
}

/// Lightweight Vulkan physical-device enumeration without creating a logical device,
/// queues, or pipelines. Used by `lunatic-local probe`.
pub fn enumerate_devices() -> Result<Vec<VkDeviceProbe>> {
    unsafe {
        let entry = ash::Entry::load()?;
        let app_info = vk::ApplicationInfo::default()
            .application_name(c"lunatic-local-probe")
            .api_version(vk::make_api_version(0, 1, 3, 0));
        let instance = entry.create_instance(
            &vk::InstanceCreateInfo::default().application_info(&app_info),
            None,
        )?;
        let physicals = instance.enumerate_physical_devices()?;
        let mut out = Vec::with_capacity(physicals.len());
        for physical in physicals {
            let props = instance.get_physical_device_properties(physical);
            let mem_props = instance.get_physical_device_memory_properties(physical);
            let mut m3 = vk::PhysicalDeviceMaintenance3Properties::default();
            {
                let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut m3);
                instance.get_physical_device_properties2(physical, &mut p2);
            }
            let exts = instance.enumerate_device_extension_properties(physical).unwrap_or_default();
            let has_coopmat_ext = exts.iter().any(|e| {
                CStr::from_ptr(e.extension_name.as_ptr()) == ash::khr::cooperative_matrix::NAME
            });
            let supports_asr = if has_coopmat_ext && props.api_version >= vk::API_VERSION_1_3 {
                let mut ssc = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
                instance.get_physical_device_properties2(physical, &mut vk::PhysicalDeviceProperties2::default().push_next(&mut ssc));
                let mut features = vk::PhysicalDeviceVulkan13Features::default();
                let mut cm = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
                instance.get_physical_device_features2(physical, &mut vk::PhysicalDeviceFeatures2::default()
                    .push_next(&mut features).push_next(&mut cm));
                let has_ssc = features.subgroup_size_control == vk::TRUE
                    && ssc.required_subgroup_size_stages.contains(vk::ShaderStageFlags::COMPUTE);
                let matrices = ash::khr::cooperative_matrix::Instance::new(&entry, &instance);
                cm.cooperative_matrix == vk::TRUE && matrices.get_physical_device_cooperative_matrix_properties(physical)
                    .unwrap_or_default().iter().find(|p| is_f16_matrix(p)).is_some_and(|p| {
                        asr_supported(props.vendor_id, has_ssc, ssc.min_subgroup_size, ssc.max_subgroup_size,
                            (p.m_size, p.n_size, p.k_size))
                    })
            } else { false };
            let heap_count = (mem_props.memory_heap_count as usize).min(mem_props.memory_heaps.len());
            let mut device_local_bytes = 0u64;
            let mut host_visible_bytes = 0u64;
            let mut total_heap_bytes = 0u64;
            for h in &mem_props.memory_heaps[..heap_count] {
                total_heap_bytes = total_heap_bytes.saturating_add(h.size);
                if h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
                    device_local_bytes = device_local_bytes.max(h.size);
                } else {
                    host_visible_bytes = host_visible_bytes.max(h.size);
                }
            }
            let device_type = match props.device_type {
                vk::PhysicalDeviceType::DISCRETE_GPU => VkDeviceKind::Discrete,
                vk::PhysicalDeviceType::INTEGRATED_GPU => VkDeviceKind::Integrated,
                vk::PhysicalDeviceType::VIRTUAL_GPU => VkDeviceKind::Virtual,
                vk::PhysicalDeviceType::CPU => VkDeviceKind::Cpu,
                _ => VkDeviceKind::Other,
            };
            out.push(VkDeviceProbe {
                name: cstr(&props.device_name),
                vendor_id: props.vendor_id,
                device_id: props.device_id,
                device_type,
                api_version: (
                    vk::api_version_major(props.api_version),
                    vk::api_version_minor(props.api_version),
                    vk::api_version_patch(props.api_version),
                ),
                device_local_bytes,
                host_visible_bytes,
                total_heap_bytes,
                max_mem_alloc_bytes: m3.max_memory_allocation_size,
                has_coopmat_ext,
                supports_asr,
            });
        }
        instance.destroy_instance(None);
        Ok(out)
    }
}
