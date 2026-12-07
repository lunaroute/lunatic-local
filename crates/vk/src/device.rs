use anyhow::{anyhow, Result};
use ash::vk;
use crate::pipe::Buf;
use std::collections::HashMap;
use std::ffi::{c_char, CStr};
use std::sync::Mutex;

pub(crate) type PipeKey = (u64, usize, u32, u32, u32, Vec<(u32, u32)>);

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
            let subgroup = (sub.subgroup_size, ssc.min_subgroup_size, ssc.max_subgroup_size);

            let families = instance.get_physical_device_queue_family_properties(physical);
            let queue_family = families
                .iter()
                .enumerate()
                .position(|(_, f)| f.queue_flags.contains(vk::QueueFlags::COMPUTE))
                .ok_or_else(|| anyhow!("no compute queue"))? as u32;

            // Probe extensions & Vulkan 1.1/1.2/1.3 + KHR_cooperative_matrix features
            let ext_props = instance.enumerate_device_extension_properties(physical)?;
            let has_ext = |name: &CStr| -> bool {
                ext_props.iter().any(|e| CStr::from_ptr(e.extension_name.as_ptr()) == name)
            };
            let has_coopmat = has_ext(ash::khr::cooperative_matrix::NAME);
            let mut coopmat = CoopMatCaps::default();
            let mut coopmat_modes = Vec::new();
            if has_coopmat {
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
                            if p.a_type == vk::ComponentTypeKHR::FLOAT16
                                && p.b_type == vk::ComponentTypeKHR::FLOAT16
                                && p.c_type == vk::ComponentTypeKHR::FLOAT32
                                && p.result_type == vk::ComponentTypeKHR::FLOAT32
                                && coopmat.f16_m == 0
                            {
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

            let mut feat11 = vk::PhysicalDeviceVulkan11Features::default();
            let mut feat12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut feat13 = vk::PhysicalDeviceVulkan13Features::default();
            let mut feat_cm = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
            {
                let mut f2 = vk::PhysicalDeviceFeatures2::default()
                    .push_next(&mut feat11)
                    .push_next(&mut feat12)
                    .push_next(&mut feat13);
                if has_coopmat {
                    f2 = f2.push_next(&mut feat_cm);
                }
                instance.get_physical_device_features2(physical, &mut f2);
            }
            if !has_coopmat || feat_cm.cooperative_matrix == 0 {
                coopmat = CoopMatCaps::default();
            }

            let mut en11 = vk::PhysicalDeviceVulkan11Features::default()
                .storage_buffer16_bit_access(feat11.storage_buffer16_bit_access != 0);
            let mut en12 = vk::PhysicalDeviceVulkan12Features::default()
                .shader_float16(feat12.shader_float16 != 0)
                .shader_int8(feat12.shader_int8 != 0)
                .storage_buffer8_bit_access(feat12.storage_buffer8_bit_access != 0)
                .vulkan_memory_model(feat12.vulkan_memory_model != 0)
                .vulkan_memory_model_device_scope(feat12.vulkan_memory_model_device_scope != 0);
            let mut en13 = vk::PhysicalDeviceVulkan13Features::default()
                .subgroup_size_control(feat13.subgroup_size_control != 0)
                .compute_full_subgroups(feat13.compute_full_subgroups != 0)
                .shader_integer_dot_product(feat13.shader_integer_dot_product != 0);
            let mut en_cm = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default()
                .cooperative_matrix(coopmat.supported);

            let mut enabled_exts: Vec<*const c_char> = Vec::new();
            if coopmat.supported {
                enabled_exts.push(ash::khr::cooperative_matrix::NAME.as_ptr());
            }

            let priorities = [1.0f32];
            let queue_info = vk::DeviceQueueCreateInfo::default()
                .queue_family_index(queue_family)
                .queue_priorities(&priorities);
            let mut dev_info = vk::DeviceCreateInfo::default()
                .queue_create_infos(std::slice::from_ref(&queue_info))
                .enabled_extension_names(&enabled_exts)
                .push_next(&mut en11)
                .push_next(&mut en12)
                .push_next(&mut en13);
            if coopmat.supported {
                dev_info = dev_info.push_next(&mut en_cm);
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
                coopmat,
                coopmat_modes,
                allocated: std::sync::atomic::AtomicU64::new(0),
                pipe_cache: Mutex::new(HashMap::new()),
            })
        }
    }

    pub fn info(&self) -> String {
        let mut s = String::new();
        s += &format!("device: {}\n", cstr(&self.props.device_name));
        s += &format!("api: {}.{}.{}\n",
            vk::api_version_major(self.props.api_version),
            vk::api_version_minor(self.props.api_version),
            vk::api_version_patch(self.props.api_version));
        s += &format!("subgroup: size={} min={} max={}\n",
            self.subgroup.0, self.subgroup.1, self.subgroup.2);
        s += &format!("compute units / mp: {}\n", self.props.limits.max_compute_work_group_count[0]);
        s += &format!("max workgroup: {:?} invocations={}\n",
            self.props.limits.max_compute_work_group_size, self.props.limits.max_compute_work_group_invocations);
        s += &format!("max storage range: {} MiB\n", self.props.limits.max_storage_buffer_range / (1 << 20));
        s += &format!("max shared memory: {} KiB\n", self.props.limits.max_compute_shared_memory_size / 1024);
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
            Ok(Buf { buffer, mem, size: len, ptr: ptr as *mut u8, host_visible: true, device: self.device.clone() })
        }
    }
}
