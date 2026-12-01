use anyhow::{anyhow, Result};
use ash::vk;
use crate::pipe::Buf;
use std::collections::HashMap;
use std::ffi::{c_char, CStr};
use std::sync::Mutex;

pub(crate) type PipeKey = (u64, usize, u32, u32, Vec<(u32, u32)>);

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

            let priorities = [1.0f32];
            let queue_info = vk::DeviceQueueCreateInfo::default()
                .queue_family_index(queue_family)
                .queue_priorities(&priorities);
            let device = instance.create_device(
                physical,
                &vk::DeviceCreateInfo::default().queue_create_infos(std::slice::from_ref(&queue_info)),
                None,
            )?;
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
