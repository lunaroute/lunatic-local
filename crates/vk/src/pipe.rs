use crate::device::Gpu;
use anyhow::{anyhow, Result};
use ash::vk;
use std::sync::Arc;
use std::time::Instant;

/// a dispatch or an offset device copy inside one submission
pub enum Item<'a> {
    Dispatch(&'a Pipe, &'a [u8], u32),
    /// 2D compute dispatch (groups_x, groups_y, barrier_before)
    Dispatch2(&'a Pipe, &'a [u8], u32, u32, bool),
    /// 3D compute dispatch (groups_x, groups_y, groups_z, barrier_before)
    Dispatch3(&'a Pipe, &'a [u8], u32, u32, u32, bool),
    /// Indirect compute dispatch reading `(gx, gy, gz)` (`[u32; 3]`) from `(indirect_buf, byte_offset, barrier_before)`.
    DispatchIndirect(&'a Pipe, &'a [u8], &'a Buf, u64, bool),
    Copy(&'a Buf, u64, &'a Buf, u64, u64),
    Fill(&'a Buf, u64, u64, u32, bool),
}

/// Pre-recorded reusable Vulkan command buffer (zero per-token recording overhead).
pub struct RecordedCmd(Arc<Command>);

struct Command {
    cmd: vk::CommandBuffer,
    pool: vk::CommandPool,
    device: Arc<ash::Device>,
}

pub struct RecordedChain(Vec<RecordedCmd>);

#[derive(Default)]
pub(crate) struct StreamFences {
    next: u64,
    slots: Vec<StreamSlot>,
}

struct StreamSlot {
    fence: vk::Fence,
    boundary: RecordedCmd,
    pending: Option<(u64, Instant, Arc<Command>)>,
}

impl StreamFences {
    pub(crate) fn clear(&mut self) {
        for slot in self.slots.drain(..) {
            unsafe { slot.boundary.0.device.destroy_fence(slot.fence, None); }
        }
    }
}

impl Drop for Command {
    fn drop(&mut self) {
        unsafe {
            self.device.free_command_buffers(self.pool, &[self.cmd]);
        }
    }
}

pub struct Buf {
    pub buffer: vk::Buffer,
    pub mem: vk::DeviceMemory,
    pub byte_offset: u64,
    pub size: u64,
    pub ptr: *mut u8,
    pub host_visible: bool,
    pub owns_memory: bool,
    pub(crate) import: Option<Arc<crate::device::HostImport>>,
    pub(crate) device: Arc<ash::Device>,
}

impl Drop for Buf {
    fn drop(&mut self) {
        if !self.owns_memory {
            return;
        }
        unsafe {
            if self.host_visible && !self.ptr.is_null() {
                let _ = self.device.unmap_memory(self.mem);
            }
            self.device.destroy_buffer(self.buffer, None);
            self.device.free_memory(self.mem, None);
        }
    }
}

impl Buf {
    pub fn is_imported_expert(&self) -> bool {
        self.import.as_ref().is_some_and(|owner| owner.owned())
    }

    pub fn raw_handle(&self) -> u64 {
        vk::Handle::as_raw(self.buffer)
    }

    /// # Safety
    /// caller must ensure no GPU work is in flight on this buffer
    pub unsafe fn as_slice_mut<'a>(&self, len: usize) -> &'a mut [u8] {
        std::slice::from_raw_parts_mut(self.ptr, len)
    }
}

unsafe impl Send for Buf {}
unsafe impl Sync for Buf {}

pub struct Pipe {
    pub pipeline: vk::Pipeline,
    pub layout: vk::PipelineLayout,
    pub ds_layout: vk::DescriptorSetLayout,
    pub pool: vk::DescriptorPool,
    pub set: vk::DescriptorSet,
    pub push_size: u32,
    pub local_size: u32,
    pub n_bufs: u32,
    /// bound (buffer handle, size) per slot, for debug introspection
    pub binds: Vec<(vk::Buffer, usize, u64)>,
    gpu: Arc<GpuInner>,
}

// Pipe holds raw handles whose lifetime tracks the Gpu, which outlives it by construction in main.
struct GpuInner;

impl Gpu {
    /// Allocate a buffer in device-local memory, host-visible when possible (UMA iGPU).
    pub fn alloc(&self, size: u64) -> Result<Buf> {
        self.alloc_mapped(size, false)
    }

    /// The Metal backend names the GPU ("Apple M2 Ultra"); Vulkan has no equivalent name to match.
    pub fn device_name(&self) -> String {
        String::new()
    }

    /// GPU-written storage only: CPU reads from UMA write-combined mappings (Intel ANV & AMD RADV) are slow.
    pub fn alloc_readback(&self, size: u64) -> Result<Buf> {
        let uma_igpu = matches!(self.props.vendor_id, 0x8086 | 0x1002)
            && self.props.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU;
        self.alloc_mapped(size, uma_igpu)
    }

    fn alloc_mapped(&self, size: u64, readback: bool) -> Result<Buf> {
        self.allocated.fetch_add(size, std::sync::atomic::Ordering::Relaxed);
        unsafe {
            let (buffer, mem, host_visible) = self.alloc_raw(size, readback)?;
            let ptr = if host_visible {
                let p = self.device.map_memory(mem, 0, size, vk::MemoryMapFlags::empty())?;
                p as *mut u8
            } else {
                std::ptr::null_mut()
            };
            Ok(Buf {
                buffer,
                mem,
                byte_offset: 0,
                size,
                ptr,
                host_visible,
                owns_memory: true,
                import: None,
                device: self.device.clone(),
            })
        }
    }

    /// Create a zero-copy byte-offset subview into an existing Vulkan `Buf` (`offset` must satisfy
    /// `minStorageBufferOffsetAlignment`, which 256-byte bundle sub-offsets satisfy on all GPUs).
    pub fn subview(&self, parent: &Buf, offset: u64, size: u64) -> Result<Buf> {
        if offset.saturating_add(size) > parent.size {
            anyhow::bail!("Vulkan subview(off={offset}, size={size}) exceeds parent size {}", parent.size);
        }
        let ptr = if parent.host_visible && !parent.ptr.is_null() {
            unsafe { parent.ptr.add(offset as usize) }
        } else {
            std::ptr::null_mut()
        };
        Ok(Buf {
            buffer: parent.buffer,
            mem: parent.mem,
            byte_offset: parent.byte_offset + offset,
            size,
            ptr,
            host_visible: parent.host_visible,
            owns_memory: false,
            import: parent.import.clone(),
            device: parent.device.clone(),
        })
    }

    pub(crate) unsafe fn alloc_raw(&self, size: u64, readback: bool) -> Result<(vk::Buffer, vk::DeviceMemory, bool)> {
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::INDIRECT_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = self.device.create_buffer(&info, None)?;
        let req = self.device.get_buffer_memory_requirements(buffer);

        // prefer device-local + host-visible (UMA), else plain device-local.
        // NB: HOST_CACHED breaks the CPU->GPU direction (copy-engine reads
        // don't snoop CPU private caches — measured); WC keeps CPU stores
        // write-through-visible. GPU->CPU visibility is handled by the
        // publish kernel's scalar stores, not the memory type.
        let want = vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE;
        let cached = vk::MemoryPropertyFlags::HOST_CACHED;
        let coherent = vk::MemoryPropertyFlags::HOST_COHERENT;
        let normal = || self.find_memory_type(req.memory_type_bits, want, cached);
        let preferred = if readback {
            // Prefer DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT | HOST_CACHED (Intel UMA),
            // falling back to coherent HOST_CACHED GTT on unified-memory APUs like AMD RADV
            // where the DEVICE_LOCAL | HOST_VISIBLE heap is write-combined (~0.25 GB/s CPU reads
            // vs ~24 GB/s on HOST_CACHED!).
            self.find_memory_type(req.memory_type_bits, want | coherent | cached, vk::MemoryPropertyFlags::empty())
                .or_else(|_| {
                    self.find_memory_type(
                        req.memory_type_bits,
                        vk::MemoryPropertyFlags::HOST_VISIBLE | coherent | cached,
                        vk::MemoryPropertyFlags::empty(),
                    )
                })
                .or_else(|_| normal())
        } else {
            normal()
        };
        let (idx, host_visible) = match preferred {
            Ok(i) => (i, true),
            Err(_) => (
                self.find_memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL, vk::MemoryPropertyFlags::empty())?,
                false,
            ),
        };
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(idx);
        let (mem, host_visible) = match self.device.allocate_memory(&alloc, None) {
            Ok(m) => (m, host_visible),
            Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY) => {
                // On unified-memory APUs (e.g. RADV), DEVICE_LOCAL heap may cap below total GTT;
                // fall back to HOST_VISIBLE | HOST_COHERENT non-DEVICE_LOCAL GTT heap.
                let fb_idx = self.find_memory_type(
                    req.memory_type_bits,
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                    vk::MemoryPropertyFlags::HOST_CACHED | vk::MemoryPropertyFlags::DEVICE_LOCAL,
                )?;
                let fb_alloc = vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(fb_idx);
                (self.device.allocate_memory(&fb_alloc, None)?, true)
            }
            Err(e) => return Err(e.into()),
        };
        self.device.bind_buffer_memory(buffer, mem, 0)?;
        Ok((buffer, mem, host_visible))
    }

    pub fn write_buf(&self, buf: &Buf, data: &[u8]) -> Result<()> {
        self.write_buf_at(buf, 0, data)
    }

    /// write at a byte offset (slot writes into batched planes)
    pub fn write_buf_at(&self, buf: &Buf, off: u64, data: &[u8]) -> Result<()> {
        assert!(off + data.len() as u64 <= buf.size);
        if !buf.host_visible {
            anyhow::bail!("staging upload not implemented; buffer is not host visible");
        }
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), buf.ptr.add(off as usize), data.len()) };
        Ok(())
    }

    /// Populate `[off .. off + len)` directly in host-visible GPU memory without an intermediate `Vec`.
    pub fn write_buf_with<F: FnOnce(&mut [u8])>(&self, buf: &Buf, off: u64, len: usize, f: F) -> Result<()> {
        self.try_write_buf_with(buf, off, len, |dst| {
            f(dst);
            Ok(())
        })
    }

    /// Fallible variant of [`Self::write_buf_with`] for direct zero-copy gathers into host-visible memory.
    pub fn try_write_buf_with<F: FnOnce(&mut [u8]) -> Result<()>>(
        &self,
        buf: &Buf,
        off: u64,
        len: usize,
        f: F,
    ) -> Result<()> {
        assert!(off + len as u64 <= buf.size);
        if !buf.host_visible {
            anyhow::bail!("staging upload not implemented; buffer is not host visible");
        }
        if len == 0 {
            return f(&mut []);
        }
        let dst = unsafe { std::slice::from_raw_parts_mut(buf.ptr.add(off as usize), len) };
        f(dst)
    }

    pub fn read_buf(&self, buf: &Buf, out: &mut [u8]) -> Result<()> {
        self.read_buf_at(buf, 0, out)
    }

    /// read at a byte offset (partial-row reads from batched planes)
    pub fn read_buf_at(&self, buf: &Buf, off: u64, out: &mut [u8]) -> Result<()> {
        assert!(off + out.len() as u64 <= buf.size);
        if !buf.host_visible {
            anyhow::bail!("staging readback not implemented");
        }
        unsafe { std::ptr::copy_nonoverlapping(buf.ptr.add(off as usize), out.as_mut_ptr(), out.len()) };
        Ok(())
    }
}

#[cfg(all(test, target_os = "linux"))]
#[test]
fn stream_wait_error_retires_before_return() -> Result<()> {
    let Ok(gpu) = Gpu::new() else { return Ok(()) };
    let buf = gpu.alloc_readback(4096)?;
    let rec = gpu.record_items(&[Item::Fill(&buf, 0, 4096, 123, false)])?;
    // SAFETY: buf and rec outlive both waits.
    let ticket = unsafe { gpu.submit_recorded_async(&rec)? };
    let err = gpu.wait_cmd_with(ticket, |_| Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY)).unwrap_err();
    assert_eq!(err.downcast_ref::<vk::Result>(), Some(&vk::Result::ERROR_OUT_OF_HOST_MEMORY));
    assert!(gpu.wait_cmd(ticket).is_err());
    let mut got = [0u32; 1024];
    gpu.read_buf(&buf, bytemuck::cast_slice_mut(&mut got))?;
    assert!(got.iter().all(|&v| v == 123));
    gpu.wait_cmd(unsafe { gpu.submit_recorded_async(&rec)? })?;
    Ok(())
}

#[cfg(all(test, target_os = "linux"))]
#[test]
#[ignore = "requires direct-capable local TMPDIR and Vulkan UMA"]
fn stream_delayed_consumer() -> Result<()> {
    use crate::LbaIoOp;
    let gpu = Gpu::new()?;
    let path = std::env::temp_dir().join(format!("moe-overlap-{}", std::process::id()));
    let file = std::fs::File::create_new(&path)?;
    std::fs::remove_file(path)?;
    std::os::unix::fs::FileExt::write_all_at(&file, &[7; 16384], 0)?;
    file.sync_all()?;
    let io = gpu.open_bundle_io(&file, true)?;
    let a = gpu.alloc_imported_expert(16384)?;
    let b = gpu.alloc_imported_expert(16384)?;
    let op = [LbaIoOp { file_off: 0, dst_off: 0, byte_len: 16384 }];
    let mut trace = Vec::new();
    unsafe {
        let gate = gpu.device.create_event(&vk::EventCreateInfo::default(), None)?;
        let delay = gpu.begin_recording()?;
        gpu.device.cmd_wait_events(delay.0.cmd, &[gate], vk::PipelineStageFlags::HOST,
            vk::PipelineStageFlags::COMPUTE_SHADER, &[], &[], &[]);
        gpu.device.end_command_buffer(delay.0.cmd)?;
        let out = gpu.alloc_readback(16384)?;
        let pipe = crate::consume_pipe(&gpu, &out, &a, &out)?;
        gpu.write_buf(&a, &[9; 16384])?;
        let cmd = gpu.record_items(&[Item::Dispatch(&pipe, &crate::flag_push(5, 0, 4096), 1)])?;
        let hold = gpu.submit_recorded_async(&delay)?;
        let consumer = gpu.submit_recorded_async(&cmd);
        let overlap = (|| -> Result<_> {
            anyhow::ensure!(consumer.is_ok(), "consumer not submitted");
            trace.push("start_read_B");
            let ticket = io.submit_reads(&b, &op, true)?;
            io.wait(ticket)?;
            trace.push("finish_read_B");
            let streams = gpu.streams.lock().unwrap();
            let done = gpu.device.get_fence_status(streams.slots[1].fence)?;
            Ok((ticket, done))
        })();
        gpu.device.set_event(gate)?;
        let held = gpu.wait_cmd(hold);
        let consumed = consumer.and_then(|tk| gpu.wait_cmd(tk));
        gpu.device.destroy_event(gate, None);
        held?;
        consumed?;
        let (ticket, done) = overlap?;
        trace.push("finish_gpu_A");
        assert_ne!(ticket.0, 0);
        assert!(!done, "GPU consumer was not delayed");
        trace.push("start_refill_A");
        io.wait(io.submit_reads(&a, &op, true)?)?;
        let mut got = [0; 16384];
        gpu.read_buf(&out, &mut got)?;
        assert!(got.iter().all(|&x| x == 9));
        gpu.read_buf(&a, &mut got)?;
        assert!(got.iter().all(|&x| x == 7));
    }
    eprintln!("{trace:?}");
    assert_eq!(trace, ["start_read_B", "finish_read_B", "finish_gpu_A", "start_refill_A"]);
    Ok(())
}

#[allow(dead_code)]
pub struct SpecEntry {
    pub id: u32,
    pub value: u32,
}

fn fnv64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

impl Gpu {
    pub fn new_pipe(
        &self,
        spv: &[u8],
        bufs: &[&Buf],
        push_size: u32,
        local_size: u32,
        spec: &[(u32, u32)],
    ) -> Result<Pipe> {
        self.new_pipe_sg(spv, bufs, push_size, local_size, spec, self.required_subgroup_size)
    }

    /// Create a compute pipeline with optional required subgroup size (`Some(16)` or `16` for Intel Xe2/Xe3 XMX, `Some(32)` for AMD WMMA).
    pub fn new_pipe_sg(
        &self,
        spv: &[u8],
        bufs: &[&Buf],
        push_size: u32,
        local_size: u32,
        spec: &[(u32, u32)],
        req_sg_override: impl Into<Option<u32>>,
    ) -> Result<Pipe> {
        unsafe {
            let req_sg_override = req_sg_override.into().filter(|&sz| sz > 0);
            let use_req_sg = req_sg_override.filter(|&sz| {
                self.has_ssc
                    && sz >= self.subgroup.1
                    && sz <= self.subgroup.2
                    && local_size >= sz
                    && local_size % sz == 0
            });
            let key = (fnv64(spv), spv.len(), bufs.len() as u32, push_size, use_req_sg, spec.to_vec());
            let (ds_layout, layout, pipeline) = {
                let mut cache = self.pipe_cache.lock().unwrap();
                if let Some(&cached) = cache.get(&key) {
                    cached
                } else {
                    let code: Vec<u32> = spv
                        .chunks_exact(4)
                        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect();
                    let module = self.device.create_shader_module(
                        &vk::ShaderModuleCreateInfo::default().code(&code),
                        None,
                    )?;
                    let bindings: Vec<vk::DescriptorSetLayoutBinding> = (0..bufs.len() as u32)
                        .map(|i| {
                            vk::DescriptorSetLayoutBinding::default()
                                .binding(i)
                                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                                .descriptor_count(1)
                                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                        })
                        .collect();
                    let ds_layout = self.device.create_descriptor_set_layout(
                        &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                        None,
                    )?;
                    // spec_data is tightly packed in caller order. Shader IDs can
                    // be sparse (e.g. ASR uses 0 for the op and 2 for local size).
                    let spec_entries: Vec<vk::SpecializationMapEntry> = spec
                        .iter()
                        .enumerate()
                        .map(|(index, (id, _))| {
                            vk::SpecializationMapEntry::default()
                                .constant_id(*id)
                                .offset(index as u32 * 4)
                                .size(4)
                        })
                        .collect();
                    let spec_data: Vec<u32> = spec.iter().map(|(_, v)| *v).collect();
                    let spec_info = vk::SpecializationInfo::default()
                        .map_entries(&spec_entries)
                        .data(bytemuck::cast_slice(&spec_data));
                    let mut req_sg = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default();
                    let mut stage = vk::PipelineShaderStageCreateInfo::default()
                        .stage(vk::ShaderStageFlags::COMPUTE)
                        .module(module)
                        .name(c"main")
                        .specialization_info(&spec_info);
                    if let Some(sz) = use_req_sg {
                        req_sg = req_sg.required_subgroup_size(sz);
                        stage = stage.push_next(&mut req_sg);
                        if self.compute_full_subgroups {
                            stage = stage.flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS);
                        }
                    }
                    let push_range = [vk::PushConstantRange::default()
                        .stage_flags(vk::ShaderStageFlags::COMPUTE)
                        .offset(0)
                        .size(push_size.max(4))];
                    let set_layouts = [ds_layout];
                    let layout = self.device.create_pipeline_layout(
                        &vk::PipelineLayoutCreateInfo::default()
                            .set_layouts(&set_layouts)
                            .push_constant_ranges(&push_range),
                        None,
                    )?;
                    let pipe_info = [vk::ComputePipelineCreateInfo::default()
                        .stage(stage)
                        .layout(layout)];
                    let pipelines = self
                        .device
                        .create_compute_pipelines(vk::PipelineCache::null(), &pipe_info, None)
                        .map_err(|(_, e)| anyhow!("pipeline creation failed: {e:?}"))?;
                    self.device.destroy_shader_module(module, None);
                    let entry = (ds_layout, layout, pipelines[0]);
                    cache.insert(key, entry);
                    entry
                }
            };

            let pool_sizes = [vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(bufs.len() as u32)];
            let pool = self.device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default().pool_sizes(&pool_sizes).max_sets(1),
                None,
            )?;
            let layouts = [ds_layout];
            let set = self.device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&layouts),
            )?[0];

            let infos: Vec<vk::DescriptorBufferInfo> = bufs
                .iter()
                .map(|b| {
                    vk::DescriptorBufferInfo::default()
                        .buffer(b.buffer)
                        .offset(b.byte_offset)
                        .range(b.size)
                })
                .collect();
            let writes: Vec<vk::WriteDescriptorSet> = (0..bufs.len() as u32)
                .map(|i| {
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(i)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(std::slice::from_ref(&infos[i as usize]))
                })
                .collect();
            self.device.update_descriptor_sets(&writes, &[]);

            Ok(Pipe {
                pipeline,
                layout,
                ds_layout,
                pool,
                set,
                push_size,
                local_size,
                n_bufs: bufs.len() as u32,
                binds: bufs.iter().map(|b| (b.buffer, b.ptr as usize, b.size)).collect(),
                gpu: Arc::new(GpuInner),
            })
        }
    }

    /// Run a sequence of dispatches in ONE submission, `iters` times, with a
    /// memory barrier between every dispatch — the structure a decode step
    /// actually uses, where each op depends on the previous. Per-op submissions
    /// (like `run`) fully drain the GPU between ops and understate steady state.
    /// one submission mixing dispatches with device copies
    pub fn run_items(&self, items: &[Item], iters: u32) -> Result<f64> {
        unsafe {
            let alloc_info = vk::CommandBufferAllocateInfo::default()
                .command_pool(self.cmd_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            let cmd = self.device.allocate_command_buffers(&alloc_info)?[0];
            self.device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
            let mut cur_pipe = vk::Pipeline::null();
            for i in 0..iters {
                for (n, it) in items.iter().enumerate() {
                    let need_bar = match it {
                        Item::Dispatch2(_, _, _, _, bar)
                        | Item::Dispatch3(_, _, _, _, _, bar)
                        | Item::DispatchIndirect(_, _, _, _, bar)
                        | Item::Fill(_, _, _, _, bar) => *bar,
                        _ => true,
                    };
                    let is_indirect = matches!(it, Item::DispatchIndirect(..));
                    if (i > 0 || n > 0) && need_bar {
                        let mut dst_stages = vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER;
                        let mut dst_acc = vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE;
                        if is_indirect {
                            dst_stages |= vk::PipelineStageFlags::DRAW_INDIRECT;
                            dst_acc |= vk::AccessFlags::INDIRECT_COMMAND_READ;
                        }
                        let bar = vk::MemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)
                            .dst_access_mask(dst_acc);
                        self.device.cmd_pipeline_barrier(
                            cmd,
                            vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                            dst_stages,
                            vk::DependencyFlags::empty(),
                            &[bar],
                            &[],
                            &[],
                        );
                    }
                    match it {
                        Item::Dispatch(pipe, push, groups) => {
                            if pipe.pipeline != cur_pipe {
                                self.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
                                cur_pipe = pipe.pipeline;
                            }
                            self.device.cmd_bind_descriptor_sets(
                                cmd,
                                vk::PipelineBindPoint::COMPUTE,
                                pipe.layout,
                                0,
                                &[pipe.set],
                                &[],
                            );
                            self.device.cmd_push_constants(
                                cmd,
                                pipe.layout,
                                vk::ShaderStageFlags::COMPUTE,
                                0,
                                push,
                            );
                            self.device.cmd_dispatch(cmd, *groups, 1, 1);
                        }
                        Item::Dispatch2(pipe, push, gx, gy, _) => {
                            if pipe.pipeline != cur_pipe {
                                self.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
                                cur_pipe = pipe.pipeline;
                            }
                            self.device.cmd_bind_descriptor_sets(
                                cmd,
                                vk::PipelineBindPoint::COMPUTE,
                                pipe.layout,
                                0,
                                &[pipe.set],
                                &[],
                            );
                            self.device.cmd_push_constants(
                                cmd,
                                pipe.layout,
                                vk::ShaderStageFlags::COMPUTE,
                                0,
                                push,
                            );
                            self.device.cmd_dispatch(cmd, *gx, *gy, 1);
                        }
                        Item::Dispatch3(pipe, push, gx, gy, gz, _) => {
                            if pipe.pipeline != cur_pipe {
                                self.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
                                cur_pipe = pipe.pipeline;
                            }
                            self.device.cmd_bind_descriptor_sets(
                                cmd,
                                vk::PipelineBindPoint::COMPUTE,
                                pipe.layout,
                                0,
                                &[pipe.set],
                                &[],
                            );
                            self.device.cmd_push_constants(
                                cmd,
                                pipe.layout,
                                vk::ShaderStageFlags::COMPUTE,
                                0,
                                push,
                            );
                            self.device.cmd_dispatch(cmd, *gx, *gy, *gz);
                        }
                        Item::DispatchIndirect(pipe, push, ind_buf, ind_off, _) => {
                            if pipe.pipeline != cur_pipe {
                                self.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
                                cur_pipe = pipe.pipeline;
                            }
                            self.device.cmd_bind_descriptor_sets(
                                cmd,
                                vk::PipelineBindPoint::COMPUTE,
                                pipe.layout,
                                0,
                                &[pipe.set],
                                &[],
                            );
                            self.device.cmd_push_constants(
                                cmd,
                                pipe.layout,
                                vk::ShaderStageFlags::COMPUTE,
                                0,
                                push,
                            );
                            self.device.cmd_dispatch_indirect(cmd, ind_buf.buffer, ind_buf.byte_offset + *ind_off);
                        }
                        Item::Copy(src, src_off, dst, dst_off, size) => {
                            let region = vk::BufferCopy::default()
                                .src_offset(src.byte_offset + *src_off)
                                .dst_offset(dst.byte_offset + *dst_off)
                                .size(*size);
                            self.device.cmd_copy_buffer(cmd, src.buffer, dst.buffer, &[region]);
                            cur_pipe = vk::Pipeline::null();
                        }
                        Item::Fill(dst, dst_off, size, data, _) => {
                            self.device.cmd_fill_buffer(cmd, dst.buffer, dst.byte_offset + *dst_off, *size, *data);
                            cur_pipe = vk::Pipeline::null();
                        }
                    }
                }
            }
            self.device.end_command_buffer(cmd)?;
            let cmds = [cmd];
            let submit = vk::SubmitInfo::default().command_buffers(&cmds);
            let start = std::time::Instant::now();
            self.device.queue_submit(self.queue, &[submit], vk::Fence::null())?;
            self.device.queue_wait_idle(self.queue)?;
            let elapsed = start.elapsed().as_secs_f64();
            self.device.free_command_buffers(self.cmd_pool, &cmds);
            Ok(elapsed / iters as f64)
        }
    }

    /// Record a static sequence of items into a reusable command buffer once.
    pub fn record_items(&self, items: &[Item]) -> Result<RecordedCmd> {
        self.record_batch(items, false)
    }

    /// Like [`record_items`], but with a leading barrier so the command buffer can be submitted
    /// right behind another one (as in [`submit_recorded_pair`](Self::submit_recorded_pair)) and
    /// still observe that buffer's shader writes.
    pub fn record_items_continuation(&self, items: &[Item]) -> Result<RecordedCmd> {
        self.record_batch(items, true)
    }

    /// Preserve separate watchdog-sized submissions while letting the GPU
    /// execute the next batch without a host round trip. The first barrier of
    /// each continuation orders both shader writes and transfer copies.
    pub fn record_chain(&self, items: &[Item], batch: usize) -> Result<RecordedChain> {
        let commands = items.chunks(batch).enumerate()
            .map(|(i, chunk)| self.record_batch(chunk, i != 0))
            .collect::<Result<Vec<_>>>()?;
        Ok(RecordedChain(commands))
    }

    pub fn submit_chain(&self, chain: &RecordedChain) -> Result<f64> {
        let start = std::time::Instant::now();
        unsafe {
            // Keep the submission window bounded even at very long contexts.
            for window in chain.0.chunks(4) {
                for rec in window {
                    let cmds = [rec.0.cmd];
                    let submit = vk::SubmitInfo::default().command_buffers(&cmds);
                    if let Err(e) = self.device.queue_submit(self.queue, &[submit], vk::Fence::null()) {
                        // Earlier batches may still reference the graph's buffers.
                        let _ = self.device.queue_wait_idle(self.queue);
                        return Err(e.into());
                    }
                }
                self.device.queue_wait_idle(self.queue)?;
            }
        }
        Ok(start.elapsed().as_secs_f64())
    }

    fn begin_recording(&self) -> Result<RecordedCmd> {
        unsafe {
            let alloc_info = vk::CommandBufferAllocateInfo::default()
                .command_pool(self.cmd_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            let cmd = self.device.allocate_command_buffers(&alloc_info)?[0];
            let rec = RecordedCmd(Arc::new(Command { cmd, pool: self.cmd_pool, device: self.device.clone() }));
            self.device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
            Ok(rec)
        }
    }

    fn record_batch(&self, items: &[Item], continuation: bool) -> Result<RecordedCmd> {
        unsafe {
            let rec = self.begin_recording()?;
            let cmd = rec.0.cmd;
            let mut cur_pipe = vk::Pipeline::null();
            if continuation {
                let stages = vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER;
                let writes = vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE;
                let bar = vk::MemoryBarrier::default().src_access_mask(writes)
                    .dst_access_mask(writes | vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_READ);
                self.device.cmd_pipeline_barrier(cmd, stages, stages, vk::DependencyFlags::empty(), &[bar], &[], &[]);
            }
            let mut has_transfer_pending = false;
            for (n, it) in items.iter().enumerate() {
                let is_copy = matches!(it, Item::Copy(..) | Item::Fill(..));
                let is_indirect = matches!(it, Item::DispatchIndirect(..));
                let need_bar = match it {
                    Item::Dispatch2(_, _, _, _, bar)
                    | Item::Dispatch3(_, _, _, _, _, bar)
                    | Item::DispatchIndirect(_, _, _, _, bar)
                    | Item::Fill(_, _, _, _, bar) => *bar,
                    _ => true,
                };
                if n > 0 && (need_bar || is_copy || has_transfer_pending) {
                    if !is_copy && !has_transfer_pending {
                        let mut dst_stages = vk::PipelineStageFlags::COMPUTE_SHADER;
                        let mut dst_acc = vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE;
                        if is_indirect {
                            dst_stages |= vk::PipelineStageFlags::DRAW_INDIRECT;
                            dst_acc |= vk::AccessFlags::INDIRECT_COMMAND_READ;
                        }
                        // Compute-only barrier: avoids full BLT/transfer flush on Intel Mesa ANV!
                        let bar = vk::MemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                            .dst_access_mask(dst_acc);
                        self.device.cmd_pipeline_barrier(
                            cmd,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            dst_stages,
                            vk::DependencyFlags::empty(),
                            &[bar],
                            &[],
                            &[],
                        );
                    } else {
                        let (src_stage, src_acc) = if has_transfer_pending {
                            (
                                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                                vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE,
                            )
                        } else {
                            (vk::PipelineStageFlags::COMPUTE_SHADER, vk::AccessFlags::SHADER_WRITE)
                        };
                        let (mut dst_stage, mut dst_acc) = if is_copy {
                            (
                                vk::PipelineStageFlags::TRANSFER,
                                vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE,
                            )
                        } else {
                            (
                                vk::PipelineStageFlags::COMPUTE_SHADER,
                                vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                            )
                        };
                        if is_indirect {
                            dst_stage |= vk::PipelineStageFlags::DRAW_INDIRECT;
                            dst_acc |= vk::AccessFlags::INDIRECT_COMMAND_READ;
                        }
                        let bar = vk::MemoryBarrier::default().src_access_mask(src_acc).dst_access_mask(dst_acc);
                        self.device.cmd_pipeline_barrier(
                            cmd,
                            src_stage,
                            dst_stage,
                            vk::DependencyFlags::empty(),
                            &[bar],
                            &[],
                            &[],
                        );
                        if !is_copy {
                            has_transfer_pending = false;
                        }
                    }
                }
                if is_copy {
                    has_transfer_pending = true;
                }
                match it {
                    Item::Dispatch(pipe, push, groups) => {
                        if pipe.pipeline != cur_pipe {
                            self.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
                            cur_pipe = pipe.pipeline;
                        }
                        self.device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, pipe.layout, 0, &[pipe.set], &[]);
                        self.device.cmd_push_constants(cmd, pipe.layout, vk::ShaderStageFlags::COMPUTE, 0, push);
                        self.device.cmd_dispatch(cmd, *groups, 1, 1);
                    }
                    Item::Dispatch2(pipe, push, gx, gy, _) => {
                        if pipe.pipeline != cur_pipe {
                            self.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
                            cur_pipe = pipe.pipeline;
                        }
                        self.device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, pipe.layout, 0, &[pipe.set], &[]);
                        self.device.cmd_push_constants(cmd, pipe.layout, vk::ShaderStageFlags::COMPUTE, 0, push);
                        self.device.cmd_dispatch(cmd, *gx, *gy, 1);
                    }
                    Item::Dispatch3(pipe, push, gx, gy, gz, _) => {
                        if pipe.pipeline != cur_pipe {
                            self.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
                            cur_pipe = pipe.pipeline;
                        }
                        self.device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, pipe.layout, 0, &[pipe.set], &[]);
                        self.device.cmd_push_constants(cmd, pipe.layout, vk::ShaderStageFlags::COMPUTE, 0, push);
                        self.device.cmd_dispatch(cmd, *gx, *gy, *gz);
                    }
                    Item::DispatchIndirect(pipe, push, ind_buf, ind_off, _) => {
                        if pipe.pipeline != cur_pipe {
                            self.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
                            cur_pipe = pipe.pipeline;
                        }
                        self.device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, pipe.layout, 0, &[pipe.set], &[]);
                        self.device.cmd_push_constants(cmd, pipe.layout, vk::ShaderStageFlags::COMPUTE, 0, push);
                        self.device.cmd_dispatch_indirect(cmd, ind_buf.buffer, ind_buf.byte_offset + *ind_off);
                    }
                    Item::Copy(src, src_off, dst, dst_off, size) => {
                        let region = vk::BufferCopy::default()
                            .src_offset(src.byte_offset + *src_off)
                            .dst_offset(dst.byte_offset + *dst_off)
                            .size(*size);
                        self.device.cmd_copy_buffer(cmd, src.buffer, dst.buffer, &[region]);
                        cur_pipe = vk::Pipeline::null();
                    }
                    Item::Fill(dst, dst_off, size, data, _) => {
                        self.device.cmd_fill_buffer(cmd, dst.buffer, dst.byte_offset + *dst_off, *size, *data);
                        cur_pipe = vk::Pipeline::null();
                    }
                }
            }
            self.device.end_command_buffer(cmd)?;
            Ok(rec)
        }
    }

    /// Submit a pre-recorded command buffer and wait for completion (returns GPU seconds).
    pub fn submit_recorded(&self, rec: &RecordedCmd) -> Result<f64> {
        unsafe {
            anyhow::ensure!(Arc::strong_count(&rec.0) == 1, "command still pending");
            let cmds = [rec.0.cmd];
            let submit = vk::SubmitInfo::default().command_buffers(&cmds);
            let start = std::time::Instant::now();
            self.device.queue_submit(self.queue, &[submit], vk::Fence::null())?;
            self.device.queue_wait_idle(self.queue)?;
            Ok(start.elapsed().as_secs_f64())
        }
    }

    /// Submit two disjoint pre-recorded command buffers in one `vkQueueSubmit` call and wait.
    pub fn submit_recorded_pair(&self, rec_a: &RecordedCmd, rec_b: &RecordedCmd) -> Result<f64> {
        unsafe {
            anyhow::ensure!(Arc::strong_count(&rec_a.0) == 1 && Arc::strong_count(&rec_b.0) == 1, "command still pending");
            let cmds = [rec_a.0.cmd, rec_b.0.cmd];
            let submit = vk::SubmitInfo::default().command_buffers(&cmds);
            let start = std::time::Instant::now();
            self.device.queue_submit(self.queue, &[submit], vk::Fence::null())?;
            self.device.queue_wait_idle(self.queue)?;
            Ok(start.elapsed().as_secs_f64())
        }
    }

    fn stream_slot(&self) -> Result<StreamSlot> {
        // Append a reusable visibility barrier without changing resident graph recordings.
        let boundary = self.begin_recording()?;
        let cmd = boundary.0.cmd;
        let stages = vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER;
        let writes = vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE;
        let barrier = vk::MemoryBarrier::default().src_access_mask(writes).dst_access_mask(
            writes | vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::HOST_READ);
        unsafe {
            self.device.cmd_pipeline_barrier(cmd, stages, stages | vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(), &[barrier], &[], &[]);
            self.device.end_command_buffer(cmd)?;
            let fence = self.device.create_fence(&vk::FenceCreateInfo::default(), None)?;
            Ok(StreamSlot { fence, boundary, pending: None })
        }
    }

    /// # Safety
    /// Keep all referenced resources alive and free of conflicting accesses until
    /// `wait_cmd` retires this submission, including on early returns.
    /// ```compile_fail,E0133
    /// fn unguarded(g: &vk::Gpu, cmd: &vk::RecordedCmd) { let _ = g.submit_recorded_async(cmd); }
    /// ```
    pub unsafe fn submit_recorded_async(&self, rec: &RecordedCmd) -> Result<crate::GpuCmdTicket> {
        let mut streams = self.streams.lock().unwrap();
        anyhow::ensure!(Arc::strong_count(&rec.0) == 1, "command still pending");
        let id = streams.next.checked_add(1).ok_or_else(|| anyhow!("command generation overflow"))?;
        streams.next = id;
        let slot = match streams.slots.iter_mut().find(|s| s.pending.is_none()) {
            Some(s) => s,
            None => {
                streams.slots.push(self.stream_slot()?);
                streams.slots.last_mut().unwrap()
            }
        };
        let cmds = [rec.0.cmd, slot.boundary.0.cmd];
        let submit = vk::SubmitInfo::default().command_buffers(&cmds);
        let start = Instant::now();
        unsafe {
            self.device.reset_fences(&[slot.fence])?;
            self.device.queue_submit(self.queue, &[submit], slot.fence)?;
        }
        slot.pending = Some((id, start, rec.0.clone()));
        Ok(crate::GpuCmdTicket(id))
    }

    /// # Safety
    /// As for `submit_recorded_async`, retain the buffers, pipelines and their
    /// bindings through `wait_cmd`. Item and push-constant slices may be dropped.
    /// ```compile_fail,E0133
    /// fn unguarded(g: &vk::Gpu, buf: &vk::Buf) {
    ///     let _ = g.run_items_async(&[vk::Item::Fill(buf, 0, 16, 0, false)]);
    /// }
    /// ```
    pub unsafe fn run_items_async(&self, items: &[Item]) -> Result<crate::GpuCmdTicket> {
        unsafe { self.submit_recorded_async(&self.record_items(items)?) }
    }

    pub fn wait_cmd(&self, ticket: crate::GpuCmdTicket) -> Result<f64> {
        // Sub-millisecond decode/verify layer bridges occur 40–80 times per token; briefly polling
        // `get_fence_status` avoids ~50–100 µs of kernel futex sleep/wakeup latency per layer while
        // immediately sleeping on multi-millisecond prefills.
        self.wait_cmd_with(ticket, |fence| unsafe {
            let poll_t0 = Instant::now();
            loop {
                match self.device.get_fence_status(fence) {
                    Ok(true) => return Ok(()),
                    Ok(false) => {
                        if poll_t0.elapsed().as_micros() >= 140 {
                            return self.device.wait_for_fences(&[fence], true, u64::MAX);
                        }
                        for _ in 0..32 {
                            std::hint::spin_loop();
                        }
                    }
                    Err(e) => return Err(e),
                }
            }
        })
    }

    fn wait_cmd_with(&self, ticket: crate::GpuCmdTicket,
        wait: impl FnOnce(vk::Fence) -> std::result::Result<(), vk::Result>) -> Result<f64> {
        let mut streams = self.streams.lock().unwrap();
        let slot = streams.slots.iter_mut().find(|s| s.pending.as_ref().is_some_and(|p| p.0 == ticket.0))
            .ok_or_else(|| anyhow!("invalid or retired command ticket {}", ticket.0))?;
        let result = wait(slot.fence);
        if let Err(err) = result {
            // A failed host wait does not cancel GPU work. Keep the command and its
            // caller's resource guard live until completion or terminal device loss.
            if err != vk::Result::ERROR_DEVICE_LOST {
                while !matches!(unsafe { self.device.get_fence_status(slot.fence) },
                    Ok(true) | Err(vk::Result::ERROR_DEVICE_LOST)) {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
            }
        }
        let (_, start, _) = slot.pending.take().unwrap();
        result?;
        Ok(start.elapsed().as_secs_f64())
    }

    /// Wait for all currently in-flight asynchronous Vulkan submissions to finish.
    pub fn settle_async(&self) -> Result<()> {
        let pending_ids: Vec<u64> = {
            let streams = self.streams.lock().unwrap();
            streams.slots.iter().filter_map(|s| s.pending.as_ref().map(|p| p.0)).collect()
        };
        let mut first_err: Option<anyhow::Error> = None;
        for id in pending_ids {
            if let Err(e) = self.wait_cmd(crate::GpuCmdTicket(id)) {
                if first_err.is_none() {
                    first_err = Some(e);
                }
            }
        }
        match first_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    pub fn run_many(&self, items: &[(&Pipe, &[u8], u32)], iters: u32) -> Result<f64> {
        unsafe {
            let alloc_info = vk::CommandBufferAllocateInfo::default()
                .command_pool(self.cmd_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            let cmd = self.device.allocate_command_buffers(&alloc_info)?[0];

            self.device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
            for i in 0..iters {
                for (n, (pipe, push, groups)) in items.iter().enumerate() {
                    if i > 0 || n > 0 {
                        let bar = vk::MemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
                        self.device.cmd_pipeline_barrier(
                            cmd,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::DependencyFlags::empty(),
                            &[bar],
                            &[],
                            &[],
                        );
                    }
                    self.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
                    self.device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        pipe.layout,
                        0,
                        &[pipe.set],
                        &[],
                    );
                    self.device.cmd_push_constants(
                        cmd,
                        pipe.layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        push,
                    );
                    self.device.cmd_dispatch(cmd, *groups, 1, 1);
                }
            }
            self.device.end_command_buffer(cmd)?;

            let cmds = [cmd];
            let submit = vk::SubmitInfo::default().command_buffers(&cmds);
            let start = std::time::Instant::now();
            self.device.queue_submit(self.queue, &[submit], vk::Fence::null())?;
            self.device.queue_wait_idle(self.queue)?;
            let elapsed = start.elapsed().as_secs_f64();

            self.device.free_command_buffers(self.cmd_pool, &cmds);
            Ok(elapsed / iters as f64)
        }
    }

    /// device-to-device copy in its own submission (snapshot/restore)
    pub fn copy(&self, src: &Buf, dst: &Buf, size: u64) -> Result<()> {
        unsafe {
            let alloc_info = vk::CommandBufferAllocateInfo::default()
                .command_pool(self.cmd_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            let cmd = self.device.allocate_command_buffers(&alloc_info)?[0];
            self.device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
            let region = vk::BufferCopy::default().size(size);
            self.device.cmd_copy_buffer(cmd, src.buffer, dst.buffer, &[region]);
            self.device.end_command_buffer(cmd)?;
            let cmds = [cmd];
            let submit = vk::SubmitInfo::default().command_buffers(&cmds);
            self.device.queue_submit(self.queue, &[submit], vk::Fence::null())?;
            self.device.queue_wait_idle(self.queue)?;
            self.device.free_command_buffers(self.cmd_pool, &cmds);
            Ok(())
        }
    }

    /// Run `pipe` `iters` times back-to-back and return mean seconds per iteration.
    pub fn run(&self, pipe: &Pipe, push: &[u8], groups: u32, iters: u32) -> Result<f64> {
        unsafe {
            let alloc_info = vk::CommandBufferAllocateInfo::default()
                .command_pool(self.cmd_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            let cmd = self.device.allocate_command_buffers(&alloc_info)?[0];

            self.device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
            self.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
            self.device.cmd_bind_descriptor_sets(
                cmd, vk::PipelineBindPoint::COMPUTE, pipe.layout, 0, &[pipe.set], &[],
            );
            self.device.cmd_push_constants(cmd, pipe.layout, vk::ShaderStageFlags::COMPUTE, 0, push);

            // warmup then timed iterations, each separated by a barrier
            for i in 0..iters {
                if i > 0 {
                    let bar = vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
                    self.device.cmd_pipeline_barrier(
                        cmd, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(), &[bar], &[], &[],
                    );
                }
                self.device.cmd_dispatch(cmd, groups, 1, 1);
            }
            self.device.end_command_buffer(cmd)?;

            let cmds = [cmd];
            let submit = vk::SubmitInfo::default().command_buffers(&cmds);
            let start = Instant::now();
            self.device.queue_submit(self.queue, &[submit], vk::Fence::null())?;
            self.device.queue_wait_idle(self.queue)?;
            let elapsed = start.elapsed().as_secs_f64();

            self.device.free_command_buffers(self.cmd_pool, &cmds);
            Ok(elapsed / iters as f64)
        }
    }
}

impl Drop for Pipe {
    fn drop(&mut self) {
        let _ = &self.gpu;
        // Pipelines/layouts are leaked deliberately; process exits after benchmarks.
    }
}
