//! Zero-NCCL `libibverbs.so.1` dynamic RDMA runtime and coherent GB10 UMA buffer wrapper.
//!
//! Loads `libibverbs.so.1` exclusively via `libc::dlopen` at runtime (zero compile-time or link-time
//! RDMA dependencies) so portable Linux release binaries continue to run on machines without RDMA.

use crate::runtime::{check, Context, CtxGuard, HostMappedBuffer};
use anyhow::{anyhow, bail, Context as _, Result};
use cudarc::driver::sys;
use serde::{Deserialize, Serialize};
use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::net::{Ipv4Addr, Ipv6Addr};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

// ============================================================================
// libibverbs C ABI constants & struct layouts (verified against Ubuntu 24.04
// aarch64 /usr/include/infiniband/verbs.h — covered by unit test below)
// ============================================================================

const IBV_ACCESS_LOCAL_WRITE: u32 = 1;
const IBV_ACCESS_REMOTE_WRITE: u32 = 2;
const IBV_ACCESS_REMOTE_READ: u32 = 4;

const IBV_QPT_RC: u32 = 2;

const IBV_QPS_INIT: u32 = 1;
const IBV_QPS_RTR: u32 = 2;
const IBV_QPS_RTS: u32 = 3;

const IBV_QP_STATE: i32 = 1 << 0;
const IBV_QP_ACCESS_FLAGS: i32 = 1 << 3;
const IBV_QP_PKEY_INDEX: i32 = 1 << 4;
const IBV_QP_PORT: i32 = 1 << 5;
const IBV_QP_AV: i32 = 1 << 7;
const IBV_QP_PATH_MTU: i32 = 1 << 8;
const IBV_QP_TIMEOUT: i32 = 1 << 9;
const IBV_QP_RETRY_CNT: i32 = 1 << 10;
const IBV_QP_RNR_RETRY: i32 = 1 << 11;
const IBV_QP_RQ_PSN: i32 = 1 << 12;
const IBV_QP_MAX_QP_RD_ATOMIC: i32 = 1 << 13;
const IBV_QP_MIN_RNR_TIMER: i32 = 1 << 15;
const IBV_QP_SQ_PSN: i32 = 1 << 16;
const IBV_QP_MAX_DEST_RD_ATOMIC: i32 = 1 << 17;
const IBV_QP_DEST_QPN: i32 = 1 << 20;

const IBV_WR_RDMA_WRITE: u32 = 0;

const IBV_SEND_SIGNALED: u32 = 2;
const IBV_SEND_INLINE: u32 = 8;

pub const IBV_WC_SUCCESS: u32 = 0;

const IBV_PORT_ACTIVE: u32 = 4;

const IBV_MTU_256: u32 = 1;
const IBV_MTU_512: u32 = 2;
const IBV_MTU_1024: u32 = 3;
const IBV_MTU_2048: u32 = 4;
const IBV_MTU_4096: u32 = 5;

/// Maximum work requests accepted in a single stack-allocated [`RdmaRail::post_write_chain`] call.
pub const MAX_CHAIN_WRS: usize = 8;

#[repr(C)]
struct IbvDevice {
    _opaque: [u8; 0],
}

#[repr(C)]
struct IbvPd {
    _opaque: [u8; 0],
}

/// Indices into `struct ibv_context_ops` (32 pointers, 256 bytes on 64-bit Linux).
const IBV_OPS_POLL_CQ_IDX: usize = 88 / std::mem::size_of::<usize>();
const IBV_OPS_POST_SEND_IDX: usize = 200 / std::mem::size_of::<usize>();

#[repr(C)]
struct IbvContextOps {
    fns: [*const c_void; 32],
}

#[repr(C)]
struct IbvContext {
    device: *mut IbvDevice,
    ops: IbvContextOps,
    cmd_fd: c_int,
    async_fd: c_int,
    num_comp_vectors: c_int,
    _mutex: [u8; 48],
    abi_compat: *mut c_void,
}

#[repr(C)]
struct IbvMr {
    context: *mut IbvContext,
    pd: *mut IbvPd,
    addr: *mut c_void,
    length: usize,
    handle: u32,
    lkey: u32,
    rkey: u32,
    _pad: u32,
}

#[repr(C)]
struct IbvCq {
    context: *mut IbvContext,
}

#[repr(C)]
struct IbvQp {
    context: *mut IbvContext,
    qp_context: *mut c_void,
    pd: *mut IbvPd,
    send_cq: *mut IbvCq,
    recv_cq: *mut IbvCq,
    srq: *mut c_void,
    handle: u32,
    qp_num: u32,
    state: u32,
    qp_type: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct IbvPortAttr {
    state: u32,
    max_mtu: u32,
    active_mtu: u32,
    gid_tbl_len: i32,
    port_cap_flags: u32,
    max_msg_sz: u32,
    bad_pkey_cntr: u32,
    qkey_viol_cntr: u32,
    pkey_tbl_len: u16,
    lid: u16,
    sm_lid: u16,
    lmc: u8,
    max_vl_num: u8,
    sm_sl: u8,
    subnet_timeout: u8,
    init_type_reply: u8,
    active_width: u8,
    active_speed: u8,
    phys_state: u8,
    link_layer: u8,
    flags: u8,
    port_cap_flags2: u16,
    _pad: u16,
    active_speed_ex: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IbvQpCap {
    max_send_wr: u32,
    max_recv_wr: u32,
    max_send_sge: u32,
    max_recv_sge: u32,
    max_inline_data: u32,
}

#[repr(C)]
struct IbvQpInitAttr {
    qp_context: *mut c_void,
    send_cq: *mut IbvCq,
    recv_cq: *mut IbvCq,
    srq: *mut c_void,
    cap: IbvQpCap,
    qp_type: u32,
    sq_sig_all: c_int,
    _pad: u32,
}

#[repr(C, align(8))]
#[derive(Clone, Copy, Default)]
struct IbvGlobalRoute {
    dgid: [u8; 16],
    flow_label: u32,
    sgid_index: u8,
    hop_limit: u8,
    traffic_class: u8,
    _pad: u8,
}

#[repr(C, align(8))]
#[derive(Clone, Copy, Default)]
struct IbvAhAttr {
    grh: IbvGlobalRoute,
    dlid: u16,
    sl: u8,
    src_path_bits: u8,
    static_rate: u8,
    is_global: u8,
    port_num: u8,
    _pad: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IbvQpAttr {
    qp_state: u32,
    cur_qp_state: u32,
    path_mtu: u32,
    path_mig_state: u32,
    qkey: u32,
    rq_psn: u32,
    sq_psn: u32,
    dest_qp_num: u32,
    qp_access_flags: u32,
    cap: IbvQpCap,
    ah_attr: IbvAhAttr,
    alt_ah_attr: IbvAhAttr,
    pkey_index: u16,
    alt_pkey_index: u16,
    en_sqd_async_notify: u8,
    sq_draining: u8,
    max_rd_atomic: u8,
    max_dest_rd_atomic: u8,
    min_rnr_timer: u8,
    port_num: u8,
    timeout: u8,
    retry_cnt: u8,
    rnr_retry: u8,
    alt_port_num: u8,
    alt_timeout: u8,
    _pad0: u8,
    rate_limit: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IbvSge {
    addr: u64,
    length: u32,
    lkey: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct IbvSendWr {
    wr_id: u64,
    next: *mut IbvSendWr,
    sg_list: *mut IbvSge,
    num_sge: c_int,
    opcode: u32,
    send_flags: u32,
    imm_data: u32,
    rdma_remote_addr: u64,
    rdma_rkey: u32,
    _tail_pad: [u32; 19],
}

impl Default for IbvSendWr {
    fn default() -> Self {
        Self {
            wr_id: 0,
            next: std::ptr::null_mut(),
            sg_list: std::ptr::null_mut(),
            num_sge: 0,
            opcode: 0,
            send_flags: 0,
            imm_data: 0,
            rdma_remote_addr: 0,
            rdma_rkey: 0,
            _tail_pad: [0u32; 19],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IbvWcRaw {
    wr_id: u64,
    status: u32,
    opcode: u32,
    vendor_err: u32,
    byte_len: u32,
    imm_data: u32,
    qp_num: u32,
    src_qp: u32,
    wc_flags: u32,
    pkey_index: u16,
    slid: u16,
    sl: u8,
    dlid_path_bits: u8,
    _pad: u16,
}

type FnGetDeviceList = unsafe extern "C" fn(*mut c_int) -> *mut *mut IbvDevice;
type FnFreeDeviceList = unsafe extern "C" fn(*mut *mut IbvDevice);
type FnGetDeviceName = unsafe extern "C" fn(*mut IbvDevice) -> *const c_char;
type FnOpenDevice = unsafe extern "C" fn(*mut IbvDevice) -> *mut IbvContext;
type FnCloseDevice = unsafe extern "C" fn(*mut IbvContext) -> c_int;
type FnAllocPd = unsafe extern "C" fn(*mut IbvContext) -> *mut IbvPd;
type FnDeallocPd = unsafe extern "C" fn(*mut IbvPd) -> c_int;
type FnRegMr = unsafe extern "C" fn(*mut IbvPd, *mut c_void, usize, c_int) -> *mut IbvMr;
type FnRegMrIova2 =
    unsafe extern "C" fn(*mut IbvPd, *mut c_void, usize, u64, c_uint) -> *mut IbvMr;
type FnDeregMr = unsafe extern "C" fn(*mut IbvMr) -> c_int;
type FnCreateCq =
    unsafe extern "C" fn(*mut IbvContext, c_int, *mut c_void, *mut c_void, c_int) -> *mut IbvCq;
type FnDestroyCq = unsafe extern "C" fn(*mut IbvCq) -> c_int;
type FnCreateQp = unsafe extern "C" fn(*mut IbvPd, *mut IbvQpInitAttr) -> *mut IbvQp;
type FnDestroyQp = unsafe extern "C" fn(*mut IbvQp) -> c_int;
type FnModifyQp = unsafe extern "C" fn(*mut IbvQp, *mut IbvQpAttr, c_int) -> c_int;
type FnQueryPort = unsafe extern "C" fn(*mut IbvContext, u8, *mut IbvPortAttr) -> c_int;
type FnQueryGid = unsafe extern "C" fn(*mut IbvContext, u8, c_int, *mut [u8; 16]) -> c_int;
type FnPostSend =
    unsafe extern "C" fn(*mut IbvQp, *mut IbvSendWr, *mut *mut IbvSendWr) -> c_int;
type FnPollCq = unsafe extern "C" fn(*mut IbvCq, c_int, *mut IbvWcRaw) -> c_int;

// ============================================================================
// Dynamic libibverbs.so.1 loader
// ============================================================================

/// Dynamically loaded `libibverbs.so.1` dispatch table.
pub struct IbvLib {
    _handle: *mut c_void,
    get_device_list: FnGetDeviceList,
    free_device_list: FnFreeDeviceList,
    get_device_name: FnGetDeviceName,
    open_device: FnOpenDevice,
    close_device: FnCloseDevice,
    alloc_pd: FnAllocPd,
    dealloc_pd: FnDeallocPd,
    reg_mr: FnRegMr,
    reg_mr_iova2: Option<FnRegMrIova2>,
    dereg_mr: FnDeregMr,
    create_cq: FnCreateCq,
    destroy_cq: FnDestroyCq,
    create_qp: FnCreateQp,
    destroy_qp: FnDestroyQp,
    modify_qp: FnModifyQp,
    query_port: FnQueryPort,
    query_gid: FnQueryGid,
}

unsafe impl Send for IbvLib {}
unsafe impl Sync for IbvLib {}

static IBV_LIB_CACHE: OnceLock<std::result::Result<Arc<IbvLib>, String>> = OnceLock::new();

unsafe fn load_sym<T>(handle: *mut c_void, name: &str) -> Result<T> {
    let cname = CString::new(name)?;
    let ptr = unsafe { libc::dlsym(handle, cname.as_ptr()) };
    if ptr.is_null() {
        let err = unsafe { dlerror_string() };
        bail!("libibverbs.so.1 missing symbol `{name}`: {err}");
    }
    Ok(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&ptr) })
}

unsafe fn load_sym_opt<T>(handle: *mut c_void, name: &str) -> Option<T> {
    let cname = CString::new(name).ok()?;
    let ptr = unsafe { libc::dlsym(handle, cname.as_ptr()) };
    if ptr.is_null() {
        None
    } else {
        Some(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&ptr) })
    }
}

unsafe fn dlerror_string() -> String {
    let p = unsafe { libc::dlerror() };
    if p.is_null() {
        "unknown dlopen/dlsym error".to_string()
    } else {
        unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
    }
}

impl IbvLib {
    /// Dynamically loads `libibverbs.so.1` once per process via `dlopen(RTLD_NOW | RTLD_LOCAL)`.
    pub fn load() -> Result<Arc<Self>> {
        let cached = IBV_LIB_CACHE.get_or_init(|| Self::load_uncached().map_err(|e| format!("{e:#}")));
        cached.clone().map_err(|e| anyhow!("{e}"))
    }

    fn load_uncached() -> Result<Arc<Self>> {
        let lib_name = CString::new("libibverbs.so.1").unwrap();
        let handle = unsafe { libc::dlopen(lib_name.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if handle.is_null() {
            let err = unsafe { dlerror_string() };
            bail!("failed to dlopen libibverbs.so.1 (is libibverbs1 / rdma-core installed?): {err}");
        }
        unsafe {
            let lib = Self {
                _handle: handle,
                get_device_list: load_sym(handle, "ibv_get_device_list")?,
                free_device_list: load_sym(handle, "ibv_free_device_list")?,
                get_device_name: load_sym(handle, "ibv_get_device_name")?,
                open_device: load_sym(handle, "ibv_open_device")?,
                close_device: load_sym(handle, "ibv_close_device")?,
                alloc_pd: load_sym(handle, "ibv_alloc_pd")?,
                dealloc_pd: load_sym(handle, "ibv_dealloc_pd")?,
                reg_mr: load_sym(handle, "ibv_reg_mr")?,
                reg_mr_iova2: load_sym_opt(handle, "ibv_reg_mr_iova2"),
                dereg_mr: load_sym(handle, "ibv_dereg_mr")?,
                create_cq: load_sym(handle, "ibv_create_cq")?,
                destroy_cq: load_sym(handle, "ibv_destroy_cq")?,
                create_qp: load_sym(handle, "ibv_create_qp")?,
                destroy_qp: load_sym(handle, "ibv_destroy_qp")?,
                modify_qp: load_sym(handle, "ibv_modify_qp")?,
                query_port: load_sym(handle, "ibv_query_port")?,
                query_gid: load_sym(handle, "ibv_query_gid")?,
            };
            Ok(Arc::new(lib))
        }
    }

    unsafe fn reg_mr_raw(&self, pd: *mut IbvPd, addr: *mut c_void, len: usize) -> *mut IbvMr {
        let access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
        if let Some(f) = self.reg_mr_iova2 {
            unsafe { f(pd, addr, len, addr as u64, access) }
        } else {
            unsafe { (self.reg_mr)(pd, addr, len, access as c_int) }
        }
    }
}

// ============================================================================
// MTU conversions
// ============================================================================

fn ibv_mtu_to_bytes(mtu_enum: u32) -> u32 {
    match mtu_enum {
        IBV_MTU_256 => 256,
        IBV_MTU_512 => 512,
        IBV_MTU_1024 => 1024,
        IBV_MTU_2048 => 2048,
        IBV_MTU_4096 => 4096,
        _ => 1024,
    }
}

fn bytes_to_ibv_mtu(bytes: u32) -> u32 {
    if bytes >= 4096 {
        IBV_MTU_4096
    } else if bytes >= 2048 {
        IBV_MTU_2048
    } else if bytes >= 1024 {
        IBV_MTU_1024
    } else if bytes >= 512 {
        IBV_MTU_512
    } else {
        IBV_MTU_256
    }
}

fn netdev_mtu_to_roce_mtu(eth_mtu: u32) -> u32 {
    // RoCEv2 payload MTU must fit inside the Ethernet MTU after IP+UDP+BTH+ICRC headers (~64-100 B).
    if eth_mtu >= 4200 {
        4096
    } else if eth_mtu >= 2150 {
        2048
    } else if eth_mtu >= 1100 {
        1024
    } else if eth_mtu >= 600 {
        512
    } else {
        256
    }
}

// ============================================================================
// RoCEv2 rail & IPv4-mapped GID auto-discovery
// ============================================================================

/// Discovered active RoCEv2 rail metadata.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RdmaRailInfo {
    pub dev_name: String,
    pub port_num: u8,
    pub gid_index: u8,
    pub gid: [u8; 16],
    /// Active RoCEv2 payload MTU in bytes (`256 | 512 | 1024 | 2048 | 4096`).
    pub active_mtu: u32,
    pub netdev: String,
    pub ipv4: Option<Ipv4Addr>,
}

fn parse_gid_str(s: &str) -> Option<[u8; 16]> {
    let addr: Ipv6Addr = s.trim().parse().ok()?;
    Some(addr.octets())
}

fn gid_to_ipv4(gid: &[u8; 16]) -> Option<Ipv4Addr> {
    if gid[..10] == [0u8; 10] && gid[10] == 0xff && gid[11] == 0xff {
        let ip = Ipv4Addr::new(gid[12], gid[13], gid[14], gid[15]);
        if !ip.is_unspecified() {
            return Some(ip);
        }
    }
    None
}

fn discover_roce_rails_in(
    ib_root: &Path,
    net_root: &Path,
    peer_ip: Option<Ipv4Addr>,
    devs_override: Option<&str>,
    gid_idx_override: Option<u8>,
) -> Result<Vec<RdmaRailInfo>> {
    let entries = std::fs::read_dir(ib_root)
        .with_context(|| format!("failed to read {}", ib_root.display()))?;

    struct Candidate {
        info: RdmaRailInfo,
        canon_path: PathBuf,
    }

    let mut found: Vec<Candidate> = Vec::new();

    for entry in entries.flatten() {
        let dev_name = entry.file_name().to_string_lossy().into_owned();
        let dev_path = entry.path();
        let ports_dir = dev_path.join("ports");
        let Ok(port_entries) = std::fs::read_dir(&ports_dir) else {
            continue;
        };

        let mut port_nums: Vec<u8> = port_entries
            .flatten()
            .filter_map(|pe| pe.file_name().to_string_lossy().parse::<u8>().ok())
            .collect();
        port_nums.sort_unstable();

        for port_num in port_nums {
            let pdir = ports_dir.join(port_num.to_string());
            let state = std::fs::read_to_string(pdir.join("state")).unwrap_or_default();
            if !state.contains("ACTIVE") {
                continue;
            }
            let link = std::fs::read_to_string(pdir.join("link_layer")).unwrap_or_default();
            if link.trim() != "Ethernet" {
                continue;
            }

            let gids_dir = pdir.join("gids");
            let types_dir = pdir.join("gid_attrs").join("types");
            let ndevs_dir = pdir.join("gid_attrs").join("ndevs");

            let chosen = if let Some(idx) = gid_idx_override {
                let raw = std::fs::read_to_string(gids_dir.join(idx.to_string())).ok();
                let gid = raw.as_deref().and_then(parse_gid_str).filter(|g| *g != [0u8; 16]);
                gid.map(|g| {
                    let netdev = std::fs::read_to_string(ndevs_dir.join(idx.to_string()))
                        .unwrap_or_default()
                        .trim()
                        .to_string();
                    (idx, g, netdev)
                })
            } else {
                let mut indices: Vec<u8> = std::fs::read_dir(&types_dir)
                    .ok()
                    .into_iter()
                    .flatten()
                    .flatten()
                    .filter_map(|e| e.file_name().to_string_lossy().parse::<u8>().ok())
                    .collect();
                indices.sort_unstable();

                let mut best: Option<(u8, [u8; 16], String)> = None;
                for idx in indices {
                    let gtype = std::fs::read_to_string(types_dir.join(idx.to_string()))
                        .unwrap_or_default();
                    if gtype.trim() != "RoCE v2" {
                        continue;
                    }
                    let Ok(raw) = std::fs::read_to_string(gids_dir.join(idx.to_string())) else {
                        continue;
                    };
                    let Some(gid) = parse_gid_str(&raw) else {
                        continue;
                    };
                    if gid_to_ipv4(&gid).is_none() {
                        continue;
                    }
                    let netdev = std::fs::read_to_string(ndevs_dir.join(idx.to_string()))
                        .unwrap_or_default()
                        .trim()
                        .to_string();
                    if netdev.is_empty() {
                        continue;
                    }
                    best = Some((idx, gid, netdev));
                    break;
                }
                best
            };

            let Some((gid_index, gid, netdev)) = chosen else {
                continue;
            };
            let ipv4 = gid_to_ipv4(&gid);
            let active_mtu = std::fs::read_to_string(net_root.join(&netdev).join("mtu"))
                .ok()
                .and_then(|s| s.trim().parse::<u32>().ok())
                .map(netdev_mtu_to_roce_mtu)
                .unwrap_or(1024);

            let canon_path = std::fs::canonicalize(&dev_path).unwrap_or_else(|_| dev_path.clone());
            found.push(Candidate {
                info: RdmaRailInfo {
                    dev_name: dev_name.clone(),
                    port_num,
                    gid_index,
                    gid,
                    active_mtu,
                    netdev,
                    ipv4,
                },
                canon_path,
            });
            break;
        }
    }

    if let Some(raw_devs) = devs_override {
        let wanted: Vec<&str> = raw_devs
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        if !wanted.is_empty() {
            let mut ordered = Vec::with_capacity(wanted.len());
            for name in wanted {
                if let Some(pos) = found.iter().position(|c| c.info.dev_name == name) {
                    ordered.push(found.remove(pos).info);
                } else {
                    bail!(
                        "LUNATIC_RDMA_DEVS requested `{name}`, but it is not an active RoCEv2 port"
                    );
                }
            }
            return Ok(ordered);
        }
    }

    // Stable deterministic ordering so both DGX Spark nodes agree on Rail 0 (`rocep1s0f1`,
    // matching `peer_ip` /24 subnet or lower IPv4 / PCI domain) and Rail 1 (`roceP2p1s0f1`).
    found.sort_by(|a, b| {
        let peer_miss = |ip: Option<Ipv4Addr>| -> bool {
            match (peer_ip, ip) {
                (Some(p), Some(local)) => p.octets()[..3] != local.octets()[..3],
                _ => false,
            }
        };
        let key = |c: &Candidate| {
            (
                peer_miss(c.info.ipv4),
                c.info.ipv4.map(u32::from).unwrap_or(u32::MAX),
                c.canon_path.clone(),
                c.info.dev_name.clone(),
            )
        };
        key(a).cmp(&key(b))
    });

    Ok(found.into_iter().map(|c| c.info).collect())
}

/// Discovers active RoCEv2 RDMA rails on this host.
///
/// Honors `LUNATIC_RDMA_DEVS` (comma-separated device names, preserving order) and
/// `LUNATIC_RDMA_GID_IDX` (explicit GID index override). When `peer_ip` is supplied,
/// rails on the matching `/24` subnet are ordered first.
pub fn discover_roce_rails(peer_ip: Option<Ipv4Addr>) -> Result<Vec<RdmaRailInfo>> {
    let devs_override = std::env::var("LUNATIC_RDMA_DEVS").ok();
    let gid_idx_override = match std::env::var("LUNATIC_RDMA_GID_IDX") {
        Ok(raw) if !raw.trim().is_empty() => Some(
            raw.trim()
                .parse::<u8>()
                .with_context(|| format!("invalid LUNATIC_RDMA_GID_IDX `{raw}`"))?,
        ),
        _ => None,
    };
    discover_roce_rails_in(
        Path::new("/sys/class/infiniband"),
        Path::new("/sys/class/net"),
        peer_ip,
        devs_override.as_deref(),
        gid_idx_override,
    )
}

// ============================================================================
// Coherent UMA RdmaHostBuffer (cuMemHostAlloc with mmap+cuMemHostRegister fallback)
// ============================================================================

/// Backing allocation path chosen for GPU-visible RDMA buffers on this host.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RdmaAllocKind {
    /// Cached coherent `cuMemHostAlloc(DEVICEMAP | PORTABLE)` (never `WRITECOMBINED`).
    CuMemHostAlloc,
    /// `mmap(MAP_ANONYMOUS | MAP_PRIVATE | MAP_POPULATE)` + `mlock` +
    /// `cuMemHostRegister_v2(DEVICEMAP | PORTABLE)`.
    MmapRegistered,
}

static RESOLVED_ALLOC_KIND: OnceLock<std::result::Result<RdmaAllocKind, String>> =
    OnceLock::new();

struct MmapRegisteredBuf {
    host_ptr: *mut u8,
    dev_ptr: u64,
    len: usize,
    alloc_len: usize,
    mlocked: bool,
    ctx: Context,
}

impl MmapRegisteredBuf {
    fn alloc_zeroed(ctx: &Context, len: usize) -> Result<Self> {
        let page_sz = unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.max(4096) as usize;
        let min_len = len.max(256);
        let alloc_len = (min_len + page_sz - 1) & !(page_sz - 1);

        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                alloc_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_POPULATE,
                -1,
                0,
            )
        };
        if ptr == libc::MAP_FAILED || ptr.is_null() {
            let err = std::io::Error::last_os_error();
            bail!("RdmaHostBuffer mmap({alloc_len}) failed: {err}");
        }

        if alloc_len >= 2 * 1024 * 1024 {
            let _ = unsafe { libc::madvise(ptr, alloc_len, libc::MADV_HUGEPAGE) };
        }

        let mlocked = unsafe { libc::mlock(ptr, alloc_len) } == 0;

        let _g = CtxGuard::push(ctx.raw())?;
        let flags = sys::CU_MEMHOSTREGISTER_DEVICEMAP | sys::CU_MEMHOSTREGISTER_PORTABLE;
        if let Err(e) = check(
            unsafe { sys::cuMemHostRegister_v2(ptr, alloc_len, flags) },
            "cuMemHostRegister_v2",
        ) {
            if mlocked {
                let _ = unsafe { libc::munlock(ptr, alloc_len) };
            }
            let _ = unsafe { libc::munmap(ptr, alloc_len) };
            return Err(e);
        }

        let mut dev_ptr: sys::CUdeviceptr = 0;
        if let Err(e) = check(
            unsafe { sys::cuMemHostGetDevicePointer_v2(&mut dev_ptr, ptr, 0) },
            "cuMemHostGetDevicePointer_v2",
        ) {
            let _ = unsafe { sys::cuMemHostUnregister(ptr) };
            if mlocked {
                let _ = unsafe { libc::munlock(ptr, alloc_len) };
            }
            let _ = unsafe { libc::munmap(ptr, alloc_len) };
            return Err(e);
        }

        Ok(Self {
            host_ptr: ptr as *mut u8,
            dev_ptr,
            len,
            alloc_len,
            mlocked,
            ctx: ctx.clone(),
        })
    }
}

impl Drop for MmapRegisteredBuf {
    fn drop(&mut self) {
        if !self.host_ptr.is_null() {
            if let Ok(_g) = CtxGuard::push(self.ctx.raw()) {
                let _ = unsafe { sys::cuMemHostUnregister(self.host_ptr as *mut c_void) };
            }
            if self.mlocked {
                let _ = unsafe { libc::munlock(self.host_ptr as *const c_void, self.alloc_len) };
            }
            let _ = unsafe { libc::munmap(self.host_ptr as *mut c_void, self.alloc_len) };
        }
    }
}

enum RdmaBufInner {
    Cuda(HostMappedBuffer),
    Mmap(MmapRegisteredBuf),
}

/// GPU-visible, CPU-cached coherent host buffer suitable for both CUDA kernels and `ibv_reg_mr`.
///
/// Never uses `CU_MEMHOSTALLOC_WRITECOMBINED`. Automatically probes `ibv_reg_mr` on
/// `cuMemHostAlloc` once per process and falls back to `mmap + mlock + cuMemHostRegister` if
/// the kernel rejects DMA-MR registration on `cuMemHostAlloc` pages.
pub struct RdmaHostBuffer {
    inner: RdmaBufInner,
}

unsafe impl Send for RdmaHostBuffer {}
unsafe impl Sync for RdmaHostBuffer {}

fn probe_uma_alloc_kind(ctx: &Context) -> Result<RdmaAllocKind> {
    if let Ok(raw) = std::env::var("LUNATIC_RDMA_ALLOC") {
        match raw.trim().to_ascii_lowercase().as_str() {
            "cuda" | "cumemhostalloc" => {
                eprintln!("[rdma] RDMA UMA reg: cuMemHostAlloc (forced via LUNATIC_RDMA_ALLOC)");
                return Ok(RdmaAllocKind::CuMemHostAlloc);
            }
            "mmap" | "mmapregistered" => {
                eprintln!(
                    "[rdma] RDMA UMA reg: mmap+cuMemHostRegister (forced via LUNATIC_RDMA_ALLOC)"
                );
                return Ok(RdmaAllocKind::MmapRegistered);
            }
            "" => {}
            other => bail!("invalid LUNATIC_RDMA_ALLOC `{other}` (expected `cuda` or `mmap`)"),
        }
    }

    let Ok(lib) = IbvLib::load() else {
        return Ok(RdmaAllocKind::CuMemHostAlloc);
    };
    let Ok(rails) = discover_roce_rails(None) else {
        return Ok(RdmaAllocKind::CuMemHostAlloc);
    };
    let Some(first_rail) = rails.first() else {
        return Ok(RdmaAllocKind::CuMemHostAlloc);
    };
    let rail = RdmaRail::open(&lib, first_rail)?;

    const PROBE_BYTES: usize = 64 * 1024;
    let cuda_buf = HostMappedBuffer::alloc_zeroed(ctx, PROBE_BYTES)?;
    let mr = unsafe {
        rail.inner
            .lib
            .reg_mr_raw(rail.inner.pd, cuda_buf.host_ptr() as *mut c_void, PROBE_BYTES)
    };
    if !mr.is_null() {
        let _ = unsafe { (rail.inner.lib.dereg_mr)(mr) };
        eprintln!("[rdma] RDMA UMA reg: cuMemHostAlloc");
        return Ok(RdmaAllocKind::CuMemHostAlloc);
    }

    let cuda_err = std::io::Error::last_os_error();
    let mmap_buf = MmapRegisteredBuf::alloc_zeroed(ctx, PROBE_BYTES)?;
    let mr2 = unsafe {
        rail.inner
            .lib
            .reg_mr_raw(rail.inner.pd, mmap_buf.host_ptr as *mut c_void, PROBE_BYTES)
    };
    if !mr2.is_null() {
        let _ = unsafe { (rail.inner.lib.dereg_mr)(mr2) };
        eprintln!(
            "[rdma] RDMA UMA reg: mmap+cuMemHostRegister (cuMemHostAlloc rejected by ibv_reg_mr: {cuda_err})"
        );
        return Ok(RdmaAllocKind::MmapRegistered);
    }
    let mmap_err = std::io::Error::last_os_error();
    bail!(
        "ibv_reg_mr failed on both cuMemHostAlloc ({cuda_err}) and mmap+cuMemHostRegister ({mmap_err})"
    )
}

impl RdmaHostBuffer {
    /// Allocates a zeroed, cached, GPU-mapped buffer using the process-verified RDMA UMA kind.
    pub fn alloc_zeroed(ctx: &Context, len: usize) -> Result<Self> {
        let kind = RESOLVED_ALLOC_KIND
            .get_or_init(|| probe_uma_alloc_kind(ctx).map_err(|e| format!("{e:#}")))
            .as_ref()
            .copied()
            .map_err(|e| anyhow!("{e}"))?;
        Self::alloc_zeroed_with_kind(ctx, len, kind)
    }

    /// Allocates a zeroed buffer with an explicit [`RdmaAllocKind`] (useful for testing both paths).
    pub fn alloc_zeroed_with_kind(
        ctx: &Context,
        len: usize,
        kind: RdmaAllocKind,
    ) -> Result<Self> {
        let inner = match kind {
            RdmaAllocKind::CuMemHostAlloc => {
                RdmaBufInner::Cuda(HostMappedBuffer::alloc_zeroed(ctx, len)?)
            }
            RdmaAllocKind::MmapRegistered => {
                RdmaBufInner::Mmap(MmapRegisteredBuf::alloc_zeroed(ctx, len)?)
            }
        };
        Ok(Self { inner })
    }

    pub fn host_ptr(&self) -> *mut u8 {
        match &self.inner {
            RdmaBufInner::Cuda(b) => b.host_ptr(),
            RdmaBufInner::Mmap(b) => b.host_ptr,
        }
    }

    pub fn dev_ptr(&self) -> u64 {
        match &self.inner {
            RdmaBufInner::Cuda(b) => b.ptr(),
            RdmaBufInner::Mmap(b) => b.dev_ptr,
        }
    }

    pub fn len(&self) -> usize {
        match &self.inner {
            RdmaBufInner::Cuda(b) => b.len(),
            RdmaBufInner::Mmap(b) => b.len,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn alloc_kind(&self) -> RdmaAllocKind {
        match &self.inner {
            RdmaBufInner::Cuda(_) => RdmaAllocKind::CuMemHostAlloc,
            RdmaBufInner::Mmap(_) => RdmaAllocKind::MmapRegistered,
        }
    }

    pub fn host_slice(&self) -> &[u8] {
        let len = self.len();
        if len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.host_ptr() as *const u8, len) }
        }
    }

    pub fn host_slice_mut(&mut self) -> &mut [u8] {
        let len = self.len();
        if len == 0 {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.host_ptr(), len) }
        }
    }

    pub fn zero(&mut self) {
        self.host_slice_mut().fill(0);
    }
}

// ============================================================================
// Wire-serializable QP / MR descriptors
// ============================================================================

/// Serializable QP endpoint descriptor exchanged over TCP during RC QP bring-up.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RdmaQpInfo {
    pub qpn: u32,
    pub psn: u32,
    pub lid: u16,
    pub gid: [u8; 16],
    pub gid_index: u8,
    /// Active RoCEv2 payload MTU in bytes (`256 | 512 | 1024 | 2048 | 4096`).
    pub active_mtu: u32,
}

/// Serializable remote Memory Region descriptor `(vaddr, rkey, len)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RdmaMrInfo {
    pub addr: u64,
    pub rkey: u32,
    pub len: u64,
}

/// One RDMA_WRITE work request for [`RdmaRail::post_write_chain`].
#[derive(Clone, Copy, Debug)]
pub struct RdmaWriteOp {
    pub local_addr: u64,
    pub lkey: u32,
    pub len: u32,
    pub remote_addr: u64,
    pub rkey: u32,
    pub wr_id: u64,
    pub inline: bool,
    pub signaled: bool,
}

/// Work completion returned by [`RdmaRail::poll_cq`] / [`RdmaRail::wait_cq_one`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RdmaWc {
    pub wr_id: u64,
    pub status: u32,
    pub opcode: u32,
    pub vendor_err: u32,
    pub byte_len: u32,
}

impl RdmaWc {
    #[inline]
    pub fn is_ok(&self) -> bool {
        self.status == IBV_WC_SUCCESS
    }
}

// ============================================================================
// RdmaRail, RdmaMr, RdmaQp
// ============================================================================

struct RailInner {
    lib: Arc<IbvLib>,
    ctx: *mut IbvContext,
    pd: *mut IbvPd,
    info: RdmaRailInfo,
    lid: u16,
    post_send: FnPostSend,
    poll_cq: FnPollCq,
}

unsafe impl Send for RailInner {}
unsafe impl Sync for RailInner {}

impl Drop for RailInner {
    fn drop(&mut self) {
        if !self.pd.is_null() {
            let _ = unsafe { (self.lib.dealloc_pd)(self.pd) };
        }
        if !self.ctx.is_null() {
            let _ = unsafe { (self.lib.close_device)(self.ctx) };
        }
    }
}

/// Registered RDMA memory region (`ibv_mr`).
///
/// The backing [`RdmaHostBuffer`] must outlive this `RdmaMr`.
pub struct RdmaMr {
    mr: *mut IbvMr,
    addr: u64,
    len: usize,
    lkey: u32,
    rkey: u32,
    rail: Arc<RailInner>,
}

unsafe impl Send for RdmaMr {}
unsafe impl Sync for RdmaMr {}

impl RdmaMr {
    #[inline]
    pub fn lkey(&self) -> u32 {
        self.lkey
    }

    #[inline]
    pub fn rkey(&self) -> u32 {
        self.rkey
    }

    #[inline]
    pub fn addr(&self) -> u64 {
        self.addr
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn remote_info(&self) -> RdmaMrInfo {
        RdmaMrInfo {
            addr: self.addr,
            rkey: self.rkey,
            len: self.len as u64,
        }
    }
}

impl Drop for RdmaMr {
    fn drop(&mut self) {
        if !self.mr.is_null() {
            let _ = unsafe { (self.rail.lib.dereg_mr)(self.mr) };
        }
    }
}

/// Reliable Connected (RC) Queue Pair + dedicated Completion Queue on an [`RdmaRail`].
///
/// Safe to move across threads (`Send`). Concurrent `post_send`/`poll_cq` calls on the same
/// `RdmaQp` require external synchronization.
pub struct RdmaQp {
    qp: *mut IbvQp,
    cq: *mut IbvCq,
    qpn: u32,
    local_psn: u32,
    max_inline: u32,
    rail: Arc<RailInner>,
}

unsafe impl Send for RdmaQp {}
unsafe impl Sync for RdmaQp {}

impl RdmaQp {
    #[inline]
    pub fn qpn(&self) -> u32 {
        self.qpn
    }

    #[inline]
    pub fn max_inline(&self) -> u32 {
        self.max_inline
    }

    pub fn local_info(&self) -> RdmaQpInfo {
        RdmaQpInfo {
            qpn: self.qpn,
            psn: self.local_psn,
            lid: self.rail.lid,
            gid: self.rail.info.gid,
            gid_index: self.rail.info.gid_index,
            active_mtu: self.rail.info.active_mtu,
        }
    }
}

impl Drop for RdmaQp {
    fn drop(&mut self) {
        if !self.qp.is_null() {
            let _ = unsafe { (self.rail.lib.destroy_qp)(self.qp) };
        }
        if !self.cq.is_null() {
            let _ = unsafe { (self.rail.lib.destroy_cq)(self.cq) };
        }
    }
}

static PSN_COUNTER: AtomicU32 = AtomicU32::new(0x13579B);

/// Open RDMA HCA context + Protection Domain bound to one RoCEv2 rail.
#[derive(Clone)]
pub struct RdmaRail {
    inner: Arc<RailInner>,
}

impl RdmaRail {
    /// Opens the RDMA device identified by `info`, allocates a Protection Domain, and verifies
    /// port state, active MTU, and GID via `libibverbs`.
    pub fn open(lib: &Arc<IbvLib>, info: &RdmaRailInfo) -> Result<Self> {
        let mut num_devs: c_int = 0;
        let dev_list = unsafe { (lib.get_device_list)(&mut num_devs) };
        if dev_list.is_null() || num_devs <= 0 {
            if !dev_list.is_null() {
                unsafe { (lib.free_device_list)(dev_list) };
            }
            bail!("ibv_get_device_list returned no RDMA devices");
        }

        let mut target_dev: *mut IbvDevice = std::ptr::null_mut();
        for i in 0..(num_devs as usize) {
            let dev = unsafe { *dev_list.add(i) };
            if dev.is_null() {
                continue;
            }
            let name_ptr = unsafe { (lib.get_device_name)(dev) };
            if name_ptr.is_null() {
                continue;
            }
            let name = unsafe { CStr::from_ptr(name_ptr) }.to_string_lossy();
            if name == info.dev_name {
                target_dev = dev;
                break;
            }
        }

        if target_dev.is_null() {
            unsafe { (lib.free_device_list)(dev_list) };
            bail!("RDMA device `{}` not found by libibverbs", info.dev_name);
        }

        let ctx = unsafe { (lib.open_device)(target_dev) };
        unsafe { (lib.free_device_list)(dev_list) };
        if ctx.is_null() {
            let err = std::io::Error::last_os_error();
            bail!("ibv_open_device(`{}`) failed: {err}", info.dev_name);
        }

        let pd = unsafe { (lib.alloc_pd)(ctx) };
        if pd.is_null() {
            let err = std::io::Error::last_os_error();
            let _ = unsafe { (lib.close_device)(ctx) };
            bail!("ibv_alloc_pd(`{}`) failed: {err}", info.dev_name);
        }

        let mut port_attr: IbvPortAttr = unsafe { std::mem::zeroed() };
        let rc = unsafe { (lib.query_port)(ctx, info.port_num, &mut port_attr) };
        if rc != 0 {
            let _ = unsafe { (lib.dealloc_pd)(pd) };
            let _ = unsafe { (lib.close_device)(ctx) };
            bail!(
                "ibv_query_port(`{}`, port={}) failed with rc={rc}",
                info.dev_name,
                info.port_num
            );
        }
        if port_attr.state != IBV_PORT_ACTIVE {
            let _ = unsafe { (lib.dealloc_pd)(pd) };
            let _ = unsafe { (lib.close_device)(ctx) };
            bail!(
                "RDMA port `{}`:{} is not ACTIVE (state={})",
                info.dev_name,
                info.port_num,
                port_attr.state
            );
        }

        let mut gid = [0u8; 16];
        let rc = unsafe { (lib.query_gid)(ctx, info.port_num, info.gid_index as c_int, &mut gid) };
        if rc != 0 || gid == [0u8; 16] {
            let _ = unsafe { (lib.dealloc_pd)(pd) };
            let _ = unsafe { (lib.close_device)(ctx) };
            bail!(
                "ibv_query_gid(`{}`, port={}, idx={}) failed or returned zero GID (rc={rc})",
                info.dev_name,
                info.port_num,
                info.gid_index
            );
        }

        let post_send_ptr = unsafe { (*ctx).ops.fns[IBV_OPS_POST_SEND_IDX] };
        let poll_cq_ptr = unsafe { (*ctx).ops.fns[IBV_OPS_POLL_CQ_IDX] };
        if post_send_ptr.is_null() || poll_cq_ptr.is_null() {
            let _ = unsafe { (lib.dealloc_pd)(pd) };
            let _ = unsafe { (lib.close_device)(ctx) };
            bail!("RDMA device `{}` has null post_send/poll_cq ops", info.dev_name);
        }
        let post_send: FnPostSend = unsafe { std::mem::transmute(post_send_ptr) };
        let poll_cq: FnPollCq = unsafe { std::mem::transmute(poll_cq_ptr) };

        let mut resolved_info = info.clone();
        resolved_info.gid = gid;
        resolved_info.active_mtu = ibv_mtu_to_bytes(port_attr.active_mtu);

        Ok(Self {
            inner: Arc::new(RailInner {
                lib: Arc::clone(lib),
                ctx,
                pd,
                info: resolved_info,
                lid: port_attr.lid,
                post_send,
                poll_cq,
            }),
        })
    }

    pub fn info(&self) -> &RdmaRailInfo {
        &self.inner.info
    }

    /// Registers an [`RdmaHostBuffer`] for `LOCAL_WRITE | REMOTE_WRITE | REMOTE_READ`.
    pub fn reg_mr(&self, buf: &RdmaHostBuffer) -> Result<RdmaMr> {
        let len = buf.len().max(256);
        let addr = buf.host_ptr();
        let mr = unsafe {
            self.inner
                .lib
                .reg_mr_raw(self.inner.pd, addr as *mut c_void, len)
        };
        if mr.is_null() {
            let err = std::io::Error::last_os_error();
            bail!(
                "ibv_reg_mr failed on `{}` (len={len}, kind={:?}): {err}",
                self.inner.info.dev_name,
                buf.alloc_kind()
            );
        }
        let (lkey, rkey) = unsafe { ((*mr).lkey, (*mr).rkey) };
        Ok(RdmaMr {
            mr,
            addr: addr as u64,
            len: buf.len(),
            lkey,
            rkey,
            rail: Arc::clone(&self.inner),
        })
    }

    /// Creates a Reliable Connected (RC) QP + dedicated CQ with selective signaling.
    pub fn create_qp(&self, send_depth: u32, max_inline: u32) -> Result<RdmaQp> {
        let sq_depth = send_depth.max(16);
        let cq_depth = (sq_depth.saturating_mul(2)).max(256) as c_int;
        let cq = unsafe {
            (self.inner.lib.create_cq)(
                self.inner.ctx,
                cq_depth,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                0,
            )
        };
        if cq.is_null() {
            let err = std::io::Error::last_os_error();
            bail!(
                "ibv_create_cq failed on `{}` (depth={cq_depth}): {err}",
                self.inner.info.dev_name
            );
        }

        let mut init_attr = IbvQpInitAttr {
            qp_context: std::ptr::null_mut(),
            send_cq: cq,
            recv_cq: cq,
            srq: std::ptr::null_mut(),
            cap: IbvQpCap {
                max_send_wr: sq_depth,
                max_recv_wr: 16,
                max_send_sge: 2,
                max_recv_sge: 1,
                max_inline_data: max_inline.max(8),
            },
            qp_type: IBV_QPT_RC,
            sq_sig_all: 0,
            _pad: 0,
        };
        let qp = unsafe { (self.inner.lib.create_qp)(self.inner.pd, &mut init_attr) };
        if qp.is_null() {
            let err = std::io::Error::last_os_error();
            let _ = unsafe { (self.inner.lib.destroy_cq)(cq) };
            bail!(
                "ibv_create_qp failed on `{}` (send_depth={sq_depth}, max_inline={}): {err}",
                self.inner.info.dev_name,
                max_inline.max(8)
            );
        }

        let qpn = unsafe { (*qp).qp_num };
        let psn = (PSN_COUNTER.fetch_add(1, Ordering::Relaxed) ^ qpn) & 0x00FF_FFFF;
        let granted_inline = init_attr.cap.max_inline_data;

        Ok(RdmaQp {
            qp,
            cq,
            qpn,
            local_psn: psn,
            max_inline: granted_inline,
            rail: Arc::clone(&self.inner),
        })
    }

    /// Transitions `qp` through `RESET -> INIT -> RTR -> RTS` bound to `peer`.
    pub fn connect_qp(&self, qp: &RdmaQp, peer: &RdmaQpInfo) -> Result<()> {
        // 1) RESET -> INIT
        let mut init_attr = IbvQpAttr {
            qp_state: IBV_QPS_INIT,
            pkey_index: 0,
            port_num: self.inner.info.port_num,
            qp_access_flags: IBV_ACCESS_LOCAL_WRITE
                | IBV_ACCESS_REMOTE_WRITE
                | IBV_ACCESS_REMOTE_READ,
            ..Default::default()
        };
        let init_mask = IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS;
        let rc = unsafe { (self.inner.lib.modify_qp)(qp.qp, &mut init_attr, init_mask) };
        if rc != 0 {
            bail!(
                "ibv_modify_qp(INIT) failed on `{}` qpn={}: rc={rc} ({})",
                self.inner.info.dev_name,
                qp.qpn,
                std::io::Error::from_raw_os_error(rc)
            );
        }

        // 2) INIT -> RTR
        let eff_mtu = self.inner.info.active_mtu.min(peer.active_mtu);
        let tc = std::env::var("LUNATIC_RDMA_TC")
            .ok()
            .and_then(|s| s.trim().parse::<u8>().ok())
            .unwrap_or(0);
        let mut rtr_attr = IbvQpAttr {
            qp_state: IBV_QPS_RTR,
            path_mtu: bytes_to_ibv_mtu(eff_mtu),
            dest_qp_num: peer.qpn,
            rq_psn: peer.psn & 0x00FF_FFFF,
            max_dest_rd_atomic: 1,
            min_rnr_timer: 12,
            ah_attr: IbvAhAttr {
                grh: IbvGlobalRoute {
                    dgid: peer.gid,
                    flow_label: 0,
                    sgid_index: self.inner.info.gid_index,
                    hop_limit: 64,
                    traffic_class: tc,
                    _pad: 0,
                },
                dlid: peer.lid,
                sl: 0,
                src_path_bits: 0,
                static_rate: 0,
                is_global: 1,
                port_num: self.inner.info.port_num,
                _pad: 0,
            },
            ..Default::default()
        };
        let rtr_mask = IBV_QP_STATE
            | IBV_QP_AV
            | IBV_QP_PATH_MTU
            | IBV_QP_DEST_QPN
            | IBV_QP_RQ_PSN
            | IBV_QP_MAX_DEST_RD_ATOMIC
            | IBV_QP_MIN_RNR_TIMER;
        let rc = unsafe { (self.inner.lib.modify_qp)(qp.qp, &mut rtr_attr, rtr_mask) };
        if rc != 0 {
            bail!(
                "ibv_modify_qp(RTR) failed on `{}` qpn={} -> peer qpn={}: rc={rc} ({})",
                self.inner.info.dev_name,
                qp.qpn,
                peer.qpn,
                std::io::Error::from_raw_os_error(rc)
            );
        }

        // 3) RTR -> RTS
        let mut rts_attr = IbvQpAttr {
            qp_state: IBV_QPS_RTS,
            timeout: 14,
            retry_cnt: 7,
            rnr_retry: 7,
            sq_psn: qp.local_psn & 0x00FF_FFFF,
            max_rd_atomic: 1,
            ..Default::default()
        };
        let rts_mask = IBV_QP_STATE
            | IBV_QP_TIMEOUT
            | IBV_QP_RETRY_CNT
            | IBV_QP_RNR_RETRY
            | IBV_QP_SQ_PSN
            | IBV_QP_MAX_QP_RD_ATOMIC;
        let rc = unsafe { (self.inner.lib.modify_qp)(qp.qp, &mut rts_attr, rts_mask) };
        if rc != 0 {
            bail!(
                "ibv_modify_qp(RTS) failed on `{}` qpn={}: rc={rc} ({})",
                self.inner.info.dev_name,
                qp.qpn,
                std::io::Error::from_raw_os_error(rc)
            );
        }

        Ok(())
    }

    /// Posts a linked chain of up to [`MAX_CHAIN_WRS`] `IBV_WR_RDMA_WRITE` work requests in a
    /// single `ibv_post_send` doorbell with zero heap allocation.
    pub fn post_write_chain(&self, qp: &RdmaQp, ops: &[RdmaWriteOp]) -> Result<()> {
        if ops.is_empty() {
            return Ok(());
        }
        if ops.len() > MAX_CHAIN_WRS {
            bail!(
                "post_write_chain length {} exceeds MAX_CHAIN_WRS ({MAX_CHAIN_WRS})",
                ops.len()
            );
        }

        let mut sges = [IbvSge::default(); MAX_CHAIN_WRS];
        let mut wrs = [IbvSendWr::default(); MAX_CHAIN_WRS];
        let max_inline = qp.max_inline;

        for (i, op) in ops.iter().enumerate() {
            let mut flags = 0u32;
            if op.signaled {
                flags |= IBV_SEND_SIGNALED;
            }
            if op.inline && op.len > 0 {
                if op.len <= max_inline {
                    flags |= IBV_SEND_INLINE;
                } else if op.lkey == 0 {
                    bail!(
                        "RDMA inline write of {} B exceeds QP max_inline ({max_inline}) without an MR lkey",
                        op.len
                    );
                }
            }
            sges[i] = IbvSge {
                addr: op.local_addr,
                length: op.len,
                lkey: op.lkey,
            };
            wrs[i] = IbvSendWr {
                wr_id: op.wr_id,
                next: std::ptr::null_mut(),
                sg_list: if op.len == 0 {
                    std::ptr::null_mut()
                } else {
                    &mut sges[i] as *mut IbvSge
                },
                num_sge: if op.len == 0 { 0 } else { 1 },
                opcode: IBV_WR_RDMA_WRITE,
                send_flags: flags,
                imm_data: 0,
                rdma_remote_addr: op.remote_addr,
                rdma_rkey: op.rkey,
                _tail_pad: [0u32; 19],
            };
        }

        for i in 0..(ops.len() - 1) {
            wrs[i].next = &mut wrs[i + 1] as *mut IbvSendWr;
        }

        let mut bad_wr: *mut IbvSendWr = std::ptr::null_mut();
        let rc = unsafe { (self.inner.post_send)(qp.qp, &mut wrs[0], &mut bad_wr) };
        if rc != 0 {
            let bad_id = if bad_wr.is_null() {
                None
            } else {
                Some(unsafe { (*bad_wr).wr_id })
            };
            bail!(
                "ibv_post_send failed on `{}` qpn={}: rc={rc} ({}), bad_wr_id={bad_id:?}",
                self.inner.info.dev_name,
                qp.qpn,
                std::io::Error::from_raw_os_error(rc)
            );
        }
        Ok(())
    }

    /// Posts a linked 2-WR `IBV_WR_RDMA_WRITE` in a single doorbell:
    /// 1. Payload `[local_addr .. +len]` -> `remote_addr` (`IBV_SEND_INLINE` when `len <= qp.max_inline()`).
    /// 2. 8-byte inline `flag_val` -> `remote_flag_addr` (optional `IBV_SEND_SIGNALED`).
    ///
    /// When `len == 0`, posts only the 8-byte inline flag write.
    #[allow(clippy::too_many_arguments)]
    pub fn post_write_with_flag(
        &self,
        qp: &RdmaQp,
        local_addr: u64,
        lkey: u32,
        len: u32,
        remote_addr: u64,
        rkey: u32,
        flag_val: u64,
        remote_flag_addr: u64,
        remote_flag_rkey: u32,
        wr_id: u64,
        signaled: bool,
    ) -> Result<()> {
        let flag_op = RdmaWriteOp {
            local_addr: &flag_val as *const u64 as u64,
            lkey: 0,
            len: std::mem::size_of::<u64>() as u32,
            remote_addr: remote_flag_addr,
            rkey: remote_flag_rkey,
            wr_id,
            inline: true,
            signaled,
        };
        if len == 0 {
            return self.post_write_chain(qp, &[flag_op]);
        }
        let payload_op = RdmaWriteOp {
            local_addr,
            lkey,
            len,
            remote_addr,
            rkey,
            wr_id,
            inline: len <= qp.max_inline,
            signaled: false,
        };
        self.post_write_chain(qp, &[payload_op, flag_op])
    }

    /// Posts a single signaled `IBV_WR_RDMA_WRITE` work request.
    #[allow(clippy::too_many_arguments)]
    pub fn post_rdma_write_signaled(
        &self,
        qp: &RdmaQp,
        local_addr: u64,
        lkey: u32,
        len: u32,
        remote_addr: u64,
        rkey: u32,
        wr_id: u64,
        inline: bool,
    ) -> Result<()> {
        self.post_write_chain(
            qp,
            &[RdmaWriteOp {
                local_addr,
                lkey,
                len,
                remote_addr,
                rkey,
                wr_id,
                inline,
                signaled: true,
            }],
        )
    }

    /// Non-blocking CQ poll. Returns the number of completions written into `out` (`0..=out.len()`).
    #[inline]
    pub fn poll_cq(&self, qp: &RdmaQp, out: &mut [RdmaWc]) -> Result<usize> {
        if out.is_empty() {
            return Ok(0);
        }
        const STACK_MAX: usize = 32;
        let cap = out.len().min(STACK_MAX);
        let mut raw = [IbvWcRaw::default(); STACK_MAX];
        let n = unsafe { (self.inner.poll_cq)(qp.cq, cap as c_int, raw.as_mut_ptr()) };
        if n < 0 {
            bail!(
                "ibv_poll_cq failed on `{}` qpn={}: rc={n}",
                self.inner.info.dev_name,
                qp.qpn
            );
        }
        let count = n as usize;
        for i in 0..count {
            out[i] = RdmaWc {
                wr_id: raw[i].wr_id,
                status: raw[i].status,
                opcode: raw[i].opcode,
                vendor_err: raw[i].vendor_err,
                byte_len: raw[i].byte_len,
            };
        }
        Ok(count)
    }

    /// Non-blocking CQ drain that checks every reaped completion for `IBV_WC_SUCCESS`.
    #[inline]
    pub fn poll_cq_drain(&self, qp: &RdmaQp) -> Result<usize> {
        let mut wcs = [RdmaWc::default(); 16];
        let n = self.poll_cq(qp, &mut wcs)?;
        for wc in &wcs[..n] {
            if !wc.is_ok() {
                bail!(
                    "RDMA completion error on `{}` qpn={}: wr_id={} status={} vendor_err=0x{:x}",
                    self.inner.info.dev_name,
                    qp.qpn,
                    wc.wr_id,
                    wc.status,
                    wc.vendor_err
                );
            }
        }
        Ok(n)
    }

    /// Busy-polls the QP's CQ until one completion arrives or `timeout` elapses, verifying
    /// `IBV_WC_SUCCESS`.
    pub fn wait_cq_one(&self, qp: &RdmaQp, timeout: Duration) -> Result<RdmaWc> {
        let deadline = Instant::now() + timeout;
        let mut wc = [RdmaWc::default(); 1];
        loop {
            let n = self.poll_cq(qp, &mut wc)?;
            if n > 0 {
                let c = wc[0];
                if !c.is_ok() {
                    bail!(
                        "RDMA WC error on `{}` qpn={}: wr_id={} status={} vendor_err=0x{:x}",
                        self.inner.info.dev_name,
                        qp.qpn,
                        c.wr_id,
                        c.status,
                        c.vendor_err
                    );
                }
                return Ok(c);
            }
            if Instant::now() >= deadline {
                bail!(
                    "RDMA CQ wait timed out after {:?} on `{}` qpn={}",
                    timeout,
                    self.inner.info.dev_name,
                    qp.qpn
                );
            }
            std::hint::spin_loop();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    #[test]
    fn ibv_abi_offsets_and_sizes() {
        assert_eq!(size_of::<IbvContext>(), 336);
        assert_eq!(offset_of!(IbvContext, device), 0);
        assert_eq!(offset_of!(IbvContext, ops), 8);
        assert_eq!(offset_of!(IbvContext, cmd_fd), 264);
        assert_eq!(offset_of!(IbvContext, abi_compat), 328);
        assert_eq!(size_of::<IbvContextOps>(), 256);
        assert_eq!(IBV_OPS_POLL_CQ_IDX * size_of::<usize>(), 88);
        assert_eq!(IBV_OPS_POST_SEND_IDX * size_of::<usize>(), 200);

        assert_eq!(size_of::<IbvMr>(), 48);
        assert_eq!(offset_of!(IbvMr, addr), 16);
        assert_eq!(offset_of!(IbvMr, length), 24);
        assert_eq!(offset_of!(IbvMr, handle), 32);
        assert_eq!(offset_of!(IbvMr, lkey), 36);
        assert_eq!(offset_of!(IbvMr, rkey), 40);

        assert_eq!(offset_of!(IbvCq, context), 0);
        assert_eq!(offset_of!(IbvQp, qp_num), 52);

        assert_eq!(size_of::<IbvPortAttr>(), 56);
        assert_eq!(offset_of!(IbvPortAttr, state), 0);
        assert_eq!(offset_of!(IbvPortAttr, active_mtu), 8);
        assert_eq!(offset_of!(IbvPortAttr, lid), 34);
        assert_eq!(offset_of!(IbvPortAttr, link_layer), 46);

        assert_eq!(size_of::<IbvQpCap>(), 20);
        assert_eq!(size_of::<IbvQpInitAttr>(), 64);
        assert_eq!(offset_of!(IbvQpInitAttr, cap), 32);
        assert_eq!(offset_of!(IbvQpInitAttr, qp_type), 52);
        assert_eq!(offset_of!(IbvQpInitAttr, sq_sig_all), 56);

        assert_eq!(size_of::<IbvGlobalRoute>(), 24);
        assert_eq!(size_of::<IbvAhAttr>(), 32);
        assert_eq!(offset_of!(IbvAhAttr, is_global), 29);
        assert_eq!(offset_of!(IbvAhAttr, port_num), 30);

        assert_eq!(size_of::<IbvQpAttr>(), 144);
        assert_eq!(offset_of!(IbvQpAttr, ah_attr), 56);
        assert_eq!(offset_of!(IbvQpAttr, pkey_index), 120);
        assert_eq!(offset_of!(IbvQpAttr, min_rnr_timer), 128);
        assert_eq!(offset_of!(IbvQpAttr, port_num), 129);
        assert_eq!(offset_of!(IbvQpAttr, timeout), 130);
        assert_eq!(offset_of!(IbvQpAttr, retry_cnt), 131);
        assert_eq!(offset_of!(IbvQpAttr, rnr_retry), 132);
        assert_eq!(offset_of!(IbvQpAttr, rate_limit), 136);

        assert_eq!(size_of::<IbvSge>(), 16);
        assert_eq!(size_of::<IbvSendWr>(), 128);
        assert_eq!(offset_of!(IbvSendWr, wr_id), 0);
        assert_eq!(offset_of!(IbvSendWr, next), 8);
        assert_eq!(offset_of!(IbvSendWr, sg_list), 16);
        assert_eq!(offset_of!(IbvSendWr, num_sge), 24);
        assert_eq!(offset_of!(IbvSendWr, opcode), 28);
        assert_eq!(offset_of!(IbvSendWr, send_flags), 32);
        assert_eq!(offset_of!(IbvSendWr, rdma_remote_addr), 40);
        assert_eq!(offset_of!(IbvSendWr, rdma_rkey), 48);

        assert_eq!(size_of::<IbvWcRaw>(), 48);
        assert_eq!(offset_of!(IbvWcRaw, wr_id), 0);
        assert_eq!(offset_of!(IbvWcRaw, status), 8);
        assert_eq!(offset_of!(IbvWcRaw, opcode), 12);
        assert_eq!(offset_of!(IbvWcRaw, vendor_err), 16);
        assert_eq!(offset_of!(IbvWcRaw, byte_len), 20);
    }

    #[test]
    fn parse_ipv4_mapped_gid_and_mtu_helpers() {
        let g = parse_gid_str("0000:0000:0000:0000:0000:ffff:c0a8:640a").unwrap();
        assert_eq!(gid_to_ipv4(&g), Some(Ipv4Addr::new(192, 168, 100, 10)));
        let ll = parse_gid_str("fe80:0000:0000:0000:4ebb:47ff:fe29:7d3c").unwrap();
        assert_eq!(gid_to_ipv4(&ll), None);
        assert_eq!(netdev_mtu_to_roce_mtu(1500), 1024);
        assert_eq!(netdev_mtu_to_roce_mtu(4200), 4096);
        assert_eq!(netdev_mtu_to_roce_mtu(9000), 4096);
        assert_eq!(bytes_to_ibv_mtu(1024), IBV_MTU_1024);
        assert_eq!(bytes_to_ibv_mtu(4096), IBV_MTU_4096);
        assert_eq!(ibv_mtu_to_bytes(IBV_MTU_1024), 1024);
        assert_eq!(ibv_mtu_to_bytes(IBV_MTU_4096), 4096);
    }

    #[test]
    fn discover_roce_rails_synthetic_sysfs() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let ib_root = tmp.path().join("infiniband");
        let net_root = tmp.path().join("net");

        let add_port = |dev: &str,
                        state: &str,
                        link: &str,
                        gids: &[(u8, &str, &str, &str)],
                        mtu: Option<(&str, u32)>|
         -> Result<()> {
            let pdir = ib_root.join(dev).join("ports").join("1");
            std::fs::create_dir_all(pdir.join("gids"))?;
            std::fs::create_dir_all(pdir.join("gid_attrs/types"))?;
            std::fs::create_dir_all(pdir.join("gid_attrs/ndevs"))?;
            std::fs::write(pdir.join("state"), state)?;
            std::fs::write(pdir.join("link_layer"), link)?;
            for &(idx, gid, gtype, ndev) in gids {
                std::fs::write(pdir.join("gids").join(idx.to_string()), gid)?;
                std::fs::write(pdir.join("gid_attrs/types").join(idx.to_string()), gtype)?;
                std::fs::write(pdir.join("gid_attrs/ndevs").join(idx.to_string()), ndev)?;
            }
            if let Some((ndev, m)) = mtu {
                let ndir = net_root.join(ndev);
                std::fs::create_dir_all(&ndir)?;
                std::fs::write(ndir.join("mtu"), format!("{m}\n"))?;
            }
            Ok(())
        };

        // Inactive ports (must be filtered out)
        add_port(
            "rocep1s0f0",
            "1: DOWN\n",
            "Ethernet\n",
            &[(3, "0000:0000:0000:0000:0000:ffff:c0a8:6401\n", "RoCE v2\n", "enp1s0f0np0\n")],
            Some(("enp1s0f0np0", 1500)),
        )?;
        add_port(
            "roceP2p1s0f0",
            "1: DOWN\n",
            "Ethernet\n",
            &[(1, "fe80:0000:0000:0000:4ebb:47ff:fe29:7d3f\n", "RoCE v2\n", "enP2p1s0f0np0\n")],
            Some(("enP2p1s0f0np0", 1500)),
        )?;
        // Non-Ethernet active InfiniBand port (must be filtered out)
        add_port(
            "mlx5_ib_only",
            "4: ACTIVE\n",
            "InfiniBand\n",
            &[(0, "0000:0000:0000:0000:0000:ffff:c0a8:630a\n", "RoCE v2\n", "ib0\n")],
            Some(("ib0", 4096)),
        )?;
        // Active RoCEv2 rails (note ASCII 'P' < 'p', so stable IPv4 sort puts rocep1s0f1 first)
        add_port(
            "roceP2p1s0f1",
            "4: ACTIVE\n",
            "Ethernet\n",
            &[
                (0, "fe80:0000:0000:0000:4ebb:47ff:fe29:7d40\n", "IB/RoCE v1\n", "enP2p1s0f1np1\n"),
                (1, "fe80:0000:0000:0000:4ebb:47ff:fe29:7d40\n", "RoCE v2\n", "enP2p1s0f1np1\n"),
                (2, "0000:0000:0000:0000:0000:ffff:c0a8:650a\n", "IB/RoCE v1\n", "enP2p1s0f1np1\n"),
                (3, "0000:0000:0000:0000:0000:ffff:c0a8:650a\n", "RoCE v2\n", "enP2p1s0f1np1\n"),
            ],
            Some(("enP2p1s0f1np1", 1500)),
        )?;
        add_port(
            "rocep1s0f1",
            "4: ACTIVE\n",
            "Ethernet\n",
            &[
                (0, "fe80:0000:0000:0000:4ebb:47ff:fe29:7d3c\n", "IB/RoCE v1\n", "enp1s0f1np1\n"),
                (1, "fe80:0000:0000:0000:4ebb:47ff:fe29:7d3c\n", "RoCE v2\n", "enp1s0f1np1\n"),
                (2, "0000:0000:0000:0000:0000:ffff:c0a8:640a\n", "IB/RoCE v1\n", "enp1s0f1np1\n"),
                (3, "0000:0000:0000:0000:0000:ffff:c0a8:640a\n", "RoCE v2\n", "enp1s0f1np1\n"),
            ],
            Some(("enp1s0f1np1", 4200)),
        )?;

        // 1) Default discovery filters inactive & InfiniBand ports and orders deterministically
        let rails = discover_roce_rails_in(&ib_root, &net_root, None, None, None)?;
        assert_eq!(rails.len(), 2);
        assert_eq!(rails[0].dev_name, "rocep1s0f1");
        assert_eq!(rails[0].gid_index, 3);
        assert_eq!(rails[0].ipv4, Some(Ipv4Addr::new(192, 168, 100, 10)));
        assert_eq!(rails[0].active_mtu, 4096);
        assert_eq!(rails[0].netdev, "enp1s0f1np1");
        assert_eq!(rails[1].dev_name, "roceP2p1s0f1");
        assert_eq!(rails[1].gid_index, 3);
        assert_eq!(rails[1].ipv4, Some(Ipv4Addr::new(192, 168, 101, 10)));
        assert_eq!(rails[1].active_mtu, 1024);

        // 2) peer_ip /24 subnet preference
        let r101 = discover_roce_rails_in(
            &ib_root,
            &net_root,
            Some(Ipv4Addr::new(192, 168, 101, 11)),
            None,
            None,
        )?;
        assert_eq!(r101[0].dev_name, "roceP2p1s0f1");
        assert_eq!(r101[1].dev_name, "rocep1s0f1");

        let r100 = discover_roce_rails_in(
            &ib_root,
            &net_root,
            Some(Ipv4Addr::new(192, 168, 100, 11)),
            None,
            None,
        )?;
        assert_eq!(r100[0].dev_name, "rocep1s0f1");
        assert_eq!(r100[1].dev_name, "roceP2p1s0f1");

        // 3) LUNATIC_RDMA_DEVS override preserves requested order and rejects inactive devices
        let r_rev = discover_roce_rails_in(
            &ib_root,
            &net_root,
            None,
            Some("roceP2p1s0f1, rocep1s0f1"),
            None,
        )?;
        assert_eq!(r_rev.len(), 2);
        assert_eq!(r_rev[0].dev_name, "roceP2p1s0f1");
        assert_eq!(r_rev[1].dev_name, "rocep1s0f1");

        let r_bad = discover_roce_rails_in(&ib_root, &net_root, None, Some("rocep1s0f0"), None);
        assert!(r_bad.is_err(), "inactive device in LUNATIC_RDMA_DEVS must error");

        // 4) LUNATIC_RDMA_GID_IDX override selects explicit GID index
        let r_gid1 = discover_roce_rails_in(&ib_root, &net_root, None, None, Some(1))?;
        assert_eq!(r_gid1.len(), 2);
        assert!(r_gid1.iter().all(|r| r.gid_index == 1 && r.ipv4.is_none() && r.gid != [0u8; 16]));

        Ok(())
    }
}
