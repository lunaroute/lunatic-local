use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;
use std::time::SystemTime;

fn find_nvcc() -> PathBuf {
    if let Ok(v) = std::env::var("NVCC") {
        let p = PathBuf::from(&v);
        if p.is_file() {
            return p;
        }
    }
    for cand in [
        "/usr/local/cuda-13.5/bin/nvcc",
        "/usr/local/cuda-13.1/bin/nvcc",
        "/usr/local/cuda-13/bin/nvcc",
        "/usr/local/cuda/bin/nvcc",
    ] {
        let p = PathBuf::from(cand);
        if p.is_file() {
            return p;
        }
    }
    PathBuf::from("nvcc")
}

fn cubin_base_hash(nvcc: &Path, cu_dir: &Path, out_root: &Path, lineinfo: bool) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"lunatic-cubin-v1\0");
    let ver = Command::new(nvcc).arg("--version").output().ok();
    if let Some(o) = ver {
        h.update(&o.stdout);
        h.update(&o.stderr);
    }
    h.update(if lineinfo { b"lineinfo=1\0" } else { b"lineinfo=0\0" });
    // Hash generated `qsc_tables.cuh` and every non-`.cu` header under `cu/` in sorted order.
    let qsc_tbl = out_root.join("qsc_tables.cuh");
    h.update(b"qsc_tables.cuh\0");
    h.update(std::fs::read(&qsc_tbl).expect("read generated qsc_tables.cuh"));
    let mut hdrs: Vec<PathBuf> = std::fs::read_dir(cu_dir)
        .expect("read cu/")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_file() && p.extension().and_then(|x| x.to_str()) != Some("cu"))
        .collect();
    hdrs.sort();
    for p in hdrs {
        let name = p.file_name().unwrap().to_string_lossy();
        let bytes = std::fs::read(&p).expect("read cu header");
        h.update(name.as_bytes());
        h.update(b"\0");
        h.update((bytes.len() as u64).to_le_bytes());
        h.update(&bytes);
    }
    h.finalize().into()
}

fn cubin_cache_path(cache_dir: &Path, base_hash: &[u8; 32], arch: &str, src: &Path) -> PathBuf {
    let mut h = Sha256::new();
    h.update(base_hash);
    h.update(arch.as_bytes());
    h.update(b"\0");
    let stem = src.file_stem().unwrap().to_str().unwrap();
    h.update(stem.as_bytes());
    h.update(b"\0");
    h.update(std::fs::read(src).expect("read .cu source"));
    let digest = h.finalize();
    let mut hex = String::with_capacity(32);
    for b in &digest[..16] {
        hex.push_str(&format!("{b:02x}"));
    }
    cache_dir.join(format!("{arch}-{stem}-{hex}.cubin"))
}

fn compile_all_archs(
    nvcc: &Path,
    archs: &[String],
    srcs: &[PathBuf],
    out_root: &Path,
    cu_dir: &Path,
) -> BTreeMap<String, Vec<(String, PathBuf)>> {
    let lineinfo = std::env::var_os("CUDA_LINEINFO").is_some();
    let cache_dir = std::env::var_os("LUNATIC_CUBIN_CACHE_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    let base_hash = cache_dir.as_ref().map(|d| {
        std::fs::create_dir_all(d).expect("create LUNATIC_CUBIN_CACHE_DIR");
        cubin_base_hash(nvcc, cu_dir, out_root, lineinfo)
    });

    let mut jobs_list: Vec<(String, PathBuf, PathBuf)> = Vec::new();
    for arch in archs {
        let arch_dir = out_root.join(format!("cubins-{arch}"));
        std::fs::create_dir_all(&arch_dir).expect("create cubin dir");
        for src in srcs {
            let stem = src.file_stem().unwrap().to_str().unwrap();
            let out = arch_dir.join(format!("{stem}.cubin"));
            jobs_list.push((arch.clone(), src.clone(), out));
        }
    }

    let workers = std::env::var("NUM_JOBS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4))
        .max(1)
        .min(jobs_list.len().max(1));

    let next = Mutex::new(0usize);
    let errors = Mutex::new(Vec::<String>::new());
    let pid = std::process::id();
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| loop {
                let i = {
                    let mut n = next.lock().unwrap();
                    let i = *n;
                    *n += 1;
                    i
                };
                let Some((arch, src, out)) = jobs_list.get(i) else { break };
                let stem = src.file_stem().unwrap().to_str().unwrap();
                let cached = cache_dir
                    .as_ref()
                    .zip(base_hash.as_ref())
                    .map(|(d, bh)| cubin_cache_path(d, bh, arch, src));
                if let Some(ref cp) = cached {
                    if cp.is_file() {
                        // Touch mtime so CI cache pruning retains active entries.
                        if let Ok(f) = std::fs::OpenOptions::new().write(true).open(cp) {
                            let _ = f.set_modified(SystemTime::now());
                        }
                        if std::fs::copy(cp, out).is_ok() {
                            continue;
                        }
                    }
                }
                let mut inc = OsString::from("-I");
                inc.push(cu_dir);
                let mut inc_out = OsString::from("-I");
                inc_out.push(out_root);
                let mut args: Vec<OsString> = vec![
                    format!("-arch={arch}").into(),
                    "-cubin".into(),
                    "-O3".into(),
                    "-std=c++17".into(),
                    inc,
                    inc_out,
                    "-diag-suppress".into(),
                    "177".into(),
                    src.as_os_str().to_owned(),
                    "-o".into(),
                    out.as_os_str().to_owned(),
                ];
                if lineinfo {
                    args.insert(4, "-lineinfo".into());
                }
                match Command::new(nvcc).args(&args).output() {
                    Ok(o) if o.status.success() => {
                        if let Some(ref cp) = cached {
                            let tmp = cp.with_extension(format!("cubin.{pid}.{i}.tmp"));
                            if std::fs::copy(out, &tmp).is_ok() {
                                if std::fs::rename(&tmp, cp).is_err() {
                                    let _ = std::fs::remove_file(&tmp);
                                }
                            }
                        }
                    }
                    Ok(o) => errors.lock().unwrap().push(format!(
                        "nvcc failed ({arch} {stem}):\n{}{}",
                        String::from_utf8_lossy(&o.stdout),
                        String::from_utf8_lossy(&o.stderr)
                    )),
                    Err(e) => errors
                        .lock()
                        .unwrap()
                        .push(format!("cannot run {}: {e}", nvcc.display())),
                }
            });
        }
    });
    let errs = errors.into_inner().unwrap();
    if !errs.is_empty() {
        panic!("{}", errs.join("\n\n"));
    }

    let mut map = BTreeMap::new();
    for arch in archs {
        let arch_dir = out_root.join(format!("cubins-{arch}"));
        let rows: Vec<(String, PathBuf)> = srcs
            .iter()
            .map(|s| {
                let stem = s.file_stem().unwrap().to_str().unwrap().to_string();
                let p = arch_dir.join(format!("{stem}.cubin"));
                (stem, p)
            })
            .collect();
        map.insert(arch.clone(), rows);
    }
    map
}

fn render_table(name: &str, rows: &[(String, PathBuf)]) -> String {
    let mut s = format!("pub const {name}: &[(&str, &[u8])] = &[\n");
    for (stem, path) in rows {
        s.push_str(&format!(
            "    ({stem:?}, include_bytes!({:?})),\n",
            path.display().to_string()
        ));
    }
    s.push_str("];\n");
    s
}

fn sanitize_ident(arch: &str) -> String {
    arch.chars()
        .map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_uppercase() } else { '_' })
        .collect()
}

fn resolve_target_archs() -> Vec<String> {
    if let Ok(list) = std::env::var("CUDA_ARCHS") {
        let parsed: Vec<String> = list
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .collect();
        if !parsed.is_empty() {
            return parsed;
        }
    }

    let spark = std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("aarch64")
        && std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux");
    let primary = std::env::var("CUDA_SM")
        .unwrap_or_else(|_| if spark { "sm_121a" } else { "sm_120a" }.into());
    let mut archs = vec![primary.clone()];
    match std::env::var("CUDA_EXTRA_ARCH") {
        Ok(extra) => {
            let trimmed = extra.trim();
            if !trimmed.is_empty() && !archs.iter().any(|a| a == trimmed) {
                archs.push(trimmed.to_owned());
            }
        }
        Err(_) => {
            // Desktop packages remain dual-target; DGX Spark needs only sm_121a.
            if !spark && std::env::var_os("CUDA_SM").is_none() && primary != "sm_86" {
                archs.push("sm_86".into());
            }
        }
    }
    archs
}

fn generate_qsc_tables_header(manifest: &Path, out: &Path) {
    let rs_path = manifest.join("../quant/src/ggml_tables.rs");
    println!("cargo:rerun-if-changed={}", rs_path.display());
    let src = std::fs::read_to_string(&rs_path).expect("read ../quant/src/ggml_tables.rs");
    let mut hdr = String::from("// Auto-generated from crates/quant/src/ggml_tables.rs by build.rs — do not edit.\n#pragma once\n#include <stdint.h>\n\n");
    let mut in_array = false;
    for line in src.lines() {
        let t = line.trim();
        if t.starts_with("//") || t.is_empty() {
            continue;
        }
        if let Some(rest) = t.strip_prefix("pub const ") {
            // Format: `NAME: [ty; LEN] = [`
            let (name, after_name) = rest.split_once(':').expect("const colon");
            let (ty_part, _) = after_name.split_once('=').expect("const eq");
            let inner = ty_part.trim().trim_start_matches('[').trim_end_matches(']');
            let (rty, rlen) = inner.split_once(';').expect("array semi");
            let cty = match rty.trim() {
                "i8" => "int8_t",
                "u8" => "uint8_t",
                "u32" => "uint32_t",
                "u64" => "uint64_t",
                other => panic!("unexpected ggml_tables type {other}"),
            };
            // Put IQ lookup grids in device `.rodata` (`__device__ const`, accessed via L1/TEX `__ldg`)
            // rather than `__constant__` memory: random per-lane indices serialize 32-way on the constant cache
            // broadcast port, whereas L1/TEX serves 32 divergent 4B lookups in parallel!
            hdr.push_str(&format!(
                "__device__ const {cty} QSC_{}[{}] = {{\n",
                name.trim(),
                rlen.trim()
            ));
            in_array = true;
        } else if in_array {
            if t == "];" {
                hdr.push_str("};\n\n");
                in_array = false;
            } else {
                // Append `ULL` to 64-bit hex literals for C++17 cleanliness
                let converted = if t.contains("0x") && t.split(',').next().is_some_and(|tok| tok.trim().len() == 18) {
                    t.replace("0x", "0x")
                        .split(',')
                        .map(|tok| {
                            let s = tok.trim();
                            if s.starts_with("0x") && s.len() == 18 {
                                format!("{s}ULL")
                            } else {
                                s.to_string()
                            }
                        })
                        .collect::<Vec<_>>()
                        .join(", ")
                } else {
                    t.to_string()
                };
                hdr.push_str("    ");
                hdr.push_str(&converted);
                hdr.push('\n');
            }
        }
    }
    std::fs::write(out.join("qsc_tables.cuh"), hdr).expect("write qsc_tables.cuh");
}

fn main() {
    println!("cargo:rerun-if-changed=cu");
    for v in ["NVCC", "CUDA_ARCHS", "CUDA_SM", "CUDA_EXTRA_ARCH", "CUDA_LINEINFO", "NUM_JOBS", "LUNATIC_CUBIN_CACHE_DIR", "LUNATIC_CUBIN_MANIFEST"] {
        println!("cargo:rerun-if-env-changed={v}");
    }
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let cu = manifest.join("cu");
    if let Ok(rd) = std::fs::read_dir(&cu) {
        for e in rd.flatten() {
            println!("cargo:rerun-if-changed={}", e.path().display());
        }
    }
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    generate_qsc_tables_header(&manifest, &out);
    if std::env::var_os("CARGO_FEATURE_CUDA").is_none() {
        let stub = format!(
            "pub const BUILD_SM: &str = \"\";\n{}pub const EXTRA_SM: &str = \"\";\n{}pub const CUBIN_TABLES: &[(&str, &[(&str, &[u8])])] = &[];\n",
            render_table("CUBINS", &[]),
            render_table("CUBINS_EXTRA", &[])
        );
        std::fs::write(out.join("cubins.rs"), stub).unwrap();
        return;
    }

    let nvcc = find_nvcc();
    let mut srcs: Vec<PathBuf> = std::fs::read_dir(&cu)
        .expect("read cu/")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|x| x.to_str()) == Some("cu"))
        .collect();
    srcs.sort();

    let archs = resolve_target_archs();
    let compiled = compile_all_archs(&nvcc, &archs, &srcs, &out, &cu);

    let primary_arch = &archs[0];
    let extra_arch = archs.get(1).cloned().unwrap_or_default();

    let mut generated = String::new();
    for arch in &archs {
        let ident = format!("CUBINS_ARCH_{}", sanitize_ident(arch));
        generated.push_str(&render_table(&ident, &compiled[arch]));
    }
    let primary_ident = format!("CUBINS_ARCH_{}", sanitize_ident(primary_arch));
    generated.push_str(&format!(
        "pub const BUILD_SM: &str = {primary_arch:?};\npub const CUBINS: &[(&str, &[u8])] = {primary_ident};\n"
    ));
    if !extra_arch.is_empty() {
        let extra_ident = format!("CUBINS_ARCH_{}", sanitize_ident(&extra_arch));
        generated.push_str(&format!(
            "pub const EXTRA_SM: &str = {extra_arch:?};\npub const CUBINS_EXTRA: &[(&str, &[u8])] = {extra_ident};\n"
        ));
    } else {
        generated.push_str("pub const EXTRA_SM: &str = \"\";\npub const CUBINS_EXTRA: &[(&str, &[u8])] = &[];\n");
    }
    generated.push_str("pub const CUBIN_TABLES: &[(&str, &[(&str, &[u8])])] = &[\n");
    for arch in &archs {
        let ident = format!("CUBINS_ARCH_{}", sanitize_ident(arch));
        generated.push_str(&format!("    ({arch:?}, {ident}),\n"));
    }
    generated.push_str("];\n");

    let mut manifest_tsv = String::from("# arch\tname\tpath (generated from CUBIN_TABLES only)\n");
    for arch in &archs {
        for (stem, path) in &compiled[arch] {
            manifest_tsv.push_str(&format!("{arch}\t{stem}\t{}\n", path.display()));
        }
    }
    let manifest_path = std::env::var_os("LUNATIC_CUBIN_MANIFEST")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| out.join("cubin-manifest.tsv"));
    if let Some(parent) = manifest_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).unwrap();
    }
    std::fs::write(&manifest_path, manifest_tsv).unwrap();
    std::fs::write(out.join("cubins.rs"), generated).unwrap();
}
