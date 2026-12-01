use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;

fn find_nvcc() -> PathBuf {
    if let Ok(v) = std::env::var("NVCC") {
        let p = PathBuf::from(&v);
        if p.is_file() {
            return p;
        }
    }
    for cand in ["/usr/local/cuda-13.1/bin/nvcc", "/usr/local/cuda/bin/nvcc"] {
        let p = PathBuf::from(cand);
        if p.is_file() {
            return p;
        }
    }
    PathBuf::from("nvcc")
}

fn compile_all(nvcc: &Path, arch: &str, srcs: &[PathBuf], out_dir: &Path, cu_dir: &Path) -> Vec<(String, PathBuf)> {
    std::fs::create_dir_all(out_dir).expect("create cubin dir");
    let jobs = std::env::var("NUM_JOBS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4))
        .max(1)
        .min(srcs.len().max(1));
    let next = Mutex::new(0usize);
    let errors = Mutex::new(Vec::<String>::new());
    std::thread::scope(|scope| {
        for _ in 0..jobs {
            scope.spawn(|| loop {
                let i = {
                    let mut n = next.lock().unwrap();
                    let i = *n;
                    *n += 1;
                    i
                };
                let Some(src) = srcs.get(i) else { break };
                let stem = src.file_stem().unwrap().to_str().unwrap();
                let out = out_dir.join(format!("{stem}.cubin"));
                let mut inc = OsString::from("-I");
                inc.push(cu_dir);
                let args: Vec<OsString> = vec![
                    format!("-arch={arch}").into(),
                    "-cubin".into(),
                    "-O3".into(),
                    "-std=c++17".into(),
                    "-lineinfo".into(),
                    inc,
                    "-diag-suppress".into(),
                    "177".into(),
                    src.as_os_str().to_owned(),
                    "-o".into(),
                    out.as_os_str().to_owned(),
                ];
                match Command::new(nvcc).args(&args).output() {
                    Ok(o) if o.status.success() => {}
                    Ok(o) => errors.lock().unwrap().push(format!(
                        "nvcc failed ({arch} {stem}):\n{}{}",
                        String::from_utf8_lossy(&o.stdout),
                        String::from_utf8_lossy(&o.stderr)
                    )),
                    Err(e) => errors.lock().unwrap().push(format!("cannot run {}: {e}", nvcc.display())),
                }
            });
        }
    });
    let errs = errors.into_inner().unwrap();
    if !errs.is_empty() {
        panic!("{}", errs.join("\n\n"));
    }
    srcs.iter()
        .map(|s| {
            let stem = s.file_stem().unwrap().to_str().unwrap().to_string();
            let p = out_dir.join(format!("{stem}.cubin"));
            (stem, p)
        })
        .collect()
}

fn render_table(name: &str, rows: &[(String, PathBuf)]) -> String {
    let mut s = format!("pub const {name}: &[(&str, &[u8])] = &[\n");
    for (stem, path) in rows {
        s.push_str(&format!("    ({stem:?}, include_bytes!({:?})),\n", path.display().to_string()));
    }
    s.push_str("];\n");
    s
}

fn main() {
    println!("cargo:rerun-if-changed=cu");
    for v in ["NVCC", "CUDA_SM", "CUDA_EXTRA_ARCH", "NUM_JOBS"] {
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
    if std::env::var_os("CARGO_FEATURE_CUDA").is_none() {
        let stub = format!(
            "pub const BUILD_SM: &str = \"\";\n{}pub const EXTRA_SM: &str = \"\";\n{}",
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

    let arch = std::env::var("CUDA_SM").unwrap_or_else(|_| "sm_120a".into());
    let cubins = compile_all(&nvcc, &arch, &srcs, &out.join("cubins"), &cu);

    let extra_arch = std::env::var("CUDA_EXTRA_ARCH").unwrap_or_default();
    let extra = if !extra_arch.is_empty() {
        compile_all(&nvcc, &extra_arch, &srcs, &out.join("cubins-extra"), &cu)
    } else {
        Vec::new()
    };

    let generated = format!(
        "pub const BUILD_SM: &str = {arch:?};\n{}pub const EXTRA_SM: &str = {extra_arch:?};\n{}",
        render_table("CUBINS", &cubins),
        render_table("CUBINS_EXTRA", &extra)
    );
    std::fs::write(out.join("cubins.rs"), generated).unwrap();
}
