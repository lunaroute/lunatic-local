fn main() {
    let g = gguf::Gguf::open(std::path::Path::new("models/Qwen3.8-27B-UD-IQ4_XS.gguf")).unwrap();
    println!("== metadata ==");
    for (k, v) in g.meta.entries() {
        println!("  {k} = {v:?}");
    }
    println!("== block tensor names (blk.0, blk.3, blk.64) ==");
    for e in &g.tensors {
        if e.name.starts_with("blk.0.") || e.name.starts_with("blk.3.") || e.name.starts_with("blk.64.") {
            println!("  {} {:?} {:?}", e.name, e.dims, e.ty);
        }
    }
    println!("== non-blk tensors ==");
    for e in &g.tensors {
        if !e.name.starts_with("blk.") {
            println!("  {} {:?} {:?}", e.name, e.dims, e.ty);
        }
    }
}
