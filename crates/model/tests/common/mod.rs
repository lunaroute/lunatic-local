use std::path::Path;

/// Support both the flat fixture layout and the CLI's model-per-directory layout.
pub fn qwen38_27b() -> &'static Path {
    let flat = Path::new("../../models/Qwen3.8-27B-UD-IQ4_XS.gguf");
    if flat.is_file() {
        flat
    } else {
        Path::new("../../models/Qwen3.8-27B/Qwen3.8-27B-UD-IQ4_XS.gguf")
    }
}
