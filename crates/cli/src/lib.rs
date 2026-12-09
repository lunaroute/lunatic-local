//! The `lunatic-local` binary's library half, so the budget maths and CLI parser are testable.

pub mod budget;

pub fn version_string() -> String {
    format!("lunatic-local {}", env!("CARGO_PKG_VERSION"))
}

pub const BOOL_FLAGS: &[&str] = &["--no-draft", "--no-mmproj", "--bf16", "--kv-bf16", "--kv-fp8", "--ple-gpu", "--ple-cpu"];

/// Extract positional arguments while honoring boolean flags (which do not consume the next arg).
pub fn parse_positional<'a>(args: &'a [String], bool_flags: &[&str]) -> Vec<&'a str> {
    let mut positional = Vec::new();
    let mut skip_next = false;
    for a in args {
        if skip_next {
            skip_next = false;
            continue;
        }
        if a.starts_with("--") {
            if !bool_flags.contains(&a.as_str()) {
                skip_next = true;
            }
            continue;
        }
        positional.push(a.as_str());
    }
    positional
}

#[cfg(test)]
mod tests {
    #[test]
    fn parse_positional_handles_no_draft_and_bf16_bool_flags() {
        let args: Vec<String> = [
            "serve",
            "--no-draft",
            "--bf16",
            "--kv-bf16",
            "--kv-fp8",
            "/models/Inkling-2-Mini",
            "--host",
            "0.0.0.0",
            "--reasoning-effort",
            "high",
            "--port",
            "8080",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let pos = super::parse_positional(&args, super::BOOL_FLAGS);
        assert_eq!(pos, vec!["serve", "/models/Inkling-2-Mini"]);
    }

    #[test]
    fn parse_positional_handles_no_mmproj_before_model() {
        let args: Vec<String> = ["serve", "--no-mmproj", "/models/Qwen3.6-35B-A3B.gguf", "--port", "8080"]
            .into_iter()
            .map(String::from)
            .collect();
        let pos = super::parse_positional(&args, super::BOOL_FLAGS);
        assert_eq!(pos, vec!["serve", "/models/Qwen3.6-35B-A3B.gguf"]);
    }

    #[test]
    fn version_string_matches_pkg_version() {
        assert_eq!(super::version_string(), format!("lunatic-local {}", env!("CARGO_PKG_VERSION")));
    }
}
