//! The `lunatic-local` binary's library half, so the budget maths and CLI parser are testable.

pub mod budget;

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
    fn parse_positional_handles_no_draft_bool_flag() {
        let args: Vec<String> = ["serve", "--no-draft", "--kv-fp8", "/models/Inkling-2-Mini", "--port", "8080"]
            .into_iter()
            .map(String::from)
            .collect();
        let pos = super::parse_positional(&args, &["--no-draft", "--kv-fp8"]);
        assert_eq!(pos, vec!["serve", "/models/Inkling-2-Mini"]);
    }
}
