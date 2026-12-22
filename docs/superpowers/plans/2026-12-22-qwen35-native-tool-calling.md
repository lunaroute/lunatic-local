# Qwen3.x Native Tool Calling Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add native Qwen3.5/3.6/3.8 (`qwen35` and `qwen35moe`) tool calling to `/v1/chat/completions`, `/v1/responses`, and `/v1/messages`.

**Architecture:** Add one tokenizer-level Qwen3.x tool capability and protocol tokenizer, a dedicated Qwen3.x renderer that reuses the existing rich-message/call parsers, and tool-aware generic buffered collectors. Keep ordinary Qwen3.x prompts on the existing renderer so they stay byte-identical.

**Tech Stack:** Rust 2024, `serde_json`, `tokio`, existing `tokenizer`, `serve`, and `prefix-cache` crates. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-12-22-qwen35-native-tool-calling-design.md`

## Global Constraints

- Work in `.worktrees/feat-qwen35-tool-calling` on `feat/qwen35-tool-calling`; keep the docs branch untouched.
- Tests run with `--no-default-features` for `serve` because this Linux host has no `glslc`; do not claim Vulkan/CUDA compilation.
- `qwen35` and `qwen35moe` are one chat family for this feature; no CUDA/Vulkan/Metal kernel changes.
- Ordinary tool-free Qwen3.x prompts must remain byte-identical to `Engine::render_chat_effort()` output and existing tokenization.
- Qwen4, Inkling, Mistral, Nemotron, Flint, Hunyuan, and Glimmer behavior must stay unchanged.
- Client tool schema JSON and user/tool content are data: they must never become control tokens or image sentinels.
- `tool_choice: "none"` drops tools; forced `tool_choice` is accepted but not enforced on Qwen3.x, matching Qwen4.
- Qwen3.x `base_end` uses `>= 64`; `pre_gen_end` uses `>= prefix_cache::MIN_ANCHOR_LEN` and points immediately before `Engine::chat_effort_scaffold(effort)`.
- Content after the first tool call is dropped on both transports; pre-call content, including `\n\n` after `</think>`, is preserved verbatim.
- Proof commands: `cargo test --locked -p tokenizer` and `cargo test --locked -p serve --no-default-features`.

## Review Focus

These are the five failure modes most likely to hurt users and easiest to miss in implementation; each has a required test in the owning task.

1. A tokenizer marks Qwen3.x protocol tags `"special": false`: protocol rendering must emit their IDs without changing ordinary `encode()`/`tokenize_segment()` behavior (Tasks 1, 2, 3).
2. A client puts `<|im_end|>`, `<tool_call>`, `<tool_response>`, or `IMAGE_SENTINEL` in a tool name/description/schema or tool result: it stays data with no control-token or extra image-slot effect (Tasks 2, 3).
3. A tokenizer has only one of `<tool_call>`/`</tool_call>`, or a non-Qwen dialect is paired with a Qwen3.5 tokenizer: no half-enabled parser, no swallowed tool-free stream, and no forced-choice exemption (Tasks 1, 3, 4, 5).
4. Tool history appears without current tools, including `tool_choice: "none"`: the rich renderer emits no fake empty system block, `base_end` is `None`, and cache/session hints remain valid (Task 3).
5. A tool-only turn has empty text: chat/Responses/Anthropic buffered collectors emit no spurious empty message/text block, Anthropic `input` is an object, and streaming matches buffered behavior (Tasks 4, 5).

---

## File Structure

- `crates/tokenizer/src/lib.rs`: `is_qwen35`, canonical `qwen_tool_call_ids()`, protocol-only tokenizer entry point, tokenizer tests and GGUF fixture.
- `crates/serve/src/lib.rs`: mm protocol-mode plumbing, `tokenize_rendered_chunk_with_mode`, `split_prompt_with_images_mode`, `guard_data_segment` update.
- `crates/serve/src/qwen35_chat.rs` **(new)**: Qwen3.x tool declaration, assistant/tool-result rendering, prefix hints.
- `crates/serve/src/qwen4_chat.rs`: widen `normalize_tools()`/`render_content_parts()` to `pub(crate)`; make `parse_qwen4_generated_ids()` use the canonical all-or-nothing tool IDs.
- `crates/serve/src/http.rs`: `prepare_prompt()` Qwen3.x branch, ChatPhase canonical IDs, generic collectors tool-aware, mm protocol flag, test helper updates.
- `crates/serve/src/decisions.rs`: update `split_prompt_with_images` call to the compatibility wrapper (no behavior change).
- `crates/serve/tests/pure.rs`: retarget generic regression tokenizer; add Qwen3.x streaming/collector tests.
- `README.md`, `AGENTS.md`: capability documentation.

## Interfaces Consumed by Multiple Tasks

```rust
// crates/tokenizer/src/lib.rs
pub fn is_qwen35(&self) -> bool;
pub fn qwen_tool_call_ids(&self) -> Option<(u32, u32)>;
pub fn tokenize_protocol_segment(&self, text: &str) -> Result<Vec<u32>>;
```

```rust
// crates/serve/src/lib.rs
pub(crate) fn tokenize_rendered_chunk_with_mode(
    tok: &tokenizer::Tokenizer,
    s: &str,
    protocol_tokens: bool,
) -> Result<Vec<u32>>;
// Existing tokenize_rendered_chunk_with(tok, s) remains as the `protocol_tokens = false` wrapper.

// crates/serve/src/lib.rs, Engine
pub fn split_prompt_with_images_mode(
    &self,
    prompt: &str,
    n_images: usize,
    protocol_tokens: bool,
) -> Result<Vec<Vec<u32>>>;
// Existing split_prompt_with_images(prompt, n_images) remains as the `false` wrapper.
```

```rust
// crates/serve/src/qwen35_chat.rs
pub(crate) fn has_tool_history(messages: &[Qwen4Message]) -> bool;

pub(crate) fn render_tokens_with_hints(
    tok: &tokenizer::Tokenizer,
    messages: &[Qwen4Message],
    tools: Option<&serde_json::Value>,
    reasoning_effort: Option<&str>,
) -> anyhow::Result<(Vec<u32>, prefix_cache::PromptHints)>;

pub(crate) fn render_string_with_images(
    messages: &[Qwen4Message],
    tools: Option<&serde_json::Value>,
    reasoning_effort: Option<&str>,
) -> String;
```

```rust
// crates/serve/src/http.rs, private buffered collector
async fn collect_chat_text(
    job: &Job,
    stop_seqs: Vec<String>,
    rx: tokio::sync::mpsc::UnboundedReceiver<u32>,
) -> (
    usize,
    usize,
    &'static str,
    Option<String>,
    String,
    String,
    Vec<(usize, String, serde_json::Value)>,
);
```

### Task 1: Tokenizer capability and protocol tokenization

**Files:**
- Modify: `crates/tokenizer/src/lib.rs`
- Test: `crates/tokenizer/src/lib.rs` (`#[cfg(test)] mod tests`)

**Interfaces:**
- Consumes: none.
- Produces: `Tokenizer::is_qwen35()`, `Tokenizer::qwen_tool_call_ids()`,
  `Tokenizer::tokenize_protocol_segment()`.

- [ ] **Step 1: Add the failing tokenizer tests**

Add a `protocol_tok(added: &[(u32, &str, bool)], model_type: &str)` test helper that
writes a byte-vocab `tokenizer.json` plus `config.json` and loads `from_hf_dir()`.

Add `qwen35_protocol_tokens_include_non_special_added_tokens`:

```rust
let tok = protocol_tok(
    &[
        (256, "<tool_call>", false),
        (257, "</tool_call>", false),
        (258, "<tool_response>", false),
        (259, "</tool_response>", false),
        (260, "<think>", false),
        (261, "</think>", false),
    ],
    "qwen35",
);
assert!(tok.is_qwen35());
assert_eq!(tok.qwen_tool_call_ids(), Some((256, 257)));
let ids = tok
    .tokenize_protocol_segment("A<tool_call>B</tool_call>C<tool_response>D</tool_response><think>E</think>")?;
assert_eq!(ids, vec![65, 256, 66, 257, 67, 258, 68, 259, 260, 69, 261]);
let ordinary = tok.tokenize_segment("A<tool_call>B", true)?;
assert!(!ordinary.contains(&256), "ordinary tokenization must be unchanged");
assert_eq!(tok.decode(&ordinary)?, "A<tool_call>B");
```

Add `qwen35_tool_call_ids_require_a_complete_pair`:

```rust
let tok = protocol_tok(&[(256, "<tool_call>", false)], "qwen35");
assert!(tok.is_qwen35());
assert_eq!(tok.qwen_tool_call_ids(), None);
```

Extend the existing GGUF builder in `gguf_inkling_pre_and_arch_fallbacks_enable_gpt4o_ascii_fast_path`
with an optional `tool_tokens: bool` argument (all existing calls pass `false`). When true,
append `<tool_call>`, `</tool_call>`, `<tool_response>`, `</tool_response>`, `<think>`,
`</think>` to the vocabulary and write `tokenizer.ggml.token_type` as an i32 array with
`1` for the 256 byte tokens and `4` for the tool tokens. Add:

```rust
let t = build_tok_gguf("qwen35moe", Some("qwen35"), true);
assert!(t.is_qwen35());
assert_eq!(t.qwen_tool_call_ids(), Some((256, 257)));
```

- [ ] **Step 2: Run the tokenizer tests and confirm the new tests fail**

Run: `cargo test --locked -p tokenizer qwen35_ -- --nocapture`

Expected: FAIL to compile because the new methods do not exist.

- [ ] **Step 3: Implement the tokenizer capability**

- Add `is_qwen35: bool` to `Tokenizer` and initialize it in every constructor:
  - `from_gguf`: `arch == "qwen35" || arch == "qwen35moe"`;
  - `from_hf_dir` and `from_qwen2_vocab_dir`: `model_type` or
    `text_config.model_type` starts with `qwen35` or `qwen3_5`;
  - `from_tekken_file`: `false`.
- Add `pub fn is_qwen35(&self) -> bool`.
- Add `pub fn qwen_tool_call_ids(&self) -> Option<(u32, u32)>`:
  `self.is_qwen4 || self.is_qwen35` first, then `Some((special_id("<tool_call>")?,
  special_id("</tool_call>")?))`.
- Add `pub fn tokenize_protocol_segment(&self, text: &str) -> Result<Vec<u32>>`.
  Use a private, longest-first `QWEN35_PROTOCOL_TOKENS` table containing
  `<|im_start|>`, `<|im_end|>`, `<|endoftext|>`, `<tool_call>`, `</tool_call>`,
  `<tool_response>`, `</tool_response>`, `<think>`, `</think>`, and the Qwen3.x
  vision markers. For each marker resolve `special_id()`; emit the ID when present,
  otherwise leave the marker to ordinary BPE. All text outside markers uses the
  existing `encode_plain` path.
- Do **not** change `encode()`, `encode_ordinary()`, `tokenize_segment()`,
  `is_special_id()`, or `specials`.

- [ ] **Step 4: Run the tokenizer tests and confirm they pass**

Run: `cargo test --locked -p tokenizer`

Expected: PASS, including `0 failed`.

- [ ] **Step 5: Commit**

```bash
git add crates/tokenizer/src/lib.rs
git commit -m "feat(tokenizer): expose Qwen3.x tool protocol capability"
```

### Task 2: Multimodal protocol mode and data guards

**Files:**
- Modify: `crates/serve/src/lib.rs`
- Modify: `crates/serve/src/http.rs`
- Modify: `crates/serve/src/decisions.rs`
- Test: `crates/serve/src/lib.rs` (`#[cfg(test)] mod tests`)

**Interfaces:**
- Consumes: `Tokenizer::tokenize_protocol_segment()`.
- Produces: `PreparedPrompt.mm_protocol_tokens`, `QueuedGenReq.mm_protocol_tokens`,
  `tokenize_rendered_chunk_with_mode`, `split_prompt_with_images_mode`,
  `<tool_response>`/`</tool_response>` in `guard_data_segment()`.

- [ ] **Step 1: Add the failing mode and guard tests**

Add a Qwen3.5 tokenizer helper in `serve`'s lib tests with `"special": false`
`<tool_call>`/`</tool_call>`/`<tool_response>`/`</tool_response>` added tokens.

Add `mm_protocol_tokenization_is_opt_in`:

```rust
let tok = qwen35_protocol_special_false_tokenizer();
let guarded = guard_data_segment("literal <tool_response>".to_string());
let rendered = format!("<|im_start|>user\n{guarded}<tool_call>\n<|im_end|>");
let ordinary = tokenize_rendered_chunk_with_mode(&tok, &rendered, false)?;
assert_eq!(ordinary, tokenize_rendered_chunk_with(&tok, &rendered)?);
let protocol = tokenize_rendered_chunk_with_mode(&tok, &rendered, true)?;
assert!(protocol.contains(&tok.special_id("<tool_call>").unwrap()));
assert!(!protocol.contains(&tok.special_id("<tool_response>").unwrap()),
        "guarded user data must stay ordinary");
assert_eq!(tok.decode(&ordinary)?, tok.decode(&protocol)?);
```

Add `mm_protocol_tool_response_is_guarded`:

```rust
for s in ["<tool_response>", "</tool_response>"] {
    let wrapped = guard_data_segment(s.to_string());
    assert!(wrapped.starts_with(DATA_GUARD_OPEN) && wrapped.ends_with(DATA_GUARD_CLOSE));
}
```

- [ ] **Step 2: Run the targeted tests and confirm they fail**

Run: `cargo test --locked -p serve --no-default-features --lib mm_protocol_ -- --nocapture`

Expected: FAIL to compile because the mode-aware function does not exist.

- [ ] **Step 3: Implement the mode and plumbing**

- Add `pub(crate) fn tokenize_rendered_chunk_with_mode(tok, s, protocol_tokens)`:
  - unguarded spans use `tok.tokenize_protocol_segment(s)` when `protocol_tokens`
    is true, otherwise `tok.encode(s)`;
  - guard-marked data spans always use `tok.encode_ordinary(s)`;
  - existing `tokenize_rendered_chunk_with(tok, s)` delegates with `false`.
- Add `Engine::split_prompt_with_images_mode(prompt, n_images, protocol_tokens)` and
  make existing `split_prompt_with_images(prompt, n_images)` call it with `false`.
  The mode reaches `tokenize_rendered_chunk_with_mode` for each text chunk.
- Add `pub mm_protocol_tokens: bool` to `PreparedPrompt` and `QueuedGenReq`.
  Initialize it to `false` at every existing construction site; `enqueue_prepared()`
  copies `prepared.mm_protocol_tokens`. The worker passes it to
  `split_prompt_with_images_mode()`.
- In `crates/serve/src/decisions.rs`, callers keep using the two-argument compatibility
  wrapper.
- In `guard_data_segment()`'s `risky()` predicate, add `<tool_response>` and
  `</tool_response>`.

- [ ] **Step 4: Run the targeted tests and the full serve library tests**

Run: `cargo test --locked -p serve --no-default-features --lib`

Expected: PASS; existing initializer and queue tests compile with the new field.

- [ ] **Step 5: Commit**

```bash
git add crates/serve/src/lib.rs crates/serve/src/http.rs crates/serve/src/decisions.rs
git commit -m "feat(serve): add opt-in protocol tokenization for multimodal Qwen3.x"
```

### Task 3: Qwen3.x tool renderer and prompt integration

**Files:**
- Create: `crates/serve/src/qwen35_chat.rs`
- Modify: `crates/serve/src/lib.rs` (add `pub mod qwen35_chat;`)
- Modify: `crates/serve/src/qwen4_chat.rs`
- Modify: `crates/serve/src/http.rs`
- Test: `crates/serve/src/http.rs` (`#[cfg(test)] mod tests`)

**Interfaces:**
- Consumes: `qwen_tool_call_ids`, `tokenize_protocol_segment`,
  `tokenize_rendered_chunk_with_mode`, `mm_protocol_tokens`,
  `parse_rich_messages`, `parse_tool_call_markup`.
- Produces: `qwen35_chat::has_tool_history`, `render_tokens_with_hints`,
  `render_string_with_images`.

- [ ] **Step 1: Add the failing renderer tests**

Extend `test_tokenizer()` into `test_tokenizer_flags(model_type, protocol_special,
include_tool_close)` (keep `test_tokenizer()` calling it with `true, true`). Add
`<tool_response>`/`</tool_response>` as IDs 263/264. When `protocol_special` is false,
IDs 259-264 are added tokens with `"special": false`; when `include_tool_close` is false,
omit ID 262.

Add these tests (all call `prepare_prompt(&tok, ModelDialect::Qwen, false, &[], None,
&gen_req(None), vec![], Some(&raw))`):

1. `qwen35_tools_render_exact_protocol` with `test_tokenizer_flags("qwen35", false, true)`,
   a short system message and one tool. Assert decoded text contains:
   - `<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>\n`
   - the compact JSON schema line followed by `\n</tools>\n\nIf you choose to call a function ONLY reply`
   - `\n\n{system}<|im_end|>\n<|im_start|>user\n`
   - the generation suffix `<|im_start|>assistant\n<think>\n`
   - protocol IDs 261/262 from the static example, not ordinary BPE pieces.
2. `qwen35_tool_history_groups_results`: messages include an assistant `tool_calls`
   entry with string and numeric arguments, two tool messages, then a user turn.
   Assert exact `<tool_call>\n<function=...>` framing, `\n\n` before a call when text
   exists, `\n` between parallel calls, string values raw, numeric values as JSON, and
   one user turn with `\n<tool_response>\n...\n</tool_response>` blocks, no extra
   newline before `<|im_end|>`. Also render the same history without the final user
   turn and assert the assistant message starts with an empty
   `<think>\n\n</think>\n\n` block (the multi-step tool-history rule).
3. `qwen35_tool_schema_is_data`: put `<|im_end|>`, `<tool_call>`, `<tool_response>` and
   `IMAGE_SENTINEL` in a tool description. In the text renderer assert `mm.is_none()`
   and no *extra* protocol/control-token IDs beyond the normal scaffolding and static
   example. In the image renderer (use the existing `PNG_B64` image), assert
   `mm_protocol_tokens`, assert `mm_prompt.matches(IMAGE_SENTINEL).count() == 1`, and
   assert the schema's sentinel text is escaped rather than becoming a second image
   slot.
4. `qwen35_tool_choice_none_uses_fast_path`: with tools and no tool history, assert
   success, no `# Tools`, and IDs equal to the same request with `tools` omitted.
5. `qwen35_forced_tool_choice_with_no_tools_is_accepted`: no tools, `tool_choice:
   "required"`; assert success. Repeat with `ModelDialect::Flint` and the same Qwen3.5
   tokenizer and assert the old 400.
6. `qwen35_missing_tool_tokens_rejected`: use `test_tokenizer_flags("qwen35", false,
   false)`. Assert a non-empty tools request 400s with an error containing
   `<tool_call>`. Assert `tool_choice: "none"` with no history succeeds. Assert tool
   history without current tools also 400s.
7. `qwen35_rich_prompt_hints_are_stable`: use a long system/tools prefix. Assert
   `base_end >= 64` and `pre_gen_end == ids.len() - protocol_tokenized_scaffold.len()`.
   Call twice with an appended assistant/tool/user turn and assert equal `session_key`.
   For a tools-only request with a long tool description and no system message, assert
   `base_end >= 64` and no extra empty system body. For a tool-history-only request with
   no tools and no system message, assert `base_end.is_none()` and no leading
   `<|im_start|>system`.

Also retarget `generic_qwen_and_flint_reject_tools` to
`test_tokenizer("nemotron_h")` so it keeps testing the generic forced-choice 400.

- [ ] **Step 2: Run the renderer tests and confirm they fail**

Run: `cargo test --locked -p serve --no-default-features --lib qwen35_ -- --nocapture`

Expected: FAIL because the Qwen3.x tool renderer and helpers do not exist.

- [ ] **Step 3: Implement the renderer and prompt integration**

- In `qwen4_chat`, make `normalize_tools()` and `render_content_parts()` `pub(crate)`.
  Their output must not change.
- Implement `qwen35_chat`:
  - Reuse `Qwen4Message`, `Qwen4ContentPart`, `parse_rich_messages`,
    `render_content_parts`, `normalize_tools`, `parse_tool_call_markup`,
    `Engine::chat_effort_scaffold`, and `guard_data_segment`.
  - Build the exact system/tools block, system merge behavior, assistant call framing,
    and grouped tool-result framing from spec §2. Static protocol text uses
    `allow_special = true`; user/tool/schema strings use `allow_special = false`
    (guarded in the image string renderer).
  - Render assistant history after the last real user query with a `<think>` block
    using `reasoning_content` (empty if absent); earlier assistant turns render content
    only. Tool calls use string values raw and non-strings as compact JSON.
  - `has_tool_history()` returns true for any assistant `tool_calls` or `tool` role.
  - Text output tokenizes `allow_special=true` segments via
    `tokenize_protocol_segment()` and data via `tokenize_segment(..., false)`.
  - Image output returns a guarded string with `IMAGE_SENTINEL` placeholders; static
    protocol text remains unguarded, data passes through `guard_data_segment()`.
  - Compute `base_end` (`>= 64`), `pre_gen_end` (`>= MIN_ANCHOR_LEN`),
    cache-control/last-assistant breakpoints, and the stable
    `session_key_from_region(ids, base_end.unwrap_or(0),
    first_turn_end.or(base_end).unwrap_or(ids.len()))`.
- In `prepare_prompt()`, keep the existing signature and Qwen4/Inkling/Mistral branches:
  - compute the rich Qwen3.x predicate exactly as
    `!is_qwen4 && dialect == ModelDialect::Qwen && tok.is_qwen35()`;
  - parse rich messages for that family; if `has_tool_history ||
    !normalize_tools(tools_val).is_empty()`, require `tok.qwen_tool_call_ids()` (400
    otherwise) and call the new renderer;
  - set `PreparedPrompt.mm_protocol_tokens = true` only for the image renderer;
  - text renders use `render_tokens_with_hints`, image renders use
    `render_string_with_images` and compute `est_ids` via
    `tokenize_rendered_chunk_with_mode(tok, &prompt.replace(IMAGE_SENTINEL, ""), true)`;
  - preserve `explicit_session_key` override, prediction/shadow views, and stops;
  - exempt the same full Qwen3.x predicate from the generic `tool_forced` 400;
  - ordinary Qwen3.x traffic falls through to the existing generic renderer and
    `mm_protocol_tokens = false`.

- [ ] **Step 4: Run the renderer tests and full serve library tests**

Run: `cargo test --locked -p serve --no-default-features --lib`

Expected: PASS, including the retargeted generic forced-choice test.

- [ ] **Step 5: Commit**

```bash
git add crates/serve/src/qwen35_chat.rs crates/serve/src/lib.rs crates/serve/src/qwen4_chat.rs crates/serve/src/http.rs
git commit -m "feat(serve): render native Qwen3.x tool prompts"
```

### Task 4: Canonical streaming tool parser

**Files:**
- Modify: `crates/serve/src/http.rs`
- Modify: `crates/serve/src/qwen4_chat.rs`
- Test: `crates/serve/tests/pure.rs`

**Interfaces:**
- Consumes: `Tokenizer::qwen_tool_call_ids()`.
- Produces: all-or-nothing `ChatPhase` / `parse_qwen4_generated_ids()` tool IDs.

- [ ] **Step 1: Add the failing streaming tests**

In `pure.rs`, extend the test tokenizer helper into
`make_test_tokenizer_model_type(model_type: &str)` and
`make_test_tokenizer_flags(qwen4: bool, protocol_special: bool,
include_tool_close: bool)`; keep existing wrappers delegating with `true, true`.

Add `qwen35_sse_stream_parses_tool_calls` using `make_test_tokenizer_model_type("qwen35")`:
stream `"<think>plan</think>Checking<tool_call>\n<function=lookup>\n<parameter=q>\nx\n</parameter>\n</function>\n</tool_call>"`,
call `drive_openai_chat_stream(&tok, true, false, false, false, 128, ...)`,
and assert:

```rust
assert_eq!(reasoning, "plan");
assert_eq!(content, "Checking");
assert_eq!(finish, "tool_calls");
assert_eq!(tools, vec![(0, "lookup".into(), json!({"q": "x"}))]);
```

Add `qwen35_sse_stream_drops_post_call_content`: append `"after"` and a second
parallel call after the first; assert `content == "Checking"`, both calls are present,
and no post-call text appears.

Add `qwen35_tool_ids_must_be_paired` using `make_test_tokenizer_flags(false, true,
false)`: stream ordinary text plus a literal `<tool_call>` string with a budget greater
than the stream length. Assert no `OpenAiDelta::ToolCall` is emitted, all text is
content, finish is `stop`, and the process does not panic.

Add `qwen35_sse_surfaces_emit_tool_events` in `http.rs` tests. Add a shared
`test_job(tok, max_new)` helper with `split_reasoning: true` and
`qwen4_thinking_open: false`. For each of `sse_openai`, `sse_responses`, and
`sse_anthropic`, feed a Qwen3.5 tool-call stream and collect the SSE frames. Assert:

```rust
// chat completions
assert!(frames.iter().any(|f| f.contains("\"tool_calls\"")));
assert!(frames.iter().any(|f| f.contains("\"finish_reason\":\"tool_calls\"")));
// Responses
assert!(frames.iter().any(|f| f.contains("response.function_call_arguments.delta")));
assert!(frames.iter().any(|f| f.contains("\"type\":\"function_call\"")));
// Anthropic Messages
assert!(frames.iter().any(|f| f.contains("\"type\":\"tool_use\"")));
assert!(frames.iter().any(|f| f.contains("input_json_delta")));
assert!(frames.iter().any(|f| f.contains("\"stop_reason\":\"tool_use\"")));
```

Retarget `qwen35_and_flint_chat_and_messages_route_only_a_leading_reasoning_span` to
`make_test_tokenizer_model_type("nemotron_h")` (rename it to
`generic_chat_and_messages_route_only_a_leading_reasoning_span`). Keep its literal
`<tool_call>`-as-content assertion, which now tests generic fallback only.

- [ ] **Step 2: Run the streaming tests and confirm they fail**

Run: `cargo test --locked -p serve --no-default-features --test pure qwen35_ -- --nocapture`

Expected: FAIL because `ChatPhase` still enables tool IDs only for `is_qwen4`.

- [ ] **Step 3: Implement canonical parser IDs**

- `ChatPhase::new()` uses `tok.qwen_tool_call_ids()` and maps `(open, close)` to
  `(Some(open), Some(close))` or `(None, None)`. Do not read the two IDs separately.
- `parse_qwen4_generated_ids()` uses the same canonical pair. With `None`, no tool
  marker can truncate content or enter the tool parser.

- [ ] **Step 4: Run the full serve test suite**

Run: `cargo test --locked -p serve --no-default-features`

Expected: PASS, including the retargeted generic test and new Qwen3.x stream tests.

- [ ] **Step 5: Commit**

```bash
git add crates/serve/src/http.rs crates/serve/src/qwen4_chat.rs crates/serve/tests/pure.rs
git commit -m "feat(serve): parse Qwen3.x streamed tool calls"
```

### Task 5: Tool-aware buffered collectors

**Files:**
- Modify: `crates/serve/src/http.rs`
- Test: `crates/serve/src/http.rs` (`#[cfg(test)] mod tests`)
- Test: `crates/serve/tests/pure.rs`

**Interfaces:**
- Consumes: `OpenAiDelta::ToolCall`, `drive_openai_chat_stream_inner`,
  `responses::build_output_items`.
- Produces: `collect_chat_text(...)` with a seventh `tool_calls` return value;
  `collect_anthropic_text_message()` emits `tool_use` without changing its signature.

- [ ] **Step 1: Add the failing buffered collector tests**

In `http.rs` tests reuse `test_job(tok, max_new)` from Task 4.
Add `qwen35_buffered_chat_collector_emits_tool_calls`:

```rust
let tok = Arc::new(test_tokenizer("qwen35"));
let ids = tok.encode("<think>plan</think>Checking<tool_call>\n<function=lookup>\n<parameter=q>\nx\n</parameter>\n</function>\n</tool_call>").unwrap();
// run collect_chat_text on a channel carrying ids
assert_eq!(reasoning, "plan");
assert_eq!(text, "Checking");
assert_eq!(finish, "tool_calls");
assert_eq!(tool_calls, vec![(0, "lookup".into(), json!({"q":"x"}))]);
let output = crate::responses::build_output_items(Some(&reasoning), Some(&text), &tool_calls);
assert_eq!(output.iter().filter(|v| v["type"] == "function_call").count(), 1);
assert_eq!(output.iter().filter(|v| v["type"] == "message").count(), 0);
```

Add `qwen35_buffered_anthropic_tool_only_has_no_empty_text` in `pure.rs` using
`make_test_tokenizer_model_type("qwen35")`:
feed only the tool-call token bytes through `collect_anthropic_text_message()` with
`thinking_open = false` and assert:

```rust
assert_eq!(msg["stop_reason"], "tool_use");
let blocks = msg["content"].as_array().unwrap();
assert_eq!(blocks.len(), 1);
assert_eq!(blocks[0]["type"], "tool_use");
assert_eq!(blocks[0]["name"], "lookup");
assert_eq!(blocks[0]["input"], json!({"q":"x"}));
```

Also call `collect_anthropic_text_message()` with a Qwen3.5 tokenizer that has only
the opening tool ID and assert literal markup stays in a `text` block without a panic.

- [ ] **Step 2: Run the buffered tests and confirm they fail**

Run: `cargo test --locked -p serve --no-default-features --lib qwen35_buffered -- --nocapture`
and
`cargo test --locked -p serve --no-default-features --test pure qwen35_buffered -- --nocapture`

Expected: FAIL because the collectors still treat `ToolCall` as `unreachable!()`.

- [ ] **Step 3: Implement tool-aware collectors**

- Extend `collect_chat_text()` to collect `(index, name, parsed_arguments_value)` and
  return them as the seventh tuple item. Parse the `arguments` JSON string; on parse
  failure use `Value::Null` only as a defensive fallback.
- In the generic buffered `/v1/chat/completions` branch, append `message.tool_calls`
  when the vector is non-empty and keep the driver's returned `finish_reason`.
- `collect_anthropic_text_message()`:
  - collect `tool_use` blocks with `input` parsed into a JSON object;
  - emit the fallback empty `text` block only when
    `blocks.is_empty() && tool_calls.is_empty()`;
  - map finish `"tool_calls"` to `stop_reason: "tool_use"` after the existing
    `stop_sequence` and `max_tokens` precedence;
  - remove both `unreachable!()` arms.
- Do not route Qwen3.x through the Qwen4 buffered branch; keep generic empty-content
  behavior (`content: ""`).

- [ ] **Step 4: Run the full serve tests**

Run: `cargo test --locked -p serve --no-default-features`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add crates/serve/src/http.rs crates/serve/tests/pure.rs
git commit -m "feat(serve): emit Qwen3.x tool calls on buffered surfaces"
```

### Task 6: Documentation and final verification

**Files:**
- Modify: `crates/serve/src/http.rs`
- Modify: `README.md`
- Modify: `AGENTS.md`
- Modify: `crates/serve/src/http.rs` test assertions as needed

- [ ] **Step 1: Update the forced-tool diagnostic**

Change the generic forced-`tool_choice` error text to name
`Qwen3.5/3.6/3.8, Qwen4, Inkling, or Mistral`. Update
`generic_qwen_and_flint_reject_tools` to assert the Qwen3.x family is mentioned while
non-Qwen generic rejection remains.

- [ ] **Step 2: Update capability docs**

- `README.md` native tool-calling row: include Qwen3.5/3.6/3.8 with links to the
  existing Qwen3.5/3.6 and Qwen3.8 recipes.
- `AGENTS.md` line 260: state that forced `tool_choice` requires a native tool-calling
  model (`Qwen3.5/3.6/3.8`, `Qwen4`, `Inkling`, or `Mistral`).

- [ ] **Step 3: Run the complete verification suite**

Run:

```bash
cargo test --locked -p tokenizer
cargo test --locked -p serve --no-default-features
```

Expected: both PASS with zero failures. Also run:

```bash
git diff --check origin/main...HEAD
git status --short --branch
```

Expected: no whitespace errors; only the intended commits/files on the branch.

- [ ] **Step 4: Commit**

```bash
git add crates/serve/src/http.rs README.md AGENTS.md
git commit -m "docs: advertise Qwen3.x native tool calling"
```

## Self-Review Notes

- Spec coverage: tokenizer/capability (Task 1), protocol-only mm tokenization and
  guards (Task 2), exact renderer/tool history/prefix hints/prompt integration (Task 3),
  streaming (Task 4), buffered collectors and panic removal (Task 5), and docs/diagnostics
  (Task 6).
- Type consistency: `qwen_tool_call_ids()` is the only source of tool-tag pairs;
  `mm_protocol_tokens` is the only opt-in for protocol tokenization on image prompts;
  `collect_chat_text()` appends tool calls as its seventh return value.
- The two existing generic-regression tests are retargeted rather than deleted, so
  non-Qwen forced-choice and literal-markup behavior remain covered.
- No task touches GPU kernels, model graphs, or inference quantization.