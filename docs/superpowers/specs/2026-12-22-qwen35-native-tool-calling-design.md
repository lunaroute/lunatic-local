# Qwen3.x native tool calling on all generation surfaces

## Intent and why

Add native OpenAI/Anthropic-style tool calling for the served Qwen3.5, Qwen3.6 and Qwen3.8
families (`qwen35` and `qwen35moe`). Today a Qwen3.x request can carry `tools`, but the
generic renderer drops the schemas and the decoder treats any tool markup as ordinary content.
That makes these models unusable as the generation half of an agent loop even though their
official chat templates support it.

The target is the same user-facing behavior already available on Qwen4, Inkling and Mistral:
the model can request a tool, the client can execute it, and the follow-up request can return
the result through the same API.

## Goals

- Qwen3.5/3.6/3.8 dense and MoE checkpoints (`qwen35`, `qwen35moe`) expose native tool calling
  on `/v1/chat/completions`, `/v1/responses` and `/v1/messages`.
- Tool declarations reach the prompt in the shared Qwen3.x format.
- Assistant tool calls are returned as:
  - `message.tool_calls` and SSE `delta.tool_calls` on chat completions;
  - `function_call` output items and their streaming events on Responses;
  - `tool_use` content blocks and their streaming events on Anthropic Messages.
- Multi-turn history works on every surface: prior assistant calls and tool results are
  rendered as native Qwen3.x tool protocol, not flattened into ad-hoc text.
- Parallel tool calls, reasoning/content before a call, and termination/finish reasons
  follow the existing surface conventions. Prose after a call (including between parallel
  calls) is not emitted on either transport, matching Qwen4 and the official Qwen3.x
  instruction not to add a suffix after a function call.
- All three backends inherit the feature because the change lives in `serve`; no CUDA,
  Vulkan or Metal kernel work is needed.
- `/v1/messages/count_tokens` and the user-facing capability documentation reflect the new
  support.

## Non-goals and anti-goals

- Do not change Qwen4, Inkling, Mistral, Nemotron, Flint, Hunyuan or Glimmer behavior.
- Do not add support for older Qwen2/Qwen3 LLM engines that the server does not load.
- Do not reimplement version-specific reasoning-instruction prose. Qwen3.5/3.6/3.8 share the
  tool protocol, while their reasoning-history defaults differ. Keep the existing generic
  renderer's content-only history for ordinary turns; only tool-bearing multi-step history
  needs the native assistant/tool rendering described below. This avoids unreliable
  model-version sniffing.
- Do not enforce `required` or a specifically named `tool_choice`. As on Qwen4 today, `none`
  removes the tool schemas and other non-`none` forms are accepted without hard constraint.
- No silently ignored `tools`, raw `<tool_call>` or `<tool_response>` markup leaking as
  message content for supported models, or `unreachable!()` panics in a non-streaming
  endpoint.
- No byte changes to ordinary, tool-free Qwen3.x prompts: existing prompts, prefix-cache
  behavior and tests must remain stable.

## Constraints

- Reuse the existing rich-message parsing, tool-call body parsing and SSE formatting code
  rather than creating a second toolchain.
- Keep the new renderer responsible only for differences that matter to Qwen3.x. The
  generated call format is the same `<function=...>` / `<parameter=...>` format already
  parsed for Qwen4.
- Preserve the existing prompt-injection guards: user/tool text must not be able to turn
  literal `<tool_call>`, `<tool_response>`, `</tool_response>`, `<|...|>`, image-sentinel
  or data-guard text into control tokens.
- Keep prefix-cache hints valid: any `base_end`, `pre_gen_end`, breakpoint or session
  boundary must point at a real rendered token boundary. The leading system/tools block is
  part of the base.
- The worktree currently has no local model checkpoints. Protocol tests must use synthetic
  tokenizers/token streams; real-checkpoint validation is a follow-up, not a claim made by
  the unit tests.
- The shared tool protocol is verified against the official `chat_template.jinja` files for
  Qwen3.5-4B, Qwen3.6-27B, Qwen3.6-35B-A3B, Qwen3.8-27B and Qwen3.8-Flash-Next (Hugging
  Face, checked 2026-12-22). They all use the `<tools>` declaration block,
  `<function=...>` / `<parameter=...>` calls and grouped `<tool_response>` results. Their
  differences are in reasoning-history handling, not the tool protocol.

## Approaches considered

### A. Dedicated Qwen3.x chat module (chosen)

Keep Qwen4's renderer untouched and add a Qwen3.x renderer that implements the shared
official Qwen3.5/3.6/3.8 tool protocol. Reuse the common rich-message and tool-call parsing
pieces, then make the generic decoder and buffered collectors tool-capable.

This isolates Qwen4 regressions, gives the Qwen3.x template differences one clear home,
and preserves Qwen3.x's existing generic buffered path instead of inheriting Qwen4's
different empty-content behavior.

### B. Generalize `qwen4_chat` into a shared Qwen renderer

This would deduplicate rendering, but it would make Qwen4's well-tested encoder conditional
on model family. Tool-result grouping and reasoning-history rules differ enough that the
conditionals would be error-prone. Rejected in favor of isolation.

### C. Minimal tools-as-text overlay

Append tool schemas to the existing generic prompt and parse generated `<tool_call>` text,
leaving prior tool results flattened. This is smaller, but it does not implement the
official multi-turn protocol and would be less reliable for agent loops. Rejected as a
production design, though it would be a reasonable throwaway spike.

## Design

### 1. Canonical capability and tokenizer support

Add a `Tokenizer::is_qwen35()` capability (the name follows the existing `qwen35` /
`qwen35moe` engine family naming and covers both). Set it from:

- GGUF `general.architecture` equal to `qwen35` or `qwen35moe`;
- HF `model_type`/`text_config.model_type` beginning with `qwen35` or `qwen3_5`.

The GGUF architecture is the source of truth for served checkpoints. The HF fallback keeps
the synthetic tokenizer and any future HF path consistent. Qwen4 detection remains separate.

Add one canonical decoder predicate, e.g.:

```rust
Tokenizer::qwen_tool_call_ids(&self) -> Option<(u32, u32)>
```

It returns `Some((open, close))` only when `(self.is_qwen4 || self.is_qwen35)` **and both**
`<tool_call>` and `</tool_call>` resolve through `special_id()`. A missing pair must not
leave a half-enabled tool parser. Use this predicate everywhere:

- `ChatPhase::new()` for streaming;
- `parse_qwen4_generated_ids()` for buffered Qwen4;
- buffered Qwen3.x collector behavior;
- capability checks before rendering a tool-bearing Qwen3.x prompt.

There is a second tokenizer issue: `tokenizer.json` may list `<tool_call>`,
`<tool_response>`, `<think>` and their closing tags as added tokens with `"special": false`
(official Qwen3.5 HF tokenizers do this). `special_id()` finds them through `id_of`, but
`tokenize_segment(text, true)` only scans `self.specials`, so rendering those tags as text
silently splits them into ordinary BPE pieces.

Add a **protocol-aware tokenizer entry point** (name left to the builder) with these
properties:

- It recognizes all added protocol tokens, including `"special": false` entries, when
  tokenizing renderer-owned protocol segments.
- Existing `encode()`, `encode_ordinary()`, `tokenize_segment()` and `is_special_id()`
  behavior stays unchanged, so generic non-tool prompts and Qwen4 prompts do not change.
- The new Qwen3.x renderer uses it for `allow_special = true` segments on the text path.
  Guarded user/tool/schema-data segments still use `allow_special = false`.

The image pipeline needs an explicit tokenization mode rather than "if `tok.is_qwen35()`".
`Engine::split_prompt_with_images()` and `tokenize_rendered_chunk_with()` also serve
ordinary Qwen3.x image prompts, which must keep their current tokenization. Add a
`protocol_tokens: bool` (or equivalent) to the mm payload and thread it through
`PreparedPrompt.mm` and `QueuedGenReq.mm` to `split_prompt_with_images()`. The Qwen3.x tool
renderer sets it to `true`; every ordinary/generic/Qwen4/Inkling/Mistral renderer sets it
to `false`. With the flag on, unguarded scaffold spans use the protocol-aware tokenizer and
guarded data spans use `allow_special = false`; with it off, behavior is exactly today's.
Use the same mode for the provisional `est_ids` computation in `prepare_prompt()`.

If the canonical predicate is `None` and a Qwen3.x request needs the tool renderer, return
a clear 400 rather than rendering a protocol the decoder cannot parse. "Needs the tool
renderer" means non-empty effective tools **or** tool history. A `tool_choice: "none"`
request with no tool history follows the ordinary path and does not trigger this error.

### 2. New `qwen35_chat` module

Add `crates/serve/src/qwen35_chat.rs` for shared Qwen3.x rendering.

It reuses, rather than duplicates:

- `Qwen4Message`, `Qwen4ContentPart`, `parse_rich_messages()` and the existing tool
  argument normalization/parsing;
- `EncodeSegment` and the tokenizer's protocol-aware segment encoding;
- `parse_tool_call_markup()` for generated `<function=...>` call bodies;
- the existing image-sentinel rendering path, so Qwen3.x vision inputs can coexist with
  tools.

`normalize_tools()` and any other small Qwen4 helpers needed for safe segment rendering may
be widened from private to `pub(crate)`, but Qwen4 output must stay byte-identical.

#### Exact tool-declaration block

When effective tools are non-empty, the prompt starts with one synthetic system message:

```text
<|im_start|>system
# Tools

You have access to the following functions:

<tools>
<one compact JSON tool object per line>
</tools>

If you choose to call a function ONLY reply in the following format with NO suffix:

<tool_call>
<function=example_function_name>
<parameter=example_parameter_1>
value_1
</parameter>
<parameter=example_parameter_2>
This is the value for the second parameter
that can span
multiple lines
</parameter>
</function>
</tool_call>

<IMPORTANT>
Reminder:
- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags
- Required parameters MUST be specified
- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after
- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls
</IMPORTANT>
```

The static instructions and literal example are renderer-owned `allow_special = true` text,
so the protocol-aware tokenizer resolves the example's `<tool_call>` / `</tool_call>` tags
to their token IDs. The client-supplied JSON schema lines inside `<tools>...</tools>` are
**data**: `allow_special = false` on the text path and guarded on the image path, exactly
as in `qwen4_chat::render_tools_block()`. A tool name/description/schema containing
`<|im_end|>`, `<tool_call>`, `<tool_response>` or `IMAGE_SENTINEL` must not become a
control token or an extra image slot.

System-message handling:

- If the first rich message is a non-empty `system`/`developer` message, append `\n\n` and
  its trimmed content inside this same system block.
- If there is no real system message, or its content is empty, do not add the `\n\n`
  suffix.
- Additional leading `system` messages are merged into the same block with `\n\n`
  separators rather than making the whole request fail.
- A system message later in the conversation is rendered in place as
  `<|im_start|>system\n{content}<|im_end|>\n`; it is never dropped.
- Close the synthetic/leading block with `<|im_end|>\n`. If tool history is the only
  reason for the rich path, there are no effective tools, and there is no system message,
  emit no leading system block at all and leave `base_end = None`.

#### Ordinary turns

User messages render as:

```text
<|im_start|>user
{trimmed content}<|im_end|>
```

Assistant messages render as:

```text
<|im_start|>assistant
{optional multi-step thinking block}{trimmed content}{zero or more tool calls}<|im_end|>
```

For a multi-step tool exchange, an assistant message after the last real user query uses:

```text
<think>
{reasoning_content or empty}
</think>

```

before its text content. Earlier assistant messages render content only; this is the
shared Qwen3.5-style rule and does not import Qwen4's `preserve_thinking` behavior.

For an assistant message with tool calls:

- If the first call has non-empty trimmed text content before it, insert `\n\n` between
  the content and `<tool_call>`.
- If the first call has no text content, start `<tool_call>` immediately.
- Insert one `\n` between consecutive calls.
- Each call is:

```text
<tool_call>
<function=NAME>
<parameter=KEY>
VALUE
</parameter>
</function>
</tool_call>
```

String argument values are emitted raw; arrays, objects, booleans and numbers are emitted
as compact JSON. This is the Qwen3.6/3.8 rule and gives the same round-trip behavior as
the existing parser (JSON first, string fallback).

#### Tool-result turns

Do not use Qwen4's tool messages or reorder tool results by call ID. Render each
consecutive run of tool messages as one user turn, in input order:

```text
<|im_start|>user
<tool_response>
{trimmed result content}
</tool_response>
<tool_response>
{second result}
</tool_response><|im_end|>
```

There is one `\n` between `</tool_response>` and the next `<tool_response>`, and no extra
newline between the final `</tool_response>` and `<|im_end|>`.

#### Generation suffix and media

The prompt ends with:

```text
<|im_start|>assistant
{Engine::chat_effort_scaffold(effort)}
```

Image parts become the existing `IMAGE_SENTINEL`, but only in renderer-owned segments.
The multimodal payload carries the `protocol_tokens = true` mode so
`split_prompt_with_images()` tokenizes scaffolding with the protocol-aware tokenizer and
guarded user/tool/schema data without special recognition. `prepare_prompt()` continues
to verify that the sentinel count equals the supplied image count.

### 3. Prompt preparation and endpoint inputs

Keep `prepare_prompt()`'s existing signature. Derive Qwen3.x capability internally from
`tok.is_qwen35()`; do not add an `is_qwen35` parameter.

Keep the existing Qwen4, Inkling and Mistral branches unchanged. For Qwen3.x, use the new
renderer only when:

```text
!is_qwen4
&& dialect == ModelDialect::Qwen
&& tok.is_qwen35()
&& (!effective_tools.is_empty() || rich_history_has_tool_calls_or_tool_results)
```

where `effective_tools` is the normalized tools array after `tool_choice: "none"` filtering
and `rich_history_has_tool_calls_or_tool_results` means any assistant tool call or any
`tool` message after `parse_rich_messages()`. Tool-free requests with no tool history stay
on the existing `Engine::render_chat_effort()` path, which is what keeps them
byte-identical.

The rich path must handle all three request shapes:

- chat completions: OpenAI `tools` and `tool_calls`/tool messages;
- Responses: `responses_input_to_chat()` already converts flat Responses tools,
  `function_call` and `function_call_output` items into chat-shaped values;
- Anthropic Messages: `parse_rich_messages()` already converts `tool_use` and
  `tool_result` blocks and Anthropic `input_schema` tool definitions.

`prepare_prompt()` receives a chat-shaped `messages` array for every surface: the Responses
handler passes the `messages` in its synthesized body (not the original `input` array), and
the other handlers pass their own `messages` array. Build the rich history with
`parse_rich_messages(req.system.as_deref(), &v["messages"])` so tool calls, tool results and
media are retained. The flattened `req.messages` pairs are only for the ordinary fast path
and must not be used to reconstruct tool structure.

The existing generic `tool_forced` 400 must exempt exactly
`!is_qwen4 && dialect == ModelDialect::Qwen && tok.is_qwen35()` (the same predicate as the
rich renderer), not bare `tok.is_qwen35()`. Forced `tool_choice` with no tools is then
accepted on the ordinary path, matching Qwen4. If the tool renderer is needed and
`tok.qwen_tool_call_ids()` is `None`, return 400 with an explicit
"tokenizer lacks <tool_call>/</tool_call> tokens" message.

For rich prompts, compute prefix hints from the actual rendered segments:

- `base_end`: after the leading synthetic tools/system block, including the tools-only
  case with no real system message; retain the existing `>= 64` threshold used by every
  other `PromptHints::base_end` site;
- `pre_gen_end`: immediately before `Engine::chat_effort_scaffold(effort)`, matching the
  generic Qwen3.x logic so restore does not mismatch the non-echoed scaffold; keep the
  existing `>= prefix_cache::MIN_ANCHOR_LEN` threshold;
- `breakpoints`: client cache-control boundaries and the last assistant turn end;
- `session_key`: preserve the explicit client-key override, otherwise use
  `session_key_from_region(ids, base_end.unwrap_or(0),
  first_turn_end.or(base_end).unwrap_or(ids.len()))`, the same stable region used by the
  Qwen4 and Inkling rich renderers. Do not use `ids.len()` directly: an agent's session key
  must not change on every appended turn;
- image/sentinel prompts keep the existing default-hint behavior because their `ids` are
  only an estimate.

For the ordinary fast path, leave existing hint calculation untouched.

### 4. Streaming decode

`ChatPhase` uses `tok.qwen_tool_call_ids()` so Qwen3.x and Qwen4 each get an all-or-nothing
tool parser. The existing `OpenAiDelta::ToolCall` path in
`drive_openai_chat_stream_inner()` remains the single streaming implementation.

No endpoint-specific parser or new analyzer state is needed:

- `sse_openai` already emits `delta.tool_calls` and `finish_reason: "tool_calls"`;
- `sse_responses` already turns the delta into `function_call` output items/events;
- `sse_anthropic` already turns it into `tool_use` blocks/events.

### 5. Buffered decode and panic removal

Keep Qwen3.x on the existing generic buffered paths rather than routing it through Qwen4's
`parse_qwen4_generated_ids()` branch. This preserves generic empty-content and stop
behavior and ensures buffered output is derived from the same delta driver as streaming.

Make the two generic collectors tool-aware:

- `collect_chat_text()` returns the collected tool calls in addition to reasoning/text;
  the generic `/v1/chat/completions` branch adds `message.tool_calls` and uses the
  driver's `tool_calls` finish reason;
- `collect_anthropic_text_message()` appends `tool_use` blocks for collected calls and
  reports `stop_reason: "tool_use"` when the driver finish is `tool_calls`, preserving its
  existing response shape and `output_tokens` accounting. Each `tool_use.input` is the
  parsed JSON object from `OpenAiDelta::ToolCall::arguments`, not a JSON-encoded string.
  Emit the fallback empty `text` block only when
  `blocks.is_empty() && tool_calls.is_empty()`, so a tool-only turn does not gain a
  spurious `text: ""` block.

Neither collector may have an `unreachable!()` arm for `OpenAiDelta::ToolCall`; that is
the panic guard now provided by construction. `/v1/responses` buffered already collects
`OpenAiDelta::ToolCall` and already builds `function_call` output items.

`parse_qwen4_generated_ids()` remains Qwen4-only for buffered Qwen4 requests and must use
the same canonical `qwen_tool_call_ids()` predicate so Qwen4 cannot be left half-enabled
either.

### 6. Edge semantics

- `tool_choice: "none"` (OpenAI string or Anthropic `{"type":"none"}`) drops the tool
  schemas and uses the ordinary path unless tool history itself requires the rich renderer.
- Forced `tool_choice` is accepted on Qwen3.x but not enforced, matching Qwen4. A request
  with forced `tool_choice` and empty/absent tools follows the ordinary path rather than
  the generic 400.
- Malformed or unclosed tool calls follow the existing Qwen4 rule: no partial call is
  emitted on streaming completion; a closed but unparsable call is dropped rather than
  exposed as raw markup.
- Stop-sequence precedence stays unchanged: an explicit stop match reports `stop` /
  `stop_sequence`, even if a complete call was already emitted.
- Parallel calls receive monotonically increasing indices. Content after the first call is
  intentionally dropped rather than emitted as a later assistant content block; this is the
  existing Qwen4 contract and must be covered by Qwen3.x streaming/buffered parity tests.
- Content before the first call is preserved verbatim on both transports, including a
  `\n\n` after `</think>`. Do not add a Qwen3.x-only trimming rule. A whitespace-only
  pre-call content block is therefore possible and must be asserted, not accidentally
  normalized. Tool-free generic buffered chat keeps `content: ""` for an empty response;
  it must not acquire Qwen4's `content: null` behavior.
- Image parts in user/tool history keep using the existing sentinel/guard machinery. Add
  `<tool_response>` and `</tool_response>` to `guard_data_segment()`'s risky markers so
  literal text cannot become protocol tokens on the multimodal path.

### 7. Documentation and diagnostics

- Update the generic forced-`tool_choice` error text to mention Qwen3.5/3.6/3.8 alongside
  Qwen4, Inkling and Mistral.
- Update `AGENTS.md`'s native tool-calling sentence and `README.md`'s native tool-calling
  row to include Qwen3.5/3.6/3.8.

## Verification plan

Add focused tests in the `serve` crate:

1. **Tokenizer and capability**
   - Qwen3.5 and Qwen35-MoE GGUF/HF fixtures report the Qwen3.x capability; Qwen4 and
     non-Qwen dialects remain distinct.
   - A tokenizer fixture with `"special": false` `<tool_call>`, `</tool_call>`,
     `<tool_response>`, `</tool_response>`, `<think>` and `</think>` added tokens proves
     the protocol-aware path emits their exact IDs while `tokenize_segment()` behavior is
     unchanged.
   - `tokenize_rendered_chunk_with()` (or its new mode-aware form) emits those IDs only
     when the mm payload requests protocol tokenization. With the ordinary mode, the same
     Qwen3.x prompt is tokenized exactly as before.
   - `qwen_tool_call_ids()` returns `Some` only when both IDs resolve; a tokenizer with
     only one tag returns `None` and cannot swallow a tool-free stream.
   - `guard_data_segment()` wraps literal `<tool_response>` and `</tool_response>` data.

2. **Capability/renderer**
   - A plain Qwen3.x prompt is byte-identical to `render_chat_effort()` and uses the
     ordinary path.
   - Tools render the exact block above, including the tools-only case with no system
     message.
   - A tool name/description/schema containing `<|im_end|>`, `<tool_call>`,
     `<tool_response>` or `IMAGE_SENTINEL` remains data: it produces neither control
     tokens nor an extra image slot.
   - Empty, multiple leading, and mid-conversation system messages follow the merge rules
     above.
   - Assistant calls, parallel-call newlines and grouped tool results match the exact
     framing above, including string versus non-string argument values.
   - `tool_choice: "none"` removes schemas and does not 400.
   - Missing tool-call IDs return 400 only when the rich tool renderer is required.
   - Rich prompts have valid `base_end` (`>= 64`), `pre_gen_end`
     (`>= MIN_ANCHOR_LEN`), `breakpoints` and `session_key`; non-tool prompts keep the old
     hint values. Two turns of one tool conversation produce the same `session_key`.

3. **Streaming protocol**
   - A synthetic Qwen3.x token stream yields reasoning/content/tool calls, parallel
     indices, `finish == "tool_calls"`, and no raw `<tool_call>` in content.
   - Content before the first call (including `\n\n` after `</think>`) is preserved;
     content between/after calls is dropped consistently on both transports.
   - Stop-sequence and malformed/unclosed-call behavior matches Qwen4.
   - Chat SSE, Responses SSE and Anthropic SSE tests assert their native tool events.

4. **Buffered protocol and collectors**
   - Chat completions returns `message.tool_calls` and `finish_reason: "tool_calls"`;
     an empty tool-free response remains `content: ""`.
   - Responses returns `function_call` output items.
   - Anthropic returns `tool_use` blocks with object `input` and
     `stop_reason: "tool_use"`, with no spurious empty text block on a tool-only turn.
   - Direct `collect_anthropic_text_message()` calls with Qwen3.x token streams do not
     panic and preserve their existing text-only behavior.
   - `/v1/messages/count_tokens` reflects the tool-bearing prompt.

5. **Existing tests to retarget**
   - `generic_qwen_and_flint_reject_tools` must use a non-Qwen3.5 tokenizer (for example
     `nemotron_h`) so it continues to exercise the forced-`tool_choice` rejection for
     generic non-tool models. Add a separate Qwen3.x forced-choice test, including a
     Qwen3.5 tokenizer paired with `ModelDialect::Flint` to prove the exemption uses the
     full renderer predicate.
   - `qwen35_and_flint_chat_and_messages_route_only_a_leading_reasoning_span` must use a
     non-Qwen3.5 tokenizer for the old literal `<tool_call>`-as-content assertion; add
     dedicated Qwen3.x tool-call assertions instead.

6. **Regression gates**
   - Existing Qwen4, Inkling and Mistral tool tests stay green, including canonical
     all-or-nothing tool-ID handling.
   - Generic non-Qwen forced-`tool_choice` behavior is unchanged.
   - All existing `serve` tests pass with `--no-default-features` in this environment;
     GPU-independent protocol tests are the authoritative coverage for this change.

## Calls left to the builder

- Exact names/signatures for the protocol-aware tokenizer helper and the small
  segment-finalization helper, provided ordinary tokenization stays unchanged and the
  public API stays small.
- Whether the synthetic fixtures live in `qwen35_chat.rs` unit tests or the existing
  `http.rs`/`pure.rs` test modules, as long as every surface and the retargeted generic
  regressions are covered.
- The exact internal representation of segment marks, provided all hint boundaries are
  asserted.