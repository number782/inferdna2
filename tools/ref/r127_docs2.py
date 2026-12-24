def rw(p, pairs):
    s = open(p, encoding='utf-8').read()
    for old, new in pairs:
        assert old in s, f'{p}: anchor not found: {old[:120]!r}'
        s = s.replace(old, new, 1)
    open(p, 'w', encoding='utf-8', newline='').write(s)


rw('docs/ARCHITECTURE.md', [
    ('  `<tool_call>` (Qwen3 JSON / Qwen4 XML) parsing into `message.tool_calls`\n  (round 126; no `json_schema`/streaming deltas); SSE',
     '  `<tool_call>` (Qwen3 JSON / Qwen4 XML) parsing into `message.tool_calls`\n  (round 126; `stream:true`+tools buffers generation then emits SSE\n  `delta.tool_calls` chunks, round 127); SSE'),
    ('`n=1`, no `json_schema`/\n  arbitrary grammar (only `json_object`/`text`), no streaming tool-call deltas.',
     '`n=1`, no `json_schema`/\n  arbitrary grammar (only `json_object`/`text`), no incremental tool-call deltas\n  (streaming tools are buffered). Sampling also accepts `logit_bias` (added to\n  raw logits before logprobs/masking/sampling; baseline loop only, rejected with\n  speculation).'),
])

rw('docs/MODELS/qwen3.md', [
    ('`response_format: {"type":"json_object"}` (round-123 byte-grammar constrained decoding; streaming supported; syntax-only), and `tools`/`tool_choice` (round 126: pass-through to the GGUF template, non-streaming `<tool_call>` parsing to `message.tool_calls`/`finish_reason:"tool_calls"`, tool-result round-trips). Limits: **single-flight** (one generation at a time, FIFO queue), one model per process, `model` field echoed but not used for routing, `/v1/models` lists sibling GGUFs, no `json_schema`/streaming tool-call deltas/streaming-logprobs/auth.',
     '`response_format: {"type":"json_object"}` (round-123 byte-grammar constrained decoding; streaming supported; syntax-only), `tools`/`tool_choice` (round 126: pass-through to the GGUF template, `<tool_call>` parsing to `message.tool_calls`/`finish_reason:"tool_calls"`, tool-result round-trips; round-127 `stream:true`+tools buffers then emits SSE `delta.tool_calls` chunks), and `logit_bias` (round 127: token-id additive bias -100..100 before logprobs/masking/sampling). Limits: **single-flight** (one generation at a time, FIFO queue), one model per process, `model` field echoed but not used for routing, `/v1/models` lists sibling GGUFs, no `json_schema`/incremental tool-call deltas/streaming-logprobs/auth.'),
    ('7. **Serve limitations:** single-flight, one model per process, no `json_schema`/streaming tool-call deltas/streaming-logprobs/auth/rate limiting or continuous batching; non-streaming `logprobs`, `json_object` constrained decoding and non-streaming `tools` (Qwen3 JSON `<tool_call>` form) are supported; Qwen3-0.6B live weather tool + tool-result round trip validated round 126; `/v1/models` lists siblings though only one is served; `model` is ignored.',
     '7. **Serve limitations:** single-flight, one model per process, no `json_schema`/incremental tool-call deltas/streaming-logprobs/auth/rate limiting or continuous batching; non-streaming `logprobs`, `json_object` constrained decoding, `logit_bias`, and `tools` (Qwen3 JSON `<tool_call>` form; non-stream + buffered stream) are supported; Qwen3-0.6B live weather tool + tool-result round trip validated round 126; streaming tool deltas/live Qwen3 validated round 127; `/v1/models` lists siblings though only one is served; `model` is ignored.'),
])

rw('docs/MODELS/qwen4.md', [
    ('decode **30.1 → 29.4 ms**, both `" The capital"` (single pair; default stays off pending a 4096 A/B).',
     'decode **30.1 → 29.4 ms**, both `" The capital"` (single pair; default stays off pending a 4096 A/B). Round-127 4096/8k A/B and 16k/32k e2e were **blocked**: Qwen4 GPU init failed `vkAllocateMemory` even at ctx 512 while desktop/game apps held VRAM (no valid full-GPU run); rerun when the GPU is free.'),
    ('`cargo test --release --workspace` (round 126: engine **61 passed + 19 ignored**, gguf 10, model 3, serve 30, tokenizer 7; 111 passed total).',
     '`cargo test --release --workspace` (round 127: engine **61 passed + 19 ignored**, gguf 10, model 3, serve **37**, tokenizer 7; 118 passed total).'),
    ('[124](../../tools/ref/round124_handoff.md), [125](../../tools/ref/round125_handoff.md), [126](../../tools/ref/round126_handoff.md); [PRIOR_ART.md](../PRIOR_ART.md) §6',
     '[124](../../tools/ref/round124_handoff.md), [125](../../tools/ref/round125_handoff.md), [126](../../tools/ref/round126_handoff.md), [127](../../tools/ref/round127_handoff.md); [PRIOR_ART.md](../PRIOR_ART.md) §6'),
])

rw('docs/IMPLEMENTATION_PLAN.md', [
    ('  `<tool_call>` parsing, tool-result round-trip; 400 stream+tools/json_object+\n  tools); remaining: `json_schema`, streaming tool-call deltas, `tool_choice`\n  enforcement, token-id history; keep single-flight contract documented.',
     '  `<tool_call>` parsing, tool-result round-trip; buffered `stream:true`+tools\n  SSE `delta.tool_calls`, round 127; 400 json_object+tools); `logit_bias`\n  added round 127; remaining: `json_schema`, incremental tool-call deltas,\n  `tool_choice` enforcement, token-id history; keep single-flight contract\n  documented.'),
])

print('round 127 docs part 2 updated')
