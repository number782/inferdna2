def rw(p, pairs):
    s = open(p, encoding='utf-8').read()
    for old, new in pairs:
        assert old in s, f'{p}: anchor not found: {old[:120]!r}'
        s = s.replace(old, new, 1)
    open(p, 'w', encoding='utf-8', newline='').write(s)


rw('docs/ARCHITECTURE.md', [
    ('  the root object closes; streaming supported); OpenAI `tools`/`tool_choice`',
     '  the root object closes; streaming supported); round-129 schema mode compiles\n  `json_schema` subset to an order-preserving byte NFA (required/optional\n  props, types, enums, arrays) sharing the same allowed-token mask cache; OpenAI `tools`/`tool_choice`'),
    ('  `<tool_call>` (Qwen3 JSON / Qwen4 XML) parsing into `message.tool_calls`\n  (round 126; `stream:true`+tools buffers generation then emits SSE\n  `delta.tool_calls` chunks, round 127); SSE',
     '  `<tool_call>` (Qwen3 JSON / Qwen4 XML) parsing into `message.tool_calls`\n  (round 126; `stream:true`+tools buffers generation then emits SSE\n  `delta.tool_calls` chunks, round 127; round-129 prose outside blocks kept as\n  `content`, emitted as a content delta before tool deltas); SSE'),
    ('`n=1`, no `json_schema`/\n  arbitrary grammar (only `json_object`/`text`), no incremental tool-call deltas\n  (streaming tools are buffered). Sampling also accepts `logit_bias` (added to',
     '`n=1`, no arbitrary JSON Schema beyond the documented subset (only\n  `json_object`/`text` or schema subset), no incremental tool-call deltas\n  (streaming tools are buffered). Sampling also accepts `logit_bias` (added to'),
])

rw('docs/MODELS/qwen3.md', [
    ('`response_format: {"type":"json_object"}` (round-123 byte-grammar constrained decoding; streaming supported; syntax-only), `tools`/`tool_choice`',
     '`response_format: {"type":"json_object"}` (round-123 byte-grammar constrained decoding) and `{"type":"json_schema"}` subset (round 129, schema-compiled NFA; declaration-order props/types/enums/arrays), `tools`/`tool_choice`'),
    ('`tools`/`tool_choice` (round 126: pass-through to the GGUF template, `<tool_call>` parsing to `message.tool_calls`/`finish_reason:"tool_calls"`, tool-result round-trips; round-127 `stream:true`+tools buffers then emits SSE `delta.tool_calls` chunks),',
     '`tools`/`tool_choice` (round 126: pass-through to the GGUF template, `<tool_call>` parsing to `message.tool_calls`/`finish_reason:"tool_calls"`, tool-result round-trips; round-127 `stream:true`+tools buffers then emits SSE `delta.tool_calls` chunks; round-129 prose outside blocks kept as `content`),'),
    ('no `json_schema`/incremental tool-call deltas/streaming-logprobs/auth.',
     'no general JSON Schema beyond the documented subset/incremental tool-call deltas/streaming-logprobs/auth.'),
    ('no `json_schema`/incremental tool-call deltas/streaming-logprobs/auth/rate limiting or continuous batching; non-streaming `logprobs`, `json_object` constrained decoding, `logit_bias`, and `tools`',
     'no general JSON Schema beyond the documented subset/incremental tool-call deltas/streaming-logprobs/auth/rate limiting or continuous batching; non-streaming `logprobs`, `json_object`, `json_schema` subset, `logit_bias`, and `tools`'),
])

rw('docs/MODELS/qwen4.md', [
    ('- **No prompt batching**: prefill is still token-by-token;',
     '- **Batched prefill (round 129 primitive only; e2e not wired):** `qwen4_gpu.rs` now has `batch_gemm` + shape-aware `batch_project` (`BatchGemm` for Q4_K/IQ/mHC-up/shared; Q5_K forced n32; `PackedGemv` for mHC-down `[8192→260]`/BF16/F32) with 16-row host-visible scratch (1.31 MiB). Validated vs per-row GEMV on real weights: max_abs ≤1.31e-5, max_rel ≤3.75e-6 (ignored `batch_gemm_bench`; engine ignored 19→20). Fair m=16 dense cases: 16 packed GEMVs 9.40 ms → hybrid **6.92 ms (1.36×; pure batch GEMM 10.15 ms 0.93×)**; qkv 2.19×, wq 2.10×, wo 1.50× (n32), mHC-up 1.50×, ssm_out 1.0×; mHC-down stays packed GEMV. **No `INF_QWEN4_BATCH` path yet** — layer-major wiring blocked by per-token `record_moe_gpu` fixed buffers/host syncs (~480/chunk), per-row QSA prep/select/attend (~160 syncs/chunk) and unbatched mHC/PLE; dense-only saving ~2.3 ms/token (~9 %) would be eaten by those syncs. Next: grouped MoE + batched mHC/QSA (or async per-row MoE with per-row buffers) before wiring. Report: [qwen4_batch_prefill_r129.md](../../tools/ref/qwen4_batch_prefill_r129.md).\n- **No prompt batching (token path)**: prefill is still token-by-token;'),
    ('`cargo test --release --workspace` (round 128: engine **61 passed + 19 ignored**, gguf 10, model 3, serve **37**, tokenizer 7; 118 passed total).',
     '`cargo test --release --workspace` (round 129: engine **61 passed + 20 ignored**, gguf 10, model 3, serve **54**, tokenizer 7; **135 passed total**).'),
    ('[127](../../tools/ref/round127_handoff.md), [128](../../tools/ref/round128_handoff.md); [PRIOR_ART.md](../PRIOR_ART.md) §6',
     '[127](../../tools/ref/round127_handoff.md), [128](../../tools/ref/round128_handoff.md), [129](../../tools/ref/round129_handoff.md); [PRIOR_ART.md](../PRIOR_ART.md) §6'),
])

print('round 129 docs part 2 updated')
