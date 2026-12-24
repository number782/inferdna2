def rw(p, pairs):
    s = open(p, encoding='utf-8').read()
    for old, new in pairs:
        assert old in s, f'{p}: anchor not found: {old[:100]!r}'
        s = s.replace(old, new, 1)
    open(p, 'w', encoding='utf-8', newline='').write(s)


rw('README.md', [
    ('non-streaming `logprobs`/`top_logprobs` (chat; `logprobs: N` for completions),\n`response_format: {"type":"json_object"}` constrained JSON-object decoding\n(grammar-masked sampling; streaming supported; no `json_schema`), sampling (`temperature`, `top_p`,\n`top_k`, `min_p`, penalties, `seed`, `stop`, `stop_token_ids`), `usage` with\n`cached_tokens`, GGUF Jinja chat templates (`enable_thinking`), constrained\nJSON-object mode (`response_format`; byte grammar + token mask, no schema),\nand Muse vision `image_url` (data/file/local; no HTTP fetch).',
     'non-streaming `logprobs`/`top_logprobs` (chat; `logprobs: N` for completions),\n`response_format: {"type":"json_object"}` constrained JSON-object decoding\n(byte grammar + token mask; streaming supported; syntax-only, no `json_schema`),\nsampling (`temperature`, `top_p`, `top_k`, `min_p`, penalties, `seed`, `stop`,\n`stop_token_ids`), `usage` with `cached_tokens`, GGUF Jinja chat templates\n(`enable_thinking`), and Muse vision `image_url` (data/file/local; no HTTP\nfetch).'),
])

rw('docs/STATUS.md', [
    ('   (FIFO queue), no auth, no continuous batching, no tool-calling/JSON-mode\n   API, no streaming logprobs (non-streaming `logprobs`/`top_logprobs` is\n   supported since round 121), no model hot-swap; `/v1/models` lists sibling\n   GGUFs; the `model` field is ignored.',
     '   (FIFO queue), no auth, no continuous batching, no tool-calling/`json_schema`\n   API, no streaming logprobs (non-streaming `logprobs`/`top_logprobs` since\n   round 121 and `response_format: json_object` constrained decoding since\n   round 123 are supported), no model hot-swap; `/v1/models` lists sibling\n   GGUFs; the `model` field is ignored.'),
])

rw('docs/REQUIREMENTS.md', [
    ('- **Out of scope at v1:** LoRA adapters, training/quantisation tools, HTTP\n  image fetch for vision, tools/JSON-mode/logprobs server API (still open).',
     '- **Out of scope at v1:** LoRA adapters, training/quantisation tools, HTTP\n  image fetch for vision, tools/`json_schema`/grammar server API (still open;\n  non-streaming logprobs and `json_object` constrained decoding landed in\n  rounds 121/123).'),
    ('  `cached_tokens`; sampling/stop/penalties; vision `image_url` for Muse;\n  templates from GGUF. No tools/JSON-mode/logprobs; no auth.',
     '  `cached_tokens`; sampling/stop/penalties; non-streaming `logprobs`;\n  `response_format: json_object` constrained decoding (syntax-only); vision\n  `image_url` for Muse; templates from GGUF. No tools/`json_schema`; no auth.'),
])

rw('docs/MODELS/qwen3.md', [
    ('request fields include `model`, `messages`/`prompt`, sampling fields, `stop`, `stream`, `chat_template_kwargs.enable_thinking`. Limits: **single-flight** (one generation at a time, FIFO queue), one model per process, `model` field echoed but not used for routing, `/v1/models` lists sibling GGUFs, no tools/JSON mode/logprobs/auth.',
     'request fields include `model`, `messages`/`prompt`, sampling fields, `stop`, `stream`, `chat_template_kwargs.enable_thinking`, non-streaming `logprobs`/`top_logprobs`, and `response_format: {"type":"json_object"}` (round-123 byte-grammar constrained decoding; streaming supported; syntax-only). Limits: **single-flight** (one generation at a time, FIFO queue), one model per process, `model` field echoed but not used for routing, `/v1/models` lists sibling GGUFs, no tools/`json_schema`/streaming-logprobs/auth.'),
    ('7. **Serve limitations:** single-flight, one model per process, no tools/JSON mode/logprobs/auth/rate limiting or continuous batching; `/v1/models` lists siblings though only one is served; `model` is ignored.',
     '7. **Serve limitations:** single-flight, one model per process, no tools/`json_schema`/streaming-logprobs/auth/rate limiting or continuous batching; non-streaming `logprobs` and `json_object` constrained decoding are supported; `/v1/models` lists siblings though only one is served; `model` is ignored.'),
])
print('round 123 docs cleanup done')
