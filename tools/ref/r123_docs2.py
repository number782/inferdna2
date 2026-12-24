def rw(p, pairs):
    s = open(p, encoding='utf-8').read()
    for old, new in pairs:
        assert old in s, f'{p}: anchor not found: {old[:100]!r}'
        s = s.replace(old, new, 1)
    open(p, 'w', encoding='utf-8', newline='').write(s)


rw('docs/PRIOR_ART.md', [
    ('   bench 2.40→0.89 ms at 2040 cells; 2058 prefill 56.9→52.6 s, decode\n   36.7→32.7 ms; outputs identical. *Next:* batched Qwen4 prefill B=8..32 on',
     '   bench 2.40→0.89 ms at 2040 cells; 2058 prefill 56.9→52.6 s, decode\n   36.7→32.7 ms; outputs identical. *Also round 123:* `response_format:\n   json_object` constrained decoding (own byte FSM + per-state allowed-token\n   mask; root object only; streaming; syntax-only; no schema/tools; Qwen3-0.6B\n   live). *Next:* batched Qwen4 prefill B=8..32 on'),
    ('   + verify rows; tiled/radix `qsa_select` for ≥4k.',
     '   + verify rows; tiled/radix `qsa_select` for ≥4k; tools/JSON-schema.'),
])

rw('tools/ref/README.md', [
    ('| 113–122 | `round113_handoff.md` … `round122_handoff.md` | docs restructure (goal 6); flow registry (Qwen4/Qwen35-MoE/femto), Qwen4 real chat template, template tests, long-prefix reuse validation, cross-model smoke, engine-list prior-art scan, verified deep reads, Qwen4 headless prefill, multi-track prefix cache, `/slots`+`/metrics` diagnostics, persisted snapshots, logprobs, split-K QSA attention |',
     '| 113–123 | `round113_handoff.md` … `round123_handoff.md` | docs restructure (goal 6); flow registry (Qwen4/Qwen35-MoE/femto), Qwen4 real chat template, template tests, long-prefix reuse validation, cross-model smoke, engine-list prior-art scan, verified deep reads, Qwen4 headless prefill, multi-track prefix cache, `/slots`+`/metrics` diagnostics, persisted snapshots, logprobs, split-K QSA attention, JSON-object constrained decoding |'),
])

p = 'docs/HISTORY/ROUNDS.md'
s = open(p, encoding='utf-8').read()
if '## Round 123' not in s:
    s = s.rstrip() + '''

## Round 123 — constrained JSON-object decoding (`response_format: json_object`)

- **New module `crates/inferdna2-serve/src/json_grammar.rs`:** byte-level FSM
  for JSON **objects** (root `{}` only; nested objects/arrays, strings with
  `\\" \\\\ \\/ \\b \\f \\n \\r \\t \\uXXXX`, number grammar
  `-?(0|[1-9]\\d*)(\\.\\d+)?([eE][+-]?\\d+)?`, `true`/`false`/`null`,
  whitespace); every token must keep the text a valid prefix; `is_complete()`
  only after root `}`. `JsonConstraint` caches allowed token ids per distinct
  state, scans raw token bytes, skips specials, adds EOS/EOT only when
  complete. `Tokenizer::token_bytes(id)` added (inverse byte encoder; literal
  bytes for control/user-defined; BPE only, `is_spm()` rejects).
- **Session:** `GenParams.json_object`; `json_token_bytes` cached per Session;
  baseline loop masks non-allowed logits to `-inf` before `sampler.sample`,
  restricts EOS/EOT to complete root, validates emitted token via `push_token`;
  rejects spec + json, json + logprobs, json + stop strings/token ids /
  `stop_on_eos=false`; works with streaming (SSE deltas assemble valid JSON).
- **Server:** `parse_response_format` (absent/`text` = off; `json_object`; any
  other/`json_schema` → 400); `build_params` carries flag; chat + completions
  validate json+logprobs / json+stop → 400.
- **Live Qwen3-0.6B Q4** (0.13–0.35 s/request): person keys; capital; nested
  tags array; `count/ratio/ok/nothing` types; Japanese `こんにちは`; streaming
  `{"answer": "4", "confidence": 0.95}`; json_schema/yaml/json+logprobs/
  json+stop all 400; plain chat unchanged; completions JSON valid. Qwen4 GPU
  live run at test time hit `vkAllocateMemory` failures (host fallback
  0.7 tok/s); first CPU-fallback request still produced valid
  `{"capital": "Paris", "country": "France"}` (72 s) — 248k vocab covered by
  unit tests + Qwen3 live, not a healthy Qwen4 GPU run.
- **Tests:** 4 grammar unit tests (`accepts_valid_json_objects`,
  `rejects_invalid_and_incomplete`, `prefixes_are_extendable`,
  `string_escape_state_machine`); serve **11 → 15**; overall engine 60+13
  ignored, gguf 10, model 3, tokenizer 4.
- **Docs:** OPERATIONS (request/response semantics, rejects, limits, live
  evidence, not-implemented list), README, ARCHITECTURE, qwen4, STATUS
  milestone/row/next steps, PLAN P3, PRIOR_ART §6, tools/ref README, handoff
  `round123_handoff.md`; links 0.
'''
    s = s.replace('# Round index — rounds 1–112 + follow-ups 113–122',
                  '# Round index — rounds 1–112 + follow-ups 113–123', 1)
    open(p, 'w', encoding='utf-8', newline='').write(s)
print('round 123 docs part 2 updated')
