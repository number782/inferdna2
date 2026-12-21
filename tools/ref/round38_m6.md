### 2.42 Round 38: hybrid prompt reuse for identical prompts and prefixes (dual snapshots)

**What landed.** Round-35 snapshot reuse only matched the *end-of-generation* state
exactly. `Session` now keeps **two** hybrid state snapshots (each = `pos`,
state bytes, and the logits at that position):
- `prefill_snapshot` saved right after prefill at `pos == prompt.len()` (state +
  logits for the last prompt token);
- `end_snapshot` saved at the end of `generate()` at `pos == runner.pos()` (state
  + logits for the next token).
Reuse selection: compute `lcp` between the new prompt and `kv_tokens`; try
`end_snapshot` first (extended chat prompts), then `prefill_snapshot` (identical
prompt or a prompt that is a prefix of the previous KV); restore when the
snapshot position equals `lcp` (or the legacy `reuse`). If `reuse ==
prompt.len()` the prefill suffix is empty and the stored snapshot logits are used
directly (no forward pass at all); otherwise the snapshot state is restored and
only the suffix is prefilled. Both snapshots are cleared on reset/error and
replaced after each request; snapshot/restore timing is outside the reported
`prefill_ms` (server log shows `0 ms prompt` for full reuse).

**Validation (`inferdna2 serve`, greedy `/v1/completions`, ctx 128).**
- Qwen3.5-4B dense (port 8097):
  - req1 prompt `"The capital of France is"` (5 tok): 0 cached, 5 new, **158 ms
    prompt**, 238 ms gen (33.6 tok/s), `" Paris.\nA. True\nB"`.
  - req2 identical: **5 cached, 0 new, 0 ms prompt**, 240 ms gen, identical
    output.
  - req3 extended prompt `"The capital of France is Paris.\nA. True\nB"` (13 tok):
    **12 cached, 1 new, 34 ms prompt**, 103 ms gen (39.0 tok/s),
    `". False\nAnswer"`.
  - req4 identical to req3: **13 cached, 0 new, 0 ms prompt**, 103 ms gen,
    identical output.
- qwen35moe 35B-A3B (port 8096):
  - req1 5 tok: 0 cached, 5 new, **829 ms prompt**, 651 ms gen (12.3 tok/s),
    `" Paris.\nThe capital of France is"`.
  - req2 identical: **5 cached, 0 new, 0 ms prompt**, 255 ms gen (31.4 tok/s —
    warm expert cache), identical output.
  - req3 extended 13 tok: **12 cached, 1 new, 69 ms prompt**, 490 ms gen
    (16.3 tok/s).
  - req4 identical to req3: **13 cached, 0 new, 0 ms prompt**, 255 ms gen
    (31.4 tok/s), identical output.
- `cargo build --release` clean; tests pass (gguf 3, engine 5, serve 2,
  tokenizer 1).

**Notes/limits.** Prefix reuse still requires the new prompt's common prefix with
`kv_tokens` to land exactly on a snapshot position (no arbitrary-position
rollback); if neither snapshot matches, the hybrid engine resets to position 0.
Two snapshots per session double host snapshot memory (dominated by the fixed
conv+delta state, e.g. ~70 MiB each for qwen35moe; up to ~340 MiB each for
qwen35 at ctx 4096 near full context due to the f32 KV prefix). MTP `blk.40`,
qwen4exp + split-GGUF, and qwen35moe copy/compute overlap remain open.

'''
