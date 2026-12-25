# Round 132 — token-id history positive demo (non-canonical generation)

Follow-up to round 131's `token_history_r131.md`: on canonical generations the
history is a no-op (generated ids == re-encode). This round found and ran a
**non-canonical** Qwen4 generation and measured a real multi-turn prefix-reuse
win. Scripts/logs: `scan_work/r132_history_demo_q4.py` (+ `.log`),
`scan_work/r132_hist_probe.py`, `scan_work/r132_q4_probe.py`.

## How to force a non-canonical token sequence

Qwen4 tokenizer: `"is"` = token `284`; canonical re-encode of `"is"×24` is only
12 tokens (`"isis"` merges), while the model can generate token `284` 24 times
via `logit_bias {"284": 25}`, `temperature 0.6`, `seed 1`, `max_tokens 24`.
Debug log: `[history] record: ids=24 reencode=12 equal=false content="is"×24`.

## 2-turn Qwen4 result (`r132_history_demo_q4.log`)

Same prompt both servers: turn 1 `"What is the capital of France? Answer with
one short sentence."` + `logit_bias {"284":25}`, `temperature 0.6`, `seed 1`,
`max_tokens 24` → `finish_reason:"length"`, content `"is"×24` (48 chars, 24
generated ids); turn 2 adds that assistant content + `"And Italy? Answer with
one short sentence."`, `temperature 0`.

| mode | turn1 prompt/gen | turn2 prompt | cached | new | content2 |
|---|---|---:|---:|---:|---|
| history ON | 36 / 24 | **81** | **59** | **22** | `The capital of Italy is Rome.` |
| history OFF (`INF_TOKEN_HISTORY=0`) | 36 / 24 | 69 | 36 | 33 | `The capital of Italy is Rome.` |

- **cached_tokens +23** (36→59), prefill suffix 33→22 tokens; turn-1 output
  identical, turn-2 output identical.
- Debug: `sanitize enabled=true overrides=1`, `record ids=24 reencode=12
  equal=false`. With history, the prompt contains the exact 24 generated ids
  (`81` prompt tokens = 36 + 24 + trailer/new user); without it the content
  re-encodes to 12 ids (`69`), and the LCP with the previous KV already ends
  at the assistant header (`cached=36`, Qwen4 effort-off history prefix matches
  the generation scaffold). With the override LCP extends through 23 of the 24
  content tokens (`cached=59`).
- **Qwen3 non-think cannot benefit** (same non-canonical trick id 285): its
  generation prompt ends with the think scaffold (`\n\n\n\n`), which history
  rendering omits, so LCP still stops at the assistant header (`cached=21`
  ON and OFF even though `sanitize overrides=1`; `r132_history_demo.log`).
  This matches round 131's analysis; Qwen4 effort-off is the beneficiary.
- Natural/canonical generations (plain prompt: `The capital of France is
  Paris.`; 6 sampled prompts) had `ids == re-encode` and delta 0, so the gain is
  conditional on non-canonical tokenization — but real when it occurs.
- No code changes required this round beyond what round 131 wired
  (`encode_with_overrides` + `history.rs` + `handle_chat` sanitize/record);
  probes were read-only live tests. `INF_TOKEN_HISTORY=0` disables; debug via
  `INF_TOKEN_HISTORY_DEBUG=1`.
