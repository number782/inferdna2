# Round 87 handoff — Qwen4 wired through Runner/Session/CLI; objective met

Goal: Qwen4-35B-A3B bring-up (goal-18dd0681, round 6/8). **Runner/Session/CLI
wiring done**: `run`, `bench`, `serve`, `chat` all work for `qwen4exp` on the
default GPU path; same-window faster than llama b13413 `-t 16` on prompt
(2.65-3.2x), decode (1.30-1.33x) and prompt+gen total (1.85-2.08x), with
oracle ids unchanged.

## What landed
- **`qwen4_cpu.rs`**: `last_logits` (set by `step`), `max_ctx` +
  `set_max_ctx`/`max_ctx` (context check uses `max_ctx`), `prefill(ids)`,
  `decode_token(t)`, `logits()`, `pos()`, `set_pos(pos)` (only 0/reset;
  other positions log and are ignored — GDN/QSA state cannot roll back).
- **`runner.rs`**: `Runner::Qwen4(Qwen4Cpu)` + arms for config, kv=F16,
  max_ctx, chunk=1, prefill, decode_token, logits, reset, pos, set_pos;
  verify_drafts errors; no snapshot/profile/calibration/image/tap support.
- **`session.rs`**:
  - `Session::open`: `Gguf::open` -> `ModelConfig::from_gguf`; if arch
    `qwen4exp`, calls `open_qwen4(tok,cfg)` **before** creating the shared
    `Vulkan` context.
  - `open_qwen4`: rejects `--spec prompt|draft|mtp` (Auto -> Off); ctx
    default 16384 clamped to native `context_length`; `Qwen4Cpu::open(model)`
    (split-GGUF `GgufSet` + default GPU offload), `set_max_ctx(ctx)`; builds
    Session with `Runner::Qwen4`, `spec_mode=Off`, no draft/muse_draft.
  - `generate`: forces `reuse=0` for `Runner::Qwen4` -> full prompt replay
    per call (no prefix cache/snapshots yet). `runner.prefill_with_snapshots`
    uses the default branch (`prefill` + empty snapshots), `logits` /
    `decode_token` drive the baseline sampling loop.
- **CLI**: removed the early `run_qwen4_cpu` branch and helper; `run` now
  goes through `Session` (sampling, stops, `--prompt-ids`, `--dump-logits`).
  `bench`, `serve`, `chat` all use `Session` and work for qwen4exp.
- **Tokenizer** (`inferdna2-tokenizer`): strips `{%- generation -%}` /
  `{%- endgeneration -%}` (Qwen4 template uses 4-token dash form); Qwen4
  Jinja hits unsupported minijinja methods (`message.get`, map `.get`), so
  `render_chat` falls back to built-in Qwen3 ChatML formatter for
  `pre == "qwen4"` (logged). `--raw`, `run`, `/v1/completions` bypass the
  template.

## Evidence (same window, no GW2, RX 6600M, default GPU path)
| | Qwen4 | llama b13413 `-t 16` | speedup |
|---|---|---|---|
| prompt, 5 tok | run 643.6 ms (7.8 t/s); bench 863.3 / 717.4 ms (5.8 / 7.0 t/s; 143-172 ms/tok) | 2291.8 ms (458.4 ms/tok, 2.18 t/s) | **2.65-3.2x** |
| decode, 8 tok | run 1000.2 ms (125.0 ms/step, 8.0 t/s); bench 123.2 / 120.9 ms/step (8.11 / 8.27 t/s) | 1123.9 ms (160.6 ms/tok, 6.23 t/s) | **1.30-1.33x** |
| prompt+gen | 1.64 s (run) / 1.69-1.85 s (bench) | 3.42 s timed / 3.47 s wall | **1.85-2.08x** |
| load | 2.4-2.5 s CPU dense + 7.6-7.8 s GPU | ~14 s warm in this window | faster |
- `run` oracle (prompt ids `[760,6511,314,9338,369]`): ids
  `[11751,13,561,6511,314,9338,369,11751]` (7/8 exact; 8th top-2 near-tie);
  logits `17.591297 / 16.203793 / 16.121712 / 15.904122 / 15.318514`.
- `bench --prompt 'The capital of France is' --raw --max-new 8 --runs 2`:
  prefill 863.3 / 717.4 ms (5.8 / 7.0 t/s), gen 123.2 / 120.9 ms/tok
  (8.11 / 8.27 t/s); overall 6.3 prefill / 8.19 gen t/s.
- `serve` (`serve <shard1> --host 127.0.0.1 --port 8211`): `/health` ok;
  `/v1/completions` prompt `The capital of France is`, max_tokens 8,
  temp 0 -> 5 prompt tok (869 ms) + 8 gen tok (987 ms, 8.1 t/s), wall 1.9 s,
  text ` Paris. The capital of France is Paris`; `logprobs` is `null`
  (server does not implement logprobs).
- `chat` (piped `The capital of France is`, `--max-new 4 --temp 0`):
  ChatML fallback logged; 18 prompt tok (2788 ms) + 4 gen (434 ms, 9.2 t/s),
  output `The capital of France`.
- Same-window llama (`llama-server -m shard1 -c 512 -t 16 -ngl 99
  --no-warmup`, port 8100): prompt 2.18 t/s, decode 6.23 t/s, wall 3.474 s,
  ids ending `524`; `tools/ref/r87_llama_samewindow.json`.
- Stage/other timings as in round 86 (attn 0.07 s, ffn+head 0.01 s, MoE
  0.06-0.08 s, PLE 0.01 s).

## Tests / artifacts
- Workspace exit 0 (`r87_workspace_tests.txt`): engine **43 passed + 7
  ignored**, gguf 7, model 1, serve 6, tokenizer 2.
- CPU oracle 46.63 s pass; GPU oracle 14.11 s pass (`r87_*oracle.txt`).
- `r87_run.{out,err}`, `r87_bench.txt`, `r87_serve.{err,out}` +
  `r87_serve_result.json` + `r87_serve_query.py`, `r87_chat.txt`,
  `r87_llama.{err,out}` + `r87_llama_samewindow.json` + `r87_llama_query.py`,
  `r87_template.py` + `r87_qwen4_chat_template.txt`, `r87_build.err`,
  `r87_check.err`, `r87_docs*.py`, `round87_handoff.md`.
- No leftover processes.

## Known limits / optional follow-ups (not required for the speed target)
- No Qwen4 prompt-prefix reuse/snapshots (stateful GDN/QSA; full replay per
  request; multi-turn chat works but re-prefills the whole conversation).
- `--spec prompt|draft|mtp` rejected; `blk.40` MTP head not wired (would
  need extra GPU dense/MoE work; optional decode speedup).
- QSA selection/attention and MoE cache-miss copy remain host/PCIe; grouped
  MoE/QSA GPU / copy+gateup merged submit would add decode margin.
- Server `logprobs` not implemented; Qwen4 Jinja chat template renders via
  built-in ChatML fallback (unsupported map `.get` methods); raw completions
  unaffected.
- Parity: 7/8 greedy ids exact, 8th is a top-2 near-tie (`11751` vs llama
  `524`, GPU logits > CPU by tiny amounts); GPU logits within ~1e-5.
