p = r'docs/M6_RESULTS.md'
s = open(p, encoding='utf-8').read()
old = 'Status: **round 86 done:'
assert old in s
new = ('Status: **round 87 done: Qwen4 wired through Runner/Session/CLI — `run`, `bench`, `serve`, `chat` all work; '
       'same-window faster than llama b13413 `-t 16` on prompt (2.65-3.2x), decode (1.30-1.33x) and prompt+gen total '
       '(1.85-2.08x).** `Qwen4Cpu` gained `prefill`/`decode_token`/`logits`/`pos`/`set_pos`/`max_ctx`; `Runner::Qwen4` '
       'in `runner.rs`; `Session::open` detects `qwen4exp` from the GGUF before the dense/Muse/qwen35 dispatch and '
       '`open_qwen4` builds the session (ctx default 16384 clamped native; spec off only; full prompt replay per call '
       'because GDN/QSA state has no rollback/snapshot). CLI `run` early qwen4 branch removed: `run` goes through '
       '`Session` (sampling/stop/`--dump-logits`); `bench`, `serve` and `chat` use Session too. Tokenizer strips '
       '`{%- generation -%}`/`{%- endgeneration -%}` and falls back to built-in ChatML for qwen4 Jinja until its '
       'method calls are supported. Evidence: run oracle ids unchanged `[11751,13,561,6511,314,9338,369,11751]` '
       '(7/8 exact, 8th top-2 near-tie), prompt 643.6 ms (7.8 t/s), gen 1000.2 ms/8 (125.0 ms/step, 8.0 t/s); bench '
       'prefill 717-863 ms/5 (5.8-7.0 t/s), gen 121-123 ms/tok (8.1-8.3 t/s); serve completion 5 prompt (869 ms) + 8 '
       'gen (987 ms, 8.1 t/s), wall 1.9 s, text ` Paris. The capital of France is Paris`; chat (ChatML fallback) 18 '
       'prompt tok 2788 ms + 4 gen 434 ms. Same-window llama b13413 `-t 16`: prompt 2291.8 ms/5 = 458.4 ms/tok '
       '(2.18 t/s), decode 1123.9 ms/8 = 160.6 ms/tok (6.23 t/s), wall 3.47 s. Tests: workspace engine 43 + 7 ignored, '
       'gguf 7, model 1, serve 6, tokenizer 2; CPU oracle 46.6 s, GPU oracle 14.1 s. round 86 done:')
s = s.replace(old, new, 1)
old2 = '### 2.74 Round 70: Muse-Glimmer-1.5-30B text decoder (CPU backend)'
assert old2 in s
log = '''- Round 87: Qwen4 wired through Runner/Session/CLI (`run`, `bench`, `serve`,
  `chat`).
  - `qwen4_cpu.rs`: `last_logits`, `max_ctx` (+ `set_max_ctx`/`max_ctx`),
    `prefill`, `decode_token`, `logits`, `pos`, `set_pos` (only position 0 /
    reset; stateful GDN/QSA has no rollback); `step` stores `last_logits`.
  - `qwen4exp` config/Runner: `Runner::Qwen4(Qwen4Cpu)` in engine
    `runner.rs` + arms (config, kv F16, max_ctx, chunk 1, prefill,
    decode_token, logits, reset, pos, set_pos; spec verify errors; no
    snapshot/calibration/profile).
  - `session.rs`: `Session::open` probes `ModelConfig::from_gguf`; on arch
    `qwen4exp` calls `open_qwen4(tok,cfg)` before creating the shared Vulkan
    context. `open_qwen4`: rejects `--spec prompt|draft|mtp` (auto -> off),
    ctx default 16384 clamped to native, `Qwen4Cpu::open(model)` (split-GGUF
    aware), sets max ctx, builds Session with `Runner::Qwen4`; `generate`
    forces `reuse=0` for `Runner::Qwen4` (full prompt replay; no prefix reuse).
  - CLI: removed early `run_qwen4_cpu` branch + helper; `run` now uses
    Session (sampling/stop/`--dump-logits`/`--prompt-ids`); `bench`, `serve`,
    `chat` all use Session.
  - tokenizer: strip `{%- generation -%}` / `{%- endgeneration -%}` tags;
    qwen4 chat template hits unsupported minijinja methods (`message.get`,
    `map.get`) -> fall back to built-in Qwen3 ChatML formatter (logged).
  - Evidence: run oracle ids unchanged `[11751,13,561,6511,314,9338,369,
    11751]`; prompt 643.6 ms (7.8 t/s), gen 1000.2 ms/8 = 125.0 ms/step
    (8.0 t/s). Bench: prefill 863.3/717.4 ms (5.8/7.0 t/s), gen 123.2/120.9
    ms/tok (8.11/8.27 t/s), overall 6.3/8.19 t/s. Serve: completion 5 prompt
    (869 ms) + 8 gen (987 ms, 8.1 t/s), wall 1.9 s, text ` Paris. The capital
    of France is Paris`; `/health` ok; logprobs null (server doesn't
    implement). Chat: 18 prompt tok 2788 ms + 4 gen 434 ms (9.2 t/s), output
    `The capital of France`, template fallback logged.
  - Same-window llama b13413 `-t 16` (port 8100, -c512): prompt 2291.8 ms/5
    = 458.4 ms/tok (2.18 t/s), decode 1123.9 ms/8 = 160.56 ms/tok (6.23
    t/s), wall 3.474 s; ids `[...524]`. Speedups: prompt 2.65-3.2x, decode
    1.30-1.33x, total 1.85-2.08x.
  - Tests: workspace exit 0 (engine 43 + 7 ignored, gguf 7, model 1, serve 6,
    tokenizer 2); CPU oracle 46.63 s; GPU oracle 14.11 s; no leftover
    processes.

'''
s = s.replace(old2, log + old2, 1)
old3 = '## 3. Results (same measurement window; GW2 sharing the GPU)'
assert old3 in s
sec = '''### 2.91 Round 87: Qwen4 wired through Runner/Session/CLI (`run`, `bench`, `serve`, `chat`)

**Wiring.**
- `Qwen4Cpu` (`qwen4_cpu.rs`): `last_logits` (set by `step`), `max_ctx` +
  `set_max_ctx`/`max_ctx` (context check in `step` uses `max_ctx` instead of
  the native length), `prefill(ids)`, `decode_token(t)`, `logits()`, `pos()`,
  `set_pos(pos)` (position 0 resets; other mismatching positions log and are
  ignored — GDN/QSA state cannot roll back).
- `Runner::Qwen4(Qwen4Cpu)` in `crates/inferdna2-engine/src/runner.rs` with
  arms for config/kv F16/max_ctx/chunk 1/prefill/decode_token/logits/reset/
  pos/set_pos; `verify_drafts` errors ("speculative decoding is not yet
  supported with the qwen4exp backend"); no snapshots, calibration, profile,
  image, or tap support.
- `Session::open` (`crates/inferdna2-serve/src/session.rs`): `Gguf::open`
  reads shard-1 metadata/tokenizer; if arch is `qwen4exp`, `open_qwen4`
  runs before the shared Vulkan context is created: spec must be Off/Auto
  (Auto becomes Off; prompt/draft/mtp rejected), ctx defaults to 16384 and is
  clamped to native context, `Qwen4Cpu::open(model)` opens the 2-shard
  `GgufSet` + GPU offload, `set_max_ctx(ctx)`. `Session::generate` forces
  `reuse = 0` for `Runner::Qwen4`: every request replays the full prompt
  from reset (stateful GDN/QSA; no prefix cache/snapshots yet).
- **CLI**: removed the early `run_qwen4_cpu` branch/helper; `run` now uses
  `Session` like every other arch (sampling, stops, `--prompt-ids`,
  `--dump-logits`). `bench`, `serve`, `chat` all open `Session` and work for
  qwen4exp.
- **Tokenizer** (`inferdna2-tokenizer`): strip `{%- generation -%}` /
  `{%- endgeneration -%}` (Qwen4 template uses those tags); the Qwen4 Jinja
  template still hits unsupported minijinja calls (`message.get` / map
  `.get`), so `render_chat` falls back to the built-in Qwen3 ChatML formatter
  for `pre == "qwen4"` (logged). `--raw`/`run` and serve `/v1/completions`
  do not use the template.

**Evidence (same window, no GW2, RX 6600M, default GPU path).**
| | Qwen4 | llama b13413 `-t 16` | speedup |
|---|---|---|---|
| prompt (5 tok) | run 643.6 ms (7.8 t/s); bench 863.3 / 717.4 ms (5.8 / 7.0 t/s; 143-172 ms/tok) | 2291.8 ms (458.4 ms/tok, 2.18 t/s) | **2.65-3.2x** |
| decode (8 tok) | run 1000.2 ms (125.0 ms/step, 8.0 t/s); bench 123.2 / 120.9 ms/step (8.11 / 8.27 t/s) | 1123.9 ms (160.6 ms/tok, 6.23 t/s) | **1.30-1.33x** |
| prompt+gen | 1.64 s (run) / 1.69-1.85 s (bench) | 3.42 s timed / 3.47 s wall | **1.85-2.08x** |
| load | 2.4-2.5 s CPU dense + 7.6-7.8 s GPU | ~14 s warm in this window | faster |

- `run` oracle: prompt ids `[760,6511,314,9338,369]` -> ids
  `[11751,13,561,6511,314,9338,369,11751]` (7/8 exact, 8th top-2 near-tie);
  logits `17.591297 / 16.203793 / 16.121712 / 15.904122 / 15.318514`.
- `bench --prompt 'The capital of France is' --raw --max-new 8 --runs 2`:
  prefill 863.3 / 717.4 ms (5.8 / 7.0 t/s), gen 123.2 / 120.9 ms/tok
  (8.11 / 8.27 t/s); overall prefill 6.3 t/s, gen 8.19 t/s.
- `serve`: `/health` ok; `/v1/completions` with prompt `The capital of
  France is`, max_tokens 8, temp 0 -> 5 prompt tok (869 ms) + 8 gen tok
  (987 ms, 8.1 t/s), wall 1.9 s, text ` Paris. The capital of France is
  Paris`; `logprobs` is `null` in the response (server does not implement
  it).
- `chat` (piped input, `--max-new 4 --temp 0`): template fallback logged;
  18 prompt tokens (2788 ms) + 4 gen (434 ms, 9.2 t/s), output `The capital
  of France`.
- llama same-window (`llama-server -m shard1 -c 512 -t 16 -ngl 99
  --no-warmup`): prompt 2.18 t/s, decode 6.23 t/s, wall 3.474 s, ids ending
  `524`; oracle JSON `tools/ref/r87_llama_samewindow.json`.

**Tests.** Workspace exit 0: engine **43 passed + 7 ignored**, gguf 7,
model 1, serve 6, tokenizer 2; ignored CPU oracle 46.63 s, GPU oracle
14.11 s; no leftover processes. Artifacts: `r87_run.{out,err}`,
`r87_bench.txt`, `r87_serve.{err,out}`, `r87_serve_result.json`,
`r87_chat.txt`, `r87_llama_samewindow.json`, `r87_*oracle.txt`,
`r87_workspace_tests.txt`.

**Known limits / optional next:**
- No prompt-prefix reuse for qwen4 (full replay; affects multi-turn chat
  prompt cost) — snapshots or state rollback needed.
- `--spec prompt|draft|mtp` rejected; MTP head `blk.40` not wired (optional
  for more decode speed).
- QSA selection/attention and MoE cache-miss copy still host/PCIe; grouped
  MoE/QSA GPU not needed for the current target.
- Server `logprobs` and full Qwen4 Jinja template rendering not implemented
  (chat uses built-in ChatML fallback).

## 3. Results (same measurement window; GW2 sharing the GPU)'''
s = s.replace(old3, sec, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)

# README
p = r'README.md'
s = open(p, encoding='utf-8').read()
s = s.replace('rounds 70-86 Muse-Glimmer text decoder', 'rounds 70-87 Muse-Glimmer text decoder')
s = s.replace('(rounds 70-86, CPU backend)', '(rounds 70-87, CPU backend)')
s = s.replace('See M6 sections 2.74-2.90 and', 'See M6 sections 2.74-2.91 and')
old = '''  M6 §2.90 /
  `tools/ref/round86_handoff.md`.'''
assert old in s
new = '''  M6 §2.90 /
  `tools/ref/round86_handoff.md`.
- **Qwen4 Runner/Session/CLI wiring (round 87)**: `Runner::Qwen4` +
  `Session::open_qwen4`; `run`, `bench`, `serve` and `chat` all work for
  qwen4exp (split GGUF, default GPU path; spec off only, full prompt replay;
  Qwen4 chat uses built-in ChatML fallback). Same-window vs llama b13413
  `-t 16`: prompt 2.65-3.2x, decode 1.30-1.33x, prompt+gen 1.85-2.08x;
  ids unchanged. M6 §2.91 / `tools/ref/round87_handoff.md`.'''
s = s.replace(old, new, 1)
old = '''Round 86 (Qwen4 dense GPU + batching + expert cache): prompt 169-179 ms/tok,
decode 123-125 ms/step, faster than llama `-t 16` (391/141 ms/tok); oracle
unchanged; M6 §2.90, `tools/ref/round86_handoff.md`.'''
assert old in s
new = old + '''
Round 87 (Qwen4 Runner/Session/CLI): run/bench/serve/chat wired; same-window
llama `-t 16` prompt 2.65-3.2x, decode 1.30-1.33x, total 1.85-2.08x; ids
unchanged; M6 §2.91, `tools/ref/round87_handoff.md`.'''
s = s.replace(old, new, 1)
old = '''+1.56-1.61x; default GPU dense+MoE+head; CLI `run`; Runner/Session/serve
+wiring pending; `docs/QWEN4_ORACLE.md`).'''
assert old in s
new = '''+1.56-1.61x; default GPU dense+MoE+head; Runner/Session/CLI wired: `run`,
+`bench`, `serve`, `chat` (round 87; spec/MTP and prefix reuse pending);
+`docs/QWEN4_ORACLE.md`).'''
s = s.replace(old, new, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)

# STRETCH
p = r'docs/STRETCH_STATUS.md'
s = open(p, encoding='utf-8').read()
s = s.replace('# Stretch objective status (rounds 1-86)', '# Stretch objective status (rounds 1-87)', 1)
s = s.replace('M6_RESULTS 2.29-2.90', 'M6_RESULTS 2.29-2.91', 1)
old = '| Qwen4-35B-A3B GSQ-RCO (IQ3_XXS, 2 shards) | **Faster than llama (round 86)**: GPU dense (1,173 MiB) + batched GEMVs + 32-slot expert cache, default; prompt 169-179 ms/tok, decode 123-125 ms/step; ids 7/8 exact + 8th near-tie | b13413 `-t 16`: prompt 391.3 ms/tok, decode 141.35 ms/tok (2.2-2.3x / 1.13-1.15x slower); 8th oracle id 524; `docs/QWEN4_ORACLE.md` | **target reached on prompt+decode+total; Runner/Session/serve/bench wiring next** |'
assert old in s
new = '| Qwen4-35B-A3B GSQ-RCO (IQ3_XXS, 2 shards) | **Wired + faster than llama (round 87)**: `Runner::Qwen4` + `Session`; run/bench/serve/chat; GPU dense+MoE+head, batched GEMVs, 32-slot cache; prompt 143-172 ms/tok, decode 121-125 ms/step; ids 7/8 exact + 8th near-tie | same-window b13413 `-t 16`: prompt 458.4 ms/tok, decode 160.6 ms/tok (ours 2.65-3.2x / 1.30-1.33x faster; total 1.85-2.08x); 8th oracle id 524; `docs/QWEN4_ORACLE.md` | **objective met; optional MTP/prefix-reuse/GPU-QSA** |'
s = s.replace(old, new, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)

# ARCHITECTURE
p = r'docs/ARCHITECTURE.md'
s = open(p, encoding='utf-8').read()
s += '''
- **ADR-24 — Qwen4 in Runner/Session/CLI (`run`, `bench`, `serve`, `chat`)
  (round 87).** `Qwen4Cpu` exposes the stateful forward as a Runner backend:
  `prefill(ids)`, `decode_token(t)`, `logits()`, `pos()`, `set_pos(pos)`
  (only 0/reset is meaningful), `max_ctx`/`set_max_ctx`. `Runner::Qwen4`
  forwards the shared Runner methods; speculation/snapshot/profile/image are
  unsupported and return errors/no-ops. `Session::open` first reads shard-1
  GGUF metadata: if `arch == "qwen4exp"`, `open_qwen4` builds the session
  directly (before the shared `Vulkan` context): ctx default 16384 clamped
  to native, spec only Off/Auto (others rejected), `Qwen4Cpu::open(model)`
  opens the 2-shard `GgufSet` + default GPU offload, `max_ctx` set. Because
  GDN/QSA state is recurrent and has no snapshot/rollback yet,
  `Session::generate` forces `reuse = 0` for `Runner::Qwen4`; each request
  replays the full prompt and chat/multi-turn works without prefix reuse.
  CLI `run` no longer has a qwen4 special case: it goes through `Session`
  (sampling, stops, `--prompt-ids`, `--dump-logits`); `bench`, `serve` and
  `chat` use Session as for other models. Tokenizer strips Qwen4's
  `{%- generation -%}`/`{%- endgeneration -%}` tags and falls back to the
  built-in ChatML formatter for qwen4 Jinja (unsupported map `.get` calls);
  raw prompts and `/v1/completions` bypass the template. Same-window
  evidence vs llama b13413 `-t 16`: prompt 458.4 -> 143-172 ms/tok (2.65-3.2x
  faster), decode 160.6 -> 121-125 ms/step (1.30-1.33x), prompt+gen 3.42 ->
  1.64-1.85 s (1.85-2.08x); oracle ids unchanged (7/8 exact, 8th top-2
  near-tie). Workspace green: engine 43 + 7 ignored, gguf 7, model 1,
  serve 6, tokenizer 2; CPU oracle 46.6 s, GPU oracle 14.1 s.
'''
open(p, 'w', encoding='utf-8', newline='').write(s)

# ENGINE_FLOW
p = r'docs/ENGINE_FLOW.md'
s = open(p, encoding='utf-8').read()
s = s.replace('## 4b. Example: muse-glimmer (rounds 70-86, CPU backend)', '## 4b. Example: muse-glimmer (rounds 70-87, CPU backend)', 1)
anchor = "   - The flow's fast/missing split records the reusable capability pattern and"
assert anchor in s
add = '''- Round 87 Qwen4 Runner/Session/CLI: `Runner::Qwen4` + `Session::open_qwen4`
  (split GGUF, default GPU, spec off only, full prompt replay); `run`,
  `bench`, `serve`, `chat` work. Same-window vs llama `-t 16`: prompt
  2.65-3.2x, decode 1.30-1.33x, total 1.85-2.08x; ids unchanged; Qwen4 chat
  uses ChatML fallback. M6 2.91 / `round87_handoff.md`.
'''
s = s.replace(anchor, add + anchor, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)

for path, txt in [
    (r'docs/REQUIREMENTS.md', '''

**Round 87 (Qwen4 Runner/Session/CLI; M6 2.91).** `Runner::Qwen4` + `Session::open_qwen4`; `run`/`bench`/`serve`/`chat` wired for qwen4exp; spec off only, full prompt replay (stateful GDN/QSA), Qwen4 chat falls back to built-in ChatML. Same-window vs llama b13413 `-t 16`: prompt 458.4 -> 143-172 ms/tok (2.65-3.2x), decode 160.6 -> 121-125 ms/step (1.30-1.33x), prompt+gen 3.42 -> 1.64-1.85 s (1.85-2.08x); oracle ids unchanged. Workspace green; CPU oracle 46.6 s, GPU oracle 14.1 s.
'''),
    (r'docs/IMPLEMENTATION_PLAN.md', '''

**Round 87 (Qwen4 Runner/Session/CLI; M6 2.91).** Runner::Qwen4, Session::open_qwen4, run/bench/serve/chat; same-window prompt 2.65-3.2x / decode 1.30-1.33x / total 1.85-2.08x vs llama -t16; ids unchanged; tests green.
'''),
    (r'docs/m6_validation.txt', '''

Round 87 (Qwen4 Runner/Session/CLI)
- Runner::Qwen4(Qwen4Cpu), Session::open_qwen4 (split GGUF, ctx
  default 16384 clamped, spec off only, full replay), CLI run/bench/serve/chat.
- run oracle: ids [11751,13,561,6511,314,9338,369,11751]; prompt 643.6 ms
  (7.8 t/s), gen 1000.2 ms/8 (125.0 ms/step, 8.0 t/s).
- bench: prefill 863.3/717.4 ms (5.8/7.0 t/s), gen 123.2/120.9 ms/tok
  (8.11/8.27 t/s); overall 6.3 prefill / 8.19 gen t/s.
- serve: 5 prompt (869 ms) + 8 gen (987 ms, 8.1 t/s), wall 1.9 s, text
  ' Paris. The capital of France is Paris'; logprobs null.
- chat: ChatML fallback; 18 prompt tok 2788 ms + 4 gen 434 ms, output
  'The capital of France'.
- same-window llama b13413 -t 16: prompt 2291.8 ms/5 (458.4 ms/tok, 2.18
  t/s), decode 1123.9 ms/8 (160.56 ms/tok, 6.23 t/s), wall 3.474 s.
- tests: workspace exit 0 (engine 43 + 7 ignored, gguf 7, model 1, serve 6,
  tokenizer 2); CPU oracle 46.63 s, GPU oracle 14.11 s.
''')]:
    open(path, 'a', encoding='utf-8', newline='').write(txt)

p = r'docs/QWEN4_ORACLE.md'
s = open(p, encoding='utf-8').read()
s += '''
## Round 87 same-window benchmark (Runner/Session/CLI wired)
llama b13413 `-t 16` (server, `-c 512 -ngl 99 --no-warmup`, port 8100):
prompt 2291.8 ms/5 = 458.4 ms/tok (2.18 t/s); decode 1123.9 ms/8 = 160.56
ms/tok (6.23 t/s); wall 3.474 s; ids `[11751,13,561,6511,314,9338,369,524]`.
Qwen4 default (Session path):
- `run`: prompt 643.6 ms (7.8 t/s), gen 1000.2 ms/8 (125.0 ms/step, 8.0 t/s).
- `bench` (2 runs): prompt 863.3 / 717.4 ms (5.8 / 7.0 t/s; 143-172 ms/tok),
  gen 123.2 / 120.9 ms/tok (8.11 / 8.27 t/s); overall 6.3 / 8.19 t/s.
- `serve`: `/v1/completions` 5 prompt (869 ms) + 8 gen (987 ms, 8.1 t/s),
  wall 1.9 s, text ` Paris. The capital of France is Paris`; `logprobs` null.
- `chat`: 18 prompt tok (2788 ms) + 4 gen (434 ms), ChatML fallback.
Speedups vs llama `-t 16`: prompt **2.65-3.2x**, decode **1.30-1.33x**,
prompt+gen **1.85-2.08x**. Load: 2.4-2.5 s CPU + 7.6-7.8 s GPU.
Known limits: spec (prompt/draft/MTP) rejected; no prompt-prefix reuse;
server logprobs unsupported; Qwen4 Jinja chat template uses ChatML fallback.
'''
open(p, 'w', encoding='utf-8', newline='').write(s)

p = r'docs/QWEN4_BRINGUP_PLAN.md'
s = open(p, encoding='utf-8').read()
old = '**Round 86 progress (faster than llama reached):**'
assert old in s
new = '''**Round 87 progress (Runner/Session/CLI wired):** `Runner::Qwen4`
(`Qwen4Cpu::prefill/decode_token/logits/pos/set_pos/max_ctx`) +
`Session::open_qwen4`; CLI `run` now goes through Session; `bench`, `serve`,
`chat` work. Spec off only, full prompt replay (stateful GDN/QSA), Qwen4 chat
uses built-in ChatML fallback until its Jinja template methods are supported.
Same-window vs llama `-t 16`: prompt 2.65-3.2x, decode 1.30-1.33x, total
1.85-2.08x; ids unchanged; workspace green; CPU oracle 46.6 s / GPU oracle
14.1 s. Optional next: prefix reuse/snapshots, MTP, full chat template,
server logprobs, more decode margin.
**Round 86 progress (faster than llama reached):**'''
s = s.replace(old, new, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)
print('r87 docs updated')
