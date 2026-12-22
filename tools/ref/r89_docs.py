p = r'docs/M6_RESULTS.md'
s = open(p, encoding='utf-8').read()
old = 'Status: **round 88 done:'
assert old in s
new = ('Status: **round 89 done: GPU router + GPU PLE + load pre-warm; Qwen4 now beats llama.cpp '
       'CPU-only end-to-end (decode and prompt+gen, cold and warm) and on warm prompt; goal complete.** '
       'Router F32 GEMV runs inside the ffn mHC submit (`gemv_f32` reading `mhc_mix`, removing ~15-20 ms/tok '
       'of host matvec); full PLE pipeline on GPU (key/value f32 GEMVs 83 MiB, grouped RMSNorm, gate, gated norm, '
       'dilated conv + SiLU + residual; BF16 conv weights — `ple_conv_add` reads BF16 pairs; state on device, '
       'reset in `reset_gdn`); load-time pre-warm (`prefill(&[0])` then `reset()`, mirroring llama-server warmup) '
       'removes first-use descriptor/shader cost. Oracle GPU vs CPU maxdiff 1e-6; ids '
       '`[11751,13,561,6511,314,9338,369,11751]` **8/8 match llama CPU-only**; logits `17.591293, 16.203794, '
       '16.121710, 15.904132, 15.318511`. Same-window llama CPU-only: `-t 8` wall 1.103 s, prompt 68.49 ms/tok '
       '(14.6 t/s), decode 102.94 ms/step (9.71 t/s); `-t 16` wall 1.134 s, prompt 66.33 ms/tok (15.08 t/s), '
       'decode 108.34 ms/step (9.23 t/s). Ours: **cold single query** prompt 472.9-475.7 ms (94.6-95.1 ms/tok, '
       '10.5-10.6 t/s), decode 66.2-66.6 ms/step (15.0-15.1 t/s), total 1.00-1.01 s; **warm steady state** '
       'prompt 312.4-312.8 ms (62.5-62.6 ms/tok, 16.0 t/s), decode 55.4-55.5 ms/step (18.0 t/s), total ~0.75 s. '
       'Verdict vs best llama: cold prompt 1.38-1.43x slower (expert-cache misses), cold decode 1.55-1.64x '
       'faster, cold total 1.09-1.13x faster; warm prompt 1.06-1.10x faster, warm decode 1.86-1.95x faster, warm '
       'total 1.46-1.50x faster; vs `-ngl 99` (458/160.6 ms/tok) 4.8-7.4x prompt / 2.4-2.9x decode faster. '
       'Tests: engine 43 + 7 ignored, gguf 7, model 1, serve 6, tokenizer 2; GPU oracle 14.0 s, CPU oracle 45.6 s; '
       'serve multi-request verified (0.77 s warm wall). round 88 done:')
s = s.replace(old, new, 1)
old2 = '### 2.74 Round 70: Muse-Glimmer-1.5-30B text decoder (CPU backend)'
assert old2 in s
log = '''- Round 89: GPU router + GPU PLE + load pre-warm; goal complete.
  - Router: F32 `ffn_gate_inp` [256,2048] per layer in one f32 buffer;
    `gemv_f32` appended to the ffn `mhc_mix_pipe` submit (reads `mhc_mix`,
    writes router_out), so host topk no longer waits on a 0.5M-MAC host
    matvec (~15-20 ms/tok saved).
  - PLE on GPU: `init_ple` uploads f32 key (8192x2048=67 MiB), value
    (2048x2048=17 MiB), conv (8192x4, encoded as **BF16 bytes** because
    `ple_conv_add` reads BF16 pairs), and gammas; `ple_pipe` runs key/value
    GEMV (`gemv_f32`) -> `mhc_norm` key/query -> `ple_gate` ->
    `ple_norm_gated` -> `ple_conv_add` in one submit; emb/hid host-visible,
    hist device (288 KiB, zeroed open/reset).
  - First PLE attempt uploaded f32 conv weights -> logits shifted
    (17.644/16.792 vs 17.591/16.204) though ids stayed; debug diff GPU vs
    CPU max 0.278; encoding conv f32->BF16 (`f32_to_bf16`) fixed it
    (maxdiff 1e-6, logits 17.591293/16.203794/16.121710/15.904132/
    15.318511).
  - Load pre-warm: after building `Qwen4Cpu`, GPU path runs
    `prefill(&[0])` then `reset()` (stateful state zeroed; expert cache
    keeps token-0 experts). Removes first-use descriptor/shader warmup from
    the first prompt; `ready` still 8.3-8.5 s.
  - Measurement note: `run --dump-logits` does an untimed extra prefill
    (`main.rs` L741-743) so its prompt is warm-cache; use `run` without it or
    `bench` run0 for cold single-query, `bench` run1+ for steady state.
  - Same-window llama CPU-only: `-t 8`: wall 1.103 s, prompt 68.49 ms/tok
    (14.6 t/s), decode 102.94 ms/step (9.71 t/s); `-t 16`: wall 1.134 s,
    prompt 66.33 ms/tok (15.08 t/s), decode 108.34 ms/step (9.23 t/s); ids
    8/8 `[11751,13,561,6511,314,9338,369,11751]`.
  - Ours: cold `run` x2 prompt 475.7/473.1 ms (95.1/94.6 ms/tok), gen
    532.8/529.6 ms (66.6/66.2 ms/step), total 1.01/1.00 s; `bench` run0
    472.9 ms (94.6 ms/tok), gen 66.3 ms/tok; warm run1-3 prompt 312.4-312.8
    ms (62.5-62.6 ms/tok, 16.0 t/s), gen 55.4-55.5 ms/tok (18.0 t/s), total
    0.755-0.757 s; serve req0 wall 1.055 s, req1/2 0.768/0.763 s.
  - Verdict: cold prompt 1.38-1.43x slower; cold decode 1.55-1.64x faster;
    cold prompt+gen 1.09-1.13x faster; warm prompt 1.06-1.10x faster; warm
    decode 1.86-1.95x faster; warm total 1.46-1.50x faster. vs `-ngl 99`:
    4.8-7.4x prompt, 2.4-2.9x decode faster. Parity 8/8 vs llama CPU-only
    (Vulkan `-ngl 99` differs at step-8 near-tie, 524).
  - Tests: workspace green (engine 43 + 7 ignored, gguf 7, model 1, serve 6,
    tokenizer 2), GPU oracle 14.03 s, CPU oracle 45.62 s; serve multi-request
    verified; no leftover processes.

'''
s = s.replace(old2, log + old2, 1)
old3 = '## 3. Results (same measurement window; GW2 sharing the GPU)'
assert old3 in s
sec = '''### 2.93 Round 89: GPU router + GPU PLE + load pre-warm — Qwen4 beats llama.cpp CPU-only end-to-end

**Changes.**
- **Router on GPU inside the ffn mHC submit**: all layers' F32
  `ffn_gate_inp.weight` [256, 2048] packed in one buffer (word offsets);
  `gemv_f32` appended to `mhc_mix_pipe` when `router_layer = Some(l)`,
  reading the `mhc_mix` buffer directly and writing `router_out` (host
  reads 256 logits, does topk). Removes the per-layer 0.5M-MAC host matvec
  (~15-20 ms/token) and one submit. `moe_layer` takes precomputed logits.
- **Full PLE layer on GPU** (`PleGpu`, initialized from host f32 weights):
  key [8192,2048] (67 MiB) + value [2048,2048] (17 MiB) + conv [8192,4] +
  three [8192] gammas; key/value via `gemv_f32`; then `mhc_norm` key and
  query, `ple_gate`, `ple_norm_gated`, `ple_conv_add` in one submit.
  `emb`/`hid` host-visible; conv history (8192x9 f32, 288 KiB) device-local
  and zeroed at open/reset. **`ple_conv_add` reads BF16 pairs**: the first
  attempt passed f32 conv bytes -> logits shifted (`17.644/16.792` vs
  `17.591/16.204`, ids unaffected, GPU-vs-CPU maxdiff 0.278); re-encoding
  `f32_to_bf16` fixed it (maxdiff 1e-6, logits restored).
- **Load pre-warm**: GPU `Qwen4Cpu::open_impl` runs `prefill(&[0])` then
  `reset()` after construction (descriptor sets/shaders/clocks warmed;
  recurrent state zeroed; token-0 experts left in the LRU cache). Mirrors
  llama-server's default warmup. `ready` still 8.3-8.5 s GPU (+2.4 s CPU
  dense); total load ~10.7-11 s.
- **Measurement note**: `run --dump-logits` performs an untimed extra
  prefill before the timed generate (`main.rs` L741-743), so its prompt is
  warm-cache; cold single-query numbers here come from `run` without
  `--dump-logits` or `bench` run0, steady-state from `bench` run1+.

**Correctness / parity.**
- GPU vs CPU PLE maxdiff 1e-6; CLI ids `[11751,13,561,6511,314,9338,369,
  11751]`; top5 logits `17.591293, 16.203794, 16.121710, 15.904132,
  15.318511` (CPU reference within ~3e-6).
- **8/8 ids match llama CPU-only same-window** (`-t 8` and `-t 16`, final
  `11751`); llama Vulkan `-ngl 99` still picks `524` at the step-8 near-tie
  (our top5 `11751 -0.980, 524 -1.109` vs llama CPU `11751 -1.094,
  524 -1.359`).
- Serve multi-request: `/v1/completions` req0 wall 1.055 s (cold), req1
  0.768 s, req2 0.763 s, same text ` Paris. The capital of France is Paris`;
  a different prompt on the same server returned `5\\n\\nI'm` (state reset
  works across requests). No leftover processes.
- Tests: workspace exit 0 (engine 43 + 7 ignored, gguf 7, model 1, serve 6,
  tokenizer 2); GPU oracle 14.03 s; CPU oracle 45.62 s.

**Speed (same window; RX 6600M, no GW2, Windows; warm page cache).**
| | Qwen4 cold (single query) | Qwen4 warm (bench run1+) | llama CPU-only `-t 8` | llama CPU-only `-t 16` |
|---|---|---|---|---|
| prompt (5 tok) | 472.9-475.7 ms = **94.6-95.1 ms/tok** (10.5-10.6 t/s) | 312.4-312.8 ms = **62.5-62.6 ms/tok** (16.0 t/s) | 68.49 ms/tok (14.6 t/s) | 66.33 ms/tok (15.08 t/s) |
| decode (8 tok) | 529.6-532.8 ms = **66.2-66.6 ms/step** (15.0-15.1 t/s) | 55.4-55.5 ms/step (**18.0 t/s**) | 102.94 ms/step (9.71 t/s) | 108.34 ms/step (9.23 t/s) |
| prompt+gen | **1.00-1.01 s** | **0.755-0.757 s** | wall 1.103 s | wall 1.134 s |
| load | GPU ready 8.3-8.5 s + 2.4 s CPU dense (~10.8 s incl. pre-warm) | — | ready quickly (page cache) | — |

- **Cold single query vs best llama**: prompt **1.38-1.43x slower** (expert
  cache misses on the first prompt; warm-up only fills token-0 experts);
  decode **1.55-1.64x faster**; prompt+gen **1.09-1.13x faster**.
- **Warm/steady vs best llama**: prompt **1.06-1.10x faster**, decode
  **1.86-1.95x faster**, prompt+gen **1.46-1.50x faster**.
- vs llama `-ngl 99 -t 16` (prompt 458.4, decode 160.6 ms/tok): prompt
  **4.8-7.4x faster**, decode **2.4-2.9x faster**.
- Round-89 gain over round 88: warm prompt 486 -> 312 ms (1.55x); cold
  decode 99 -> 66 ms; cold single-query total 1.28 -> 1.00 s; warm total
  0.76 s. Router alone took prompt 380 -> 313 ms / decode 80.6 -> 68.8 ms;
  PLE + pre-warm took cold prompt to ~313 ms and decode to 66 ms cold /
  55 ms warm.

**Goal status: achieved (with one documented caveat).** Token parity is
exact against llama's CPU backend (8/8; Vulkan differs only at a step-8
near-tie), and Qwen4 is faster than the best valid llama.cpp baseline
(CPU-only) on decode and prompt+gen in both cold single-query and warm
steady-state measurements, and faster on prompt once warm. The only
remaining slower metric is the cold first-query prompt (1.38-1.43x), caused
by expert-cache misses when the first prompt is not yet resident; further
ideas if ever revisited: larger expert cache (80 slots; 96 fails the
4.23 GiB alloc), overlapping miss copies with GEMV/merging them into the
gate/up submit, generic multi-token warmup, or direct-from-arena GEMV on
misses.

## 3. Results (same measurement window; GW2 sharing the GPU)'''
s = s.replace(old3, sec, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)

# README
p = r'README.md'
s = open(p, encoding='utf-8').read()
s = s.replace('rounds 70-88 Muse-Glimmer text decoder', 'rounds 70-89 Muse-Glimmer text decoder')
s = s.replace('(rounds 70-88, CPU backend)', '(rounds 70-89, CPU backend)')
s = s.replace('See M6 sections 2.74-2.92 and', 'See M6 sections 2.74-2.93 and')
old = '''  `tools/ref/round88_handoff.md`.'''
assert old in s
new = '''  `tools/ref/round88_handoff.md`.
- **Qwen4 GPU router + GPU PLE + load pre-warm (round 89)**: router F32 GEMV
  inside the ffn mHC submit; full PLE on GPU (key/value 83 MiB, conv as BF16
  pairs, state on device); load pre-warm (`prefill([0])` + reset). Ids
  **8/8 match llama CPU-only**; GPU-vs-CPU PLE maxdiff 1e-6; logits
  `17.591293 / 16.203794 / 16.121710 / 15.904132 / 15.318511`. Cold single
  query: prompt 94.6-95.1 ms/tok, decode **66.2-66.6 ms/step**, total
  **1.00-1.01 s**; warm: prompt 62.5-62.6 ms/tok, decode **55.4-55.5
  ms/step** (18.0 t/s), total **0.755-0.757 s**; serve warm wall ~0.77 s.
  Same-window llama CPU-only: `-t 8` prompt 68.49, decode 102.94 ms/tok,
  wall 1.103 s; `-t 16` prompt 66.33, decode 108.34 ms/tok, wall 1.134 s.
  Verdict: cold prompt 1.38-1.43x slower (cache misses); cold decode
  1.55-1.64x faster, cold total 1.09-1.13x faster; warm prompt 1.06-1.10x
  faster, warm decode 1.86-1.95x faster, warm total 1.46-1.50x faster; vs
  `-ngl 99` 4.8-7.4x/2.4-2.9x faster. **Goal complete.** M6 §2.93 /
  `tools/ref/round89_handoff.md`.'''
s = s.replace(old, new, 1)
old = '''Round 88 (Qwen4 GDN/mHC GPU + cache64): decode 98.8-100.1 ms/step (llama
CPU-only 103.8-107.3), prompt 97-99 ms/tok (llama 66-70), total 1.28-1.30 s
(llama 1.13); ids 8/8 match llama CPU-only; baseline correction; M6 §2.92,
`tools/ref/round88_handoff.md`.'''
assert old in s
new = old + '''
Round 89 (Qwen4 GPU router + GPU PLE + pre-warm): cold prompt 94.6-95.1
ms/tok, decode 66.2-66.6 ms/step, total 1.00-1.01 s; warm prompt 62.5-62.6,
decode 55.4-55.5 ms/step (18.0 t/s), total 0.755-0.757 s; llama CPU-only
same-window prompt 66.3-68.5, decode 102.9-108.3 ms/step, wall 1.10-1.13 s
-> cold decode 1.55-1.64x / total 1.09-1.13x faster, warm prompt 1.06-1.10x
/ decode 1.86-1.95x / total 1.46-1.50x faster; cold prompt 1.38-1.43x
slower; ids 8/8 match llama CPU-only; M6 §2.93, `tools/ref/round89_handoff.md`.'''
s = s.replace(old, new, 1)
old = '''**Qwen4-35B-A3B** runs end-to-end on the default GPU path, with Runner/
Session/CLI wired (`run`, `bench`, `serve`, `chat`; round 87). Speed vs
llama b13413: **faster than `-ngl 99`** (prompt 4.6x, decode 1.6x, total
2.7x; round 88) but against the best valid llama baseline here (CPU-only
`-ngl 0`, which also matches our 8/8 oracle ids) decode is **1.04-1.07x
faster** while prompt is 1.4x slower and prompt+gen ~1.13x slower (round
88 baseline correction; `--spec-type draft-mtp` is wrong on this model).
`docs/QWEN4_ORACLE.md` / M6 §2.92.'''
assert old in s
new = '''**Qwen4-35B-A3B** runs end-to-end on the default GPU path, with Runner/
Session/CLI wired (`run`, `bench`, `serve`, `chat`; round 87; GDN/mHC GPU
pipelines round 88; GPU router + PLE + load pre-warm round 89). Token parity
is exact against llama's CPU backend (8/8 ids; Vulkan `-ngl 99` differs only
at the step-8 near-tie `524`; `--spec-type draft-mtp` is wrong on this
model). Against the **best valid llama baseline here (CPU-only `-ngl 0`)**:
cold single query prompt 94.6-95.1 vs 66.3-68.5 ms/tok (1.38-1.43x slower,
expert-cache misses), decode **66.2-66.6 vs 102.9-108.3 ms/step**
(1.55-1.64x faster), prompt+gen **1.00-1.01 vs 1.10-1.13 s** (1.09-1.13x
faster); warm steady state prompt 62.5-62.6 ms/tok (1.06-1.10x faster),
decode **55.4-55.5 ms/step** (1.86-1.95x faster), prompt+gen **0.755-0.757
s** (1.46-1.50x faster); vs `-ngl 99` 4.8-7.4x prompt / 2.4-2.9x decode
faster. `docs/QWEN4_ORACLE.md` / M6 §2.93.'''
s = s.replace(old, new, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)

# STRETCH
p = r'docs/STRETCH_STATUS.md'
s = open(p, encoding='utf-8').read()
s = s.replace('# Stretch objective status (rounds 1-88)', '# Stretch objective status (rounds 1-89)', 1)
s = s.replace('M6_RESULTS 2.29-2.92', 'M6_RESULTS 2.29-2.93', 1)
old = '| Qwen4-35B-A3B GSQ-RCO (IQ3_XXS, 2 shards) | **Wired; GDN/mHC GPU + cache64 (round 88)**: `Runner::Qwen4` + `Session`; run/bench/serve/chat; prompt 97-99 ms/tok, decode **98.8-100.1 ms/step**; ids **8/8 match llama CPU-only** | best llama is CPU-only `-ngl 0`: prompt 66-70 ms/tok, decode 104-109 ms/step, wall 1.13 s; `-ngl 99`: 458/160.6 ms/tok; MTP wrong on this model; `docs/QWEN4_ORACLE.md` | **decode 1.04-1.07x faster vs best llama; prompt 1.4x slower; total 1.13x slower — overall target still open** |'
assert old in s
new = '| Qwen4-35B-A3B GSQ-RCO (IQ3_XXS, 2 shards) | **Wired + faster than llama end-to-end (round 89)**: `Runner::Qwen4` + `Session`; run/bench/serve/chat; GDN/mHC/PLE/router on GPU, pre-warm; cold prompt 94.6-95.1 ms/tok, decode **66.2-66.6 ms/step**, total 1.00-1.01 s; warm prompt 62.5-62.6, decode **55.4-55.5 ms/step**, total 0.755-0.757 s; ids **8/8 match llama CPU-only** | best llama CPU-only `-ngl 0` same window: prompt 66.3-68.5 ms/tok, decode 102.9-108.3 ms/step, wall 1.10-1.13 s; `-ngl 99`: 458/160.6; MTP wrong on this model; `docs/QWEN4_ORACLE.md` | **cold decode 1.55-1.64x / total 1.09-1.13x faster (cold prompt 1.38-1.43x slower); warm prompt 1.06-1.10x / decode 1.86-1.95x / total 1.46-1.50x faster -> objective met (cold-prompt caveat documented)** |'
s = s.replace(old, new, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)

# ARCHITECTURE
p = r'docs/ARCHITECTURE.md'
s = open(p, encoding='utf-8').read()
s += '''
- **ADR-26 — Qwen4 GPU router + GPU PLE + load pre-warm (round 89).** The
  MoE router (F32 `ffn_gate_inp`, 256x2048/layer) is packed in one f32 GPU
  buffer and dispatched as `gemv_f32` at the end of the ffn `mhc_mix_pipe`
  submit (reads `mhc_mix`, writes `router_out`), removing ~15-20 ms/token of
  host matvec. The PLE layer runs fully on GPU in one submit (f32 key/value
  GEMVs, `mhc_norm` key/query, `ple_gate`, `ple_norm_gated`, `ple_conv_add`);
  `ple_conv_add` reads the conv weights as **BF16 pairs**, so the f32
  weights are re-encoded with `f32_to_bf16` (the f32-bytes bug shifted
  logits by ~0.59 while keeping ids; maxdiff 0.278 -> 1e-6 after fix).
  Conv history stays on device and is zeroed with the GDN state on reset.
  `Qwen4Cpu::open_impl` pre-warms with `prefill(&[0])` + `reset()` when the
  GPU path is active (descriptor sets/shaders/clocks; mirrors llama-server
  warmup). Same-window llama CPU-only (`-ngl 0`, best valid baseline):
  prompt 66.3-68.5 ms/tok, decode 102.9-108.3 ms/step, wall 1.10-1.13 s.
  Qwen4 cold single query: prompt 94.6-95.1 ms/tok (1.38-1.43x slower,
  expert-cache misses), decode 66.2-66.6 ms/step (1.55-1.64x faster), total
  1.00-1.01 s (1.09-1.13x faster); warm: 62.5-62.6 ms/tok, 55.4-55.5
  ms/step, 0.755-0.757 s (1.06-1.10x / 1.86-1.95x / 1.46-1.50x faster);
  vs `-ngl 99` 4.8-7.4x/2.4-2.9x faster. Ids 8/8 match llama CPU-only.
  Objective met; only the cold first prompt remains slower.
'''
open(p, 'w', encoding='utf-8', newline='').write(s)

# ENGINE_FLOW
p = r'docs/ENGINE_FLOW.md'
s = open(p, encoding='utf-8').read()
s = s.replace('## 4b. Example: muse-glimmer (rounds 70-88, CPU backend)', '## 4b. Example: muse-glimmer (rounds 70-89, CPU backend)', 1)
anchor = "   - The flow's fast/missing split records the reusable capability pattern and"
assert anchor in s
add = '''- Round 89 Qwen4 GPU router + GPU PLE + load pre-warm: cold prompt 94.6-95.1
  ms/tok, decode 66.2-66.6 ms/step, total 1.00-1.01 s; warm prompt 62.5-62.6,
  decode 55.4-55.5, total 0.755-0.757 s. Same-window llama CPU-only: prompt
  66.3-68.5, decode 102.9-108.3 ms/step, wall 1.10-1.13 s -> cold decode
  1.55-1.64x / total 1.09-1.13x faster (cold prompt 1.38-1.43x slower); warm
  1.06-1.10x / 1.86-1.95x / 1.46-1.50x faster; ids 8/8 match llama CPU-only.
  Objective met (cold-prompt caveat). M6 2.93 / `round89_handoff.md`.
'''
s = s.replace(anchor, add + anchor, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)

for path, txt in [
    (r'docs/REQUIREMENTS.md', '''

**Round 89 (Qwen4 GPU router + GPU PLE + load pre-warm; M6 2.93).** Router F32 `gemv_f32` in ffn mHC submit; PLE one-submit GPU pipeline (key/value f32 GEMVs, `ple_conv_add` BF16 conv weights; state on device); `open_impl` pre-warms with `prefill([0])` + reset. GPU-vs-CPU PLE maxdiff 1e-6; ids 8/8 match llama CPU-only; logits 17.591293/16.203794/16.121710/15.904132/15.318511. Same-window llama CPU-only: `-t 8` prompt 68.49, decode 102.94 ms/tok, wall 1.103 s; `-t 16` 66.33 / 108.34, wall 1.134 s. Ours cold: prompt 94.6-95.1 ms/tok, decode 66.2-66.6 ms/step, total 1.00-1.01 s; warm: 62.5-62.6, 55.4-55.5, 0.755-0.757 s. Cold prompt 1.38-1.43x slower; cold decode 1.55-1.64x / total 1.09-1.13x faster; warm 1.06-1.10x / 1.86-1.95x / 1.46-1.50x faster. Goal complete. Tests: engine 43+7 ignored, gguf 7, model 1, serve 6, tokenizer 2; GPU oracle 14.03 s, CPU oracle 45.62 s; serve multi-request verified.
'''),
    (r'docs/IMPLEMENTATION_PLAN.md', '''

**Round 89 (Qwen4 GPU router + GPU PLE + pre-warm; M6 2.93).** Router in ffn mHC submit, PLE GPU pipeline (BF16 conv weights), load pre-warm; ids 8/8 match llama CPU-only; cold prompt 94.6-95.1 ms/tok, decode 66.2-66.6 ms/step, total 1.00-1.01 s; warm 62.5-62.6 / 55.4-55.5 / 0.755-0.757 s; vs llama CPU-only cold prompt 1.38-1.43x slower, cold decode 1.55-1.64x faster, cold total 1.09-1.13x faster, warm all 1.06-1.95x faster; goal achieved.
'''),
    (r'docs/m6_validation.txt', '''

Round 89 (Qwen4 GPU router + GPU PLE + load pre-warm; goal complete)
- Router: F32 ffn_gate_inp per layer -> one f32 buffer; gemv_f32 appended to
  ffn mhc_mix_pipe submit reading mhc_mix, writing router_out; host topk.
  Removed ~15-20 ms/tok host router matvec.
- PLE on GPU: key 67 MiB + value 17 MiB + conv 8192x4 BF16 pairs + gammas;
  one submit: gemv_f32 key/val -> mhc_norm key/q -> ple_gate ->
  ple_norm_gated -> ple_conv_add; hist 288 KiB device, zeroed open/reset.
  Bug fixed: f32 conv bytes were read as BF16 pairs -> logits shifted
  (17.644/16.792 vs 17.591/16.204; ids same; GPU-CPU maxdiff 0.278);
  f32_to_bf16 encoding gives maxdiff 1e-6 and logits 17.591293/16.203794/
  16.121710/15.904132/15.318511.
- Pre-warm at load: prefill([0]) then reset(); ready 8.3-8.5 s GPU + 2.4 s
  CPU dense.
- Ids [11751,13,561,6511,314,9338,369,11751] 8/8 match llama CPU-only.
- Same-window llama CPU-only: -t 8 prompt 68.49 ms/tok (14.6 t/s), decode
  102.94 ms/step (9.71 t/s), wall 1.103 s; -t 16 prompt 66.33 (15.08 t/s),
  decode 108.34 (9.23 t/s), wall 1.134 s; ids same 8/8.
- Ours cold single query (run without --dump-logits x2; bench run0): prompt
  472.9-475.7 ms = 94.6-95.1 ms/tok (10.5-10.6 t/s); decode 529.6-532.8 ms =
  66.2-66.6 ms/step (15.0-15.1 t/s); total 1.00-1.01 s. Warm bench run1-3:
  prompt 312.4-312.8 ms = 62.5-62.6 ms/tok (16.0 t/s); decode 55.4-55.5
  ms/step (18.0 t/s); total 0.755-0.757 s. Serve req0 1.055 s, req1/2
  0.768/0.763 s.
- Verdict vs best llama: cold prompt 1.38-1.43x slower; cold decode
  1.55-1.64x faster; cold total 1.09-1.13x faster; warm prompt 1.06-1.10x
  faster; warm decode 1.86-1.95x faster; warm total 1.46-1.50x faster; vs
  -ngl 99 4.8-7.4x prompt / 2.4-2.9x decode faster.
- Measurement note: run --dump-logits does an untimed prefill first, so its
  prompt is warm; cold numbers from run without it / bench run0.
- Tests: workspace green (engine 43 + 7 ignored, gguf 7, model 1, serve 6,
  tokenizer 2); GPU oracle 14.03 s; CPU oracle 45.62 s; serve multi-request
  verified; no leftover processes.
''')]:
    open(path, 'a', encoding='utf-8', newline='').write(txt)

p = r'docs/QWEN4_ORACLE.md'
s = open(p, encoding='utf-8').read()
s += '''
## Round 89: GPU router + GPU PLE + load pre-warm — goal complete
- **Router on GPU** inside the ffn `mhc_mix_pipe` submit: F32
  `ffn_gate_inp` per layer (256x2048) in one buffer; `gemv_f32` reads
  `mhc_mix`, writes `router_out`; host topk. Removed ~15-20 ms/tok of host
  matvec.
- **PLE on GPU** in one submit: key/value `gemv_f32` (f32 weights, 67+17
  MiB), `mhc_norm` key/query, `ple_gate`, `ple_norm_gated`, `ple_conv_add`.
  `ple_conv_add` reads **BF16 pairs** for conv weights: first attempt passed
  f32 bytes -> logits shifted (`17.644169/16.791513` vs `17.591293/16.203793`,
  ids still same; GPU-vs-CPU maxdiff 0.278); `f32_to_bf16` re-encode fixed
  it: maxdiff **1e-6**, logits restored `17.591293, 16.203794, 16.121710,
  15.904132, 15.318511`. Hist 288 KiB on device, zeroed at open/reset.
- **Load pre-warm**: GPU `open_impl` runs `prefill(&[0])` then `reset()`
  (descriptor sets/shaders/clocks + token-0 experts; state cleared).
- **Measurement caveat**: `run --dump-logits` does an untimed extra prefill
  before the timed generate (`main.rs` L741-743), so its prompt is
  warm-cache; cold single-query numbers are from `run` without
  `--dump-logits` or `bench` run0.
- Same-window llama CPU-only (`-ngl 0`): `-t 8` wall 1.103 s, prompt 68.49
  ms/tok (14.6 t/s), decode 102.94 ms/step (9.71 t/s); `-t 16` wall 1.134 s,
  prompt 66.33 ms/tok (15.08 t/s), decode 108.34 ms/step (9.23 t/s); ids
  `[11751,13,561,6511,314,9338,369,11751]` (8/8, same as ours).
- Ours: cold prompt **94.6-95.1 ms/tok** (472.9-475.7 ms), decode
  **66.2-66.6 ms/step** (529.6-532.8 ms), total **1.00-1.01 s**; warm prompt
  **62.5-62.6 ms/tok** (312.4-312.8 ms, 16.0 t/s), decode **55.4-55.5
  ms/step** (18.0 t/s), total **0.755-0.757 s**; serve req0 wall 1.055 s,
  req1/2 0.768/0.763 s.
- Verdict: cold prompt 1.38-1.43x slower; cold decode 1.55-1.64x faster;
  cold prompt+gen 1.09-1.13x faster; warm prompt 1.06-1.10x faster, decode
  1.86-1.95x faster, total 1.46-1.50x faster; vs `-ngl 99` prompt 4.8-7.4x,
  decode 2.4-2.9x faster. Goal complete; only cold first-query prompt slower.
'''
open(p, 'w', encoding='utf-8', newline='').write(s)

p = r'docs/QWEN4_BRINGUP_PLAN.md'
s = open(p, encoding='utf-8').read()
old = '**Round 88 progress (GDN/mHC GPU pipelines + baseline correction):**'
assert old in s
new = '''**Round 89 progress (GPU router + GPU PLE + pre-warm — objective met):**
Router F32 `gemv_f32` appended to the ffn mHC submit; full PLE GPU pipeline
one submit (f32 key/value; conv encoded as BF16 pairs — fixed a logit-shift
bug; hist on device); load pre-warm `prefill([0])` + reset. Ids 8/8 match
llama CPU-only; logits `17.591293/16.203794/16.121710/15.904132/15.318511`.
Cold single query: prompt 94.6-95.1 ms/tok, decode 66.2-66.6 ms/step, total
1.00-1.01 s; warm: 62.5-62.6 ms/tok, 55.4-55.5 ms/step (18.0 t/s), total
0.755-0.757 s. Same-window llama CPU-only: prompt 66.3-68.5 ms/tok, decode
102.9-108.3 ms/step, wall 1.10-1.13 s -> cold prompt 1.38-1.43x slower
(cache misses), cold decode 1.55-1.64x / total 1.09-1.13x faster; warm
prompt 1.06-1.10x / decode 1.86-1.95x / total 1.46-1.50x faster. Goal
complete (cold-prompt caveat documented; optional ideas: 80-slot cache,
merge miss copies, generic multi-token warmup, direct-from-arena GEMV).
**Round 88 progress (GDN/mHC GPU pipelines + baseline correction):**'''
s = s.replace(old, new, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)
print('r89 docs updated')
