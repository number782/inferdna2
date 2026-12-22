p = r'docs/M6_RESULTS.md'
s = open(p, encoding='utf-8').read()
old = 'Status: **round 87 done:'
assert old in s
new = ('Status: **round 88 done: Qwen4 GPU pipelines for GDN + mHC, PLE parallel, 64-slot expert cache; decode now '
       'beats llama CPU-only, prompt still slower — goal stays active.** New `qwen4_gpu` pipelines: mHC read in one '
       'submit (grouped RMSNorm + down GEMV + SiLU/inject + up GEMV + gated mean), full GDN layer in one submit '
       '(qkv + beta/alpha GEMVs, `q35_conv`, `q35_delta`, `q4_gnorm`, ssm_out; f32 aux conv/dt/a/norm + conv/delta '
       'state resident in VRAM), PLE key/value parallel on host (`matvec_rows`), expert cache 64 slots/layer '
       '(2,887 MiB; 96 slots failed the 4.23 GiB allocation). Oracle: ids `[11751,13,561,6511,314,9338,369,11751]` '
       '— **8/8 match llama.cpp CPU-only** (`-ngl 0 -t 8/16`: same ids; step8 top5 11751 -1.094 / 524 -1.359; our '
       'GPU 11751 -0.980 / 524 -1.109); llama Vulkan `-ngl 99` differs at the step-8 near-tie (524). Timing (2 runs): '
       'prompt 485.7/495.7 ms for 5 tok = **97-99 ms/tok** (10.1-10.3 t/s), decode 790.8/800.9 ms for 8 = '
       '**98.8-100.1 ms/step** (10.0-10.1 t/s), total 1.28-1.30 s. **Baseline correction:** best llama on this '
       'machine is CPU-only: `-ngl 0 -t 8` prompt 70.31 ms/tok (14.22 t/s), decode 103.81 ms/tok (9.63 t/s), wall '
       '1.128 s; `-t 16` prompt 66.16 ms/tok (15.12 t/s), decode 107.34 ms/tok (9.32 t/s), wall 1.139 s. So vs best '
       'llama Qwen4 is **decode 1.04-1.07x faster, prompt 1.4x slower, prompt+gen ~1.13x slower** (not yet faster '
       'overall). `--spec-type draft-mtp` in b13413 produces wrong tokens on this IQ3_XXS model (both -ngl 0 and 42) '
       'and is excluded. Previous rounds 86/87 "faster than llama" was vs `-ngl 99` (llama with expert spill); '
       'corrected here. Tests: engine 43 + 7 ignored; CPU oracle 46.2 s; GPU oracle 14.4 s; workspace green. '
       'round 87 done:')
s = s.replace(old, new, 1)
old2 = '### 2.74 Round 70: Muse-Glimmer-1.5-30B text decoder (CPU backend)'
assert old2 in s
log = '''- Round 88: Qwen4 GDN + mHC GPU pipelines, PLE parallel, 64-slot cache;
  baseline correction (llama CPU-only).
  - `qwen4_gpu.rs`: mHC read pipeline (`mhc_norm` -> down GEMV -> `mhc_lo`
    -> up GEMV -> `mhc_mixed`, 1 submit; scratch res/norm/xn/proj/lo/gate/
    mix/inj; host passes norm gamma + residual, gets mixed+inject).
    GDN pipeline: f32 aux buffer per recurrent layer (ssm_conv1d, ssm_dt,
    ssm_a, ssm_norm; offsets in words), dense-buffer qkv/beta-alpha/ssm_out
    GEMVs (`gemv_iq/q4k(_r4)/q5k/q6k/bf16`), `q35_conv` + `q35_delta` +
    `q4_gnorm` (sigmoid gate), VRAM conv/delta state (2.95 MiB + 62.9 MiB,
    zeroed with `cmd_fill_buffer`, reset on `Qwen4Cpu::reset`), one submit
    per GDN layer; `Qwen4Cpu` GDN branch calls `gpu.gdn_step_pipe`.
    `CACHE_SLOTS` 32 -> 64 (2,887 MiB; 96 slots -> 4.23 GiB alloc failed,
    fallback CPU; reverted).
  - `qwen4exp.rs`: `ple_layer` key/value projections use row-parallel
    `matvec_rows` (bit-identical per-row order; PLE ~10 -> ~2 ms).
  - Oracle: default CLI ids `[11751,13,561,6511,314,9338,369,11751]`
    (8/8 match llama CPU-only); top5 logits 17.591293/16.203793/16.121712/
    15.904129/15.318514.
  - Timing (2 runs): ready 8.4-8.5 s GPU (cache 2,887 MiB) + 2.4 s CPU;
    prompt 485.7/495.7 ms (97.1/99.1 ms/tok, 10.3/10.1 t/s); gen
    790.8/800.9 ms (98.8/100.1 ms/step, 10.1/10.0 t/s); total 1.28-1.30 s.
  - llama CPU-only baseline (new): `-ngl 0 -t 8` prompt 70.31 ms/tok
    (14.22 t/s), decode 103.81 ms/tok (9.63 t/s), wall 1.128 s, ids same
    8/8 `[...,11751]`; `-t 16`: prompt 66.16 ms/tok (15.12 t/s), decode
    107.34 ms/tok (9.32 t/s), wall 1.139 s, same ids. `--spec-type
    draft-mtp` wrong tokens on IQ3_XXS (`...Germany is Berlin`) and slower
    -> excluded. llama `-ngl 99 -t 16`: prompt 458.4, decode 160.6 ms/tok
    (ours faster on both).
  - Status vs best llama: decode 1.04-1.07x faster; prompt 1.4x slower;
    prompt+gen 1.13x slower. Prior "faster than llama" (rounds 86/87) was
    vs `-ngl 99`; corrected.
  - Tests: CPU oracle 46.16 s, GPU oracle 14.44 s; workspace engine 43 + 7
    ignored, gguf 7, model 1, serve 6, tokenizer 2; no leftover processes.

'''
s = s.replace(old2, log + old2, 1)
old3 = '## 3. Results (same measurement window; GW2 sharing the GPU)'
assert old3 in s
sec = '''### 2.92 Round 88: Qwen4 GDN + mHC GPU pipelines, PLE parallel, 64-slot cache — decode beats llama CPU-only; prompt still slower

**Changes.**
- **GDN fully on GPU** (`qwen4_gpu.rs`): per recurrent layer a small f32 aux
  buffer (`ssm_conv1d` 128 KiB, `ssm_dt`/`ssm_a` 128 B each, `ssm_norm`
  512 B; word offsets per layer); qkv / beta-alpha / ssm_out projections
  from the dense buffer via `dispatch_gemv`; then `q35_conv` (causal conv+
  SiLU), `q35_delta` (sigmoid beta, softplus*ssm_a gate, delta rule),
  `q4_gnorm` (RMSNorm with sigmoid(z) gate) and ssm_out, all in **one
  command buffer/submit**. Conv state (30x8192x3 = 2.95 MiB) and delta
  state (30x32x128x128 = 62.9 MiB) stay in VRAM, zeroed via
  `cmd_fill_buffer` at open and on `Qwen4Cpu::reset` -> `gpu.reset_gdn()`.
  `Qwen4Cpu` GDN branch is now just `gpu.gdn_step_pipe(l, x, eps)`.
- **mHC read on GPU in one submit**: `mhc_norm` -> down GEMV (Q8_0 from
  dense) -> `mhc_lo` (SiLU + inject split) -> up GEMV -> `mhc_mixed`
  (sigmoid-gated mean); host uploads the 8,192-f32 residual and per-stream
  norm gamma, reads back `mixed[2048]` + `inject[4]`; combine stays host.
- **PLE**: `ple_layer` key/value projections use row-parallel `matvec_rows`
  (same per-row accumulation order; bit-identical), ~10 ms -> ~2 ms.
- **Expert cache**: 32 -> 64 slots/layer (2,887 MiB). 96 slots failed
  `vkAllocateMemory` (4.23 GiB) and fell back to CPU; reverted to 64.
- `Qwen4Gpu::open` now takes `hc`, `lo_rank`, `eps`, `ssm_groups`,
  `ssm_rank`, `ssm_state`, `ssm_conv`.

**Correctness / parity (important update).**
- Ids `[11751,13,561,6511,314,9338,369,11751]`; top5 logits `17.591293`,
  `16.203793`, `16.121712`, `15.904129`, `15.318514`.
- **llama.cpp CPU-only (`-ngl 0 -t 8` and `-t 16`) produces the same 8/8 ids**
  `[...,11751]`; its step-8 top5 is `11751 -1.094`, `524 -1.359` (ours
  `11751 -0.980`, `524 -1.109`). The earlier oracle (`-ngl 99`) picked `524`
  at that near-tie. So our greedy parity now matches llama's CPU backend
  token-for-token; the Vulkan/CPU difference is numeric at a near-tie.
- `--spec-type draft-mtp` in b13413 on this IQ3_XXS model produces wrong
  output (` Paris. The capital of Germany is Berlin`, ids `[...,9564,369,
  19241]`) at both `-ngl 0` and `-ngl 42`; excluded from baselines.
- Ignored tests: CPU oracle 46.16 s, GPU oracle 14.44 s; workspace green:
  engine 43 + 7 ignored, gguf 7, model 1, serve 6, tokenizer 2.

**Speed (2 runs default path; no GW2, RX 6600M, Windows).**
| | Qwen4 | llama CPU-only `-ngl 0` | verdict |
|---|---|---|---|
| prompt (5 tok) | 485.7 / 495.7 ms = **97.1 / 99.1 ms/tok** (10.3/10.1 t/s) | `-t 16`: 66.16 ms/tok (15.12 t/s); `-t 8`: 70.31 ms/tok (14.22 t/s) | **1.4x slower** |
| decode (8 tok) | 790.8 / 800.9 ms = **98.8 / 100.1 ms/step** (10.1/10.0 t/s) | `-t 8`: 103.81 ms/tok (9.63 t/s); `-t 16`: 107.34 ms/tok (9.32 t/s) | **1.04-1.07x faster** |
| prompt+gen | **1.28-1.30 s** | wall 1.128 / 1.139 s | **~1.13x slower** |
| load | ~10.9 s (2.4 CPU dense + 8.4-8.5 GPU; cache 2,887 MiB) | quick with warm page cache | slower |
- vs llama `-ngl 99 -t 16` (earlier same window: prompt 458.4 ms/tok,
  decode 160.6 ms/tok, wall 3.474 s): ours is **4.6-4.7x faster prompt,
  1.6x faster decode, ~2.7x faster prompt+gen**.
- Round-88 GPU work alone: decode 120.6 -> 98.8-100.1 ms/step (~1.21x),
  prompt 610 -> 485-496 ms (~1.24x), total 1.575 -> 1.28 s.

**Honest status.** Against the fastest valid llama.cpp baseline on this
machine (CPU-only, `-ngl 0`), Qwen4 is now faster on decode but still slower
on prompt and prompt+gen; "faster than llama" overall is **not yet met**
(rounds 86/87 claims were against `-ngl 99` with expert spill and are
corrected here). Remaining ideas for round 7: PLE on GPU, merge MoE
cache-miss copy with the gate/up submit (save one submit on misses), larger
cache if VRAM allows (80 slots?), pre-warm descriptors/shaders at load,
QSA host attention, and possibly grouped-MoE fused kernels. Goal remains
active.

## 3. Results (same measurement window; GW2 sharing the GPU)'''
s = s.replace(old3, sec, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)

# README
p = r'README.md'
s = open(p, encoding='utf-8').read()
s = s.replace('rounds 70-87 Muse-Glimmer text decoder', 'rounds 70-88 Muse-Glimmer text decoder')
s = s.replace('(rounds 70-87, CPU backend)', '(rounds 70-88, CPU backend)')
s = s.replace('See M6 sections 2.74-2.91 and', 'See M6 sections 2.74-2.92 and')
old = '''  ids unchanged. M6 §2.91 / `tools/ref/round87_handoff.md`.'''
assert old in s
new = '''  ids unchanged. M6 §2.91 / `tools/ref/round87_handoff.md`.
- **Qwen4 GDN/mHC GPU pipelines + PLE parallel + 64-slot cache (round 88)**:
  GDN layer in one submit (qkv/beta/conv/delta/gnorm/out, VRAM state), mHC
  read in one submit, PLE key/value parallel, cache 2,887 MiB. Oracle ids
  **8/8 match llama CPU-only** (`-ngl 0`); llama Vulkan (`-ngl 99`) differs
  at the step-8 near-tie (524). Timing: prompt 97-99 ms/tok, decode
  **98.8-100.1 ms/step** (10.0-10.1 t/s), total 1.28-1.30 s. **Baseline
  correction:** best llama here is CPU-only (`-ngl 0`): prompt 66-70 ms/tok,
  decode 104-109 ms/step, wall 1.13 s; `--spec-type draft-mtp` is wrong on
  this model. So vs best llama: decode **1.04-1.07x faster**, prompt 1.4x
  slower, prompt+gen ~1.13x slower — overall target still open. M6 §2.92 /
  `tools/ref/round88_handoff.md`.'''
s = s.replace(old, new, 1)
old = '''Round 87 (Qwen4 Runner/Session/CLI): run/bench/serve/chat wired; same-window
llama `-t 16` prompt 2.65-3.2x, decode 1.30-1.33x, total 1.85-2.08x; ids
unchanged; M6 §2.91, `tools/ref/round87_handoff.md`.'''
assert old in s
new = old + '''
Round 88 (Qwen4 GDN/mHC GPU + cache64): decode 98.8-100.1 ms/step (llama
CPU-only 103.8-107.3), prompt 97-99 ms/tok (llama 66-70), total 1.28-1.30 s
(llama 1.13); ids 8/8 match llama CPU-only; baseline correction; M6 §2.92,
`tools/ref/round88_handoff.md`.'''
s = s.replace(old, new, 1)
old = '''**Qwen4-35B-A3B** now runs end-to-end and is **faster
than llama b13413** (round 86: prompt 2.2-2.3x, decode 1.13-1.15x, total
1.56-1.61x; default GPU dense+MoE+head; Runner/Session/CLI wired: `run`,
`bench`, `serve`, `chat` (round 87; spec/MTP and prefix reuse pending);
`docs/QWEN4_ORACLE.md`).'''
assert old in s
new = '''**Qwen4-35B-A3B** runs end-to-end on the default GPU path, with Runner/
Session/CLI wired (`run`, `bench`, `serve`, `chat`; round 87). Speed vs
llama b13413: **faster than `-ngl 99`** (prompt 4.6x, decode 1.6x, total
2.7x; round 88) but against the best valid llama baseline here (CPU-only
`-ngl 0`, which also matches our 8/8 oracle ids) decode is **1.04-1.07x
faster** while prompt is 1.4x slower and prompt+gen ~1.13x slower (round
88 baseline correction; `--spec-type draft-mtp` is wrong on this model).
`docs/QWEN4_ORACLE.md` / M6 §2.92.'''
s = s.replace(old, new, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)

# STRETCH
p = r'docs/STRETCH_STATUS.md'
s = open(p, encoding='utf-8').read()
s = s.replace('# Stretch objective status (rounds 1-87)', '# Stretch objective status (rounds 1-88)', 1)
s = s.replace('M6_RESULTS 2.29-2.91', 'M6_RESULTS 2.29-2.92', 1)
old = '| Qwen4-35B-A3B GSQ-RCO (IQ3_XXS, 2 shards) | **Wired + faster than llama (round 87)**: `Runner::Qwen4` + `Session`; run/bench/serve/chat; GPU dense+MoE+head, batched GEMVs, 32-slot cache; prompt 143-172 ms/tok, decode 121-125 ms/step; ids 7/8 exact + 8th near-tie | same-window b13413 `-t 16`: prompt 458.4 ms/tok, decode 160.6 ms/tok (ours 2.65-3.2x / 1.30-1.33x faster; total 1.85-2.08x); 8th oracle id 524; `docs/QWEN4_ORACLE.md` | **objective met; optional MTP/prefix-reuse/GPU-QSA** |'
assert old in s
new = '| Qwen4-35B-A3B GSQ-RCO (IQ3_XXS, 2 shards) | **Wired; GDN/mHC GPU + cache64 (round 88)**: `Runner::Qwen4` + `Session`; run/bench/serve/chat; prompt 97-99 ms/tok, decode **98.8-100.1 ms/step**; ids **8/8 match llama CPU-only** | best llama is CPU-only `-ngl 0`: prompt 66-70 ms/tok, decode 104-109 ms/step, wall 1.13 s; `-ngl 99`: 458/160.6 ms/tok; MTP wrong on this model; `docs/QWEN4_ORACLE.md` | **decode 1.04-1.07x faster vs best llama; prompt 1.4x slower; total 1.13x slower — overall target still open** |'
s = s.replace(old, new, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)

# ARCHITECTURE
p = r'docs/ARCHITECTURE.md'
s = open(p, encoding='utf-8').read()
s += '''
- **ADR-25 — Qwen4 GDN/mHC GPU pipelines, PLE parallel, 64-slot cache, and
  the baseline correction (round 88).** `qwen4_gpu.rs` now runs the mHC read
  as one submit (`mhc_norm` -> down GEMV -> `mhc_lo` -> up GEMV ->
  `mhc_mixed`) and the whole GDN layer as one submit (f32 aux conv/dt/a/norm,
  dense-buffer qkv/beta-alpha/ssm_out GEMVs, `q35_conv`, `q35_delta`,
  `q4_gnorm`, ssm_out) with conv/delta state resident in VRAM and zeroed at
  open/reset; `ple_layer` key/value run row-parallel on host; expert cache
  is 64 slots/layer (2,887 MiB; 96 slots fails the 4.23 GiB allocation).
  Result: prompt 97-99 ms/tok, decode 98.8-100.1 ms/step, total 1.28-1.30 s;
  ids 8/8 match llama's CPU backend (`-ngl 0`) including the step-8 token
  `11751`; llama Vulkan (`-ngl 99`) picks `524` at that near-tie. A
  systematic baseline check found llama **CPU-only** is the fastest valid
  llama configuration here (prompt 66-70 ms/tok, decode 104-109 ms/step, wall
  1.13 s), and `--spec-type draft-mtp` in b13413 emits wrong tokens on this
  model; rounds 86/87's "faster than llama" compared against `-ngl 99` and
  is corrected. Against best llama, decode is 1.04-1.07x faster, prompt 1.4x
  slower, prompt+gen ~1.13x slower — overall target still open, remaining
  ideas PLE-on-GPU, merged MoE copy+gate/up submit, pre-warm, 80-slot cache,
  QSA/grouped MoE.
'''
open(p, 'w', encoding='utf-8', newline='').write(s)

# ENGINE_FLOW
p = r'docs/ENGINE_FLOW.md'
s = open(p, encoding='utf-8').read()
s = s.replace('## 4b. Example: muse-glimmer (rounds 70-87, CPU backend)', '## 4b. Example: muse-glimmer (rounds 70-88, CPU backend)', 1)
anchor = "   - The flow's fast/missing split records the reusable capability pattern and"
assert anchor in s
add = '''- Round 88 Qwen4 GDN/mHC GPU + cache64: decode 98.8-100.1 ms/step, prompt
  97-99 ms/tok; ids 8/8 match llama CPU-only (`-ngl 0`); best llama CPU-only
  is prompt 66-70 ms/tok, decode 104-109 ms/step, wall 1.13 s; MTP wrong on
  this model. Decode 1.04-1.07x faster, prompt 1.4x slower, total 1.13x
  slower -> overall target open. M6 2.92 / `round88_handoff.md`.
'''
s = s.replace(anchor, add + anchor, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)

for path, txt in [
    (r'docs/REQUIREMENTS.md', '''

**Round 88 (Qwen4 GDN/mHC GPU pipelines + cache64; M6 2.92).** GDN layer one submit (VRAM state), mHC read one submit, PLE key/value parallel, cache 64 slots (2,887 MiB; 96 fails alloc). Oracle ids 8/8 match llama CPU-only (`-ngl 0`); llama Vulkan `-ngl 99` picks 524 at the near-tie; `--spec-type draft-mtp` wrong on this model. Timing: prompt 97-99 ms/tok, decode 98.8-100.1 ms/step, total 1.28-1.30 s. Best llama CPU-only: prompt 66-70 ms/tok, decode 104-109 ms/step, wall 1.13 s -> decode 1.04-1.07x faster, prompt 1.4x slower, total 1.13x slower. Baseline correction for rounds 86/87 (`-ngl 99`). Tests: workspace green, CPU oracle 46.2 s, GPU oracle 14.4 s.
'''),
    (r'docs/IMPLEMENTATION_PLAN.md', '''

**Round 88 (Qwen4 GDN/mHC GPU + cache64; M6 2.92).** One-submit GDN/mHC pipelines, PLE parallel, cache 64; ids 8/8 match llama CPU-only; decode 98.8-100.1 vs llama 104-109 ms/step (faster), prompt 97-99 vs 66-70 (slower), total 1.28 vs 1.13 s; baseline corrected; overall target open.
'''),
    (r'docs/m6_validation.txt', '''

Round 88 (Qwen4 GDN/mHC GPU + PLE parallel + cache64)
- GDN one-submit pipeline (qkv/beta/conv/delta/gnorm/out; VRAM state 2.95 +
  62.9 MiB, zeroed cmd_fill_buffer, reset_gdn); mHC read one submit; PLE
  key/value parallel; cache 64 slots (2,887 MiB; 96 fails 4.23 GiB alloc).
- Oracle ids [11751,13,561,6511,314,9338,369,11751]; top5 logits 17.591293,
  16.203793, 16.121712, 15.904129, 15.318514. Matches llama CPU-only 8/8;
  llama -ngl 99 differs at step8 (524).
- Timing 2 runs: prompt 485.7/495.7 ms (97.1/99.1 ms/tok); gen 790.8/800.9
  ms (98.8/100.1 ms/step); ready 8.4-8.5 s; cache 2,887 MiB.
- llama CPU-only: -t8 prompt 70.31 ms/tok, decode 103.81 ms/tok, wall 1.128
  s; -t16 prompt 66.16, decode 107.34, wall 1.139 s; ids same 8/8.
  --spec-type draft-mtp wrong tokens ('Germany is Berlin') -> excluded.
- Status: decode 1.04-1.07x faster, prompt 1.4x slower, prompt+gen 1.13x
  slower than best llama; goal open.
- Tests: workspace green (engine 43 + 7 ignored, gguf 7, model 1, serve 6,
  tokenizer 2); CPU oracle 46.16 s; GPU oracle 14.44 s.
''')]:
    open(path, 'a', encoding='utf-8', newline='').write(txt)

p = r'docs/QWEN4_ORACLE.md'
s = open(p, encoding='utf-8').read()
s += '''
## Round 88 baseline correction: llama CPU-only is the best valid Qwen4 reference
Systematic check (same window, RX 6600M, 96 GB RAM):
- llama b13413 **CPU-only** `-ngl 0 -t 8 -c 512 --no-warmup`: prompt
  **70.31 ms/tok** (14.22 t/s), decode **103.81 ms/tok** (9.63 t/s), wall
  1.128 s; ids `[11751,13,561,6511,314,9338,369,11751]` (8/8, final `11751`).
- llama CPU-only `-ngl 0 -t 16`: prompt **66.16 ms/tok** (15.12 t/s), decode
  **107.34 ms/tok** (9.32 t/s), wall 1.139 s; same 8/8 ids.
- llama `-ngl 99 -t 16`: prompt 458.4 ms/tok, decode 160.6 ms/tok, wall
  3.474 s; ids ending `524` (step-8 near-tie).
- `--spec-type draft-mtp` in b13413 on this IQ3_XXS model emits wrong
  tokens (` Paris. The capital of Germany is Berlin`, ids ending
  `[9564,369,19241]`) at both `-ngl 0` (prompt 116.1, decode 92.9 ms/tok)
  and `-ngl 42` (prompt 866, decode 241 ms/tok); excluded.
- Our engine ids match llama CPU-only 8/8; at step 8 our top5 is
  `11751 -0.980`, `524 -1.109`; llama CPU top5 `11751 -1.094`, `524 -1.359`
  (same order). llama Vulkan `-ngl 99` picks `524` at this near-tie.

### Round 88 Qwen4 timing
- 2 runs default: prompt 485.7/495.7 ms for 5 tok (97.1/99.1 ms/tok,
  10.3/10.1 t/s); decode 790.8/800.9 ms for 8 (98.8/100.1 ms/step,
  10.1/10.0 t/s); total 1.28-1.30 s; ready 8.4-8.5 s GPU (arena 11.28 GiB,
  cache 2,887 MiB, head 398 MiB, shared 128 MiB, dense 1,173 MiB) + 2.4 s
  CPU dense. Decode is **1.04-1.07x faster** than best llama CPU-only;
  prompt is **1.4x slower**; prompt+gen is **~1.13x slower**. Vs llama
  `-ngl 99` ours is 4.6-4.7x faster prompt, 1.6x faster decode, ~2.7x faster
  prompt+gen.
'''
open(p, 'w', encoding='utf-8', newline='').write(s)

p = r'docs/QWEN4_BRINGUP_PLAN.md'
s = open(p, encoding='utf-8').read()
old = '**Round 87 progress (Runner/Session/CLI wired):**'
assert old in s
new = '''**Round 88 progress (GDN/mHC GPU pipelines + baseline correction):** GDN
layer one submit with VRAM conv/delta state; mHC read one submit; PLE
key/value parallel; expert cache 64 slots (2,887 MiB; 96 fails alloc). Ids
8/8 match llama CPU-only (`-ngl 0`); llama Vulkan (`-ngl 99`) differs at the
step-8 near-tie. Timing: prompt 97-99 ms/tok, decode 98.8-100.1 ms/step,
total 1.28-1.30 s. Best llama here is CPU-only: prompt 66-70 ms/tok, decode
104-109 ms/step, wall 1.13 s (`--spec-type draft-mtp` wrong on this model).
So decode is 1.04-1.07x faster, prompt 1.4x slower, prompt+gen ~1.13x
slower; overall target still open. Next: PLE on GPU, merge MoE miss copy
into gate/up submit, pre-warm, 80-slot cache, QSA/grouped MoE.
**Round 87 progress (Runner/Session/CLI wired):**'''
s = s.replace(old, new, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)
print('r88 docs updated')
