p = r'docs/M6_RESULTS.md'
s = open(p, encoding='utf-8').read()
old = 'Status: **round 83 done:'
assert old in s
new = ('Status: **round 84 done: Qwen4 CPU forward parallelized (bit-identical).** '
       'Row-parallel f32 matvecs (`matvec_rows_par`, rows independent so same per-row f32 order; '
       '`INF_QWEN4_THREADS` default all logical CPUs up to 16) for GDN/QSA/head/mHC; routed MoE '
       'experts run on 8 scoped threads; `Qwen4Cpu` uses parallel mHC read/head and head matvec. '
       'CLI oracle run: wall 70.3 -> **43.5 s**; 5-token prompt 28.0 -> **16.45 s** (3.29 s/tok); '
       '8 gen 39.0 -> **23.76 s (2.97 s/step)**; ids bit-identical (7/8 exact, 8th top-2 near-tie), '
       'first-token logits unchanged. Stage profile (16 threads): attn 0.68 s, ffn_mix+head 0.30 s, '
       '**MoE 2.41 s** (unchanged from 1 thread: per-expert scalar dequant+matvec, 8 workers, '
       'memory/dequant bound); 1-thread step was 3.89 s (attn 1.01, ffn_mix 0.45, moe 2.41). '
       'Still ~8x slower prompt-token and ~21x slower decode than llama b13413 `-t 16` '
       '(391 ms/tok prompt, 141 ms/tok decode); GPU engine is required for the speed goal. '
       'Oracle test 75.3 -> 46.0 s; tests engine 43 + 6 ignored, model 1. round 83 done:')
s = s.replace(old, new, 1)
old2 = '### 2.74 Round 70: Muse-Glimmer-1.5-30B text decoder (CPU backend)'
assert old2 in s
log = '''- Round 84: Qwen4 CPU forward parallelization (bit-identical). `qwen4exp.rs`:
  `matvec_rows` now calls `matvec_rows_par` (row chunks over `std::thread::scope`,
  large matrices >=2M MAC; per-row accumulation unchanged) + `qwen4_threads()`
  (`INF_QWEN4_THREADS`, default available logical CPUs clamped 1..16).
  `qwen4_cpu.rs`: parallel `mhc_mix_par`/`mhc_head_mix_par` (same per-row
  order), parallel head `out_w` matvec, routed MoE experts fanned out over 8
  scoped threads (each dequantizes its expert on demand; accumulation back in
  slot order), stage timers under `INF_QWEN4_CPU_TRACE`. CLI oracle run wall
  70.3 -> 43.5 s; prompt 28.0 -> 16.45 s (3.29 s/tok); gen 39.0 -> 23.76 s
  (2.97 s/step); `--dump-logits` identical (`11751 17.591288`, ...); ids
  identical `[11751,13,561,6511,314,9338,369,11751]`. 16-thread stage
  profile: attn 0.68 s, ffn_mix+head 0.30 s, MoE 2.41 s (vs 1 thread 3.89 s
  step: attn 1.01, ffn 0.45, moe 2.41) -> MoE is dequant/memory bound with
  only 8 expert workers. Ignored oracle test 46.0 s (was 75.3). Still 8x/21x
  slower than llama `-t 16` (391/141 ms); GPU Qwen4Engine next.

'''
s = s.replace(old2, log + old2, 1)
old3 = '## 3. Results (same measurement window; GW2 sharing the GPU)'
assert old3 in s
sec = '''### 2.88 Round 84: Qwen4 CPU forward parallelized (bit-identical; still far from llama)

- **Threading**: `matvec_rows` in `qwen4exp.rs` now dispatches row chunks to
  `std::thread::scope` workers for matrices >=2M MAC (`INF_QWEN4_THREADS`,
  default available CPUs clamped 1..16); per-row accumulation order is
  unchanged, so logits are bit-identical. `qwen4_cpu.rs` uses parallel
  `mhc_mix_par`/`mhc_head_mix_par`, parallel `output.weight` matvec, and runs
  the 8 routed MoE experts on scoped threads (each dequantizes its own expert
  slice; accumulation restored to slot order).
- **Result**: CLI `The capital of France is` + 8 gen wall **43.5 s** (was
  70.3); prompt **16.45 s** (was 28.0, 3.29 s/tok); gen **23.76 s**, 2.97 s/step
  (was 4.87). Logits and ids unchanged: `[11751,13,561,6511,314,9338,369,
  11751]`; `--dump-logits` `11751 17.591288`, `31586 16.203773`,
  `1259 16.121675`, `3750 15.904111`, `7201 15.318502`. Oracle test 46.0 s
  (was 75.3), still passes (steps 1-7 exact, step 8 top-2 near-tie).
- **Profile (16 threads, per token)**: attn (mHC+GDN/QSA) 0.68 s, ffn_mix+head
  0.30 s, **MoE 2.41 s**, PLE 0.01 s. With `INF_QWEN4_THREADS=1`: 3.89 s step
  (attn 1.01, ffn+head 0.45, moe 2.41). MoE doesn't scale because only 8
  expert workers run and each does scalar `dequantize_row` + sequential
  matvecs; it is dequant/memory bound (about 1 GB compressed experts read and
  ~4 GB f32 temporaries written per token).
- **Versus llama** (b13413 `-t 16`: prompt 391 ms/tok, decode 141 ms/tok):
  ours is still ~8.4x slower per prompt token and ~21x slower per decode
  step. CPU tuning has hit a wall; the speed goal needs the Vulkan engine
  (resident dense weights + expert arena/cache + GPU GEMV/GDN/mHC/MoE).
- **Tests**: workspace green (`r84_workspace_tests.txt`): engine 43 + 6
  ignored, gguf 7, model 1, serve 6, tokenizer 2; oracle ignored test 46.0 s;
  CLI log `r84_cli_qwen4_par.txt`; trace `r84_*`.

## 3. Results (same measurement window; GW2 sharing the GPU)'''
s = s.replace(old3, sec, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)

# README
p = r'README.md'
s = open(p, encoding='utf-8').read()
s = s.replace('rounds 70-83 Muse-Glimmer text decoder', 'rounds 70-84 Muse-Glimmer text decoder')
s = s.replace('(rounds 70-83, CPU backend)', '(rounds 70-84, CPU backend)')
s = s.replace('See M6 sections 2.74-2.87 and', 'See M6 sections 2.74-2.88 and')
old = '''  Oracle test ignored passes (75.3 s); tests engine 43 + 6 ignored, model 1;
  M6 §2.87 / `tools/ref/round83_handoff.md`.'''
assert old in s
new = '''  Oracle test ignored passes (75.3 s); tests engine 43 + 6 ignored, model 1;
  M6 §2.87 / `tools/ref/round83_handoff.md`.
- **Qwen4 CPU parallelized (round 84)**: row-parallel f32 matvecs
  (`INF_QWEN4_THREADS`, default ≤16), parallel mHC/head, 8-thread routed
  experts; bit-identical logits/ids. CLI oracle wall 70.3 -> **43.5 s**;
  prompt 28.0 -> **16.45 s**; gen 39.0 -> **23.76 s (2.97 s/step)**; stage
  profile attn 0.68, ffn+head 0.30, **MoE 2.41 s** (scalar expert dequant
  bound). Still ~8x/21x slower than llama `-t 16` (391/141 ms); GPU
  `Qwen4Engine` is the next required step. M6 §2.88 /
  `tools/ref/round84_handoff.md`.'''
s = s.replace(old, new, 1)
old = '''Round 83 (Qwen4 CPU forward): `qwen4_cpu.rs` + CLI `run` path; 7/8 oracle ids
exact, 8th near-tie; 4.87 s/step; tests engine **43 + 6 ignored**; M6 §2.87,
`tools/ref/round83_handoff.md`.'''
new = '''Round 83 (Qwen4 CPU forward): `qwen4_cpu.rs` + CLI `run` path; 7/8 oracle ids
exact, 8th near-tie; 4.87 s/step; tests engine **43 + 6 ignored**; M6 §2.87,
`tools/ref/round83_handoff.md`.
Round 84 (Qwen4 parallel CPU): `INF_QWEN4_THREADS` row-parallel matvecs + MoE
experts; bit-identical; 2.97 s/step / 16.45 s prompt; M6 §2.88,
`tools/ref/round84_handoff.md`.'''
assert old in s
s = s.replace(old, new, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)

# STRETCH
p = r'docs/STRETCH_STATUS.md'
s = open(p, encoding='utf-8').read()
s = s.replace('# Stretch objective status (rounds 1-83)', '# Stretch objective status (rounds 1-84)', 1)
s = s.replace('M6_RESULTS 2.29-2.87', 'M6_RESULTS 2.29-2.88', 1)
old = '| Qwen4-35B-A3B GSQ-RCO (IQ3_XXS, 2 shards) | **CPU forward works (round 83)**: `Qwen4Cpu` + CLI `run` greedy; prompt 28.0 s/5 tok, gen 4.87 s/step; ids 7/8 exact, 8th top-2 near-tie | b13413 `-t 16`: prompt 391 ms/tok, decode 141 ms/tok; 8th oracle id 524; `docs/QWEN4_ORACLE.md` | **working but ~13x/35x slower; Vulkan engine next** |'
assert old in s
new = '| Qwen4-35B-A3B GSQ-RCO (IQ3_XXS, 2 shards) | **CPU forward works + parallel (rounds 83-84)**: `Qwen4Cpu` + CLI `run`; prompt 16.45 s/5 tok, gen 2.97 s/step; ids 7/8 exact, 8th top-2 near-tie | b13413 `-t 16`: prompt 391 ms/tok, decode 141 ms/tok; 8th oracle id 524; `docs/QWEN4_ORACLE.md` | **working but ~8x/21x slower; CPU wall → Vulkan engine next** |'
s = s.replace(old, new, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)

# ARCHITECTURE
p = r'docs/ARCHITECTURE.md'
s = open(p, encoding='utf-8').read()
s += '''
- **ADR-21 — Qwen4 CPU parallelization: bit-identical speedup, then CPU wall
  (round 84).** `matvec_rows`/`matvec_rows_par` split large matrices
  (>=2M MAC) into row chunks on scoped threads (`INF_QWEN4_THREADS`, default
  available CPUs <=16); `mhc_mix_par`/`mhc_head_mix_par` do the same for the
  mHC/head projections; routed MoE experts run on 8 scoped threads. Because
  rows and experts are independent and accumulation order is preserved,
  logits/ids are bit-identical. CLI oracle run: 70.3 -> 43.5 s; prompt
  28.0 -> 16.45 s; gen 4.87 -> 2.97 s/step. Stage profile (16 threads): attn
  0.68 s, ffn+head 0.30 s, MoE **2.41 s** (unchanged from 1 thread: only 8
  expert workers, scalar `dequantize_row` + sequential matvecs, dequant/
  memory bound), PLE 0.01 s. Versus llama b13413 `-t 16` (391 ms/tok prompt,
  141 ms/tok decode) the CPU path is still ~8.4x/21x slower — CPU tuning has
  hit its wall (dense f32 ~9 GiB read + ~1 GiB expert dequant per token), so
  the Vulkan `Qwen4Engine` (resident quantized dense weights, host-imported
  expert arena/cache, GPU GEMV/GDN/mHC/MoE, host QSA for short context) is
  the required next step for the "faster than llama" objective.
'''
open(p, 'w', encoding='utf-8', newline='').write(s)

# ENGINE_FLOW
p = r'docs/ENGINE_FLOW.md'
s = open(p, encoding='utf-8').read()
s = s.replace('## 4b. Example: muse-glimmer (rounds 70-83, CPU backend)', '## 4b. Example: muse-glimmer (rounds 70-84, CPU backend)', 1)
anchor = "   - The flow's fast/missing split records the reusable capability pattern and"
assert anchor in s
add = '''- Round 84 Qwen4 CPU parallel: `INF_QWEN4_THREADS` row-parallel matvecs +
  parallel mHC/head + 8-thread routed experts; bit-identical; CLI oracle wall
  43.5 s, prompt 16.45 s, gen 2.97 s/step (attn 0.68, ffn+head 0.30, MoE
  2.41 s — dequant bound). Still ~8x/21x slower than llama `-t 16`; Vulkan
  `Qwen4Engine` next. M6 2.88 / `round84_handoff.md`.
'''
s = s.replace(anchor, add + anchor, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)

for path, txt in [
    (r'docs/REQUIREMENTS.md', '''

**Round 84 (Qwen4 CPU parallel; M6 2.88).** Row-parallel f32 matvecs (`INF_QWEN4_THREADS`), parallel mHC/head, 8-thread routed experts; bit-identical logits/ids. CLI oracle: prompt 16.45 s (was 28.0), gen 2.97 s/step (was 4.87), wall 43.5 s; stage profile attn 0.68, ffn+head 0.30, MoE 2.41 s (scalar dequant bound). Still ~8x/21x slower than llama `-t 16`; Vulkan Qwen4Engine next. Tests engine 43 + 6 ignored.
'''),
    (r'docs/IMPLEMENTATION_PLAN.md', '''

**Round 84 (Qwen4 CPU parallel; M6 2.88).** `INF_QWEN4_THREADS` matvec/mHC/head/expert parallelism; bit-identical; prompt 16.45 s, gen 2.97 s/step; MoE 2.41 s dequant bound; next Vulkan engine. Tests engine 43+6 ignored.
'''),
    (r'docs/m6_validation.txt', '''

Round 84 (Qwen4 CPU parallel; bit-identical)
- matvec_rows_par row chunks (>=2M MAC) + qwen4_threads(); mhc_mix_par/
  mhc_head_mix_par; parallel head; 8 scoped routed expert threads; stage
  timers.
- CLI oracle: wall 43.5 s; prompt 16.45 s (5 tok, 3.29 s/tok); gen 23.76 s
  (8 tok, 2.97 s/step); ids [11751,13,561,6511,314,9338,369,11751] unchanged;
  dump-logits top5 identical (11751 17.591288, 31586 16.203773, 1259 16.121675,
  3750 15.904111, 7201 15.318502).
- Stage profile 16t: attn 0.68, ffn_mix+head 0.30, moe 2.41, ple 0.01 s;
  1t: step 3.89 s (attn 1.01, ffn 0.45, moe 2.41).
- Tests: workspace exit 0; engine 43 + 6 ignored, gguf 7, model 1, serve 6,
  tokenizer 2 (r84_workspace_tests.txt); ignored oracle test 46.0 s pass.
''')]:
    open(path, 'a', encoding='utf-8', newline='').write(txt)
print('docs updated')
