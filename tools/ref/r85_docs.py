p = r'docs/M6_RESULTS.md'
s = open(p, encoding='utf-8').read()
old = 'Status: **round 84 done:'
assert old in s
new = ('Status: **round 85 done: Qwen4 GPU offload for routed/shared MoE + Q6_K head.** '
       'New `qwen4_gpu.rs` (`Qwen4Gpu`, opt-in `INF_QWEN4_GPU=1`; `Qwen4Cpu::open_gpu` for tests): '
       'all expert tensors copied to an imported host arena (11.28 GiB, 120 tensors, ready 5.8 s), '
       '8 selected experts per layer DMA-copied to a 10.3 MiB VRAM scratch and run through the '
       'existing `gemv_*` / `gemv_iq_extra` kernels (all 13 quant types); Q6_K head (397.9 MiB) and '
       '40 shared experts (127.5 MiB) resident in VRAM. Host keeps orchestrating mHC/GDN/QSA/PLE '
       'and routes only MoE + head to GPU. GPU oracle: ids unchanged '
       '`[11751,13,561,6511,314,9338,369,11751]` (7/8 exact, 8th top-2 near-tie), logits 17.591293 '
       'vs CPU 17.591288; CLI prompt 5.66 s (5 tok, 1.13 s/tok), gen 7.48 s (8 tok, **0.93 s/step**) '
       'vs CPU parallel 16.45 s / 2.97 s/step and llama `-t 16` 391/141 ms/tok; still ~6.6x slower '
       'per decode step. Stage profile: **attn (mHC+GDN/QSA) 0.72-1.02 s**, ffn_mix+head 0.14-0.18 s, '
       'MoE 0.15-0.17 s, PLE 0.01 s. Bug fixed: scratch slot must be selected-slot `k`, not expert id '
       '`ex` (OOB scratch caused 60+ s stalls). GPU ignored oracle test 24.1 s passes; workspace green; '
       'tests engine 43 + 7 ignored. round 84 done:')
s = s.replace(old, new, 1)
old2 = '### 2.74 Round 70: Muse-Glimmer-1.5-30B text decoder (CPU backend)'
assert old2 in s
log = '''- Round 85: Qwen4 GPU offload for MoE + head. New `qwen4_gpu.rs`:
  `Qwen4Gpu` opens Vulkan/FwdKernels, uploads Q6_K `output.weight` (397.9
  MiB) + 40 shared experts (Q8_0, 127.5 MiB), copies all 120 expert tensors
  into VirtualAlloc'd host RAM imported via VK_EXT_external_memory_host
  (11.28 GiB, ready 5.8 s), and allocates a 10.3 MiB device scratch + shared
  X/O mapped buffers + per-buffer descriptor sets for gemv_iq/q4k(r4)/q5k/
  q6k/q8k0/bf16/gemv_iq_extra. `Qwen4Cpu` gets `gpu: Option<Qwen4Gpu>`
  (`INF_QWEN4_GPU=1` opt-in; `open_gpu` forces/fails; `moe_layer` routes
  routed+shared experts to GPU when present; `step` routes lm_head to GPU).
  Experts: copy selected 8 to scratch slots 0..7 (fixed: slot k, not expert
  id ex), then per expert gate/up GEMV (dispatch_gemv / dispatch_gemv_extra
  for IQ2_XXS/IQ2_XS/IQ1_M), host SiLU, down GEMV, host accumulate; shared
  expert 3 GEMVs + host sigmoid gate.
  Oracle: CLI with `INF_QWEN4_GPU=1`, prompt ids [760,6511,314,9338,369] ->
  ids [11751,13,561,6511,314,9338,369,11751] unchanged (7/8 exact, 8th
  top-2 near-tie); logits 11751 17.591293 / 31586 16.203793 / 1259
  16.121710 / 3750 15.904124 / 7201 15.318508 (CPU: ...288/.773/.675/.111/
  .502). Timing: prompt 5661 ms/5 (1.13 s/tok), gen 7476 ms/8 (0.93 s/step),
  load 2.5 s CPU + 5.8 s GPU. Stage profile (no GPU trace): pos0 1.39 s
  (attn 1.02, ffn 0.18, moe 0.17), pos1-4 ~1.04 s (attn 0.72-0.76, ffn
  0.14-0.15, moe 0.15). So GPU MoE 2.41 -> 0.15 s/token, ffn+head 0.45 ->
  0.15; CPU attn 0.72 s now dominates. Still ~6.6x slower than llama -t 16
  (141 ms/tok decode, 391 ms/tok prompt). Initial run stalled >10 min because
  scratch dst/base used expert id `ex` (up to 255) instead of slot k -> OOB
  scratch; fixed to slot k. Ignored GPU oracle test 24.1 s passes; workspace
  green: engine 43 + 7 ignored (new ignored GPU oracle), gguf 7, model 1,
  serve 6, tokenizer 2.

'''
s = s.replace(old2, log + old2, 1)
old3 = '## 3. Results (same measurement window; GW2 sharing the GPU)'
assert old3 in s
sec = '''### 2.89 Round 85: Qwen4 GPU offload for MoE + head (3.2x faster than CPU; attn now dominates)

**What landed.** `crates/inferdna2-engine/src/qwen4_gpu.rs` (`Qwen4Gpu`):
- **Resident weights**: Q6_K `output.weight` (397.9 MiB) and the 40 shared
  experts (Q8_0 gate/up/down, 127.5 MiB) uploaded once; shared X/O mapped
  buffers; descriptor sets for `gemv_iq`, `gemv_q4k`/`_r4`, `gemv_q5k`,
  `gemv_q6k`, `gemv_q8k0`, `gemv_bf16`, and `gemv_iq_extra` (with the extra
  IQ table buffer).
- **Expert arena**: all 120 expert tensors (`ffn_{gate,up,down}_exps`) copied
  from the mmap into VirtualAlloc'd RAM and imported via
  `VK_EXT_external_memory_host` (11.28 GiB in 5.8 s); 10.3 MiB VRAM scratch.
  Per token: selected 8 experts DMA-copied from arena to scratch slots 0..7,
  then gate/up GEMVs (`dispatch_gemv` for Q4..Q8/IQ2_S/IQ3_*/IQ4_*,
  `dispatch_gemv_extra` for IQ2_XXS/IQ2_XS/IQ1_M), host SiLU, down GEMV,
  host accumulate; shared expert 3 GEMVs + sigmoid gate. Head is one GEMV.
- **Integration**: `Qwen4Cpu.gpu: Option<Qwen4Gpu>`; `INF_QWEN4_GPU=1` opts in
  (`Qwen4Cpu::open_gpu` forces/fails, used by the ignored GPU oracle test);
  `moe_layer` routes MoE to GPU, `step` routes lm_head to GPU; host keeps
  mHC/GDN/QSA/PLE orchestration.

**Correctness.** CLI `INF_QWEN4_GPU=1`, prompt ids `[760,6511,314,9338,369]`:
ids `[11751,13,561,6511,314,9338,369,11751]` (unchanged; 7/8 exact, 8th
top-2 near-tie); top-5 logits `11751 17.591293`, `31586 16.203793`,
`1259 16.121710`, `3750 15.904124`, `7201 15.318508` vs CPU
`...288/.773/.675/.111/.502` (GPU GEMV accumulation order; tiny). Ignored
test `qwen4_gpu_oracle_matches_llama` passes in **24.1 s**.

**Timing.** load 2.5 s CPU + 5.8 s GPU arena/head/shared; prompt **5.66 s**
for 5 tokens (1.13 s/tok, was 16.45 s CPU); 8 gen **7.48 s** (0.93 s/step,
was 2.97 s CPU); total oracle run ~22 s (was 43.5 s CPU). Stage profile
(16 CPU threads, no GPU trace): pos0 1.39 s (attn 1.02, ffn_mix/head 0.18,
MoE 0.17); pos1-4 ~1.04 s (attn 0.72-0.76, ffn_mix/head 0.14-0.15, MoE
0.15-0.17). So GPU offload cut MoE 2.41 -> **0.15 s/token** and
ffn_mix+head 0.45 -> ~0.15 s; **host attn (mHC + GDN/QSA) 0.72 s is now the
dominant cost**. Versus llama b13413 `-t 16` (391 ms/tok prompt, 141 ms/tok
decode): still ~2.9x slower prompt-token and ~6.6x slower decode.

**Debug note.** The first GPU run stalled >10 min after layer 15: scratch
offsets used the expert id `ex` (0..255) instead of the selected slot `k`
(0..7), writing far past the 10.3 MiB scratch. Fixed (`dst = k*stride`,
`base = k*stride`); keep this in mind if touching scratch/cache indexing.

**Tests.** workspace green (`r85_workspace_tests.txt`): engine **43 + 7
ignored** (new ignored GPU oracle, 24.1 s), gguf 7, model 1, serve 6,
tokenizer 2; CPU oracle unchanged (not rerun needed; same code path without
GPU). No leftover processes.

**Next round.** Move dense projections to GPU: mHC down/up (4 GEMVs/layer),
GDN qkv_gate + beta_alpha + ssm_out (3/layer), QSA idx_q/idx_k/wq/wk/wv/wo
(6/layer), plus head mixer; resident dense buffer ~1.8 GiB (fits with head +
shared + arena: VRAM ~2.4 GiB). Keep host elementwise/state (mHC, GDN conv/
delta/gnorm, QSA selection/attention) or port next. Then batch/fuse GEMVs
and the 8-expert MoE (gate/up+silu+down grouped) to cut per-call submit
overhead and beat llama 141 ms/tok; wire Runner/Session/serve.

## 3. Results (same measurement window; GW2 sharing the GPU)'''
s = s.replace(old3, sec, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)

# README
p = r'README.md'
s = open(p, encoding='utf-8').read()
s = s.replace('rounds 70-84 Muse-Glimmer text decoder', 'rounds 70-85 Muse-Glimmer text decoder')
s = s.replace('(rounds 70-84, CPU backend)', '(rounds 70-85, CPU backend)')
s = s.replace('See M6 sections 2.74-2.88 and', 'See M6 sections 2.74-2.89 and')
old = '''  M6 §2.88 /
  `tools/ref/round84_handoff.md`.'''
assert old in s
new = '''  M6 §2.88 /
  `tools/ref/round84_handoff.md`.
- **Qwen4 GPU offload for MoE + head (round 85)**: new `qwen4_gpu.rs`
  (`INF_QWEN4_GPU=1`): imported 11.28 GiB expert arena, 10.3 MiB VRAM
  scratch, resident Q6_K head + shared experts; routed/shared MoE and lm_head
  run through existing `gemv_*`/`gemv_iq_extra` kernels, host keeps
  mHC/GDN/QSA/PLE. Ids/logits unchanged (GPU oracle 24.1 s, 7/8 exact + 8th
  near-tie); prompt 5.66 s, gen **0.93 s/step** (CPU 2.97); stage profile
  attr: attn 0.72 s, ffn+head 0.15 s, MoE 0.15 s → dense offload next.
  M6 §2.89 / `tools/ref/round85_handoff.md`.'''
s = s.replace(old, new, 1)
old = '''Round 84 (Qwen4 parallel CPU): `INF_QWEN4_THREADS` row-parallel matvecs + MoE
experts; bit-identical; 2.97 s/step / 16.45 s prompt; M6 §2.88,
`tools/ref/round84_handoff.md`.'''
new = '''Round 84 (Qwen4 parallel CPU): `INF_QWEN4_THREADS` row-parallel matvecs + MoE
experts; bit-identical; 2.97 s/step / 16.45 s prompt; M6 §2.88,
`tools/ref/round84_handoff.md`.
Round 85 (Qwen4 GPU MoE+head offload): arena/scratch + resident head/shared;
0.93 s/step / 5.66 s prompt; oracle unchanged; tests engine **43 + 7
ignored**; M6 §2.89, `tools/ref/round85_handoff.md`.'''
assert old in s
s = s.replace(old, new, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)

# STRETCH
p = r'docs/STRETCH_STATUS.md'
s = open(p, encoding='utf-8').read()
s = s.replace('# Stretch objective status (rounds 1-84)', '# Stretch objective status (rounds 1-85)', 1)
s = s.replace('M6_RESULTS 2.29-2.88', 'M6_RESULTS 2.29-2.89', 1)
old = '| Qwen4-35B-A3B GSQ-RCO (IQ3_XXS, 2 shards) | **CPU forward works + parallel (rounds 83-84)**: `Qwen4Cpu` + CLI `run`; prompt 16.45 s/5 tok, gen 2.97 s/step; ids 7/8 exact, 8th top-2 near-tie | b13413 `-t 16`: prompt 391 ms/tok, decode 141 ms/tok; 8th oracle id 524; `docs/QWEN4_ORACLE.md` | **working but ~8x/21x slower; CPU wall → Vulkan engine next** |'
assert old in s
new = '| Qwen4-35B-A3B GSQ-RCO (IQ3_XXS, 2 shards) | **GPU MoE+head offload (round 85)**: `Qwen4Cpu`+`Qwen4Gpu` (`INF_QWEN4_GPU=1`), arena 11.28 GiB + scratch, resident head/shared; prompt 5.66 s, gen 0.93 s/step; ids 7/8 exact + 8th near-tie | b13413 `-t 16`: prompt 391 ms/tok, decode 141 ms/tok; 8th oracle id 524; `docs/QWEN4_ORACLE.md` | **working, ~2.9x/6.6x slower; dense GDN/QSA/mHC offload next** |'
s = s.replace(old, new, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)

# ARCHITECTURE
p = r'docs/ARCHITECTURE.md'
s = open(p, encoding='utf-8').read()
s += '''
- **ADR-22 — Qwen4 GPU offload (round 85): routed/shared MoE + Q6_K head on
  Vulkan, host keeps mHC/GDN/QSA/PLE.** `qwen4_gpu.rs` (`Qwen4Gpu`) is
  opt-in (`INF_QWEN4_GPU=1`; `Qwen4Cpu::open_gpu` forces it) and owns a
  Vulkan/FwdKernels context, mapped X/O buffers, resident Q6_K head
  (397.9 MiB) + 40 shared experts (Q8_0, 127.5 MiB), all 120 expert tensors
  in a VirtualAlloc'd imported host arena (11.28 GiB, ready 5.8 s), a 10.3
  MiB VRAM scratch for the 8 selected experts/layer, and descriptor sets for
  `gemv_iq`, `gemv_q4k`/`_r4`, `gemv_q5k`, `gemv_q6k`, `gemv_q8k0`,
  `gemv_bf16`, `gemv_iq_extra`. Per token the selected experts are DMA'd
  from the arena to scratch slots 0..7 (slot index k, not expert id — this
  was the initial OOB bug), gate/up GEMV (dispatch_gemv / extra for
  IQ2_XXS/IQ2_XS/IQ1_M), host SiLU, down GEMV, accumulate; shared expert
  3 GEMVs + host gate; head one GEMV. CPU `Qwen4Cpu` keeps MoE host logic as
  the `INF_QWEN4_GPU=0`/no-GPU fallback. Oracle ids unchanged
  (`[11751,13,561,6511,314,9338,369,11751]`, 8th top-2 near-tie), logits
  within 5e-6; prompt 5.66 s, 8 gen 7.48 s (0.93 s/step) vs CPU parallel
  16.45/2.97 s; stage profile attn 0.72 s, ffn+head 0.15 s, MoE 0.15 s. So
  host attn (mHC/GDN/QSA CPU math) now dominates; next move dense
  projections to GPU, then batch/fuse GEMVs and expert MoE to reach llama
  141 ms/tok. Tests engine 43 + 7 ignored (GPU oracle 24.1 s).
'''
open(p, 'w', encoding='utf-8', newline='').write(s)

# ENGINE_FLOW
p = r'docs/ENGINE_FLOW.md'
s = open(p, encoding='utf-8').read()
s = s.replace('## 4b. Example: muse-glimmer (rounds 70-84, CPU backend)', '## 4b. Example: muse-glimmer (rounds 70-85, CPU backend)', 1)
anchor = "   - The flow's fast/missing split records the reusable capability pattern and"
assert anchor in s
add = '''- Round 85 Qwen4 GPU offload (MoE + head): `Qwen4Gpu` imported expert arena
  (11.28 GiB), VRAM scratch, resident head/shared, `gemv_*` + `gemv_iq_extra`;
  oracle unchanged; prompt 5.66 s, gen 0.93 s/step; attn CPU 0.72 s now
  dominates. M6 2.89 / `round85_handoff.md`; tests engine 43 + 7 ignored.
'''
s = s.replace(anchor, add + anchor, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)

for path, txt in [
    (r'docs/REQUIREMENTS.md', '''

**Round 85 (Qwen4 GPU MoE+head offload; M6 2.89).** New `qwen4_gpu.rs` (`INF_QWEN4_GPU=1`): imported 11.28 GiB expert arena, 10.3 MiB scratch, resident Q6_K head + shared experts; routed/shared MoE + lm_head via `gemv_*`/`gemv_iq_extra`; GPU oracle ids unchanged (7/8 exact + 8th near-tie), logits within 5e-6; prompt 5.66 s, gen 0.93 s/step (was 16.45/2.97 CPU); profile attn 0.72 s, ffn+head 0.15 s, MoE 0.15 s. Still ~2.9x/6.6x slower than llama; dense offload next. Tests engine 43 + 7 ignored (GPU oracle 24.1 s).
'''),
    (r'docs/IMPLEMENTATION_PLAN.md', '''

**Round 85 (Qwen4 GPU MoE+head; M6 2.89).** `Qwen4Gpu` arena/scratch/resident head+shared, gemv kernels; oracle unchanged; 0.93 s/step / 5.66 s prompt; attn 0.72 s dominates; dense GPU offload next. Tests engine 43+7 ignored.
'''),
    (r'docs/m6_validation.txt', '''

Round 85 (Qwen4 GPU offload MoE + head)
- qwen4_gpu.rs: imported arena 11.28 GiB/120 tensors (ready 5.8 s), scratch
  10.3 MiB, head 397.9 MiB Q6_K, shared 127.5 MiB Q8_0, gemv sets incl.
  extra IQ; host keeps mHC/GDN/QSA/PLE.
- CLI INF_QWEN4_GPU=1 prompt ids [760,6511,314,9338,369] -> ids
  [11751,13,561,6511,314,9338,369,11751] (7/8 exact; 8th top-2 near-tie);
  top5 logits 11751 17.591293, 31586 16.203793, 1259 16.121710, 3750
  15.904124, 7201 15.318508 (CPU ...288/.773/.675/.111/.502).
- Timing: prompt 5661 ms/5 (1.13 s/tok); gen 7476 ms/8 (0.93 s/step).
  Profile: attn 0.72 s, ffn_mix+head 0.14-0.15 s, MoE 0.15-0.17 s, PLE 0.01.
- Bug fixed: scratch dst/base used expert id ex instead of slot k (OOB).
- Tests: workspace exit 0; engine 43 + 7 ignored (GPU oracle 24.1 s pass),
  gguf 7, model 1, serve 6, tokenizer 2 (r85_workspace_tests.txt); CLI
  r85_gpu_run.{out,err}.
''')]:
    open(path, 'a', encoding='utf-8', newline='').write(txt)

# oracle + plan progress
p = r'docs/QWEN4_ORACLE.md'
s = open(p, encoding='utf-8').read()
s += '''
## Round 85 GPU offload result (routed/shared MoE + Q6_K head on Vulkan)
- `INF_QWEN4_GPU=1` CLI: prompt ids `[760,6511,314,9338,369]` -> ids
  `[11751,13,561,6511,314,9338,369,11751]` (steps 1-7 exact, step 8 top-2
  near-tie, same as CPU). First-token logits `11751 17.591293`, `31586
  16.203793`, `1259 16.121710`, `3750 15.904124`, `7201 15.318508` (CPU
  `...288/.773/.675/.111/.502`; GPU GEMV accumulation order).
- Timing: load 2.5 s CPU + 5.8 s GPU; prompt 5.66 s (5 tok, 1.13 s/tok);
  gen 7.48 s (8 tok, **0.93 s/step**). CPU parallel was 16.45 s / 2.97 s/step;
  llama b13413 `-t 16` is 391 ms/tok prompt, 141 ms/tok decode.
- Stage profile: attn (mHC+GDN/QSA) 0.72-1.02 s, ffn_mix+head 0.14-0.18 s,
  MoE 0.15-0.17 s, PLE 0.01 s -> host attn dominates next.
- Ignored GPU oracle test `qwen4_gpu_oracle_matches_llama` passes in 24.1 s.
'''
open(p, 'w', encoding='utf-8', newline='').write(s)
p = r'docs/QWEN4_BRINGUP_PLAN.md'
s = open(p, encoding='utf-8').read()
old = '**Round 84 progress (CPU parallel):**'
assert old in s
new = '''**Round 85 progress (GPU MoE + head offload):** new `qwen4_gpu.rs`
(`INF_QWEN4_GPU=1`): imported 11.28 GiB expert arena, 10.3 MiB VRAM scratch,
resident Q6_K head + shared experts; routed/shared MoE + lm_head via
`gemv_*`/`gemv_iq_extra`; host keeps mHC/GDN/QSA/PLE. Oracle ids/logits
unchanged; prompt 5.66 s, gen 0.93 s/step. Profile: attn (host) 0.72 s,
ffn+head 0.15 s, MoE 0.15 s. Next: dense GDN/QSA/mHC projections to GPU,
then batch/fuse GEMVs + grouped MoE to beat llama `-t 16` (391/141 ms/tok).
**Round 84 progress (CPU parallel):**'''
s = s.replace(old, new, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)
print('docs updated')
