# Remaining Round 85 doc updates (M6 was already written by r85_docs.py).
p = r'README.md'
s = open(p, encoding='utf-8').read()
s = s.replace('rounds 70-84 Muse-Glimmer text decoder', 'rounds 70-85 Muse-Glimmer text decoder')
s = s.replace('(rounds 70-84, CPU backend)', '(rounds 70-85, CPU backend)')
s = s.replace('See M6 sections 2.74-2.88 and', 'See M6 sections 2.74-2.89 and')
old = '''M6 §2.88 /
  `tools/ref/round84_handoff.md`.'''
assert old in s
new = '''M6 §2.88 /
  `tools/ref/round84_handoff.md`.
- **Qwen4 GPU offload for MoE + head (round 85)**: new `qwen4_gpu.rs`
  (`INF_QWEN4_GPU=1`): imported 11.28 GiB expert arena, 10.3 MiB VRAM
  scratch, resident Q6_K head + shared experts; routed/shared MoE and lm_head
  run through existing `gemv_*`/`gemv_iq_extra` kernels, host keeps
  mHC/GDN/QSA/PLE. Ids/logits unchanged (GPU oracle 24.1 s, 7/8 exact + 8th
  near-tie); prompt 5.66 s, gen **0.93 s/step** (CPU 2.97); stage profile:
  attn 0.72 s, ffn+head 0.15 s, MoE 0.15 s -> dense offload next.
  M6 §2.89 / `tools/ref/round85_handoff.md`.'''
s = s.replace(old, new, 1)
old = '''Round 84 (Qwen4 parallel CPU): `INF_QWEN4_THREADS` row-parallel matvecs + MoE
experts; bit-identical; 2.97 s/step / 16.45 s prompt; M6 §2.88,
`tools/ref/round84_handoff.md`.'''
assert old in s
new = old + '''
Round 85 (Qwen4 GPU MoE+head offload): arena/scratch + resident head/shared;
0.93 s/step / 5.66 s prompt; oracle unchanged; tests engine **43 + 7
ignored**; M6 §2.89, `tools/ref/round85_handoff.md`.'''
s = s.replace(old, new, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)

p = r'docs/STRETCH_STATUS.md'
s = open(p, encoding='utf-8').read()
s = s.replace('# Stretch objective status (rounds 1-84)', '# Stretch objective status (rounds 1-85)', 1)
s = s.replace('M6_RESULTS 2.29-2.88', 'M6_RESULTS 2.29-2.89', 1)
old = '| Qwen4-35B-A3B GSQ-RCO (IQ3_XXS, 2 shards) | **CPU forward works + parallel (rounds 83-84)**: `Qwen4Cpu` + CLI `run`; prompt 16.45 s/5 tok, gen 2.97 s/step; ids 7/8 exact, 8th top-2 near-tie | b13413 `-t 16`: prompt 391 ms/tok, decode 141 ms/tok; 8th oracle id 524; `docs/QWEN4_ORACLE.md` | **working but ~8x/21x slower; CPU wall → Vulkan engine next** |'
assert old in s
new = '| Qwen4-35B-A3B GSQ-RCO (IQ3_XXS, 2 shards) | **GPU MoE+head offload (round 85)**: `Qwen4Cpu`+`Qwen4Gpu` (`INF_QWEN4_GPU=1`), arena 11.28 GiB + scratch, resident head/shared; prompt 5.66 s, gen 0.93 s/step; ids 7/8 exact + 8th near-tie | b13413 `-t 16`: prompt 391 ms/tok, decode 141 ms/tok; 8th oracle id 524; `docs/QWEN4_ORACLE.md` | **working, ~2.9x/6.6x slower; dense GDN/QSA/mHC offload next** |'
s = s.replace(old, new, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)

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
  3 GEMVs + host gate; head one GEMV. CPU `Qwen4Cpu` keeps its MoE host
  logic as the no-GPU fallback. Oracle ids unchanged
  (`[11751,13,561,6511,314,9338,369,11751]`, 8th top-2 near-tie), logits
  within 5e-6; prompt 5.66 s, 8 gen 7.48 s (0.93 s/step) vs CPU parallel
  16.45/2.97 s; stage profile attn 0.72 s, ffn+head 0.15 s, MoE 0.15 s. So
  host attn (mHC/GDN/QSA CPU math) now dominates; next move dense
  projections to GPU, then batch/fuse GEMVs and expert MoE to reach llama
  141 ms/tok. Tests engine 43 + 7 ignored (GPU oracle 24.1 s).
'''
open(p, 'w', encoding='utf-8', newline='').write(s)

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
print('remaining docs updated')
