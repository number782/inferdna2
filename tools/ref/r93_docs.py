p = r'docs/M6_RESULTS.md'
s = open(p, encoding='utf-8').read()
old = 'Status: **round 92 done:'
assert old in s
new = ('Status: **round 93 done: GEMV lane utilization for small in_dim (Q8_0 mHC up 4 rows/wave; IQ/IQ-extra MoE '
       'down 2 rows/wave); f16 mHC experiment reverted; warm decode 40.6-41.0 ms/step (24.4-24.6 t/s), warm prompt '
       '227.9-229.8 ms (45.6-46.0 ms/tok), cold prompt 380.5-457.3 ms, cold decode 50.5-55.0 ms/step.** The Q8_0 '
       'kernel only used 8/32 lanes for in_dim=256 (mHC up) and the IQ/extra-IQ kernels 16/32 for in_dim=512 (MoE '
       'down); new small-in_dim paths (4 rows/wave for Q8_0 nblocks<=8; 2 rows/wave for IQ nblocks<=2, half-wave '
       'shared-memory reductions, grid changes in `dispatch_gemv`/`dispatch_gemv_extra`) saved ~1 ms (gdn_ffn '
       '25.8->25.2, moe 12.0->11.8) — these kernels are conversion/compute-bound too, not just lane-bound. An f16 '
       'mHC experiment (`gemv_f16`, f16 copies of 80 mHC down/up matrices, +680 MB VRAM) regressed to 246 ms prompt / '
       '43.5 ms decode, load 10.5 s, and drifted logits (top-1 17.573 vs 17.591; 5th token changed) -> reverted '
       'completely. Final: cold `run` x3 prompt 457.3/398.7/380.5 ms (91.5/79.7/76.1 ms/tok), decode '
       '51.4/50.5/55.0 ms/step, prompt+gen 0.87/0.80/0.82 s; bench run0 prompt 391.5 ms (78.3 ms/tok), gen 50.1; '
       'warm bench prompt 227.9-229.8 ms (45.6-46.0 ms/tok, 21.8-21.9 t/s), decode 40.6-41.0 ms/step (24.4-24.6 '
       't/s), total ~0.558-0.566 s; serve 0.847 s cold / 0.561 s warm. Profile (traced ~46.1 ms): gdn_ffn 25.2, '
       'qsa_proj 2.83 + qsa_host 0.7, ffn 2.0, moe 11.8, head 2.24, ple 1.0. vs llama GPU: cold prompt 4.7-5.8x, '
       'warm prompt 1.40-1.43x, decode 3.42-3.45x, cold total 3.7-4.1x, warm total 2.24-2.28x. vs llama CPU-only: '
       'cold prompt 1.11-1.38x slower; cold decode 1.87-2.14x / total 1.27-1.41x faster; warm prompt 1.44-1.50x, '
       'decode 2.51-2.67x, total 1.95-2.03x faster. Ids 8/8; logits 17.591295/16.203794/16.121710/15.904131/'
       '15.318512; workspace green; GPU oracle 11.91 s; CPU oracle 46.32 s. round 92 done:')
s = s.replace(old, new, 1)
old2 = '### 2.74 Round 70: Muse-Glimmer-1.5-30B text decoder (CPU backend)'
assert old2 in s
log = '''- Round 93: GEMV small-in_dim lane utilization; f16 mHC reverted.
  - Q8_0 kernel: for nblocks<=8 (in_dim<=256; mHC up) one wave now does 4
    rows x 8 lanes, each lane one 32-value block, shared-memory reduction;
    grid out_dim.div_ceil(4). IQ + extra-IQ kernels: for nblocks<=2
    (in_dim<=512; MoE down) one wave does 2 rows x 16 lanes, half-wave shared
    reduction; grid out_dim.div_ceil(2). Helpers iq_block_dot/extra_block_dot.
  - Gain ~1 ms: warm prompt 235->228 ms, decode 41.7->40.8 ms; gdn_ffn
    25.8->25.2, moe 12.0->11.8. Kernels remain conversion/compute-bound.
  - f16 mHC experiment: gemv_f16 + f16 copies of 80 mHC down/up matrices
    (+680 MB VRAM, load 10.5 s) regressed to 246 ms/43.5 ms and drifted logits
    (top-1 17.573, 5th token changed) -> reverted (shader/kernel/dispatch/
    buffer/sets/type-check removed).
  - INF_QWEN4_EXP_TYPES now prints QSA types (BF16 idx/wk/wv, IQ4_XS/Q4_K wq,
    Q5_K/Q4_K wo) and GDN qkv/out types.
  - Final: cold x3 prompt 457.3/398.7/380.5 ms (91.5/79.7/76.1 ms/tok), decode
    51.4/50.5/55.0 ms/step, prompt+gen 0.87/0.80/0.82 s; bench run0 prompt
    391.5 ms, gen 50.1; warm prompt 227.9-229.8 ms (45.6-46.0 ms/tok, 21.8-21.9
    t/s), decode 40.6-41.0 ms/step (24.4-24.6 t/s), total ~0.558-0.566 s; serve
    0.847/0.561 s. Logits 17.591295/16.203794/16.121710/15.904131/15.318512;
    ids 8/8. Workspace green; GPU oracle 11.91 s; CPU oracle 46.32 s.

'''
s = s.replace(old2, log + old2, 1)
old3 = '## 3. Results (same measurement window; GW2 sharing the GPU)'
assert old3 in s
sec = '''### 2.97 Round 93: GEMV lane utilization for small in_dim; f16 mHC experiment reverted

**Changes.**
- `gemv_q8_0.comp`: for `nblocks <= 8` (`in_dim <= 256`, the mHC up projection)
  the old one-row-per-wave path left 24/32 lanes idle. It now runs 4 rows per
  wave (8 lanes per row, each lane owns one 32-value block, shared-memory
  reduction over the 8 lanes). `dispatch_gemv` uses grid
  `out_dim.div_ceil(4)` for `Q8_0 && in_dim <= 256`.
- `gemv_iq.comp` / `gemv_iq_extra.comp`: for `nblocks <= 2` (`in_dim <= 512`,
  MoE down) the old path left 16/32 lanes idle. Per-block bodies moved into
  `iq_block_dot` / `extra_block_dot` helpers; small path runs 2 rows per wave
  (16 lanes per row, half-wave shared-memory reduction). `dispatch_gemv` /
  `dispatch_gemv_extra` use grid `out_dim.div_ceil(2)` for `in_dim <= 512`.
- `INF_QWEN4_EXP_TYPES` now also prints QSA types (`idx_q/idx_k/wk/wv BF16`,
  `wq IQ4_XS/Q4_K`, `wo Q5_K/Q4_K`) and GDN qkv/out types.

**f16 mHC experiment (reverted).** Hypothesis: 80 mHC down/up reads
(336 MB/token Q8_0) dominate; f16 copies + a pair-load `gemv_f16` might run at
memory speed. Built f16 copies of all 80 layer mHC down/up matrices (+680 MB
VRAM; load 10.5 s) and a `gemv_f16` kernel. Result: **worse** — warm prompt
246 ms, decode 43.5 ms (vs 228/40.7), and logits drifted (top-1 17.573 vs
17.591; 5th token changed) from f16 rounding. Reverted completely (shader,
kernel, F16 dispatch, buffer/sets, type check).

**Profile (warm, `INF_QWEN4_PROF=1`; traced ~46.1 ms vs 40.8 ms untraced):**
gdn_ffn 25.2 (30 GDN layers incl. FFN+router), qsa_proj 2.83 + qsa_host 0.7
(10 QSA layers), ffn_mix 2.0 (QSA wo+combine+FFN+router), moe 11.8, head 2.24,
ple 1.0, comb 0. BF16 head GEMV runs near memory speed (~200 GB/s) while quant
GEMV kernels run ~30-40 GB/s => quant dequant/conversion is the limit.

**Numbers.**
| | prompt (5 tok) | decode (8 tok) | prompt+gen |
|---|---|---|---|
| cold `run` x3 | 457.3 / 398.7 / 380.5 ms (91.5 / 79.7 / 76.1 ms/tok) | 51.4 / 50.5 / 55.0 ms/step | 0.87 / 0.80 / 0.82 s |
| bench run0 | 391.5 ms (78.3 ms/tok) | 50.1 ms/tok | — |
| warm bench run1-4 | 227.9-229.8 ms = **45.6-46.0 ms/tok** (21.8-21.9 t/s) | **40.6-41.0 ms/step** (24.4-24.6 t/s) | **~0.558-0.566 s** |
| serve | req0 0.847 s cold; req1 0.561 s warm | | |

- Round-93 vs 92: warm prompt 235 -> 228 ms (-3.0%); warm decode 41.75 ->
  40.8 ms (-2.3%); warm total 0.577 -> 0.562 s; cold prompt 384-464 ->
  381-457 ms; serve 0.849/0.576 -> 0.847/0.561 s.
- **vs llama GPU** (`-ngl 99`/user `-ngl 42 -ot`: cold 3.19-3.25 s, prompt
  433-444 ms/tok, decode 140.3 ms/step; warm 1.27 s, prompt 64.4-65.8, decode
  140.1-140.3): cold prompt **4.7-5.8x**, warm prompt **1.40-1.43x**, decode
  **3.42-3.45x**, cold total **3.7-4.1x**, warm total **2.24-2.28x** faster.
- **vs best llama CPU-only** (prompt 66.3-68.5 ms/tok, decode 102.9-108.3,
  wall 1.10-1.13 s): cold prompt 1.11-1.38x slower; cold decode **1.87-2.14x**
  / cold total **1.27-1.41x** faster; warm prompt **1.44-1.50x**, warm decode
  **2.51-2.67x**, warm total **1.95-2.03x** faster.

**Correctness.** ids `[11751,13,561,6511,314,9338,369,11751]`; logits
`17.591295, 16.203794, 16.121710, 15.904131, 15.318512` (+/-2e-6 from reduction
order; 8/8 match llama CPU-only). Workspace green (engine 43 + 7 ignored, gguf
7, model 1, serve 6, tokenizer 2); GPU oracle 11.91 s; CPU oracle 46.32 s;
serve correct; no leftovers.

**Remaining (goal active).** MTP (blk.40)/GPU prompt batching not implemented
(draft head is feasible; needs batched verify over stateful GDN/QSA); kernel
throughput (quant GEMV ~30-40 GB/s vs BF16 ~200 GB/s; r4-style Q5_K/Q6_K/IQ
variants, int8-dot with quantized x would change numerics); cold prompt misses
(381-457 vs 228 ms warm); PLE 1.0 ms (F32 key/value ~83 MB/token).

## 3. Results (same measurement window; GW2 sharing the GPU)'''
s = s.replace(old3, sec, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)

p = r'README.md'
s = open(p, encoding='utf-8').read()
s = s.replace('rounds 70-92 Muse-Glimmer text decoder', 'rounds 70-93 Muse-Glimmer text decoder')
s = s.replace('(rounds 70-92, CPU backend)', '(rounds 70-93, CPU backend)')
s = s.replace('M6 sections 2.74-2.96', 'M6 sections 2.74-2.97')
a = s.index('**Qwen4-35B-A3B** runs end-to-end on the default GPU path')
b = s.index('M6 §2.96.', a) + len('M6 §2.96.')
new = '''**Qwen4-35B-A3B** runs end-to-end on the default GPU path, with Runner/
Session/CLI wired (`run`, `bench`, `serve`, `chat`; round 87; GDN/mHC GPU
pipelines round 88; GPU router + PLE + load pre-warm round 89; single-submit
MoE + fused attn mHC/GDN/QSA + lazy host dequant round 90; device residual +
GPU combine/norm cache + fused QSA wo + fused head round 91; all-device
MoE/attention blocks + GPU MoE reduce + fused GDN attn/FFN round 92; GEMV
small-in_dim lane utilization round 93). Token parity is exact against llama's
CPU backend (8/8 ids; Vulkan differs only at the step-8 near-tie `524`;
`--spec-type draft-mtp` is wrong on this model). **GPU-vs-GPU vs llama b13413
`-ngl 99` / user-style `-ngl 42 -ot`** (cold wall 3.19-3.25 s, prompt 433-444
ms/tok, decode 140.3 ms/step; warm wall 1.27 s, prompt 64.4-65.8 ms/tok, decode
140.1-140.3 ms/step): ours cold prompt 380-457 ms (76-92 ms/tok), decode
**50.5-55.0 ms/step**, prompt+gen **0.80-0.87 s**; warm prompt 227.9-229.8 ms
(45.6-46.0 ms/tok, 21.8-21.9 t/s), decode **40.6-41.0 ms/step** (24.4-24.6
t/s), prompt+gen **~0.558-0.566 s** — faster on every metric (cold prompt
4.7-5.8x, warm prompt 1.40-1.43x, decode 3.42-3.45x, cold total 3.7-4.1x, warm
total 2.24-2.28x). Against the best valid llama baseline (CPU-only `-ngl 0`:
prompt 66.3-68.5, decode 102.9-108.3 ms/tok, wall 1.10-1.13 s): cold prompt
1.11-1.38x slower (expert-cache misses), cold decode **1.87-2.14x** and cold
total **1.27-1.41x** faster; warm prompt **1.44-1.50x**, warm decode
**2.51-2.67x**, warm total **1.95-2.03x** faster. Load ~9.2 s (lazy host
dequant). `docs/QWEN4_ORACLE.md`, `docs/QWEN3.8_FLASH_NEXT.md` / M6 §2.97.'''
s = s[:a] + new + s[b:]
anchor = '`tools/ref/round92_handoff.md`.'
i = s.index(anchor) + len(anchor)
bullet = '''
- **Qwen4 GEMV small-in_dim lane utilization (round 93)**: Q8_0 mHC up
  (in_dim=256) 4 rows/wave instead of 8/32 lanes; IQ/IQ-extra MoE down
  (in_dim=512) 2 rows/wave instead of 16/32 lanes. Warm prompt 227.9-229.8 ms
  (45.6-46.0 ms/tok, 21.8-21.9 t/s), decode **40.6-41.0 ms/step** (24.4-24.6
  t/s), total ~0.558-0.566 s; cold prompt 380-457 ms, decode 50.5-55.0 ms/step,
  total 0.80-0.87 s; serve 0.847/0.561 s. f16 mHC experiment regressed
  (246 ms/43.5 ms, logits drifted) and was reverted. Vs llama GPU: 4.7-5.8x
  cold prompt, 1.40-1.43x warm prompt, 3.42-3.45x decode. Vs llama CPU-only:
  cold prompt 1.11-1.38x slower; cold decode 1.87-2.14x / total 1.27-1.41x
  faster; warm 1.44-1.50x / 2.51-2.67x / 1.95-2.03x faster. Ids 8/8. M6 §2.97 /
  `tools/ref/round93_handoff.md`.'''
s = s[:i] + bullet + s[i:]
old = '§2.96, `tools/ref/round92_handoff.md`.'
assert old in s
s = s.replace(old, old + '''
Round 93 (Qwen4 GEMV small-in_dim lane utilization; f16 mHC reverted): warm
prompt 227.9-229.8 ms (45.6-46.0 ms/tok, 21.8-21.9 t/s), decode 40.6-41.0
ms/step (24.4-24.6 t/s), total ~0.558-0.566 s; cold prompt 380-457 ms, decode
50.5-55.0 ms/step, total 0.80-0.87 s; serve 0.847/0.561 s; profile gdn_ffn
25.2 / qsa 3.5 / ffn 2.0 / moe 11.8 / head 2.24 / ple 1.0 ms; vs llama GPU
4.7-5.8x / 1.40-1.43x / 3.42-3.45x; vs CPU-only cold prompt 1.11-1.38x slower,
cold decode 1.87-2.14x / total 1.27-1.41x faster, warm 1.44-1.50x / 2.51-2.67x
/ 1.95-2.03x faster; ids 8/8; M6 §2.97, `tools/ref/round93_handoff.md`.''', 1)
open(p, 'w', encoding='utf-8', newline='').write(s)

p = r'docs/STRETCH_STATUS.md'
s = open(p, encoding='utf-8').read()
s = s.replace('# Stretch objective status (rounds 1-92)', '# Stretch objective status (rounds 1-93)', 1)
s = s.replace('M6_RESULTS 2.29-2.96', 'M6_RESULTS 2.29-2.97', 1)
a = s.index('| Qwen4-35B-A3B GSQ-RCO (IQ3_XXS, 2 shards) |')
b = s.index('\n', a)
new = '| Qwen4-35B-A3B GSQ-RCO (IQ3_XXS, 2 shards) | **Wired + faster than llama GPU on every metric (round 93)**: `Runner::Qwen4` + `Session`; run/bench/serve/chat; GDN/mHC/PLE/router on GPU; single-submit MoE + fused attn mHC/GDN/QSA; lazy host dequant; device residual + GPU combine/norm cache + fused QSA wo + fused head; all-device blocks + GPU MoE reduce + fused GDN attn/FFN; GEMV small-in_dim lane utilization; cold prompt 380-457 ms (76-92 ms/tok), decode **50.5-55.0 ms/step**, total 0.80-0.87 s; warm prompt 227.9-229.8 ms (45.6-46.0 ms/tok, 21.8-21.9 t/s), decode **40.6-41.0 ms/step** (24.4-24.6 t/s), total ~0.558-0.566 s; serve 0.847/0.561 s; load ~9.2 s; ids **8/8 match llama CPU-only** | llama GPU same window: `-ngl 99 -t 16` and user `-ngl 42 -lm auto -ot "blk.11..40 exps=CPU"` = cold wall 3.19-3.25 s (prompt 433-444 ms/tok, decode 140.3 ms/step), warm wall 1.27 s (prompt 64.4-65.8, decode 140.1-140.3); llama CPU-only `-ngl 0`: prompt 66.3-68.5, decode 102.9-108.3, wall 1.10-1.13; `docs/QWEN4_ORACLE.md` | **GPU-vs-GPU faster on all: cold prompt 4.7-5.8x, warm prompt 1.40-1.43x, decode 3.42-3.45x, cold total 3.7-4.1x, warm total 2.24-2.28x. Vs best llama CPU-only: cold prompt 1.11-1.38x slower; cold decode 1.87-2.14x / total 1.27-1.41x faster; warm 1.44-1.50x / 2.51-2.67x / 1.95-2.03x faster. Remaining: MTP/prefill batching, deeper quant-kernel work, cold misses.** |'
s = s[:a] + new + s[b:]
open(p, 'w', encoding='utf-8', newline='').write(s)

p = r'docs/ARCHITECTURE.md'
s = open(p, encoding='utf-8').read()
s += '''
- **ADR-30 — GEMV small-in_dim lane utilization (round 93).** Two generic GEMV
  kernels left most lanes idle on Qwen4's small-in_dim projections: Q8_0
  (one wave per row, lane = 32-value block) used only 8/32 lanes for the mHC
  up projection (in_dim=256), and the IQ / extra-IQ kernels (lane = 8-value
  group within a 256-block) used only 16/32 lanes for MoE down (in_dim=512).
  New small paths: Q8_0 `nblocks<=8` -> 4 rows/wave x 8 lanes (one block per
  lane, shared-memory reduction), grid `out_dim.div_ceil(4)`; IQ `nblocks<=2`
  -> 2 rows/wave x 16 lanes (half-wave shared reduction), grid
  `out_dim.div_ceil(2)`; per-block bodies factored into helpers. Gain ~1 ms
  (warm 41.7 -> 40.8 ms, prompt 235 -> 228 ms): these kernels are also
  conversion/compute-bound, and BF16 head GEMV (~200 GB/s) vs quant GEMV
  (~30-40 GB/s) shows dequant is the remaining limit. An f16 mHC experiment
  (f16 copies of 80 mHC down/up matrices + `gemv_f16`, +680 MB VRAM) regressed
  to 246 ms prompt / 43.5 ms decode and drifted logits; reverted. Result:
  warm prompt 227.9-229.8 ms (45.6-46.0 ms/tok), decode 40.6-41.0 ms/step
  (24.4-24.6 t/s), total ~0.558-0.566 s; cold prompt 380-457 ms, decode
  50.5-55.0 ms/step; serve 0.847/0.561 s. vs llama GPU: 4.7-5.8x cold prompt,
  1.40-1.43x warm prompt, 3.42-3.45x decode; vs best CPU-only: cold prompt
  1.11-1.38x slower, cold decode 1.87-2.14x / total 1.27-1.41x, warm
  1.44-1.50x / 2.51-2.67x / 1.95-2.03x faster.
'''
open(p, 'w', encoding='utf-8', newline='').write(s)

p = r'docs/ENGINE_FLOW.md'
s = open(p, encoding='utf-8').read()
s = s.replace('## 4b. Example: muse-glimmer (rounds 70-92, CPU backend)', '## 4b. Example: muse-glimmer (rounds 70-93, CPU backend)', 1)
anchor = "   - The flow's fast/missing split records the reusable capability pattern and"
i = s.index(anchor)
add = '''- Round 93 Qwen4 GEMV small-in_dim lane utilization (mHC up 4 rows/wave, MoE
  down 2 rows/wave); f16 mHC experiment reverted: warm prompt 228 ms, warm
  decode 40.8 ms (24.5 t/s), total ~0.562 s; cold prompt 380-457 ms, decode
  50.5-55.0 ms/step; serve 0.847/0.561 s. Profile gdn_ffn 25.2 / qsa 3.5 /
  ffn 2.0 / moe 11.8 / head 2.24 / ple 1.0 ms. vs llama GPU 4.7-5.8x cold
  prompt, 1.40-1.43x warm prompt, 3.42-3.45x decode; vs CPU-only cold prompt
  1.11-1.38x slower, cold decode 1.87-2.14x, warm 1.44-1.50x / 2.51-2.67x /
  1.95-2.03x faster. M6 2.97 / `round93_handoff.md`.
'''
s = s[:i] + add + s[i:]
open(p, 'w', encoding='utf-8', newline='').write(s)

for path, txt in [
    (r'docs/REQUIREMENTS.md', '''

**Round 93 (Qwen4 GEMV small-in_dim lane utilization; f16 mHC reverted; M6 2.97).** Q8_0 nblocks<=8 -> 4 rows/wave (mHC up in 256); IQ/extra-IQ nblocks<=2 -> 2 rows/wave (MoE down in 512); grids in dispatch_gemv/dispatch_gemv_extra; block-dot helpers. Gain ~1 ms: warm prompt 227.9-229.8 ms (45.6-46.0 ms/tok), decode 40.6-41.0 ms/step (24.4-24.6 t/s), total ~0.558-0.566 s; cold prompt 457.3/398.7/380.5 ms, decode 51.4/50.5/55.0 ms/step, total 0.87/0.80/0.82 s; serve 0.847/0.561 s. Profile gdn_ffn 25.2 / qsa 3.5 / ffn 2.0 / moe 11.8 / head 2.24 / ple 1.0 ms. f16 mHC experiment regressed (246 ms/43.5 ms, logits drifted) -> reverted. Tests green; GPU oracle 11.91 s; CPU oracle 46.32 s.
'''),
    (r'docs/IMPLEMENTATION_PLAN.md', '''

**Round 93 (Qwen4 GEMV small-in_dim lane utilization; f16 mHC reverted; M6 2.97).** Warm prompt 228 ms / decode 40.8 ms (~0.562 s total); cold prompt 380-457 ms / decode 50.5-55.0 ms; serve 0.847/0.561 s. Profile gdn_ffn 25.2 / qsa 3.5 / ffn 2.0 / moe 11.8 / head 2.24 / ple 1.0 ms. Quant GEMV remains dequant-limited; f16 mHC upcast rejected. Remaining: MTP/prefill, kernel work, cold misses.
'''),
    (r'docs/m6_validation.txt', '''

Round 93 (Qwen4 GEMV small-in_dim lane utilization; f16 mHC reverted)
- gemv_q8_0: nblocks<=8 (in_dim<=256, mHC up) 4 rows/wave x 8 lanes, one block
  per lane, shared reduction; grid out_dim.div_ceil(4). gemv_iq/extra: nblocks
  <=2 (in_dim<=512, MoE down) 2 rows/wave x 16 lanes, half-wave shared
  reduction; grid out_dim.div_ceil(2). Helpers iq_block_dot/extra_block_dot.
- Gain ~1 ms: warm prompt 235->228 ms, decode 41.7->40.8 ms; gdn_ffn 25.8->
  25.2, moe 12.0->11.8 (still conversion/compute-bound; BF16 head ~200 GB/s vs
  quant ~30-40 GB/s).
- f16 mHC experiment: f16 copies of 80 mHC down/up (+680 MB) + gemv_f16 ->
  warm 246 ms/43.5 ms, load 10.5 s, logits drifted (17.573/5th token changed)
  -> reverted completely.
- Final: cold x3 prompt 457.3/398.7/380.5 ms (91.5/79.7/76.1 ms/tok), decode
  51.4/50.5/55.0 ms/step, prompt+gen 0.87/0.80/0.82 s; bench run0 prompt
  391.5 ms, gen 50.1; warm prompt 227.9-229.8 ms (45.6-46.0 ms/tok, 21.8-21.9
  t/s), decode 40.6-41.0 ms/step (24.4-24.6 t/s), total ~0.558-0.566 s; serve
  0.847/0.561 s. Logits 17.591295/16.203794/16.121710/15.904131/15.318512;
  ids 8/8.
- Tests: workspace green (engine 43+7 ignored, gguf 7, model 1, serve 6,
  tokenizer 2); GPU oracle 11.91 s; CPU oracle 46.32 s; serve correct; no
  leftovers.
''')]:
    open(path, 'a', encoding='utf-8', newline='').write(txt)

p = r'docs/QWEN4_ORACLE.md'
s = open(p, encoding='utf-8').read()
s += '''
## Round 93: GEMV small-in_dim lane utilization; f16 mHC reverted
- Q8_0 `nblocks<=8` (mHC up, in 256): 4 rows/wave x 8 lanes, shared reduction;
  grid out_dim.div_ceil(4). IQ / extra-IQ `nblocks<=2` (MoE down, in 512): 2
  rows/wave x 16 lanes, half-wave shared reduction; grid out_dim.div_ceil(2).
  Gain ~1 ms (warm 41.7 -> 40.8 ms; gdn_ffn 25.8 -> 25.2; moe 12.0 -> 11.8).
  Kernels remain dequant-limited: BF16 head GEMV ~200 GB/s vs quant ~30-40.
- f16 mHC experiment (f16 copies of 80 mHC down/up, +680 MB VRAM, gemv_f16):
  warm 246 ms/43.5 ms, load 10.5 s, logits drifted (top-1 17.573, 5th token
  changed) -> reverted completely.
- Profile (traced ~46.1 ms vs 40.8 untraced): gdn_ffn 25.2, qsa_proj 2.83 +
  qsa_host 0.7, ffn_mix 2.0, moe 11.8, head 2.24, ple 1.0.
- Cold `run` x3: prompt 457.3 / 398.7 / 380.5 ms (91.5 / 79.7 / 76.1 ms/tok);
  decode 51.4 / 50.5 / 55.0 ms/step; prompt+gen 0.87 / 0.80 / 0.82 s. bench
  run0 prompt 391.5 ms (78.3 ms/tok), gen 50.1.
- Warm bench run1-4: prompt 227.9-229.8 ms (45.6-46.0 ms/tok, 21.8-21.9 t/s);
  decode 40.6-41.0 ms/step (24.4-24.6 t/s); total ~0.558-0.566 s.
- serve: req0 0.847 s cold, req1 0.561 s warm.
- Logits 17.591295 / 16.203794 / 16.121710 / 15.904131 / 15.318512; ids
  `[11751,13,561,6511,314,9338,369,11751]` 8/8 match llama CPU-only.
- vs llama GPU: cold prompt 4.7-5.8x, warm prompt 1.40-1.43x, decode 3.42-3.45x,
  cold total 3.7-4.1x, warm total 2.24-2.28x faster.
- vs llama CPU-only: cold prompt 1.11-1.38x slower; cold decode 1.87-2.14x /
  total 1.27-1.41x faster; warm prompt 1.44-1.50x / decode 2.51-2.67x / total
  1.95-2.03x faster.
'''
open(p, 'w', encoding='utf-8', newline='').write(s)

p = r'docs/QWEN4_BRINGUP_PLAN.md'
s = open(p, encoding='utf-8').read()
old = '**Round 92 progress (all-device blocks/MoE + fused GDN attn/FFN):**'
i = s.index(old)
new = '''**Round 93 progress (GEMV small-in_dim lane utilization):** Q8_0 mHC up
(in_dim=256) 4 rows/wave (was 8/32 lanes); IQ/IQ-extra MoE down (in_dim=512)
2 rows/wave (was 16/32 lanes). Gain ~1 ms: warm prompt 227.9-229.8 ms
(45.6-46.0 ms/tok, 21.8-21.9 t/s), decode 40.6-41.0 ms/step (24.4-24.6 t/s),
total ~0.558-0.566 s; cold prompt 380-457 ms (76-92 ms/tok), decode 50.5-55.0
ms/step, total 0.80-0.87 s; serve 0.847/0.561 s. Profile gdn_ffn 25.2 / qsa
3.5 / ffn 2.0 / moe 11.8 / head 2.24 / ple 1.0 ms. f16 mHC experiment
regressed (246 ms/43.5 ms, logits drifted) -> reverted. Quant GEMV remains
dequant-limited (BF16 head ~200 GB/s vs quant ~30-40 GB/s). Vs llama GPU:
4.7-5.8x cold prompt, 1.40-1.43x warm prompt, 3.42-3.45x decode, 3.7-4.1x cold
total, 2.24-2.28x warm total. Vs CPU-only: cold prompt 1.11-1.38x slower; cold
decode 1.87-2.14x / total 1.27-1.41x faster; warm 1.44-1.50x / 2.51-2.67x /
1.95-2.03x faster. Remaining: MTP/prefill batching, deeper quant-kernel work,
cold misses.
'''
s = s[:i] + new + s[i:]
open(p, 'w', encoding='utf-8', newline='').write(s)
print('r93 docs updated')
