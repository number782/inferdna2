p = r'docs/M6_RESULTS.md'
s = open(p, encoding='utf-8').read()
old = 'Status: **round 91 done:'
assert old in s
new = ('Status: **round 92 done: all-device MoE/attention blocks, GPU MoE reduce + shared gate, combined expert '
       'gate/up GEMV, fused GDN attn+FFN submit; warm decode 41.7 ms/step (24 t/s), warm prompt 235 ms (47 ms/tok), '
       'cold prompt 384-464 ms, cold decode ~51 ms.** Attention blocks (`gdn_blk_dev`/`wo_out`) and MoE output '
       '(`moe_out_dev`) stay on device; combine reads them directly (no block D2H/U); FFN mixed stays in '
       '`mhc_mix_dev` for router + MoE gate/up; new `silu_mul_multi` (1 dispatch, 8 experts+shared) and '
       '`moe_reduce_mix` (weighted sum + shared-expert sigmoid gate, shared gate vectors on GPU) make MoE all-device; '
       'expert gate|up are contiguous/same type so one `[2*ff]` GEMV per expert (8 instead of 16 dispatches); '
       '`gdn_mix_pipe(..., ffn_mats)` fuses GDN attn -> combine -> FFN mHC -> router in one submit (30 fewer submits). '
       'Numbers: warm prompt 234.6-235.8 ms (46.9-47.2 ms/tok, 21.2-21.3 t/s), decode 41.7-42.0 ms/step '
       '(23.8-24.0 t/s), total ~0.575-0.580 s; cold `run` x3 prompt 384.1/388.1/464.1 ms (76.8/77.6/92.8 ms/tok), '
       'decode 51.3/61.9(outlier)/51.0 ms/step, prompt+gen 0.79/0.88/0.87 s; bench run0 prompt 383.6 ms (76.7 ms/tok), '
       'gen 51.5; serve 0.849 s cold / 0.576 s warm. vs llama GPU (`-ngl 99`/user `-ngl 42 -ot`: cold 3.19-3.25 s, '
       '433-444 prompt, 140.3 decode; warm 1.27 s, 64.4-65.8, 140.1-140.3): cold prompt 4.7-5.8x, warm prompt '
       '1.37-1.40x, decode 3.34-3.36x, cold total 3.6-4.1x, warm total 2.19-2.21x. vs llama CPU-only: cold prompt '
       '1.12-1.40x slower; cold decode 2.0-2.1x / total 1.25-1.43x faster; warm prompt 1.40-1.46x, decode 2.45-2.60x, '
       'total 1.90-1.97x faster. Ids 8/8; logits 17.591297/16.203796/16.121716/15.904131/15.318514; workspace green; '
       'GPU oracle 11.97 s; CPU oracle 45.38 s. round 91 done:')
s = s.replace(old, new, 1)
old2 = '### 2.74 Round 70: Muse-Glimmer-1.5-30B text decoder (CPU backend)'
assert old2 in s
log = '''- Round 92: all-device MoE/attention blocks + fused GDN attn/FFN.
  - Device blocks: gdn_blk_dev (ssm_out), wo_out (QSA wo), moe_out_dev; combine
    sets combine_gdn/wo/moe; removed comb_blk/upload_comb_blk/combine_block.
  - ffn mixed stays in mhc_mix_dev; router reads it (mhc_router_dev_set); MoE
    gate/up read it (moe_gate_set); no mixed D2H or x upload; mhc_ffn_pipe
    returns router logits only.
  - MoE all-device: expert gate|up same type and contiguous (gate_b == ag, all
    40 layers) -> one [2*ff] GEMV per expert (8 vs 16); new silu_mul_multi
    (grid [ff/64, 9, 1], shared at O 16/17); new moe_reduce_mix (weighted sum +
    shared sigmoid gate from shexp_gate_gpu -> moe_out_dev); 21 calls vs 29;
    no host reduce/D2H. MoE remained ~12.0 ms (compute-bound; combining gate/up
    saved only ~0.2 ms).
  - gdn_mix_pipe(..., ffn_mats): GDN attn -> combine -> FFN mHC -> router in
    one submit; 30 fewer submits/token. QSA unchanged (host attention between).
  - PLE ple_pipe(emb, comb_moe) fuses combine(moe); finish_head() combines from
    moe_out_dev.
  - Bug: router read before submit_wait in fused GDN path -> NaN logits/panic;
    fixed by reading after wait. Shader push blocks must be bare (no instance
    name); reduce push via push_u32s(&pc).
  - Traps: gate/up contiguity checked at runtime; wo_in 4096 f32.
  - Profile (traced ~47.1 ms): attn 29.5 = gdn_ffn 25.8 (30 layers incl FFN +
    router) + qsa_proj 2.95 + qsa_host 0.7; ffn_mix 2.1 (10 QSA wo+combine+FFN+
    router); moe 12.0; head 2.2; ple 1.0; comb 0.
  - Final: cold x3 prompt 384.1/388.1/464.1 ms (76.8/77.6/92.8 ms/tok), decode
    51.3/61.9*/51.0 ms/step, prompt+gen 0.79/0.88/0.87 s; bench run0 prompt
    383.6 ms, gen 51.5; warm prompt 234.6-235.8 ms (46.9-47.2 ms/tok, 21.2-21.3
    t/s), decode 41.7-42.0 ms/step (23.8-24.0 t/s), total ~0.575-0.580 s; serve
    0.849/0.576 s. Logits 17.591297/16.203796/16.121716/15.904131/15.318514;
    ids 8/8. Workspace green; GPU oracle 11.97 s; CPU oracle 45.38 s.

'''
s = s.replace(old2, log + old2, 1)
old3 = '## 3. Results (same measurement window; GW2 sharing the GPU)'
assert old3 in s
sec = '''### 2.96 Round 92: all-device MoE/attention blocks, GPU MoE reduce, fused GDN attn+FFN

**Changes.**
- **Blocks stay on device**: GDN `ssm_out` -> `gdn_blk_dev`; QSA `wo` ->
  `wo_out`; MoE -> `moe_out_dev`. `mhc_combine` reads those directly
  (`mhc_combine_gdn_set`/`_wo_set`/`_moe_set`); host-visible `comb_blk`,
  `upload_comb_blk`, `combine_block` removed. No attention-block or MoE-output
  D2H, no block uploads.
- **FFN mixed stays on device**: `mhc_ffn_pipe(l, wo, comb_gdn)` writes
  `mhc_mix_dev`; router reads it (`mhc_router_dev_set`); MoE gate/up read it
  (`moe_gate_set`). No mixed D2H, no x upload; returns router logits only.
- **MoE all-device**: expert `gate|up` are the same quant type and contiguous
  in the LRU slot (`gate_b == ag`, verified all 40 layers: IQ1_M/IQ2_XXS/
  IQ2_XS/IQ2_S/IQ3_S/IQ3_XXS), so one `[2*ff, hidden]` GEMV per expert writes
  `[gate|up]` into O slot k (8 dispatches vs 16). New `silu_mul_multi.comp`
  (grid `[ff/64, 9, 1]`): experts read O slot k (gate at k*12288, up at +ff),
  shared reads O 16/17, writes X slots. Downs unchanged. New
  `moe_reduce_mix.comp` (4 bindings, local 256, push 44): `out = sum ws[k]*D[k]
  + sigmoid(dot(x, gatevec))*D[8]` into `moe_out_dev`; shared gate vectors are
  packed in `shexp_gate_gpu` at open. 21 device calls/layer vs 29; no host
  reduce. MoE time stayed ~12.0 ms/token => compute/dequant-bound (combining
  gate/up saved only ~0.2 ms; trace: build ~0.0 ms, GPU wait ~0.3 ms/layer).
- **Fused GDN attn+FFN**: `gdn_mix_pipe(l, mhc_attn_mats, comb_moe, eps,
  ffn_mats)` continues after `ssm_out` with combine -> FFN mHC -> router and
  returns the router logits; GDN layers have no host work between attn and FFN
  (30 fewer submits/token). QSA layers keep `qsa_mix_pipe` -> host attention ->
  `mhc_ffn_pipe(wo)`.
- **PLE / head**: `ple_pipe(emb, comb_moe)` fuses the leading combine(moe);
  `finish_head()` takes no block and combines from `moe_out_dev`.
- Bugs: router logits read before `submit_wait` in the first fused GDN path ->
  NaN -> `--dump-logits` panic; fixed. New shaders: push-constant blocks must
  be bare (glslang rejected an instance name); reduce push through
  `push_u32s(&pc)`.

**Profile (warm, `INF_QWEN4_PROF=1`; traced 47.1 ms vs 41.7 ms untraced):**
attn 29.5 = gdn_ffn 25.8 (30 GDN layers; includes FFN mHC+router) + qsa_proj
2.95 + qsa_host 0.7 (10 QSA layers); ffn_mix 2.1 (QSA wo+combine+FFN+router);
moe 12.0; head 2.2; ple 1.0; comb 0.

**Numbers.**
| | prompt (5 tok) | decode (8 tok) | prompt+gen |
|---|---|---|---|
| cold `run` x3 | 384.1 / 388.1 / 464.1 ms (76.8 / 77.6 / 92.8 ms/tok) | 51.3 / 61.9* / 51.0 ms/step | 0.79 / 0.88 / 0.87 s |
| bench run0 | 383.6 ms (76.7 ms/tok) | 51.5 ms/tok | — |
| warm bench run1-4 | 234.6-235.8 ms = **46.9-47.2 ms/tok** (21.2-21.3 t/s) | **41.7-42.0 ms/step** (23.8-24.0 t/s) | **~0.575-0.580 s** |
| serve | req0 0.849 s cold; req1 0.576 s warm | | |
*one cold gen outlier (61.9 ms/step, 494.8 ms); typical cold decode 51 ms.

- Round-92 vs 91: warm prompt 260 -> 235 ms (-9.6%); warm decode 46.15 ->
  41.75 ms (-9.5%); warm total 0.629 -> 0.577 s (-8.3%); cold prompt 421-498
  -> 384-464 ms; cold decode 55.4 -> 51.2 ms; serve 0.917/0.648 ->
  0.849/0.576 s.
- **vs llama GPU** (`-ngl 99`/user `-ngl 42 -ot`: cold 3.19-3.25 s, prompt
  433-444 ms/tok, decode 140.3 ms/step; warm 1.27 s, prompt 64.4-65.8, decode
  140.1-140.3): cold prompt **4.7-5.8x**, warm prompt **1.37-1.40x**, decode
  **3.34-3.36x**, cold total **3.6-4.1x**, warm total **2.19-2.21x** faster.
- **vs best llama CPU-only** (prompt 66.3-68.5 ms/tok, decode 102.9-108.3,
  wall 1.10-1.13 s): cold prompt 1.12-1.40x slower; cold decode **2.0-2.1x**
  (outlier 1.66x) / cold total **1.25-1.43x** faster; warm prompt
  **1.40-1.46x**, warm decode **2.45-2.60x**, warm total **1.90-1.97x** faster.

**Correctness.** ids `[11751,13,561,6511,314,9338,369,11751]`; logits
`17.591297, 16.203796, 16.121716, 15.904131, 15.318514` (tiny +4e-6 drift from
combined gate/up reduction; ids/rank identical, 8/8 match llama CPU-only).
Workspace green (engine 43 + 7 ignored, gguf 7, model 1, serve 6, tokenizer 2);
GPU oracle 11.97 s; CPU oracle 45.38 s; serve correct; no leftovers.

**Remaining (goal active).** Kernel efficiency: dense+expert stream ~1.5 GB/token
in 41.7 ms (~36 GB/s); mHC Q8_0 (80 reads x 4.2 MB = 336 MB), GDN Q4_K/Q5_K/
IQ4_XS (~390 MB), QSA, MoE IQ (~320 MB) are dequant/compute-bound in generic
GEMV kernels (subgroup/int8 dot, grouped IQ MoE are the levers). Qwen4 MTP
(blk.40) / GPU prompt batching not implemented (need batched verifier over
stateful GDN/QSA to pay off); cold prompt 384-464 vs warm 235 ms (expert-cache
miss copies).

## 3. Results (same measurement window; GW2 sharing the GPU)'''
s = s.replace(old3, sec, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)

# README
p = r'README.md'
s = open(p, encoding='utf-8').read()
s = s.replace('rounds 70-91 Muse-Glimmer text decoder', 'rounds 70-92 Muse-Glimmer text decoder')
s = s.replace('(rounds 70-91, CPU backend)', '(rounds 70-92, CPU backend)')
s = s.replace('M6 sections 2.74-2.95', 'M6 sections 2.74-2.96')
a = s.index('**Qwen4-35B-A3B** runs end-to-end on the default GPU path')
b = s.index('M6 §2.95.', a) + len('M6 §2.95.')
new = '''**Qwen4-35B-A3B** runs end-to-end on the default GPU path, with Runner/
Session/CLI wired (`run`, `bench`, `serve`, `chat`; round 87; GDN/mHC GPU
pipelines round 88; GPU router + PLE + load pre-warm round 89; single-submit
MoE + fused attn mHC/GDN/QSA + lazy host dequant round 90; device residual +
GPU combine/norm cache + fused QSA wo + fused head round 91; all-device
MoE/attention blocks + GPU MoE reduce + fused GDN attn/FFN round 92). Token
parity is exact against llama's CPU backend (8/8 ids; Vulkan differs only at the
step-8 near-tie `524`; `--spec-type draft-mtp` is wrong on this model).
**GPU-vs-GPU vs llama b13413 `-ngl 99` / user-style `-ngl 42 -ot`** (cold wall
3.19-3.25 s, prompt 433-444 ms/tok, decode 140.3 ms/step; warm wall 1.27 s,
prompt 64.4-65.8 ms/tok, decode 140.1-140.3 ms/step): ours cold prompt
384-464 ms (77-93 ms/tok), decode **51.0-51.5 ms/step** (one 61.9 outlier),
prompt+gen **0.79-0.88 s**; warm prompt 234.6-235.8 ms (46.9-47.2 ms/tok,
21.2-21.3 t/s), decode **41.7-42.0 ms/step** (23.8-24.0 t/s), prompt+gen
**~0.575-0.580 s** — faster on every metric (cold prompt 4.7-5.8x, warm prompt
1.37-1.40x, decode 3.34-3.36x, cold total 3.6-4.1x, warm total 2.19-2.21x).
Against the best valid llama baseline (CPU-only `-ngl 0`: prompt 66.3-68.5,
decode 102.9-108.3 ms/tok, wall 1.10-1.13 s): cold prompt 1.12-1.40x slower
(expert-cache misses), cold decode **2.0-2.1x** and cold total **1.25-1.43x**
faster; warm prompt **1.40-1.46x**, warm decode **2.45-2.60x**, warm total
**1.90-1.97x** faster. Load ~9.1 s (lazy host dequant). `docs/QWEN4_ORACLE.md`,
`docs/QWEN3.8_FLASH_NEXT.md` / M6 §2.96.'''
s = s[:a] + new + s[b:]
anchor = '`tools/ref/round91_handoff.md`.'
i = s.index(anchor) + len(anchor)
bullet = '''
- **Qwen4 all-device blocks + GPU MoE reduce + fused GDN attn/FFN (round 92)**:
  `gdn_blk_dev`/`wo_out`/`moe_out_dev` + combine sets; ffn mixed stays in
  `mhc_mix_dev` for router + MoE; `silu_mul_multi` (9-way) and `moe_reduce_mix`
  (weighted sum + shared sigmoid gate, shared gates on GPU); expert `gate|up`
  contiguous -> one `[2*ff]` GEMV each (8 vs 16); `gdn_mix_pipe(..., ffn_mats)`
  fuses GDN attn+combine+FFN+router (30 fewer submits). Warm: prompt
  234.6-235.8 ms (46.9-47.2 ms/tok, 21.2-21.3 t/s), decode **41.7-42.0 ms/step**
  (23.8-24.0 t/s), total ~0.577 s; cold: prompt 384-464 ms (77-93 ms/tok),
  decode 51.0-51.5 ms/step (one 61.9 outlier), total 0.79-0.88 s; serve 0.849 s
  cold / 0.576 s warm. Vs llama GPU: 4.7-5.8x cold prompt, 1.37-1.40x warm
  prompt, 3.34-3.36x decode, 3.6-4.1x cold total, 2.19-2.21x warm total. Vs
  llama CPU-only: cold prompt 1.12-1.40x slower, cold decode 2.0-2.1x / total
  1.25-1.43x faster; warm 1.40-1.46x / 2.45-2.60x / 1.90-1.97x faster. Ids 8/8.
  M6 §2.96 / `tools/ref/round92_handoff.md`.'''
s = s[:i] + bullet + s[i:]
old = '§2.95, `tools/ref/round91_handoff.md`.'
assert old in s
s = s.replace(old, old + '''
Round 92 (Qwen4 all-device blocks + GPU MoE reduce + fused GDN attn/FFN): warm
prompt 234.6-235.8 ms (46.9-47.2 ms/tok, 21.2-21.3 t/s), decode 41.7-42.0
ms/step (23.8-24.0 t/s), total ~0.577 s; cold prompt 384-464 ms, decode
51.0-51.5 ms/step (one 61.9 outlier); serve 0.849/0.576 s; profile gdn_ffn 25.8
+ qsa 3.7 + ffn 2.1 + moe 12.0 + head 2.2 + ple 1.0 ms; vs llama GPU 4.7-5.8x /
1.37-1.40x / 3.34-3.36x; vs CPU-only cold prompt 1.12-1.40x slower, cold decode
2.0-2.1x / total 1.25-1.43x faster, warm 1.40-1.46x / 2.45-2.60x / 1.90-1.97x
faster; ids 8/8; M6 §2.96, `tools/ref/round92_handoff.md`.''', 1)
open(p, 'w', encoding='utf-8', newline='').write(s)

# STRETCH
p = r'docs/STRETCH_STATUS.md'
s = open(p, encoding='utf-8').read()
s = s.replace('# Stretch objective status (rounds 1-91)', '# Stretch objective status (rounds 1-92)', 1)
s = s.replace('M6_RESULTS 2.29-2.95', 'M6_RESULTS 2.29-2.96', 1)
a = s.index('| Qwen4-35B-A3B GSQ-RCO (IQ3_XXS, 2 shards) |')
b = s.index('\n', a)
new = '| Qwen4-35B-A3B GSQ-RCO (IQ3_XXS, 2 shards) | **Wired + faster than llama GPU on every metric (round 92)**: `Runner::Qwen4` + `Session`; run/bench/serve/chat; GDN/mHC/PLE/router on GPU; single-submit MoE + fused attn mHC/GDN/QSA; lazy host dequant; device residual + GPU combine/norm cache + fused QSA wo + fused head; all-device blocks + GPU MoE reduce + combined expert gate/up + fused GDN attn/FFN; cold prompt 384-464 ms (77-93 ms/tok), decode **51.0-51.5 ms/step** (one 61.9 outlier), total 0.79-0.88 s; warm prompt 234.6-235.8 ms (46.9-47.2 ms/tok, 21.2-21.3 t/s), decode **41.7-42.0 ms/step** (23.8-24.0 t/s), total ~0.577 s; serve 0.849/0.576 s; load ~9.1 s; ids **8/8 match llama CPU-only** | llama GPU same window: `-ngl 99 -t 16` and user `-ngl 42 -lm auto -ot "blk.11..40 exps=CPU"` = cold wall 3.19-3.25 s (prompt 433-444 ms/tok, decode 140.3 ms/step), warm wall 1.27 s (prompt 64.4-65.8, decode 140.1-140.3); llama CPU-only `-ngl 0`: prompt 66.3-68.5, decode 102.9-108.3, wall 1.10-1.13; `docs/QWEN4_ORACLE.md` | **GPU-vs-GPU faster on all: cold prompt 4.7-5.8x, warm prompt 1.37-1.40x, decode 3.34-3.36x, cold total 3.6-4.1x, warm total 2.19-2.21x. Vs best llama CPU-only: cold prompt 1.12-1.40x slower; cold decode 2.0-2.1x / total 1.25-1.43x faster; warm 1.40-1.46x / 2.45-2.60x / 1.90-1.97x faster. Remaining: kernel efficiency (dequant-bound), MTP/prefill batching, cold misses.** |'
s = s[:a] + new + s[b:]
open(p, 'w', encoding='utf-8', newline='').write(s)

# ARCHITECTURE
p = r'docs/ARCHITECTURE.md'
s = open(p, encoding='utf-8').read()
s += '''
- **ADR-29 — Qwen4 all-device blocks/MoE + fused GDN attn/FFN (round 92).**
  Attention blocks and MoE output are device buffers (`gdn_blk_dev`, `wo_out`,
  `moe_out_dev`); `mhc_combine` binds them directly (`_gdn/_wo/_moe` sets), so
  no block D2H or upload. FFN mixed stays in `mhc_mix_dev`; router and MoE
  gate/up GEMVs read it. MoE is all-device: expert `gate|up` are the same type
  and contiguous (`gate_b == ag`, verified all 40 layers), so one `[2*ff]` GEMV
  per expert; `silu_mul_multi.comp` does all nine SiLU*mul in one dispatch;
  `moe_reduce_mix.comp` computes the weighted sum + shared-expert sigmoid gate
  (`shexp_gate_gpu`) into `moe_out_dev`. `gdn_mix_pipe(..., ffn_mats)` fuses GDN
  attn -> combine -> FFN mHC -> router in one submit; PLE fuses its leading
  combine; `finish_head()` combines from `moe_out_dev`. Result: warm prompt
  234.6-235.8 ms (46.9-47.2 ms/tok, 21.2-21.3 t/s), decode 41.7-42.0 ms/step
  (23.8-24.0 t/s), total ~0.577 s; cold prompt 384-464 ms, decode 51.0-51.5
  ms/step (one 61.9 outlier); serve 0.849/0.576 s. Profile (traced 47.1 ms):
  gdn_ffn 25.8, qsa 3.7, ffn_mix 2.1, moe 12.0, head 2.2, ple 1.0. MoE is now
  compute/dequant-bound (~12 ms for ~320 MB IQ weights); the next big lever is
  kernel efficiency (subgroup/int8 dot, grouped IQ MoE), not launch overhead
  (build ~0.0 ms, wait ~0.3 ms/layer). vs llama GPU: 4.7-5.8x cold prompt /
  1.37-1.40x warm prompt / 3.34-3.36x decode; vs best CPU-only: cold prompt
  1.12-1.40x slower, cold decode 2.0-2.1x / total 1.25-1.43x, warm 1.40-1.46x /
  2.45-2.60x / 1.90-1.97x faster.
'''
open(p, 'w', encoding='utf-8', newline='').write(s)

# ENGINE_FLOW
p = r'docs/ENGINE_FLOW.md'
s = open(p, encoding='utf-8').read()
s = s.replace('## 4b. Example: muse-glimmer (rounds 70-91, CPU backend)', '## 4b. Example: muse-glimmer (rounds 70-92, CPU backend)', 1)
anchor = "   - The flow's fast/missing split records the reusable capability pattern and"
i = s.index(anchor)
add = '''- Round 92 Qwen4 all-device blocks/MoE + fused GDN attn/FFN: warm prompt 235 ms,
  warm decode 41.7 ms (24 t/s), total ~0.577 s; cold prompt 384-464 ms, decode
  ~51 ms/step; serve 0.849/0.576 s. Profile gdn_ffn 25.8 / qsa 3.7 / ffn 2.1 /
  moe 12.0 / head 2.2 / ple 1.0 ms. vs llama GPU 4.7-5.8x cold prompt, 1.37-1.40x
  warm prompt, 3.34-3.36x decode; vs CPU-only cold prompt 1.12-1.40x slower,
  cold decode 2.0-2.1x, warm 1.40-1.46x / 2.45-2.60x / 1.90-1.97x faster. M6
  2.96 / `round92_handoff.md`.
'''
s = s[:i] + add + s[i:]
open(p, 'w', encoding='utf-8', newline='').write(s)

for path, txt in [
    (r'docs/REQUIREMENTS.md', '''

**Round 92 (Qwen4 all-device blocks + GPU MoE reduce + combined gate/up + fused GDN attn/FFN; M6 2.96).** Device blocks (gdn_blk/wo_out/moe_out), combine sets, ffn mixed device, router/MoE read it; silu_mul_multi + moe_reduce_mix (shared gates on GPU); expert gate|up one [2*ff] GEMV; gdn_mix_pipe fuses GDN attn+combine+FFN+router (30 fewer submits); PLE combines; finish_head from moe_out. Warm prompt 234.6-235.8 ms (46.9-47.2 ms/tok), decode 41.7-42.0 ms/step (23.8-24.0 t/s), total ~0.577 s; cold prompt 384-464 ms (77-93 ms/tok), decode 51.0-51.5 ms/step (one 61.9 outlier), total 0.79-0.88 s; serve 0.849/0.576 s. Profile gdn_ffn 25.8 / qsa 3.7 / ffn 2.1 / moe 12.0 / head 2.2 / ple 1.0 ms. Tests green; GPU oracle 11.97 s; CPU oracle 45.38 s.
'''),
    (r'docs/IMPLEMENTATION_PLAN.md', '''

**Round 92 (Qwen4 all-device blocks + GPU MoE reduce + fused GDN attn/FFN; M6 2.96).** All-device blocks/MoE, GPU reduce+shared gate, combined gate/up, fused GDN attn+FFN. Warm prompt 235 ms / decode 41.7 ms (~0.577 s total); cold prompt 384-464 ms / decode ~51 ms; serve 0.849/0.576 s. Profile gdn_ffn 25.8 / qsa 3.7 / ffn 2.1 / moe 12.0 / head 2.2 / ple 1.0 ms. Remaining: kernel efficiency, MTP/prefill batching, cold misses.
'''),
    (r'docs/m6_validation.txt', '''

Round 92 (Qwen4 all-device blocks + GPU MoE reduce + combined gate/up + fused GDN attn/FFN)
- Device blocks: gdn_blk_dev/wo_out/moe_out_dev; combine_gdn/wo/moe sets;
  removed comb_blk/upload_comb_blk/combine_block. ffn mixed stays mhc_mix_dev;
  router + MoE gate/up read it (mhc_router_dev_set, moe_gate_set); no mixed
  D2H / x upload.
- MoE: expert gate|up same type + contiguous (gate_b==ag, all 40 layers) -> one
  [2*ff] GEMV per expert (8 vs 16); silu_mul_multi (grid [ff/64,9,1], experts
  O slot k gate/up, shared O 16/17); moe_reduce_mix (weighted sum + shared
  sigmoid gate from shexp_gate_gpu -> moe_out_dev); 21 calls vs 29, no host
  reduce/D2H. MoE ~12.0 ms (compute-bound; combining gate/up saved ~0.2 ms;
  trace build 0.0/wait 0.3 ms per layer).
- gdn_mix_pipe(..., ffn_mats): GDN attn -> combine -> FFN mHC -> router one
  submit (30 fewer submits). PLE ple_pipe(emb, comb_moe); finish_head() from
  moe_out_dev.
- Bug: router read before submit_wait in fused GDN -> NaN/panic; fixed (read
  after wait). Shader push blocks must be bare; reduce push via push_u32s.
- Profile (traced 47.1 ms vs 41.7 untraced): attn 29.5 = gdn_ffn 25.8 + qsa_proj
  2.95 + qsa_host 0.7; ffn_mix 2.1; moe 12.0; head 2.2; ple 1.0.
- Final: cold x3 prompt 384.1/388.1/464.1 ms (76.8/77.6/92.8 ms/tok), decode
  51.3/61.9*/51.0 ms/step, prompt+gen 0.79/0.88/0.87 s; bench run0 prompt
  383.6 ms, gen 51.5; warm prompt 234.6-235.8 ms (46.9-47.2 ms/tok, 21.2-21.3
  t/s), decode 41.7-42.0 ms/step (23.8-24.0 t/s), total ~0.575-0.580 s; serve
  0.849 s cold / 0.576 s warm. Logits 17.591297/16.203796/16.121716/15.904131/
  15.318514; ids 8/8.
- Tests: workspace green (engine 43+7 ignored, gguf 7, model 1, serve 6,
  tokenizer 2); GPU oracle 11.97 s; CPU oracle 45.38 s; serve correct; no
  leftovers. (* one cold gen outlier 61.9 ms/step.)
''')]:
    open(path, 'a', encoding='utf-8', newline='').write(txt)

p = r'docs/QWEN4_ORACLE.md'
s = open(p, encoding='utf-8').read()
s += '''
## Round 92: all-device blocks + GPU MoE reduce + combined gate/up + fused GDN attn/FFN
- Blocks on device (`gdn_blk_dev`, `wo_out`, `moe_out_dev`), combine sets read
  them; ffn mixed stays in `mhc_mix_dev` for router + MoE; `silu_mul_multi` +
  `moe_reduce_mix` (shared gate vectors on GPU); expert `gate|up` contiguous
  -> one `[2*ff]` GEMV per expert; `gdn_mix_pipe(..., ffn_mats)` fuses GDN
  attn+combine+FFN+router; PLE combines; `finish_head()` from `moe_out_dev`.
- Profile (traced 47.1 ms vs 41.7 untraced): attn 29.5 = gdn_ffn 25.8 + qsa_proj
  2.95 + qsa_host 0.7; ffn_mix 2.1 (QSA); moe 12.0; head 2.2; ple 1.0.
- Cold `run` x3: prompt 384.1 / 388.1 / 464.1 ms (76.8 / 77.6 / 92.8 ms/tok);
  decode 51.3 / 61.9* / 51.0 ms/step; prompt+gen 0.79 / 0.88 / 0.87 s. bench
  run0 prompt 383.6 ms (76.7 ms/tok), gen 51.5.
- Warm bench run1-4: prompt 234.6-235.8 ms (46.9-47.2 ms/tok, 21.2-21.3 t/s);
  decode 41.7-42.0 ms/step (23.8-24.0 t/s); total ~0.575-0.580 s.
- serve: req0 0.849 s cold, req1 0.576 s warm.
- Logits 17.591297 / 16.203796 / 16.121716 / 15.904131 / 15.318514 (tiny +4e-6
  drift from combined gate/up reduction order); ids
  `[11751,13,561,6511,314,9338,369,11751]` 8/8 match llama CPU-only.
- vs llama GPU (`-ngl 99` or user `-ngl 42 -ot`: cold 3.19-3.25 s, 433-444
  ms/tok prompt, 140.3 ms/step; warm 1.27 s, 64.4-65.8 ms/tok, 140.1-140.3):
  cold prompt 4.7-5.8x, warm prompt 1.37-1.40x, decode 3.34-3.36x, cold total
  3.6-4.1x, warm total 2.19-2.21x faster.
- vs llama CPU-only: cold prompt 1.12-1.40x slower; cold decode 2.0-2.1x
  (outlier 1.66x) / total 1.25-1.43x faster; warm prompt 1.40-1.46x / decode
  2.45-2.60x / total 1.90-1.97x faster.
'''
open(p, 'w', encoding='utf-8', newline='').write(s)

p = r'docs/QWEN4_BRINGUP_PLAN.md'
s = open(p, encoding='utf-8').read()
old = '**Round 91 progress (device residual + GPU combine/norm cache + fused wo/head):**'
i = s.index(old)
new = '''**Round 92 progress (all-device blocks/MoE + fused GDN attn/FFN):** blocks and
MoE output on device; combine sets read them; ffn mixed device for router/MoE;
`silu_mul_multi` + `moe_reduce_mix` (shared gates on GPU); expert gate|up one
`[2*ff]` GEMV; `gdn_mix_pipe(..., ffn_mats)` fuses GDN attn+combine+FFN+router
(30 fewer submits); PLE combines; `finish_head()` from `moe_out_dev`. Warm
prompt 234.6-235.8 ms (46.9-47.2 ms/tok, 21.2-21.3 t/s), decode 41.7-42.0
ms/step (23.8-24.0 t/s), total ~0.577 s; cold prompt 384-464 ms (77-93 ms/tok),
decode 51.0-51.5 ms/step (one 61.9 outlier), total 0.79-0.88 s; serve
0.849/0.576 s. Profile gdn_ffn 25.8 / qsa 3.7 / ffn 2.1 / moe 12.0 / head 2.2 /
ple 1.0 ms. Vs llama GPU: 4.7-5.8x cold prompt, 1.37-1.40x warm prompt,
3.34-3.36x decode, 3.6-4.1x cold total, 2.19-2.21x warm total. Vs CPU-only: cold
prompt 1.12-1.40x slower; cold decode 2.0-2.1x / total 1.25-1.43x faster; warm
1.40-1.46x / 2.45-2.60x / 1.90-1.97x faster. Next: kernel efficiency (Q8_0/Q4_K/
IQ GEMV dequant-bound), MTP/prefill batching, cold misses.
'''
s = s[:i] + new + s[i:]
open(p, 'w', encoding='utf-8', newline='').write(s)
print('r92 docs updated')
