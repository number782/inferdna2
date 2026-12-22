p = r'docs/M6_RESULTS.md'
s = open(p, encoding='utf-8').read()
old = 'Status: **round 90 done:'
assert old in s
new = ('Status: **round 91 done: device-resident residual + GPU mHC combine/norm cache, fused QSA `wo`, fused head '
       '(combine+head mHC+lm_head); warm decode 46.1 ms/step (21.7 t/s), warm prompt 260 ms (52.0 ms/tok), cold '
       'decode 55.3-55.6 ms/step.** `mhc_res` is now device-local (+`res_host` staging); all HC norms and the head '
       'norm live in one GPU buffer; `mhc_combine` runs on GPU and is fused into the next attn/ffn submit (standalone '
       'only at the PLE boundary); QSA `wo` GEMV runs inside the combine+ffn submit (attn output 4096 = 2*hidden in '
       '`wo_in`, writes device `wo_out`); `finish_head` runs combine + cached-norm head mHC (down -> `mhc_lo` -> up -> '
       '`mhc_mixed`) + lm_head in one submit. `INF_QWEN4_PROF=1` prints one per-token stage line (attn ~26.7, moe '
       '~12.8, ffn_mix ~9.0, head ~2.25, ple ~1.1 ms with prof; step 52.1 ms traced vs 46.1 ms untraced). Note: first '
       'attempt kept `mhc_res` host-visible -> GPU PCIe reads/writes regressed warm to 313 ms prompt / 57.7 ms step; '
       'making it device-local fixed it. Also noted bench run0 cold-gen variance (56.7-67.4 ms/tok; cold prompt '
       '409.7-498.2 ms). Final: cold `run` x2 prompt 498.2/421.2 ms (99.6/84.2 ms/tok), decode 55.3/55.6 ms/step; warm '
       'bench prompt 259.9-260.3 ms (52.0-52.1 ms/tok, 19.2 t/s), decode 46.1-46.2 ms/step (21.7 t/s), total ~0.629 '
       's; bench run0 prompt 409.7 ms; serve req0 0.917 s cold, req1 0.648 s warm. Ids 8/8 match llama CPU-only; '
       'logits `17.591293, 16.203793, 16.121712, 15.904131, 15.318510`; workspace green (43+7 ignored, gguf 7, model '
       '1, serve 6, tokenizer 2); GPU oracle 12.09 s, CPU oracle 45.48 s. round 90 done:')
s = s.replace(old, new, 1)
old2 = '### 2.74 Round 70: Muse-Glimmer-1.5-30B text decoder (CPU backend)'
assert old2 in s
log = '''- Round 91: device residual + GPU combine/norms; fused QSA wo + head.
  - `mhc_res` device-local (+`res_host` staging, `write_residual`/
    `read_residual` with buffer copy + TRANSFER->COMPUTE barrier); PLE
    `set_norm_q`/`set_conv` bind `mhc_res` directly; `ple_pipe(&emb)` no
    longer touches host residual. First attempt left `mhc_res` host-visible:
    warm prompt 313 ms / decode 57.7 ms (PCIe reads/writes); device-local
    fixed it (269/47.9 before wo/head fusion).
  - HC norms + `output_hc_norm` packed in `hc_norm_gpu` at open; per-(layer,
    mix) `mhc_norm_sets` + `mhc_head_norm_set`; `mhc_stage` no longer uploads
    residual/norm.
  - `mhc_combine` kernel (`comb_blk` host-visible) fused: `gdn_mix_pipe`/
    `qsa_mix_pipe(comb_block)` combine previous MoE block then attn mHC;
    `mhc_ffn_pipe(l, comb_block, wo)` combines attn block (or runs QSA wo ->
    `wo_out` -> `mhc_combine_wo_set`) then ffn mHC + router. Standalone
    `combine_block` only at the PLE boundary.
  - QSA `wo` fusion: `wo_in` 4096 f32 (n_head*hd = 2*hidden; fixed first
    attempt which sized it hidden -> error), device `wo_out`; QSA GPU arm
    returns attention (pre-wo); ffn submit does wo -> combine -> mHC -> router.
  - `finish_head(last_block)`: combine -> cached-norm head mHC (head down/
    `mhc_lo`/up/`mhc_mixed`) -> lm_head GEMV, one submit; removed
    `mhc_head_mix_gpu`; host `res` no longer read (head gets logits directly).
  - `INF_QWEN4_PROF=1`: one line per token (ple/attn/ffn_mix/moe/comb/head);
    warm traced step 52.1 ms: attn 26.7, moe 12.8, ffn_mix 9.0, head 2.25,
    ple 1.1, comb 0.
  - Final: cold x2 prompt 498.2/421.2 ms (99.6/84.2 ms/tok), decode 55.3/55.6
    ms/step; bench run0 prompt 409.7 ms; warm prompt 259.9-260.3 ms (52.0-52.1
    ms/tok, 19.2 t/s), decode 46.1-46.2 ms/step (21.7 t/s), total ~0.629 s;
    serve 0.917 s cold / 0.648 s warm. Logits 17.591293/16.203793/16.121712/
    15.904131/15.318510; ids 8/8. Tests: workspace green; GPU oracle 12.09 s;
    CPU oracle 45.48 s.

'''
s = s.replace(old2, log + old2, 1)
old3 = '## 3. Results (same measurement window; GW2 sharing the GPU)'
assert old3 in s
sec = '''### 2.95 Round 91: device-resident residual + GPU combine/norm cache, fused QSA `wo`, fused head

**Changes.**
- **Residual on device**: `mhc_res` is device-local (`res_host` staging for
  per-token initial upload / final read); PLE's gated-norm and conv-add bind
  `mhc_res` directly; `ple_pipe(&emb)` no longer copies residual to/from host.
  An intermediate attempt leaving `mhc_res` host-visible was ~10-20% slower
  (GPU reads/writes over PCIe) and was replaced before keeping the round.
- **HC norms + head norm on GPU**: all `hc_attn_norm`/`hc_ffn_norm`/
  `output_hc_norm` values packed in one `hc_norm_gpu` buffer at open, with one
  `mhc_norm` descriptor set per (layer, attn/ffn) and one for the head;
  `mhc_stage` no longer uploads residual or norm gamma per read.
- **GPU `mhc_combine` + fusion**: `mhc_combine` kernel (`comb_blk` host-visible
  8 KiB, `mhc_inj`) is fused as the leading step of the next submit:
  - `gdn_mix_pipe(l, mhc_mats, comb_block, eps)`: optional combine(previous
    MoE block) -> attn mHC -> GDN -> `gdn_out`.
  - `qsa_mix_pipe(l, qsa_mats, mhc_mats, comb_block)`: optional combine ->
    attn mHC -> 5 projections.
  - `mhc_ffn_pipe(l, comb_block, wo)`: either combine(attn block) or QSA
    `wo` GEMV (host attn 4096 f32 -> `wo_in` -> device `wo_out`) -> combine ->
    ffn mHC -> router; returns `(mixed, router_logits)`.
  Standalone `combine_block` runs only at the PLE boundary (layer 1) and is
  no longer needed at head time.
- **Fused head** (`finish_head(last_moe_block)`): one submit = combine(last
  MoE) -> head mHC with cached norm (head down GEMV -> `mhc_lo` -> head up
  GEMV -> `mhc_mixed`) -> lm_head GEMV into `o_buf`; host reads logits.
  Removed `mhc_head_mix_gpu` (host-side head mixer); `INF_QWEN4_PROF=1` prints
  one per-token stage line.

**Profile (warm, traced; step 52.1 ms traced vs 46.1 ms untraced):**
attn 26.7 ms (51%), moe 12.8 (25%), ffn_mix 9.0 (17%), head 2.25 (4%), ple 1.09
(2%), comb 0.00. Remaining: host QSA attention/indexer math inside attn; MoE
gate/up+down dispatch; QSA mHC still two submits per QSA layer (proj + wo/ffn).

**Numbers (same window; no GW2).**
- Cold `run` x2: prompt 498.2 / 421.2 ms = 99.6 / 84.2 ms/tok; decode
  **55.3 / 55.6 ms/step** (18.0-18.1 t/s); prompt+gen 0.94 / 0.87 s.
- `bench` run0: prompt 409.7 ms (81.9 ms/tok); cold-gen 67.4 ms/tok (outlier;
  earlier 56-58).
- `bench` run1-3: prompt 259.9-260.3 ms = **52.0-52.1 ms/tok** (19.2 t/s);
  decode **46.1-46.2 ms/step** (21.7 t/s); prompt+gen **~0.629 s**.
- serve `/v1/completions`: req0 0.917 s cold; req1 0.648 s warm.
- Round-91 gain vs round 90: warm prompt 271 -> 260 ms, warm decode 48.0 ->
  46.15 ms, cold decode 57.3-57.8 -> 55.3-55.6 ms; serve 0.936/0.675 ->
  0.917/0.648 s.
- vs llama GPU (`-ngl 99`/user `-ngl 42 -ot`: cold 3.19-3.25 s, 433-444 ms/tok
  prompt, 140.3 ms/step decode; warm 1.27 s, 64.4-65.8 ms/tok, 140.1-140.3):
  cold prompt 4.3-5.4x, warm prompt 1.24-1.27x, decode 2.5-3.0x, cold total
  3.4-3.7x, warm total ~2.0x faster.
- vs best llama CPU-only (prompt 66.3-68.5 ms/tok, decode 102.9-108.3
  ms/step, wall 1.10-1.13 s): cold prompt 1.22-1.50x slower; cold decode
  1.85-1.96x / cold total 1.15-1.30x faster; warm prompt 1.27-1.32x, warm
  decode 2.23-2.35x, warm total 1.75-1.80x faster.

**Correctness.** Ids `[11751,13,561,6511,314,9338,369,11751]`; logits
`17.591293, 16.203793, 16.121712, 15.904131, 15.318510` (8/8 match llama
CPU-only). Workspace green (engine 43 + 7 ignored, gguf 7, model 1, serve 6,
tokenizer 2); GPU oracle 12.09 s; CPU oracle 45.48 s; serve outputs correct;
no leftover processes.

**Still open (goal active).** Host QSA attention/indexer math + top-k; GPU
prompt batching and Qwen4 MTP (blk.40) speculative decode; cold-prompt expert
misses (420 vs ~495-512 ms bimodal); PLE fused into layer-1 submit; MoE
weighted-sum/shared-gate GPU reduction.

## 3. Results (same measurement window; GW2 sharing the GPU)'''
s = s.replace(old3, sec, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)

# README
p = r'README.md'
s = open(p, encoding='utf-8').read()
s = s.replace('rounds 70-90 Muse-Glimmer text decoder', 'rounds 70-91 Muse-Glimmer text decoder')
s = s.replace('(rounds 70-90, CPU backend)', '(rounds 70-91, CPU backend)')
s = s.replace('See M6 sections 2.74-2.94 and', 'See M6 sections 2.74-2.95 and')
old = '''  `tools/ref/round90_handoff.md`.'''
assert old in s
new = '''  `tools/ref/round90_handoff.md`.
- **Qwen4 device residual + GPU combine/norms + fused QSA wo + fused head
  (round 91)**: `mhc_res` device-local (host staging for init/read), HC/head
  norms cached on GPU, `mhc_combine` fused into next attn/ffn submit, QSA `wo`
  fused into combine+ffn, `finish_head` = combine + head mHC + lm_head in one
  submit; `INF_QWEN4_PROF=1` per-token stage line (traced: attn 26.7, moe 12.8,
  ffn 9.0, head 2.25, ple 1.1 ms). Cold `run`: prompt 421-498 ms (84-100
  ms/tok), decode **55.3-55.6 ms/step**; bench run0 prompt 409.7 ms; warm:
  prompt 259.9-260.3 ms (52.0-52.1 ms/tok, 19.2 t/s), decode **46.1-46.2
  ms/step** (21.7 t/s), total ~0.629 s; serve 0.917 s cold / 0.648 s warm. Vs
  llama GPU: cold prompt 4.3-5.4x, warm prompt 1.24-1.27x, decode 2.5-3.0x,
  cold total 3.4-3.7x, warm total ~2.0x faster. Vs llama CPU-only: cold
  prompt 1.22-1.50x slower; cold decode 1.85-1.96x / cold total 1.15-1.30x
  faster; warm prompt 1.27-1.32x, decode 2.23-2.35x, total 1.75-1.80x faster.
  Ids 8/8. M6 §2.95 / `tools/ref/round91_handoff.md`.'''
s = s.replace(old, new, 1)
old = '''§2.94, `tools/ref/round90_handoff.md`.'''
assert old in s
new = old + '''
Round 91 (Qwen4 device residual/combine/norms + fused wo/head): warm prompt
259.9-260.3 ms (52.0-52.1 ms/tok, 19.2 t/s), decode 46.1-46.2 ms/step
(21.7 t/s), total ~0.629 s; cold prompt 421-498 ms, decode 55.3-55.6 ms/step;
bench run0 prompt 409.7 ms; serve 0.917/0.648 s; profile attn 26.7/moe 12.8/
ffn 9.0/head 2.25/ple 1.1 ms; vs llama GPU 4.3-5.4x / 1.24-1.27x / 2.5-3.0x;
vs CPU-only cold prompt 1.22-1.50x slower, cold decode 1.85-1.96x, warm
1.27-1.32x/2.23-2.35x/1.75-1.80x faster; ids 8/8; M6 §2.95,
`tools/ref/round91_handoff.md`.'''
s = s.replace(old, new, 1)
s = s.replace('single-submit MoE + fused attn mHC/GDN/QSA + lazy host dequant round 90).',
              'single-submit MoE + fused attn mHC/GDN/QSA + lazy host dequant round 90; device residual + fused QSA wo/head round 91).', 1)
old = '''  **57.3-57.8 ms/step**, prompt+gen
  **0.88-0.98 s**; warm prompt 270.6-273.7 ms (54.1-54.7 ms/tok), decode
  **47.9-48.5 ms/step** (20.6-20.9 t/s), prompt+gen **0.66-0.70 s** — **faster
  on every metric**'''
assert old in s
new = '''  **55.3-55.6 ms/step**, prompt+gen
  **0.87-0.94 s**; warm prompt 259.9-260.3 ms (52.0-52.1 ms/tok), decode
  **46.1-46.2 ms/step** (21.7 t/s), prompt+gen **~0.63 s** — **faster
  on every metric**'''
s = s.replace(old, new, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)

# STRETCH
p = r'docs/STRETCH_STATUS.md'
s = open(p, encoding='utf-8').read()
s = s.replace('# Stretch objective status (rounds 1-90)', '# Stretch objective status (rounds 1-91)', 1)
s = s.replace('M6_RESULTS 2.29-2.94', 'M6_RESULTS 2.29-2.95', 1)
old = '| Qwen4-35B-A3B GSQ-RCO (IQ3_XXS, 2 shards) | **Wired + faster than llama GPU on every metric (round 90)**: `Runner::Qwen4` + `Session`; run/bench/serve/chat; GDN/mHC/PLE/router on GPU; single-submit MoE + fused attn mHC/GDN/QSA; lazy host dequant; cold prompt 419-512 ms (83.9-102.4 ms/tok, median ~495), decode **57.3-57.8 ms/step**, total 0.88-0.98 s; warm prompt 270.6-273.7 ms (54.1-54.7 ms/tok), decode **47.9-48.5 ms/step**, total 0.66-0.70 s; load ~9.1 s; ids **8/8 match llama CPU-only** | llama GPU same window: `-ngl 99 -t 16` and user `-ngl 42 -lm auto -ot "blk.11..40 exps=CPU"` = cold wall 3.19-3.25 s (prompt 433-444 ms/tok, decode 140.3 ms/step), warm wall 1.27 s (prompt 64.4-65.8, decode 140.1-140.3); llama CPU-only `-ngl 0`: prompt 66.3-68.5, decode 102.9-108.3, wall 1.10-1.13; `docs/QWEN4_ORACLE.md` | **GPU-vs-GPU faster on all: cold prompt 4.2-5.3x, warm prompt 1.18-1.22x, decode 2.4-2.9x, cold total 3.3-3.7x, warm total 1.8-1.9x. Vs best llama CPU-only: cold prompt 1.22-1.49x slower; cold decode 1.78-1.89x / total 1.13-1.28x faster; warm 1.21-1.27x / 2.14-2.26x / 1.6-1.7x faster. Remaining: MTP/prefill batching, host QSA/combine, cold misses.** |'
assert old in s
new = '| Qwen4-35B-A3B GSQ-RCO (IQ3_XXS, 2 shards) | **Wired + faster than llama GPU on every metric (round 91)**: `Runner::Qwen4` + `Session`; run/bench/serve/chat; GDN/mHC/PLE/router on GPU; single-submit MoE + fused attn mHC/GDN/QSA; lazy host dequant; device residual + GPU combine/norm cache + fused QSA wo + fused head; cold prompt 421-498 ms (84-100 ms/tok), decode **55.3-55.6 ms/step**, total 0.87-0.94 s; warm prompt 259.9-260.3 ms (52.0-52.1 ms/tok), decode **46.1-46.2 ms/step** (21.7 t/s), total ~0.629 s; serve 0.917/0.648 s; load ~9.1 s; ids **8/8 match llama CPU-only** | llama GPU same window: `-ngl 99 -t 16` and user `-ngl 42 -lm auto -ot "blk.11..40 exps=CPU"` = cold wall 3.19-3.25 s (prompt 433-444 ms/tok, decode 140.3 ms/step), warm wall 1.27 s (prompt 64.4-65.8, decode 140.1-140.3); llama CPU-only `-ngl 0`: prompt 66.3-68.5, decode 102.9-108.3, wall 1.10-1.13; `docs/QWEN4_ORACLE.md` | **GPU-vs-GPU faster on all: cold prompt 4.3-5.4x, warm prompt 1.24-1.27x, decode 2.5-3.0x, cold total 3.4-3.7x, warm total ~2.0x. Vs best llama CPU-only: cold prompt 1.22-1.50x slower; cold decode 1.85-1.96x / total 1.15-1.30x faster; warm 1.27-1.32x / 2.23-2.35x / 1.75-1.80x faster. Remaining: MTP/prefill batching, host QSA attention, cold misses.** |'
s = s.replace(old, new, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)

# ARCHITECTURE
p = r'docs/ARCHITECTURE.md'
s = open(p, encoding='utf-8').read()
s += '''
- **ADR-28 — Qwen4 device-resident residual, GPU combine/norm cache, fused QSA
  wo + head (round 91).** `mhc_res` is device-local (`res_host` staging for the
  per-token initial write and final read); PLE's gated-norm and conv-add bind
  it directly, so PLE no longer copies residual through host. All HC norms and
  `output_hc_norm` are packed in one `hc_norm_gpu` buffer at open; per-(layer,
  attn/ffn) `mhc_norm` sets avoid per-read gamma uploads. `mhc_combine` runs on
  GPU and is fused as the first step of the next attention/FFN submit
  (`comb_blk` 8 KiB, `mhc_inj` 4 f32), standalone only at the PLE boundary.
  QSA `wo` runs inside the combine+FFN submit (`wo_in` = n_head*hd = 4096 f32,
  device `wo_out`), and `finish_head(last_block)` does combine -> head mHC
  (cached norm, head down -> `mhc_lo` -> up -> `mhc_mixed`) -> lm_head in one
  submit. Leaving `mhc_res` host-visible cost ~10-20% (GPU PCIe accesses) and
  was rejected. Result: cold decode 55.3-55.6 ms/step, cold prompt 421-498 ms;
  warm prompt 259.9-260.3 ms (52.0-52.1 ms/tok), warm decode 46.1-46.2 ms/step
  (21.7 t/s), warm total ~0.629 s; serve 0.917 s cold / 0.648 s warm. Profile
  (`INF_QWEN4_PROF=1`, traced 52.1 ms): attn 26.7, moe 12.8, ffn 9.0, head 2.25,
  ple 1.1 ms. vs llama GPU: 4.3-5.4x cold prompt / 1.24-1.27x warm prompt /
  2.5-3.0x decode; vs best llama CPU-only: cold prompt 1.22-1.50x slower, cold
  decode 1.85-1.96x, warm 1.27-1.32x / 2.23-2.35x / 1.75-1.80x faster.
'''
open(p, 'w', encoding='utf-8', newline='').write(s)

# ENGINE_FLOW
p = r'docs/ENGINE_FLOW.md'
s = open(p, encoding='utf-8').read()
s = s.replace('## 4b. Example: muse-glimmer (rounds 70-90, CPU backend)', '## 4b. Example: muse-glimmer (rounds 70-91, CPU backend)', 1)
anchor = "   - The flow's fast/missing split records the reusable capability pattern and"
assert anchor in s
add = '''- Round 91 Qwen4 device residual/GPU combine/norm cache + fused QSA wo/head:
  cold prompt 421-498 ms, cold decode 55.3-55.6 ms/step; warm prompt 259.9-260.3
  ms (52.0-52.1 ms/tok, 19.2 t/s), warm decode 46.1-46.2 ms/step (21.7 t/s),
  total ~0.629 s; serve 0.917/0.648 s. Profile attn 26.7 / moe 12.8 / ffn 9.0 /
  head 2.25 / ple 1.1 ms. vs llama GPU: 4.3-5.4x cold prompt, 1.24-1.27x warm
  prompt, 2.5-3.0x decode; vs CPU-only: cold prompt 1.22-1.50x slower, cold
  decode 1.85-1.96x, warm 1.27-1.32x / 2.23-2.35x / 1.75-1.80x faster. M6 2.95
  / `round91_handoff.md`.
'''
s = s.replace(anchor, add + anchor, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)

for path, txt in [
    (r'docs/REQUIREMENTS.md', '''

**Round 91 (Qwen4 device residual + GPU combine/norm cache + fused QSA wo/head; M6 2.95).** `mhc_res` device-local + staging; HC+head norms cached GPU; `mhc_combine` fused as leading step of next attn/ffn submit; QSA `wo` in combine+ffn submit (wo_in 4096); `finish_head` combine+head mHC+lm_head one submit; `INF_QWEN4_PROF`. Cold prompt 421-498 ms (84-100 ms/tok), decode 55.3-55.6 ms/step; bench run0 prompt 409.7; warm prompt 259.9-260.3 ms (52.0-52.1 ms/tok, 19.2 t/s), decode 46.1-46.2 ms/step (21.7 t/s), total ~0.629 s; serve 0.917/0.648 s. Profile: attn 26.7/moe 12.8/ffn 9.0/head 2.25/ple 1.1 ms. Tests green; GPU oracle 12.09 s; CPU oracle 45.48 s.
'''),
    (r'docs/IMPLEMENTATION_PLAN.md', '''

**Round 91 (Qwen4 device residual + GPU combine/norms + fused wo/head; M6 2.95).** Device-local residual, cached norms, fused mhc_combine, fused QSA wo and head. Warm prompt 260 ms / decode 46.1 ms (~0.63 s total); cold prompt 421-498 ms / decode 55.3-55.6 ms; serve 0.917/0.648 s. Profile attn 26.7 / moe 12.8 / ffn 9.0 / head 2.25 / ple 1.1 ms. Remaining: QSA host math, MTP/prefill batching, cold misses.
'''),
    (r'docs/m6_validation.txt', '''

Round 91 (Qwen4 device residual + GPU combine/norm cache + fused QSA wo/head)
- mhc_res device-local (+res_host staging; write/read_residual copies);
  first attempt host-visible regressed to 313 ms warm prompt / 57.7 ms decode;
  device-local fixed. PLE binds mhc_res directly; ple_pipe(&emb).
- hc_norm_gpu packs all hc_attn/hc_ffn + output_hc_norm; mhc_norm_sets per
  (layer,mix) + mhc_head_norm_set; mhc_stage no uploads.
- mhc_combine fused into attn/ffn submits (comb_blk host-visible, mhc_inj);
  standalone combine_block only at PLE layer. QSA wo fused: wo_in 4096 f32 ->
  wo_out -> combine_wo -> ffn mHC -> router (first wo_in sized hidden -> error;
  attn output is n_head*hd = 2*hidden). finish_head: combine -> head mHC ->
  lm_head one submit; removed mhc_head_mix_gpu.
- INF_QWEN4_PROF=1 per-token line: traced 52.1 ms = attn 26.7 + moe 12.8 +
  ffn_mix 9.0 + head 2.25 + ple 1.1 + comb 0.
- Final: cold x2 prompt 498.2/421.2 ms (99.6/84.2 ms/tok), decode 55.3/55.6
  ms/step; bench run0 prompt 409.7 ms, gen 67.4 ms/tok (outlier; earlier
  56-58); warm prompt 259.9-260.3 ms (52.0-52.1 ms/tok, 19.2 t/s), decode
  46.1-46.2 ms/step (21.7 t/s), total ~0.629 s; serve 0.917 s cold / 0.648 s
  warm. Logits 17.591293/16.203793/16.121712/15.904131/15.318510; ids 8/8.
- Tests: workspace green (engine 43+7 ignored, gguf 7, model 1, serve 6,
  tokenizer 2); GPU oracle 12.09 s; CPU oracle 45.48 s; serve correct; no
  leftovers.
''')]:
    open(path, 'a', encoding='utf-8', newline='').write(txt)

p = r'docs/QWEN4_ORACLE.md'
s = open(p, encoding='utf-8').read()
s += '''
## Round 91: device residual + GPU combine/norm cache + fused wo/head
- `mhc_res` device-local (+`res_host` staging), HC+head norms in `hc_norm_gpu`,
  `mhc_combine` fused into next attn/ffn submit, QSA `wo` fused into
  combine+ffn (`wo_in` 4096 -> device `wo_out`), `finish_head` = combine +
  head mHC + lm_head one submit. `INF_QWEN4_PROF=1` per-token trace (warm
  traced 52.1 ms): attn 26.7, moe 12.8, ffn_mix 9.0, head 2.25, ple 1.1, comb 0.
- Cold `run` x2: prompt 498.2/421.2 ms (99.6/84.2 ms/tok); decode 55.3/55.6
  ms/step; total 0.94/0.87 s. bench run0 prompt 409.7 ms (81.9 ms/tok).
- Warm bench run1-3: prompt 259.9-260.3 ms (52.0-52.1 ms/tok, 19.2 t/s);
  decode 46.1-46.2 ms/step (21.7 t/s); total ~0.629 s.
- serve: req0 0.917 s cold, req1 0.648 s warm.
- Logits 17.591293 / 16.203793 / 16.121712 / 15.904131 / 15.318510; ids
  `[11751,13,561,6511,314,9338,369,11751]` 8/8 match llama CPU-only.
- vs llama GPU (`-ngl 99` or user `-ngl 42 -ot`; cold 3.19-3.25 s, 433-444
  ms/tok prompt, 140.3 ms/step; warm 1.27 s, 64.4-65.8 ms/tok, 140.1-140.3):
  cold prompt 4.3-5.4x, warm prompt 1.24-1.27x, decode 2.5-3.0x, cold total
  3.4-3.7x, warm total ~2.0x faster.
- vs llama CPU-only: cold prompt 1.22-1.50x slower; cold decode 1.85-1.96x /
  total 1.15-1.30x faster; warm prompt 1.27-1.32x / decode 2.23-2.35x / total
  1.75-1.80x faster.
'''
open(p, 'w', encoding='utf-8', newline='').write(s)

p = r'docs/QWEN4_BRINGUP_PLAN.md'
s = open(p, encoding='utf-8').read()
old = '**Round 90 progress (user 1/2/3): GPU-vs-GPU baselines + fused MoE/attn +'
assert old in s
new = '''**Round 91 progress (device residual + GPU combine/norm cache + fused wo/head):**
`mhc_res` device-local (+staging); all HC/head norms cached on GPU;
`mhc_combine` fused into next attn/ffn submit; QSA `wo` fused into combine+ffn
(`wo_in` 4096 -> device `wo_out`); `finish_head` = combine + head mHC + lm_head
one submit; `INF_QWEN4_PROF=1` per-token stage line. Profile (traced 52.1 ms):
attn 26.7, moe 12.8, ffn 9.0, head 2.25, ple 1.1. Cold prompt 421-498 ms,
decode 55.3-55.6 ms/step; bench run0 prompt 409.7; warm prompt 259.9-260.3 ms
(52.0-52.1 ms/tok, 19.2 t/s), decode 46.1-46.2 ms/step (21.7 t/s), total ~0.629
s; serve 0.917/0.648 s. Vs llama GPU: 4.3-5.4x cold prompt, 1.24-1.27x warm
prompt, 2.5-3.0x decode, 3.4-3.7x cold total, ~2.0x warm total. Vs CPU-only:
cold prompt 1.22-1.50x slower; cold decode 1.85-1.96x / total 1.15-1.30x
faster; warm 1.27-1.32x / 2.23-2.35x / 1.75-1.80x faster. Remaining: QSA host
attention/indexer, MTP/prefill batching, cold misses, PLE-in-submit, MoE
reduction on GPU.
**Round 90 progress (user 1/2/3): GPU-vs-GPU baselines + fused MoE/attn +'''
s = s.replace(old, new, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)
print('r91 docs updated')
