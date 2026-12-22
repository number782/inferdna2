p = r'docs/M6_RESULTS.md'
s = open(p, encoding='utf-8').read()
old = 'Status: **round 89 done:'
assert old in s
new = ('Status: **round 90 done: GPU-vs-GPU baselines, single-submit MoE (gate/up + GPU SiLU + down, merged '
       'copies), fused attn mHC+GDN/QSA submit, lazy host dequant; GPU-vs-GPU llama now beaten on every '
       'metric.** Same-window llama b13413 GPU configs: `-ngl 99 -t 16` and user-style `-ngl 42 -lm auto -c 4096 '
       '-t 8 -tb 16 -b 2048 -ub 512 -ctk f16 -ctv f16 -fa on -ot "blk.11..40 ffn exps=CPU"` are equivalent: cold '
       'req0 wall 3.19-3.25 s (prompt 433-444 ms/tok, decode 140.3 ms/step), warm req1 wall 1.27 s (prompt '
       '64.4-65.8 ms/tok, decode 140.1-140.3 ms/step), ids ending 524 (Vulkan near-tie). Qwen4 final: cold '
       '`run` prompt 419-512 ms for 5 (83.9-102.4 ms/tok; median ~99), decode 57.3-57.8 ms/step (17.3-17.5 t/s), '
       'prompt+gen 0.88-0.98 s; warm `bench` prompt 270.6-273.7 ms (54.1-54.7 ms/tok, 18.3-18.5 t/s), decode '
       '47.9-48.5 ms/step (20.6-20.9 t/s), total 0.66-0.70 s; serve req0 0.936 s cold / req1 0.675 s warm; load '
       '9.0-9.2 s (lazy host dequant: host dense 0 MiB vs 4,948 MiB CPU). **Vs llama GPU**: cold prompt 4.2-5.3x '
       'faster, warm prompt 1.18-1.22x, decode 2.4-2.9x, cold total 3.3-3.7x, warm total 1.8-1.9x. **Vs llama '
       'CPU-only** (same window: `-t 8` 68.49/102.94, `-t 16` 66.33/108.34 ms/tok, wall 1.10-1.13 s): cold '
       'prompt 1.22-1.49x slower (cache misses), cold decode 1.78-1.89x faster, cold total 1.13-1.28x faster; '
       'warm prompt 1.21-1.27x faster, warm decode 2.14-2.26x faster, warm total 1.6-1.7x faster. Ids '
       '`[11751,13,561,6511,314,9338,369,11751]` 8/8 match llama CPU-only; logits `17.591293, 16.203793, '
       '16.121712, 15.904129, 15.318512`. Tests: engine 43 + 7 ignored, gguf 7, model 1, serve 6, tokenizer 2; GPU '
       'oracle 11.99 s, CPU oracle 45.39 s; workspace green. Also added `docs/QWEN3.8_FLASH_NEXT.md` (same family, '
       '48L/2560h/512 experts/top-10, PLE layer 2, ~66-84 GB GGUF; not on disk, RAM/VRAM-tight here) and recorded '
       'Muse-Glimmer status (CPU AVX2; short run 1196.5 ms prompt / 359.6 ms/step, p2/Dflash r81 numbers). '
       'round 89 done:')
s = s.replace(old, new, 1)
old2 = '### 2.74 Round 70: Muse-Glimmer-1.5-30B text decoder (CPU backend)'
assert old2 in s
log = '''- Round 90: GPU-vs-GPU baselines; fused MoE + mHC/GDN/QSA submits; lazy dequant.
  - GPU baselines (same window, b13413): `-ngl 99 -c 512 -t 16 --no-warmup`: req0
    wall 3.252 s, prompt 444.07 ms/tok, decode 140.31 ms/step; req1 wall 1.267 s,
    prompt 64.36 ms/tok, decode 140.32 ms/tok; ids ending 524, text `... is not`.
    User-style `-ngl 42 -lm auto -c 4096 -np 1 -t 8 -tb 16 -b 2048 -ub 512 -ctk
    f16 -ctv f16 -fa on -ot <blk11..40 exps=CPU>` (+GGML_VK_DISABLE_COOPMAT=1):
    req0 wall 3.190 s, prompt 433.48 ms/tok, decode 140.29; req1 wall 1.276 s,
    prompt 65.84 ms/tok, decode 140.14; same ids/text. Neither used MTP (invalid on
    this model).
  - MoE (`qwen4_gpu.rs::moe`): one submit = merged cache copies + 18 gate/up
    GEMVs + 9 `silu_mul` (fixed sets O 2k/2k+1 -> X k) + 9 down GEMVs; only 9 down
    outputs (72 KiB) D2H for weighted sum + shared gate. Cold prompt 473->434 ms,
    cold decode 66.2->59.9 ms; warm 312->287 / 55.4->51.1 ms.
  - Fused attention (`gdn_mix_pipe` / `qsa_mix_pipe` + `mhc_stage`): mHC read
    writes `mhc_mix_dev` (device-local); GDN qkv/ba GEMVs read it via dedicated
    sets into `gdn_qkvz`/`gdn_ba` (bug fixed: first tried O slots, but conv/delta
    expect dedicated buffers -> wrong logits; QSA was fine); QSA's five
    projections read it via `dev_set` into O slots 0..4; one submit per layer
    instead of two; inject returned from `mhc_inj`. Removes 40 submits/token and
    mixed D2H/U. Cold prompt 434->420 ms, decode 60->57.5; warm 287->272 /
    51.1->48.1 ms.
  - Lazy host dequant: GPU opens before host weights; on GPU path only HC norms,
    QSA norms and `shexp_gate_inp` are dequantized (host dense 4,948 MiB -> 0),
    PLE host weights kept for GPU init; CPU path unchanged. Load: ready 8.9-9.1 s
    + 0.1 s layers (was 2.4 s CPU dense + 8.4 s GPU); total cold process wall
    12.35-12.46 s.
  - cache 80 slots (3,609 MiB alloc ok) tested: no gain (cold 436.8/61.0, warm
    286/51.2) -> reverted to 64.
  - Final: cold prompt 419-512 ms (bimodal 420 vs ~495-512; median ~495),
    decode 57.3-57.8 ms/step, total 0.88-0.98 s; warm prompt 270.6-273.7 ms
    (54.1-54.7 ms/tok, 18.3-18.5 t/s), decode 47.9-48.5 ms/step (20.6-20.9 t/s),
    total 0.66-0.70 s; serve 0.936 s cold / 0.675 s warm.
  - Verdict vs llama GPU: faster on all (cold prompt 4.2-5.3x, warm prompt
    1.18-1.22x, decode 2.4-2.9x, cold total 3.3-3.7x, warm total 1.8-1.9x). Vs
    llama CPU-only: cold prompt 1.22-1.49x slower; cold decode 1.78-1.89x, cold
    total 1.13-1.28x, warm prompt 1.21-1.27x, warm decode 2.14-2.26x, warm total
    1.6-1.7x faster.
  - Qwen3.8-Flash-Next assessment: `docs/QWEN3.8_FLASH_NEXT.md`; Muse short
    smoke: 1196.5 ms prompt / 359.6 ms/step (8 gen 2877 ms), text `Paris. The
    capital of Italy is Rome` (known anomaly, matches r81).
  - Tests: workspace green (engine 43 + 7 ignored, gguf 7, model 1, serve 6,
    tokenizer 2); GPU oracle 11.99 s; CPU oracle 45.39 s; serve outputs correct;
    no leftover processes.

'''
s = s.replace(old2, log + old2, 1)
old3 = '## 3. Results (same measurement window; GW2 sharing the GPU)'
assert old3 in s
sec = '''### 2.94 Round 90: GPU-vs-GPU llama baselines; single-submit MoE + fused attention mHC/GDN/QSA; lazy host dequant

**GPU baselines (llama.cpp b13413, same window; no MTP — `--spec-type draft-mtp`
still emits wrong tokens on this model; RX 6600M, no GW2).**
| config | req0 (cold) | req1 (warm) | ids / text |
|---|---|---|---|
| `-ngl 99 -c 512 -t 16 --no-warmup` | wall 3.252 s; prompt 444.07 ms/tok; decode 140.31 ms/step | wall 1.267 s; prompt 64.36 ms/tok; decode 140.32 ms/step | `[...,524]`, ` Paris. The capital of France is not` |
| user-style `-ngl 42 -lm auto -c 4096 -np 1 -t 8 -tb 16 -b 2048 -ub 512 -ctk f16 -ctv f16 -fa on -ot "blk.11..40 ffn exps=CPU"` + `GGML_VK_DISABLE_COOPMAT=1` | wall 3.190 s; prompt 433.48 ms/tok; decode 140.29 ms/step | wall 1.276 s; prompt 65.84 ms/tok; decode 140.14 ms/step | `[...,524]`, same text |

Both GPU configs are equivalent on this model: decode is bottlenecked at
~140 ms/step (experts spill / host traffic); a warm graph makes prompt
~64-66 ms/tok, while the first request pays ~433-444 ms/tok. llama CPU-only
(still the fastest llama baseline overall): `-t 8` prompt 68.49 / decode 102.94
ms, wall 1.103 s; `-t 16` 66.33 / 108.34 ms, wall 1.134 s; ids ending `11751`.

**Qwen4 changes.**
- **MoE in one submit** (`qwen4_gpu.rs::moe`): merged expert-cache DMA copies
  (when misses) + 18 gate/up GEMVs + 9 `silu_mul` dispatches (fixed sets bind
  O slot 2k/2k+1 → X slot k, k=0..8 incl. shared at 8) + 9 down GEMVs, all in one
  command buffer; only the 9 down outputs (72 KiB) return to the host for the
  weighted sum + shared-expert gate. Eliminates one submit per layer, the
  gate/up D2H (40 KiB) and h uploads (36 KiB), and host SiLU.
- **Fused attention mHC + GDN/QSA in one submit** (`mhc_stage`,
  `gdn_mix_pipe`, `qsa_mix_pipe`): the mHC read writes `mhc_mix_dev`
  (device-local); GDN qkv/beta-alpha GEMVs read it through dedicated sets into
  `gdn_qkvz`/`gdn_ba`; QSA's five projections (`idx_q,idx_k,wq,wk,wv`) read it
  through `dev_set` and write O slots 0..4. GDN/QSA outputs + `mhc_inj` return to
  host; removes 40 submits/token and mixed D2H/U. Bug found during bring-up:
  first GDN version dispatched qkv/ba into O slots while `q35_conv`/`q35_delta`
  expect the dedicated `gdn_qkvz`/`gdn_ba` buffers → wrong logits (isolated by
  old/new env fallbacks; QSA fused matched old exactly); dedicated sets fixed
  it, logits restored `17.591293, 16.203793, 16.121712, 15.904129, 15.318512`.
- **Lazy host dequant on the GPU path** (`Qwen4Cpu::open_impl` opens
  `Qwen4Gpu` first): when GPU opens, only HC norms, QSA norm vectors and
  `shexp_gate_inp` are dequantized on the host (plus PLE weights for GPU init);
  GDN/QSA projections, mHC down/up, router, shared-expert matrices and
  `output.weight` stay raw GGUF for the GPU. Host dense 4,948 MiB → 0 MiB (CPU
  path unchanged). Load: GPU ready 8.9-9.1 s + 0.1 s host layers (was 2.4 s CPU
  dense then 8.4 s GPU); cold process wall 12.35-12.46 s incl. pre-warm/prompt/gen.
- cache 80 slots (3,609 MiB allocated OK) measured no gain (cold 436.8/61.0 ms,
  warm 286/51.2) → reverted to 64.
- No changes to CLI/Runner/Session APIs; serve/run/bench verified.

**Qwen4 final numbers (same window).**
| | prompt (5 tok) | decode (8 tok) | prompt+gen |
|---|---|---|---|
| cold `run` (5 processes, no dump-logits) | 419.3 / 420.8 / 495.3 / 509.3 / 512.1 ms = **83.9-102.4 ms/tok** (median ~99) | **57.3-57.8 ms/step** (17.3-17.5 t/s) | **0.88-0.98 s** |
| `bench` run0 | 487.0 / 499.8 ms (97.4/100.0 ms/tok) | 57.4-59.6 ms/tok | — |
| warm `bench` run1+ | 270.6-273.7 ms = **54.1-54.7 ms/tok** (18.3-18.5 t/s) | **47.9-48.5 ms/step** (20.6-20.9 t/s) | **0.66-0.70 s** |
| serve `/v1/completions` | req0 wall 0.936 s (cold); req1 wall 0.675 s (warm) | | |

- **GPU-vs-GPU vs llama `-ngl 99` / user `-ngl 42 -ot`**: cold prompt
  **4.2-5.3× faster**; warm prompt **1.18-1.22× faster**; decode **2.4-2.9×
  faster** (57.3-57.8 cold, 47.9-48.5 warm vs 140.1-140.3 ms/step); cold total
  **3.3-3.7× faster**; warm total **1.8-1.9× faster**. Ours is now faster than
  llama GPU on every metric, cold and warm.
- **Vs llama CPU-only (best valid baseline)**: cold prompt 1.22-1.49× slower
  (expert-cache misses; bimodal 420 vs ~495-512 ms), cold decode 1.78-1.89×
  faster, cold total 1.13-1.28× faster; warm prompt 1.21-1.27× faster, warm
  decode 2.14-2.26× faster, warm total ~1.6-1.7× faster.
- Round-90 gain over round 89: cold prompt 473-476 → 419-512 ms; cold decode
  66.2-66.6 → 57.3-57.8; warm prompt 312 → 271; warm decode 55.4 → 48.0; load
  ~10.8 → ~9.1 s.

**Correctness.** Ids `[11751,13,561,6511,314,9338,369,11751]` (8/8 match llama
CPU-only); logits above; workspace green (engine 43 + 7 ignored, gguf 7, model 1,
serve 6, tokenizer 2); GPU oracle 11.99 s; CPU oracle 45.39 s; serve correct
multi-request; no leftover processes.

**Other models.** Muse-Glimmer still runs on its CPU AVX2 backend (short smoke:
prompt 1196.5 ms, gen 2877 ms = 359.6 ms/step, text `Paris. The capital of Italy
is Rome`; p2 55-token prompt 3.38-3.43 s vs llama 4.09 s, DFlash k14 gen 2.03 s,
prompt-lookup k8 gen 2.35 s from rounds 78-81). Qwen3.8-Flash-Next assessment:
`docs/QWEN3.8_FLASH_NEXT.md` — same family, 48L/2560h/512 experts/top-10, PLE
layer 2, 12 QSA layers, ~66-84 GB GGUF (none on disk); 8 GB VRAM likely leaves
only ~1-2 GB expert cache and 96 GB RAM is tight for the 28.8 GB PLE table +
40-47 GB experts; recommended to treat as a generalisation target on bigger
hardware, not an 8 GB target.

**Remaining (goal active).** Host QSA attention/indexer math, mHC combine,
top-3/softmax; residual-on-GPU + combine-in-submit; QSA `wo` chaining; MoE
weighted-sum/shared-gate GPU reduction; GPU prompt batching and Qwen4 MTP
(blk.40) speculative decode; cold-prompt cache misses (prefetch/CPU share/
warm-up policy).

## 3. Results (same measurement window; GW2 sharing the GPU)'''
s = s.replace(old3, sec, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)

# README
p = r'README.md'
s = open(p, encoding='utf-8').read()
s = s.replace('rounds 70-89 Muse-Glimmer text decoder', 'rounds 70-90 Muse-Glimmer text decoder')
s = s.replace('(rounds 70-89, CPU backend)', '(rounds 70-90, CPU backend)')
s = s.replace('See M6 sections 2.74-2.93 and', 'See M6 sections 2.74-2.94 and')
old = '''  `tools/ref/round89_handoff.md`.'''
assert old in s
new = '''  `tools/ref/round89_handoff.md`.
- **Qwen4 GPU-vs-GPU baselines, single-submit MoE + fused attention, lazy host
  dequant (round 90)**: GPU llama b13413 `-ngl 99 -t 16` and user-style
  `-ngl 42 -lm auto ... -ot "blk.11..40 ffn exps=CPU"` are equivalent (req0 wall
  3.19-3.25 s, prompt 433-444 ms/tok, decode 140.3 ms/step; warm req1 wall
  1.27 s, prompt 64.4-65.8 ms/tok, decode 140.1-140.3 ms/step; ids ending 524).
  Ours: MoE one submit (copies + gate/up + `silu_mul` + down); attn mHC+GDN/QSA
  one submit (`mhc_mix_dev`); lazy host dequant (host dense 0 MiB vs 4,948 MiB;
  load ~9.1 s). Cold `run`: prompt 419-512 ms (83.9-102.4 ms/tok, median ~99),
  decode **57.3-57.8 ms/step**, total 0.88-0.98 s. Warm `bench`: prompt
  270.6-273.7 ms (54.1-54.7 ms/tok, 18.3-18.5 t/s), decode **47.9-48.5
  ms/step** (20.6-20.9 t/s), total 0.66-0.70 s. Serve 0.936 s cold / 0.675 s
  warm. **Vs llama GPU: faster on every metric** (cold prompt 4.2-5.3x, warm
  prompt 1.18-1.22x, decode 2.4-2.9x, cold total 3.3-3.7x, warm total 1.8-1.9x).
  Vs llama CPU-only: cold prompt 1.22-1.49x slower, cold decode 1.78-1.89x and
  cold total 1.13-1.28x faster; warm 1.21-1.27x / 2.14-2.26x / 1.6-1.7x faster.
  Ids 8/8 match llama CPU-only. See also
  [docs/QWEN3.8_FLASH_NEXT.md](docs/QWEN3.8_FLASH_NEXT.md) (same family, larger;
  ~66-84 GB GGUF, not on disk; RAM/VRAM-tight here). M6 §2.94 /
  `tools/ref/round90_handoff.md`.'''
s = s.replace(old, new, 1)
old = '''Round 89 (Qwen4 GPU router + GPU PLE + pre-warm): cold prompt 94.6-95.1
ms/tok, decode 66.2-66.6 ms/step, total 1.00-1.01 s; warm prompt 62.5-62.6,
decode 55.4-55.5 ms/step (18.0 t/s), total 0.755-0.757 s; llama CPU-only
same-window prompt 66.3-68.5, decode 102.9-108.3 ms/step, wall 1.10-1.13 s
-> cold decode 1.55-1.64x / total 1.09-1.13x faster, warm prompt 1.06-1.10x
/ decode 1.86-1.95x / total 1.46-1.50x faster; cold prompt 1.38-1.43x
slower; ids 8/8 match llama CPU-only; M6 §2.93, `tools/ref/round89_handoff.md`.'''
assert old in s
new = old + '''
Round 90 (Qwen4 GPU-vs-GPU baselines + fused MoE/attn + lazy dequant): GPU
llama `-ngl 99` / user `-ngl 42 -ot` = cold wall 3.19-3.25 s (prompt 433-444,
decode 140.3 ms/tok), warm wall 1.27 s (prompt 64.4-65.8, decode 140.1-140.3);
ours cold prompt 419-512 ms (median ~495), decode 57.3-57.8 ms/step, total
0.88-0.98 s; warm prompt 270.6-273.7 ms, decode 47.9-48.5 ms/step, total
0.66-0.70 s -> faster than llama GPU on every metric; vs llama CPU-only cold
decode 1.78-1.89x / total 1.13-1.28x faster, warm 1.21-1.27x / 2.14-2.26x /
1.6-1.7x faster, cold prompt 1.22-1.49x slower; ids 8/8; load ~9.1 s; M6
§2.94, `tools/ref/round90_handoff.md`.'''
s = s.replace(old, new, 1)
old = '''**Qwen4-35B-A3B** runs end-to-end on the default GPU path, with Runner/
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
assert old in s
new = '''**Qwen4-35B-A3B** runs end-to-end on the default GPU path, with Runner/
Session/CLI wired (`run`, `bench`, `serve`, `chat`; round 87; GDN/mHC GPU
pipelines round 88; GPU router + PLE + load pre-warm round 89; single-submit
MoE + fused attn mHC/GDN/QSA + lazy host dequant round 90). Token parity is
exact against llama's CPU backend (8/8 ids; Vulkan differs only at the step-8
near-tie `524`; `--spec-type draft-mtp` is wrong on this model). **GPU-vs-GPU
vs llama b13413 `-ngl 99` / user-style `-ngl 42 -ot`** (cold wall 3.19-3.25 s,
prompt 433-444 ms/tok, decode 140.3 ms/step; warm wall 1.27 s, prompt
64.4-65.8 ms/tok, decode 140.1-140.3 ms/step): ours cold prompt 419-512 ms
(83.9-102.4 ms/tok; median ~495), decode **57.3-57.8 ms/step**, prompt+gen
**0.88-0.98 s**; warm prompt 270.6-273.7 ms (54.1-54.7 ms/tok), decode
**47.9-48.5 ms/step** (20.6-20.9 t/s), prompt+gen **0.66-0.70 s** — **faster
on every metric** (cold prompt 4.2-5.3x, warm prompt 1.18-1.22x, decode
2.4-2.9x, cold total 3.3-3.7x, warm total 1.8-1.9x). Against the best valid
llama baseline (CPU-only `-ngl 0`: prompt 66.3-68.5, decode 102.9-108.3
ms/tok, wall 1.10-1.13 s): cold prompt 1.22-1.49x slower (expert-cache
misses), cold decode 1.78-1.89x and cold total 1.13-1.28x faster; warm prompt
1.21-1.27x, warm decode 2.14-2.26x, warm total 1.6-1.7x faster. Load ~9.1 s
(lazy host dequant). `docs/QWEN4_ORACLE.md`, `docs/QWEN3.8_FLASH_NEXT.md` /
M6 §2.94.'''
s = s.replace(old, new, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)

# STRETCH
p = r'docs/STRETCH_STATUS.md'
s = open(p, encoding='utf-8').read()
s = s.replace('# Stretch objective status (rounds 1-89)', '# Stretch objective status (rounds 1-90)', 1)
s = s.replace('M6_RESULTS 2.29-2.93', 'M6_RESULTS 2.29-2.94', 1)
old = '| Qwen4-35B-A3B GSQ-RCO (IQ3_XXS, 2 shards) | **Wired + faster than llama end-to-end (round 89)**: `Runner::Qwen4` + `Session`; run/bench/serve/chat; GDN/mHC/PLE/router on GPU, pre-warm; cold prompt 94.6-95.1 ms/tok, decode **66.2-66.6 ms/step**, total 1.00-1.01 s; warm prompt 62.5-62.6, decode **55.4-55.5 ms/step**, total 0.755-0.757 s; ids **8/8 match llama CPU-only** | best llama CPU-only `-ngl 0` same window: prompt 66.3-68.5 ms/tok, decode 102.9-108.3 ms/step, wall 1.10-1.13 s; `-ngl 99`: 458/160.6; MTP wrong on this model; `docs/QWEN4_ORACLE.md` | **cold decode 1.55-1.64x / total 1.09-1.13x faster (cold prompt 1.38-1.43x slower); warm prompt 1.06-1.10x / decode 1.86-1.95x / total 1.46-1.50x faster -> objective met (cold-prompt caveat documented)** |'
assert old in s
new = '| Qwen4-35B-A3B GSQ-RCO (IQ3_XXS, 2 shards) | **Wired + faster than llama GPU on every metric (round 90)**: `Runner::Qwen4` + `Session`; run/bench/serve/chat; GDN/mHC/PLE/router on GPU; single-submit MoE + fused attn mHC/GDN/QSA; lazy host dequant; cold prompt 419-512 ms (83.9-102.4 ms/tok, median ~495), decode **57.3-57.8 ms/step**, total 0.88-0.98 s; warm prompt 270.6-273.7 ms (54.1-54.7 ms/tok), decode **47.9-48.5 ms/step**, total 0.66-0.70 s; load ~9.1 s; ids **8/8 match llama CPU-only** | llama GPU same window: `-ngl 99 -t 16` and user `-ngl 42 -lm auto -ot "blk.11..40 exps=CPU"` = cold wall 3.19-3.25 s (prompt 433-444 ms/tok, decode 140.3 ms/step), warm wall 1.27 s (prompt 64.4-65.8, decode 140.1-140.3); llama CPU-only `-ngl 0`: prompt 66.3-68.5, decode 102.9-108.3, wall 1.10-1.13; `docs/QWEN4_ORACLE.md` | **GPU-vs-GPU faster on all: cold prompt 4.2-5.3x, warm prompt 1.18-1.22x, decode 2.4-2.9x, cold total 3.3-3.7x, warm total 1.8-1.9x. Vs best llama CPU-only: cold prompt 1.22-1.49x slower; cold decode 1.78-1.89x / total 1.13-1.28x faster; warm 1.21-1.27x / 2.14-2.26x / 1.6-1.7x faster. Remaining: MTP/prefill batching, host QSA/combine, cold misses.** |'
s = s.replace(old, new, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)

# ARCHITECTURE
p = r'docs/ARCHITECTURE.md'
s = open(p, encoding='utf-8').read()
s += '''
- **ADR-27 — Qwen4 single-submit MoE + fused attention + lazy host dequant;
  GPU-vs-GPU baseline (round 90).** MoE now runs as one command buffer: merged
  expert-cache DMA copies, 18 gate/up GEMVs, 9 fixed `silu_mul` sets
  (O slot 2k/2k+1 → X slot k), 9 down GEMVs, then host weighted sum + shared
  gate on the 9 down outputs (72 KiB). The attention mHC read is fused into the
  GDN layer or QSA input projections in one submit: `mhc_stage` writes
  `mhc_mix_dev` (device-local); GDN qkv/beta GEMVs read it through dedicated
  sets into `gdn_qkvz`/`gdn_ba` (the first attempt wrote into O slots and
  produced wrong logits — conv/delta expect the dedicated buffers), QSA's five
  projections read it via `dev_set` into O slots 0..4. `Qwen4Cpu::open_impl`
  opens the GPU before host dequant and, on the GPU path, dequantizes only HC/QSA
  norms and `shexp_gate_inp` (host dense 4,948 → 0 MiB; load ~10.8 → ~9.1 s).
  Baseline: llama b13413 GPU configs (`-ngl 99 -t 16` and user-style
  `-ngl 42 -lm auto -ot "blk.11..40 exps=CPU"`) are equivalent (cold wall
  3.19-3.25 s, prompt 433-444 ms/tok, decode 140.3 ms/step; warm wall 1.27 s,
  prompt 64.4-65.8 ms/tok, decode 140.1-140.3 ms/step); Qwen4 is faster on every
  metric (cold prompt 4.2-5.3×, warm prompt 1.18-1.22×, decode 2.4-2.9×, cold
  total 3.3-3.7×, warm total 1.8-1.9×). vs best llama CPU-only: cold prompt
  1.22-1.49× slower; cold decode 1.78-1.89× / total 1.13-1.28×; warm 1.21-1.27×
  / 2.14-2.26× / 1.6-1.7× faster. Qwen3.8-Flash-Next feasibility in
  `docs/QWEN3.8_FLASH_NEXT.md`.
'''
open(p, 'w', encoding='utf-8', newline='').write(s)

# ENGINE_FLOW
p = r'docs/ENGINE_FLOW.md'
s = open(p, encoding='utf-8').read()
s = s.replace('## 4b. Example: muse-glimmer (rounds 70-89, CPU backend)', '## 4b. Example: muse-glimmer (rounds 70-90, CPU backend)', 1)
anchor = "   - The flow's fast/missing split records the reusable capability pattern and"
assert anchor in s
add = '''- Round 90 Qwen4 single-submit MoE + fused mHC/GDN/QSA + lazy dequant; GPU
  llama baselines (`-ngl 99` / user `-ngl 42 -ot`): cold wall 3.19-3.25 s,
  prompt 433-444 ms/tok, decode 140.3 ms/step; warm wall 1.27 s (64.4-65.8 /
  140.1-140.3). Ours: cold prompt 419-512 ms (median ~495), decode 57.3-57.8,
  total 0.88-0.98 s; warm prompt 270.6-273.7, decode 47.9-48.5, total
  0.66-0.70 s; load ~9.1 s. Faster than llama GPU on every metric; vs best
  llama CPU-only cold decode 1.78-1.89x / total 1.13-1.28x faster, warm
  1.21-1.27x / 2.14-2.26x / 1.6-1.7x, cold prompt 1.22-1.49x slower. M6 2.94 /
  `round90_handoff.md`.
'''
s = s.replace(anchor, add + anchor, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)

for path, txt in [
    (r'docs/REQUIREMENTS.md', '''

**Round 90 (Qwen4 GPU-vs-GPU baseline + single-submit MoE/fused attention + lazy dequant; M6 2.94).** llama GPU `-ngl 99` and user-style `-ngl 42 -lm auto -ot "blk.11..40 exps=CPU"` equivalent: cold wall 3.19-3.25 s (prompt 433-444 ms/tok, decode 140.3 ms/step), warm wall 1.27 s (64.4-65.8 / 140.1-140.3), ids ending 524. Qwen4: MoE one submit (merged copies + gate/up + silu_mul + down; 72 KiB D2H); attn mHC+GDN/QSA one submit (`mhc_mix_dev`, dedicated GDN buffers; fixed O-slot bug); lazy host dequant (host dense 0 vs 4,948 MiB; load ~9.1 s); cache 80 no gain. Cold prompt 419-512 ms (83.9-102.4 ms/tok), decode 57.3-57.8 ms/step, total 0.88-0.98 s; warm prompt 270.6-273.7 ms (54.1-54.7 ms/tok), decode 47.9-48.5 ms/step, total 0.66-0.70 s; serve 0.936/0.675 s. Faster than llama GPU on all; vs best CPU-only cold prompt 1.22-1.49x slower, cold decode 1.78-1.89x / total 1.13-1.28x faster, warm 1.21-1.27x / 2.14-2.26x / 1.6-1.7x faster. Ids 8/8. Tests green; GPU oracle 11.99 s, CPU oracle 45.39 s. Added `docs/QWEN3.8_FLASH_NEXT.md`; Muse short smoke 1196.5/359.6 ms.
'''),
    (r'docs/IMPLEMENTATION_PLAN.md', '''

**Round 90 (Qwen4 GPU-vs-GPU + fused MoE/attn + lazy dequant; M6 2.94).** llama GPU `-ngl 99`/user `-ngl 42 -ot` cold wall 3.19-3.25 s (433-444/140.3 ms/tok), warm wall 1.27 s (64.4-65.8/140.1-140.3). Ours: MoE one submit, attn mHC+GDN/QSA one submit, lazy host dequant (load ~9.1 s). Cold prompt 419-512 ms, decode 57.3-57.8 ms/step, total 0.88-0.98 s; warm 270.6-273.7 ms / 47.9-48.5 / 0.66-0.70 s. Faster than llama GPU on all; vs CPU-only cold prompt 1.22-1.49x slower, cold decode 1.78-1.89x / total 1.13-1.28x faster, warm 1.21-1.27x / 2.14-2.26x / 1.6-1.7x faster. Qwen3.8 assessment doc; Muse CPU-only smoke.
'''),
    (r'docs/m6_validation.txt', '''

Round 90 (Qwen4 GPU-vs-GPU baseline + single-submit MoE/fused attn + lazy dequant)
- llama b13413 GPU same window: `-ngl 99 -c 512 -t 16 --no-warmup`: req0 wall
  3.252 s (prompt 444.07 ms/tok, decode 140.31 ms/step); req1 wall 1.267 s
  (64.36 / 140.32). User-style `-ngl 42 -lm auto -c 4096 -np 1 -t 8 -tb 16
  -b 2048 -ub 512 -ctk f16 -ctv f16 -fa on -ot "blk.11..40 ffn exps=CPU"` +
  GGML_VK_DISABLE_COOPMAT=1: req0 wall 3.190 s (433.48 / 140.29); req1 wall
  1.276 s (65.84 / 140.14). Both ids ending 524, text `... is not`; no MTP.
- llama CPU-only: t8 68.49/102.94 wall 1.103; t16 66.33/108.34 wall 1.134;
  ids ending 11751.
- MoE fused: one submit (copies + 18 gate/up GEMVs + 9 silu_mul + 9 down
  GEMVs); 72 KiB D2H; cold prompt 473->434, decode 66.2->59.9; warm 312->287 /
  55.4->51.1 ms.
- Attn fused: mhc_stage -> mhc_mix_dev; GDN dedicated gdn_qkv_dev/gdn_ba_dev;
  QSA dev_set slots 0..4; one submit/layer (saves 40 submits/token). Bug: GDN
  qkv/ba first sent to O slots -> wrong logits; fixed. Cold prompt -> 420 ms,
  decode -> 57.3-57.8; warm 272 / 48.0.
- Lazy host dequant: GPU opened before host weights; host dense 4,948 -> 0 MiB;
  load ready 8.9-9.1 s + 0.1 s (was 2.4 s CPU + 8.4 s GPU); cold process wall
  12.35-12.46 s; cache 80 (3,609 MiB) no gain -> 64.
- Final: cold prompt 419.3/420.8/495.3/509.3/512.1 ms (83.9-102.4 ms/tok);
  decode 57.3-57.8 ms/step; total 0.88-0.98 s. Warm prompt 270.6-273.7 ms
  (54.1-54.7 ms/tok); decode 47.9-48.5 ms/step (20.6-20.9 t/s); total
  0.66-0.70 s. Serve 0.936 s cold / 0.675 s warm. Logits 17.591293/16.203793/
  16.121712/15.904129/15.318512; ids 8/8 match llama CPU-only.
- Verdict: faster than llama GPU on all; vs CPU-only cold prompt 1.22-1.49x
  slower, cold decode 1.78-1.89x / total 1.13-1.28x faster, warm 1.21-1.27x /
  2.14-2.26x / 1.6-1.7x faster.
- Tests: workspace green (engine 43 + 7 ignored, gguf 7, model 1, serve 6,
  tokenizer 2); GPU oracle 11.99 s; CPU oracle 45.39 s; serve correct; no
  leftovers.
- Qwen3.8-Flash-Next assessment: docs/QWEN3.8_FLASH_NEXT.md. Muse short smoke:
  prompt 1196.5 ms, gen 2877 ms (359.6 ms/step), text `Paris. The capital of
  Italy is Rome`.
''')]:
    open(path, 'a', encoding='utf-8', newline='').write(txt)

p = r'docs/QWEN4_ORACLE.md'
s = open(p, encoding='utf-8').read()
s += '''
## Round 90: GPU-vs-GPU baseline and single-submit/fused/lazy optimizations
**llama b13413 GPU same-window baseline** (no MTP; MTP is invalid on this
IQ3_XXS model):
- `-ngl 99 -c 512 -t 16 --no-warmup`: req0 wall 3.252 s, prompt 444.07 ms/tok,
  decode 140.31 ms/step; req1 wall 1.267 s, prompt 64.36 ms/tok, decode
  140.32 ms/step; ids `[11751,13,561,6511,314,9338,369,524]`; text
  ` Paris. The capital of France is not`.
- user-style `-ngl 42 -lm auto -c 4096 -np 1 -t 8 -tb 16 -b 2048 -ub 512
  -ctk f16 -ctv f16 -fa on -ot "blk.11..40 ffn exps=CPU"` with
  `GGML_VK_DISABLE_COOPMAT=1`: req0 wall 3.190 s, prompt 433.48 ms/tok, decode
  140.29 ms/step; req1 wall 1.276 s, prompt 65.84 ms/tok, decode 140.14
  ms/step; same ids/text.

**Qwen4 round-90 changes**: MoE one submit (merged cache copies + 18 gate/up
GEMVs + 9 `silu_mul` + 9 down GEMVs; 72 KiB D2H); attention mHC fused into the
GDN layer or QSA input projections in one submit (`mhc_mix_dev`, dedicated GDN
`gdn_qkvz`/`gdn_ba` dev sets, QSA `dev_set`); lazy host dequant (GPU opened
first; host dense 4,948 → 0 MiB; load ~9.1 s); cache 80 tested no gain → 64.

**Qwen4 final (same window)**: cold `run` x5 prompt 419.3 / 420.8 / 495.3 /
509.3 / 512.1 ms (83.9-102.4 ms/tok, median ~495), decode 57.3-57.8 ms/step
(17.3-17.5 t/s), prompt+gen 0.88-0.98 s; bench run0 487.0/499.8 ms prompt,
57.4-59.6 ms/tok; warm bench run1+ prompt 270.6-273.7 ms (54.1-54.7 ms/tok,
18.3-18.5 t/s), decode 47.9-48.5 ms/step (20.6-20.9 t/s), prompt+gen
0.66-0.70 s; serve req0 0.936 s cold / req1 0.675 s warm. Logits 17.591293 /
16.203793 / 16.121712 / 15.904129 / 15.318512; ids
`[11751,13,561,6511,314,9338,369,11751]` 8/8 match llama CPU-only.
- vs llama GPU: colder prompt 4.2-5.3x, warm prompt 1.18-1.22x, decode
  2.4-2.9x, cold total 3.3-3.7x, warm total 1.8-1.9x faster.
- vs llama CPU-only: cold prompt 1.22-1.49x slower; cold decode 1.78-1.89x /
  cold total 1.13-1.28x faster; warm prompt 1.21-1.27x / warm decode
  2.14-2.26x / warm total 1.6-1.7x faster.
'''
open(p, 'w', encoding='utf-8', newline='').write(s)

p = r'docs/QWEN4_BRINGUP_PLAN.md'
s = open(p, encoding='utf-8').read()
old = '**Round 89 progress (GPU router + GPU PLE + pre-warm — objective met):**'
assert old in s
new = '''**Round 90 progress (user 1/2/3): GPU-vs-GPU baselines + fused MoE/attn +
lazy dequant.** llama b13413 GPU `-ngl 99 -t 16` and user-style `-ngl 42 -lm
auto -ot "blk.11..40 exps=CPU"` are equivalent: cold req0 wall 3.19-3.25 s
(prompt 433-444 ms/tok, decode 140.3 ms/step), warm req1 wall 1.27 s (prompt
64.4-65.8, decode 140.1-140.3), ids ending 524 (Vulkan near-tie), text `... is
not`. Qwen4: MoE one submit (merged copies + gate/up + silu_mul + down); attn
mHC+GDN/QSA one submit; lazy host dequant (host dense 0 MiB vs 4,948 MiB; load
~9.1 s); cache 80 no gain. Cold prompt 419-512 ms (median ~495; 83.9-102.4
ms/tok), decode 57.3-57.8 ms/step, total 0.88-0.98 s; warm prompt 270.6-273.7
ms (54.1-54.7 ms/tok), decode 47.9-48.5 ms/step (20.6-20.9 t/s), total 0.66-0.70
s; serve 0.936/0.675 s. **Faster than llama GPU on every metric** (cold prompt
4.2-5.3x, warm prompt 1.18-1.22x, decode 2.4-2.9x, cold total 3.3-3.7x, warm
total 1.8-1.9x). vs best llama CPU-only: cold prompt 1.22-1.49x slower; cold
decode 1.78-1.89x / total 1.13-1.28x faster; warm 1.21-1.27x / 2.14-2.26x /
1.6-1.7x faster. Next: residual-on-GPU/combine, QSA wo chaining, host QSA
attention, MoE reduction on GPU, MTP/prefill batching, cold misses. Qwen3.8:
`docs/QWEN3.8_FLASH_NEXT.md`. Muse: CPU AVX2 smoke 1196.5/359.6 ms.
**Round 89 progress (GPU router + GPU PLE + pre-warm — objective met):**'''
s = s.replace(old, new, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)
print('r90 docs updated')
