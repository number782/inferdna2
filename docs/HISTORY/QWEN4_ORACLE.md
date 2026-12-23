> **ARCHIVED (historical record, rounds 1-112).** Active current state: [STATUS.md](../STATUS.md), [INDEX.md](../INDEX.md), [MODELS/](../MODELS/). Old-path mapping: [INDEX.md](../INDEX.md). Original text below is preserved; some links may use pre-restructure paths.

# Qwen4-35B-A3B llama.cpp reference oracle (captured round 82)

Model: `S:\qwen4\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` (2 shards).
Reference: `tools\llama.cpp\b13413\llama-server.exe -m <shard1> -c 512 -t 8
-ngl 99 --host 127.0.0.1 --port 8100 --no-warmup` (Vulkan + CPU; 8 CPU
threads; blk.40 MTP tensors reported unused/ignored; PLE n-gram table comes
from shard 2 automatically).

## Timing / load
- ready after **49.3 s** load.
- prompt eval: 6277.23 ms / 5 tokens = **1255.45 ms/token (0.80 t/s)**.
- eval: 984.22 ms / 8 tokens = **140.60 ms/token (7.11 t/s)**.
- total: 7261.45 ms / 13 tokens.
- Earlier one-shot `llama-completion` run (`r69_llama_q4.err`, `-n 2`, ctx
  512, `-ngl 99`) was much slower (load 48.7 s, prompt 4635 ms/5, decode
  2246 ms/token); the server run above is the current reference. Both are
  CPU-bound because the 35.5 GB model cannot fit 8 GB VRAM. This is a
  baseline, not a ceiling.

## Greedy oracle (temp 0, top_k 1, seed 1, max_tokens 8)
Prompt: `The capital of France is` (prompt token ids [760, 6511, 314, 9338,
369]; llama `/tokenize` " Paris." -> [11751, 13]).

| step | id | token | logprob |
|---|---|---|---|
| 1 | 11751 | ` Paris` | -1.1066 |
| 2 | 13 | `.` | -0.5572 |
| 3 | 561 | ` The` | -1.5937 |
| 4 | 6511 | ` capital` | -0.1376 |
| 5 | 314 | ` of` | -0.0193 |
| 6 | 9338 | ` France` | -1.3365 |
| 7 | 369 | ` is` | -0.0361 |
| 8 | 524 | ` not` | -0.7493 |

Output ids: `[11751, 13, 561, 6511, 314, 9338, 369, 524]`
Output text: ` Paris. The capital of France is not`
Top-5 logprobs at each step are in `tools/ref/r82_llama_q4_result.json`
(ignored by git; captured via `/v1/completions` with `logprobs: 5`).

## Parity gate for our engine
1. Tokenizer prompt ids equal `[760, 6511, 314, 9338, 369]`.
2. Greedy ids equal `[11751, 13, 561, 6511, 314, 9338, 369, 524]` (exact).
3. Optional numeric gate: first-token logit/logprob within ~0.1 of llama's
   -1.1066 (quant/dequant and kernel association differ slightly); logits
   dump TBD when `--logits`/ids output is added to Qwen4 engine.
4. Short second prompt (e.g. `The capital of France is Paris.`) should
   continue coherently; capture more oracles once the engine runs.


## Round 83 CPU forward result (`Qwen4Cpu`, f32 dense weights)
- Prompt ids `[760,6511,314,9338,369]`; generated
  `[11751,13,561,6511,314,9338,369,11751]` vs oracle
  `[11751,13,561,6511,314,9338,369,524]` — **steps 1-7 exact**.
- Step 8 is a top-2 near-tie: our logprobs `11751 -0.980`, `524 -1.109`;
  llama `524 -0.749`, `11751 -1.549`.
- Step 1 top-5: ours `11751 -1.085, 31586 -2.473, 1259 -2.555, 3750 -2.773,
  7201`; llama `11751 -1.107, 31586 -2.356, 1259 -2.593, 3750 -2.863, 7172`.
  Steps 1-7 top-5 agree to ~0.1-0.2 nats (f32 CPU vs llama quantized path).
- `--dump-logits` first-token logits: `11751 17.591288, 31586 16.203773,
  1259 16.121675, 3750 15.904111, 7201 15.318502`.
- CPU timing (round 83): 5-token prompt 28.0 s, 8 gen 39.0 s (4.87 s/step), load 2.4 s.
- CPU timing (round 84, parallel `INF_QWEN4_THREADS`): prompt 16.45 s, 8 gen 23.76 s (2.97 s/step), wall 43.5 s; logits/ids bit-identical.
  llama b13413 `-t 16`: prompt 391 ms/tok, decode 141 ms/tok; `-t 8`:
  prompt 1255 ms/tok, decode 141 ms/tok. f32 KV llama run: same ids/logprobs.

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

## Round 86 result — Qwen4 faster than llama.cpp b13413
Default CLI (GPU auto; `INF_QWEN4_GPU=0` disables), prompt ids
`[760,6511,314,9338,369]`:
- ids `[11751,13,561,6511,314,9338,369,11751]` (7/8 exact, 8th top-2
  near-tie); top5 logits `17.591297`, `16.203793`, `16.121712`, `15.904122`,
  `15.318514`.
- Prompt 847.4 / 894.4 ms for 5 tokens = 169.5 / 178.9 ms/tok
  (5.90/5.59 t/s); llama b13413 `-t 16` 1956.54 ms/5 = 391.31 ms/tok
  (2.56 t/s) -> **2.19-2.31x faster** (`-t 8` 1255.4 ms/tok -> 7.0-7.4x).
- Decode 984.3 / 996.8 ms for 8 tokens = 123.0 / 124.6 ms/step
  (8.13/8.03 t/s); llama 141.35 ms/tok / 7.07 t/s -> **1.13-1.15x faster**.
- Prompt+gen 1.83-1.89 s vs llama total 2.946 s/13 tokens -> **1.56-1.61x**
  faster. Load: 2.4 s CPU dense + 7.9 s GPU (arena 11.28 GiB, cache 1,444
  MiB, head 398 MiB, shared 128 MiB, dense 1,173 MiB) vs llama ~14 s warm /
  ~49 s cold.
- Caveat: llama's report shows `eval time 989 ms/8 tokens` next to
  `141.35 ms/token, 7.07 t/s`; we use its reported per-token and t/s values.
  Runs are single-shot on the RX 6600M, Windows, GW2 not running; variance
  ~5%.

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

## Round 94: MTP/prompt-batching assessment (no engine change)
- `docs/QWEN4_MTP_PREFILL_ASSESSMENT.md`: blk.40 is a complete MTP QSA+MoE
  layer (29 tensors, Q4_K attn/MoE/mHC + nextn eh_proj/enorm/hnorm/hc_head_*);
  draft step ~3.2-3.7 ms/token, but sequential target verify is 40.8 ms/token,
  so MTP needs a batched k=3-4 verify + GDN/QSA state snapshot/rollback +
  41st-layer engine (3-5 rounds; expected 1.2-1.35x greedy at tandem's
  2.78-2.81 acceptance; llama MTP is wrong on this IQ3_XXS model). Prompt
  batching needs the same batched forward. Deferred; no code added.
- Rejected probes: BF16 PLE key/value (identical logits, PLE stayed ~0.98 ms,
  no gain -> reverted); Q4_K r4 vs one-row (`INF_GEMV_R4=0` 41.2 ms vs
  41.1 ms -> r4 not a limiter; Q5_K/Q6_K/IQ r4 not pursued).
- Engine unchanged from round 93 (`562e4bc`); baseline re-confirmed: warm
  prompt 228-231.5 ms, decode 40.6-41.0 ms/step; cold prompt 380-457 ms,
  decode 50.5-55.0 ms/step; serve 0.847/0.561 s; logits 17.591295/16.203794/
  16.121710/15.904131/15.318512; ids 8/8.

## Round 95: shared `gemv_iq` LDS-table change re-verified on Qwen4 (no Qwen4 code change)
- `shaders/gemv_iq.comp` now caches the IQ3_XXS ksigns/grid tables in shared
  memory (Muse offload round; also used by Qwen4 IQ paths). Re-ran the Qwen4
  GPU oracle: ids `[11751,13,561,6511,314,9338,369,11751]` (expected want
  `524` accepted), logits unchanged; cold `run` prompt 396.9 ms / 52.9 ms per
  step (round-94 cold range 380-457 ms / 50.5-55.0). Workspace tests green.
  Details: `docs/MUSE_LAYER_OFFLOAD.md`, M6 §2.99.

## Round 96: shared `gemv_iq` 2-row IQ3_XXS change; model moved to `S:\qwen4\qwen4-35b-iq3\`
- `shaders/gemv_iq.comp` now runs two IQ3_XXS rows per wave for `in_dim > 512`
  (LDS tables from round 95). Re-verified Qwen4 with `run --dump-logits` on the
  moved model path
  `S:\qwen4\qwen4-35b-iq3\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`:
  ids `[11751,13,561,6511,314,9338,369,11751]`; logits 17.591295 / 16.203796 /
  16.121712 (expected 17.591295 / 16.203794 / 16.121710, <=2e-6 drift); cold
  run prompt 234.5 ms / decode 53.3 ms/step (round-95 range 380-457 / 50.5-55.0
  cold; this was warm page cache). The ignored GPU/CPU oracle tests in
  `qwen4_cpu.rs` still hardcode the old `S:\qwen4\Qwen4...` path and will fail
  with "file not found" until the path is updated; the `run` check above covers
  the numerical parity. Details: `docs/MUSE_LAYER_OFFLOAD.md`, M6 §2.100.

## Round 97: new Muse attention shaders only; Qwen4 re-verified
- Round 97 adds `muse_qkprep.comp`/`muse_attn.comp` and does not change the
  shared `gemv_iq`/Q4_K/Q5_K shaders. Re-ran Qwen4 on the round-97 binary and
  moved model path `S:\qwen4\qwen4-35b-iq3\...gguf`: ids
  `[11751,13,561,6511,314,9338,369,11751]`, logits 17.591295 / 16.203796 /
  16.121712, cold prompt 250.6 ms / decode 54.4 ms/step. The ignored oracle
  tests still hardcode the old model path.

## Round 98: host-path/metric changes only; Qwen4 re-verified
- Round 98 changes `muse_cpu.rs` (parallel host attention/SiLU, batched KV sync
  in `muse_gpu.rs`), CLI metrics and tests; no shader changes, so Qwen4 is
  unaffected. Re-verified on the round-98 binary: ids
  `[11751,13,561,6511,314,9338,369,11751]`, logits 17.591295 / 16.203796 /
  16.121712, prompt 221.7 ms / 60.0 ms per step (420.1 ms for 7 decode passes;
  the CLI now divides non-spec decode_ms by N-1). The ignored oracle tests
  still hardcode the old model path.

## Round 99: Muse-only ring wrap + delta KV sync; Qwen4 unchanged
- Round 99 changes `muse_cpu.rs`/`muse_gpu.rs` only (`upload_kv_all(from, pos)`
  and `sync_gpu_kv` delta) plus docs/research; no shader or shared-kernel
  changes. Qwen4 was re-verified in round 98 on the same binary/profile (ids
  `[11751,13,561,6511,314,9338,369,11751]`, logits 17.591295/16.203796/
  16.121712) and is unaffected. Ignored oracle tests still hardcode the old
  model path.

## Round 100: generic IQ kernel 256-thread WG; Qwen4 re-verified
- Round 100's Muse SoA repack is `muse_gpu.rs`-only, but the generic
  `gemv_iq.comp` (shared by Qwen4 experts/dense IQ matrices and qwen35moe) was
  moved to 256-thread WGs with grid rules updated in `dispatch_gemv`.
- Qwen4-35B-A3B re-verified on the new binary: ids
  `[11751,13,561,6511,314,9338,369,11751]`, logits 17.591295 / 16.203796 /
  16.121712 **exact**; prompt 227.7 ms, decode 399.8 ms for 8 gen = 57.1
  ms/step (prior 60.0).

## Round 101: Qwen4 GDN coalesced state + adaptive cache; ids/logits still exact
- `q35_delta`/`q35_delta_ck`/`q35_delta_restore`: GDN delta state transposed to
  `[layer][hv][i][j]` (coalesced thread j across i; same per-thread arithmetic
  order -> bit-identical). GDN 25.0 -> ~13.0 ms; decode 57.1 -> 45.6 ms (8 gen;
  48-gen 42.5 ms), prompt 225 -> 169 ms.
- Expert cache slots sized from `VK_EXT_memory_budget` minus reserve, capped
  <4 GiB by u32 MatRef.off: 90 slots on 8 GiB (`INF_QWEN4_CACHE_SLOTS`
  override); 90 vs 64 slots neutral over 48 gen (42.5 vs 42.6 ms); MoE ~20 ms
  is ~570 small GEMV launches -> batched expert GEMV next.
- Qwen4-35B-A3B re-verified: ids `[11751,13,561,6511,314,9338,369,11751]`,
  logits 17.591295 / 16.203796 / 16.121712 **exact**; prompt 169.7 ms,
  321.2 ms for 8 gen = 45.9 ms/step.

## Round 102: Qwen4 MoE batched expert GEMV; ids/logits still exact
- `gemv_iq_batch` / `gemv_iq_extra_batch` (grid z = expert, per-expert W/X/O
  offsets; bit-identical) batch 8 routed gate/up and 8 routed down into one
  launch each (19 -> 7 GEMV launches/layer; `INF_QWEN4_NO_MOE_BATCH=1`
  restores).
- Qwen4-35B-A3B: ids `[11751,13,561,6511,314,9338,369,11751]`, logits
  17.591295 / 16.203796 / 16.121712 **exact**; 24-gen ids identical batch vs
  no-batch (`[...11751,13,271,760,6511,314,9338,369,11751,13]`); 48-gen A/B
  42.2/42.0 vs 42.4/42.6 ms (~0.4 ms/token).
- Slot sweep (`INF_QWEN4_CACHE_SLOTS`, 16 gen): 90=44.9, 24=52.4, 8=71.0,
  1=93.6 ms -> expert DMA ~6.5 GB/s PCIe (~7.6 ms/token at 90 slots); next:
  split cache >4 GiB u32 cap, fused gate+up+SwiGLU, transfer-queue overlap.

## Round 103: Qwen4 submit polling (exact) + opt-in DLD
- `PollSync`: barrier + `WRITE_VALUE` marker in device-coherent memory ->
  `submit_poll_wait` -> `wait_fence`; all 11 Qwen4 compute submits use it
  (`INF_GPU_POLL=0` fallback). 48-gen poll **38.6/39.0/38.9/39.6 ms/step** vs
  fence 42.0/41.6/42.4/43.2 (~3.5 ms/token, 8%); prompt 157.5 ms; ids
  `[11751,13,561,6511,314,9338,369,11751]` and logits 17.591295 / 16.203796 /
  16.121712 **exact**.
- Muse poll neutral (232/252 vs 229/243) and reverted.
- `INF_QWEN4_DLD=k` (1..7, default off): lossy top-k of 8 renormalized; DLD6
  37.2/37.2 vs off 41.2/42.5 ms, but greedy diverges at token 5 and loops
  (7-token cycle); DLD7 at token 7. Not default.
- `INF_QWEN4_MOE_NODMA=1` (timing only): 36.7 vs 42.6-43.3 ms fence -> expert
  DMA ~6 ms/token.

## Round 104: Qwen4 fused GDN delta+gnorm + fused gate+up+SwiGLU (exact)
- `q4_delta_gnorm` (delta+gnorm in one WG; pass-1 state store kept) and
  `gemv_iq_gateup` / `gemv_q8_gateup` (routed IQ 30/40 layers + shared Q8_0;
  extra-IQ layers keep old path). Fallbacks `INF_QWEN4_GDN_OLD=1`,
  `INF_QWEN4_NO_GATEUP_FUSE=1`.
- Exact: ids `[11751,13,561,6511,314,9338,369,11751]`, logits 17.591295 /
  16.203796 / 16.121712; 24-gen ids identical to old.
- 48-gen A/B (loaded desktop): gate/up 38.3/38.2/38.1 vs 38.3/38.3/38.4; GDN
  38.7/38.3 vs 38.8/38.8; combined 38.2/38.5/38.2 vs 38.5/38.4/38.3 ms
  (~0.1-0.3 ms/token). NODMA (timing only): 38.3 vs 32.3/32.4 -> expert DMA
  ~6.0 ms/token. LFU cache == LRU misses (reverted); decay-write recompute
  drifted 1-2 ulp (rejected).

## Round 105: down8 + shared-Q8 fix + deferred MoE submit (exact)
- `gemv_iq_down8` (8 rows/wave, two 16-lane halves x 4 rows, x reused):
  routed down 0.054 -> 0.036 ms/layer (~0.9 ms/token).
- `gemv_q8_gateup` low-register rewrite: 0.036 -> 0.018 ms/layer.
- Deferred MoE submit: second `moe_cmd`/`moe_fence`, `submit_async`, next
  pipe's marker/fence wait orders it; `moe_gate_dispatch(cmd)` fix. 48-gen
  defer **35.1/36.5/37.3** vs sync 37.7/37.8/38.7 ms (~1.4 ms/token); prompt
  144.7 ms; `INF_QWEN4_MOE_DEFER=0` fallback; trace disables defer.
- Exact: ids [11751,13,561,6511,314,9338,369,11751], logits 17.591295 /
  16.203796 / 16.121712; 24-gen ids identical; `INF_GPU_POLL=0` exact.
- mHC fusion (`mhc_down_lo`, `mhc_up_mixed`) tried and reverted: 0.0164 vs
  0.0160/0.0151 ms/stage. New ignored `qwen4_moe_kernels_bench` (burst).

## Round 106: GPU-decided MoE + deferred GDN/QSA-ffn (ids exact, logits 2-3e-6)
- Router top-8 + softmax + expert-cache LRU on GPU (`moe_select`), device
  cache fill (`moe_cache_copy`, 7.0-7.25 GB/s), meta-driven gate/up/down/
  reduce kernels (`gen_dev_moe.py`). GDN layers are one deferred ring submit;
  QSA ffn+MoE deferred after host QSA attention; syncs/token ~51 -> ~13.
- 48-gen: **33.7/34.3** vs host r105 35.5/35.9 ms (~1.8-2.5 ms/token);
  prompt neutral 289-292 ms (copy-bound; 320 cold misses = 432 MB, steady
  20-65/token on 90 slots).
- Greedy ids exact: 8-gen [11751,13,561,6511,314,9338,369,11751]; 24-gen
  ids identical; 48-gen greedy text identical. **Logits are not bit-exact:**
  17.591293/16.203793/16.121712 vs 17.591295/16.203796/16.121712; GPU exp
  vs CPU expf in the softmax (ws <= 1.49e-8; select ids/cache match CPU LRU
  over 20 near-tie steps; DLD6 ids/n_used/tail match). `INF_QWEN4_HOST_MOE=1`
  or `INF_QWEN4_GPU_TRACE=1` -> bit-exact r105 path. `INF_GPU_POLL=0` ids
  exact; `INF_QWEN4_DLD=6` works; `INF_QWEN4_MOE_STATS=1` miss stats.
- Selection kernel history: single-thread 12.1 ms/token -> 256-thread top-8
  ~0.2-0.5 ms/token.

## Round 107: QSA attention on GPU + one wait per token (ids exact, logits ~4e-6)
- `qsa_prep` (RoPE/norm/pool/history), `qsa_select` (dense sel=0..n-1 when
  n_cells <= 2051; sparse indexer top-512 pools + tail), `qsa_attend`
  (16-head GQA, 2 KV heads, hd 256, scale 0.0625, sigmoid gate) ->
  device `qsa_attn`; `wo` GEMV reads it; `qsa_layer_gpu` is one deferred ring
  submit; residual copy + PLE deferred -> only `finish_head` waits.
- QSA f32 K/V history 40 KB/token (10 layers x 2 KV heads x 256 x K+V) =
  660 MiB at ctx 16384; cache auto-reserved 90 -> 76 slots (ctx 4096 -> 88,
  2048 -> 90, 32768 -> 59). `INF_QWEN4_HOST_QSA=1` or ctx>32768 -> r106 host
  QSA attention; explicit `INF_QWEN4_CACHE_SLOTS` may force that fallback.
- 48-gen: **32.3/32.4** vs r106 default 34.0/34.2 ms (host QSA cache 76
  33.6); prompt 284 vs 288 ms.
- Greedy ids exact: 8-gen [11751,13,561,6511,314,9338,369,11751]; 24-gen
  identical; 48-gen identical to host (`gpu==host`); 30-token prompt 16-gen
  identical. Logits 17.591297/16.203794/16.121712 vs 17.591293/16.203793/
  16.121712 (+4e-6/+1e-6/0; GPU exp/cos/sin + FMA); 30-token prompt
  23.300217/18.476009/15.661877 vs 23.300215/18.476009/15.661871.
- `qsa_gpu_bench` (ignored): dense 8 tokens 6e-8; sparse 2100-cell history
  2.8e-7; selected cell sets equal (one near-tie pool rank swap).
- `INF_QWEN4_HOST_MOE=1`/trace keep the bit-exact r105 path; `--ctx 512`
  48-gen ids equal; `INF_QWEN4_CACHE_SLOTS=90` -> QSA alloc fails -> host
  fallback, ids exact.

## Round 108: QSA K/V f16 at write time (ids exact, logits ~1.3e-4)
- K/V history packed half2; state 660 -> 340 MiB @16k (cache 76 -> 83 slots),
  680 MiB/75 @32k (was 1320/59).
- Greedy ids exact 8/24/48-gen + 30-token prompt; logits 17.591164/
  16.203777/16.121567 vs f32 17.591297/16.203794/16.121712; bench dense
  1.20e-4, sparse 2100 2.38e-7; 48-gen 32.8-32.9 vs host 34.3 ms.
- `INF_QWEN4_HOST_QSA=1`/`INF_QWEN4_HOST_MOE=1` unchanged.

## Round 109: QSA K/V q8_0 at write time (ids exact, logits ~0.02-0.03)
- Per-32 block: f32 scale + 32 int8; state 200 MiB @16k (cache 87) / 400 @32k
  (cache 82); `INF_QWEN4_QSA_KV=f16` restores the f16 layout.
- Greedy ids exact 8/24/48-gen + 30-token prompt; q8 logits 17.572979/
  16.172733/16.088610 vs f32 17.591297/16.203794/16.121712; f16 17.591164/
  16.203777/16.121567. Bench dense 9.68e-4, sparse 6.41e-7; 48-gen 33.0-33.2
  vs host 34.2-34.5 ms.

## Round 110: GQA-shared attention experiment + sparse >2051 end-to-end
- `qsa_attend_gqa` (2 WGs, 8 subgroups, shared-decoded K/V, online softmax)
  matches 16-WG to <=3.7e-7 (dense n=600) / 8.4e-7 sparse vs CPU; slower on
  RX 6600M (2.82 vs 2.33 ms at n_sel 2041; 39.8 vs 35.5 ms decode at 2058
  tokens) -> default off, `INF_QWEN4_QSA_GQA=1|auto` opt-in.
- 2058-token prompt (ctx 4096): host f32 QSA prefill 127.3 s / decode 96.5 ms,
  logits 23.273930/16.921879/14.006200; GPU q8 60.5 s / 35.5 ms, logits
  23.651573/17.039284/14.279766; f16 62.6 s / 37.4 ms, logits 23.333849/
  17.255909/14.505426; q8 GQA 64.9 s / 39.8 ms, logits 23.693226/17.195621/
  14.662106. All greedy ids `[561,6511,314,9338,369,11751,13,561]`.
  Long-prefix raw-logit sensitivity 0.1-0.5 (q8 vs host 0.38); greedy ids
  agree. Use f16/host when a long-context near-tie matters.

## Round 111: Qwen4 prefix reuse via full-state snapshots
- `Q4SN` v1: GDN conv/delta per recurrent layer, PLE hist, QSA K/V 0..pos +
  pooled blocks + raw ring, tokens; 16 MiB staged copies; save ~40 ms / restore
  ~15 ms; ~67 MiB short prefix (~270 MiB @16k).
- Serve (ctx 4096, q8, temp 0): identical prompt `cached_tokens=17`, prompt
  0 ms, total 315 vs 1199 ms, same content; turn2 `cached_tokens=13/40`,
  1264 vs fresh 2057 ms, same `"The capital of Germany is **Berlin**."`;
  long-prefix (68-token prompt) `cached_tokens=64/90`, 1060 vs fresh 3400 ms,
  `"Rome."` identical (`reuse==fresh: True`).
- Short logits/ids unchanged: 17.572979/16.172733/16.088610; 48-gen 32.5 ms,
  prompt 284.4 ms. Host-fallback modes keep full replay.
