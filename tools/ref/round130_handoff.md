# Round 130 handoff — batched Qwen4 prefill e2e, Qwen3 cache tuning, `n` choices, femto GPU forward

Follow-up to round 129 (`4533a31`). Headline: **Qwen4 batched prefill now runs
end-to-end** (env-gated, −7–8 % at 2058/4096, identical greedy outputs),
**Qwen3-30B cache capacity tuned** (6144 MiB / 69–70 slots: −3–4 % step),
**OpenAI `n` choices** landed for chat/completions, and **femto now has a full
GPU forward prototype** (matches CPU logits/argmax/greedy; ~5× in-run CPU;
not wired). Four parallel workstreams; all suite green.

## 1. Batched Qwen4 prefill — e2e partial path (`batch-e2e`, task-12)

Report: [qwen4_batch_e2e_r130.md](qwen4_batch_e2e_r130.md) (copy of
`scan_work/r130_batch_e2e_report.md`). Files: `qwen4_gpu.rs` (+~580),
`qwen4_cpu.rs` (+~199). Default **OFF**: `INF_QWEN4_BATCH=1` enables;
`=0`/unset = token path unchanged. `INF_QWEN4_BATCH_DEBUG=1` logs eligibility.

**What runs:** `INF_QWEN4_BATCH=1` switches `Qwen4Cpu::prefill` /
`prefill_with_snapshots` to a layer-major B=16 path (remainder m<16 same path;
snapshot boundaries clamp chunks and are captured exactly; snapshot/restore
correctness exercised by periodic snapshots in every CLI A/B, no separate
restore test). `Qwen4Gpu` gains `batch_res[16]` per-row device residuals +
staging, `batch_write_residuals`, `batch_copy_in/out`, `batch_pre_transfer/
post_transfer`, `batch_copy_slice`, `record_batch_proj`, `batch_proj_supported`.
Per chunk: compute per-row initial residuals (token embeddings replicated over
4 mHC streams), stage, append tokens, then **one ring command buffer per
layer** with all rows:
- **GDN layers (30):** batched **`attn_qkv_gate`** (2048→12288) and **`ssm_out`**
  (4096→2048) GEMMs via `record_batch_proj` (round-129 `batch_x`/`batch_o`);
  per-row inside the same cmd: mHC read, `beta_alpha` BF16 GEMV, `q35_conv`,
  `q4_delta_gnorm`, router GEMV, `record_moe_gpu`, combines, residual copies.
- **QSA layers (10):** per-row (mHC, 5 projections, `record_qsa_attn`, wo,
  combine, FFN mHC, router, MoE, combine) — same as token path, layer-major.
- **PLE layer (1):** per-row `ple_batch_row` (host `ple_embedding` + existing
  `ple_pipe`; 2 transfer submits/row).
- Final row of the final chunk skips its MoE combine + copy-out so
  `finish_head` combines pending `moe_out_dev`/`mhc_inj`, exactly like the token
  path. GDN conv/delta, QSA K/V+pool, PLE history, expert cache, tokens advance
  in token order.
- **Eligibility:** GPU MoE + GPU QSA (after `prepare_qsa`) + `ple_ready` +
  exactly one PLE layer + `!trace` + prompt fits ctx; else silently token path.

**Greedy A/B (`--temp 0 --max-new 2`, identical outputs both sides):**

| prompt | ctx | token prefill | batch prefill | Δ | wall |
|---|---:|---:|---:|---:|---:|
| 32 ids (`r130_ids32`) | 4128 | 1,127.7 ms | 1,062.7 ms | **−5.8 %** | 12.01→12.00 s |
| 2058 (`prefill2058`) | 4096 | 50,600.1 ms (40.7 tok/s) | 46,631.7 ms (44.1 tok/s) | **−7.8 %** | 62.15→58.02 s (−6.6 %) |
| 4096 (`prefill4096`) | 8192 | 103,975.5 ms (39.4 tok/s) | 96,628.3 ms (42.4 tok/s) | **−7.1 %** | 116.03→108.03 s (−6.9 %) |

Outputs: `" Paris."`, `" The capital"`, `" is Paris"` — equal token-path vs
batch. 2058 repeats: batch 46.63–46.71 s vs token 50.60–51.47 s (one loaded
token run 53.49 s). Decode unaffected (28.9–29.0 / 29.0–29.5 / 30.0–30.4 ms).
4096 needs `--ctx` > prompt (`--ctx 8192` both sides; `--ctx 4096` errors).

**Negative result — batched mHC reverted:** `batch_mhc_read` (batched down/up
Q8_0 GEMMs, per-row norm/lo/mixed) was numerically correct after a residual
fix but **slower**: 32 ids 1,134.9→1,278.4 ms (+12.6 %); 2058 token 53,489.8→
62,366.8 ms (**+15.7 %**; wall 64.07→74.11 s). Cause: per-row 32 KB
host-visible↔device copies + transfer↔compute barriers (2 reads/layer × 16
rows) and low-occupancy down GEMM (5 WGs) outweigh GEMM savings. Reverted;
`batch_xn`/`batch_lo` remain allocated unused for a future true batched
norm/lo/mixed shader.

**Remaining gaps:** mHC (40×2), QSA 5 projections+wo (10), router F32 (40),
shared expert gate/up/down (40), `beta_alpha` (30) still per row; routed MoE +
QSA attention per row (no grouped/async MoE); PLE host syncs. Next slice: QSA
projection batching + true batched mHC + router/shared expert (est. +10–20 %
more); target 12–20 s needs grouped MoE. Default stays off pending that; safe
as opt-in now.

## 2. Qwen3-30B cache/hot-set tuning (`prefetch-tune`, task-13)

Report: [qwen3_cache_tune_r130.md](qwen3_cache_tune_r130.md) (copy of
`scan_work/tune13/REPORT.md`); raw data `scan_work/tune13/`. Code: **only**
`moe.rs` (+29/−4): `INF_MOE_CACHE_FIT` opt-in auto-fit, default **off**
(`0/off/false/no` disables); unset = unchanged path.

**Verdict: cache capacity is the lever; hot-set/protect/preload/prefill-scoring
policy changes are not.**

| window (quiet) | 24-gen 5632/65 sl | 24-gen 6144/69 sl | 128-gen 5632/65 sl | 128-gen 6144/69–70 sl |
|---|---:|---:|---:|---:|
| decode ms/step | 36.20 [36.1–36.3] | **34.75 [34.5–35.0]** | 31.30 [31.2–31.5] | **30.4 [30.2–30.5]** |
| decode misses/tok | 40.87 | **36.00** (−4.87) | 18.90 | **14.64** (70) / 15.46 (69) |
| hit % (decode) | 89.36 | 90.62 | 95.08 | 96.19 (70) / 95.97 (69) |
| upload MB/run | 2671.5 | 2333.2 | 5245.5 | 4111.8 (70) / 4332.1 (69) |
| generated ids | = r126 24 ids | identical | base | identical |

24-gen: −4.87 misses/tok, −1.2…−1.8 ms/step (−4.0 %); 128-gen: −4.26 misses/tok,
~−0.9 ms/step (−2.8 %). Baseline reproduction (29-token prompt, `--raw --ctx
256 --temp 0 --token-ids`): 24-gen 36.1–36.3 ms/step / 40.87 / 87.1 % hit; 24 ids
= r126. Recommended config: **`--expert-cache-mib 6144`** (fits 69–70 slots;
70 ceiling, 71 fails; budget-dependent 6144→69 at 6.74 GiB, →70 at 6.82–6.85;
6400/6656 same 70) or `INF_MOE_CACHE_FIT=1` (equivalent, but overshoots hint →
4 failed alloc attempts ≈0.8 s load vs 1–2 ≈0.3 s for 6144).

Sweeps: cache 4096→47 sl 43.5 ms/70.5 misses; 4608→53 40.6/58.1; 5250→61
37.7/46.4; 5632→65 36.2/40.9; 6144→69 34.75/36.0 (128-gen 47 sl 38.0/45.7; 53
34.8/33.1; 61 32.1/22.2; 65 31.3/18.9; 69–70 30.4/14.6–15.5). Protect: default
`slots/8`=8 near-optimal (14.64); p0/p2/p4 −0.2…−0.4 misses (no time gain); ≥12
degrades; all-protected 30.71 misses +6.7 ms and flips ids. Preload/profile full
best overall (prefill 643–665 ms); no-profile / partial cuts decode misses
slightly but +0.43 s prefill / +3–4 GB upload, no decode win. CPU-share
irrelevant (`--cpu-share 4` logs "no Q4_K/Q6_K expert layers"; IQ3 unsupported).
Offline simulator validated exactly on 14 traces; prefill-scoring tweaks save
only 0.15–0.5 misses/tok (≈0.14–0.24 ms; inside noise, changes hot semantics) →
not implemented. At 70 slots, 64 % of misses are cold experts (profile rank ≥70)
+ 7.4 % repeat; static oracle holding 70 most-used still 4.37 misses/tok.

**Caveats:** one-shot wall is ~+0.4–0.9 s worse at 6144 (load walk-down > gen
saving for 24–128 gen; 24-gen wall 10.0–10.1→10.5–10.6 s; 128-gen 13.1–13.4→
13.4–13.7 s). Gains pay off in sustained decode / serve reuse. Greedy parity:
same-config repeats bit-identical (0 route diffs); different slot layouts can
flip near-tie top-k and one near-tie argmax at token 102 in 5/43 128-gen runs
(all in non-recommended configs: protect=70 ×2, preload 0/16, 61-slot 5250);
all 18 24-gen runs and all 38 other 128-gen runs, including every recommended
config run, matched baseline ids. **Not default-on** (untested Q4_K_M/ERNIE;
leaves 0.02–0.07 GiB free VRAM; auto-fit overshoot load cost). Recommendation:
use `--expert-cache-mib 6144` in Qwen3-30B commands (zero code risk); keep
`INF_MOE_CACHE_FIT=1` as no-flag opt-in.

## 3. OpenAI `n` choices (lead, `server.rs`, +220/−104)

Non-streaming `/v1/chat/completions` and `/v1/completions` accept `n` in
`1..=8` (default 1): returns `choices` `index` `0..n-1`, each with own
`message`/`text`, `logprobs`, `finish_reason`. Choices generated sequentially
from the same prompt (prefix cache reused); `temperature > 0` seeds choices
`seed`, `seed+1`, …; temp 0 yields identical choices. Tools/JSON-constrained/
`logit_bias` per choice. `usage`: `prompt_tokens` once, `completion_tokens`
summed, `total_tokens = prompt + sum`, `cached_tokens` from first choice.
`n>1` + `stream:true` → **400**; invalid `n` (0, >8, non-integer, string,
bool) → 400. `n=1` output unchanged.
Unit test `parse_n_accepts_and_validates`; serve **55 tests**. Live Qwen3-0.6B
(`scan_work/r130_n_live.py`, `r130_n_live.log`, `r130_n_run.log`): chat n=2
indices 0/1 (`['Red','Red']`; usage 21 prompt + 2 completion; 2nd choice 20
cached); chat n=2+logprobs (`'Yes.'` / `'Yes, I agree'`, per-choice logprobs
2/4, usage 15+3+... 6 completion); completions n=2 (`' Paris. The capital of
the United States'` both; 16 completion; 5 prompt); n=1 single; stream+n 400
both endpoints; invalid n 400s. **Not supported:** `n>1` with streaming
(400); non-streaming only.

## 4. Femto GPU forward prototype (`femto-wire`, task-14)

Files: `crates/inferdna2-engine/src/femto_gpu.rs` (+2893/−57), 12 new
`shaders/femto_{clip,shortconv,mix,attn,situ,axpy,gate,softcap,ctrl_apply,router,q3k_gemv,q3k_row}.comp`
(reusing `ptq1_0_gemv`, `fwht32`, `fwht_block`, `rmsnorm`, `gemv_f32`,
`gemv_bf16`, `add_inplace`, `zero_f32`). No edits to femto_cpu/lib/serve.
`FemtoGpuForward` runs a complete femto-mini token forward on RX 6600M:
embedding (Q3_K row dequant + inverse FWHT + norm) → prelude → loop core ×3
(depth mix, loop-control MLPs, shortconv, GQA attention with relative
bias/sink/clips/SWA, output gate, folded output proj, post-conv, router top-8)
→ postlude → MoE (8 expert PTQ1_0 GEMV + SiTU + FWHT32 fold, weighted
accumulate) → depth mix → output norm + folded 200058-row Q3_K head + softcap.
All 48 slot visits on GPU; per-slot K/V history + shortconv state in device
buffers; only 16-word router result read back; 8 routed expert slices
(13.9 MB) streamed from mmap per visit; dense Q3_K/F32/BF16 (826 MB) uploaded
once (3 offset-addressed buffers + 12 cached fold/sign buffers).

**Validation** (`gpu_femto_forward_matches_cpu`, prompt "The capital of France
is" + 3 greedy steps): full 200058 post-softcap logits vs CPU worst **max_abs
4.86e-5**, max_rel 1.8e-6, Pearson **r=1.00000000**; argmax equal every step;
greedy ids `[152717, 13, 68014]` = oracle-validated CPU greedy; `reset()`
first-token logits bit-exact (`0.000e0`). **Bench:** CPU 1442 ms/tok vs GPU
**287 ms/tok (~5.0×)**; bench mean ~294–344 ms (269–389 range, ctx 32); trace:
0.0–0.1 ms record, 0.5–0.9 phase-1 GPU, 0.4–0.5 router readback, **4.5–6.5 ms
expert-slice upload (dominant)**, 0.6 phase-2 (`INF_FEMTO_GPU_TRACE=1`).
Ops vs CPU: RMSNorm 3.8e-6/7.2e-7; clip Q/R/K bit-exact (V 3.6e-7); shortconv
static 4.8e-7 / dynamic 7.2e-7 + state bit-exact; depth mix 5.4e-7; attention
2.4e-7; SiTU 6.0e-7; axpy bit-exact; gate 6.0e-8; softcap 1.3e-6; router ids
exact/weights 1.2e-7; gemv_f32 2.7e-6; gemv_bf16 1.4e-6; Q3_K GEMV 4.1e-6 (head
rows 1.1e-6); embedding row dequant+inverse FWHT bit-exact/norm 2.3e-5;
control MLP 3.3e-6; offset push constants covered; round-126 tests pass.
**Tests:** all 7 ignored `femto_gpu::tests` pass (`--ignored --nocapture`,
15.25 s): existing 4 + `gpu_femto_ops_matches_cpu`, `gpu_femto_forward_matches_cpu`,
`gpu_femto_forward_bench`. Engine ignored count 20→23 from the 3 new ignored
tests (2 bench/oracle-style + ops; all ignored so default suite unaffected).
**Not wired:** no Runner/serve/snapshots/bench, no batched prefill, no "Hello"
16/16 oracle run; K/V capacity fixed at open (25 MB at ctx 64); full-attention
tile caps `pos+1 ≤ 4096`; expert upload dominates (~287 ms/tok now; ~40–60 ms
projected with a cache/pool). Logs `r130_femto_all.log`,
`r130_femto_fwd_bench.log`, `r130_femto_workspace2.log`.

## 5. Tests / build / docs

- `cargo test --release --workspace`: exit 0 — engine **61 passed + 23
  ignored**, gguf 10, model 3, **serve 55**, tokenizer 7 → **136 passed / 23
  ignored** (`scan_work/r130_tests.log`; clean rerun in `r130_femto_workspace2.log`).
- `cargo build --release`: exit 0 (`r130_build.log`; transient exe-in-use when
  another agent's run held it, retry clean).
- Docs: README, OPERATIONS, qwen3, qwen4, femto (at-a-glance + Round-130 GPU
  prototype + limitations + perf rows), STATUS (milestone 130, table rows,
  next steps), PLAN (P2/P3/P7/femto), PRIOR_ART, ROUNDS round 130, tools/ref
  README, handoffs; reports copied to `tools/ref/qwen4_batch_e2e_r130.md`,
  `tools/ref/qwen3_cache_tune_r130.md`.
- No unrelated process kills; GPU runs under `gpu_lock.py`/own lock; only own
  server/runner children terminated; no lock left held.

## 6. Next

1. **Qwen4 batch:** batch QSA 5 projections + wo; true batched mHC
   norm/lo/mixed shader (avoid 32 KB row copies); router/shared expert;
   grouped/async MoE; then consider default-on and update docs/rows. Target
   20–30 % prefill win; 12–20 s needs grouped MoE + batched QSA/mHC.
2. **femto:** expert-slice cache/pool (projected 40–60 ms/tok), batched visit
   scheduling, Runner/serve wiring, "Hello" 16/16 oracle gate.
3. **Cache tuning:** recommend `--expert-cache-mib 6144` in Qwen3-30B usage;
   consider model-specific default if desired; keep `INF_MOE_CACHE_FIT=1`
   opt-in; don't wire prefetch.
4. **Serving:** incremental (non-buffered) tool deltas, `tool_choice`
   enforcement, token-id history, general JSON Schema features; `n>1` stream
   unsupported; `echo`/prompt logprobs not done.
5. **MTP verify; Muse GPU verify; multi-track donor sharing.**
