# Round 89 handoff — Qwen4 GPU router + GPU PLE + load pre-warm; objective met

Goal: Qwen4-35B-A3B bring-up (goal-18dd0681, round 7/8). **Qwen4 now beats
llama.cpp's best valid baseline on this machine (CPU-only `-ngl 0`) on
decode and prompt+gen in both cold single-query and warm steady-state
measurements, and on prompt once warm; token parity is exact against llama's
CPU backend (8/8 ids).** The only slower metric is the cold first-query
prompt (1.38-1.43x, expert-cache misses). Goal can be marked complete with
that caveat documented.

## What landed
- **Router on GPU inside the ffn mHC submit** (`qwen4_gpu.rs`):
  - All layers' F32 `blk.{l}.ffn_gate_inp.weight` [256, 2048] packed into one
    f32 buffer (word offsets `router_off[l]`, size 80 MiB), `router_out`
    host-visible 256 f32.
  - `mhc_mix_pipe(mats, w_norm, x, router_layer: Option<usize>)` returns
    `(HcMix, Option<Vec<f32>>)`; when `Some(l)`, after `mhc_mixed` and a
    barrier it dispatches `gemv_f32` with W=`router_w`, X=`mhc_mix`,
    O=`router_out`, push `[router_off[l], hidden, n_experts]`, grid
    `[n_experts,1,1]`. Host reads 256 logits, does topk.
  - `Qwen4Cpu::step` ffn arm gets `(ffn_mix, router_logits)` and passes
    `router_logits.as_deref()` to `moe_layer(l, x, Option<&[f32]>)`; GPU
    `moe_layer` uses them (fallback host matvec if None); CPU path unchanged.
  - Removed ~15-20 ms/token host router matvec + one submit.
- **Full PLE layer on GPU** (`qwen4_gpu.rs`, `PleGpu` + `init_ple` +
  `ple_pipe`; called from `Qwen4Cpu::step` when `gpu.ple_ready()`):
  - `init_ple` uploads f32 key (8192x2048 = 67 MiB), value (2048x2048 = 17
    MiB), conv (8192x4, **encoded as BF16 bytes** via `f32_to_bf16` because
    `ple_conv_add` reads `w16((c*kern+k)*2)`), and gammas
    (`ple_norm_key/query/conv`).
  - One submit: `gemv_f32` key/val -> `mhc_norm` key/query -> `ple_gate` ->
    `ple_norm_gated` -> `ple_conv_add` (push `[hidden,hc,kern,ngram,hist]`).
    `emb`/`hid` host-visible, intermediates device, conv history 8192x9 f32
    (288 KiB) device; zeroed at open and in `gpu.reset_gdn()`.
  - **Bug found/fixed**: first version uploaded f32 conv bytes, but the
    shader reads BF16 pairs -> logits shifted (`17.644169/16.791513` vs
    `17.591293/16.203793`) while ids stayed; GPU-vs-CPU PLE debug maxdiff
    0.278 (first `ple_conv_add` mismatch). Encoding as BF16 restored maxdiff
    1e-6 and exact logits. `PleGpu` init failure falls back to host PLE.
- **Load pre-warm** (`qwen4_cpu.rs::open_impl`): when GPU path opened, after
  construction run `me.prefill(&[0u32])` then `me.reset()` (warm descriptor
  sets/shaders/clocks; token-0 experts remain in the LRU cache; GDN/PLE/QSA
  state zeroed). Mirrors llama-server default warmup; `ready` still 8.3-8.5 s
  GPU (+2.4 s CPU dense; load ~10.8 s).
- `Qwen4Cpu::reset` unchanged except `gpu.reset_gdn()` now also zeros PLE
  history. No Runner/Session/CLI API changes.

## Measurements (same window; RX 6600M, no GW2, Windows; page cache warm)
**Measurement caveat:** `run --dump-logits` performs an untimed extra
prefill before the timed generate (`main.rs` L741-743), so its prompt is
warm-cache. Cold single-query numbers below use `run` **without**
`--dump-logits` (x2 fresh processes) and `bench` run0; warm steady state is
`bench` run1-3. `bench` exit code 0.

Qwen4 (ours):
| | prompt (5 tok) | decode (8 tok) | prompt+gen |
|---|---|---|---|
| cold single query (`run` x2) | 475.7 / 473.1 ms = **95.1 / 94.6 ms/tok** (10.5/10.6 t/s) | 532.8 / 529.6 ms = **66.6 / 66.2 ms/step** (15.0/15.1 t/s) | 1.01 / 1.00 s |
| `bench` run0 | 472.9 ms = 94.6 ms/tok | 66.3 ms/tok | — |
| warm (`bench` run1-3) | 312.8 / 312.4 / 312.6 ms = **62.6 / 62.5 / 62.6 ms/tok** (16.0 t/s) | **55.5 / 55.4 / 55.5 ms/step** (18.0 t/s) | **0.755-0.757 s** |
| serve `/v1/completions` wall | req0 1.055 s; req1 0.768 s; req2 0.763 s | | |

llama.cpp b13413 CPU-only same window (`-ngl 0 -c 512 --no-warmup`):
| | prompt | decode | wall |
|---|---|---|---|
| `-t 8` | 68.49 ms/tok (14.6 t/s) | 102.94 ms/step (9.71 t/s) | 1.103 s |
| `-t 16` | 66.33 ms/tok (15.08 t/s) | 108.34 ms/step (9.23 t/s) | 1.134 s |

Verdict:
- **Cold single query vs best llama**: prompt **1.38-1.43x slower**
  (expert-cache misses on the first prompt), decode **1.55-1.64x faster**,
  prompt+gen **1.09-1.13x faster**.
- **Warm/steady vs best llama**: prompt **1.06-1.10x faster**, decode
  **1.86-1.95x faster**, prompt+gen **1.46-1.50x faster**.
- **vs llama `-ngl 99 -t 16`** (earlier same-window 458.4 prompt / 160.6
  decode ms/tok, wall 3.474 s): prompt 4.8-7.4x faster, decode 2.4-2.9x
  faster.
- Round-89 gain: prompt cold 486 (r88 prompt was measured with dump-logits
  warm -> warm 610? use r88 warm 486 -> 313 = 1.55x; cold prompt ~475 vs r88
  cold ~497-501); decode 99 -> 66 cold / 55 warm (1.5-1.8x); cold single
  query total 1.28 -> 1.00 s; warm 1.28 -> 0.755 s.
- Within round: router alone took prompt 380 -> 313 ms (run+logits/dump
  warm), decode 80.6 -> 68.8 ms; PLE + pre-warm took cold `run` prompt to
  ~313 ms warm (with dump-logits) and ~474 ms cold, decode 66 cold / 55 warm.

## Correctness / parity
- Ids `[11751,13,561,6511,314,9338,369,11751]`; top5 logits `17.591293`,
  `16.203794`, `16.121710`, `15.904132`, `15.318511` (CPU reference within
  ~3e-6; PLE GPU-vs-CPU maxdiff 1e-6).
- **8/8 ids match llama CPU-only same-window** (`-t 8` and `-t 16`).
  llama Vulkan `-ngl 99` differs only at the step-8 near-tie (`524`; our
  `11751 -0.980, 524 -1.109` vs llama CPU `11751 -1.094, 524 -1.359`).
  `--spec-type draft-mtp` in b13413 remains invalid on this model (wrong
  tokens; round 88 note).
- Tests: `cargo test --release --workspace` exit 0 (`r89_workspace_tests.txt`):
  engine **43 passed + 7 ignored**, gguf 7, model 1, serve 6, tokenizer 2.
  Ignored GPU oracle **14.03 s** (ids ending 11751; `want` 524 near-tie
  accepted by test); CPU oracle **45.62 s**.
- Serve multi-request: req0/req1/req2 same prompt -> ` Paris. The capital of
  France is Paris`; req3 different prompt -> `5\n\nI'm`; state reset across
  requests works. No leftover processes after cleanup.
- Note: leftover serve process was killed manually after the query script.

## Status
Objective achieved with the documented cold-prompt caveat. If ever
revisited: 80-slot cache (96 fails 4.23 GiB alloc), merge MoE miss-copy into
the gate/up submit or overlap it, generic multi-token warmup, direct-from-
arena GEMV on misses, and optional QSA GPU/grouped-MoE.

## Artifacts
- Build/logs: `r89_build.err`, `r89_build2.err`, `r89_warm_build.err`,
  `r89_check.err`, `r89_dbg_build.err`, `r89_dbg2_build.err`.
- Bench/oracle: `r89_cold1/2.{out,err}` (cold run x2), `r89_warm1/2.{out,err}`
  (with `--dump-logits`), `r89_ple1/2.{out,err}` (PLE first attempt with
  logits), `r89_bench4.err` (bench runs=4), `r89_bench.err`/`r89_bench2.err`/
  `r89_bench_trace.err` (earlier runs), `r89_stage.err`, `r89_pledbg*.err`
  (GPU-vs-CPU PLE debug), `r89_workspace_tests.txt`, `r89_gpu_oracle.txt`,
  `r89_cpu_oracle.txt`, `r89_serve.{err,out}`, `r89_serve_query.py`.
- llama same-window: `r89_llama_t8.{err,out,py,json}` (wall 1.103 s),
  `r89_llama_t16.{err,out,py,json}` (wall 1.134 s).
- Scripts: `r89_docs.py`, `round89_handoff.md`.
