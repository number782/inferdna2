# Round 79 handoff — Muse prompt at llama parity (parallel Q8_K rows + hadd-tree epilogue) + serve reuse regression

Follow-up to `round78_handoff.md`. Docs updated: README (rounds 70-79), M6
§2.83 + status/log, STRETCH §7, REQUIREMENTS, IMPLEMENTATION_PLAN,
ARCHITECTURE ADR-16, ENGINE_FLOW §4b, m6_validation, this file. **`flow`: 13
fast, gaps none** (unchanged). **Stated Muse objective met**; residual items
below are optional polish.

## What landed (`crates/inferdna2-engine/src/muse_cpu.rs`)
- **Parallel Q8_K row quantization**: `quantize_q8k_into` (writes caller
  buffers) + `quantize_q8k_rows(pool, x, m, dim)` (preallocates `Q8K` rows,
  `par_ranges` jobs over token ranges writing disjoint raw rows; m=1 scalar).
  Chunk prefill uses it for `xq_norm`, `xq_attn`, `xq_ffn`, `xq_act`;
  `forward_one` keeps `quantize_q8k`. Fast test
  `quantize_q8k_rows_matches_single` (m=9, dim=512; d/qs/bsums bit-equal).
- **Hadd-tree tiled epilogue** (`iq3xxs_tiled_add_block`, full 8-token
  groups): replaces 8 per-token `hsum_i32` + scalar `_mm256_set_epi32` pack
  (~50 ops/block/group) with:
  `h1..h4 = hadd(acc[2i], acc[2i+1])`; `q1 = hadd(h1,h2)`, `q2 =
  hadd(h3,h4)`; `lo/hi = permute2x128(q1,q2,0x20/0x31)`; `si = lo+hi-corr`;
  cvt/mul d/mul sd/add outrow. Tail groups unchanged. Unit test
  `iq3xxs_tiled_matches_scalar` (m=1..19) passes.
- No new env knobs; `INF_MUSE_TILED`, `INF_MUSE_BATCH`, `INF_MUSE_PROF`,
  `INF_MUSE_TRACE`, `INF_MUSE_MICRO_*` unchanged. CLI/help/capabilities
  unchanged.

## Measurements (current window; CPU sampled idle 0-2%, GW2 not running)
- **Microbench** (`microbench_iq3_batch`, t=16, m=55): 19968×6656 (ffn
  gate/up) **16.29 ms / 897.7 GFLOPS** (round 78 18.25/801.3, +12%);
  6656×19968 (ffn down) **15.89 ms / 920.1 GFLOPS** (17.07/856.5, +7.4%).
  Expected ffn GEMM sum 48.5 ms/layer -> ~2.52 s/prompt.
- **p2 55-token prompt** (INF_MUSE_PROF): runs total **4031 / 4076 / 4117 ms**
  (r1 profile: emb 1.7, qkv 657.6, attn 39.0, wo 354.2, ffn 2930.1, other
  48.6; r3 qkv 666.4, wo 328.0, ffn 3031.7). Full prompt **3.91-4.12 s**.
  Same-window b13565 `llama-server` (16 threads): prompt_ms **4059.2 /
  4064.5** -> **~1.00x** (round 78 1.20x; round 77 loaded 1.65-2.2x; round
  70 quiet 2.5-2.7x). Prompt prefill gap closed on same-window measurement.
- **p2 base 16-gen**: wall 11.7 s, prompt 4.15 s, gen 6.39 s (399 ms/step),
  ids exact `[589,7202,27756,92637,67072,1278,290,37463,10877,2467,290,9943,
  9240,29756,11324,290]`.
- **p2 DFlash k14 16-gen**: wall 10.8 s, prompt 4.33 s, gen **2.49 s**,
  14/14 accepted, ids exact. **p2 prompt-lookup k8**: prompt 4.06 s, gen
  **2.40 s**, 15/15, ids exact; wall 7.7 s. **Short base 8-gen**: prompt
  1.27 s, gen 3.06 s, ids exact `[13796,26,589,7963,323,26049,373,30827]`.
- **Serve snapshot/prefix-reuse regression** (`r79_serve_regression.py`,
  `serve <Muse> --port 8099 --ctx 2048 --quiet`; `r79_serve_regression.json`):
  - `/v1/completions` "The capital of France is" max8 temp0: first **4.13 s**
    text ` Paris. The capital of Italy is Rome` `cached_tokens: 0`; repeat
    **2.95 s** same text `cached_tokens: 6`.
  - `/v1/chat/completions` "Hello" max8 temp0: 153-token prompt first
    **13.47 s** text ` to=self<|message|>We need to respond.` cached 0;
    repeat **3.09 s** same text `cached_tokens: 153`; follow-up (assistant +
    "Name a color.") 178 prompt tokens, 153 cached, **5.07 s**.
  This validates post-hoc snapshot capture (round 78) + reuse in the real
  server for completion and multi-turn chat.
- **Tests**: engine **40 passed + 4 ignored** (added
  `quantize_q8k_rows_matches_single`; ignored: microbench, vision synthetic,
  dflash smoke, snapshot smoke), gguf 7, model 1, serve 6, tokenizer 2;
  workspace exit 0 (`r79_workspace_tests.txt`). `flow`: 13 fast, gaps none
  (`r79_muse_flow.txt`). No leftover test/llama processes.
- **Greedy parity** unchanged from round 78: 4/5 varied text prompts exact vs
  b13565 (short = known b13565 anomaly; ours Italy/Rome matches
  DFlash/b13413); tiled matches llama on `primes` where old many differed;
  tiled-vs-many per-matrix rounding ~5e-6 amplifies to <=0.53 logits
  (deterministic; image64 4th token 2991 many vs 51212 tiled; `INF_MUSE_TILED=0`
  restores old numerics).

## Objective status
The stated objective's items are covered with evidence:
- prompt prefill tiled IQ3_XXS×Q8_K AVX2 GEMM (round 78) + polish to
  same-window llama parity (~1.00x, round 79);
- Muse speculative decoding / verify path: prompt-lookup (round 73/74; k8 gen
  2.40 s, 15/15) + DFlash2 draft runtime (round 77; p2 gen 2.49 s, 14/14,
  wall 10.8 s, exact ids);
- vision mmproj implemented/validated (rounds 75-76: CPU CLIP tower,
  smart_resize/Lanczos, 896²/896x448 b13565 parity, CLI run/chat + serve
  `image_url` data:/file:/path/cache/multi-turn);
- snapshot/robustness tests: snapshot smoke (chunked post-hoc/restore/single
  token exact), pool-panic test, tiled parity m=1..19, quantize-rows test,
  serve reuse regression; worker deadlock fixed;
- greedy parity evidence vs llama (text 4/5 + primes tiled match + known
  anomaly; tiled numeric drift documented/fallback);
- workspace tests green (engine 40 + 4 ignored, gguf 7, model 1, serve 6,
  tokenizer 2); `flow` 13 fast 0 gaps;
- rounds 70-79 recorded in README, M6 §2.74-2.83 + status/log, STRETCH,
  REQUIREMENTS, PLAN, ARCHITECTURE, ENGINE_FLOW, m6_validation, handoffs.

## Residual optional work (not blocking)
- Prompt: ffn 2.88-3.03 s vs microbench GEMM 2.52 s (~0.4 s in
  SiLU/quantize/norm/page faults); fuse wq+wgate and ffn gate+up tiled calls,
  SiLU in up epilogue, Q4_K tiled K/V, row-tile/thread tuning, quiet-window
  remeasure of older llama references (currently b13565 is the same-window
  reference; earlier quiet b13413 2.87 s not re-measured).
- Robustness: pool worker panics still re-raise on the caller instead of
  Session `Err`; long-context (>2048 SWA) tests; image+snapshot+serve
  multi-turn tests; more parity prompts (esp. images).
- DFlash: f32 draft weights ~11 GiB/2.7 s load, fixed k, raw selector head on
  Q8_K hidden, snapshots/reuse disabled while drafting, no `serve --spec`
  flags, single sequence; compressed Q4_K draft, adaptive k, f32 selector
  head, draft-prefix reuse remain.
- Vision: HF zero-pad vs llama border-clamp pos, Lanczos/Pillow non-square
  exactness, image parts before text, HTTP fetch disabled.
- Vulkan Muse path remains unimplemented (CPU backend is the Muse target).

## Quick commands
- Microbench: `$env:INF_MUSE_THREADS='16'; $env:INF_MUSE_MICRO_M='55'; $env:INF_MUSE_MICRO_ROWS='19968'; $env:INF_MUSE_MICRO_IN='6656'; $env:INF_MUSE_MICRO_ITERS='4'; cargo test --release -p inferdna2-engine microbench_iq3_batch -- --ignored --nocapture` (rows/in for ffn down: 6656/19968).
- p2 profile: `$env:INF_MUSE_PROF='1'; .\target\release\inferdna2.exe run <Muse> --prompt (Get-Content tools\ref\bench_p2_trim.txt -Raw) --raw --max-new 1 --temp 0 --token-ids --ctx 2048`.
- DFlash p2: same + `--spec draft --draft S:\qwen4\dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf --spec-k 14 --max-new 16`.
- Prompt-lookup: same + `--spec prompt --spec-k 8 --max-new 16`.
- Serve regression: `python tools\ref\r79_serve_regression.py` (starts/stops own server on 8099; log+json in tools/ref).
- llama reference: b13565 `llama-server.exe -m <Muse> -c 4096 -t 16 -dev none -ngl 0 --host 127.0.0.1 --port 8100 --no-warmup`; query Python with `{model,prompt,max_tokens:1,temperature:0,top_k:1,seed:1,stream:false,cache_prompt:false}`; kill own server.
- Snapshot smoke: `cargo test --release -p inferdna2-engine muse_snapshot_and_batch_smoke -- --ignored --nocapture`.

## Logs / artifacts
`r79_build.err`, `r79_check.err`, `r79_workspace_tests.txt`,
`r79_muse_flow.txt`, `r79_serve_regression.log`, `r79_serve_regression.json`,
`r79_serve_regression.py`, `r79_llama_server.log`, `r79_llama_server2.log`,
`r79_llama_query.py`, `round79_handoff.md`.
Earlier: `r78_*` (tiled GEMM, snapshots, parity, traces), `r77_*` (DFlash2),
`r76_*`/`r75_*` (vision), `r70-r74_*` (text decoder/head/spec).
