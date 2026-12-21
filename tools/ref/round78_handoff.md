# Round 78 handoff — Muse tiled IQ3_XXS×Q8_K prompt GEMM + parallel elementwise + post-hoc snapshots

Follow-up to `round77_handoff.md`. Docs updated: README (rounds 70-78), M6
§2.82 + status/log, STRETCH §7, REQUIREMENTS, IMPLEMENTATION_PLAN,
ARCHITECTURE ADR-15, ENGINE_FLOW §4b, m6_validation, this file. **`flow`: 13
fast, `gaps: none`, `next: none`** (unchanged). Goal still active (round
4/10): prompt 1.20x llama loaded, remaining polish/robustness/Vulkan.

## Prompt path (all in `crates/inferdna2-engine/src/muse_cpu.rs`)
- **Tiled IQ3_XXS×Q8_K GEMM** (`INF_MUSE_TILED=0` selects the old round-71
  many kernel; `gemm_iq3xxs_batch` uses tiled for `nt>=4`, AVX2+FMA):
  - `iq3xxs_unpack_block_tile`: per 256-K weight block and 8×32-value
    subblock: 8 `IQ3XXS_GRID` lookups -> 4 u64, 4 `KSIGNS_IQ2XS` lookups ->
    AVX2 sign mask, `sign_epi8` -> **signed weight bytes [-62,62]**, scale
    `2*ls+1`, activation-bias correction `corr = 128*Σ_s scale_s*Σw_s`
    (`maddubs(1,w)`+`madd(scale)`, one hsum).
  - `gemm_iq3xxs_tiled_avx2`: builds `q1b = q8 ^ 0x80` (unsigned 1..255) and
    `sd[b*nt+t]` once; workers own row ranges; **row tile R=16** so each K
    block's token slice (`nt*256` B; 14 KiB at nt=55) stays in L1 across 16
    rows; 8-token YMM accumulators; per block `maddubs(q1b,w)` ->
    `madd(scale)` -> int lanes -> `hsum - corr` -> `(f16(d)*0.25)*sum*src1.d`
    accumulated f32; vector epilogue full groups / scalar tail. Fits 16 YMMs
    (old many held 16 weight/sign vectors and spilled; old many also re-read
    the token matrix per row from L2/L3 for large in_dim, e.g. ffn_down).
  - Measured with `INF_MUSE_MICRO_IN` support in `microbench_iq3_batch`
    (t=16, m=55, under GW2 load; see `r78_*`):
    | shape rows×in | tiled | many | speedup |
    |---|---|---|---|
    | 19968×6656 (ffn gate/up) | 18.25 ms / 801 GFLOPS | 28.29 ms / 517 | 1.55x |
    | 6656×19968 (ffn down) | 17.07 ms / 856 GFLOPS | 31.02 ms / 471 | 1.82x |
    | 4096×6656 (wq/wgate) | 4.30 ms / 698 | 6.05 ms / 496 | 1.41x |
    | 6656×4096 (wo) | 4.88 ms / 615 | 5.82 ms / 515 | 1.19x |
    m=16: ~equal; m=8: ~equal. m55 gains amortize unpack + L1 q1 reuse.
- **`par_ranges`**: one job per worker; used for pre/post RMSNorm+residual at
  attention/FFN, attention+gate sigmoid (each job has local `scores`), SiLU.
  Attention timer fell 0.34-1.31 s -> **~0.05 s**; norms/SiLU no longer
  serialize on the main thread.
- **Batch 64 + post-hoc snapshots**: `prefill_batch()` reads `INF_MUSE_BATCH`
  default **64** (clamp 1..128). `prefill_with_snapshots` prefills the whole
  suffix in those chunks and then calls `snapshot_state_at(pos)` for each
  requested offset (final causal KV rows `<pos` are valid; later chunks only
  write `>=` their start). No more 16-token chunk at every snapshot boundary
  (p2: 4 chunks -> 1). `snapshot_state_at` slices `[layer][kv][0..pos]` and
  writes pos in the header.
- **Profiling/debug knobs**: `INF_MUSE_PROF=1` chunk timers
  (`emb/qkv/attn/wo/ffn/other`), `INF_MUSE_TRACE=1` per-layer q/k/gate/attn/
  proj/ffn/x probes, `INF_MUSE_TILED=0` old kernel, `INF_MUSE_BATCH`,
  `INF_MUSE_MICRO_IN` microbench input dim.

## Bug found/fixed: worker-panic deadlock (robustness)
- Repro: `INF_SNAP_STRIDE=0 INF_MUSE_BATCH=32` (or 55) on p2 hung at ~400 MB
  RSS / 0% CPU. Cause: old `gemm_iq3xxs_batch` fallback wrote `refs[16]` for
  `0..nt`; at nt=32 it panicked in a `MusePool` worker; the worker never sent
  `done`; main blocked forever on `done_rx.recv()`. A panic in any worker was
  therefore a process hang.
- Fix: fallback groups tokens in <=16 chunks (M4 path too); tiled handles
  arbitrary nt; `gemm_q5k_batch` groups arbitrary nt (pads each <=16 group to
  a multiple of 4 for the AVX2 many kernel). `MusePool::run` wraps jobs in
  `catch_unwind`, records messages in `Arc<Mutex<Vec<String>>>`, workers
  always send `done`, and `run` re-raises the message on the calling thread
  after the barrier; pool remains usable. Test
  `muse_pool_panic_is_reported_not_deadlock` (fast).
- Note: worker panic now surfaces as a main-thread panic (no hang), not yet a
  Session `Err`; next robustness step could convert pool error to Result.

## Validation
- **Prompt**: p2 55-token profile `total 4918 ms: emb 1.7, qkv 782, attn 49,
  wo 588, ffn 3448, other 49`; full prompt **4.73-5.18 s** loaded. Same-window
  b13565 `llama-server` (16 threads) prompt **4.06-4.20 s** -> **1.20x**.
  Round-77 loaded was 10-11.5 s vs llama 4.2-5.3 s (1.65-2.2x); quiet 7.1-7.8 s
  vs llama 2.87 s. Short 6-token prompt 1.27-1.30 s.
- **p2 base 16-gen** (`r78` final): wall 12.4 s; prompt 4.73 s; gen 6.43 s
  (401.6 ms/step); ids exact `[589,7202,27756,92637,67072,1278,290,37463,
  10877,2467,290,9943,9240,29756,11324,290]`.
- **p2 DFlash k14 n16**: wall 11.5 s; prompt 5.12 s; gen **2.41 s**; 14/14
  accepted; ids exact. (Round 77: ~10 s prompt, gen 3.34 s, wall 19 s.)
- **p2 prompt-lookup k8**: prompt 5.05 s; gen 2.43 s; 15/15; ids exact.
- **short DFlash k6 8-gen**: gen 5.12 s; drafted 9 accepted 2; ids exact
  `[13796,26,589,7963,323,26049,373,30827]`; base 8-gen 3.11 s; prompt 1.30 s.
- **64x64 image** (` --image r72_vision_test64.png --mmproj ... --max-new 4`):
  base wall 21.8 s prompt 15.23 s ids `[328,19669,200023,51212]`; DFlash k3
  wall 30.7 s prompt 16.03 s gen 1.57 s, 2/2 accepted, same ids. Old many
  kernel gives 4th token 2991 (near-tie flip; see numeric sensitivity).
- **Greedy parity vs b13565 llama** (`r78_llama_parity.json`,
  `r78_tiled_parity.json`): `math` (`2+2=`), `primes`, `story`, `fox` exact
  text; `short` only known b13565 anomaly (ours ` Paris. The capital of Italy
  is Rome` matches DFlash/b13413). Tiled vs many ids: identical on short/math/
  story/fox; on `primes` tiled matches llama (`...589,3321,7186`) while many
  differs (`...1102,954,1660`).
- **Snapshot smoke** (ignored `muse_snapshot_and_batch_smoke`, ~14.5 s):
  chunked batch64 post-hoc snapshots [2,4] vs full prefill logits <=2e-5;
  restore pos2 + suffix tiled vs full <=2e-5; single-token (`INF_MUSE_BATCH=1`)
  post-hoc snapshot bytes at pos2 **exact** vs direct snapshot; restore +
  suffix <=1e-6.
- **Tests**: engine **39 passed + 4 ignored** (`microbench_iq3_batch`,
  `vision_encode_synthetic_reference`, `dflash_smoke_short_prompt`,
  `muse_snapshot_and_batch_smoke`), gguf 7, model 1, serve 6, tokenizer 2;
  `cargo test --release --workspace` exit 0 (`r78_workspace_tests.txt`).
- **Flow**: `r78_muse_flow.txt` = 13 fast, gaps none.

## Numerical sensitivity (important)
- Tiled GEMM matches scalar/many per matrix on real layer-0 weights to
  4.8e-7..4.8e-6 (six matrices, 6 random Q8K). But its FP association differs
  (integer block sums then scalar f32 vs many's per-block f32 lane
  accumulation); over 52 layers RMSNorm/attention amplify that to up to
  **0.53 logit max diff** on the same prompt (deterministic: tiled-vs-tiled 0,
  many-vs-many 0). Trace: first divergence layer2 ffn_down 2.8e-5 -> layer3 q
  1.7e-3 -> layer8 0.004 -> layer52 0.53.
- Consequences: greedy ids can flip on near-ties (64x64 image prompt token 4:
  2991 many / 51212 tiled; baseline and DFlash agree within each kernel). On
  text parity prompts tiled matches b13565 on 4/5 and on the 5th differs by
  the known b13565 anomaly; tiled actually matches llama on `primes` where
  many does not. `INF_MUSE_TILED=0` restores round-77 numerics/logits exactly
  (useful for reproducing old logs or if a regression is suspected).
- This is inherent to re-association; exact parity on all prompts is not
  guaranteed by any kernel change. Documented in M6 2.82.

## Limits / next round
- Prompt remaining: ffn 3.45 s (microbench GEMM expected ~2.8 s): quantize
  Q8_K still single-threaded per token, SiLU parallel, norms parallel; qkv
  0.78 s includes q4k K/V + norms + KV copy; wo 0.59 s. Levers: fuse
  wq+wgate and ffn gate+up tiled calls (share q1b + pool barrier), parallelize
  or AVX2-ize `quantize_q8k`, tune row tile R / threads under GW2, Q4_K tiled
  K/V, measure quiet window (GW2 still on since 22:00).
- Robustness: convert MusePool panic to Session Err; serve/chat snapshot
  reuse regression after post-hoc capture; long-context (>2048 SWA) tests;
  more image/text parity vs b13565; `INF_MUSE_TILED=0` fallback maintenance.
- DFlash unchanged from round 77: f32 weights ~11 GiB/2.7 s, fixed k,
  Q8_K raw selector head, snapshots/reuse disabled while drafting, no
  `serve` spec flags, single sequence; prompt-lookup k8 now 2.43 s gen.
- Vulkan Muse path still open.

## Quick commands
- Prompt profile: `$env:INF_MUSE_PROF='1'; .\target\release\inferdna2.exe run <Muse> --prompt (Get-Content tools\ref\bench_p2_trim.txt -Raw) --raw --max-new 1 --temp 0 --token-ids --ctx 2048`.
- Tiled vs many: `INF_MUSE_TILED=0`; microbench:
  `$env:INF_MUSE_MICRO_M='55'; $env:INF_MUSE_MICRO_ROWS='19968'; $env:INF_MUSE_MICRO_IN='6656'; $env:INF_MUSE_MICRO_ITERS='4'; cargo test --release -p inferdna2-engine microbench_iq3_batch -- --ignored --nocapture` (toggle `INF_MUSE_TILED=0`).
- Snapshot smoke: `cargo test --release -p inferdna2-engine muse_snapshot_and_batch_smoke -- --ignored --nocapture`.
- DFlash p2: `... run <Muse> --prompt (Get-Content tools\ref\bench_p2_trim.txt -Raw) --raw --max-new 16 --temp 0 --token-ids --ctx 2048 --spec draft --draft S:\qwen4\dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf --spec-k 14` (add `INF_MUSE_PROF=1`, `INF_SPEC_DEBUG=1`).
- Reference llama: b13565 `llama-server.exe -m <Muse> -c 4096 -t 16 -dev none -ngl 0 --host 127.0.0.1 --port 8100 --no-warmup`; query via Python `r78_parity_query.py` style (`max_tokens`, `temperature:0`, `top_k:1`, `seed:1`, `cache_prompt:false`); kill own server after.

## Logs / artifacts
`r78_build.err`, `r78_check.err`, `r78_workspace_tests.txt`,
`r78_engine_tests.txt`, `r78_snapshot_smoke.txt`, `r78_trace_tiled.txt`,
`r78_trace_many.txt`, `r78_muse_flow.txt`, `r78_llama_parity.json`,
`r78_tiled_parity.json`, `r78_parity_query.py`, `r78_parity_ours.py`,
`r78_parity_many.py`, `r78_llama_parity_server.log`,
`r78_llama_final_server.log`, `r78_llama_final_query.py`,
`r78_llama_base_server.log`, `round78_handoff.md`.
