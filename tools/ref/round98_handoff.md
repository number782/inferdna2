# Round 98 handoff — Muse batched KV sync, parallel host attention/SiLU, metric fix, GPU ceiling probe

Goal: follow-up to round 97 (`tools/ref/round97_handoff.md`,
`docs/MUSE_LAYER_OFFLOAD.md`); HEAD before this round `ff31f65` (round 97 +
llama addendum). Machine quiet (strata/hy4 closed); RX 6600M 8 GB, Ryzen 7 5700X.

## 1. What landed

- **`MuseGpu::upload_kv_all`** (`muse_gpu.rs`) replaces per-layer `upload_kv`:
  - One HOST_CACHED staging buffer (`HOST_VISIBLE|HOST_COHERENT|HOST_CACHED`)
    holding all `ngl` layers' active K then V tokens, filled through the mapping;
    one transfer submit with batched `vkCmdCopyBuffer` regions (K and V copies
    per layer), one fence wait. Previously 31 layers x 2 `upload_bytes` = 62
    staging allocations/maps/submits/waits.
  - SWA layers: active tokens `t = start..pos` staged in token order (start =
    `pos+1-cache_len` when `pos >= cache_len`, else 0), copied to destination
    ring slots: 1 range when `pos < cache_len` (`slot 0, count pos`); when
    `pos >= cache_len`: `s0 = start % cache_len`, range `[s0, cache_len)` with
    `la = cache_len - s0` tokens, plus range `[0, s0-1)` if `s0 > 1` (active
    count `cache_len - 1`); the current token's slot `pos % cache_len` is
    written by `muse_qkprep`. Full layers: contiguous prefix `[0, pos)`.
  - `MuseCpu::sync_gpu_kv` calls `upload_kv_all(&self.kcache, &self.vcache, pos)`
    once. Sync still triggers only when `gpu_kv_pos != pos` (first GPU-attn
    token after CPU prefill, threshold crossing, verify rollback, snapshot
    restore); normal decode never uploads.
- **`attention_par`** (`muse_cpu.rs`): `attention_scalar`/`attention_avx2`
  refactored into `_heads(..., h0, h1, ...)` + `attention_heads` dispatcher;
  `attention_par(pool, ..., scores)` splits query heads across `pool.threads()`
  workers, each with its own `max_ctx` score slice from `scores_par`
  (`threads * max_ctx` f32, allocated in `new_with_ngl`). Threshold
  `n_heads * n * hd >= 32 * 64 * 128` (n = SWA window or pos+1); below or
  `INF_MUSE_ATTN_PAR=0` it falls back to serial. Per-head math/order unchanged:
  **bit-identical** output, covered by new test `attention_par_matches_serial`
  (32 heads/2 kv/128 hd, pos 200 full, pos 200 SWA window 64, pos 300 SWA
  window 128, pos 40 fallback). Used by `forward_one` CPU layers and
  `forward_layer_gpu`'s short-context host-attention path.
- **Parallel CPU-layer SiLU**: `forward_one`'s `ffn_act[i] = silu(g)*u` loop is
  split with `par_ranges` when `ffn >= 2048` and threads > 1
  (`INF_MUSE_SILU_PAR=0` disables); elementwise → bit-identical.
- **Metric fix** (`crates/inferdna2-cli/src/main.rs`): `decode_steps(tokens,
  spec)` = `max(N-1, 1)` for non-spec, `N` for spec. Applied to run
  `decode_step avg`/tok/s, chat, bench `gen t/s`/`ms/tok`, JSON
  `decode_tps`/`ms_per_token` (+ `decode_steps`); overall bench t/s sums
  steps. Root cause: non-spec `decode_ms` covers N-1 forward passes (first
  token sampled from prefill logits), so `/N` under-reported per-step by
  N/(N-1): 16-gen +6.7%, 8-gen +14.3%, 4-token runs +33%, bench 32-gen +3.2%.
  Ratios between our same-N configs unchanged; llama `eval time = ms / runs`
  was already per-pass. **Round-97 values restated:** short16 247-255 →
  272-280; 24-gen 254 → 265; p2 251 → 268; DFlash 2403 → 2563; long 970
  hybrid 237.3 → 316.4 vs CPU 328.4 → 437.9 (1.38x ratio unchanged); bench
  233-250 → 241-258; llama 633.7/200-216 unchanged.
- **Cleanup / diagnostics**: removed rejected `vpgatherdd`/pair row kernels
  (kept in git history of this round), added ignored `microbench_iq3_row`
  (`row`/`batch1`/`dispatch`; dispatch 28.1 µs at 16 threads, 15.7 µs at 12)
  and `INF_MUSE_GPU_BENCH_N` iteration override in `muse_gemv_bench`; added
  Q4_K/Q5_K 19968x6656 cases there.

## 2. Measurements (quiet window 2026-12-23 ~10:50-11:10, fixed metric, ctx 2048)

| case | hybrid (31 + GPU head) | CPU-only (`--ngl 0`) | ratio |
|---|---|---|---|
| short 16-gen | **238.5 ms/step** (3578 ms / 15), prompt 996 ms | 409.1 (6137 / 15), prompt 1182 ms | 1.71x |
| 24-gen | 241.0 (5544 / 23) | — | — |
| p2 16-gen | 238.8 (3581 / 15), prompt 3166 ms | — | — |
| p2 prompt-lookup | 14/14, 2929 ms (183.1 ms/token over 16 tokens) | — | — |
| p2 DFlash k14 | 14/14, **2009 ms** (8.0 tok/s) | 14/14, 2017 ms | ~1.00x |
| bench short (4 x 32 gen) | 239.0-242.3 ms/step (4.13-4.18 steps/s); prefill 9.7 t/s | 411.5 ms/step (2.43 steps/s); prefill 9.0 t/s | 1.72x |
| ~220 tokens (p2 x4) | steps 249.9 / 226.6 / 240.8, prompt 12.17 s | 412.4 / 414.3 / 411.8, prompt 12.13 s | 1.72x |
| ~970 tokens (p2 x18) | steps **280.2 / 255.9 / 260.0** (avg 265.9, first incl. sync), prompt **55.02 s** | 422.9 / 427.5 / 426.4 (avg 426.1), prompt 55.33 s | **1.60x** |

- KV sync: 1k first step 280.2 vs 255.9-260.0 steady → **~20-24 ms** (was
  ~130 ms: round-97 pos=973 total 393 ms vs 266 steady); 220-token first step
  249.9 vs 226.6-240.8 → **~12-19 ms** (was ~50 ms: round-99 14-layer run
  total 378 vs stages 327; earlier 31-layer run ~126 under load).
- Parallel attention: at 1k hybrid `INF_MUSE_ATTN_PAR=0` gives `attn`
  31.4-34.8 ms and steps 294.0 / 258.4 / 273.0 vs 19.3-20.3 ms / 280.2 /
  255.9 / 260.0 with parallel → **~10 ms/step** saved; also applies to the 21
  CPU layers' attention at long ctx and to `--ngl 0`.
- llama b13171 reference (round-97 quiet window, same 973-token prompt):
  prompt 78.84 s, **633.7 ms/step**; short prompt 200-216 ms/step. Our long-ctx
  lead: **~2.3-2.5x decode**, **1.43x prefill** (round-97's "2.7x/1.36x" used
  the old metric for our number). Short prompts: still ~12-20% slower than
  llama's good window (239-242 vs 200-216). In this round's window llama
  hybrid ran anomalously slow (~805-816 ms/step short; CPU-only 380 ms vs our
  CPU 409 ms), so llama numbers are the earlier quiet-window reference, not
  same-window.

### Max-layer `--ngl 40` addendum (ctx 2048, ~7.3 GiB free)

`--ngl 40` fits **38 layers + CPU head** at default ctx now (round 97's 36 was a
tighter-VRAM window; 38 layers = 7.04 GiB weights + ~0.19 GiB KV at ctx 2048,
ctx 4096 slightly more). Steps: short 16-gen **226.1 ms/step** (default 245.6 in
same window), p2 16-gen **219.3** (default 238.8), 24-gen 220.9 (default 241.0)
= ~8% faster. Ids: short 16 and p2 **exact**; 24-gen **flips token 18**
(`...20614,26,4802,66519,38312,71048,24024,24`) - known f32-vs-Q8_K near-tie of
the 38-layer split. Default stays 31 + GPU head for parity; document `--ngl 40`
as the faster option when the 24-gen near-tie is acceptable.

## 3. Negative results / GPU ceiling probe

- GPU IQ3_XXS `unpackUnorm4x8`/`unpackSnorm4x8` + 16-entry sign-nibble LDS
  table (bytes 0x7f/0x81): gate/up 0.476 → **0.565 ms**, down 0.510 → 0.534;
  slower.
- Hoisting `db` (block scale) out of the 8-weight sum: gate/up 0.476 → 0.497,
  down 0.510 → 0.547; no gain (and changes rounding order).
- CPU `iq3xxs_dot_q8k` `vpgatherdd` grid lookup: 18-23 GB/s vs 22-27 scalar
  at 12/16 threads; grid+sign gather 16-21; 2-row pair sharing q8 loads
  3.77 ms vs 3.77 ms for two separate calls (27.0 GB/s); removed.
- **Bandwidth probe** (`muse_gemv_bench`): IQ3_XXS gate/up 0.476-0.487 ms =
  **104-107 GB/s**; IQ3_XXS down 99-100; Q4_K gate/up **109**; Q5_K gate/up
  **102-103**; Q5_K head **111-112**. Sustained 1000-iteration run (0.5-8.3 s
  per matrix) unchanged → this 6600M's effective device-memory read ceiling is
  **~105-112 GB/s** in the current machine state (spec 224 GB/s; desktop
  RX 6600 in `llm.asm` reports 197-218 GB/s, `r99_research_llm_asm.md`).
  Therefore the 2-row IQ3_XXS kernel is memory-bound here, not ALU-bound;
  llm.asm layout tricks (zero-size IQ3_XXS SoA repack Q K/4 + AUX K/8 + D
  K/128, 4 rows/wave in 256-thread WGs, factored `d*sc*sum(qx)-dmin*m*sum(x)`
  for Q5_K/Q4_K, fused gate+up+SwiGLU, split-head attention for ctx 2k+) are
  documented as future work but not expected to help until the GPU power /
  memory-clock state changes.
- Research reports added: `r99_research_llm_asm.md` (llm.asm gfx1032 kernels,
  pitfalls, 200+ GB/s on desktop 6600; RDNA2 has `v_dot*` but llm.asm doesn't
  use it), `r99_research_aidevgen.md` (aidevgen-engine = llama.cpp fork,
  Vulkan stock, no RDNA2 benchmarks, no stock GSQ-RCO IQ3_XXS release; DLD
  top-5/6, FR-Spec 65k draft vocab, BF16 ngram ideas), `r99_research_prior_art.md`
  (Rust/Vulkan engines, KV-quant, 8 GB placement).

## 4. Parity / verification

- Short 16-gen, 24-gen, p2, prompt-lookup 14/14, DFlash 14/14 ids exact;
  220/970 ids match CPU `[200007,200022,140680,328]`.
- Workspace green: engine **45 passed + 9 ignored** (new
  `attention_par_matches_serial`; new ignored `microbench_iq3_row`), gguf 7,
  model 1, serve 6, tokenizer 2 (`r98b_workspace.txt`).
- Qwen4 re-verified: ids `[11751,13,561,6511,314,9338,369,11751]`, logits
  17.591295 / 16.203796 / 16.121712; prompt 221.7 ms / 60.0 ms/step (420.1 ms
  for 7 passes). Ignored oracle tests still hardcode the old model path.
- Artifacts: `r98b_*` (verify/long/bench/dflash/qwen4/workspace), `r99_*`
  (early profiling/negative probes), scripts `r98b_verify.py`, `r98b_long.py`,
  `r99_cpu_scan.py`, `r99_llama_scan.py`.
- Checked `git status` clean after commit; no leftover processes.

## 5. Next levers (priority order)

1. **GPU attention scaling at long ctx**: `muse_attn` is one 32-lane wave per
   query head (31 waves/layer, each scanning up to 2048 tokens online). At
   ctx 2k+ split heads/K across more workgroups and/or use a two-pass LDS
   softmax (llm.asm `attn_decode_split_*` pattern; target `n_heads x n_splits
   >= ~112` WGs). Needed before raising ctx or dropping the 64-token host
   attention threshold; check with `INF_MUSE_PROF` at 2k-4k.
2. **GPU spec verify / prompt pass**: DFlash is now ~equal to CPU-only
   (2009 vs 2017 ms); a batched GPU verify/prompt forward (Q4_K/IQ3_XXS/Q5_K
   GEMMs + attention + taps) would make DFlash/prompt-lookup and CPU prefill
   clearly faster and is the path to MTP on Muse. Qwen4's batched GPU prefill
   (M6 rounds 82-94) is a template.
3. **CPU layers**: short hybrid 239 ms = ~160 ms CPU 21 layers + ~70 ms GPU
   31 layers+head; CPU-only 409 ms vs llama CPU-only 380 ms same window.
   GEMV ~25-27 GB/s (near memory limit), dispatch overhead ~28 us/call x 168
   (hybrid) / 416 (CPU-only) = 4.7 / 11.6 ms → spin-barrier pool or fewer
   dispatches could recover most of the gap; CPU attention already parallel.
4. **Long-ctx spec/verify KV sync**: batched upload is ~20-24 ms at 1k per
   sync; device-side rollback/copy (or GPU verify) avoids it.
5. **GPU kernels if the memory ceiling moves**: IQ3_XXS SoA repack + 4
   rows/wave 256-thread WG + fused gate/up+SwiGLU; 4-row Q5_K head (111 →
   target 180-200 GB/s, 8.3 → ~5 ms); Q4_K/Q5_K factored scans. Verify with
   `muse_gemv_bench` first; desktop 6600 shows 2x headroom.

## 6. Artifacts of note

- `docs/MUSE_LAYER_OFFLOAD.md` rounds 95-98 (round-98 section + revised open
  list), `docs/M6_RESULTS.md` §2.102, `docs/ARCHITECTURE.md` ADR-35,
  `README.md`, `docs/STRETCH_STATUS.md`, `docs/ENGINE_FLOW.md`,
  `docs/QWEN4_ORACLE.md`, `docs/REQUIREMENTS.md`,
  `docs/IMPLEMENTATION_PLAN.md`, `docs/m6_validation.txt`,
  `crates/inferdna2-engine/src/capabilities.rs`.
