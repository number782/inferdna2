> **ARCHIVED milestone report (M0-M5, historical).** Active current state: [STATUS.md](../../STATUS.md), [INDEX.md](../../INDEX.md).

# M2 results — paged KV cache, batched prefill, split-K attention

**Status: complete for the dense bring-up model.** Validated 2026-12-17 on RX 6600M
(`gfx1032`, Windows, Adrenalin 26.11.2) with `Qwen3-0.6B-Q4_K_M.gguf`. Raw evidence:
[m2_validation.txt](m2_validation.txt) (scratch outputs in `tools/ref/`, gitignored).
The 30B MoE engine remains M3; 128K/`q4` KV and the 4K prefill throughput target are M4.

## What was built

| area | M2 implementation |
|---|---|
| **KV cache** | Paged 64-token blocks: `[layer][phys_block][kv_head][tok_in_block][row]`, block table `[logical_block] -> phys_block` in a device buffer (preallocated identity blocks for single-stream; allocator can grow in M3/M5). `--kv f16` (row = `head_dim*2` B) and `--kv q8` (row = `[f16 absmax/127 scale per 32 elems][int8 quants]`, `nblocks*2 + head_dim` B = 8.5 bits/elem). Row-major per-head block layout gives contiguous 64-row tiles for attention. |
| **KV write** | `kv_store_f16`, `kv_store_q8`: append `n_tokens` per (head) from f32 buffers into the paged cache; q8 quantizes 32-element blocks in-kernel (`d = absmax/127`, round-to-int8, f16 scales packed as words). RoPE is applied in place before K store; V stored directly. |
| **Prefill** | Prompt split into chunks (default 128 tokens, `--chunk`). Per chunk: embedding-row dequant for all tokens → per layer batched RMSNorm (`count=M`) → tiled quantized **GEMM** for Q/K/V → batched per-head QK-norm → batched RoPE → KV store → **causal prefill attention** → O GEMM + residual → FFN norm → gate/up GEMMs → SiLU-mul → down GEMM + residual. Final norm + lm_head GEMV run on the last token only (1-token GEMV, not 16×16 GEMM). |
| **GEMM** | `gemm_q4_k`, `gemm_q6_k`: 16 tokens × 16 outputs per workgroup (256 threads, one output element/thread); X K-tile `[16×256]` staged in 16 KB LDS per 256-element superblock; each thread dequantizes one weight superblock from global (shared via L1 by the 16 token threads); 2–4 independent accumulators for ILP. K must be a multiple of 256. |
| **Prefill attention** | `attn_prefill_f16/q8`: one wave32 workgroup per (query head, query token), causal loop over positions `0..=base_pos+tok`, online softmax, GQA mapping, `1/√head_dim`, paged-block lookup. |
| **Decode attention** | `attn_decode_split_f16/q8` + `attn_reduce`: split-K over positions (~64 positions/split, up to 64 splits), one WG per (head, split) → unnormalized partial `(m, l, acc)` → reduce over splits. `INF_MAX_SPLITS=1` disables splits for validation. |
| **Scheduling** | Grouped dispatches: barriers only at real data dependencies (Q/K/V GEMMs batched; q/k norm, rope, KV store batched). Decode ~12 barriers/layer vs M1 ~18; prefill ~12/layer amortized over 128 tokens. |
| **CLI** | `--kv q8|f16`, `--chunk N`, `--ctx N` (default 4096 in CLI for quick 0.6B runs; 16384 verified), `--ids-file path` (comma/whitespace token ids, for long prompts/benchmarks). `INF_MAX_SPLITS`, `INF_TIMING`, `INF_SKIP_LM` debug env vars. |

`attn_decode.comp` / `store_vec.comp` from M1 remain compiled as the fp32 small-case
reference kernel; the engine no longer uses them.

## Validation (independent oracle: `scripts/qwen3_ref.py`, fp32 KV)

**f16 KV** is close to the fp32 reference; **top-5 ordering matches at every tested
length**, top-1 agrees, greedy ids match where compared:

| prompt | ours top-5 (f16) | reference top-5 (fp32) |
|---|---|---|
| 9 tok, `--chunk 4` (multi-chunk) | 15.250128 / 14.921012 / 14.782526 / 14.418013 / 14.350910 | 15.249179 / 14.921086 / 14.782695 / 14.419034 / 14.349091 |
| 64 tok | 21.336956 / 15.571001 / 15.318344 / 14.573915 / 14.446536 | 21.339403 / 15.570841 / 15.316278 / 14.572899 / 14.441701 |
| 128 tok | 24.997635 / 13.891073 / 13.748253 / 13.481988 / 13.442768 | 24.999161 / 13.890566 / 13.747322 / 13.480229 / 13.442073 |
| 520 tok | 23.583794 / 16.026714 / 14.463448 / 13.921371 / 13.891185 | 23.579691 / 16.021339 / 14.462820 / 13.916172 / 13.890108 |

- Greedy ids 9-token (all three formats / chunk sizes): `[21927, 11, 1879, 0, 576, 3974]`
  = reference. 64-token id `34208` and 128-token id `5562` = reference top-1; 520-token
  ids `[576, 3974, 13876]` (reference top-1 `576`).
- **Split-K equivalence:** at 520 tokens (9 splits) and 4096 tokens (64 splits), default
  vs `INF_MAX_SPLITS=1` produce identical top-5 / greedy ids; only timing differs.
- **q8 KV** (default): keeps top-1 and greedy ids on all tested prompts
  (9/64/128/520/4096 + chat), but logit noise vs fp32 is ~0.02–0.2 (e.g. 64-token top-1
  `21.548` vs `21.339`; 128-token `24.978` vs `24.999`); top-5 tail can reorder
  (e.g. "jumped"/"dogs" entering). This is lossy-KV behaviour, not a bug; use
  `--kv f16` for strict parity work. Multi-prompt top-1 agreement stats (the ≥97 %
  acceptance metric) belong with the M3/M5 harness.
- ChatML (q8): `What is 2+2?` → `2 + 2 = 4.`; ids identical to M1/fp32.
- 16K-context smoke: `--ctx 16384` q8 (≈1.0 GiB KV for 0.6B) runs; 64-token prompt OK.

## Performance (0.6B, q8 KV, chunk 128; timings vary ~1.6× between batches on the dev
laptop, likely GPU power/clock state — compare within a run)

| prompt/ctx tokens | prefill | decode step |
|---:|---:|---:|
| 64–128 | ~3.5 ms/tok (~280–290 tok/s) | ~15.4 ms (ctx ~10–130) |
| 480–520 | ~5.9–6.0 ms/tok (~165–170 tok/s)* | 33.1–33.7 ms |
| 1024 | ~6.4 ms/tok (~155 tok/s) | 38.2 ms |
| 2048 | ~7.1 ms/tok (~141 tok/s) | 38.3 ms |
| 4096 | ~8.7 ms/tok (~115 tok/s) | 43.1 ms |

\* 520 prefill was 1.9 s (~272 tok/s) in an earlier, faster-clock batch; 2048 was 8.8 s
(~231 tok/s) there. Relative scaling is consistent: decode stays ~flat from 480 to 4096
because split count grows with context; prefill per-token cost grows with prompt length
because prefill attention is O(T²) with per-(head, token) workgroups.

- **Split-K tuning:** original 512-positions/split target gave 480 ctx decode 68 ms
  (1 split, 16 WGs, latency-bound). Retuned to ~64 positions/split: 480 → 33.7 ms,
  1024 → 38.2 ms, 2048 → 38.3 ms, 4096 → 43.1 ms; 4096 without split-K = 298 ms (7×).
- **Barrier/dispatch reduction:** decode step 17.3 → 15.4 ms at short context (11 %);
  19-token ChatML prefill 236 ms (M1 token-by-token) → 76 ms (M2 batched), ~3.1×.
  Even a 1-token "prompt" goes through the GEMM prefill path (~25 ms).
- **Where the time goes (measured/estimated):** prefill GEMM ~0.33 TFLOPS effective
  fp32 (16×16 tile, 16 threads sharing an L1-cached weight row, ~6–8 instructions per
  weight element); at 4096 the attention share is large (≈20 s of the 36 s vs ≈14 s
  GEMM). Decode base (non-attention) ≈15 ms; decode attention at 4K adds ≈28 ms.

## Findings for M4 (and M3 constraints)

1. **Prefill GEMM is the main prefill lever**: int8 `dotPacked4x8AccSatEXT` GEMM (M0:
   21–24 TOPS) + larger K-tiles/double-buffered LDS + better weight reuse should move
   prefill from ~280 to 600–900+ tok/s. Current fp32 GEMM is ~0.33 TFLOPS effective.
2. **Prefill attention is O(T²) with one WG per (head, token)** and re-reads K/V for
   each query head (GQA group = 2 for 0.6B, 4 for 30B): at 4K it dominates prefill and
   at 16K would be worse. M4: tiled flash-attention (K/V tiles staged in LDS, shared
   by a GQA group of query heads), block-wise causal loop; budget ~10×.
3. **Decode attention GQA redundancy**: one WG per query head re-reads the same K/V row
   `group` times (2× for 0.6B, 4× for 30B). M4: one WG per (kv_head, split) handling all
   query heads in the group (K/V loaded once per group, 4 dot products per lane) →
   cuts KV traffic 2–4× and is required to stay within ~1.5× of bandwidth expectation
   for the 30B model at 16K.
4. **q8 KV** is fine for greedy stability on tested prompts; keep f16 as the strict
   parity mode. `q4` (KIVI-style) and `seal2` for 128K are not implemented yet — the
   current paged q8 KV at 128K would be ~6.4 GiB on 30B (K+V), over the 8 GiB budget;
   128K needs q4/seal2 (M4/M6) as planned.
5. **Split-K / reduce infrastructure** works and is cheap (1 partial buffer, tiny
   reduce kernel); MAX_SPLITS=64 caps attention parallelism at 1024 WGs. For 30B
   (32 heads → 64×32 = 2048 WGs at 16K) even better.
6. **Timing variance** on the 6600M dev box is large between batches; `inf bench`
   should pin/print GPU clocks/thermal context and repeat runs (M5).
7. **Weight buffer still <4 GiB** whole-model upload (fine for 0.6B). M3 replaces it
   with resident pool + expert arena/streaming; `--kv q8` KV at 16K for 30B ≈ 0.80 GiB
   (+0.40 GiB if f16 → 1.6 GiB), leaving ~5+ GiB expert cache per the budget.

## Next: M3 — MoE streaming engine (the core milestone)

Per [IMPLEMENTATION_PLAN.md](../PLAN_OLD.md) M3, unchanged in scope:
Qwen3-30B-A3B GGUF (start download early, ~18.5 GB; inspect tensor/quant mix, add any
needed Q5_K/Q8_0/F16 matrix paths), MoE tensor roles + router/top-8, fused MoE decode
kernel, grouped GEMM prefill, expert slot cache (pinned hot set + LRU, per-layer caps,
timeline-tagged in-flight slots), direct DMA import of the host expert arena (M0
verified), per-layer coherent-poll readback + host routing/orchestration, telemetry
(hit rate, bytes/token, PCIe), `inf calibrate` seed, parity and decode tok/s measurement.
M4 then folds in int8 GEMM, tiled flash-attention, GPU-side GQA sharing, q4/128K, and
the 4K/16K throughput targets.
