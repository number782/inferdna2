# Qwen4-35B-A3B: batched prompt prefill (B=8..32) and MTP vs DFlash2 — engineering assessment

Task: `task-6`. Scope: read-only inspection of the working tree, GGUF metadata/tensors,
the built CLI, and tracked measurements. No production edits, no full Qwen4 runs, no
commits; this report is the only file written.

**Snapshot / caveats.** HEAD `bcc2e7a` ("Round 125 …") plus **uncommitted working-tree
edits by other tracks** at 2026-12-24 14:00–14:10 AEST (`qwen4_gpu.rs`, `kernels/lib.rs`,
`moe.rs`, `serve`, tokenizer, and a new `shaders/qsa_attend_rows*.comp` row-oriented QSA
prototype — see §2.6). Line numbers in the modified files were re-checked at write time
and may move again; **function/kernel names are the stable anchors**. Paths are repo-root
relative unless linked. Model: `S:\qwen4\qwen4-35b-iq3\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-0000{1,2}-of-00002.gguf`.

**One-line verdict.** Do batched prefill first (B=16; target **12–20 s** for the 2058-token
prompt, 2.6–4.4×; **25–42 s** for 4096). It is the large, near-certain win and builds the
batched forward that both MTP and DFlash2 need. Then MTP (`blk.40` is already in shard 1,
30 tensors, 464.24 MiB, ~0 extra device weights) before DFlash2. DFlash2 is **not** ruled out
by 8 GB memory: ~0.30 GiB device + 242.5 MiB host-visible tables, against ~1.3–1.5 GiB
quiet headroom at ctx 4096 — the blockers are the extra 5-layer Q8 drafter/selector/tap
engineering and unmeasured acceptance on this GSQ-RCO file.

---

## 1. Current prefill / wiring inventory

### 1.1 Geometry and weights (evidence: `inferdna2 gguf`, `inferdna2 q4`, `docs/MODELS/qwen4.md:9-27`)

| Item | Value |
|---|---|
| Arch / shards / tensors | `qwen4exp`; 2 shards; 912 tensors; 35,560.0 MiB; metadata in shard 1 |
| Blocks | `block_count=41`, `nextn_predict_layers=1` → **40 main layers** (`blk.0..39`) + MTP `blk.40`; model loader does `n_layers = block_count - nextn` (`crates/inferdna2-model/src/lib.rs:728-735`) |
| Layer types | 30 GDN (all except 3,7,11,…,39) + 10 QSA full-attention (3,7,11,15,19,23,27,31,35,39) |
| Dims | hidden 2048; 16 q / 2 kv heads, head_dim 256; partial RoPE 64 dims, theta 1e7; indexer 4 heads × 128, `top_k` 2048, kpool 4; mHC 4 streams, rank 256; MoE 256 experts top-8, ff 512 + shared 512; PLE at layer 1 (ngram 3 × 8 heads, emb 128, conv 4); vocab 248,320; token_embd BF16; output head Q6_K 417,177,600 B (397.9 MiB) |
| Quant histogram | BF16 78 / F32 335 / IQ1_M 2 / IQ2_S 22 / IQ2_XS 9 / IQ2_XXS 11 / IQ3_S 66 / IQ3_XXS 10 / IQ4_XS 20 / Q4_K 31 / Q5_K 37 / Q6_K 10 / Q8_0 281 (Q8_0 includes the 20,752.4 MiB PLE table) |

Per-role dense weight types (40 main layers, from tensor dump; counts exclude `blk.40`):

| Role | Shape (in→out) | Types (layer count) | Bytes/layer |
|---|---|---|---|
| GDN `attn_qkv_gate` | 2048→12288 | Q4_K 6, Q5_K 14, IQ4_XS 10 | 14.2–17.3 MB |
| GDN `ssm_beta_alpha` | 2048→64 | BF16 30 | 0.26 MB |
| GDN `ssm_out` | 4096→2048 | Q6_K 7, Q5_K 16, Q4_K 3, IQ4_XS 4 | 4.7–6.9 MB |
| QSA `attn_q` | 2048→8192 | IQ4_XS 6, Q5_K 3, Q4_K 1 | 8.9–11.5 MB |
| QSA `attn_k`, `attn_v` | 2048→512 each | BF16 (all 10) | 2.1 MB each |
| QSA `attn_output` | 4096→2048 | Q4_K 4, Q5_K 4, Q6_K 2 | 4.7–6.9 MB |
| QSA indexer `q_proj`, `k_proj` | 2048→512 / 2048→128 | BF16 (all 10) | 2.1 / 0.52 MB |
| mHC attn+ffn `down_inject` | 8192→260 | Q8_0 ×2 | 2.26 MB each |
| mHC attn+ffn `up` | 256→8192 | Q8_0 ×2 | 2.23 MB each |
| Router `ffn_gate_inp` | 2048→256 | F32 (all 40) + F32 shexp gate vector | 2.1 MB |
| Shared expert `gate/up/down` | 2048→512, 2048→512, 512→2048 | Q8_0 (all 40) | 3.3 MB total |
| PLE `key`, `value` | 2048→8192 / 2048→2048 | BF16 in GGUF; **dequantized to f32 host + device** (80.1 MiB) | 80.1 MiB (layer 1 only) |
| Routed experts `gate/up` | 2048→512 ×256 | IQ3_S 18, IQ2_S 9, IQ2_XXS 5, IQ2_XS 4, IQ3_XXS 3, IQ1_M 1 | ~0.27–0.59 MB ×2 per expert |
| Routed experts `down` | 512→2048 ×256 | IQ3_S 30, IQ2_S 4, IQ3_XXS 4, IQ2_XS 1, IQ2_XXS 1 | 0.31–0.59 MB per expert |

Routed expert byte total (40 layers) = 12,108,955,648 B (11,548 MiB); one expert across all
40 layers = **45.11 MiB** (`cache_data_for(90)=4,059.8 MiB`, matching the docs' 4,060 MiB /
90 slots). The 90-slot cache is the largest that fits the `<4 GiB` u32 offset cap
(`qwen4_gpu.rs` `CACHE_SLOTS_MAX=256`, `CACHE_MAX_U32_BYTES`, auto-fit with
`CACHE_RESERVE_BYTES=512 MiB` and QSA reserve; docs `qwen4.md:78`).

### 1.2 What one token actually executes today

Prefill is **token-by-token** (`Qwen4Cpu::prefill` → `step_inner(t, need_head=false)` for
non-final tokens; `crates/inferdna2-engine/src/qwen4_cpu.rs:758-765,1045`). Round 117
skipped the final mHC/lm_head combine/readback and host wait for non-final tokens; round
118 drains the deferred ring before the next token's host uploads. Each token still runs the
full 40-layer loop (`qwen4_cpu.rs:1123-1382`):

- **PLE (layer 1):** host n-gram lookup in the 20.3 GiB Q8_0 table → 2048 f32 emb; GPU pipe
  `gemv_f32` key/value on f32 weights + `mhc_norm`/`ple_gate`/`ple_norm_gated`/`ple_conv_add`
  (`qwen4_gpu.rs` `ple_pipe`/`ple_pipe_deferred`; f32 PLE weights uploaded in `init_ple`).
- **mHC read (every layer, attn and ffn):** `mhc_norm` (4 streams × 2048) → down GEMV
  `[8192,260]` Q8_0 → `mhc_lo` (rank 256 + 4 inject) → up GEMV `[256,8192]` Q8_0 →
  sigmoid-gated stream mean (`mhc_stage`, `qwen4_gpu.rs:3094`); attn/ffn combines are
  barriered around the next pipe (`mhc_combine`).
- **GDN (30 layers):** `gdn_layer_gpu` (`qwen4_gpu.rs:3528`) in one deferred ring submit:
  qkv_gate GEMV `[2048,12288]`, beta/alpha GEMV `[2048,64]` BF16, `q35_conv` (k=4),
  `q4_delta_gnorm` (fused delta rule + gated RMSNorm), ssm_out GEMV `[4096,2048]`, then
  combine + ffn mHC + router + MoE. GDN state is device-resident: conv 30×8192×3 f32 =
  2.95 MiB, delta 30×32×128×128 f32 = 62.9 MiB (`qwen4.md:21`).
- **QSA (10 layers):** `qsa_layer_gpu` (`qwen4_gpu.rs:4516`): mHC read → 5 projections
  (`idx_q`, `idx_k`, `wq`, `wk`, `wv`) → `record_qsa_attn` (prep → select → split-K attend →
  merge, all on GPU since r107/r122/r124) → wo GEMV → combine → ffn mHC → router → MoE.
  QSA history/pool state: q8_0 50 MiB @ctx 4096, 200 MiB @16k, 400 MiB @32k; f16 85/340/680
  (`qwen4.md:69-79`).
- **MoE (every layer):** GPU-decided per token (`record_moe_gpu`, `qwen4_gpu.rs:3304`):
  `moe_select` (256-thread top-8 + softmax + DLD + exact LRU cache state) → `moe_cache_copy`
  (arena→cache uvec4 for misses, ~7 GB/s) → meta-driven batched GEMVs
  (`gemv_iq_gateup`/`gemv_q8_gateup`, `gemv_iq_down8`, `gemv_iq_extra_batch`; 8 routed
  experts in parallel, grid z=expert) → `moe_reduce_mix_dev`. 90 slots/layer; steady
  ~1.25 misses/layer ≈ 30–40 misses/token ≈ ~50 MB/token, ~6–8 ms/token DMA at ~6.5 GB/s
  (`qwen4.md:78`; ADR-39/41/42/43 in `docs/HISTORY/ADR_LOG.md`).
- **Head (final token only):** `finish_head` = head mHC (`output_hc_norm` + BF16
  `output_hc_down/up` GEMV) → Q6_K `output.weight` GEMV [2048,248320] + readback.

`finish_head` is skipped for non-final tokens; `prefill_with_snapshots`
(`qwen4_cpu.rs:815-839`) is the same loop with full-state snapshots saved at requested
positions (`Q4SN`: GDN conv/delta, PLE history, QSA K/V 0..pos + pool + raw ring, tokens).
`--spec` is not wired for Qwen4; `blk.40` is never loaded (`capabilities.rs:118,804-807`;
`qwen4.md:95,48`).

### 1.3 Kernel inventory relevant to batching

`gemm_*` (all f32-in/f32-out, **16-token M tile**, 16 KB LDS `xs[4096]`, K must be a
multiple of 256; `shaders/gemm_*.comp`, created in `crates/inferdna2-kernels/src/lib.rs`):

| Kernel | Coverage | Tile |
|---|---|---|
| `gemm_q4k` / `gemm_q4k_n64` | Q4_K | 16×32 / 16×64 |
| `gemm_q5k` / `gemm_q5k_n64` | Q5_K | 16×32 / 16×64 |
| `gemm_q6k` | Q6_K | 16×32 |
| `gemm_q8k0` / `gemm_q8k0_n64` | Q8_0 | 16×32 / 16×64 |
| `gemm_iq` / `gemm_iq_n64` | IQ2_S, IQ3_XXS, IQ3_S (`ty` 1/2/3) | 16×32 / 16×64 |
| `gemm_iq2s_n64`, `gemm_iq3x_n64`, `gemm_iq3s_n64`, `gemm_iq4xs_n64`, `gemm_iq4nl_n64` | type-specialised 16×64 | 16×64 |
| `gemm_f32` | f32 weights (router, PLE, alpha/beta GEMMs) | 16×16, K multiple 256 |

**Missing for Qwen4 dense projections: BF16 GEMM.** No `gemm_bf16` exists. BF16 matrices
needed in batch: QSA `wk`/`wv` (2.1 MB each, 10 layers), indexer `q_proj`/`k_proj`
(2.1/0.52 MB, 10 layers), GDN `ssm_beta_alpha` (0.26 MB, 30 layers), and (only if the MTP
head mix or PLE were batched) `output_hc_down`/`up`. Total ~68 MiB of weights; a dedicated
`gemm_bf16` (f32 accumulate; f16/bf16 → f32 in registers; no native BF16 ALU needed on
gfx1032) is the clean fix; dequantising these matrices to f32 at open (+~136 MiB VRAM,
then `gemm_f32`) is the cheap fallback. Note `gemm_f32` requires K % 256 == 0; all the above
match (`1024`? no: GDN beta K=2048, QSA K=2048, mHC K=8192/256, PLE K=2048, router K=2048,
shared K=2048/512).

**GDN recurrence is already multi-token.** `q35_conv` (state advances token-by-token,
`count`), `q35_delta` and `q4_gnorm` (one WG per V head loops over `count` tokens), and
`q4_delta_gnorm` (push includes `count`, `shaders/q4_delta_gnorm.comp:9-10`) all accept
`count=m`. qwen35moe already dispatches them with `m` up to 16
(`qwen35moe.rs:3079-3104`). Qwen4 currently passes `count=1`; a batched GDN layer can
therefore reuse these kernels with `count=m` and a per-token input layout. Verify rollback
has a ready pattern in `qwen35.rs` (`Ckpt`, `ensure_ckpt`, `q35_conv_ck`/`q35_delta_ck`/
`q35_delta_restore`, `q35.rs:566-574,1368-1428`).

**QSA prep/select/attend are per-token** (`qsa_prep`, `qsa_select`/`qsa_select_score` +
`qsa_select_topk`, `qsa_attend_split` + `qsa_attend_merge`). They are row-position and
row-selection dependent; the working tree has an uncommitted prototype
`shaders/qsa_attend_rows.comp` + `qsa_attend_rows_merge.comp` (8 query heads per KV-head
WG, split-K, "round 126 prototype") plus `qwen4_gpu.rs` dispatch/bench hooks. This is
complementary to batching and potentially useful for verify rows; do not assume it has
landed or passed production A/B yet.

**Grouped routed MoE coverage is partial for Qwen4:**
- `moe.rs` has a grouped-by-expert prefill path (`encode_expert_group`,
  token lists + grouped GEMM + `moe_group_accum`; capabilities card lists
  Q4_K/Q6_K/IQ3_XXS/IQ3_S/IQ4_XS) for **qwen3moe/ernie4_5-moe**, with a different
  activation/layout and no Q4/QSA plumbing. Its `moe_group_gemm_*` are Q4_K/Q6_K only.
- `qwen35moe`'s grouped routed path uses `moe_group_gate_up_iq` (header: **IQ2_S only**,
  up to 4 routed token pairs per tile) and `moe_group_down_iq` (`ty` 2=IQ3_XXS,
  4=IQ4_XS), plus `moe_group_reduce`; wired with a host `GrpBatch` plan
  (`qwen35moe.rs:2520-2625,2703-2721`).
- Qwen4 needs: gate/up **IQ3_S 18, IQ2_S 9, IQ2_XXS 5, IQ2_XS 4, IQ3_XXS 3, IQ1_M 1**;
  down **IQ3_S 30, IQ2_S 4, IQ3_XXS 4, IQ2_XS 1, IQ2_XXS 1**. So the dominant IQ3_S
  gate/up + down (30 layers' down), IQ2_S down, and all extra-IQ types (IQ2_XXS/IQ2_XS/
  IQ1_M) have **no Qwen4-ready grouped kernel**. A generic grouped IQ GEMM keyed by a type
  code (reuse the block decoders from `gemm_iq*` and `gemv_iq_extra`), or extending the
  qwen35moe pair-tile kernels with new `ty` paths and Qwen4 layouts, is the main new kernel
  work. `moe_group_gemm_q4k` can cover the single Q4_K–expert layer (`blk.40`; the 40 main
  layers have no Q4_K routed experts — see the type table above).
- Qwen4's expert **cache** is per-layer 90 slots with an LRU (GPU-decided on the token
  path). For a batched path, expert selection can be done on the host from `gemm_f32`
  router logits (qwen35moe pattern), with a host-side LRU/cache-slot mirror; cache state
  affects only DMA/performance, not results, so the batched and token paths may keep
  independent cache histories. Must mirror `moe_select` tie/order + DLD semantics
  (`logit desc, id asc`, DLD default off) or results can differ at near-ties.

### 1.4 Blueprints already in tree

- **qwen35moe layer-major chunked prefill** (`qwen35moe.rs:122-123,155-189,2994-3108,
  3174-3322,3407-3430`): `MOE_BATCH_MAX=16`; for each layer, one submit runs batched
  attention/GDN + post-norm + router (`gemm_f32`, host readback) + shared-expert GEMMs for
  all `m` rows; routed MoE is grouped (`plan_grouped_moe`/`record_grouped_moe`, unique
  misses DMA'd once, up to 4 member pairs per tile) or per-token fallback; residual rows
  stay in `batch.bx/bxn`; `prefill` chunks at 16; `prefill_with_snapshots` ends chunks at
  snapshot points; `INF_Q35MOE_BATCH=0` disables; fallback when `m==1` or MTP active.
- **qwen35 dense MTP**: `Mtp` weights + `verify_drafts` with per-token GDN state
  checkpoints (`Ckpt`, 16 slots) and replay fallback (`qwen35.rs:566-574,1368-1439`).
- **qwen35moe MTP**: `MtpMoe` (`blk.N` Q8_0 attention + shared expert, Q3_K experts staged
  per draft) but verification is sequential/exact (no speedup) — `qwen35moe.rs:464-732,
  1781-1818`; not a perf template, but a wiring template for `--spec mtp` and verify
  snapshot/restore.
- **moe.rs grouped prefill** (qwen3moe/ernie): token lists + grouped GEMM + `moe_group_accum`
  + transfer overlap — the closest blueprint for a host-driven grouped expert plan.

### 1.5 Measured baseline and rough decomposition

Same-window measurements (RX 6600M 8 GB, loaded desktop; `qwen4.md:55-64`, r122/r125 handoffs):

| Case | Prefill | Decode |
|---|---|---|
| 2058 tokens, ctx 4096 | **52.56 s** (25.54 ms/token avg; radix on, split-K on); 52.77 s radix-off; 56.94 s split-off; 60.5 s pre-r117 headless | **32.7 ms/step** (36.7 split-off; 32.3 radix-on retest) |
| 4096 tokens, ctx 8192 | **110.36 s** (26.94 ms/token; 113.68 s radix-off) | **31.3 ms/step** (34.8 radix-off; ~31–32 ms retest) |
| short prompt, 48-gen | ~284 ms prompt | 32.5–33.2 ms/step |

The per-token cost is nearly constant (25.5 vs 26.9 ms/token; decode 32.5 short vs 32.7 at
2k), i.e. **prefill is weight-read / MoE / recurrence bound, not O(n²) attention bound**.
Round 122 split-K saved 4.38 s prefill (2.13 ms/token avg; 4.0 ms/step on decode at 2058);
round 125 radix saved 3.31 s at 4096 and 0.21 s at 2058. So QSA attention+select+indexer is
now a minor share at 2k (order ~1–2 ms/token at 2k) and a larger tail cost at 4096.

Approximate component bands (r102–r104 anchors + the round-122/125 deltas; sums are
approximate because later fusions/deferral shifted them and are not re-profiled in full):

| Component | Approx. per token | Batching effect |
|---|---|---|
| GDN projections + recurrence + GDN mHC | ~12–13 ms (r104 "near DRAM floor 12.6 ms") | projections (qkv/out) amortise B×; recurrence (conv/delta/gnorm) stays per-row but is cheap; dense reads ~600 MB/token |
| MoE: routed expert GEMVs + shared + reduce | ~10–14 ms non-DMA (r104 ~14 ms; later fusions/deferral reduce) | routed weights read once per member ~2.1× at B=16 (routing spread), shared/expert-DMA amortise; active expert bytes ~490 MB/token |
| Expert DMA misses | ~6–8 ms (~30–40 misses/token, ~50 MB/token, ~6.5 GB/s) | unique misses loaded once per chunk; gain depends on routing skew/cache |
| mHC reads (40 layers × 2) + PLE | ~2–4 ms (mHC dense ~360 MB/token; PLE ~80 MB + host lookup) | GEMM amortises; elementwise/host n-gram lookup stays per-row |
| QSA attention + select + indexer | ~1–2 ms at 2k; ~3–5 s total at 4096 | per-row work: little B× gain; only sync/launch savings unless rows are packed |
| Head | ~2–3 ms (last token only in prefill) | not batched in prefill; for verify, batched `gemm_q6k` reads 398 MiB once for k rows |

Sanity check on active weight traffic: dense layer weights ~1.35 GB/token
(GDN ~600 MB, QSA ~230 MB, mHC ~360 MB, PLE 80 MB, router 84 MB, shared 132 MB) + routed
experts ~9 MB/layer ×40 ≈ 360–490 MB/token + DMA ~50 MB → ~1.7–1.9 GB/token; at 25.5 ms/token
that is ~70 GB/s effective, consistent with the measured dequant/GEMV ceilings (quant
kernels ~30–70 GB/s; Q8_0 ~130–200 GB/s; r101/r103/r104).

---

## 2. Batched prompt prefill (B=8..32)

### 2.1 Recommended shape and schedule

- **B = 16** (matches the GEMM M tile and `MOE_BATCH_MAX`). B=8 works with the same kernels
  (masked rows) if scratch/VRAM or acceptance argues for smaller chunks. **B=32 is not
  free**: the 16-token GEMM tiles stage 16 KB of X in LDS; a 32-token tile would need 32 KB
  (the entire shared-memory budget) or a new weight-stationary loop over two token tiles
  inside one dispatch to reuse each weight load. Until such a kernel exists, B=32 = two
  B=16 chunks for dense projections (no extra dense gain), with a possible modest gain only
  from MoE grouping (more members per expert). Start at B=16; evaluate B=32 only if the
  profiler shows MoE-bound.
- **Layer-major** (qwen35moe pattern): hold `m` residual rows (`m × 4 × 2048` f32 = 0.5 MiB
  at m=16) and row-major activation buffers; for each layer run its batched projections +
  per-token recurrence/attention + grouped MoE, then the next layer. Token-major would
  re-read all weights per token and defeat the purpose.
- **Chunking:** `m = min(16, remaining)`, disabling batching for `m == 1` (or a short tail
  can run the token path); only the final token of the whole prompt runs the head.
  For `prefill_with_snapshots`, end chunks at snapshot positions (default snapshots every
  16 tokens; arbitrary `snap_after` list → split chunks at those indices), call
  `sync_gpu_before_host` + snapshot after the chunk, and keep `pos` semantics identical.
- **Kill switches/fallback:** `INF_QWEN4_BATCH=0` (token path), an independent
  `INF_QWEN4_GROUPED_MOE=0`, and automatic fallback to token-by-token if batch scratch
  allocation fails or a shape/type is unsupported. Keep `INF_QWEN4_HOST_MOE` bit-exact
  path untouched.

### 2.2 Per-layer op matrix: today vs batched

Legend: ✓ = existing kernel covers it; **new** = kernel/glue must be written. "Today" is
always a GEMV (plus tiny per-token elementwise kernels) from the resident `dense` buffer.

| Layer/op | Weight type(s) | Today | Batched primitive | Status |
|---|---|---|---|---|
| mHC attn/ffn down | Q8_0, [8192,260] | `gemv_q8k0` | `gemm_q8_0` (N=260 needs OOB guard; verify) | ✓ (check N guard) |
| mHC attn/ffn up | Q8_0, [256,8192] | `gemv_q8k0` | `gemm_q8_0` (K=256 = 1 tile) | ✓ |
| mHC norm/lo/mixed/combine | — (elementwise, 4 streams) | `mhc_norm`/`mhc_lo`/`mhc_mixed`/`mhc_combine` | batched-row variants or per-token loop over rows | **new** (small; vector work not weight-bound) |
| GDN `qkv_gate` | Q4_K/Q5_K/IQ4_XS, [2048,12288] | `gemv_*` | `gemm_q4k`/`gemm_q5k`/`gemm_iq4xs_n64` | ✓ |
| GDN `beta_alpha` | BF16, [2048,64] | `gemv_bf16` | **`gemm_bf16`** (or keep per-row GEMV; only 0.26 MB) | **new** |
| GDN conv | F32 aux, count | `q35_conv` count=1 | `q35_conv` count=m (state advances in order) | ✓ |
| GDN delta+gnorm | F32 state | `q4_delta_gnorm` count=1 | `q4_delta_gnorm` count=m (or `q35_delta`+`q4_gnorm` count=m) | ✓ |
| GDN `ssm_out` | Q6_K/Q5_K/Q4_K/IQ4_XS, [4096,2048] | `gemv_*` | `gemm_q6k`/`gemm_q5k`/`gemm_q4k`/`gemm_iq4xs_n64` | ✓ |
| QSA `wq` | IQ4_XS/Q5_K/Q4_K, [2048,8192] | `gemv_*` | `gemm_iq4xs_n64`/`gemm_q5k`/`gemm_q4k` | ✓ |
| QSA `wk`, `wv` | BF16, [2048,512] each | `gemv_bf16` | **`gemm_bf16`** | **new** |
| QSA indexer `q_proj`, `k_proj` | BF16, [2048,512]/[2048,128] | `gemv_bf16` | **`gemm_bf16`** | **new** |
| QSA `wo` | Q4_K/Q5_K/Q6_K, [4096,2048] | `gemv_*` | `gemm_q4k`/`gemm_q5k`/`gemm_q6k` | ✓ |
| QSA prep/select/attend | q8_0 K/V history, indexer | per-token `qsa_prep`/`qsa_select*`/`qsa_attend_split` | per-row (loop or batched-row variants); see §2.3 | **new/partial** (row-attention prototype in tree) |
| PLE key/value | f32 (dequantized), [2048,8192]/[2048,2048] | `gemv_f32` | `gemm_f32` (M=m, K=2048) | ✓ |
| PLE n-gram lookup + gate/conv | host + elementwise | `ple_embedding` + `ple_gate`/`ple_norm_gated`/`ple_conv_add` | host gather for m rows; elementwise batch or per-row | **new** (small) |
| Router | F32, [2048,256] | `gemv_f32` | `gemm_f32` → host logits readback | ✓ |
| Shared expert gate/up/down | Q8_0, [2048,512]/[512,2048] | `gemv_q8_gateup`/`gemv_q8k0` | `gemm_q8_0` ×3 + batched SiLU/gate | ✓ (gate fuse becomes 2 GEMMs + elementwise) |
| Routed experts gate/up | IQ3_S 18, IQ2_S 9, IQ2_XXS 5, IQ2_XS 4, IQ3_XXS 3, IQ1_M 1 | `gemv_iq_gateup`/`gemv_iq_extra_batch` (8 experts, z) | grouped-by-expert multi-member GEMM + fused SiLU | **new** (dominant gap) |
| Routed experts down | IQ3_S 30, IQ2_S 4, IQ3_XXS 4, IQ2_XS 1, IQ2_XXS 1 | `gemv_iq_down8`/extra batch | grouped-by-expert multi-member GEMM | **new** |
| Expert cache/DMA | arena→cache | `moe_select` + `moe_cache_copy` per token | host- or GPU-built group plan; unique misses DMA once per chunk; host-side LRU mirror or reuse of GPU meta | **new glue** |
| Head mix + `output.weight` | BF16 mix, Q6_K [2048,248320] | `gemv_bf16`/`gemv_q6k` | prefill: last token only, unchanged; verify: `gemm_q6k` over k rows (read 398 MiB once) | ✓ for verify |

**Bottom line on dense coverage:** every dense projection type in the 40 layers is covered
by an existing `gemm_*` **except BF16** (one new `gemm_bf16`). The gaps are (i) batched
elementwise/mHC/PLE rows, (ii) QSA row-variable prep/select/attend, (iii) **grouped routed
MoE for Qwen4 IQ types**, (iv) host plan/cache glue.

### 2.3 Detailed design notes and kernel gaps

**(a) Dense projection batching.** Add row-major `X[m, in]` / `O[m, out]` buffers (m≤16)
and route every projection in §2.2 through the existing 16-token GEMMs. The GEMM kernels
already take `m_tokens`, mask rows with `tok < m_tokens`, and guard `out_row < out_dim`.
Kernel weights are read from the same resident buffers with the same `MatRef` offsets (no
weight copies, no new VRAM). Pay attention to:
- `gemm_q8_0`/`_n64` for mHC down with `out_dim=260` (non-multiple of 32/64): confirm the
  last tile's OOB guard is present and that the 4 inject rows are produced; alternatively
  split 256+4 or keep mHC down/up per row as a first cut (only ~360 MB/token across 40
  layers, so still worth batching once safe).
- `gemm_*` accumulation order is per-(token,output) fixed; it is *not* promised identical
  to the GEMV order. Expect small per-layer differences (f32 sum order), not bit identity.
- The `dense` buffer layout is unchanged; mHC/gates/combine are the only elementwise
  kernels that need an `m` dimension (or a host loop of m small dispatches — for tiny
  elementwise work this is acceptable; it is the weight reads that matter).

**(b) BF16 GEMM.** Add `shaders/gemm_bf16.comp` (16 tokens × 32/64 outputs, X 16 KB LDS,
BF16 weight rows unpacked to f32 pairs, f32 accum) — mirror `gemm_q8_0` structure. Shapes:
`wk/wv [2048,512]`, `idx_q [2048,512]`, `idx_k [2048,128]`, `beta_alpha [2048,64]`.
Alternatively add a one-time BF16→f32 dequant of those ~68 MiB matrices into the dense
buffer (+~136 MiB VRAM) and use `gemm_f32`; simpler, at ~0.8% of the 90-slot cache budget.
Either way validate against the per-token `gemv_bf16` outputs (max diff and ids).

**(c) GDN recurrence in batch.** Use `count=m` on `q35_conv`, `q4_delta_gnorm` (or
`q35_delta`+`q4_gnorm`). Inputs must be row-major `[m, conv_ch]`/`[m, value_dim]`, matching
the qwen35moe batch layout. State stays one per layer and advances in row order, so the
per-row state trajectory is the same math as token-by-token; conv/delta order is preserved
inside the kernel. qwen35moe's batch path is the validation template (ids exact there).
Note `q4_delta_gnorm`'s fused state write is bit-identical to `q35_delta`→`q4_gnorm` per
its header; a checkpoint/rollback variant is only needed for verify (§2.6), not prefill.

**(d) QSA in batch.** Projections (`idx_q`, `idx_k`, `wq`, `wk`, `wv`, `wo`) are ordinary
dense GEMMs. `qsa_prep`, `qsa_select`, `qsa_attend` are per-row:
- Row r sits at position `base_pos+r`; it attends cells `0..base_pos+r` (dense shortcut for
  `n_cells ≤ 2051`) or its own top-512 pools + tail (sparse, `n_pool ≥ 512`, radix select).
- Prep must append K/V and update the pooled-block/ring state in ascending position order.
  If prep for all m rows runs first, selection for row r must be bounded to pools
  `≤ (base_pos+r)/4` (a later row's pools must not be selectable); attention for row r must
  bound cells by `base_pos+r`. Alternatively run prep→select→attend per row (m sequential
  dispatches per QSA layer; 10 layers × m — costs syncs but keeps exact current behavior).
  **First cut: keep per-row QSA entirely** (projections batched, attention/select/prep
  per row). At 2k, QSA attention+select+indexer is a small share (~1–2 ms/token); at 4096
  the sparse rows cost more, so a row-batched attention grid later (e.g. `qsa_attend_rows`
  or a `(splits, kvhead, row)` grid with per-row cell bounds/selection handles) is the
  natural second step, also needed for verify.
- QSA state stays as today (50 MiB @4k), shared by batch and token paths. Snapshot/restore
  semantics do not change.

**(e) Grouped routed MoE (the main new kernel work).**
1. Router: `gemm_f32` for m rows → read back `m×256` f32 (16 KB at m=16); host top-8 +
   softmax + DLD, matching `moe_select` ordering (logit desc, id asc; DLD default off).
2. Build a group plan: for each unique expert, the list of (token, route-slot, weight)
   members; cap members per tile at 4 (qwen35moe pair-tile pattern) or 16/32 (moe.rs-style
   tile); resolve each unique expert to a cache slot with a host-side LRU mirror of the
   90-slot cache; collect misses and issue one DMA per miss (arena→cache, same
   `vkCmdCopyBuffer` regions as `qwen35moe.rs:2663-2700`; or keep GPU-side `moe_cache_copy`
   if the plan is uploaded to device). Cache policy is performance-only; results must not
   depend on it.
3. Grouped GEMM: one kernel (or a type-templated family) per (gate/up fused → SiLU, down)
   handling up to K members per expert tile. Required types: gate/up IQ3_S, IQ2_S, IQ3_XXS,
   IQ2_XXS, IQ2_XS, IQ1_M; down IQ3_S, IQ2_S, IQ3_XXS, IQ2_XXS, IQ2_XS. Reuse the block
   decoders from `gemm_iq*`/`gemv_iq_extra`; the qwen35moe IQ2_S gate_up / IQ3_XXS|IQ4_XS
   down kernels are the closest working geometry (wave32, lane owns subblocks) but need
   Qwen4 hidden=2048/ff=512 shapes and the missing type paths. Q4_K experts (`blk.40`)
   can reuse `moe_group_gemm_q4k` or the token path.
4. Accumulate per-token partials weighted by route weight and reduce **in route-slot order
   0..7** (matching the current `moe_reduce_mix_dev`/slot order) so reduction order is as
   close as possible to the token path; a grouped kernel that scatters by expert order can
   change sum order. Store D[token*8+slot] and reduce with weights; `moe_group_reduce` in
   qwen35moe does `sum_{j=0..7} D[TP[token*8+j]]`, which is a good template.
5. Shared expert: `gemm_q8_0` gate/up/down over m rows; SiLU; sigmoid gate with the F32
   `ffn_gate_inp_shexp` vector (batched dot); add with routing weights.
6. Fallback: per-token current `moe()` for any unsupported type or plan failure; ideally
   one uniform plan for all 40 layers in the common case.

Expected MoE gain is **not** 16×: routing spreads 16 tokens' 128 selections over tens of
unique experts; weight reads drop by the average members/expert (~2–2.5× at B=16) and DMA
misses drop by unique-vs-selected misses (routing-skew dependent). Dense projections and
shared expert are where B× amortisation is large. Measure unique experts/layer and misses on
the 2058 fixture (`INF_QWEN4_MOE_STATS=1`) before finalizing B and tile size.

**(f) Host/plan overhead.** 40 router readbacks per chunk (16 KB each), host top-k (16×256
per layer), plan upload, 40 syncs-ish per chunk ≈ hundreds of µs per chunk if done with
`submit_wait` per layer; compare to per-token today (one wait/token plus deferred ring).
Use the deferred/async ring or one command buffer per layer as qwen35moe does; keep a
single `INF_QWEN4_PROF` breakdown. At 2058 tokens / 16 = 129 chunks, 40 host readbacks each
= ~5k readbacks — fine if ~20–50 µs each; if syncs cost more, keep router+topk on GPU
(`moe_select` per row) and only read back the selected ids/weights for the plan.

### 2.4 VRAM / scratch / LDS estimate

- **Activations/scratch for B=16: ~10–20 MiB**, not the bottleneck. Rough: residual
  `m×4×2048` 0.5 MiB; per-layer X/O buffers for largest GEMMs (qkv 16×12288, wq 16×8192,
  PLE key 16×8192) ~0.5–0.8 MiB each; GDN conv/delta Y/out ~0.5–1 MiB; grouped-MoE
  pair buffers (m×8 rows × 512/2048 f32 + member activations) ~3–6 MiB; router/logits
  ~0.1 MiB; QSA prep scratch unchanged. Add margin: ~20 MiB.
- **No weight duplication**, no cache-slot reduction: dense 1,292 MiB GGUF-wise (incl.
  PLE BF16; PLE device f32 is 80.1 MiB), head ~406 MiB, shared 127.5 MiB, cache 4,059.8
  MiB, QSA 50 MiB → current resident ≈ **5.8–5.9 GiB of the 7.21 GiB device-local budget**
  (matches docs' "~5.7 of 7.21 GiB" at 90 slots, plus PLE f32/head buffers). Headroom
  ≈ **1.3–1.5 GiB quiet**, less under loaded desktop (transient `vkAllocateMemory`
  failures were seen in rounds 124/125).
- **LDS:** every existing GEMM uses 16 KB of the 32 KiB limit (`xs[4096]`). That is why
  B=16 is the natural max for one tile; B=32 needs a design change (new 32-row kernel or
  weight-stationary loop over two 16-row tiles), not just a larger buffer.
- **Prefill adds no rollback memory.** Rollback checkpoints (~0.26–0.33 GiB) belong to
  verification and should be allocated only when `--spec`/verify is active.

### 2.5 Expected speedup (2058 and 4096)

Amdahl model using the bands in §1.5 and the dense-vs-MoE traffic split:
- Dense projections (GDN+QSA+mHC+PLE+router+shared ≈ 1.35 GB/token) drop ~16× in weight
  reads: 1.35 GB → ~85 MB/token.
- Routed experts (~360–490 MB/token) drop ~2–2.5× with grouping at B=16; DMA
  (~0.25–0.4 GB/chunk token-equivalent) drops with unique misses/cache hits.
- Per-row work that does not amortise: QSA attention/select (~1–2 ms/token at 2k), GDN
  recurrence compute, elementwise/combine, host n-gram lookups, syncs, and any per-row
  fallback. Realistic floor after batching: ~4–8 ms/token; weight time at effective
  60–80 GB/s for ~0.3 GB/token ≈ 4–5 ms/token → **~8–13 ms/token**.

| Prompt | Baseline | Target (realistic) | Speedup | Conservative if MoE/GEMM weak |
|---|---|---|---|---|
| 2058 tokens | 52.56 s | **12–20 s** | 2.6–4.4× | 20–30 s (1.8–2.6×) |
| 4096 tokens | 110.36 s | **25–42 s** | 2.6–4.4× | 42–60 s (1.8–2.6×) |

This matches the round-117 prior-art guess of 12–20 s (scan §4 item 2). The earlier
"60.5 s" baseline and r94 note are stale in both directions: headless prefill (−8.3%),
split-K (−7.7%), and radix select (−2.9% at 4k) already landed; split-K/radix also removed
most of the attention share that a batching proposal would otherwise over-credit.

Dense-only milestone (Phase 1, MoE still per-token): dense ~35–40% of the 25.5 ms/token
drops to ~2–3 ms/token, MoE/DMA/attention remain ~15–18 ms/token → **35–42 s** (1.25–1.5×)
— useful as an intermediate checkpoint and for isolating bugs, not the end state.

### 2.6 Correctness, snapshots, rollback

- **Greedy parity** is the gate: 8-token oracle `[11751,13,561,6511,314,9338,369,11751]`
  and 24/48-gen ids; 2058-token prompt 2-gen `" The capital"`; 4096 `" is Paris"`; and a
  short real-template prompt. Compare batched vs token path on the same binary
  (`INF_QWEN4_BATCH=0`).
- **Numeric drift:** GPU q8 is already id-exact but not bit-exact; raw logits drift ~0.02–0.03
  short, ~0.4 at 2058 and ~0.5 (f16) due to recurrence/MoE near-tie amplification
  (`qwen4.md:86`). Batched GEMM changes f32 reduction order and grouped MoE may change
  expert-sum order; expect similar or slightly larger drift, not zero. Validate per-layer
  max diff (diagnostic only) and ids; do not chase bit identity for the GPU batch path; keep
  `INF_QWEN4_HOST_MOE=1` as the bit-exact reference (it is token-only).
- **GDN/QSA state layout unchanged:** conv/delta buffers, PLE history, QSA K/V/pool/ring
  are the same buffers; batching must append tokens in ascending `pos` order. `pos`/token
  list updates only after the chunk (or per row in order); a failed/aborted chunk must
  leave state consistent (simplest: validate inputs, build plan, then run; on GPU error,
  fall back and reset/replay the chunk, not leave half-applied state).
- **Snapshots:** `prefill_with_snapshots` ends a chunk at each requested snapshot position,
  drains the GPU (`sync_gpu_before_host`), saves the same `Q4SN` format; a snapshot saved
  by batch prefill must restore and continue identically under token decode (test). The
  15–40 ms snapshot save is unchanged per checkpoint.
- **Verify/rollback (needed for MTP/DFlash2, not prefill):**
  - GDN: per-row state checkpoints. GDN state total = 65.9 MiB (delta 62.9 + conv 2.95).
    For a verify of k drafts (k+1 rows), keep **k+1 checkpoint slots = 264–330 MiB** for
    k=3–4; write state after each row via a checkpoint variant of `q4_delta_gnorm` (or run
    `q35_delta_ck` + `q4_gnorm` in verify mode, following `qwen35.rs`'s `Ckpt`), then
    select slot p after acceptance. Replay-only rollback would cost ~full target steps and
    is not viable.
  - QSA: K/V history writes are positional → no copy needed (next write starts at accepted
    pos and overwrites rejected cells). Pool/ring state is mutated in place: snapshot the
    pool + raw ring before verify (~5–8 MiB at ctx 4096; ~40 MiB at 32k) and restore on
    partial acceptance; or bound the pool write to accepted cells. Also snapshot the MTP
    layer's own K/V/pool (~5 MiB at 4k) before drafting.
  - Deferred commit (fold accepted-prefix restore into the next target submit) is a
    latency optimization, not required initially (Citron `c4465db`, scan §1).
- **Snapshot/prefix-cache policy under spec:** qwen35 disables snapshots while MTP is
  active. Qwen4's serve prefix cache should either disable snapshot restore while drafting
  or validate that verified-prefix state == sequential state; start with "disabled while
  spec active" (as qwen35) to avoid stale-state bugs.
- **`Q4SN` / cache-state compatibility:** expert cache contents are not part of snapshots;
  fine. QSA pool state is.

### 2.7 Top implementation risks

1. **Grouped Qwen4 IQ MoE** (highest): no ready kernel for most Qwen4 expert types; per-
   expert member counts and route-slot-order reduction; DMA/cache plan. If grouped MoE
   underperforms or is deferred, prefill stalls around 20–30 s (dense-only gain) rather
   than 12–20 s.
2. **Routing skew unknown**: MoE gain depends on unique experts/chunk and cache hits;
   measure before committing to B=16 vs 32 and before sizing kernels.
3. **BF16 GEMM + reduction order**: new kernel; near-tie drift across 30 GDN + 10 QSA
   layers may flip rare greedy tokens. Gate on ids, not logits.
4. **QSA per-row semantics**: positions, dense/sparse threshold crossing inside a chunk
   (`n_cells ≤ 2051` vs `n_pool ≥ 512`), pool append order, and "later row's pools not
   selectable" bound. Running QSA per-row first de-risks this; row-batched attention later.
5. **Snapshots/prefix cache**: chunk boundaries must hit snapshot positions; batch vs token
   state must be interchangeable; don't break existing real-template reuse tests.
6. **VRAM/allocator pressure**: only ~10–20 MiB for prefill, but the card is near budget
   and has shown transient allocation failures; allocate scratch lazily, fall back, and
   do not consume headroom needed later for verification checkpoints.
7. **Concurrent work in the tree** (`qwen4_gpu.rs`/`kernels/lib.rs`/`moe.rs`/`qsa_attend_rows`
   uncommitted): integrate against current names, avoid conflicting edits, and re-run
   benchmarks after both land.
8. **B=32 expectations**: needs a new 32-row/weight-stationary GEMM or it is just 2×B=16;
   do not schedule it as a free knob.

### 2.8 Effort (focused engineering days, one engineer + measurement windows)

- **Phase 1 — batch infrastructure + dense projections:** 3–5 d (batch buffers/layout,
  `gemm_bf16`, batched mHC/elementwise, GDN count=m wiring, QSA per-row retained, MoE
  per-token fallback, parity harness). Result ~35–42 s.
- **Phase 2 — grouped routed MoE + shared GEMM:** 5–8 d (generic/extended grouped IQ
  kernels for Qwen4 types, pair/tile plan, cache slot/DMA plan, route-order reduce, shared
  expert batched, profiler). Result 12–20 s (2058) / 25–42 s (4096).
- **Phase 3 — hardening:** 2–3 d (tail/chunk policy, snapshot alignment, env switches,
  oracle/long-prompt parity, B=32 experiment only if justified, docs).
- Total **~2–3 focused weeks** for the full target; a usable 1.3–1.5× dense-only
  checkpoint in ~1 week. (The scan's "1–2 wk" is optimistic about the grouped MoE kernel
  count; r94's "3–5 focused rounds" included verify/MTP.)

---

## 3. MTP (`blk.40`) findings from the GGUF

### 3.1 Tensor inventory — actual count is **30**, not 29

`blk.40` is a complete extra **QSA + MoE** layer plus the `nextn` head, all in **shard 1**
(preceded by `blk.0..39`; index 881..910 of 912; then `per_layer_token_embd` in shard 2).
Total **486,792,192 B = 464.24 MiB**; `nextn.*` = 7,151,616 B = 6.82 MiB; routed experts =
452,984,832 B = 432.00 MiB; dense non-expert non-nextn = 26,655,744 B = 25.42 MiB. The
round-94 note and several docs say "29 tensors"; the tensor dump shows 30. (All rows
verified with `INF_GGUF_TENSORS=1 inferdna2 gguf <shard1>`.)

| Tensor | Dims | Type | Bytes | Role |
|---|---|---:|---:|---|
| `blk.40.attn_q.weight` | [2048,8192] | Q4_K | 9,437,184 | QSA q (+ gate; 16 heads × 256) |
| `blk.40.attn_k.weight` | [2048,512] | Q4_K | 589,824 | QSA k (2 KV heads) |
| `blk.40.attn_v.weight` | [2048,512] | Q4_K | 589,824 | QSA v |
| `blk.40.attn_output.weight` | [4096,2048] | Q4_K | 4,718,592 | QSA wo |
| `blk.40.attn_q_norm.weight` | [256] | F32 | 1,024 | q norm |
| `blk.40.attn_k_norm.weight` | [256] | F32 | 1,024 | k norm |
| `blk.40.indexer.q_proj.weight` | [2048,512] | BF16 | 2,097,152 | indexer q |
| `blk.40.indexer.k_proj.weight` | [2048,128] | BF16 | 524,288 | indexer k |
| `blk.40.indexer.q_norm.weight` | [128] | F32 | 512 | indexer q norm |
| `blk.40.indexer.k_norm.weight` | [128] | F32 | 512 | indexer k norm |
| `blk.40.ffn_gate_exps.weight` | [2048,512,256] | Q4_K | 150,994,944 | 256 routed experts |
| `blk.40.ffn_up_exps.weight` | [2048,512,256] | Q4_K | 150,994,944 | 256 routed experts |
| `blk.40.ffn_down_exps.weight` | [512,2048,256] | Q4_K | 150,994,944 | 256 routed experts |
| `blk.40.ffn_gate_shexp.weight` | [2048,512] | Q4_K | 589,824 | shared expert |
| `blk.40.ffn_up_shexp.weight` | [2048,512] | Q4_K | 589,824 | shared expert |
| `blk.40.ffn_down_shexp.weight` | [512,2048] | Q4_K | 589,824 | shared expert |
| `blk.40.ffn_gate_inp.weight` | [2048,256] | F32 | 2,097,152 | router |
| `blk.40.ffn_gate_inp_shexp.weight` | [2048] | F32 | 8,192 | shared-expert gate vector |
| `blk.40.hc_attn_down_inject.weight` | [8192,260] | Q4_K | 1,198,080 | mHC read down (unlike main Q8_0) |
| `blk.40.hc_attn_up.weight` | [256,8192] | Q4_K | 1,179,648 | mHC read up |
| `blk.40.hc_attn_norm.weight` | [8192] | F32 | 32,768 | mHC gamma |
| `blk.40.hc_ffn_down_inject.weight` | [8192,260] | Q4_K | 1,198,080 | mHC read down |
| `blk.40.hc_ffn_up.weight` | [256,8192] | Q4_K | 1,179,648 | mHC read up |
| `blk.40.hc_ffn_norm.weight` | [8192] | F32 | 32,768 | mHC gamma |
| `blk.40.nextn.eh_proj.weight` | [4096,2048] | Q4_K | 4,718,592 | concat(e_norm[2048], h_norm[2048]) → 2048 per hc stream |
| `blk.40.nextn.enorm.weight` | [2048] | F32 | 8,192 | RMSNorm of next-token embedding |
| `blk.40.nextn.hnorm.weight` | [8192] | F32 | 32,768 | RMSNorm over hc*hidden=8192 (one RMS) |
| `blk.40.nextn.hc_head_down.weight` | [8192,256] | Q4_K | 1,179,648 | draft head mix down |
| `blk.40.nextn.hc_head_up.weight` | [256,8192] | Q4_K | 1,179,648 | draft head mix up |
| `blk.40.nextn.hc_head_norm.weight` | [8192] | F32 | 32,768 | draft head mix gamma |

Group totals: QSA proj 14.63 MiB; indexer 2.50 MiB; mHC 4.60 MiB; router 2.01 MiB; routed
experts 432.00 MiB; shared expert 1.69 MiB; `nextn` 6.82 MiB.

Reference math (from r94's read of `tandem.cpp` qwen4exp MTP; not re-read here —
`docs/HISTORY/notes/QWEN4_MTP_PREFILL_ASSESSMENT.md:34-50`): `hmnorm` over 8192 → reshape
[2048,hc]; `enorm(embed(next_tok))` repeated per stream; `eh_proj(concat(e_norm,h_norm))`
→ `[2048,4]`; one full QSA layer (`blk.40`); final residual feeds the next draft step;
head mix (`hc_head_norm/down/up`, sigmoid-gated mean) → shared `output.weight` (Q6_K).
**Treat this reference as needing verification**: there is no local oracle for MTP on this
file; llama.cpp's `--spec-type draft-mtp` produced **wrong tokens** on this IQ3_XXS
conversion both `-ngl 0` and `-ngl 42` (r88/r94 notes; r117 handoff). Acceptance numbers
from tandem (2.78–2.81 tokens/round; 1.1–1.3× from llama PR #33626) are for a different
MTP head / conversion and are **unmeasured here**.

### 3.2 Tokenizer / metadata

- `qwen4exp.nextn_predict_layers=1`, `block_count=41`; loader subtracts nextn (`model/src/lib.rs:728-735`), so the current engine never loads `blk.40`; `capabilities.rs:118` marks MTP Missing.
- Tokenizer: `tokenizer.ggml.model="gpt2"`, `pre="qwen4"` (uses `QWEN35_PRETOKENIZER`; `crates/inferdna2-tokenizer/src/lib.rs:18-22,116-122,246`), 248,320 tokens, 247,587 merges, eos 248046, pad 248044, image token 248056. **No nextn/MTP-specific tokens or tokenizer handling** — MTP reuses the target embedding (`token_embd.weight`) and the target output head, so the tokenizer needs no change.
- `qwen4exp.attention.recurrent_layers`/`compress_ratios` are len 41; main layers are 0..39; `blk.40` has its own QSA indexer/pool state (not shared with the 10 target QSA layers).

### 3.3 What a 41st-layer engine + batched verify requires

1. **Batched verify** (shared with prefill): m = k+1 rows (anchor + k drafts) through the 40 target layers; dense projections as GEMM, GDN `count=m`, QSA per-row/batched-row, grouped MoE for k+1 tokens; **batched head**: `gemm_q6k` for k+1 rows (read 398 MiB once, ~2–4 ms) + readback of k+1 logits rows (1–4 MB) + prefix comparison/acceptance; snapshot GDN/QSA state + checkpoint/restore (§2.6). Without this, verify costs k×32.7 ms and MTP is a net loss.
2. **`blk.40` forward (41st layer):** reuse the QSA layer machinery with Q4_K dense weights, own QSA K/V history + indexer pool/ring state, own mHC; MoE with Q4_K experts (token path can use `gemv_q4k`/`moe_group_gemm_q4k`; small extra cache or stream the 8 selected experts). Device cost if we keep blk.40 dense+nextn resident: 25.42 + 6.82 = **32.2 MiB** (dense incl. shared/router + nextn), plus its QSA layer state (~4.6 MiB K/V + 0.5 MiB pool at ctx 4096) and a small expert cache; or stream from the host arena (`moe_cache_copy`-style DMA of 8 Q4_K experts = 8 × 1.77 MB = 14.16 MB (13.5 MiB)/draft step at ~6.5 GB/s ≈ 2.2 ms). `blk.40` weights are **not** in the 90-slot cache (cache is sized for 40 layers, `cache_data_for` over `n_layer`; `blk.40` is not in the arena either — the arena loop is 0..n_layer = 40). The 30 MTP tensors are currently only in the shard-1 mmap.
3. **`nextn` head:** `enorm`/`hnorm` RMSNorm, `eh_proj` concat GEMM/GEMV, `hc_head_norm/down/up` head mix, shared `output.weight`; ~0.1–0.3 ms + head read ~2 ms/draft.
4. **Draft loop / policy:** greedy-only (`--spec mtp`), `k=2..4` drafts/round; feed target hidden + next-token embedding; draft sequentially (each draft token feeds the next `eh_proj` + `blk.40` step); after verify, accept prefix, rollback target (checkpoint restore) and MTP state (snapshot/restore or replay accepted tokens); adaptive k like qwen35/llama; `INF_SPEC_DEBUG` acceptance stats.
5. **CLI/serve/runner:** `--spec mtp|auto` for `qwen4exp`, `--spec-k`, snapshots disabled/restricted while active (qwen35 precedent), docs and parity tests.

Draft cost estimate: dense+nextn+shared read ~32 MiB + 8 routed Q4_K experts 14.16 MB
(13.5 MiB) per draft; if dense resident and experts DMA'd: ~2.2 ms DMA + ~1–1.5 ms compute
+ ~2 ms head ≈ **4–5 ms/draft** (r94 measured 3.2–3.7 ms with a lighter draft path; treat
3.5–5 ms as the range). k=3 → 11–15 ms/round, plus verify.

Round model (k=3, target decode baseline D=32.5–32.7 ms, k+1=4 verify rows, acceptance A ≈
2.8 emitted tokens/round from tandem — **unmeasured here**):
- Baseline equivalent: A × D = 2.8 × 32.6 ≈ 91 ms.
- Verify 4 rows: if the batch machinery gets dense ~4× and grouped MoE ~1.5–2× at m=4,
  expect ~1.6–2.3× one step = **52–75 ms** + batched head ~2–4 ms + rollback ~2–3 ms.
- Drafts: 11–15 ms.
- Round ≈ 67–97 ms → **24–35 ms/token → 1.0–1.35×**; realistic **1.1–1.3×**, only
  ~1.4× if verify lands near 50 ms and acceptance ≥3.

This is the key update to r94: the old 1.2–1.35× estimate used a 40.8 ms decode baseline
and a 2.8 acceptance; with today's 32.5 ms baseline and the same draft/verify overheads,
the expected gain is smaller and the break-even bar is higher. MTP is worth doing only if
verify + rollback are efficient and acceptance on this Q4_K `blk.40` is decent; measure
acceptance on the 8/24-token oracle before investing in the full serve path.
Note: `blk.40`'s draft quality on this GSQ-RCO file may differ from the ggml-org head
tandem measured; the Q4_K experts also make each draft read ~14 MiB from the host arena.

**Effort:** after batched verify/rollback exist (Phase 4, 5–7 d), the 41st-layer engine +
nextn + draft/accept loop + tests is ~5–8 d. Total MTP track ~2–3 focused weeks including
verify. (capabilities card says "~2–4 weeks"; r94 said 3–5 rounds.)

### 3.4 MTP risks

- Acceptance on this file unmeasured; `blk.40` Q4_K vs ggml-org MTP; no valid llama MTP
  baseline (wrong tokens) → need a self-consistency test (spec output must equal greedy
  non-spec decode) and an acceptance probe.
- `nextn` reference math uncertain (hnorm over 8192, hc stream layout, eh_proj concat
  order, head mix norm); must be verified against tandem/Citron before wiring.
- Rollback correctness for 30 GDN layers + 10 QSA pools + MTP state; any stale-state bug
  shows up as rare token flips only near ties.
- Snapshots/prefix cache interaction; serving semantics (stop tokens, JSON mode, logprobs
  not supported with spec per qwen35 precedent).
- `blk.40` arena/cache plumbing: 30 tensors are not in the current 40-layer arena/cache;
  either add a small dedicated path or extend arena/cache sizing (device or DMA cost).

---

## 4. DFlash2 memory fit (8 GB)

### 4.1 Current resident VRAM at ctx 4096, q8, 90 slots

Evidence: tensor dump + auto-fit code (`qwen4_gpu.rs` cache sizing, QSA reserve), docs
`qwen4.md:69-79`, `inferdna2 info` budget (`VK_EXT_memory_budget`: budget 7.21 GiB, fresh
usage 0.00 GiB).

| Component | MiB | Notes |
|---|---:|---|
| Dense 40-layer non-expert/non-shared (GGUF) | 1,292 | includes PLE BF16 40.1; PLE device upload is f32 80.1 (net +40) → ~1,332 |
| Head buffer (`output.weight` Q6_K 397.9 + `output_hc_down/up` 8) | ~406 | |
| Shared experts (40 × 3 × Q8_0) | 127.5 | |
| Expert cache, 90 slots/layer | 4,059.8 | `cache_data_for(90)`; 45.11 MiB/slot; u32 cap |
| QSA state q8 @4096 (K/V 46.1 + pool 5.0) | ~51 | 200 @16k, 400 @32k |
| **Total** | **~5,976 MiB (5.84 GiB)** | vs 7.21 GiB budget → **~1.37 GiB quiet headroom** |

At 16k the auto cache drops to 87 slots and QSA rises to 200 MiB; at 32k 82 slots / 400 MiB:
total stays ~5.8–5.9 GiB, headroom ~1.3–1.4 GiB. Under a loaded desktop, `usage` is higher
and rounds 124/125 saw transient `vkAllocateMemory` failures; the *real* margin is thinner
than the quiet number (docs report ~5.7 of 7.21 GiB in use at 90 slots).

### 4.2 Qwen4 DFlash2 asset (no local copy; from r117 verified scan)

Evidence: `tools/ref/scan_qwen4_prefill_spec.md:33-43,152-160`; r117 handoff.
- Public `gufo-org/Qwen4-35B-A3B-DFlash2-GGUF` (~0.8 GB; not downloaded here; `dflash-*`
  files in `S:\qwen4` are for Muse, a different arch/geometry).
- Geometry: 5 layers, `block_size=8`, `sliding_window=2048` ring, selector rank 256 /
  top-k 16, target feature `hc_mixed`, 5 taps at target blocks **20, 24, 28, 32, 36**;
  Q8 drafter **272.35 MiB weights / 298.73 MiB arena at width 8**; selector tables
  **242.5 MiB host-visible** (BF16); shares target embedding + head.
- Citron runs DFlash2 default-on (verify 1..8 rows incl. anchor; adaptive greedy prefix;
  external acceptance **2.9–3.8 emitted tokens/round**; +1.3–6.0% TG per prompt, +3.94%
  aggregate on a 24 GB RDNA3 card); Talus reports **2.0–2.5** on gfx1151. Unmeasured on
  our GSQ-RCO file.

### 4.3 Fit verdict

Device cost of DFlash2:
- Drafter arena **298.73 MiB** (weights + activations at width 8) = **~0.29 GiB**.
- Selector tables **242.5 MiB host-visible**: keep host-mapped like Citron. These are
  sparse-gathered (top-16 candidate rows × 256 dims per position, ~8 KB/position), not
  streamed, so PCIe cost is negligible; if instead forced device-local, +0.24 GiB.
- Target taps at 5 layers (m × hidden f32 × 5 ≈ 0.3 MiB at m=8) + drafter SWA ring/block
  buffers (a few MiB): **~0.01 GiB**.
- Verify rollback checkpoints (shared with MTP, only when spec active): **~0.26–0.33 GiB**
  for k+1 = 4–5 rows (GDN 65.9 MiB/row) + QSA pool/ring backup (~5–8 MiB @4k) + MTP-layer
  state (~5 MiB).

| Scenario | Extra device | Free after (quiet 1.37 GiB) | Verdict |
|---|---:|---:|---|
| DFlash2 only, rollback allocated for k=3–4 | 0.29 + 0.33 = **0.62 GiB** | ~0.75 GiB | **Fits**, comfortable enough |
| DFlash2 only, rollback for k=7–8 (block 8) | 0.29 + 0.53–0.59 = **0.82–0.88 GiB** | ~0.49–0.55 GiB | Fits quietly; tight loaded — drop ~10 slots (80–84) or cap verify width |
| DFlash2 only, rollback for k=3–4, tables device-local | 0.29 + 0.24 + 0.33 = **0.86 GiB** | ~0.51 GiB | Fits quietly; tight loaded |
| DFlash2 + MTP both wired (only one active at a time; MTP device ~20 MiB + 5 MiB state) | ~0.65–0.9 GiB | ~0.5–0.7 GiB | Fits; rollback buffers shared |
| No rollback yet (prefill-only phase) | 0.29 GiB | ~1.08 GiB | Fits trivially |

(The k=7–8 checkpoint figure is in §4.4; it is the real worst case for DFlash2, not the
k=4 row.)

At 16k/32k the QSA state grows (+0.15/+0.35 GiB vs 4k) but the cache auto-shrinks, so the
headroom is roughly stable (~1.2–1.3 GiB); 32k is tighter. If allocation fails under a
loaded desktop, dropping 10 expert slots frees **~0.45 GiB** (90→80); slot sweep 90→24
cost 7.5 ms/token in r102, so ~10 slots ≈ ~0.5–1 ms/token — a reasonable insurance
premium. Allocate the drafter/rollback at open before sizing the cache (or reserve
explicitly in the cache auto-fit), and fall back to fewer slots / disable spec if the
allocation fails.

**Verdict: DFlash2 is memory-feasible on the 8 GB card at ctx 4096 (and ~16k with slot
adjustment); memory is not the blocker.** The blockers are engineering effort (5-layer Q8
drafter + selector + block/ring + 5 target taps + acceptance policy, on top of batched
verify/rollback) and unmeasured acceptance on this conversion. Do not reject DFlash2 on
"8 GB fit" alone; reject/defer it on effort/priority and validation risk.

### 4.4 DFlash2 requirements beyond MTP

- **Batched verify + rollback** (same as MTP; k up to 7–8 rows; GDN checkpoints for 8–9
  rows would be 0.53–0.59 GiB if every row is checkpointed — instead snapshot the GDN
  state before verify and accept that rollback for DFlash2/verify of 8 rows needs either
  9 checkpoint slots (~0.59 GiB) or a replay strategy; this is a real memory/cost tension:
  for k=7, 8 slots × 65.9 MiB = 527 MiB, replacing "one backup 65.9 MiB + replay accepted
  tokens" (replay is too slow). Budget ~0.53–0.59 GiB for k=7–8, not 0.26–0.33; with
  DFlash2 + k=7 + rollback: 0.29 + 0.55 + small ≈ 0.85–0.9 GiB → still fits in 1.37 GiB
  quiet, but loaded-desktop margin is thin and slot reduction (80–84) is likely needed.
  Alternative: **deferred-commit-style** accept-prefix restore or store only the delta
  state checkpoint (62.9 MiB/row) and recompute conv on restore; or limit block verify to
  ≤4–5 rows and accept lower tokens/round. Trade-off to resolve in design.
- **5-layer Q8 drafter graph:** Q8_0 GEMV/GEMM kernels exist (dense), but attention over
  injected target context + block positions, block conv, dynamic conv, selector, and
  non-causal block attention are new. Reuse `muse_dflash.rs` patterns only at the algorithm
  level (different arch: Muse is block 16, hidden 6656, Q4_K_M, 5 layers hidden 6656,
  31? taps [2,14,26,38,50]); Qwen4's is block 8, hidden 2048?, Q8, taps on `hc_mixed`.
- **Target taps:** `hc_mixed` at blocks 20/24/28/32/36. Qwen4's `mhc_ffn` read produces the
  mixed residual in `mhc_mix_dev` (`qwen4_gpu.rs` mHC stage / `mhc_mix_dev`), so the tap
  point exists; copy the m rows' mixed vector to 5 dedicated tap buffers at those layers
  during the verify forward (see `moe.rs`/`muse_gpu` tap pattern if helpful). Confirm
  whether the tap is the 2048-dim mixed residual or the 8192-dim hc vector before wiring
  (`hc_mixed` in Citron/Talus).
- **Selector:** target-head logits per block position → top-16 candidates; `selector_hidden`
  projection, predecessor/successor table rows (host-visible), rank-256 dot; needs the
  target head logits for the block positions (already produced by batched head for
  verify/draft?). DFlash2's exact draft/verify ordering (drafter computes block once, then
  verify; no draft logits vs target logits mismatch) must follow Citron/Talus.
- **Acceptance measurement** on this model; fallback to token decode if <1.15×.

**Effort:** ~8–12 focused days after batched verify/rollback (drafter graph ~4–6 d,
selector/block/taps ~2–3 d, verify integration/acceptance ~2–3 d). More than MTP
(~5–8 d). Also needs the ~0.8 GB asset fetched and recorded (Apache-2.0; add to
`PRIOR_ART` if adopted).

---

## 5. Recommendation and phased plan

### 5.1 Go / no-go summary

| Track | Go? | Why |
|---|---|---|
| **Batched prefill B=16** | **GO — first** | Largest, most certain win: 52.6 s → target 12–20 s (2.6–4.4×); 4096: 110.4 → 25–42 s. No VRAM cost (~10–20 MiB scratch, 90 slots stay). Builds the batched forward + grouped MoE + BF16 GEMM that verify needs. |
| **Verify infrastructure + rollback** | **GO — second** | Required by both MTP and DFlash2; reuses qwen35 `Ckpt` and GDN count=m kernels. Adds ~0.26–0.33 GiB (k=3–4) or ~0.53–0.59 GiB (k=7–8), only when spec is used. |
| **MTP `blk.40`** | **GO — first speculation route** | Asset already in GGUF (30 tensors, 464.24 MiB, shard 1; no download); device cost ≈ 0 weights (host arena/DMA) + ~32 MiB dense/nextn if resident + ~5 MiB state; reuses Qwen4 QSA/MoE and qwen35 MTP patterns; ~5–8 d after verify. Expected 1.05–1.35× decode (realistic 1.1–1.3×), acceptance risk on this Q4_K `blk.40`. Gate: keep only if measured ≥1.15× on the 8/24/48-token checks. |
| **DFlash2** | **CONDITIONAL GO — after MTP or if MTP acceptance is poor** | Memory fits (~0.29 GiB device + 242.5 MiB host tables; ~0.6–0.9 GiB with rollback) in ~1.3–1.4 GiB quiet headroom; not an 8 GB no-go. External acceptance (2.9–3.8 tokens/round Citron, 2.0–2.5 Talus) is better than MTP's unmeasured 2.78–2.81 (different head), but effort is 1.5–2× MTP and the asset is not local. Fetch/validate acceptance before committing. |
| **`--spec` for Qwen4 now** | **NO** | No verify; sequential target verify costs k×32.7 ms and is a net loss. Keep spec off for qwen4exp until Phase 4. |

Priority logic: prefill dominates interactive prompt latency (52.6 s for 2058 tokens vs
~0.5 s for a 16-token generation); both speculation routes only improve the ~32.5 ms/step
decode. Do not start MTP/DFlash2 before batched verify exists, and do not let DFlash2's
0.8 GB drafter delay the prefill win.

### 5.2 Phased plan (focused days; gates)

| Phase | Work | Effort | Gate / result |
|---|---|---:|---|
| **P0 Measure** | `INF_QWEN4_MOE_STATS=1`, `INF_QWEN4_PROF=1`, `INF_QWEN4_MOE_NODMA=1` on a ~512-token prompt (not a full 2058 run); record routing unique-expert counts per 16-token chunk, misses, DMA share, per-stage time. Confirm `gemm_q8_0` N=260 guard, QSA row prototype status. | 0.5–1 d | Routing skew / expected grouped-MoE gain; pick B=16 (or 8); baseline table. |
| **P1 Batch infra + dense GEMMs** | Batch buffers (`m×hidden`, residual rows, QSA/GDN row layouts); `gemm_bf16`; route mHC/GDN/QSA/PLE projections through `gemm_*`; GDN `count=m` via `q35_conv`/`q4_delta_gnorm`; QSA per-row retained; MoE per-token fallback; `INF_QWEN4_BATCH=0`; parity harness (oracle + long prompt + snapshots). | 3–5 d | Dense-only ~35–42 s (1.25–1.5×); ids exact vs token path on 8/24/48-gen and 2058 prompt. |
| **P2 Grouped routed MoE** | Host router (`gemm_f32` → top-8/DLD, mirror `moe_select` order/tie), plan (unique experts, up to 4–16 members/tile), host LRU mirror of 90-slot cache, unique-miss DMA (arena→cache), grouped IQ GEMM for Qwen4 types (gate/up SiLU fused; down) or extend qwen35moe pair-tile kernels; route-slot-order reduce; batched shared Q8_0 expert + sigmoid gate; fallback for unsupported types; profiler switch. | 5–8 d | **12–20 s** (2058), **25–42 s** (4096); ids exact; no regression in snapshot/serve cases; grouped-MoE A/B. |
| **P3 Harden prefill** | Tail/chunk policy, snapshot alignment, `INF_QWEN4_BATCH_TOKENS`, B=32 experiment only if MoE-bound, long-prompt/radix interaction, serve/chat tests, docs/handoff. | 2–3 d | Production default (or env-gated default), docs, handoff; revert-safe. |
| **P4 Verify + rollback** | GDN per-row checkpoints (q4_delta_gnorm checkpoint variant or `q35_delta_ck`+`q4_gnorm`), QSA pool/ring backup, MTP-layer state snapshot, batched head `gemm_q6k` + k-row logits readback, row-batched attention (use `qsa_attend_rows` if validated), verify API + parity (batched verify == sequential greedy), snapshot/prefix-cache policy. | 5–7 d | Verify 4 rows == 4 sequential target steps (ids; logits within tolerance); rollback tested on rejected prefixes; no regression in normal decode/prefill. |
| **P5 MTP `blk.40`** | Arena/cache plumbing for the 30 MTP tensors; 41st-layer QSA+MoE (`Q4_K` dense, Q4_K grouped/token experts, shared); `nextn` norms/`eh_proj`/`hc_head`; draft loop + greedy accept; `--spec mtp --spec-k 2..4`; `INF_SPEC_DEBUG`; acceptance measurement; disable/restrict snapshots while active; tests (spec output == non-spec greedy; speed measured). | 5–8 d | Only keep if ≥1.15× decode on 2k/48-gen checks (or document why not); expected 1.1–1.35×. |
| **P6 DFlash2 (conditional)** | Fetch `gufo-org/Qwen4-35B-A3B-DFlash2-GGUF` (~0.8 GB) + record licence; 5-layer Q8 drafter forward (block 8, SWA 2048 ring, dynamic conv, selector); 5 target `hc_mixed` taps; host-visible selector tables; block/accept policy; verify with k≤7; memory allocation ahead of cache (or reserve); acceptance probe + full parity. | 8–12 d | Only if P5 acceptance < target or decode is the priority; need ≥1.2× decode to keep; verify snapshot/rollback (k=7 needs ~0.53–0.59 GiB checkpoints or a reduced block); asset fetched. |

Rolling total: P0–P3 **~2–3 weeks** for prefill; P4–P5 **~2–3 weeks** more for MTP;
P6 **~2–3 weeks** more for DFlash2. All are estimates; measurement gates at P0/P2/P4/P5
should re-order or stop work.

### 5.3 Uncertainties to resolve early

1. **Routing skew / unique experts per 16-token chunk** on the 2058 fixture — determines
   the grouped-MoE gain and whether B=32 is worth a kernel. Not measurable without a run;
   P0 should do a short run.
2. **Batched-GEMM effective bandwidth** on gfx1032 for these shapes (16-token tiles, mixed
   Q4_K/Q5_K/Q6_K/IQ4_XS): no direct measurement; inferred from r81/r101/r103/r104
   microbenches. Could land 40–60 GB/s rather than 70+ → prefill 20–30 s.
3. **Acceptance of this file's Q4_K `blk.40`** vs tandem's ggml-org head (2.78–2.81);
   llama MTP is invalid here. Need tandem/Citron reference or acceptance probe.
4. **DFlash2 acceptance** on this file (Citron 2.9–3.8 / Talus 2.0–2.5 are other
   cards/quant); no local asset or oracle yet.
5. **Rollback memory vs verify width**: k=3–4 costs ~0.26–0.33 GiB; DFlash2's k=7–8 costs
   ~0.53–0.59 GiB and eats most of the DFlash2 headroom. Decide per-route k; consider
   checkpointing only delta state + recompute conv, or capping block verify.
6. **Loaded-desktop allocation headroom**: rounds 124/125 already show transient
   `vkAllocateMemory` failures; prefill scratch should be small/lazy; DFlash2/rollback
   should allocate at open or reduce slots (80–84) and be prepared to fall back.
7. **Concurrent uncommitted work**: `qwen4_gpu.rs`/`kernels/lib.rs`/`moe.rs` are being
   edited; `qsa_attend_rows*` may land and change QSA plans; re-check diffs and re-run
   oracle/parity after both tracks merge. This report's `qwen4_gpu.rs`/`kernels` line
   numbers are as of the 14:10 snapshot.
8. **MTP reference math** (`hnorm` over 8192, hc stream shape, `eh_proj` concat order,
   `hc_head` mix) needs an independent reference check before wiring; a wrong draft head
   silently gives poor acceptance (not wrong final output if verify/rollback is correct).

---

### Evidence index

- Working-tree code: `crates/inferdna2-engine/src/qwen4_cpu.rs` (prefill/step/state),
  `qwen4_gpu.rs` (mHC/GDN/QSA/MoE/cache/head; current lines: `mhc_stage` 3094,
  `record_moe_gpu` 3304, `gdn_layer_gpu` 3528, `prepare_qsa` 3691, `record_qsa_attn` 4373,
  `qsa_layer_gpu` 4516, `moe` 4645, `run_jobs` 2018, `dense_batch` 2061; cache constants
  ~181–221 — moving with uncommitted edits), `qwen35moe.rs` (122–123, 155–189, 2994–3108,
  3174–3322, 3407–3430; grouped plan 2520–2625, 2703–2721), `qwen35.rs` (566–574,
  1368–1439), `moe.rs` (grouped prefill), `crates/inferdna2-kernels/src/lib.rs` (`gemm_*`
  fields ~85–110, creation ~292–305; `moe_group_*` ~163–187; `q4_delta_gnorm`/`q35_conv`
  ~197–242), `crates/inferdna2-model/src/lib.rs:728-735`,
  `crates/inferdna2-engine/src/capabilities.rs:100,118,804-807`.
- Shaders: `gemm_{q4_k,q5k,q6_k,q8_0,iq,iq_n64,iq2s_n64,iq3x_n64,iq3s_n64,iq4xs_n64,iq4nl_n64,f32}.comp`,
  `q4_delta_gnorm.comp`, `q35_conv.comp`, `q35_delta.comp`, `q4_gnorm.comp`,
  `moe_group_gate_up_iq.comp` (IQ2_S), `moe_group_down_iq.comp` (IQ3_XXS/IQ4_XS),
  `moe_group_reduce.comp`, `qsa_prep/select*/attend_split/merge.comp`,
  uncommitted `qsa_attend_rows*.comp`.
- Model facts: `inferdna2 gguf <shard1>` (metadata, 912 tensors, histogram, `blk.40.*`,
  `INF_GGUF_TENSORS=1` dump), `inferdna2 q4 <shard1>`, `inferdna2 info` (7.21 GiB budget).
- Measurements/prior art: `docs/MODELS/qwen4.md:55-79,95-96`; `round122_handoff.md`,
  `round125_handoff.md`; ADR-39/41/42/43/44 in `docs/HISTORY/ADR_LOG.md`;
  `docs/HISTORY/notes/QWEN4_MTP_PREFILL_ASSESSMENT.md` (r94; stale points: "29 tensors",
  "gemm only subset", "QSA host attention ~0.5–0.7 ms");
  `tools/ref/scan_qwen4_prefill_spec.md` (r117 verified scan; Citron/Talus/Radiance,
  QSA prefill, DFlash2 geometry, 8 GB fit discussion); `tools/ref/r75_dflash_asset.md`
  (Muse DFlash2 asset — different arch, not Qwen4's).
- Working-tree caveat: concurrent uncommitted work exists in `qwen4_gpu.rs`,
  `kernels/lib.rs`, `moe.rs`, `serve`, tokenizer, and `shaders/qsa_attend_rows*.comp`;
  this assessment did not modify them and did not run a full Qwen4 model.
