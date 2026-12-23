> **ARCHIVED milestone report (M0-M5, historical).** Active current state: [STATUS.md](../../STATUS.md), [INDEX.md](../../INDEX.md).

# M4 results — long context (`q4` KV, YaRN) and 128K path

Status: **functional long-context implementation complete** (q4 KV format in all
attention paths, YaRN RoPE scaling, 128K-context allocation/run verified on
Qwen3-30B-A3B). The prefill-performance half of M4 (grouped/chunked MoE prefill,
int8-dot4 GEMM, tiled flash-attention, GQA KV sharing, kernel throughput) is deferred
to the optimization pass per instruction ("finish implementation, then optimisations").

Raw evidence: [m4_validation.txt](m4_validation.txt).

## What was built

- **`--kv q4`** — paged 4-bit KV cache (block-32 symmetric quantisation with f16 scale):
  - Row layout (head_dim multiple of 64): `[f16 scale per 32 elems: nblocks*2 B]
    [packed 4-bit qs: head_dim/2 B]`, `row_bytes = nblocks*18` (72 B for head_dim 128).
  - Nibble packing per 32-element block: byte `j` (0..15) holds element `j` in the low
    nibble and element `j+16` in the high nibble; signed two's-complement nibble,
    value = nibble × f16 scale.
  - Kernels: `kv_store_q4` (dense K/V), `kv_store_both_q4` (MoE fused K+V),
    `attn_prefill_q4` (dense prefill attention), `attn_decode_split_q4` (split-K decode
    with direct single-split output for dense + MoE). Wired into `KvFormat::Q4`
    (`--kv q4`), `row_bytes`, row-index checks, CLI help.
  - Memory (30B, 48 layers × 512 KV elems/token = 49,152 elems/token):
    `f16` 96 KiB/tok, `q8` 51 KiB/tok, **`q4` 27 KiB/tok** → 16K: `q4` 432 MiB (vs q8
    816 MiB / f16 1536 MiB); 128K: `q4` **3456 MiB** (3.375 GiB, each K/V buffer 1.69 GiB
    < the 2 GiB `maxMemoryAllocationSize`), fits with 951 MiB resident + 2241 MiB expert
    cache in the 6.52 GiB budget.
- **YaRN RoPE scaling** (`--yarn-factor`, `--yarn-orig-max`, `--yarn-beta-fast`,
  `--yarn-beta-slow`, `--yarn-mscale`, `--no-yarn`, plus advanced overrides
  `--yarn-low/--yarn-high/--yarn-attn-factor`):
  - Implemented in the HF/Qwen3 formulation (`modeling_rope_utils._compute_yarn_parameters`):
    `low = floor(dim*ln(orig/(beta_fast*2π))/(2 ln θ))`,
    `high = ceil(dim*ln(orig/(beta_slow*2π))/(2 ln θ))`,
    `inv_i = (inv_base/factor)*ramp + inv_base*(1-ramp)` with
    `ramp = clamp((i-low)/(high-low),0,1)`, and `attention_factor = 0.1*mscale*ln(factor)+1`
    multiplying cos/sin (so q and k are each scaled → attention scores × attn²); NeoX
    rotate-half pairing. Implemented in `rope.comp` (dense) and `qk_norm_rope.comp`
    (MoE fused per-head norm+RoPE), with push-constant fields threaded through
    `RopeScale`/`yarn_params` (`inf-engine`).
  - Auto-enabled when `--ctx` exceeds the model's native context (30B: `context_length`
    40960) with Qwen3-recommended parameters: factor 4.0, original max 32768, beta
    fast 32, beta slow 1, mscale 1.0 → `low=23, high=40, attn=1.1386`.
  - 128K = 40960 × 4 → factor 4, `ctx=131072`; `--no-yarn` forces plain RoPE.
- **128K `q4` path**: `--ctx 131072 --kv q4` on Qwen3-30B-A3B allocates KV 3456 MiB,
  auto-fits the expert cache to what remains (16 slots/layer = 2241 MiB in the measured
  run; budget 6.52 GiB used 6.52 GiB, free 0.00), enables YaRN automatically and
  decodes coherently. `--ctx` KV-size validation errors clearly if a single allocation
  would exceed the 2 GiB `maxMemoryAllocationSize` (relevant for 0.6B dense at 128K).

## Validation

- **q4 KV, 30B, 16K ctx** (`--kv q4`, prompt B 13 + 32 tokens):
  coherent completion (` there was a lighthouse keeper named Elias. He had lived in the
  lighthouse for as long as he could remember, his days marked by the rhythmic sound`),
  29 slots/layer (4062 MiB) + KV 432 MiB (used 5.35 GiB, free 1.10), prompt 9.6 tok/s,
  decode 12.8 tok/s, hit 75.0 %, 264 MB/tok, 80.7 ms/token. q4 is lossy: it diverges from
  q8/llama.cpp after the first token on this prompt (expected for 4-bit KV; q8/f16 keep
  exact greedy parity with llama.cpp, see M3). Use `q8`/`f16` for parity, `q4` for
  128K / memory-constrained runs.
- **q4 KV, dense Qwen3-0.6B**: coherent (" a region of great historical and cultural
  significance..."), split-K decode + prefill path exercised.
- **128K context, 30B** (`--ctx 131072 --kv q4`, prompt A 5 + 8 tokens): ran; KV q4
  3456 MiB; expert cache auto-cap: requested 29/layer, budget pre-cap 20, allocation
  retries down to 16/layer (768 slots, 2241 MiB) before fitting; YaRN auto
  `on(factor=4.0,low=23,high=40,attn=1.1386)`; output ` Paris. The capital of Germany is
  Berlin` (coherent at these short positions); prompt 6.7 tok/s, decode 9.9 tok/s at
  pos≈5–12 (attention O(T) cost at 128K positions was not measured: token-by-token
  prefill of a 100K-token prompt is infeasible in this first cut; long-position KV
  scan/attention timing is an optimization-pass item).
- **YaRN formula cross-checks**: with full interpolation (ramp forced to interpolation,
  attn factor 1.0) our engine reproduces llama.cpp's `--yarn-ext-factor 0.0` raw greedy
  output **exactly** (` there lived a boy named Tom. He was a fisherman. He ...`). With
  the default YaRN (extrapolation mix), llama.cpp b13413's raw output differs from the
  HF-formula output: llama.cpp applies a different correction range / attention-factor
  convention in its Vulkan rope path (its `get_yarn_attn_factor` plus the in-kernel
  `mscale *= 1+0.1 ln(1/freq_scale)` and its `rope_yarn_ramp` indexing do not reproduce
  HF Qwen3 `_compute_yarn_parameters`), and `--yarn-orig-ctx` did not change its short-
  prompt output across 2567–40960. We kept the HF/Qwen3-documented formula as the
  default and exposed overrides; exact long-context top-1 parity against llama.cpp
  under YaRN remains an open validation item for the optimization pass (it needs a
  long-prompt parity run; the 128K run above validates ours is coherent and
  memory-correct). llama.cpp's YaRN at short ctx produces a different continuation
  from ours (`lighthouse keeper named Elias. He had lived alone...`), both coherent.
- No regression: plain-RoPE q8/f16 runs on 30B and dense 0.6B are byte-identical to M3
  (q8/f16 32-token ids match llama.cpp; see M3).

## Deferred to the optimization pass (recorded, not done here)

> **Update — optimization round 1 ([M6_RESULTS.md](../M6_ROUNDS.md)):** item 1
> (grouped/chunked MoE prefill, host grouping, grouped GEMM, scatter-add) is now
> implemented, along with hot-expert preload: prefill 55/109/217-token prompts
> 29.9/40.5/53.4 tok/s vs llama.cpp 11.1/19.4/35.5 (old token path 9.4–9.6),
> identical greedy ids. **Round 3 update:** the dense/attention-projection GEMMs
> (`gemm_q4_k`/`gemm_q6_k`) were rewritten with a transposed X LDS tile + 2
> tokens/thread → 30B prefill now 41–43 / 61 / 84 tok/s on 55/109/217-token prompts
> (llama.cpp 11.8 / 20.7 / 37.7), dense 0.6B prefill 1008–1183 tok/s; grouped FFN
> GEMM LDS-dequant variant only ~1–2 % (next: 2-token broadcast/2×2). Items still
> **Round 4–6 updates:** grouped FFN 2-token broadcast GEMM (p8 prefill 98.9 tok/s),
> transfer-queue DMA/compute overlap (p8 118 tok/s, p4 86, p2 54–58; llama.cpp 37.0 /
> 20.4 / 11.7), dense GEMM 2×2 + decode overlap + cache 4608 (31–32 slots) + chunk
> 512 (p8 123, p4 92, p2 56–63, p16 433-tok 160.5 tok/s; decode 12.4–13.6 t/s)
> landed. **Round 7** optimizes decode weight streaming (q4_k word-load reuse +
> vec4 x/h loads): decode 13.3–17.9 tok/s (56–75 ms/tok; prompt B 17.5), dense
> decode 186 tok/s. **Round 8** adds q6_k word-load reuse (`gemv_q6_k`,
> `moe_down_accum_q6k`): decode **13.8–18.8 tok/s (53–73 ms/tok; prompt B 18.8,
> p8 16.0)**, dense decode **224 tok/s**; prefill unchanged. **Round 9** puts a
> value-based final resident set in the overlap prefill planner (prompt count +
> hit/profile-hot bonus; cold misses cycle through a reusable pool before hot
> misses fill it): decode **19.0–22.7 tok/s (44–53 ms/tok; p8 22.7/44.0, p2 19.8,
> p4 22.7, p16 21.9)**, dense decode **228 tok/s**, warm `bench --runs 2` run 1
> matches run 0; prefill neutral (p2 957, p8 1737, p16 2675 ms; p4 +2.6 %).
> **Round 10** adds device-coherent router polling (marker + spin; idle M0 fence
> 104.7 µs vs poll 71.8 µs): decode 42.8 ms (23.4 t/s) p8, prompt B 51.2 ms (19.5
> t/s), p2 49.4–49.6, p4 42.8–43.8, p16 44.6 ms; +1–2 %; prefill unchanged.
> **Baseline correction:** eager `-lm none` llama prefill is 31.90 / 54.49 /
> 95.34 / 166.93 tok/s → our prefill 1.8–2.0× / 1.64× / 1.31× / 0.98× (parity at
> 433 tokens); earlier 4.9–5.3× ratios used default-mmap prompt eval with
> ~4.8–5.0 s lazy first-touch. Prefill is upload-bandwidth-bound at 55–217 tokens
> and FFN-compute/attention-bound at 433; grouped FFN 2×2 was 9–17 % slower
> (occupancy) and reverted. Items still open: long-chunk prefill compute
> (attention tiling/GQA, lower-register FFN / 4-row tail / int8-dot4, chunk
> tuning), post-marker fence wait + decode GQA reads, residual missed-DMA/
> prefetch, long-position 128K timing, `inf bench` matrix, IQ3_XXS feature round.

1. Grouped/chunked MoE prefill (`C` tokens per chunk, expert grouping, grouped GEMM,
   scatter-add) — M4 tasks 1–3; current MoE prefill is token-by-token.
2. `int8` dot4 GEMM, tiled fp16 GEMM, tiled flash-attention, GQA KV sharing in decode
   attention, vectorized/word GEMV loads (M4 perf, M6 #1–2).
3. `q4` KIVI-style per-channel keys (currently per-32 symmetric for both K and V);
   `seal3`/`seal2` (M6 #4).
4. Prefill throughput targets (≥400 tok/s) and long-position 128K timing — not achieved
   on this hardware with the first-cut kernels (llama.cpp best prefill on this box:
   16.6 tok/s; ours: 9.7 tok/s at q8 16K, see M3).
5. `--vram-budget` explicit flag / margin tuning (auto-fit uses a 128 MiB margin hint
   and retry); dense engine KV allocation is not split across buffers (0.6B at 128K q4
   exceeds the 2 GiB single-allocation limit; 30B 128K q4 fits exactly).

## Files

- `shaders/kv_store_q4.comp`, `kv_store_both_q4.comp`, `attn_prefill_q4.comp`,
  `attn_decode_split_q4.comp`; `rope.comp`, `qk_norm_rope.comp` (YaRN).
- `crates/inf-kernels`: `kv_store_q4`, `kv_store_both_q4`, `attn_prefill_q4`,
  `attn_decode_q4`; push sizes for rope (36) / qk_norm_rope (48).
- `crates/inf-engine/src/lib.rs`: `KvFormat::Q4`, `RopeScale`, `yarn_params`,
  `EngineOpts.yarn`, dispatch arms.
- `crates/inf-engine/src/moe.rs`: `MoeOpts.yarn`, q4 store/attention, budget pre-cap.
- `crates/inf-cli/src/main.rs`: `--kv q4`, YaRN flags, auto-YaRN when `ctx > native`.

> **Round 11 note:** 16-token grouped FFN tiles (4 tokens/thread, W/dequant reused
> 4×, bitwise-safe; groups count >= 12) take p16 prefill 2653 -> **2507 ms
> (172.7 t/s, -5.5 %)** and p8 1736 -> **1690 ms (128.4, -2.7 %)**; p2/p4
> unchanged (bench 955/879, 1202/1214 ms); decode unchanged (p8 42.8 ms / 23.4
> t/s, p16 44.7-44.9 / 22.4); ids and warm-cache stats identical. Eager `-lm none`
> llama same window 31.51/55.10/95.50/166.99 tok/s -> ours 1.8-2.0x / 1.65x /
> 1.34x / 1.03x (ahead at all four). Open: attention prefill (~0.8 s of p16:
> norm+qkv 296, attn 242, o+add 224 ms), further FFN variants, post-marker fence
> wait, residual DMA/prefetch, bench matrix, IQ3_XXS.

> **Round 12 note:** GQA-shared q8 prefill attention (one WG per token/kv-head/4
> q-heads; K/V loaded+unpacked once and shared; q hoisted; 39 -> ~9.8 GB KV
> traffic) cuts attn_prefill 242 -> ~97 ms at p16 and 66 -> ~40 ms at p8: p16
> prefill 2507 -> **2337-2343 ms (184.8-185.3 t/s, -6.6 %)**, p8 1690 ->
> **1641-1684 ms (128.9-132.2)**; p4 1194-1211, p2 951/869; decode unchanged;
> ids identical; 0.2 % warm cache stat shift (FP reassociation). Eager `-lm none`
> llama same window 31.62/54.57/95.13/166.29 -> ours **1.83-2.0x / 1.65-1.67x /
> 1.36-1.39x / 1.11-1.12x**; decode 2.3-3.0x. Open: projection GEMMs (qkv 296 +
> o+add 224 ms), further FFN variants, decode post-marker fence wait, residual
> DMA/prefetch, bench matrix, IQ3_XXS.

> **Round 13 note:** 16x64 Q4_K projection GEMM tile (4 tokens x 2 rows/thread;
> W byte 0.125/FMA + dequant 0.25/FMA; bitwise identical, warm stats exact) cuts
> projections ~15-20%: p16 prefill 2337-2343 -> **2229-2231 ms (194.1-194.3
> t/s, -4.7 %)**, p8 1641-1684 -> **1593-1595 ms (136.0-136.2, -3.5 %)**, p4
> 1169/1179, p2 940/859 ms; decode unchanged; prompt B 721.6 ms / 19.4 t/s;
> dense ids same. Eager `-lm none` llama same window 31.86/54.23/94.89/166.04 ->
> ours **1.84-2.0x / 1.70-1.72x / 1.43x / 1.17x**; decode 2.3-3.0x. Open: 16x64
> Q6_K projection tile, further FFN variants (8 tokens/thread, 4-row tail,
> int8-dot4), post-marker fence wait, residual DMA/prefetch, bench matrix,
> IQ3_XXS.

> **Round 14 note:** 16x64 Q4_K grouped FFN tile (4 tokens x 2 rows/thread;
> 0.5 X-LDS/FMA vs 1.0 in 16t; same W/dequant per FMA; bitwise identical): p16
> prefill 2226.8 -> **2178.2 ms (198.8 t/s, -2.2 %)**, p8 1592.4 -> **1577.0 ms
> (137.6 t/s, -1.0 %)**, p2/p4 unchanged; decode unchanged; ids + warm stats
> identical. Eager `-lm none` llama 31.86/54.23/94.89/166.04 -> ours **1.83-2.0x
> / 1.70-1.71x / 1.45x / 1.20x**; decode 2.3-3.0x. Open: 16x64 Q6_K grouped down
> + projection tile, 8 tokens/thread/4-row tail FFN variants, decode double-buffer
> sync, residual DMA/prefetch, bench matrix, IQ3_XXS.

> **Round 15 note:** expert-cache default 4608 -> 5632 MiB (36-37 slots/layer,
> auto-fit; 6144 same 37) cuts misses/DMA and decode time: p8 1578 -> 1514 ms
> prefill, 42.8 -> 38.1 ms decode (26.2 t/s), hit 48.1 -> 52.8%, bytes 7335 ->
> 6569 MB; p16 2178 -> 2132 ms, 44.6 -> 40.1 ms (25.0 t/s), hit 41.4 -> 45.6%;
> p4 1169 -> 1115 ms prefill, 22.9 -> 25.9 t/s, 6830 -> 6047 MB; p2 bench gen
> 20.2 -> 22.1-22.9 t/s, prefill 940/862 -> 899/807 ms; bench overall gen 23.92
> t/s. Prompt B 641 ms / 21.4 t/s. Q6 16x64 grouped tile negative (p16 +5.0%,
> p8 +3.5%; opt-in only). Chunk 384 worse on p16; 512 kept. 128K q4 auto-fits
> 18 slots, 60.1 ms decode (16.6 t/s; 47.5 ms/21.1 in round-9 window). Eager
> llama same window 31.71/54.93/95.49/166.78 prefill, decode 8.91/8.98/7.97/7.97
> -> ours 1.93-2.15x / 1.77-1.78x / 1.50x / 1.22x prefill, 2.5-3.3x decode.

> **Round 16 note (pass complete):** cold fresh-process length matrix 108/216/
> 432/864 tokens: ours prefill 93.0/141.0/201.9/217.0 t/s, decode 24.7/26.3/26.8/
> 25.8 t/s; eager llama same window 54.62/95.67/168.15/150.51 t/s prefill,
> 9.33/9.54/8.94/7.25 t/s decode -> 1.70x/1.47x/1.20x/1.44x prefill, 2.65x/
> 2.76x/3.00x/3.56x decode; ids identical. Decode sync/overlap each ~0.7 ms/tok
> (low return). IQ3_XXS models in S:\qwen4 are qwen35moe/ernie4_5-moe/split-GGUF
> with 8-10 quant types -> deferred (block 98 B/256 confirmed). Optimization pass
> complete; remaining levers in M6_RESULTS §5.

> **Round 17 note (pass resumed):** decode long-gen is expert-miss upload bound
> (FFN GEMVs only ~4.5 ms/tok; host ~0.3 ms/tok). Cache policy fixed: protect
> only top max(2, slots/8)=4 hot experts/layer (was all 37 -> every miss evicted
> hot). p8 64-gen 50.8 -> 44.6 ms/tok (22.4 t/s), upload 16312 -> 13664 MB;
> p2 64-gen 56.2 -> 46.5 ms (21.5 t/s), upload 17456 -> 13276 MB; prompt B
> 32-gen 21.4 -> 23.1 t/s (prefill 650->699 ms tradeoff); bench overall gen
> 23.92 -> 24.85 t/s; 8-gen unchanged (p8 26.6 t/s, p16 25.2-25.3); 128K q4
> unchanged (73-74 ms/tok). Also 2-row/WG Q6_K down kernel (+~1.5% at 64-gen,
> neutral short; kept on). llama -n64 eager: 63.3-63.6 ms/tok (15.7-15.8 t/s)
> vs ours 44.6-46.5 -> 1.36-1.42x. `INF_MOE_PROTECT`, `INF_MOE_DOWN2R` envs.

> **Round 18-20 notes:** R18: preload reverse ticks (44.6->46.1 ms p8 64-gen) and
> fewer preloaded experts (p8 prompt+gen 4484 vs 4632-4855 ms) negative; decode
> breakdown FFN GEMVs 4.4 / qkv 8.8 / head 3.0 ms of 37.2. R19: 4-row/WG Q4_K
> GEMV (bitwise identical) small gains (p8 64-gen 44.1->43.7 ms, prompt B
> 42.7->42.0 ms, p16 39.2->38.8 ms). R20: word-load qs + 3-word scale/min in
> gemm_q4_k_n64, grouped q4 16t/n64, grouped q6 16t, moe_gate_up_silu_q4k
> (bitwise identical): p16 prefill 2121.8 -> 1840.8 ms (235.2 t/s, -13.2%),
> p8 1509.7 -> 1375.3 (157.8, -8.9%), p4 1022 ms, p2 850/755 ms; p8 8-gen decode
> 37.0 -> 35.9 ms; prompt B 676.5 ms / 24.0 t/s; 64-gen p2 22.3 / p8 23.4 t/s.
> vs eager llama same window: prefill 2.03-2.28x/1.95x/1.61x/1.37x, decode
> 2.5-3.1x (8-gen). Remaining: 8t grouped fallbacks, q6 GEMV scales/head r4,
> decode miss policy, attention tails, IQ3_XXS deferred.

> **Round 21 note (pass complete):** 8-token grouped fallbacks (groups <12)
> word-load qs + 3-word scales: p2 prefill 850/755 -> 831/718 ms (66.2-76.6
> t/s), p4 1022/1020 -> 993/996 ms (109.6-109.8), p8 1375 -> 1364 ms (159.1),
> p16 1841 -> 1832 ms (236.4); ids identical; warm stats shift <=0.05% (FMA
> contraction, documented). Prompt B 676.5 ms / 24.2 t/s; dense 17.4 ms / 4.2
> ms. Final vs eager llama: prefill 2.08-2.40x/2.00-2.01x/1.63x/1.38x, decode
> 2.5-3.1x; cold matrix 98/154/232/256 t/s. Gains now small -> pass complete;
> remaining ideas in M6_RESULTS §5.

> **Round 22 note (IQ3_XXS family support):** tables from ggml-common.h; IQ3_XXS/
> IQ3_S/IQ2_S + Q5_K/Q8_0 kernels across dense and MoE. Qwen3-0.6B IQ3_XXS ids
> exact vs llama (`--kv f16`): 5.6× prefill (21.8 vs 121.8 ms), 1.17× decode
> (175 vs 150 t/s). 30B-A3B IQ3_XXS ids exact on 5-token + p2/p4/p8/p16 prompts;
> vs eager llama same window prefill 2.82–4.56×, 8-gen decode 5.2–5.8×, 64-gen
> 30.3–32.2 t/s vs 8.59–8.61 (llama 12 GB partly on CPU). 64-gen IQ decode faster
> than Q4_K_M (30–32 vs 22–23 t/s); prefill byte-load (1248 vs ~850 ms p2) —
> word/n64 IQ tiles next. Local S:\qwen4 IQ3_XXS models still need qwen35moe/
> ernie4_5-moe architectures.

> **Round 23 note (IQ prefill/profile + ERNIE-4.5-MoE):** 16×64 word-load IQ
> GEMMs + Q5_K/Q8_0 n64 + calibrated IQ3_XXS profile: 30B p2/p8/p16 prefill
> **785/1367/2106 ms (70.1/158.7/205.6 t/s)**, 64-gen p2/p8 26.7/28.0 t/s
> (same-window llama 5.65×/3.52×); prefill now at/above Q4_K_M. ERNIE-4.5-21B
> (`ernie4_5-moe`, IQ4_XS/IQ4_NL, SPM) validated: deterministic greedy prompts
> exact vs llama; chat prompt 128-gen 42.4 t/s prefill / 18.7 t/s decode vs
> llama 7.21/7.67 (5.9×/2.44×). Local `qwen35moe`/Qwen4 split/Muse still
> deferred. Details in M6_RESULTS §2.27.
