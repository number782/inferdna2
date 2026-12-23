# Qwen4 QSA prefill / speculation prior-art scan (round 117, P7 follow-up)

Scope: verify the round-116 engine-list claims for the QSA-prefill and Qwen4-speculation cohort and mine mechanisms for inferdna2 (Rust+Vulkan, RX 6600M `gfx1032`, wave32, no cooperative matrices, 8
GiB, Windows/Adrenalin). Companion to [engine_list_scan.md](engine_list_scan.md) and [PRIOR_ART.md](../../docs/PRIOR_ART.md) §6. No production code changed; this is the only tracked file written.

## Method and evidence

- Fetched 2026-12-24 (Australia/Sydney) by shallow clone or tarball; sources in `tools/ref/scan_work/` (gitignored). No code copied — concepts, refs and short quotes only. Licences:
  Citron/PolyStrata/Strata/Talus MIT; Strix/Radiance Apache-2.0; no BUSL project read.
- Pinned revisions (refs below are against these): `kazuho/citron` → redirects to `kazuho/citri-qwen4-rx7900xtx` main `001f2f50a41e23fc3cb8f97e88d9a9bb724cd49c` (Release 0.1.4, 2026-12-23; full
  history; `macOS` `9a1fb767`, `prefill-schedules` `38f85718`, `dflash2-verify-perf` `8531299e`); `simplexai-labs/PolyStrata` `a6dad14c77cca8d540059372a1eb2e047fa5f3a8`;
  `hyukudan/strix-halo-engine-lab` `aeed68ca18aa906cbaa38cdaaacd51b7ad4a4d90`; `Niko1221/Strata` `b931c30634583e5db46bb8ef95433b13d588c249`; `aiordanescu/talus-public` `strix`
  `456ae5ff50ea9fe44bc687c3f94d086d84cbd60d`; `nsbradley88/talus-public` main `1f58b127681670a459307ef69253874de531eb7a`; `StillDeadcode/radiance` main `fdf733d9307ee462d1ac270973b7b7c18fde8609`
  (2.13.0; Codeberg `git clone` failed "expected packfile", HTTP archive worked).
- Read in full/relevant sections: Citron `README.md`, `benchmark.md`, `lib/citri/engine/qwen4/rx7900xtx/*.rb`, `qwen4_*.comp|glsl`, `attention_tile.comp`, `prompt_attention.comp`; `git show c4465db`,
  `git show 68baf34`; `macOS` README. PolyStrata `README.md`, `docs/models/qwen4.md`, `docs/BASINKV.md`, `docs/QSAROWS.md`, `docs/research/looped_qwen4_rfc.md`, `engine/src/poly/qwen4.cu`
  (score/topk), `engine/src/kernels/cuda/qsa_select.cu` (RDNA2 tiling). Strix `docs/engine/prefill/index-score-wmma.md`, `qsa-attend-kv-tiled.md`, `qsa-score-group-fusion.md`, `docs/optimizations.md`
  (QSA/spec), `dense_flash_budget.hpp`. Talus `docs/LOOPED.md`, `docs/guides/qwen4-fast-then-deeper.md`, `docs/MODELS.md`, `README.md`. Radiance `README.md`, `docs/QSA.md`, `docs/QWEN4-35B.md`,
  `libr2d/README.md`. Strata `README.md`, `docs/QWEN4_35B.md`, `docs/AMD_HIP.md`.
- README/docs-only (not source-verified): Strata kernels; PolyStrata CUDA/HIP Qwen4 prefill kernels other than QSA score/top-k; Radiance kernels; Strix RotLUT/EXL3; Talus depth-attention kernels.
- HF API checks: `RadixArk/Qwen4-35B-A3B-Dflash2` `162f0a55c9d0…` (~0.8 GB, Apache-2.0), `gufo-org/Qwen4-35B-A3B-DFlash2-GGUF` `66d7eb473e4a…`, `j2ipper/Qwen4-35B-A3B-MTP-draft-head` `96aa7efe8968…`
  (69,106,688 B) — all public.
- Unreachable/unverified: no target host unreachable. Not verified: Talus fork's "51 gfx1151 depth-attention commits" (shallow clone); Strix device timings marked pending in its docs; Radiance on
  RDNA2 Qwen4 (no measurement); PolyStrata HIP on RDNA2/3 (README: source-portable, hardware run pending).

## 1. Citron / Citri (MIT) — only Vulkan Qwen4 engine found

Status: `kazuho/citron` redirects to `kazuho/citri-qwen4-rx7900xtx`, the Qwen4/RX 7900 XTX engine of the Citri runtime (`README.md:1-18`). Ruby + C + Vulkan compute (glslc/SPIR-V; `deps/llama.cpp`,
  `deps/qwen4-langfix`), RDNA3/gfx1100, 256K default context, GSQ-RCO IQ3_XXS; active. `macOS` branch = separate Metal-prefill / hybrid-decode / `--mtp` engine (`macOS:README.md`), not Vulkan. 24
  GB-class: arenas 16.5–23.2 GiB.

Speculation — verified; "deferred-commit drafting" reframed:
- DFlash2 default-on (`README.md:39-40,65`), not draftless; a drafter is required (`--disable-draft` disables it). Loads gufo-org BF16 Qwen4 DFlash2 as Q8_0 matrices + BF16 selector tables
  (`draft_graph.rb:29-38`). Width 8 default (2/4/8; `generation.rb:43-46`); verify 1..8 rows incl. anchor (`qwen4_verifier.rb:8-12`); drafter computes an 8-position block once per round and adaptive
  greedy picks the prefix to verify (`dflash2.rb:8-62,64-103`; benchmark.md:223-247: +1.3–6.0 % TG per prompt, +3.94 % aggregate, answers byte-identical); speculative sampling with positive residual
  (`dflash2.rb:134-164`).
- Deferred commit is a verifier scheduling trick: `commit(count, defer: true)` stores the accepted-prefix restore and `run_target` folds it into the *next* target submission, one `vkQueueSubmit`/host
  wait per round (`qwen4_verifier.rb:391-409,430-433`; commit `c4465db` "Fold accepted-prefix restoration into the following target submission"). No draftless scheme exists in full history (`git log
  -S'deferred-commit'`, `-S'draftless'`: none).
- Verifier state: per-row prefix snapshots, `COMMIT_MODES` 1..8; benchmark.md:283 "saves seven full prefix states per recurrent layer and retains the live state after full acceptance"; CPU commit
  ~0.012 ms/round (benchmark.md:256).
- DFlash2 geometry (`draft_graph.rb:9-27`): 5 layers, `block_size` 8, `sliding_window` 2048, `selector_rank` 256, `selector_top_k` 16, `target_feature` `hc_mixed`, 5 taps at target blocks
  20,24,28,32,36 (benchmark.md:947); Q8 drafter 272.35 MiB weights / 298.73 MiB arena at width 8; selector tables 242.5 MiB host-visible (benchmark.md:250-262).

QSA prefill:
- Geometry matches ours: 4 indexer heads × 128, 4-key pools, `top_k` 2048 → 512 pools (`qwen4.rb:740-752`); dense at `n_pools <= 512` (≤2051 cells); indexer scored only when `n > keep`
  (`qwen4.rb:757-770`, `qwen4_cutoff.comp:37-41`). Pool = mean of 4 keys, RMSNorm, RoPE at pool first member (`qwen4_pool_prompt.comp`).
- Prompt selection is a per-token radix histogram, 1 WG/token, not O(n²) rank: `qwen4_cutoff.comp` (PROMPT) bins high score bits (`scores>>20`), refines 6 bits/pass, emits pools in **ascending
  position order**, then ties, then tail cells (`:109-130`; `qwen4.rb:357-374`). Scoring is tiled: `qwen4_scores_prompt.comp` (FP32, 32 rows × 8 lanes, 16-key tiles) or `qwen4_scores_matrix.comp`
  (WMMA, query hi/lo split `bits&0xffffe000`, `(x-upper)*1024`; benchmark.md:440: max abs score error 8.6e-6).
- Prompt attention: batch ≥512 → `qwen4_sparse_gated` (`qwen4_sparse_matrix.comp` `FUSE_GATE`; grid `[1,kvheads]×batch`; one 128-thread WG per (token, KV head) owns 8 query heads; each selected Q8 key
  unpacked once for 8 heads; 16-position tiles; online softmax; fuses sigmoid output gate). Batch 64–511 → `qwen4_sparse_matrix` + merge; batch <64 → `qwen4_sparse_qk`/`sparse_value`/`sparse_end`
  (`qwen4.rb:382-416`). Dense prompt (≤2051 cells) uses `prompt_attention.comp` (`graph_prefill.rb:90-99,102-130`): 16 query rows × 128-key tiles, all query heads sharing a KV head, f16 K/V, f32
  accum, splits + merge — **WMMA only**; non-matrix fallback `attention_tile.comp` ("Four query heads share each gathered K/V vector", 16-position tile partials, `:55-56`).
- Timing (24 GB RDNA3): 65k prompt 4,350 input tok/s at batch 4096 vs 21.8 s at old 512 (benchmark.md:411-443); 2,036-token prompt 0.55 s vs 1.70 s (commit `68baf34`); sparse attention + reduction
  3.07→1.73 s over 64,512 positions, pooled scoring 0.89→0.34 s (benchmark.md:424-430); "Sparse attention unpacks a selected Q8 key once for eight query heads" (benchmark.md:794). Prefill batch 4096
  (`qwen4.rb:24`), remainders split into powers of two (`tail_modes`, `qwen4_prompt_graph.rb:84-86`); looped target 128 rows at HEAD (`qwen4.rb:25`), commit `68baf34` reports looped 2048 then.
- `--looped`: three-pass adapter (sliderforthewin/Looped-Qwen4-35B-A3B; sections `0..12×1, 12..28×3, 28..40×1`, mixers 15/19/23/27; `qwen4_prompt_graph.rb:8-19`); per-pass K/V and recurrent state;
  DFlash2 works with it. `--langfix`: v4 table from yi-sudo/qwen4-langfix on answer tokens only, skipped in ``; not a perf lever.
- Non-transfer: `*_wmma`/`*_matrix`/`prompt_attention` need `GL_KHR_cooperative_matrix` (RDNA3), absent on RDNA2; 24 GB target assumptions. The row/split sparse-kernel geometry transfers (§4).

## 2. PolyStrata (MIT) and Strata (MIT)

PolyStrata: C++ `strata-poly`, CUDA + HIP + macOS Metal (+ SYCL tree), Windows/Linux; Qwen4 via `--family qwen4` / `qwen4-gsq` / `qwen4-gsq-swift`. "AMD HIP source-portable, hardware run pending"
  (`docs/models/qwen4.md:242-250`); community-verified on RX 9070 XT (gfx1201), not RDNA2.
- QSA prefill optimisations (verified, docs + kernels): past 2048 tokens the indexer was "the largest single cost of a prompt" at 158K (`docs/models/qwen4.md:580-600`). Default tiled scorer +
  coalesced top-k, bit-for-bit (`qsa_score_bits`, `qsa_topk_bits`): `q4_qsa_score_tiled_kernel` (`engine/src/poly/qwen4.cu:1480-1560`) has a CTA score 32 query rows × 64 pooled blocks from shared
  memory, a thread doing 2 rows × 4 blocks; "a block's 512 bytes are read from memory once a CTA instead of once a row"; binary- counter partial sums preserve the warp reduction order (same bits).
  `q4_qsa_topk_kernel` (`:1563+`): 4-pass 8-bit radix top-k, ascending cell ids + tail. Measured: RTX 4060 8 GB indexer+top-k 42.7→18.1 s (prompt 1,086→1,309 tok/s); **RX 5700 XT 8 GB (RDNA1, Windows
  HIP) 104.3→30.4 s, 462.6→589.5 tok/s (+27.4 %)** at 157,755 tokens; <2048 tokens unchanged (`docs/models/qwen4.md:584-598`).
- RDNA2 tuning in-tree (`engine/src/kernels/cuda/qsa_select.cu:467-472,508-513,579-600`): `sel_gfx103_device()`; FP32 tiled scorer (2 queries × 4 heads × TN blocks/thread) runs `32/128/16/8`
  [QT/NB/KC/TN] on gfx103x, "15 % faster there at 128 K (0.695 → 0.587 ms per 256 queries)" on RX 6900 XT — evidence that RDNA2-without-matrix-cores scoring works as a tiled FP32 GEMM-like kernel.
- Prompt batching / expert streaming on 8 GB: `--prompt-batch` (2048 in 8 GB-class configs in bench commands); `--stage-ring`/`--stage-next` double-buffer expert copies so the upload engine overlaps
  compute; 2,048-token prompt on 8 GB RTX 4060 laptop 1,040→1,225 tok/s; RX 5700 XT 6,000-token 493→552 tok/s; "the copies, not the multiplications, set the pace" (`docs/models/qwen4.md:342-363`).
  Qwen4 sparse prefill measured: RTX 5060 Laptop 8 GB 1,152–1,300 tok/s; RTX PRO 6000 10,345 tok/s.
- BasinKV (`docs/BASINKV.md`): opt-in sparse KV offload, fixed FP16 hot set (2,048 tokens/layer) + pinned host int8/wht_int4 history, block index + async prefetch; supports `qwen4exp`, MTP, DFlash2.
  Long-context VRAM relief (62–122 MiB at 128K), not a 2k-prompt lever at our ctx.
- Looped Qwen4 (`docs/research/looped_qwen4_rfc.md`): same three-pass core L12–L27 adapter; 22.81 MiB weights, +80 % KV cache (18 QSA slots vs 10), +50.25 MiB GDN state at T=3;
  `--loop-adapter/--loop-passes`; DFlash2 taps in the core fire only on the final pass. Quality feature; ~1.8× prefill compute.

Strata: C++ main engine, CUDA + HIP; AMD HIP package for RX 6000 exists only for gfx1030/gfx1031 and is "not tested on a real card"; "RDNA2 has no matrix cores ... plain kernels"
  (`docs/AMD_HIP.md:37,63`); gfx1032 not covered. Qwen4/DFlash2/MTP work shared with PolyStrata; Qwen4 doc read is V100/Strix-Halo oriented. No independent QSA design.

## 3. Strix (Apache-2.0), Talus (MIT), Radiance (Apache-2.0)

Strix: C++20/HIP/CUDA, gfx1151 + RTX PRO 6000, exactness-gated (EXACT vs FAST/TURBO identities); not Vulkan.
- "QSA FP32 strip budgets" verified (`docs/engine/prefill/index-score-wmma.md:57-76`): `index_score_wmma` candidate (off by default, `idxscore16`) scores 16 query rows × 64 pooled keys per CTA, K16
  panels, f32 accum; one CTA stages its 16-row query panel once and scores `strips` consecutive 64-key strips. "The strip count is a byte budget of the key chunk that every CTA of one grid row reads":
  packed BF16 pool `clamp(strips/64,1,4)`; FP32 pool has twice the bytes, so it takes **half** the strips (1 at ≤8,128 blocks, 1 at 16,384, 2 at 65,536; 32/64 KiB chunks) — fixing an arm where the
  FP32 pool read a 64 KiB chunk per grid row, twice the other arms. Paired schedule reuses one strip's B fragments for two 16-row panels (half the pool reads; 35 KB LDS, 241 VGPR, no scratch).
- "Wave32 DPP zero-spill prefill attention" reframed: `qsa-attend-kv-tiled.md` describes a batched four-row QSA prefill attend (8 query heads/KV head; union of rows' selected blocks; K/V staged once
  for four rows; block-tiled KV image so a block is a contiguous 2 KiB/plane run instead of 7.5 KiB of rows; 41,540 B LDS for four wave pairs; the eight-row tile "never runs less compute", at best
  halves chunk fetches, not device-run). `STRIX_QSA_ATTEND_KV_TILED` default on, TR8 opt-in. DPP: `hip_wave32_dpp::xor32`/ `permlanex16` replace `__shfl_xor` (which "lowers to `ds_bpermute_b32` and
  queues on the LDS pipe", Radiance `docs/QSA.md`; Strix `hip_wave32_dpp.hpp`), bit-identical. "Zero-spill" is a VGPR-budget policy (`dense_flash_budget.hpp:8-27`: highest occupancy whose budget holds
  the key loop without spills; "a spill in the key loop costs more than one resident wave"). Measured QSA attend occupancy: 8192-row attend −8..−17 %, TTFT 32K 22.17→22.03 s, 131K 95.40→93.89 s
  (`docs/optimizations.md:1232-1245,1353-1405`).
- RotLUT/EXL3: weight-transform/quant levers, unrelated to QSA/speculation; not read.

Talus: Rust host + HIP kernels, gfx1151-only tuned (`README.md:115`), MIT.
- Qwen4 + DFlash2 verified: Talus 2.0 ships Qwen4-35B-A3B with **DFlash2 default** (RadixArk 0.8 GB, pinned `162f0a55…`; `docs/MODELS.md:538,663`); MTP with a trained j2ipper draft head is selectable
  and falls back when drafter files are absent; suffix drafter for repeated text. DFlash2 chat/code/edit 104.3/129.5/172.3 tok/s vs MTP 102.4/110.9/153.7; prompt pp2k 2,317 / pp32k 2,482 tok/s on
  gfx1151 (`README.md:16-35`; `docs/MODELS.md:529-575`). DFlash2 taps are `block-input` after the HC mix at layers `[20,24,28,32,36]` (PolyStrata gfx1151 report; Citron benchmark.md:947); Talus calls
  the target feature `hc_mixed` (`docs/MODELS.md:545`).
- "Prompt-Split" verified but **not** a prefill-batching win: only in `aiordanescu/talus-public` branch `strix` for Loop4-HC v3.0 looped Qwen4 (`docs/LOOPED.md:27,410-433,463-475`).
  `--loop-prompt-split on` runs prompt rows at stock depth (bridges off), generated tokens at T=3; "a prompt token still runs every pass, so each pass's KV and GDN state advances". Measured prompt:
  487 tok/s (2.3K) / 1,000 (37K) vs Uniform T=3 468/912 vs stock 882/1,799; decode 52.1 vs stock 97.3. The doc: "reads prompts only ~5–10 % faster than Uniform, because the prompt still runs every
  pass". Not applicable to non-looped Qwen4.

Radiance: C++20/HIP, Linux/ROCm only, RDNA4/3/2, Vega, CDNA, CPU; `libr2d` covers **gfx1030..gfx1036 including gfx1032**, wave32 VALU, no matrix cores; `libr2d/README.md`: "no bf16 arithmetic at all",
  only `v_mac_f32`, `v_dot2_f32_f16`, `v_dot4_i32_i8`; a CU has 64 KiB LDS and no async global→LDS copy. QSA kernels live in `libr4d`/`libhalo`/ `libgeneric`, **not** `libr2d`; Qwen4 doc says RDNA4
  provides the 8-head/4-token QSA catalogue; no RDNA2 Qwen4 run exists. Relevant to RDNA2 GEMM/GDN/MoE technique, not a proven RDNA2 QSA.
- `docs/QSA.md` is the best independent spec: exactness bound `pos+1 <= 2051` (dense bit-for-bit below; above it "a step with more than one query per sequence (prefill, mixed or speculative) issues
  dense attention"); prefill sparse attention is one row per query over the decode kernel; 8-row union tiling alternative (neighbours share 53–73 % of pages; 8 rows name 1,000–1,750 distinct pages vs
  4,104 summed), 16-key tiles staged once in LDS for 8 rows; R9700, 2,048 rows: 2.81→1.59 ms (10K), 2.87→1.98 ms (35K), but exact-to-rounding only (~13 % of bf16 outputs differ by 1 ulp; greedy pick
  changed in 2/6 prompts) and "a served engine runs every sparse launch on the decode kernel: the tiled form measured no faster ... within 0.5 %". Selector chunks find local top-k then merge, exact
  because a chunk's local top-k contains every global member (`docs/QSA.md`). Qwen4 + DFlash2: RadixArk drafter via `--draft-model`; MTP depth 2 best on R9700 (138→215 tok/s); no prefill numbers read.

## 4. Ranked proposals for inferdna2

Baseline: `prefill` is `for &t in ids { self.step(t)? }` (`crates/inferdna2-engine/src/qwen4_cpu.rs:750-755`), and `step` always calls `finish_head()` — full 248,320-logit head + host readback — for
  every prompt token; QSA is `qsa_prep → qsa_select → qsa_attend` per token (`qwen4_gpu.rs:4213-4286`); `qsa_select` ranks all pools O(n_pool²) in one WG (`shaders/qsa_select.comp:35-60`);
  `qsa_attend` is one WG per head (16 WGs), each re-decoding Q8 K/V for its head over all selected cells. r94 profile (older, indicative): GDN+FFN 25.2 ms/30 layers, QSA 3.5 ms/10, MoE 11.8 ms/40,
  head 2.24 ms/token; expert DMA 6–8 ms/token steady (30–40 misses at 6.5 GB/s). 60.5 s / 2058 = 29.4 ms/token is decode-like per-token work, not an O(n²) cliff; at 2058 tokens the indexer runs only
  for the last ~7 tokens.

1. **(a) Headless prefill**: skip `finish_head`/logits readback for non-final prompt tokens. ~2–3 ms/token = ~5–6 s of 60.5 s; final-token logits bit-identical. Effort 1–2 d; risk:
  snapshots/`prefill_with_snapshots` must still work. Prototype: `prefill_mode` in `Qwen4Cpu::prefill`; time with `INF_QWEN4_PROF`.
2. **(a) Batched prefill in chunks B=8..32, reusing existing 16-token GEMMs** — main win. `shaders/gemm_*_n64.comp` already cover Q4_K, Q5_K, Q6_K, Q8_0, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, IQ4_NL and
  `gemm_f32` (the r94 "only a subset" note is stale). Missing: BF16 GEMM (QSA `wk`/`wv`/`idx_q`/`idx_k`, mHC BF16 planes); F32 router can use `gemm_f32` if layout matches. Expert side: group the
  batch's token-expert assignments (Citron `@expert_tile`/`@ordered_jobs`, `qwen4_routed_prompt.comp`; PolyStrata grouped MoE) so each layer's ~256 experts load once per layer instead of ~30–40
  misses/token: ~14 GB per 40-layer pass vs ~80–110 GB estimated for token-by-token steady state (~2 s vs ~12–17 s at 6.5 GB/s); `moe_group_gemm_q4k/q6k` exist to build on. Dense weight reads amortise
  B×. Expected (needs profiling): 60.5 s → ~12–20 s (3–5×); stretch <10 s if compute-bound at ~3 TFLOP/s. Effort 1–2 wk. Risks: VRAM for B× activations/scratch on 8 GB; expert order/streaming; GEMM vs
  GEMV reduction order (per-layer replay check); per-row QSA/GDN state.
3. **(a/c) Row-oriented QSA attention: 8-heads-per-KV WG + split-K, for prefill and verify** — port Citron `qwen4_sparse_tiles.comp` geometry (non-matrix; 8 KB LDS): lanes = (16 cells × 16 channel
  residues); each cell's Q8 K/V decoded once and reused for all 8 query heads (vec4 ×2 in registers); 16-cell online-softmax steps; one partial (value sums, max, sum) per split/head + merge. Citron
  splits 32 selected positions per WG, grid `(splits, kvheads[, rows])`, same kernel for prompt and verify rows; "a token's result does not depend on the verification width" (`qwen4.rb:463-483`). Our
  16-WG/16-head layout reads each KV head's K/V 8× and fills 16 of 28 CUs; the earlier 2-WG GQA test (`docs/MODELS/qwen4.md:58-60`) was under-parallelised, not proof that head-sharing loses — the
  split axis fills the GPU. Dense prompt rows run the same body with `n_sel = n_cells`. QSA attention at 2058 is ~175 G MAC over 10 layers (~0.1–0.6 s at 1–3 TFLOP/s), so prototype decode-at-2k first
  (35.5 ms baseline), prompt second. Effort 3–5 d + oracle. Risks: K-dot summation order (q8 drift already ~0.4 raw logits at 2k; compare ids, f16 opt-in); subgroup clustered ops on Adrenalin/gfx1032
  (fallback to shared reduction); 32 KB LDS rules out Strix's 41.5 KB 4-row×8-head tile.
4. **(a) QSA indexer/selector for long prompts (and deep verify)** — negligible at 2058; at 4k–32k our O(n_pool²) `qsa_select` becomes the cost PolyStrata/Citron attacked. Replace with (i) tiled FP32
  score, 32 query rows × 64 pools (PolyStrata `q4_qsa_score_tiled_kernel`; each 128-f32 pool read once per CTA; bit-exact via ordered partial sums), and (ii) radix top-k (PolyStrata 4-pass 8-bit, or
  Citron `qwen4_cutoff`), emitting pools in ascending position order + tail. RDNA2 evidence: gfx103x tiling 32/128/16/8 gave +15 % on RX 6900 XT; RX 5700 XT indexer+top-k −71 % time at 157k. Vulkan
  GLSL f32 pools; keep 32 KB LDS via 32 rows × 32 pools, f16 keys, or 16×64. Effort 2–3 d. Risk: selection tie/order (only softmax sum order changes; compare sets and ids; keep decode/prefill on one
  kernel). Prototype with `qsa_gpu_bench` + 16k.
5. **(a) Chunk/tail policy**: binary decomposition (largest power of two below B, then tail bits; 2058 = 2048+8+2 or 1024+512+…), B chosen by VRAM/scratch; last token/chunk keeps the head. Folded into
  #2; runtime `m_tokens` in the 16-token GEMMs + masked last tile.
6. **(a) GDN prompt scan** — 30 layers, currently token-by-token. Citron batches DeltaNet coefficients/positions (`qwen4_delta_prompt`/`delta_wave`: two adjacent state columns share
  key/query/coefficients; benchmark.md:794-798); Strix/PolyStrata use chunked WY scans (`gdn_chunk_scan` chunk 64; Strix 16/32-row chunks). A batched token-major GDN step (weights loaded once per B
  tokens, per-row state sequential) suffices for prefill and verify; chunked scan only if GDN is >20 % after #2. Effort 3–5 d; risk: same-bits contract (our GDN is sensitive; Citron keeps scalar
  contraction points and 64-lane reduction order).
7. **(b) Speculation: DFlash2 vs blk.40 MTP.** Both need the batched verifier; do #2/#3 first. DFlash2-for-Qwen4 is real (Citron/Talus/Radiance default to it): assets verified above; 5-layer drafter,
  block 8, 2048 ring, selector rank 256 top-16, 5 taps at blocks 20/24/28/32/36 (`hc_mixed`), Q8 drafter + BF16 selector tables, target and drafter share the head + embeddings, one 8-position
  block/round + adaptive cutoff, verify ≤8 rows. **8 GB fit decides**: Citron's Q8 drafter is ~272 MiB device + 242.5 MiB host selector tables; Talus adds 542 MiB (Q8) / 414 MiB (Q4_0) on unified
  memory; our card already holds dense weights + 90 expert slots + QSA state (50 MiB at ctx 4096). Streaming 272 MiB/round from host at 6.5 GB/s (~42 ms) is not viable; it must be resident, costing
  ~20–30 expert slots or a smaller context. blk.40 MTP weights live in the host expert arena and stream only 8 selected experts/draft step (~15 MB), so VRAM cost ≈ 0; r94 estimates 1.2–1.35× once
  verify is batched. DFlash2 external yields (Citron 2.9–3.8 emitted tokens/round; Talus 2.0–2.5) beat unmeasured MTP acceptance on our GSQ-RCO file, and llama.cpp MTP gave wrong tokens on this
  conversion (r94). Recommendation: prototype DFlash2 only if ≥0.3 GiB is free on the 8 GB card after #2 at ctx 4096 (or accept fewer slots/ctx 2048); else MTP blk.40 first, DFlash2 second. Effort:
  batched verify 1–2 wk (#2/#3), then MTP ~1 wk or DFlash2 drafter/selector/ 5-layer graph ~1.5–2 wk. Risks: host-visible selector tables on Vulkan bindings, Q8/BF16 drafter kernels, feature taps into
  mHC internals, greedy-id parity. **Deferred commit** (Citron `c4465db`): adopt when verify lands — fold accepted-prefix restore into the next target submit, one submit/wait per round; cheap 1–3 d.
  Real cost is per-row rollback state on 8 GB (Citron keeps 7 snapshots/layer; PolyStrata/Talus/ Radiance replay instead; our GDN snapshot is 60 MiB + QSA cells), so store compact per-row GDN deltas
  or replay; modest gain — do not let it delay #2/#3.
8. **(c) Smaller Vulkan/RDNA2 items**: (i) Q8 K/V layout: pack 8 f16 block scales into 4 words after 64 code words (68 words/256 ch) vs 72, contiguous per-head rows; ~5.5 % KV bytes and fewer gathers
  in the 8-head kernel (`qwen4_kv.glsl`); verify f16-scale q8 logits. (ii) Subgroup reductions: replace `qsa_attend`'s `s_red[256]` LDS tree (8 barriers) and `qsa_select`'s serial loops with
  `subgroupAdd/Max`/clustered ops; Radiance notes DPP `row_xmask` avoids `ds_bpermute` on the LDS pipe, but Vulkan GLSL cannot name DPP — rely on driver lowering and measure on Adrenalin;
  bit-identical only if the tree matches. (iii) Expert lookahead: overlap next layer's loads with current compute; PolyStrata uses `--stage-ring/--stage-next` (upload stream/pinned buffer) for an 8 GB
  laptop win (1,040→1,225 tok/s); on Vulkan this depends on how expert DMA is issued (compute copy vs `vkCmdCopyBuffer`), so prototype first.

## 5. Explicit non-transfers, caveats, list-claim corrections

- RDNA3/gfx11 WMMA / `GL_KHR_cooperative_matrix` (`*_wmma`, `*_matrix`, `prompt_attention`, `qwen4_scores_matrix`, `qwen4_sparse_matrix/gated`, Strix `index_score_wmma`, PolyStrata HIP WMMA, Radiance
  libr4d/halo): absent on gfx1032; all matrix-core prefill speedups and f16/bf16 WMMA arithmetic excluded.
- gfx1151-only: 64 KiB LDS (Strix 41.5 KB four-row tile, 35 KB paired scorer), BF16 arithmetic, 32–64-row WMMA tiles, gfx12/gfx11 instruction selection. gfx1032 has no native BF16 arithmetic and no
  async global→LDS copy (Radiance `libr2d/README.md`); wave32 + int8/f16 dot products are the usable path; 32 KB per-WG shared memory shapes the QSA tile design.
- CUDA/HIP-only: PolyStrata/Strata/Talus/Strix/Radiance kernels cannot link into a Vulkan engine; only algorithms/schedules transfer. Radiance is Linux/ROCm only; Strata's RDNA2 package is
  gfx1030/gfx1031, untested, not gfx1032.
- 24 GB assumptions: Citron arenas 16.5–23.2 GiB / 4096-row batches; DFlash2 Q8 drafter 272 MiB device; do not copy batch sizes/arenas to 8 GB.
- Licences/attribution: all MIT or Apache-2.0; if adopted, record Citron (MIT), PolyStrata/Strata (MIT), Strix/Radiance (Apache-2.0), Talus (MIT) in `PRIOR_ART` §4 and the round handoff. No code
  copied into this tree.
- List-claim corrections: Citron "deferred-commit drafting" = deferred accepted-prefix restore inside DFlash2 verify (drafter required; default width 8, verify 1..8); Talus "Prompt-Split" = Loop4-HC
  looped-Qwen4 prompt/generation depth split, only ~5–10 % faster than Uniform T=3 and slower than stock, not a prefill-batching technique; PolyStrata "Looped Qwen4" = three-pass quality adapter
  (~1.8× prefill compute), not a prefill optimisation; Strix "Wave32 DPP zero-spill prefill attention" = DPP in wave reductions + zero-spill VGPR/occupancy policy + four-row union-tiled QSA attend
  (compile-covered only; TR8 not device-run), not a single named kernel; "QSA FP32 strip budgets" verified as key-chunk byte budget (FP32 pool half the strips of packed BF16). Strata stack:
  C++/HIP/CUDA in the Strata repo; SYCL tree is in PolyStrata (not checked in Strata). Nothing here contradicts r94's MTP estimate or r110's GQA finding; r110 only showed the 2-WG sharing variant
  slower, not that all head-sharing loses.
