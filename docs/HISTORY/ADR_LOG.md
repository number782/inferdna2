> **ARCHIVED (historical record, rounds 1-112).** Active current state: [STATUS.md](../STATUS.md), [INDEX.md](../INDEX.md), [MODELS/](../MODELS/). Old-path mapping: [INDEX.md](../INDEX.md). Original text below is preserved; some links may use pre-restructure paths.

# Architecture decision log (ADR-1..48, historical)

Moved from docs/ARCHITECTURE.md section 14; superseded by [docs/DECISIONS.md](../DECISIONS.md) for the compact current decision table. Dates/rounds preserved.

## 14. Architecture decision records (short)

- **ADR-1 — `ash` + manual Vulkan, no engine crate.** Rationale: exact control of
  queues, timelines, BDA, specialization, readback; single device.
- **ADR-2 — pure-GPU expert execution v1, pluggable seam.** Requirement; revisit with
  measurements in M6.
- **ADR-3 — per-layer host readback of top-8, prefetch-gated.** Correct and simple;
  latency hidden by temporal prefetch; no speculative routing.
- **ADR-4 — uniform expert slots + optional host arena.** Cheap copies, simple cache
  addressing; memory overhead ~few % vs ideal.
- **ADR-5 — 32 KB LDS contract.** Matches driver report; an opt-in override to 48 KB
  (like RustingStrata) can be tested after kernels work.
- **ADR-6 — q8_0 default KV at 16K; q4 for 128K; SealKV R&D.** Fits the 8 GiB budget;
  matches the user's "seal2 papers" interest without blocking v1.
- **ADR-7 — wave32 forced via subgroup size control.** RDNA2's native wave32; all
  reduction code assumes 32 lanes.
- **ADR-8 — multi-architecture MoE surface, not one fixed graph.** `MoeEngine`
  covers Qwen3-MoE (`qwen3_moe`, top-8, no shared expert) and ERNIE-4.5-MoE
  (`ernie4_5-moe`: leading dense layers, top-6/64, per-layer router bias,
  always-on shared expert, NORM RoPE, tied output) with runtime role/type checks;
  `qwen35moe` (SSM hybrid) and Qwen4 remain out of scope until their own graphs.
- **ADR-9 — low-bit formats behind one table region.** IQ4_XS/IQ4_NL join
  IQ2_S/IQ3_XXS/IQ3_S in `iq_tables.rs` (2852-word region appended to weights and
  slots); per-layer types may mix freely inside ERNIE MoE experts and attention.
- **ADR-10 — modularise on the repeating axes, not per architecture (round 67).**
  Capability registry + model feature probe + flow planner
  (`docs/ENGINE_FLOW.md`, `crates/inferdna2-engine/src/capabilities.rs`,
  `inferdna2 flow`). Quant format, block op, memory/state service and schedule
  are the modules; an architecture is a feature vector + recipe. Hot paths stay
  specialised/fused inside modules; the recipe/plan is static and resolved once.
  Reuse attaches to capabilities: grouped MoE (`moe.rs` pattern), expert
  cache/arena/staging, batched/layer-major prefill, GDN/mHC/PLE/indexer blocks,
  MTP/snapshots. qwen4exp is the first new recipe on this path, not a new
  vertical engine. See `docs/ENGINE_FLOW.md`.
- **ADR-11 — imported host expert arena for streamed MoE (round 68).** For
  qwen35moe, preload experts into VirtualAlloc'd RAM imported via
  `VK_EXT_external_memory_host` (10.35 GiB, ~5.2 s load) and DMA misses
  directly arena->VRAM slot; keeps the mmap->HOST_CACHED staging path as
  `INF_Q35MOE_ARENA=0`/automatic fallback. Cache sizing caps slots against
  `VK_EXT_memory_budget` minus 1 GiB headroom (`INF_Q35MOE_HEADROOM_MB`) so
  the desktop and post-cache host allocations cannot strand the cache. This
  is the generic `WeightStore`/host-arena service `moe.rs` already used,
  now shared in behaviour with qwen35moe (0.36 ms/miss staging -> direct DMA;
  p2 read 2887->2214 ms, decode 59->41.5 ms/step; llama read gap -49% -> -30%,
  write +391%).
- **ADR-12 - Muse-Glimmer-1.5-30B as a CPU-first text-decoder backend (round 70).**
  Muse-Glimmer-1.5-30B (52 layers, hidden 6656, FFN 19968, GQA 32/2x128, 3:1
  SWA 2048/NoPE, gated attention, IQ3_XXS body / Q4_K K,V / Q5_K head, 10.7 GiB
  mmap) does not fit the 8 GiB RX 6600M, so the first support is a CPU engine
  (`crates/inferdna2-engine/src/muse_cpu.rs`): AVX2 Q8_K/IQ3_XXS/Q4_K/Q5_K
  kernels, NORM-style RoPE on SWA layers only (matching llama
  `LLAMA_ROPE_TYPE_NORM` for `LLM_ARCH_MUSE_GLIMMER`), causal GQA SWA
  attention, qk-norm, sigmoid output gate, SwiGLU, post norms eps 1e-8, head
  logit_scale 0.196116138 + tanh softcap 20, f32 K+V KV cache (~416 MiB at
  4096). Prompt prefill is batched layer-major (chunk 16) with a shared-decode
  many-token IQ3_XXS kernel (round 71: grid/sign/scale per block decoded once
  for up to 16 tokens; `INF_MUSE_M4=1` keeps the round-70 4-token kernel);
  decode is token-by-token. Full-state snapshots (pos + used f32 K+V prefix;
  106,496 B/token) and `prefill_with_snapshots` enable Session chat/serve
  prefix reuse; Muse chat headers are `<|start|>assistant`. The process
  disables Windows 11 EcoQoS via
  `SetProcessInformation(ProcessPowerThrottling, StateMask=0)`; otherwise a
  windowless process falls from ~8 busy cores to ~2 after ~3 s and decode
  collapses from ~444 ms to ~2 s/token. Same-window greedy vs llama CPU:
  short prompt 1.38 vs 1.84 s (round 70: 1.70), short decode ~445 vs
  392 ms/forward, p2 prompt 7.1-7.8 vs 2.87 s (2.5-2.7x slower; llama tiled
  GEMM; round 70: 9.09 s) and p2 decode ~490 vs 398 ms/forward; greedy ids
  exact. Serve prefix reuse: identical 6-token prompt 6 cached/0 ms; chat
  turn 2 142 cached/21 new (3.7 s vs 20.5 s); snapshot ~15.1 MiB at 142 tok,
  ~416 MiB at 4096. Round 73 adds prompt-lookup speculation (`verify_drafts`:
  batched causal/SWA verify with Q5_K head at every draft position; Session
  greedy `--spec prompt`/`auto`, ctx clamp, end-snapshot logits taken from the
  rolled-back local logits): p2 16-gen decode 9.2-9.7 -> 5.0-5.3 s (k4) /
  4.0-4.2 s (k8), greedy ids exact across max-new 1..24 and stop-id; repeated
  serve 13.9 -> 4.0 s. Round 74 batches the Q5_K head (`q5k_dot_q8k_many_avx2`
  + `gemm_q5k_batch`, each 176-byte head block decoded once per 4-row group, so
  the 924 MB head is read once per verify): verify(k8) 1.72 -> 1.54 s, k8
  16-gen 3.4-4.2 s (2.3-2.7x), serve repeat 3.7-4.0 s. Round 72's tiled-lite
  prefill kernel was rejected (slower than the many kernel, logit drift). The
  round-72 vision probe (llama.cpp b13565 CPU works) fed round 75's CPU CLIP
  tower (ADR-13); `--spec prompt` is wired, DFlash2/MTP/draft-model remain
  open (Muse Q4_K_M draft GGUF downloaded in round 75; runtime not started);
  no Vulkan Muse path yet. The backend is selected by `Runner::MuseCpu`/
  Session; `--spec draft|mtp` are rejected and eos/eot (200001/200008) stop
  while `<|eom|>` (200007) continues.
- **ADR-13 — Muse-Glimmer-1.5 vision as a CPU CLIP tower + position-scoped image
  embeddings (round 75).** `crates/inferdna2-engine/src/muse_vision.rs` loads
  the `clip` mmproj only when `clip.vision.projector_type == "muse-glimmer-1.5"`
  (b13413 cannot load 1.5; 1.0 has a different conv0-only/pos-swapped graph),
  validates the fixed geometry (patch 14, hidden 1536, FFN 8960, 50 layers,
  16x96 heads, merge 2, proj 6656, 32x32 pos table) and runs: PNG/JPEG decode
  (png 0.18 / jpeg-decoder 0.3) -> smart_resize(28px cells, max_tokens 1024,
  llama larger-token tie) -> Lanczos3 antialias stretch resize -> mean/std 0.5
  normalize -> patch conv w0+w1 folded -> border-clamp bilinear pos table
  (`base[h*32+w]`, verified against b13565 dumps; HF zero-pads instead) -> LN
  pre -> 32x32-patch window order -> 50 blocks (LN1, Q/K/V+biases, 2D NORM RoPE
  adjacent pairs dims 0..47 pos_w=w+1 / 48..95 pos_h=h+1 theta 10000^(-j/24),
  non-causal window (37) or full-image (13: il%4==3 or 49) attention, O+bias
  residual, LN2, up 8960 GELU-erf, down residual) -> unpermute -> LN post ->
  2x2 pixel shuffle `out[4c+s]` s=TL,TR,BL,BR -> adapter mm0->GELU->mm1->
  GELU->mm2 -> raw `[n_out][6656]`. f32 GEMMs use `matrixmultiply::sgemm`
  split across `MusePool`; f16->f32 weight conversion is parallel per matrix.
  Image rows enter `MuseCpu` through absolute-position `image_ranges` (Runner
  `set_image_embeddings`) and receive the same weightless RMSNorm eps 1e-5 as
  token embeddings once (adapter output is pre-RMSNorm, matching b13565
  `projected`). CLI `run`/`chat` take `--mmproj`/`--image`/`--image-max-tokens`;
  `<|patch|>` (200092) expands to `<|image_start|>` (200080) + n_out `<|patch|>`
  + `<|image_end|>` (200081); `ChatMessage.images` renders minijinja content
  parts (`.get('type','')`/`.get('text','')` rewritten) and chat keeps first-turn
  images across turns. Validation: 896x896 -> 64x64 patches -> 1024x6656 in
  37-48 s (16 threads; b13565 45.5-45.6 s); vs b13565 encode dump corners:
  after_posemb/pre_ln <=5e-5, encoder_out <=5e-4, projected <=0.011 (sum
  25422.15 vs 25426.59); 16-gen output on `r72_vision_test.png` exactly matches
  the b13565 reference. Round 76 completes the vision path: `strftime_now`
  renders the template's `Current date: YYYY-MM-DD` line (wide prompt 681 = 169
  base + 512 image tokens; text chat 142 -> 153); serve opens one shared
  `Arc<MuseVision>` with `--mmproj`, accepts OpenAI content parts
  (`image_url`: `data:` base64 / `file://` / local path; HTTP fetch rejected),
  caches embeddings by URL hash (8 entries), and passes absolute
  `image_ranges` to worker jobs; multi-turn histories re-expand placeholders
  and reuse KV snapshots. 896x448 -> 512 emb in 22.9 s (b13565 21.9 s), 8-gen
  output exact (` to=self<|message|>We need to answer:`); serve 64x64 first /
  repeat / follow-up 41.0 / 4.8 / 11.4 s. Not bit-exact (llama flash-attn uses
  f16 K/V); HF zero-pad pos and smart_resize tie order differ from llama;
  Lanczos/Pillow non-square exactness unverified; image parts render before
  message text; HTTP fetch disabled. DFlash2 draft asset (Q4_K_M 1.755 GiB,
  sha256 verified) is local; its runtime landed in round 77 (ADR-14), closing
  the last `flow` gap (13 fast, 0 gaps).
- **ADR-14 — Muse DFlash2 draft runtime + anchor-verified greedy speculation
  (round 77).** `crates/inferdna2-engine/src/muse_dflash.rs` loads `dflash`
  GGUFs and validates the fixed geometry (5 layers, 6656/19968, 32 Q / 8 KV
  x128, block 16, dynamic conv kernel 2/group 16, selector rank 256/top-16,
  SWA 2048, rope 500000, eps 1e-5, `target_layers=[2,14,26,38,50]`, mask
  201818). Q4_K + BF16 tensors are dequantized to row-major f32 at load
  (~11 GiB, ~2.6-3.0 s) for exact bring-up; matmuls use `matrixmultiply::
  sgemm` split over output rows across `MusePool`. Target `MuseCpu` captures
  residuals entering layers 2,14,26,38,50 (`TARGET_TAP_LAYERS`, both chunk and
  single-token paths), exposes raw `token_embd` rows, a raw Q5_K head (no
  scale/softcap; Q8_K hidden), and `verify_anchor_drafts([anchor]+drafts)`
  (<=16 tokens, logits after each). The encoder (`fc` 33280->6656 ->
  `enc.output_norm`) injects per-layer K/V at target positions into a
  5x8x2048x128 f32 SWA ring (K per-head RMSNorm + NeoX RoPE 500k, V raw). The
  5-layer block maps `[anchor, MASK x n]` at `base..base+n` from raw target
  embeddings: RMSNorm -> dynamic conv (side 0; weight = base + projected group
  coeff, taps t/t-1) -> Q/K/V (no bias) -> Q/K per-head RMSNorm -> NeoX RoPE
  -> non-causal GQA attention (scale 1/sqrt(128); context `j >= p-2047` plus
  all block positions) -> Wo -> conv side 1 -> residual -> RMSNorm -> conv
  side 0 -> SwiGLU -> down -> conv side 1 -> residual; `output_norm` -> raw
  target head rows 1..n -> top-16 candidates -> selector `gate = hidden @ h`,
  greedy walk `S(b)=U(b)+<A(pred)*gate,B(b)>` (ordering self-consistent;
  ties by token id).
  Session: `--spec draft|auto --draft <dflash.gguf> --spec-k 1..15` (greedy
  only; non-greedy falls back to baseline). Each step anchors
  `argmax(logits)` at `base=kv_tokens.len()`, drafts `k=min(spec_k,15,
  remaining-2, ctx_room-1)`, verifies `[anchor]+drafts`, accepts a prefix via
  `lds[0..k]`, emits anchor+drafts+next, rolls target KV back to
  `base+1+keep`, injects verify taps for anchor+kept drafts, and feeds/injects
  `next` when continuing. Snapshots/prefix reuse are disabled while DFlash is
  active (the draft ring is rebuilt from prompt taps via `reuse=0`). Output is
  target-exact by verification; acceptance drives speed. p2 16-gen: ids exact,
  14/14 accepted, gen 9.51 -> 3.34 s (2.85x), n20 12.12 -> 5.85 s (2.07x);
  short prompt exact but slower (2/9 accepted; reference DFlash also slower).
  Limits: f32 draft weights ~11 GiB/2.7 s load, fixed k (no adaptive), raw
  selector head on Q8_K hidden vs reference f32 (acceptance can differ),
  single sequence, no `serve` spec flags, SWA boundary >2048 untested, only
  DFlash2 variant. `flow` now reports 13 fast steps and no gaps; remaining
  work is further prompt/DFlash polish, Vulkan Muse, and robustness tests.
- **ADR-15 — Tiled IQ3_XXS×Q8_K prompt GEMM, parallel elementwise, post-hoc
  snapshots (round 78).** The round-71 shared-decode many kernel processed one
  weight row against up to 16 tokens while holding all 16 weight/sign vectors
  live (spills) and read the token matrix per row; the round-72 tiled-lite
  probe was slower. The new path in `muse_cpu.rs`
  (`gemm_iq3xxs_tiled_avx2`, dispatched from `gemm_iq3xxs_batch` for nt>=4,
  `INF_MUSE_TILED=0` keeps the old kernel) unpacks each 256-value IQ3_XXS
  block with AVX2 grid LUT/sign masks into **signed weight bytes** `[-62,62]`,
  computes scales and the activation-bias correction `128·Σ_s scale_s·Σw`,
  builds pre-biased activations `q1b = q8 ^ 0x80` and block-major src1 scales
  once per call, and runs **row tiles of 16** against 8-token YMM accumulators
  (`maddubs(q1b, w)` + `madd(scale)` → int lanes → `hsum − corr` →
  `(d·0.25)·sum·src1.d`). The K-block token slice (14 KiB at 55 tokens) is
  reused across the 16 rows in L1; accumulators+weight+temps fit 16 YMMs.
  Microbench (16 threads, m=55, loaded): 19968×6656 18.25 ms / 801 GFLOPS
  vs many 28.29 / 517; 6656×19968 17.07 / 856 vs 31.02 / 471; 4096×6656
  4.30 vs 6.05 ms; 6656×4096 4.88 vs 5.82 ms. Main-thread prefill hotspots
  move to `par_ranges` (pre/post RMSNorm+residual, attention+gate with
  per-job `scores`, SiLU). `prefill_with_snapshots` prefills in
  `prefill_batch()` chunks (default 64, clamp 1..128) and captures requested
  snapshots post-hoc via `snapshot_state_at(pos)` because causal KV rows `<p`
  are final after the chunk containing them; snapshot boundaries no longer
  force 16-token forwarding. p2 55-token prompt falls to **4.73-5.18 s**
  loaded (profile: ffn 3.45, qkv 0.78, wo 0.59, attn 0.05 s) vs b13565 llama
  **4.06-4.20 s** = **1.20x**; DFlash p2 n16 gen 2.41 s, wall 11.5 vs base
  12.4 s; prompt-lookup k8 gen 2.43 s. Robustness: arbitrary batch >16 no
  longer hits the old `refs[16]` OOB; `MusePool` wraps jobs in `catch_unwind`,
  records panic messages and re-raises on the caller after the barrier (no
  deadlock; fast test), and snapshot/restore is covered by an ignored smoke
  test (chunked post-hoc logits ≤2e-5; single-token snapshot bytes exact).
  Cost/limits: tiled vs many per-matrix rounding ~5e-6 amplifies through 52
  layers to ≤0.53 logits (deterministic); greedy text parity vs b13565 on 5
  prompts matches 4/5 (short known anomaly) and on `primes` tiled matches
  llama while many differs; 64x64 image prompt token 4 is a near-tie flip
  (2991 many vs 51212 tiled; base==DFlash); `INF_MUSE_TILED=0` restores old
  numerics. Remaining prompt costs: quantize/norm/KV (~0.6 s+), GEMM fusion
  (wq+wgate, ffn gate+up), Q4_K tiled K/V, quiet-window measurement; still
  open: Vulkan Muse, further DFlash polish, more serve/chat robustness tests.
- **ADR-16 — Prompt parity: parallel Q8_K rows + hadd-tree tiled epilogue;
  serve snapshot reuse verified (round 79).** The round-78 profile left ffn
  3.45 s, qkv 0.78 s, wo 0.59 s against ~2.8 s of microbench GEMM. Two
  changes closed the gap: (1) `quantize_q8k_into` + `quantize_q8k_rows`
  parallelize per-token Q8_K quantization across the chunk (`par_ranges`,
  disjoint raw row pointers; m=1 scalar) and are used for
  xq_norm/xq_attn/xq_ffn/xq_act; (2) the tiled epilogue for full 8-token
  groups replaces 8 per-token `hsum_i32` + scalar `set_epi32` packing with a
  hadd tree (`hadd(acc[2i],acc[2i+1])` -> `hadd(h1,h2)/(h3,h4)` ->
  `permute2x128` lo/hi -> add -> sub corr -> cvt/mul/FMA). Microbench m=55
  t=16: 19968×6656 16.29 ms / 897.7 GFLOPS (+12%), 6656×19968 15.89 ms /
  920.1 GFLOPS (+7.4%); fast test `quantize_q8k_rows_matches_single` checks
  bit-equal d/qs/bsums. p2 55-token prompt profile becomes `total 4.03-4.12 s:
  emb 1.7, qkv 0.66, attn 0.04, wo 0.33-0.35, ffn 2.88-3.03, other 0.05`;
  same-window b13565 `llama-server` (16 threads) p2 prompt is 4.06-4.07 s ->
  **~1.00x** (round 78 1.20x; round 77 loaded 1.65-2.2x; round 70 2.5-2.7x).
  p2 base 16-gen wall 11.7 s (prompt 4.15, gen 6.39, ids exact); DFlash k14
  wall 10.8 s (prompt 4.33, gen 2.49, 14/14); prompt-lookup k8 gen 2.40 s
  (15/15); short 1.27 s. Serve snapshot/prefix-reuse regression
  (`r79_serve_regression.py`): `/v1/completions` same prompt first 4.13 s ->
  repeat 2.95 s (`cached_tokens: 6`); `/v1/chat/completions` "Hello" 153-tok
  first 13.47 s -> repeat 3.09 s (`cached_tokens: 153`) -> follow-up 178/153
  cached 5.07 s; identical outputs. This validates post-hoc snapshot capture
  (ADR-15) in the real server for completion and multi-turn chat. Tests:
  engine 40 + 4 ignored, gguf 7, model 1, serve 6, tokenizer 2; `flow` 13
  fast / gaps none. Residual optional: fusing wq+wgate and ffn gate+up tiled
  calls, SiLU in the up epilogue, Q4_K tiled K/V, quiet-window remeasure of
  older llama references, DFlash compressed draft weights/adaptive k/f32
  raw head/serve spec/prefix reuse, long-context and image snapshot tests,
  pool panic as Session `Err`, Vulkan Muse. The stated Muse objective
  (tiled prompt GEMM at llama parity, prompt-lookup + DFlash2 speculation,
  vision mmproj, snapshot/robustness tests, greedy-parity evidence, green
  workspace, recorded rounds 70-79) is met with these residuals optional.
- **ADR-17 — Quiet-window parity confirmation, Q4_K×Q8_K opt-in probe, serve
  spec/image + long-ring hardening (round 80).** Morning re-measure after
  7.5 h idle: the first p2 prompt run is **cold 24.6 s** (10.7 GiB weights
  evicted from page cache; ffn 18.3 s, qkv 2.9 s), warm runs 4.18-4.24 s;
  6-run warm median **4108.9 ms** vs same-window b13565 llama 4-run median
  **4087.0 ms** = **1.005x**, confirming round-79 parity in a quiet window.
  `INF_MUSE_PROF2` adds fine timers: qproj 555-667 ms (wq+wgate tiled + Q4_K
  K/V), wgemm 309-350, fgu 2003-2431, fdown 923-1187, silu 23-31,
  fquant/fqact 10-38, norms 4-6; sustained GEMM calls run ~19-20 ms vs
  16.3 ms burst microbench (all-core boost/thermal). A Q4_K×Q8_K AVX2 kernel
  (`q4k_dot_q8k_avx2`: nibble maddubs+madd, min term via Q8_K bsums;
  `q4k_dot_q8k_scalar`; `q4k_dot_q8k`; `gemm_q4k_q8k_batch`; test
  `q4k_q8k_dot_avx2_matches_scalar` <=2e-5 vs scalar) was implemented and is
  **opt-in** (`INF_MUSE_Q4K_Q8K=1`): it saves ~50-80 ms qproj but flips
  `primes` token 9 to old-many ids `[...,1102,954,1660]` instead of llama/
  f32-parity `[...,589,3321,7186]`, so the default remains f32-activation
  `gemm_q4k_batch`. Serve `--spec` needs no new plumbing (model flags parsed
  by `try_model_flag`); help now documents it: DFlash2 p2 16-gen first 6.43 s
  / repeat 6.08 s (reuse disabled while drafting), short 5.39 s; prompt-lookup
  p2 first 6.73 s / repeat **2.40 s** (`cached_tokens: 55`). Serve image
  multi-turn (64x64): first 26.72 s -> repeat **3.08 s** (cached 170) ->
  follow-up **5.16 s** (197/170), outputs identical to round 76; plain text
  with mmproj 2.56 s (155/128 cached). Ignored `dflash_long_ring_smoke`
  exercises >2048 SWA ring wrap at base=2049 (synthetic zero taps; draft load
  2.28 s, encode 2049 positions 6.36 s, draft block 0.86 s, deterministic
  `[2599,19925,3224,195043]`) — bounds/determinism only, not a semantic
  long-context oracle. Tests: engine 41 + 5 ignored, gguf 7, model 1, serve 6,
  tokenizer 2; `flow` 13 fast, gaps none. Residual optional: fusion polish,
  DFlash reuse/adaptive k/compressed weights, pool error as Session `Err`,
  semantic long-context text run, Vulkan Muse.
- **ADR-18 — Block-major Q8_K activation layout puts Muse prompt ahead of
  llama; grouped MoE fixed for qwen35moe; Qwen4 still unwired (round 81).**
  Muse's tiled GEMM had token-major pre-biased activations `q1b[t][kdim]`;
  for each 256-value K-block the 55 token slices sat 6656 bytes apart, so a
  row tile streamed 55 strided 256-byte slices per block. Re-laying the
  matrix as block-major `q1b[b][t][256]` (contiguous 14 KiB per block) and
  transposing the matching `sd[b*nt+t]` build preserves per-token arithmetic
  order exactly (bit-identical, `iq3xxs_tiled_matches_scalar` passes) while
  removing TLB/L1 thrash: p2 55-token prompt fell 4.11 -> **3.42 s**
  (3.38-3.43 across 4 runs) vs same-window b13565 llama **4.09 s** =
  **1.19× faster** (short 1.18 vs 1.69 = 1.44×); DFlash gen 2.03 s and
  prompt-lookup gen 2.35 s; base greedy decode stays ~430 ms/step vs llama
  ~300-340. `INF_MUSE_TILE_R` (default 16) remains for tuning. qwen35moe's
  opt-in grouped routed MoE (round 69) produced wrong tokens from token 0:
  `moe_group_down_iq.comp` `ty=2` decoded **IQ3_XXS with the IQ3_S layout**
  (qh/sc/signs at 66/106/74, table +288). Corrected to IQ3_XXS (d + qs64 +
  4-byte aux/subblock: 28-bit sign index + 4-bit scale; grid tab+32, signs
  table tab). Grouped prefill is now exact (short/p2/MTP k4) and default on
  (`INF_Q35MOE_GROUP=0` disables): p2 prompt **1.92-1.97 s** vs llama
  b13413 **2.07 s** = **1.05× faster**, gen 0.66 vs 2.63 s = 4.0×, total
  1.79×; profile ffn chunks 389/175/153/60 vs 547/253/253/90. Qwen3-30B-A3B
  remains 5.6× prompt / 5.2× decode faster than llama. **Qwen4-35B-A3B
  still has no forward engine**: only CPU math refs + `#[cfg(test)]` GPU
  primitives exist; llama b13413 supports qwen4exp but the local run is
  0.45 tok/s CPU-bound, and no golden ids/logits are saved. Scout findings,
  gaps and a 4-7 round bring-up plan are in `docs/QWEN4_BRINGUP_PLAN.md`
  (skip MTP initially; host PLE/QSA/router; Vulkan GEMVs/GDN; reuse
  qwen35moe arena/cache; PLE 21.76 GB stays host-mmap). r/LocalLLaMA
  (read via Wayback snapshots; direct 403) adds Qwen4 GSQ-RCO quant facts
  (IQ3_XXS 99.6%, 14.03 GB GPU + 21.76 GB n-gram RAM) and llama.cpp #33626
  / MTP 1.1-1.3× context; see `tools/ref/r81_reddit_scout.md`. The repo is
  published at `https://github.com/number782/inferdna2` (SHA-256 object
  format required by the remote; 588 files / 4.2 MB; generic author
  identity; no personal identifiers found in the staged tree).
- **ADR-19 — Qwen4 bring-up foundations: config, head mixer, extra-IQ
  dispatch, oracle (round 82).** Qwen4 is still unwired, but four blockers
  are removed. (1) `Qwen4Config` now carries `rope_dim` (64),
  `rope_sections` ([11,11,10,0]) and `kpool` (4, first
  `attention.compress_ratios` > 1); fixture/assertions updated. (2)
  `mhc_head_mix` CPU reference matches tandem's head `build_hc_mix`:
  `output_hc_norm` 8192 gamma, `output_hc_down` [256,8192],
  `output_hc_up` [8192,256], no inject rows, 1/hc lo scale, SiLU, sigmoid
  gate, mean over 4 streams; test equals `mhc_mix` with zero inject rows.
  (3) Extra-IQ dispatch helpers: `iq_extra_ty_code` (IQ2_XXS 0, IQ2_XS 1,
  IQ1_M 2), `extra_iq_table_bytes` (5,666 u32 = 22,664 B, packed
  KSIGNS/KMASK/IQ2XXS/IQ2XS/IQ1S), `dispatch_gemv_extra` (W/X/O/T set).
  (4) Reference oracle in `docs/QWEN4_ORACLE.md`: b13413 llama-server
  `-c 512 -t 8 -ngl 99 --no-warmup` loads in 49.3 s, prompt
  "The capital of France is" 6277 ms/5 tokens (1255 ms/tok), 8-gen 984 ms
  (140.6 ms/tok), output ` Paris. The capital of France is not`, ids
  `[11751,13,561,6511,314,9338,369,524]`, first-token logprob -1.1066,
  blk.40 ignored. Tests engine 43 + 5 ignored, model 1. Next:
  `Qwen4Engine` weight loading + first token.


- **ADR-20 — Qwen4 first working forward: `Qwen4Cpu` reference + CLI run
  (round 83).** `qwen4_cpu.rs` wires the validated CPU refs into a complete
  token-by-token qwen4exp graph: dense tensors dequantized to f32 once
  (4,948 MiB, 2.4 s), routed experts dequantized per selected expert from the
  mmap (all 13 formats via `dequantize_row`), state per layer (`GdnState`,
  QSA K/V history + `QsaKeyPool`, PLE conv history, token history for n-gram
  rows). Layer order follows tandem: embed -> hc identical residual copies ->
  layer 0..39: PLE at layer 1 -> mHC attn read -> GDN or QSA -> mHC combine ->
  mHC ffn read -> routed top-8 MoE + shared expert -> combine; head mixer ->
  Q6_K `output.weight`. `qsa_attention_step_hist` returns post-norm/RoPE K
  and raw V for the history (old wrapper unchanged). CLI `cmd_run` branches
  on `qwen4exp` before `Session::open` and generates greedily (temp>0
  rejected; `--dump-logits`, stop ids, prompt ids supported). Oracle result:
  steps 1-7 exact `[11751,13,561,6511,314,9338,369]`, step 8 near-tie
  (`11751` -0.980 / `524` -1.109 vs llama `524` -0.749 / `11751` -1.549);
  timing 28.0 s/5-token prompt + 4.87 s/step (CPU f32 scalar), vs llama
  b13413 `-t 16` 391 ms/tok prompt / 141 ms/tok decode (f32-KV run gives
  identical oracle ids). So Qwen4 now runs but is not yet fast; the Vulkan
  `Qwen4Engine` (GPU GEMV/GDN/mHC/PLE, host QSA/router, grouped MoE) and
  Runner/Session wiring are next. Ignored oracle test passes; tests engine
  43 + 6 ignored, model 1, workspace green.

- **ADR-21 — Qwen4 CPU parallelization: bit-identical speedup, then CPU wall
  (round 84).** `matvec_rows`/`matvec_rows_par` split large matrices
  (>=2M MAC) into row chunks on scoped threads (`INF_QWEN4_THREADS`, default
  available CPUs <=16); `mhc_mix_par`/`mhc_head_mix_par` do the same for the
  mHC/head projections; routed MoE experts run on 8 scoped threads. Because
  rows and experts are independent and accumulation order is preserved,
  logits/ids are bit-identical. CLI oracle run: 70.3 -> 43.5 s; prompt
  28.0 -> 16.45 s; gen 4.87 -> 2.97 s/step. Stage profile (16 threads): attn
  0.68 s, ffn+head 0.30 s, MoE **2.41 s** (unchanged from 1 thread: only 8
  expert workers, scalar `dequantize_row` + sequential matvecs, dequant/
  memory bound), PLE 0.01 s. Versus llama b13413 `-t 16` (391 ms/tok prompt,
  141 ms/tok decode) the CPU path is still ~8.4x/21x slower — CPU tuning has
  hit its wall (dense f32 ~9 GiB read + ~1 GiB expert dequant per token), so
  the Vulkan `Qwen4Engine` (resident quantized dense weights, host-imported
  expert arena/cache, GPU GEMV/GDN/mHC/MoE, host QSA for short context) is
  the required next step for the "faster than llama" objective.

- **ADR-22 — Qwen4 GPU offload (round 85): routed/shared MoE + Q6_K head on
  Vulkan, host keeps mHC/GDN/QSA/PLE.** `qwen4_gpu.rs` (`Qwen4Gpu`) is
  opt-in (`INF_QWEN4_GPU=1`; `Qwen4Cpu::open_gpu` forces it) and owns a
  Vulkan/FwdKernels context, mapped X/O buffers, resident Q6_K head
  (397.9 MiB) + 40 shared experts (Q8_0, 127.5 MiB), all 120 expert tensors
  in a VirtualAlloc'd imported host arena (11.28 GiB, ready 5.8 s), a 10.3
  MiB VRAM scratch for the 8 selected experts/layer, and descriptor sets for
  `gemv_iq`, `gemv_q4k`/`_r4`, `gemv_q5k`, `gemv_q6k`, `gemv_q8k0`,
  `gemv_bf16`, `gemv_iq_extra`. Per token the selected experts are DMA'd
  from the arena to scratch slots 0..7 (slot index k, not expert id — this
  was the initial OOB bug), gate/up GEMV (dispatch_gemv / extra for
  IQ2_XXS/IQ2_XS/IQ1_M), host SiLU, down GEMV, accumulate; shared expert
  3 GEMVs + host gate; head one GEMV. CPU `Qwen4Cpu` keeps its MoE host
  logic as the no-GPU fallback. Oracle ids unchanged
  (`[11751,13,561,6511,314,9338,369,11751]`, 8th top-2 near-tie), logits
  within 5e-6; prompt 5.66 s, 8 gen 7.48 s (0.93 s/step) vs CPU parallel
  16.45/2.97 s; stage profile attn 0.72 s, ffn+head 0.15 s, MoE 0.15 s. So
  host attn (mHC/GDN/QSA CPU math) now dominates; next move dense
  projections to GPU, then batch/fuse GEMVs and expert MoE to reach llama
  141 ms/tok. Tests engine 43 + 7 ignored (GPU oracle 24.1 s).

- **ADR-23 — Qwen4 reaches faster-than-llama: dense GPU, batched GEMVs, VRAM
  expert cache (round 86).** `qwen4exp.rs` splits the host math from
  projections (`gdn_pre`, `qsa_attention_pre`), shared by CPU refs and GPU.
  `Qwen4Gpu` adds a 1,173 MiB resident dense buffer (mHC down/up x4/layer,
  GDN qkv/beta/out, QSA idx_q/idx_k/wq/wk/wv/wo, head down/up), batch slots
  (9 X slots x 8192 f32, 20 O slots x 12288 f32), lazily cached descriptor
  sets per (W buffer, kernel, x_slot, o_slot), and `run_jobs`/`dense_batch`
  (many independent GEMVs per submit). MoE runs 18 gate/up GEMVs in one
  submit, host SiLU, 9 down GEMVs in one; a 32-slot/layer VRAM expert cache
  (1,444 MiB, LRU) avoids re-copying repeated experts from the imported host
  arena (prompt reuse ~44% at 16 slots). GPU offload is default
  (`INF_QWEN4_GPU=0` CPU fallback; `open_cpu`/`open_gpu`). Result on the
  oracle prompt: prompt 169-179 ms/tok vs llama b13413 `-t 16` 391.3 ms/tok
  (2.2-2.3x faster), decode 123-125 ms/step vs 141.35 ms/tok (1.13-1.15x
  faster), prompt+gen 1.83-1.89 s vs 2.95 s (1.56-1.61x faster), ready
  ~10.3 s vs ~14 s warm / ~49 s cold; ids unchanged (7/8 exact, 8th top-2
  near-tie), logits within 1e-5. Remaining: Runner/Session/serve/chat/bench
  wiring; optional QSA GPU/MTP. Tests engine 43 + 7 ignored (GPU oracle
  14.2 s, CPU oracle 46.5 s).

- **ADR-24 — Qwen4 in Runner/Session/CLI (`run`, `bench`, `serve`, `chat`)
  (round 87).** `Qwen4Cpu` exposes the stateful forward as a Runner backend:
  `prefill(ids)`, `decode_token(t)`, `logits()`, `pos()`, `set_pos(pos)`
  (only 0/reset is meaningful), `max_ctx`/`set_max_ctx`. `Runner::Qwen4`
  forwards the shared Runner methods; speculation/snapshot/profile/image are
  unsupported and return errors/no-ops. `Session::open` first reads shard-1
  GGUF metadata: if `arch == "qwen4exp"`, `open_qwen4` builds the session
  directly (before the shared `Vulkan` context): ctx default 16384 clamped
  to native, spec only Off/Auto (others rejected), `Qwen4Cpu::open(model)`
  opens the 2-shard `GgufSet` + default GPU offload, `max_ctx` set. Because
  GDN/QSA state is recurrent and has no snapshot/rollback yet,
  `Session::generate` forces `reuse = 0` for `Runner::Qwen4`; each request
  replays the full prompt and chat/multi-turn works without prefix reuse.
  CLI `run` no longer has a qwen4 special case: it goes through `Session`
  (sampling, stops, `--prompt-ids`, `--dump-logits`); `bench`, `serve` and
  `chat` use Session as for other models. Tokenizer strips Qwen4's
  `{%- generation -%}`/`{%- endgeneration -%}` tags and falls back to the
  built-in ChatML formatter for qwen4 Jinja (unsupported map `.get` calls);
  raw prompts and `/v1/completions` bypass the template. Same-window
  evidence vs llama b13413 `-t 16`: prompt 458.4 -> 143-172 ms/tok (2.65-3.2x
  faster), decode 160.6 -> 121-125 ms/step (1.30-1.33x), prompt+gen 3.42 ->
  1.64-1.85 s (1.85-2.08x); oracle ids unchanged (7/8 exact, 8th top-2
  near-tie). Workspace green: engine 43 + 7 ignored, gguf 7, model 1,
  serve 6, tokenizer 2; CPU oracle 46.6 s, GPU oracle 14.1 s.

- **ADR-25 — Qwen4 GDN/mHC GPU pipelines, PLE parallel, 64-slot cache, and
  the baseline correction (round 88).** `qwen4_gpu.rs` now runs the mHC read
  as one submit (`mhc_norm` -> down GEMV -> `mhc_lo` -> up GEMV ->
  `mhc_mixed`) and the whole GDN layer as one submit (f32 aux conv/dt/a/norm,
  dense-buffer qkv/beta-alpha/ssm_out GEMVs, `q35_conv`, `q35_delta`,
  `q4_gnorm`, ssm_out) with conv/delta state resident in VRAM and zeroed at
  open/reset; `ple_layer` key/value run row-parallel on host; expert cache
  is 64 slots/layer (2,887 MiB; 96 slots fails the 4.23 GiB allocation).
  Result: prompt 97-99 ms/tok, decode 98.8-100.1 ms/step, total 1.28-1.30 s;
  ids 8/8 match llama's CPU backend (`-ngl 0`) including the step-8 token
  `11751`; llama Vulkan (`-ngl 99`) picks `524` at that near-tie. A
  systematic baseline check found llama **CPU-only** is the fastest valid
  llama configuration here (prompt 66-70 ms/tok, decode 104-109 ms/step, wall
  1.13 s), and `--spec-type draft-mtp` in b13413 emits wrong tokens on this
  model; rounds 86/87's "faster than llama" compared against `-ngl 99` and
  is corrected. Against best llama, decode is 1.04-1.07x faster, prompt 1.4x
  slower, prompt+gen ~1.13x slower — overall target still open, remaining
  ideas PLE-on-GPU, merged MoE copy+gate/up submit, pre-warm, 80-slot cache,
  QSA/grouped MoE.

- **ADR-26 — Qwen4 GPU router + GPU PLE + load pre-warm (round 89).** The
  MoE router (F32 `ffn_gate_inp`, 256x2048/layer) is packed in one f32 GPU
  buffer and dispatched as `gemv_f32` at the end of the ffn `mhc_mix_pipe`
  submit (reads `mhc_mix`, writes `router_out`), removing ~15-20 ms/token of
  host matvec. The PLE layer runs fully on GPU in one submit (f32 key/value
  GEMVs, `mhc_norm` key/query, `ple_gate`, `ple_norm_gated`, `ple_conv_add`);
  `ple_conv_add` reads the conv weights as **BF16 pairs**, so the f32
  weights are re-encoded with `f32_to_bf16` (the f32-bytes bug shifted
  logits by ~0.59 while keeping ids; maxdiff 0.278 -> 1e-6 after fix).
  Conv history stays on device and is zeroed with the GDN state on reset.
  `Qwen4Cpu::open_impl` pre-warms with `prefill(&[0])` + `reset()` when the
  GPU path is active (descriptor sets/shaders/clocks; mirrors llama-server
  warmup). Same-window llama CPU-only (`-ngl 0`, best valid baseline):
  prompt 66.3-68.5 ms/tok, decode 102.9-108.3 ms/step, wall 1.10-1.13 s.
  Qwen4 cold single query: prompt 94.6-95.1 ms/tok (1.38-1.43x slower,
  expert-cache misses), decode 66.2-66.6 ms/step (1.55-1.64x faster), total
  1.00-1.01 s (1.09-1.13x faster); warm: 62.5-62.6 ms/tok, 55.4-55.5
  ms/step, 0.755-0.757 s (1.06-1.10x / 1.86-1.95x / 1.46-1.50x faster);
  vs `-ngl 99` 4.8-7.4x/2.4-2.9x faster. Ids 8/8 match llama CPU-only.
  Objective met; only the cold first prompt remains slower.

- **ADR-27 — Qwen4 single-submit MoE + fused attention + lazy host dequant;
  GPU-vs-GPU baseline (round 90).** MoE now runs as one command buffer: merged
  expert-cache DMA copies, 18 gate/up GEMVs, 9 fixed `silu_mul` sets
  (O slot 2k/2k+1 → X slot k), 9 down GEMVs, then host weighted sum + shared
  gate on the 9 down outputs (72 KiB). The attention mHC read is fused into the
  GDN layer or QSA input projections in one submit: `mhc_stage` writes
  `mhc_mix_dev` (device-local); GDN qkv/beta GEMVs read it through dedicated
  sets into `gdn_qkvz`/`gdn_ba` (the first attempt wrote into O slots and
  produced wrong logits — conv/delta expect the dedicated buffers), QSA's five
  projections read it via `dev_set` into O slots 0..4. `Qwen4Cpu::open_impl`
  opens the GPU before host dequant and, on the GPU path, dequantizes only HC/QSA
  norms and `shexp_gate_inp` (host dense 4,948 → 0 MiB; load ~10.8 → ~9.1 s).
  Baseline: llama b13413 GPU configs (`-ngl 99 -t 16` and user-style
  `-ngl 42 -lm auto -ot "blk.11..40 exps=CPU"`) are equivalent (cold wall
  3.19-3.25 s, prompt 433-444 ms/tok, decode 140.3 ms/step; warm wall 1.27 s,
  prompt 64.4-65.8 ms/tok, decode 140.1-140.3 ms/step); Qwen4 is faster on every
  metric (cold prompt 4.2-5.3×, warm prompt 1.18-1.22×, decode 2.4-2.9×, cold
  total 3.3-3.7×, warm total 1.8-1.9×). vs best llama CPU-only: cold prompt
  1.22-1.49× slower; cold decode 1.78-1.89× / total 1.13-1.28×; warm 1.21-1.27×
  / 2.14-2.26× / 1.6-1.7× faster. Qwen3.8-Flash-Next feasibility in
  `docs/QWEN3.8_FLASH_NEXT.md`.

- **ADR-28 — Qwen4 device-resident residual, GPU combine/norm cache, fused QSA
  wo + head (round 91).** `mhc_res` is device-local (`res_host` staging for the
  per-token initial write and final read); PLE's gated-norm and conv-add bind
  it directly, so PLE no longer copies residual through host. All HC norms and
  `output_hc_norm` are packed in one `hc_norm_gpu` buffer at open; per-(layer,
  attn/ffn) `mhc_norm` sets avoid per-read gamma uploads. `mhc_combine` runs on
  GPU and is fused as the first step of the next attention/FFN submit
  (`comb_blk` 8 KiB, `mhc_inj` 4 f32), standalone only at the PLE boundary.
  QSA `wo` runs inside the combine+FFN submit (`wo_in` = n_head*hd = 4096 f32,
  device `wo_out`), and `finish_head(last_block)` does combine -> head mHC
  (cached norm, head down -> `mhc_lo` -> up -> `mhc_mixed`) -> lm_head in one
  submit. Leaving `mhc_res` host-visible cost ~10-20% (GPU PCIe accesses) and
  was rejected. Result: cold decode 55.3-55.6 ms/step, cold prompt 421-498 ms;
  warm prompt 259.9-260.3 ms (52.0-52.1 ms/tok), warm decode 46.1-46.2 ms/step
  (21.7 t/s), warm total ~0.629 s; serve 0.917 s cold / 0.648 s warm. Profile
  (`INF_QWEN4_PROF=1`, traced 52.1 ms): attn 26.7, moe 12.8, ffn 9.0, head 2.25,
  ple 1.1 ms. vs llama GPU: 4.3-5.4x cold prompt / 1.24-1.27x warm prompt /
  2.5-3.0x decode; vs best llama CPU-only: cold prompt 1.22-1.50x slower, cold
  decode 1.85-1.96x, warm 1.27-1.32x / 2.23-2.35x / 1.75-1.80x faster.

- **ADR-29 — Qwen4 all-device blocks/MoE + fused GDN attn/FFN (round 92).**
  Attention blocks and MoE output are device buffers (`gdn_blk_dev`, `wo_out`,
  `moe_out_dev`); `mhc_combine` binds them directly (`_gdn/_wo/_moe` sets), so
  no block D2H or upload. FFN mixed stays in `mhc_mix_dev`; router and MoE
  gate/up GEMVs read it. MoE is all-device: expert `gate|up` are the same type
  and contiguous (`gate_b == ag`, verified all 40 layers), so one `[2*ff]` GEMV
  per expert; `silu_mul_multi.comp` does all nine SiLU*mul in one dispatch;
  `moe_reduce_mix.comp` computes the weighted sum + shared-expert sigmoid gate
  (`shexp_gate_gpu`) into `moe_out_dev`. `gdn_mix_pipe(..., ffn_mats)` fuses GDN
  attn -> combine -> FFN mHC -> router in one submit; PLE fuses its leading
  combine; `finish_head()` combines from `moe_out_dev`. Result: warm prompt
  234.6-235.8 ms (46.9-47.2 ms/tok, 21.2-21.3 t/s), decode 41.7-42.0 ms/step
  (23.8-24.0 t/s), total ~0.577 s; cold prompt 384-464 ms, decode 51.0-51.5
  ms/step (one 61.9 outlier); serve 0.849/0.576 s. Profile (traced 47.1 ms):
  gdn_ffn 25.8, qsa 3.7, ffn_mix 2.1, moe 12.0, head 2.2, ple 1.0. MoE is now
  compute/dequant-bound (~12 ms for ~320 MB IQ weights); the next big lever is
  kernel efficiency (subgroup/int8 dot, grouped IQ MoE), not launch overhead
  (build ~0.0 ms, wait ~0.3 ms/layer). vs llama GPU: 4.7-5.8x cold prompt /
  1.37-1.40x warm prompt / 3.34-3.36x decode; vs best CPU-only: cold prompt
  1.12-1.40x slower, cold decode 2.0-2.1x / total 1.25-1.43x, warm 1.40-1.46x /
  2.45-2.60x / 1.90-1.97x faster.

- **ADR-30 — GEMV small-in_dim lane utilization (round 93).** Two generic GEMV
  kernels left most lanes idle on Qwen4's small-in_dim projections: Q8_0
  (one wave per row, lane = 32-value block) used only 8/32 lanes for the mHC
  up projection (in_dim=256), and the IQ / extra-IQ kernels (lane = 8-value
  group within a 256-block) used only 16/32 lanes for MoE down (in_dim=512).
  New small paths: Q8_0 `nblocks<=8` -> 4 rows/wave x 8 lanes (one block per
  lane, shared-memory reduction), grid `out_dim.div_ceil(4)`; IQ `nblocks<=2`
  -> 2 rows/wave x 16 lanes (half-wave shared reduction), grid
  `out_dim.div_ceil(2)`; per-block bodies factored into helpers. Gain ~1 ms
  (warm 41.7 -> 40.8 ms, prompt 235 -> 228 ms): these kernels are also
  conversion/compute-bound, and BF16 head GEMV (~200 GB/s) vs quant GEMV
  (~30-40 GB/s) shows dequant is the remaining limit. An f16 mHC experiment
  (f16 copies of 80 mHC down/up matrices + `gemv_f16`, +680 MB VRAM) regressed
  to 246 ms prompt / 43.5 ms decode and drifted logits; reverted. Result:
  warm prompt 227.9-229.8 ms (45.6-46.0 ms/tok), decode 40.6-41.0 ms/step
  (24.4-24.6 t/s), total ~0.558-0.566 s; cold prompt 380-457 ms, decode
  50.5-55.0 ms/step; serve 0.847/0.561 s. vs llama GPU: 4.7-5.8x cold prompt,
  1.40-1.43x warm prompt, 3.42-3.45x decode; vs best CPU-only: cold prompt
  1.11-1.38x slower, cold decode 1.87-2.14x / total 1.27-1.41x, warm
  1.44-1.50x / 2.51-2.67x / 1.95-2.03x faster.

- **ADR-31 — MTP (`blk.40`) / GPU prompt batching: assessed, deferred (round
  94).** `blk.40` contains a full MTP QSA+MoE layer and `nextn` head (29
  tensors: Q4_K attn/MoE/mHC, BF16 indexer, `eh_proj` 4096×2048, `enorm`,
  `hnorm` over hc*hidden, `hc_head_norm/down/up`). Draft step ≈3.2–3.7 ms
  (MTP layer 1.1–1.4 + lm_head ~2.0). Sequential target verification costs the
  same 40.8 ms/token, so MTP cannot speed decode without a batched
  verification forward (k=3–4 tokens) across the stateful GDN/QSA/mHC/MoE
  stack, plus state snapshot/rollback for rejected drafts, batched GEMV→GEMM
  for every target quant type, and a 41st-layer engine — estimated 3–5 focused
  rounds for ~1.2–1.35× greedy decode (tandem acceptance 2.78–2.81; llama.cpp
  #33626 1.1–1.3×; llama's own MTP is wrong on this IQ3_XXS model). Prompt
  batching needs the same batched forward (5-token demo gain small). Deferred
  with a concrete continuation plan in `docs/QWEN4_MTP_PREFILL_ASSESSMENT.md`.
  Rejected probes: BF16 PLE key/value (no gain, reverted); Q4_K r4 variants
  (`INF_GEMV_R4=0` 41.2 vs 41.1 ms -> r4 not a limiter). Phase-2 result stays:
  warm decode 40.6–41.0 ms/step, warm prompt 228–231 ms, faster than llama GPU
  on every metric.

- **ADR-32 — Muse-Glimmer layer offload: Vulkan projections/FFN/head + AVX2
  remaining layers (round 95).** For a dense 30B model (~10.4 GiB) there is no
  expert sparsity: the useful tier is a layer offload. `muse_gpu.rs` keeps the
  first `ngl` decoder layers' projections and FFN in VRAM (one 185.8 MB packed
  buffer per layer) plus an optional 924.6 MB Q5_K head; the host keeps
  attention, qk-norm, RoPE, f32 KV cache and snapshots (so prefix reuse,
  vision and DFlash2/prompt-lookup state are unchanged), and CPU prompt
  prefill / spec verify stay on AVX2. Per offloaded layer decode does three
  submits (q/k/v/gate -> host attention -> wo -> host FFN norm -> gate/up +
  `silu_mul` + down). `--ngl N` selects the split (default 31 with automatic
  fallback to a CPU head and smaller splits; 0 = CPU-only); the Q5_K head is
  also offloaded by default (`INF_MUSE_GPU_HEAD=0` keeps it on CPU and lets 36
  layers fit when VRAM is free). `gemv_iq.comp` caches the IQ3_XXS ksigns/grid
  tables in LDS (~50-59 -> ~107 GB/s), which also benefits Qwen4. Results on
  the RX 6600M: Muse decode 450-460 -> 247-259 ms/step (run, VRAM free);
  bench 278-281 ms/tok vs 490-547 CPU; under ~2.3 GiB desktop VRAM the auto
  split falls back to 27 layers + CPU head (326-334 ms/tok); ids exact (short,
  24-gen, p2 DFlash); llama b13171 Vulkan `-ngl 31` remains 200-216 ms/step.
  Deferred: GPU prompt pass, GPU attention/KV, GPU spec verify, faster IQ3_XXS
  layout. Details: `docs/MUSE_LAYER_OFFLOAD.md`, M6 §2.99.

- **ADR-33 — Muse hybrid tuning: 2-row IQ3_XXS, greedy VRAM fit, AVX2
  attention, Q8_K-aligned GPU activations (round 96).** Follow-up to ADR-32.
  - `gemv_iq.comp` runs two IQ3_XXS output rows per wave for `in_dim > 512`
    with one 32-value x load (`iq3xxs_pair`); 4-row was slower (register
    pressure). With LDS tables this reaches ~101-106 GB/s on Muse FFN matrices
    (was ~50-59 before round 95), and benefits Qwen4 IQ3_XXS paths (oracle
    re-verified).
  - `MuseGpu::open` fits greedily: allocate layers `0..ngl` until a layer
    allocation fails, then add the Q5_K head only if it fits; one pass, no
    repeated uploads. Session default is 31 layers + GPU head when VRAM allows
    (matches CPU greedy ids on the short/p2/24-gen checks); `--ngl 40` chooses
    the max layers that fit (37 + CPU head on an empty 8 GiB card; a bit faster
    in short runs, equal in the bench average, but flips near-ties); `--ngl 0`
    is CPU-only.
  - Host attention is AVX2/FMA (`attention_avx2`, unit test vs scalar <2e-5):
    at context ~220, CPU attention stage 57 -> 37 ms/token, CPU decode 490 ->
    440 ms/step, hybrid 38-layer 300 -> 238 ms/step; long prompt prefill
    ~14.2-16.6 -> ~13.3 s. rmsnorm AVX2 was tried and reverted (flipped the
    24-gen token-20 near-tie, no speed gain).
  - GPU activations are Q8_K-quantized-then-dequantized (`q8k_dequant`), the
    same activation quantization the CPU IQ kernels use; `INF_MUSE_Q8K=0` is
    the raw-f32 A/B. Hybrid is still f32 GEMV + host f32 attention vs CPU
    integer Q8_K dots, so near-ties can flip depending on the split; `--ngl 0`
    is the strict parity reference.
  - Results (RX 6600M, ~7.3 GiB VRAM free): bench CPU 414-424 ms/tok vs default
    234-237 (1.78x) and `--ngl 40` 230-239 (1.80x); under ~4 GiB free greedy
    selected 19 layers + CPU head (362-405 vs 489-519 = 1.32x). Long context
    (~220 tokens): CPU 438-455 vs default 250-270 / 38 layers 234-242 ms/step.
    llama b13171 Vulkan `-ngl 31`: 200-216 ms/step in its quiet window (noisy
    later), so our best 218-246 is within ~5-15%. Still open: GPU attention/KV,
    GPU spec verify/prompt pass, faster CPU IQ decode.

- **ADR-34 — Muse GPU attention + VRAM KV for offloaded layers, with a
  host-attention parity threshold (round 97).** Follow-up to ADR-32/33.
  - `muse_qkprep.comp` (one workgroup per q/kv head, wave32): per-head RMSNorm
    with the layer q/k-norm weights and eps, NORM-RoPE on SWA layers, K/V write
    into the layer VRAM cache (`[cache_len][n_kv][hd]`; SWA ring slot
    `pos % cache_len`, full layers slot `pos`), and host staging copies of the
    post-norm/rope K and raw V.
  - `muse_attn.comp` (one workgroup per query head, wave32): GQA head mapping,
    online softmax (no score buffer, any ctx), causal/SWA range, sigmoid output
    gate. `FwdKernels` gains `muse_qkprep` (10 bindings, push 32) and
    `muse_attn` (5 bindings, push 28).
  - `MuseGpu::qkv_attn_wo` is one submit per offloaded layer: q/k/v/gate GEMVs
    (device outputs) -> qkprep -> attn -> `wo` (device attention -> host proj).
    Host reads proj + kout/vout only; the host KV cache is still written every
    token and stays canonical for snapshots/rollback/CPU layers. `upload_kv`
    stages the host prefix in ring order when the VRAM cache is stale (first
    GPU-attention token, threshold crossing, verify rollback, snapshot restore);
    normal decode does no KV upload.
  - Dual path: host attention below `gpu_attn_min` (default 64; env
    `INF_MUSE_GPU_ATTN_MIN`, `INF_MUSE_GPU_ATTN=0` disables) keeps round-96
    numerics and ids on short checks; GPU attention at/above it. `gpu_kv_pos`
    tracks the VRAM cache; host-mode steps mark it stale so crossing the
    threshold uploads once.
  - Greedy fit: requested `ngl <= 32` reserves the GPU head first (default 31 +
    GPU head survives a tight budget despite VRAM KV); `--ngl 40` fills layers
    first (36 + CPU head at ctx 4096 with VRAM KV; 4 MB/SWA layer, 8 MB/full).
  - Results: long ctx ~970 tokens (p2 x18, ctx 2048) CPU 328.4 ms/step (prompt
    59.2 s) vs hybrid 237.3 ms/step (prompt 58.1 s) = 1.38x, ids match; ~220
    tokens hybrid 234-260 ms/step; short-ctx bench 233-250 ms/tok vs 417-458 CPU
    (~1.8x); DFlash 14/14 (2403 ms, verify CPU); prompt-lookup 14/14 (3183 ms).
    Ring wrap at ctx > 2048 is reviewed but not yet exercised live; GPU
    prompt/spec verify and faster CPU IQ decode remain open.

- **ADR-35 — Muse batched KV sync, parallel host attention/SiLU, fixed per-step
  metric (round 98).** Follow-up to ADR-34.
  - `MuseGpu::upload_kv_all` replaces per-layer `upload_kv` (31 layers x 2
    `upload_bytes` = 62 staging allocations/submits). One HOST_CACHED staging
    buffer holds all layers' active K then V tokens (filled through the
    mapping) and one transfer submit issues batched `cmd_copy_buffer` regions.
    SWA layers stage active ring tokens in token order (`t = start..pos`) and
    copy into destination ring slots: one range when `pos < cache_len`, two
    wrapping ranges otherwise; full layers copy the contiguous prefix. The
    current token's slot is written by `muse_qkprep`. First 1k-token step:
    280 ms vs 256-260 steady (sync ~20-24 ms, was ~130 ms); 220-token sync
    ~12-19 ms (was ~50 ms).
  - `attention_heads(q, kc, vc, out, scores, h0, h1, ...)` is the shared
    per-head-range kernel (AVX2 or scalar); `attention_par` splits the query
    heads over the pool with `scores_par` (`threads * max_ctx` f32) as
    per-worker score scratch. Identical per-head math/order -> bit-identical
    (`attention_par_matches_serial`); serial below ~32 heads x 64 tokens x 128
    dim or `INF_MUSE_ATTN_PAR=0`. At 1k hybrid the `attn` stage drops 31-35 ->
    19-20 ms.
  - `forward_one` CPU-layer SwiGLU `silu(g)*u` is parallel over the pool
    (`INF_MUSE_SILU_PAR=0` disables).
  - Metric: non-spec generation's `decode_ms` covers N-1 forward passes
    (token 1 is sampled from the prefill logits). `decode_steps(tokens, spec)`
    = `max(N-1,1)` (spec: N); run/bench `decode_step avg`, `ms/tok`, `gen t/s`
    and JSON `decode_tps`/`ms_per_token` use it (`decode_steps` added). Old
    numbers undercounted per-step by N/(N-1); round-97 restated: short16
    272-280, 24-gen 265, p2 268, DFlash 2563, long 970 hybrid 316.4 vs CPU
    437.9 (1.38x ratio unchanged), bench 241-258; llama `eval time/runs`
    633.7/200-216 already per-pass.
  - Rejected (removed): GPU `unpackUnorm4x8`/`unpackSnorm4x8` + sign-nibble
    LDS table (0.565 vs 0.476 ms), db hoist (0.497), CPU `vpgatherdd`
    (18-23 vs 22-27 GB/s), CPU 2-row pair (3.77 vs 3.77 ms).
  - GPU read ceiling probe: IQ3_XXS 104-107, Q4_K 109, Q5_K 102-103, Q5_K
    head 111-112 GB/s, unchanged at 1000 iters -> ~105-112 GB/s effective
    device read bandwidth on this 6600M (desktop RX 6600 per `llm.asm`:
    197-218 GB/s, 224 spec). This makes the IQ3_XXS GEMV memory-bound here;
    llm.asm layout ideas (IQ3_XXS SoA repack, 4 rows/wave 256-thread WG,
    factored Q5_K/Q4_K formula, fused gate+up+SwiGLU, split-head attention)
    are deferred until the GPU power/memory state allows. Reports:
    `tools/ref/r99_research_llm_asm.md`, `r99_research_aidevgen.md`,
    `r99_research_prior_art.md`.

- **ADR-36 — SWA ring wrap validation and incremental KV sync for long-context
  speculation (round 99).** Follow-up to ADR-35.
  - Ring-wrap run: p2 x40 (~2160-token prompt, `--ctx 4096`) exercises SWA
    `cache_len` 2048 wrap end to end: `upload_kv_all` stages tokens 114..2160
    (pos 2161, `start = pos+1-cache_len`), copies ranges `[114, 2048)` +
    `[0, 113)` into the ring; `muse_qkprep` writes slot `pos % cache_len = 113`;
    `muse_attn` scans `114..=2161` slots. Hybrid prompt 136.4 s, steps
    332.8/277.7/283.1 ms (first includes full sync ~53 ms), ids
    `[200007,200022,140680,328]`; CPU-only prompt 155.1 s, steps
    464.2/457.5/461.9 ms, same ids -> hybrid 1.62x steady, 1.14x prompt.
    Context 2k+ vs 973 costs +12 ms GPU attention (qkv 60.6 vs 48.5) and
    +15 ms CPU-layer host attention (34.5 vs 19.8).
  - `upload_kv_all(kc, vc, from, pos)`: SWA effective start is
    `max(from, pos+1-cache_len)`; tokens staged in token order; copy runs split
    at ring wraps (<=2); full layers `[from, pos)`; no-op when `from >= pos`.
    `sync_gpu_kv` passes `gpu_kv_pos` when it is a valid position `<= pos`
    (speculative verify: only accepted draft rows are missing), else `0`
    (prefill from scratch, threshold crossing, snapshot restore; `MAX` stale).
  - Ring prompt-lookup (`--spec prompt --spec-k 4 --max-new 12`, ~2160 tokens):
    first decode step 327.9 ms (full 2161-token sync), later decode steps
    271.8-289.5 ms (delta sync); 5 drafted / 1 accepted (20%), greedy ids
    exact; at low acceptance long-ctx prompt-lookup is slower than plain decode
    (376 vs ~280 ms/token) because verify stays CPU.
  - Swap readiness: `Vulkan::new` scores "6600"/AMD discrete (picks RX 6600
    XT), VRAM fit reads `VK_EXT_memory_budget` at open, no 6600M-specific
    constants. Expected automatic uplift on the XT: GPU read ceiling 105-112 ->
    ~200-218 GB/s (`llm.asm` desktop 6600), converting the ~70 ms GPU portion
    of a 239 ms short step to ~35-45 ms; CPU 21 layers (~165 ms) then bind.
    Kernel layout work (IQ3_XXS SoA/4-row/256-WG, Q5_K head 4-row, fused
    gate+up+SwiGLU) stays queued until the measured ceiling moves; a startup
    bandwidth probe can choose layouts if needed. `r99_research_ds4.md` report
    added (no Vulkan/Windows/IQ3_XXS; MTP predictor cache-only prefill,
    chained verify, in-kernel state snapshots, draft-head subset, DSpark
    scheduler, ABBA/CI methodology are the transferable ideas).

- **ADR-37 — Research-derived IQ3_XXS SoA repack + 256-thread WG kernels
  (round 100).** Follow-up to ADR-36 and `r99_research_llm_asm.md`.
  - Round 98's IQ3_XXS kernel read 105-112 GB/s on this 6600M; `m0` shows the
    device-local copy ceiling is 125.77 GB/s, so the gap was kernel load/shift
    pressure. Applied the llm.asm layout:
    - `repack_iq3xxs_soa` at Muse layer load: row -> `[d: 2*nb][qs: 64*nb]
      [gas: 32*nb]` in place (same 98 B per 256-block; even nb 26/78/16 keeps
      qs/gas/aux 4-aligned). Q4_K wk/wv untouched; odd nb errors.
    - `gemv_iq3_soa.comp`: 256-thread WG = 8 wave32 subgroups, 2 rows/wave
      sharing the 8-vec4 x slice (16 rows/WG), LDS tables once/WG, 8 q3 index
      bytes = 2 u32 loads + aux 1 u32 load (was 12 byte-word loads), local
      `p0/p1` per 32-weight group then row add -> bit-identical.
    - Generic `gemv_iq.comp` also 256-thread WG (8 waves; 16 rows/WG pair,
      8 rows/WG single) with tables once/WG; `dispatch_gemv` grids updated.
    - New ignored test `muse_iq3_soa_matches_generic` (0 diff in_dim
      6656/19968/4096/1024); `muse_gemv_bench` `INF_MUSE_GPU_BENCH_SOA=1`.
  - Bench N=200 same window: gate/up 0.467 -> 0.407 ms (109.0 -> 124.9 GB/s),
    down 0.509 -> 0.404 ms (100.0 -> 126.0 GB/s), wq 0.161 -> 0.146 ms
    (64.7 -> 71.6). IQ3_XXS read now at the 125.77 GB/s copy ceiling.
  - End-to-end default: short16 225.7 ms/step (was 238.5-241.4; CPU 410.6 ->
    1.82x; ids exact), 24-gen 222.8, p2 231.2, 220 tokens 224.8/231.4/236.6
    (prompt 12.04 s), lookup 14/14 2957 ms, DFlash 14/14 2050 ms; short ffn
    stage 155-180 (was 170-193). Qwen4 re-verified after generic IQ 256-WG:
    ids/logits exact, 57.1 ms/step (was 60.0). Tests: engine 45 + 10 ignored.
  - Remaining research items: Q5_K head 4-row/factored (8.45 ms @109.5), Q4_K
    256-WG/factored (109.9), split-head `muse_attn`, fused gate+up+SwiGLU, GPU
    batched prefill/verify, CPU spin pool, Qwen4 DLD/FR-Spec/MTP. On the RX 6600
    XT rerun `INF_MUSE_GPU_BENCH_SOA=1`, test 4 rows/wave + fused gate+up.

- **ADR-38 — Q4_K 256-thread WG; Q5_K row-batching negative; Qwen4 GDN
  coalesced state and adaptive expert cache (round 101).**
  - `gemv_q4_k_r4.comp`: 256-thread WG = 8 waves x 4 rows = 32 rows/WG, grid
    `ceil(out_dim/32)`; bit-identical. Bench: Q4_K ffn gate/up 0.678 -> 0.619
    ms/gemv, 110.3 -> 121.1 GB/s (+9.8%); wk 0.127 -> 0.094 ms.
  - Q5_K 2/4-row experiments regressed on the 6600M (4-row/256-WG ffn 1.280 ms,
    head 12.58 ms; 2-row 1.003/9.02 ms vs 1-row 0.883/8.35 ms) - VGPR/spill
    pressure; reverted. 1-row stays; retry with factored terminal/repack or on
    the XT. Bench additions: Q8_0 12288x2048 132.5 GB/s (copy ceiling); Q6_K
    2048x4096 64.7; IQ4_XS 12288x2048 68.9; BF16 2048x2048 30.9.
  - Qwen4 `q35_delta` state transposed to `[layer][hv][i][j]` so thread j's
    i-loop accesses consecutive j across lanes (coalesced); `q35_delta_ck`
    keeps checkpoint `[hv][i/4][j][4]`; `q35_delta_restore` writes transposed;
    per-thread arithmetic order unchanged -> bit-identical. GDN 25.0 -> ~13.0
    ms; Qwen4 decode 57.1 -> 45.6 ms (48-gen 42.5 ms), prompt 225 -> 169 ms;
    ids/logits exact; qwen4exp test compares transposed state.
  - Qwen4 expert cache slots now from `VK_EXT_memory_budget` (free - 512 MiB
    reserve), capped so cache data < 4 GiB (MatRef.off / kernel w_byte_off are
    u32; 109-slot auto choice wrapped offsets -> NaN; 4.8 GiB full staging
    upload also failed): 90 slots on 8 GiB, env `INF_QWEN4_CACHE_SLOTS`,
    table-only upload via `upload_bytes_at`, alloc fallback halves slots.
    90 vs 64 slots over 48 gen: 42.5 vs 42.6 ms -> MoE (~20 ms) is ~570 small
    GEMV launches/token (~35 us each), not expert DMA. Next: batched expert
    GEMV (grid z / per-expert weight offsets, shared x or per-expert x slots).
  - Tests: engine 45 + 10 ignored, gguf 7, model 1, serve 6, tokenizer 2.
    qwen35 ck/restore updated consistently but not live-run (no Qwen35 model
    locally); Qwen4 exercises q35_delta.

- **ADR-39 — Batched expert GEMV for Qwen4 MoE (grid z = expert) and the
  expert-DMA bottleneck (round 102).**
  - `gemv_iq_batch.comp` / `gemv_iq_extra_batch.comp` are direct transforms of
    `gemv_iq` / `gemv_iq_extra`: grid z = expert; `w0..w7` push byte offsets
    into the bound W buffer; `x_base/x_stride` in vec4 units; `o_base/
    o_stride` in float units; per-row math/lane mapping unchanged ->
    bit-identical. Push 68 B / 64 B; 3 / 4 bindings.
  - `dispatch_gemv_iq_batch` / `dispatch_gemv_extra_batch` (per-expert x/y
    rules, z = n_exp); Qwen4 prebuilds 4 batch sets and runs 8 routed gate/up
    in one launch + 8 routed down in one launch (19 -> 7 GEMV launches/layer;
    shared Q8_0 experts unchanged; fallback for >8/non-IQ;
    `INF_QWEN4_NO_MOE_BATCH=1` restores).
  - Qwen4 ids/logits exact; 24-gen ids identical batch vs no-batch; 48-gen
    A/B 42.2/42.0 vs 42.4/42.6 ms (~0.4 ms/token, ~1%) -> launches are only
    ~1-2 us.
  - Slot sweep (16 gen, `INF_QWEN4_CACHE_SLOTS`): 90/24/8/1 =
    44.9/52.4/71.0/93.6 ms -> expert DMA ~6.5 GB/s PCIe; steady ~1.25
    misses/layer = ~50 MB/token = ~7.6 ms/token at 90 slots. MoE non-DMA
    ~14 ms = small-kernel GPU work + per-layer barriers/submit.
  - Next: split cache into two <4 GiB buffers (u32 offset cap: 90 -> ~125
    slots on 8 GiB; usage ~5.7 of 7.21 GiB), fused gate+up+SwiGLU, transfer-
    queue down-copy overlap (`submit_async`/`wait_fence`), GDN fusions, opt-in
    DLD top-6. Tests: engine 45 + 10 ignored, gguf 7, model 1, serve 6,
    tokenizer 2.

- **ADR-40 — GPU submit polling (`PollSync`) and opt-in DLD (round 103).**
  - `PollSync` (engine lib): after queued compute work, append a memory barrier
    (`SHADER_WRITE|TRANSFER_WRITE` -> `SHADER_WRITE|HOST_READ`; compute|transfer
    -> compute) and a 1-thread `WRITE_VALUE` marker kernel writing a monotonic
    seq into 16 B of `DEVICE_COHERENT|HOST_VISIBLE|HOST_COHERENT` memory;
    submit; CPU polls the marker (`submit_poll_wait`, ~26 us vs ~54 us fence
    round-trip) then calls `wait_fence` for API safety. Fence fallback when
    unsupported / `INF_GPU_POLL=0`; one timeout disables polling for the object.
  - Qwen4: all 11 compute submits use it; 48-gen poll 38.6/39.0/38.9/39.6 vs
    fence 42.0/41.6/42.4/43.2 ms (~3.5 ms/token, 8%); prompt 157.5 ms; exact
    ids/logits. Muse wired then reverted: short16 poll/fence 232.4/251.9 vs
    229.3/243.4 ms under load (no gain; Muse's per-submit GPU work hides fence
    wake latency).
  - `INF_QWEN4_DLD=k` (1..7, default off): keep top-k of 8 experts, renormalize
    weights (GPU + CPU paths); reduce push `n_used=ids.len()`; shared slots
    unchanged. DLD6 48-gen 37.2/37.2 vs off 41.2/42.5 ms but greedy diverges at
    token 5 and loops; DLD7 diverges at token 7. Lossy experimental knob only.
  - Diagnostics: `INF_QWEN4_MOE_NODMA=1` (stale cache, timing only) 36.7 vs
    42.6-43.3 ms fence -> expert DMA ~6 ms/token. `muse_gemv_bench`
    `INF_MUSE_GPU_BENCH_BURST=N`: true kernel times Q8_0 12288x2048 0.133 ms/
    201 GB/s, IQ3_XXS ffn 0.385/132, Q4_K ffn 0.495/151; expert gate/up
    0.008-0.013 ms, down 0.008-0.009, Q8_0 shared 0.009-0.010.
  - Tests: engine 45 + 10 ignored, gguf 7, model 1, serve 6, tokenizer 2.

- **ADR-41 — Qwen4 fused GDN delta+gnorm and fused gate+up+SwiGLU (round 104).**
  - `q4_delta_gnorm.comp`: Qwen4-only fusion of `q35_delta` + `q4_gnorm` in one
    128-thread/V-head WG; bindings W,Y,ALPHA,BETA,STATE,OUT=gn,Z=gdn_qkvz@conv_ch;
    36 B push adds norm_f32. Pass-1 decayed-state store kept: recomputing it
    in pass 2 drifted logits 1-2 ulp (bitcast and plain variants), so rejected
    to keep bit-identity. `gdn_delta_gnorm_set`; `gdn_mix_pipe` +
    `gdn_step_pipe`; `INF_QWEN4_GDN_OLD=1` fallback; qwen35/Muse kernels
    unchanged.
  - `gemv_iq_gateup.comp` (from gemv_iq via `tools/ref/gen_gateup.py`): 256-
    thread WG/8 waves; grid x=ceil(ff/8), z=expert; wave computes gate row r
    and up row r from the fused [2*ff, hidden] cache matrix (up at +gate_b)
    sharing x, writes SiLU(gate)*up to X slot e row r; 64 B push (w0..w7,
    gate_b, in_dim, out_dim, ty, tab, o_base, o_stride, n_exp).
  - `gemv_q8_gateup.comp`: shared Q8_0 gate+up+SwiGLU, one wave32/row, x slice
    reused, writes X slot 8; 16 B push (g_off, u_off, in_dim, out_dim).
  - `moe()` fused path for <=8 experts, gemv_iq gate type, shared Q8_0:
    30/40 layers (IQ3_S 18, IQ2_S 9, IQ3_XXS 3); extra-IQ 10 layers keep old
    batch+shared+silu; 5 kernels/2 barriers vs 7/3; `INF_QWEN4_NO_GATEUP_FUSE`
    fallback. Both exact (ids/logits; 24-gen ids).
  - 48-gen A/B (loaded desktop): gate/up 38.3/38.2/38.1 vs 38.3/38.3/38.4;
    GDN 38.7/38.3 vs 38.8/38.8; combined 38.2/38.5/38.2 vs 38.5/38.4/38.3 ms
    (~0.1-0.3 ms/token). Launch/barrier count is no longer the limiter.
  - Negatives: LFU cache misses identical to LRU (reverted; steady misses
    compulsory at 90 slots); decay-write recompute 1-2 ulp (rejected). NODMA:
    expert DMA ~6.0 ms/token; MoE non-DMA is small-kernel row work (~50-70
    GB/s effective); GDN near DRAM floor (12.6 ms). Qwen4-shape burst bench
    added. Tests: engine 45 + 10 ignored, gguf 7, model 1, serve 6, tokenizer 2.

- **ADR-42 — 8-row routed-down batch, fixed shared Q8 fusion, deferred MoE
  submit (round 105).**
  - `gemv_iq_down8.comp` (gen_down8.py): small-in_dim routed IQ down batch; 8
    rows/wave (2 halves x 4 rows), x slice loaded once per ib per half and
    reused via `iq_block_dot_x`; 17 u32 push, grid ceil(out/64) x n_exp,
    16-lane in-order reduction -> bit-identical. 0.0519-0.0547 -> 0.0348-0.0361
    ms/layer; 48-gen ~0.8-1.0 ms/token; `INF_QWEN4_NO_DOWN8=1` fallback.
  - `gemv_q8_gateup.comp`: low-register rewrite (d0/d1 per block, direct x
    loads, local s0/s1, a0 += s0) -> 0.0361 -> 0.0175-0.0184 ms/layer.
  - Deferred MoE: `moe_cmd` (2nd command buffer same pool), `moe_fence`,
    `moe_pending`; `moe()` records into `moe_cmd`; defer default (off under
    trace or `INF_QWEN4_MOE_DEFER=0`) ends and `submit_async`s; next pipe's
    marker/fence wait provides ordering on the compute queue; next `moe()`
    waits/resets fence; non-defer uses `poll.finish(moe_cmd, moe_fence)`.
    `moe_gate_dispatch` takes cmd (fixes shared/extra fallback recording into
    self.cmd). 48-gen defer 35.1/36.5/37.3 vs sync 37.7/37.8/38.7 ms (~1.3-1.6
    ms/token); prompt 144.7 vs 157.5; exact ids/logits, 24-gen exact, poll-off
    exact.
  - mHC fusion (`mhc_down_lo`, `mhc_up_mixed`) tried and reverted: 0.0164 vs
    0.0160 and 0.0164 vs 0.0151 ms/stage (slightly slower; tiny separate
    kernels are nearly free).
  - New ignored microbench `qwen4_moe_kernels_bench` (burst): old routed
    gate/up+silu 0.0884-0.0904 vs fused 0.061-0.064; shared 0.0143-0.0157 vs
    0.0175-0.0184; down 0.0519-0.0547 vs down8 0.0348-0.0361; shared down
    0.0094-0.0111. Tests: engine 45 + 11 ignored, gguf 7, model 1, serve 6,
    tokenizer 2.

- **ADR-43 — GPU-decided MoE (top-8 + LRU cache + device cache fill) and
  deferred GDN/QSA-ffn submits (round 106).**
  - `moe_select.comp`: 256-thread shared-memory top-8 (logit desc, id asc
    ties); lane 0 computes top-8 softmax (+ optional DLD k renorm) and the
    exact host-LRU-equivalent cache update; writes per-layer meta (64 u32):
    gate_off[8], down_off[8], ids[8], miss_mask, n_used, slots[8], ws bits,
    miss_count. The single-thread version cost 12.1 ms/token; parallel
    select ~0.2-0.5 ms.
  - `moe_cache_copy.comp`: uvec4 arena->cache fill for misses (5 bindings,
    20 B push; grid ceil(max matrix bytes/4096) x 24; 7.09/6.98 GB/s = PCIe
    ceiling; arena imported `TRANSFER_SRC|STORAGE_BUFFER`).
  - Dev GEMV variants from `gen_dev_moe.py` (`gemv_iq_gateup_dev`,
    `gemv_iq_down8_dev`, `gemv_iq_extra_batch_dev`; grid z=8; offsets/n_used
    from meta) + `moe_reduce_mix_dev` (n_used/ws from meta). Shared fused/down
    and extra-layer shared path unchanged.
  - `Qwen4Gpu`: `router_dev`/`mhc_router_logits_set`, `moe_meta`,
    `cache_ids_dev`/`cache_tick_dev`, select/copy/dev sets, `moe_clock`, an
    8-slot async ring (`ring_acquire`/`ring_submit`), `record_moe_gpu`,
    `gdn_layer_gpu` (whole GDN layer deferred), `qsa_ffn_moe_gpu` (deferred
    after host QSA attention); `gdn_delta_gnorm`/`dispatch_dev` take a cmd.
  - `qwen4_cpu`: `gpu_moe` default; QSA host attention still syncs (10
    qsa_mix waits); syncs/token ~51 -> ~13. `INF_QWEN4_HOST_MOE=1` or
    `INF_QWEN4_GPU_TRACE=1` restore the r105 host top-k/cache path.
  - 48-gen A/B: GPU **33.7/34.3** vs host r105 35.5/35.9 ms (also 33.9-34.2
    vs 35.2-36.7; ~1.8-2.5 ms/token); prompt neutral 289-292 ms (copy-bound).
    Greedy ids exact (8/24/48-gen; 24-gen identical); logits drift 2-3e-6
    (17.591293/16.203793/16.121712 vs 17.591295/16.203796/16.121712) from
    GPU exp vs CPU expf in the softmax (ws <= 1.49e-8; CPU-model ids/cache
    exact over 20 near-tie steps; DLD6 exact ids/tail). `INF_GPU_POLL=0` ids
    exact; trace old path; `INF_QWEN4_DLD=6` works; `INF_QWEN4_MOE_STATS=1`
    miss counts (320 cold, then 20-65/token steady on 90 slots).
  - Tests: engine 45 + 12 ignored (new `qwen4_select_copy_bench`), gguf 7,
    model 1, serve 6, tokenizer 2.

- **ADR-44 — QSA attention on GPU and one host wait per token (round 107).**
  - `qsa_prep.comp` (7 bindings, 32 B push): raw-key 4-cell ring + block
    mean/RMSNorm/RoPE pooling, indexer query rows, K norm+RoPE into K history
    at `pos`, raw V into V history, q_n + sigmoid gate; host-precomputed
    `theta^(-2j/64)` frequencies in a device buffer (matches CPU `powf`);
    GPU cos/sin.
  - `qsa_select.comp` (3 bindings, 20 B push): dense shortcut `sel=0..n-1`
    for n_cells <= top_k+kpool-1 = 2051 (all cells attended); sparse indexer
    scores in shared memory + parallel rank (score desc, index asc), top 512
    pools in rank order, tail cells + sentinel.
  - `qsa_attend.comp` (5 bindings, 16 B push, grid 16): one WG per query
    head; GQA 8, hd 256, scale 0.0625, sigmoid gate -> `qsa_attn`.
  - `Qwen4Gpu`: `QsaGpuCfg`, `qsa_norms` (768 f32/layer), `qsa_rope_inv`,
    fixed scratch, `prepare_qsa(ctx)` (ctx-sized K/V history + pool state),
    `wo_qsa_set`, `record_qsa_attn`, `qsa_layer_gpu` (whole QSA layer in one
    deferred ring submit); `write_residual_deferred`, `ple_pipe_deferred`
    (single PLE layer) -> only `finish_head` waits per token.
  - `open_with_ctx`/`qsa_ctx_hint`: cache auto-shrinks for QSA state
    (ctx 16384 -> 76 slots + 660 MiB; 4096 -> 88 + 165; 2048 -> 90 + 83;
    32768 -> 59 + 1320). `INF_QWEN4_HOST_QSA=1`/ctx>32768/alloc failure ->
    round-106 host QSA + `qsa_ffn_moe_gpu`.
  - Validation: ignored `qsa_gpu_bench` dense 8 tokens 6e-8, sparse 2100-cell
    history 2.8e-7 vs CPU, sel sets equal (one near-tie pool rank swap).
    Greedy ids exact 8/24/48-gen (`gpu==host` 48), 30-token prompt 16-gen
    identical; logits 17.591297/16.203794/16.121712 vs r106 17.591293/
    16.203793/16.121712 (+4e-6/+1e-6/0); bit-exact host path unchanged.
  - Perf: 48-gen GPU QSA cache 76 **32.3/32.4** vs r106 default (host QSA
    cache 90) 34.0/34.2 ms (host cache 76 33.6); prompt 284 vs 288 ms ->
    ~1.7-1.9 ms/token. Remaining: GQA-shared long-context attention (8x less
    K/V traffic at the top-k limit ~650 MB/token), MoE cachemiss copy (~6-8 ms;
    >90 slots needs u64 offsets), bit-exact only via host path.
  - Tests: engine 45 + 13 ignored (new `qsa_gpu_bench`), gguf 7, model 1,
    serve 6, tokenizer 2.

- **ADR-45 — QSA K/V history f16 then q8_0 (rounds 108-109).** K/V history is
  no longer f32. Round 108 packed half2 (one u32 word = 2 values): 660 -> 340
  MiB at ctx 16384 (cache 76 -> 83 slots), 680 MiB/75 @32k; greedy ids exact,
  logits drift ~1.3e-4. Round 109 made q8_0 the default: per KV head row 8
  blocks of 32 values, each block = f32 scale + 32 signed int8 (9 words,
  1.125 B/value), cell 144 words; state 200 MiB @16k (cache 87) / 400 MiB @32k
  (cache 82). `INF_QWEN4_QSA_KV=f16` selects the f16 shaders/buffers
  (`qsa_prep_f16`, `qsa_attend_f16`); `prepare_qsa` logs the format. Accuracy:
  greedy ids exact 8/24/48-gen and 30-token prompt; q8 logits drift
  -0.018/-0.031/-0.033 short context (up to ~0.4 at 2058-token prefill, ids
  identical); f16 ~1.3e-4; host fallback bit-exact. Bench dense 9.7e-4 (q8) /
  1.2e-4 (f16), sparse 6.4e-7 / 2.4e-7.
- **ADR-46 — GQA-shared attention: validated but not enabled (round 110).**
  `qsa_attend_gqa` (grid 2, local 256, forced wave32 => 8 subgroups/heads per
  KV head, shared-decoded `s_k`/`s_v`, online softmax, q8 only) matches 16-WG
  to <=3.7e-7 dense n=600 / 8.4e-7 sparse vs CPU, but is slower on RX 6600M
  (2 CUs + 2 barriers/cell; 16-WG q8 K/V already served by L1/L2/Infinity
  cache): 2.82 vs 2.33 ms at n_sel 2041; 39.8 vs 35.5 ms decode at 2058
  tokens. Default stays 16-WG; `INF_QWEN4_QSA_GQA=1/auto` opts in. Sparse
  >2051 validated end-to-end on a 2058-token prompt: host f32 127.3 s/96.5 ms,
  GPU q8 60.5 s/35.5 ms, f16 62.6 s/37.4 ms, GQA 64.9 s/39.8 ms; identical
  greedy ids `[561,6511,314,9338,369,11751,13,561]`; raw logits differ
  0.1-0.5 across runs (long-prefix/MoE near-tie sensitivity).
- **ADR-47 — Qwen4 prompt-prefix reuse via full-state snapshots (round 111).**
  `Q4SN` v1 serializes: 16-word header (magic/version/pos/tokens/layers/qsa_n/
  ctx/kvw/fmt/maxpools/n_gdn/conv_bytes/delta_bytes/ple_bytes), tokens, GDN
  conv + delta per recurrent layer (30 layers: 2.9 MiB conv + 60 MiB delta),
  PLE conv history, QSA K/V cells `0..pos`, completed pooled blocks + 4-cell
  raw ring per QSA layer. Staged copies via reusable 16 MiB host-cached buffer;
  restore writes + transfer->compute barrier; layout validated. `Qwen4Cpu`/
  `Runner` snapshot hooks; `Session` no longer forces `reuse=0`. Save ~40 ms /
  restore ~15 ms; ~67 MiB short prefix, ~270 MiB at full 16k. Serve: identical
  prompt `cached_tokens=17` (315 vs 1199 ms), turn2 13/40 (1264 vs 2057 ms),
  long-prefix 64/90 (1060 vs 3400 ms), content identical to fresh replay.
  Host fallback modes keep full replay (`supports_state_snapshot()==false`).
  Limits: re-tokenized assistant text stops LCP at header boundary; GDN state
  dominates snapshot size/time; snapshot store in host RAM.

- **ADR-48 — femto-mini-1.0_26B (`inkling2_loop`) CPU reference phase 1 (round
  112).** A new model family: 24 physical layers (prelude 0..5, core 6..17 x3
  passes = 48 cache slots, postlude 18..23), hidden 2304, 24 q / 8 kv heads x
  128 (no RoPE; relative bias `attn_rel` + `attn_rel_bias` + per-query sinks +
  qk/rel L2 clip + sigmoid output gate; full layers log-scaled tau), 128
  experts top-8 with sigmoid routing + `exp_probs_b` bias + route_scale 8 +
  SiTU, shortconv k=4, depth-attention residual mix, loop cross-pass control
  MLPs, softcap 30, vocab 201024 padded / 200058 usable. PTQ1_0 (ggml type
  143): 128-weight/28-byte blocks, ternary {-1,0,+1}, 1.75 bpw. Hadamard
  folding: 193 folded weights (per-weight block sizes 32 ffn_down / 1024
  attn_output / 256 otherwise; signs 1152/2304/3072) + inverse-after-lookup
  `token_embd`; forward `H(D x)`, inverse `D(H z)`, output.weight folded.
  Added `inf-gguf` PTQ1_0 dequant, `Inkling2Config`/`PrismConfig`, tokenizer
  `pre=inkling2` + `ignore_merges`, `femto_prism.rs`, `femto_cpu.rs` +
  `Runner::FemtoCpu` + `Session::open_femto`. Validated against a locally
  patched llama.cpp master `70138320` oracle (upstream lacks per-weight prism
  blocks/attn_rel/inkling2 whitelist): prompt1 greedy 8/8 ids exact, "Hello"
  16/16 exact, chat start exact; first-step logits r=0.999970, mean|diff|
  0.028, top-20 20/20 (residual = oracle q8_0 expert activation quantisation
  vs our f32). CPU-only (~4.3 s/token warm, 16 threads; cold first prefill
  ~125 s for 5.76 GiB); no Vulkan/serve/bench/vision/tool parser yet; `flow`
  not femto-aware; snapshots <=256 positions.
