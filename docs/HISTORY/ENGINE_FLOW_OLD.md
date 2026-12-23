> **ARCHIVED (historical record, rounds 1-112).** Active current state: [STATUS.md](../STATUS.md), [INDEX.md](../INDEX.md), [MODELS/](../MODELS/). Old-path mapping: [INDEX.md](../INDEX.md). Original text below is preserved; some links may use pre-restructure paths.

# Engine flow: features â†’ capabilities â†’ reusable modules

Status: **round 67 design + round 70 Muse-Glimmer recipe (section 4b); no inference changes from this document itself**.
Source of truth for the registry: `crates/inferdna2-engine/src/capabilities.rs`
(`module_cards()`, `probe_features()`, `resolve()`, `build_flow()`).
Inspect any model with:

```
inferdna2 flow <model.gguf>      # alias: inferdna2 plan <model.gguf>
```

The command prints the model's feature vector, an ordered flow of steps
(stage, capability, chosen module, where it lives, status, notes), the gaps,
and the reuse plan.

## 1. Design thesis

Model files differ; the performance levers repeat. Organise code on the
repeating axes, not on architecture names:

1. **Quant format** â€” BF16/F32/Q4_K/Q5_K/Q6_K/Q8_0/IQ1_M/IQ2_XXS/IQ2_XS/
   IQ2_S/IQ3_S/IQ3_XXS/IQ4_XS/IQ4_NL/â€¦
2. **Block op** â€” embedding/head, full attention, sparse/indexer attention,
   recurrent mixer (GDN/â€¦), MoE (router, routed experts, shared expert),
   hyper-connection residual, PLE, dense FFN.
3. **Memory/state** â€” resident weights, expert slot cache/arena, staging,
   KV cache, recurrent state, indexer pool, snapshots.
4. **Schedule** â€” token-chunk GEMMs, layer-major macro-chunks, router
   readback, grouped experts, overlap/prefetch, speculation.

An architecture is then a **recipe** (which blocks, in what order, with which
tensor names) plus a feature vector. Optimisations attach to capabilities, so
a matching model inherits them:

| Capability | Existing reusable implementation | Inherits |
|---|---|---|
| quant row dequant / gemv / gemm | `inferdna2-gguf::dequantize_row` CPU; `dispatch_gemv`/`dispatch_gemm`, extra IQ tables | every model and format |
| grouped MoE | `moe.rs`: `gather_rows` + grouped GEMM + `moe_group_accum`; Q4_K/Q6_K/IQ3_XXS/IQ3_S/IQ4_XS; `gemm_iq2s_n64` already decodes IQ2_S (`ty=1`) | qwen3moe, ERNIE, and (after adding IQ2_S + wiring) qwen35moe; qwen4 needs grouped IQ1_M/IQ2_XXS/IQ2_XS/IQ2_S added |
| per-token routed MoE fallback | `moe.rs::append_ffn` / `append_ffn_gemv`; `qwen35moe.rs` `moe_gate_up_iq`/`moe_down_iq` | qwen35moe (fast-ish), qwen3moe/ERNIE short prompts, qwen4 primitives |
| expert cache/arena + staging | qwen35moe per-layer LRU (98 slots, double-buffer async staging); `moe.rs` host-imported arena + calibrated preload | any MoE with matching formats |
| batched prompt prefill | dense `Batch` (`qwen35.rs`); qwen35moe `MoeBatch` chunked layer-major; `moe.rs` grouped prefill | any decoder stack; layer-major macro-chunk is the next scheduler upgrade |
| full attention (GQA, f32 KV) | `q35_qprep/kprep/vstore/attn` + `gemm_*`; Q4_K/Q5_K/Q6_K/Q8_0/IQ2_S/IQ3_XXS/IQ3_S/IQ4_XS | qwen3/qwen35/qwen35moe/ERNIE; qwen4 needs BF16 batched GEMM + sparse selection |
| GDN recurrent | `q35_conv`/`q35_delta`/`q35_gnorm` + `q4_gnorm` sigmoid variant; CPU `gdn_step` | qwen35moe (wired), qwen4 (real-weight wiring) |
| indexer scoring | `qsa_score` GPU (4Ã—128) + CPU `qsa_indexer_scores` | qwen4; scoring only |
| sparse indexer attention | CPU `QsaKeyPool`/`qsa_select_cells`/`qsa_attention_step` | qwen4 (GPU selection + sparse GQA missing) |
| hyper-connections (mHC) | CPU `mhc_mix`/`mhc_combine` + GPU `mhc_norm/lo/mixed/combine` | qwen4 (wiring) |
| PLE | CPU layer + real Q8_0 table gather; GPU gate/norm/conv | qwen4 (history + layer-1 wiring) |
| MTP / speculation | dense batched MTP verify, qwen35moe MTP staging, draft-model spec, prompt lookup | dense (speedup), qwen35moe (parity), qwen4 (blk.40 optional) |
| state snapshot / rollback | session prefix snapshots, dense ckpt rollback, qwen35moe verify trim | any model once state kwargs exist |
| tokenizer / loader / sampler / serve | `inf-tokenizer`, `GgufSet`, sampling, `inferdna2-serve` | every model |

## 2. Flow

```
GGUF metadata + tensors
        |
        v
[1] probe_features()  ->  ModelFeatures
        |                 arch, layers (+MTP), hidden/heads, residual, mixer counts,
        |                 expert formats/top-k/shared, PLE, indexer, KV/state needs
        v
[2] build_flow()      ->  ordered FlowStep[]
        |                 each step: (stage, need, capability, formats)
        v
[3] resolve(cap, formats, arch)
        |-- pick best ModuleCard per uncovered format (Fast > Generic > Partial)
        |-- weakest covered status wins; uncovered formats -> Partial/Missing
        |-- arch match (service reusable vs wired for this arch)
        v
[4] report: steps + gaps + next/reuse plan
```

`resolve()` is the same function a future dispatcher should call when choosing
an implementation for a recipe step; the CLI is its diagnostic view today.

### Status vocabulary

| Status | Meaning |
|---|---|
| `fast` | wired fast path for this architecture |
| `generic` | wired but slower/fallback path |
| `partial` | primitives exist (validated kernel and/or CPU reference); engine wiring open |
| `missing` | no implementation yet / not applicable |

## 3. Example: qwen35moe today (what this exposes)

`inferdna2 flow S:\qwen4\Cyber-Tiel-Coder-35B-A3B-MTP-UD-IQ3_XXS.gguf`
(54-token prompt read 2887 ms, ~2.9 s; routed MoE ~0.66 ms/layer/token):

```
features: arch=qwen35moe blocks=40+1mtp hidden=2048 heads=16/2x256
  mixers: full=10 gdn=30 moe=40 (8/256 experts, formats [IQ2_S, IQ3_XXS, IQ4_XS])
  shared=true [Q6_K] mtp=true
  ...
moe.grouped   partial  ... [missing: IQ2_S]  moe.rs grouped IQ/Q4_K path + gemm_iq2s_n64
moe.fallback  generic  ...                    moe_gate_up_iq/moe_down_iq + shared
moe.cache     fast     ...                    per-layer LRU + double-buffer async staging
schedule.read fast     ...                    chunk-16 MoeBatch
schedule.spec generic  ...                    MTP parity; draft/prompt reusable
```

Gaps and next plan name the actual missing piece: reuse `moe.rs`
`encode_expert_group`/`gather_rows`/`moe_group_accum` (already handles
IQ3_XXS/IQ3_S/IQ4_XS + Q4_K/Q6_K), add IQ2_S (`gemm_iq2s_n64` with `ty=1`),
and port the grouped prefill (plus its macro-chunk schedule) into qwen35moe.
That is the concrete "batch experts" path and the largest remaining read lever:
routed MoE ~1.4 s â†’ ~0.35â€“0.55 s across a 54-token layer-major chunk.

## 4. Example: qwen4exp (first new recipe)

`inferdna2 flow S:\qwen4\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`:
40+1 blocks, 35,560 MiB, mHC 4/256, 30 GDN + 10 QSA full layers, 256 experts
top-8 with shared Q8_0, PLE at layer 1, MTP block 40; expert formats
`{IQ1_M, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS}`.

Resolved flow:

- `fast`: loader, tokenizer, embedding (BF16), router (F32), snapshot policy.
- `partial`: mHC, PLE, indexer score, full attention (per-token GEMV primitives;
  BF16 batched GEMM missing), GDN (real weights), grouped MoE
  (`moe.rs` pattern covers IQ3_S/IQ3_XXS/IQ4_XS/Q4_K/Q6_K; missing
  IQ1_M/IQ2_XXS/IQ2_XS/IQ2_S), per-token fallback primitives, shared expert
  (CPU ref), head (`output_hc` + Q6_K), KV/GDN/indexer/PLE state refs.
- `missing`: GPU sparse indexer selection/attention; expert cache/arena +
  staging for qwen4; batched/layer-major schedule; MTP blk.40; **forward engine
  wiring**.

So the remaining work is two genuinely new modules (generic grouped IQ MoE
incl. IQ1_M/IQ2_XXS/IQ2_XS/IQ2_S; QSA selection + sparse attention) plus wiring
the existing primitives through the shared runtime and a recipe, rather than a
third vertical engine.

## 4b. Example: muse-glimmer (rounds 70-112, CPU backend + Vulkan layer offload + GPU attention/KV + ring/delta KV sync + SoA IQ3_XXS + Q4_K 256-WG + Qwen4 MoE batch GEMV + GPU submit polling + GDN/gate-up fusions + down8 + deferred MoE)

`inferdna2 flow S:\qwen4\Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_XXS.gguf`:
52 full layers, GQA 32/2x128, no GDN/MoE, vocab 202048; quant formats F32
norms, IQ3_S embedding, IQ3_XXS attn_q/gate/output + FFN gate/up/down, Q4_K
K/V, Q5_K head.

Resolved flow: fast loader/tokenizer/embedding/residual/attn.full/head/
state.kv/state.snapshot/schedule.prompt/spec_prompt/engine.forward/vision/
dflash2 (**13 steps, 0 gaps**).
All 13 steps are fast (`spec_prompt`: prompt-lookup speculation, round 73;
`vision`: CPU CLIP tower + CLI run/chat + serve `image_url` data:/file:/path
with image cache + multi-turn history, rounds 75-76; `dflash2`: Muse DFlash2
draft runtime + anchor-verified greedy speculation, round 77); snapshots (round 71)
enable chat/serve prefix reuse (full K+V state, 106,496 B/token), and
`verify_drafts` batches draft verify with logits at every position for greedy
`--spec prompt`; DFlash2 uses `verify_anchor_drafts([anchor]+drafts)` and
`--spec draft --draft <dflash.gguf> --spec-k 1..15` (greedy; non-greedy
falls back baseline). `flow` reports 13 fast + gaps none ("fast path complete
for this architecture"); MTP is not available for Muse.

Key recipe notes:

- `MuseConfig` drives the 3:1 SWA 2048 pattern (SWA layers get NORM RoPE,
  full layers NoPE), post-norm eps 1e-8, logit_scale 0.196116138 + tanh
  softcap 20.
- `MuseCpu` (crates/inferdna2-engine/src/muse_cpu.rs) is a dense CPU backend:
  Q8_K/IQ3_XXS/Q4_K/Q5_K AVX2 kernels, batched shared-decode prefill
  (chunk 16; grid/sign/scale decoded once per block for up to 16 tokens), f32
  K+V KV (~416 MiB at 4096), full-state snapshots + snapshot-aware prefill;
  Windows 11 EcoQoS disabled process-wide (see M6 2.74-2.75 / ADR-12).
- `verify_drafts` (round 73) reuses the same batched chunk path and computes the
  Q5_K head per draft position; round 74's `q5k_dot_q8k_many_avx2` +
  `gemm_q5k_batch` decode each Q5_K head block once for up to 8 draft rows
  (924 MB head read once per verify; verify k8 1.72 -> 1.54 s). Session rolls
  back KV by `set_pos` and stores local rolled-back logits in the end snapshot.
  p2 16-gen decode 9.2-10.0 s -> 4.8-5.3 s (k4) / 3.4-4.2 s (k8); greedy ids
  exact; repeated serve 3.7-4.0 s.
- Round 72 probes: `tools/ref/round72_vision_probe.md` (llama.cpp b13565 CPU
  vision reference works; b13413 rejects `muse-glimmer-1.5`) and
  `tools/ref/round72_spec_probe.md` (DFlash2 draft online; runtime missing).
- Round 75 vision: `muse_vision.rs` CPU CLIP tower (PNG/JPEG -> smart_resize ->
  Lanczos -> 50 ViT layers -> pixel shuffle -> adapter -> 1024x6656) + CLI
  `run/chat --mmproj/--image` + `MuseCpu::image_ranges` absolute-position rows
  (weightless RMSNorm in text embed); 896x896 encode 37-48 s; corners/sums
  validated vs b13565 dumps (projected <=0.011, sum 0.017%); 16-gen text matches
  reference exactly. Facts `tools/ref/r75_vision_ref_facts.md`; DFlash2 Q4_K_M
  asset `S:\qwen4\dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` + `r75_dflash_asset.md`.
- Round 76 vision completion: `strftime_now` date line (prompt 681 for 896x448
  = 169 + 512; text 153), serve `--mmproj` with OpenAI content parts
  (`image_url` data: base64 / file:// / local path; HTTP fetch refused 400),
  per-server URL-hash image cache (8), worker `image_ranges`, multi-turn
  history re-expansion; 896x448 -> 512 emb in 22.9 s (b13565 21.9 s), 8-gen
  exact vs b13565 (` to=self<|message|>We need to answer:`); serve 64x64
  first/repeat/follow-up 41.0/4.8/11.4 s. Non-square `n_out` correction 512
  (reference table `nout` off 4x). Details M6 2.80 / `round76_handoff.md`.
- Round 77 DFlash2: `muse_dflash.rs` loads `dflash` GGUF (`dflash-Muse-
  Glimmer-1.5-30B-Q4_K_M.gguf`; Q4_K/BF16 -> ~11 GiB f32, 2.6-3.0 s) and runs
  encoder/fc -> per-layer K/V ring -> 5-layer dynamic-conv block -> raw Q5_K
  head -> top-16 selector lattice. `MuseCpu` captures target taps (layers
  2,14,26,38,50), raw token embeddings, raw head, `verify_anchor_drafts`.
  Session DFlash loop: anchor=argmax(logits), k<=min(spec_k,15,remaining-2,
  ctx_room-1), verify `[anchor]+drafts` (<=16), accept prefix, emit
  anchor+drafts+next, rollback `base+1+keep`, inject verify/decode taps;
  snapshots/prefix reuse disabled under DFlash; non-greedy fallback; fixed k.
  p2 16-gen ids exact, 14/14 accepted, gen 9.51 -> 3.34 s (2.85x); p2 20-gen
  exact 12.12 -> 5.85 s (2.07x); n8 2.30 s; stop-id 92637/ctx61/image64/
  non-greedy/auto verified; short exact but slower (2/9 accepted). Details
  M6 2.81 / `round77_handoff.md`; `flow` = 13 fast, gaps none.
- Round 78 prompt tiled GEMM + parallel elementwise + post-hoc snapshots:
  `gemm_iq3xxs_tiled_avx2` (AVX2 grid/sign unpack to signed weight bytes,
  pre-biased `q1b=q8^0x80`, row tile R=16, 8-token YMM accumulators,
  per-block bias correction) + `par_ranges` for RMSNorm/attention/SiLU;
  `prefill_with_snapshots` batches 64 and captures snapshots post-hoc
  (`snapshot_state_at`) from final causal KV prefixes. p2 prompt **4.73-5.18 s
  loaded** vs b13565 llama 4.06-4.20 s same window (1.20x; was 1.65-2.2x);
  microbench 801-856 vs 517-471 GFLOPS; DFlash p2 n16 gen 2.41 s (wall 11.5
  vs 12.4 s); prompt-lookup k8 gen 2.43 s; `INF_MUSE_TILED=0` keeps old many.
  Fixed `INF_MUSE_BATCH>16` worker-panic deadlock; `MusePool` catch/re-raise.
  Tests engine 39 (+4 ignored incl. snapshot smoke); M6 2.82 /
  `round78_handoff.md`; flow still 13 fast, gaps none.
- Round 79 prompt parity: parallel Q8_K row quantization (`quantize_q8k_rows`
  for xq_norm/xq_attn/xq_ffn/xq_act; test `quantize_q8k_rows_matches_single`)
  + hadd-tree tiled epilogue for 8-token groups (replaces 8 hsums/scalar pack).
  Microbench m55 t16: 897.7 / 920.1 GFLOPS (ffn gate/up and down; was
  801/856); p2 prompt **3.91-4.12 s** (profile ffn 2.88-3.03, qkv .66, wo
  .33-.35, attn .04, other .05) vs same-window b13565 llama **4.06-4.07 s**
  = **~1.00x**; p2 base 16-gen wall 11.7 s (prompt 4.15, gen 6.39), DFlash
  k14 wall 10.8 s (prompt 4.33, gen 2.49, 14/14), prompt-lookup k8 gen 2.40 s
  (15/15), short prompt 1.27 s. Serve reuse regression: completions same
  prompt 4.13 -> 2.95 s (cached 6), chat 153-tok 13.47 -> 3.09 s (cached 153)
  -> follow-up 178/153 cached 5.07 s. Tests engine 40 (+4 ignored); M6 2.83 /
  `round79_handoff.md`; flow still 13 fast, gaps none.
- Round 80 quiet-window + serve robustness: warm p2 prompt 6-run median
  **4108.9 ms** vs same-window b13565 llama 4-run median **4087.0 ms** =
  **1.005x** (first run after 7.5 h idle cold 24.6 s); `INF_MUSE_PROF2` fine
  timers (qproj 555-667, wgemm 309-350, fgu 2003-2431, fdown 923-1187 ms);
  Q4_K×Q8_K K/V AVX2 kernel opt-in only (`INF_MUSE_Q4K_Q8K=1`, flips `primes`
  off llama); serve `--spec` verified (DFlash p2 6.43/6.08 s, prompt-lookup
  p2 6.73/**2.40 s** cached 55); serve image multi-turn 26.72 -> 3.08 (cached
  170) -> 5.16 s matching round 76; `dflash_long_ring_smoke` base 2049 passes
  (encode 6.36 s, draft 0.86 s, deterministic). Tests engine 41 (+5 ignored);
  M6 2.84 / `round80_handoff.md`.
- Round 81 cross-model: Muse block-major `q1b[b][t][256]` (bit-identical)
  -> p2 prompt **3.42 s** vs b13565 llama **4.09 s** = **1.19× faster**
  (short 1.18 vs 1.69); DFlash gen 2.03 s, prompt-lookup 2.35 s; base
  decode still ~430 ms/step vs ~340. qwen35moe `moe_group_down_iq`
  IQ3_XXS layout fixed; grouped default on -> p2 prompt **1.92-1.97 s** vs
  llama b13413 **2.07 s** (1.05×), gen 0.66 vs 2.63 s (4.0×), total 1.79×,
  ids exact. Qwen3-30B-A3B 5.6× prompt / 5.2× decode vs llama. Qwen4-35B-A3B
  still has no forward engine (`docs/QWEN4_BRINGUP_PLAN.md`; llama local
  0.45 tok/s). r/LocalLLaMA read via Wayback (`tools/ref/r81_reddit_scout.md`);
  repo at `github.com/number782/inferdna2` (SHA-256). M6 2.85 /
  `round81_handoff.md`.
- Round 82 Qwen4 foundations: `Qwen4Config` rope_dim 64 / rope_sections
  [11,11,10,0] / kpool 4; `mhc_head_mix` CPU ref (= mhc_mix without inject);
  extra-IQ dispatch helpers (`iq_extra_ty_code`/`extra_iq_table_bytes`/
  `dispatch_gemv_extra`); llama b13413 oracle `docs/QWEN4_ORACLE.md`
  (`[11751,13,561,6511,314,9338,369,524]`, load 49.3 s, prompt 1255 ms/tok,
  decode 140.6 ms/tok). Still no Qwen4 forward engine; tests engine 43 + 5
  ignored; M6 2.86 / `round82_handoff.md`.
- Round 83 Qwen4 CPU forward: `qwen4_cpu.rs` (`Qwen4Cpu`) runs the complete
  token graph (embed, PLE, mHC, GDN/QSA state, MoE, head mixer, Q6_K head);
  CLI `run` dispatches qwen4exp to it (greedy). Oracle: 7/8 ids exact, 8th
  top-2 near-tie (`11751` vs `524`); CPU 4.87 s/step vs llama 141 ms/tok
  (`-t 16`); next Vulkan `Qwen4Engine` + Runner/Session. M6 2.87 /
  `round83_handoff.md`; tests engine 43 + 6 ignored.
- Round 84 Qwen4 CPU parallel: `INF_QWEN4_THREADS` row-parallel matvecs +
  parallel mHC/head + 8-thread routed experts; bit-identical; CLI oracle wall
  43.5 s, prompt 16.45 s, gen 2.97 s/step (attn 0.68, ffn+head 0.30, MoE
  2.41 s — dequant bound). Still ~8x/21x slower than llama `-t 16`; Vulkan
  `Qwen4Engine` next. M6 2.88 / `round84_handoff.md`.
- Round 85 Qwen4 GPU offload (MoE + head): `Qwen4Gpu` imported expert arena
  (11.28 GiB), VRAM scratch, resident head/shared, `gemv_*` + `gemv_iq_extra`;
  oracle unchanged; prompt 5.66 s, gen 0.93 s/step; attn CPU 0.72 s now
  dominates. M6 2.89 / `round85_handoff.md`; tests engine 43 + 7 ignored.
- Round 86 Qwen4 faster than llama: dense GPU (1,173 MiB) + batched GEMVs
  (MoE 18+9 per submit, GDN/QSA batches) + 32-slot VRAM expert cache; GPU
  default (`INF_QWEN4_GPU=0` off). Prompt 169-179 ms/tok vs llama 391.3
  (2.2-2.3x), decode 123-125 ms/step vs 141.35 (1.13-1.15x), total 1.83-1.89
  vs 2.95 s; ids unchanged. M6 2.90 / `round86_handoff.md`; Runner/Session
  wiring next.
- Round 87 Qwen4 Runner/Session/CLI: `Runner::Qwen4` + `Session::open_qwen4`
  (split GGUF, default GPU, spec off only, full prompt replay); `run`,
  `bench`, `serve`, `chat` work. Same-window vs llama `-t 16`: prompt
  2.65-3.2x, decode 1.30-1.33x, total 1.85-2.08x; ids unchanged; Qwen4 chat
  uses ChatML fallback. M6 2.91 / `round87_handoff.md`.
- Round 88 Qwen4 GDN/mHC GPU + cache64: decode 98.8-100.1 ms/step, prompt
  97-99 ms/tok; ids 8/8 match llama CPU-only (`-ngl 0`); best llama CPU-only
  is prompt 66-70 ms/tok, decode 104-109 ms/step, wall 1.13 s; MTP wrong on
  this model. Decode 1.04-1.07x faster, prompt 1.4x slower, total 1.13x
  slower -> overall target open. M6 2.92 / `round88_handoff.md`.
- Round 89 Qwen4 GPU router + GPU PLE + load pre-warm: cold prompt 94.6-95.1
  ms/tok, decode 66.2-66.6 ms/step, total 1.00-1.01 s; warm prompt 62.5-62.6,
  decode 55.4-55.5, total 0.755-0.757 s. Same-window llama CPU-only: prompt
  66.3-68.5, decode 102.9-108.3 ms/step, wall 1.10-1.13 s -> cold decode
  1.55-1.64x / total 1.09-1.13x faster (cold prompt 1.38-1.43x slower); warm
  1.06-1.10x / 1.86-1.95x / 1.46-1.50x faster; ids 8/8 match llama CPU-only.
  Objective met (cold-prompt caveat). M6 2.93 / `round89_handoff.md`.
- Round 90 Qwen4 single-submit MoE + fused mHC/GDN/QSA + lazy dequant; GPU
  llama baselines (`-ngl 99` / user `-ngl 42 -ot`): cold wall 3.19-3.25 s,
  prompt 433-444 ms/tok, decode 140.3 ms/step; warm wall 1.27 s (64.4-65.8 /
  140.1-140.3). Ours: cold prompt 419-512 ms (median ~495), decode 57.3-57.8,
  total 0.88-0.98 s; warm prompt 270.6-273.7, decode 47.9-48.5, total
  0.66-0.70 s; load ~9.1 s. Faster than llama GPU on every metric; vs best
  llama CPU-only cold decode 1.78-1.89x / total 1.13-1.28x faster, warm
  1.21-1.27x / 2.14-2.26x / 1.6-1.7x, cold prompt 1.22-1.49x slower. M6 2.94 /
  `round90_handoff.md`.
- Round 91 Qwen4 device residual/GPU combine/norm cache + fused QSA wo/head:
  cold prompt 421-498 ms, cold decode 55.3-55.6 ms/step; warm prompt 259.9-260.3
  ms (52.0-52.1 ms/tok, 19.2 t/s), warm decode 46.1-46.2 ms/step (21.7 t/s),
  total ~0.629 s; serve 0.917/0.648 s. Profile attn 26.7 / moe 12.8 / ffn 9.0 /
  head 2.25 / ple 1.1 ms. vs llama GPU: 4.3-5.4x cold prompt, 1.24-1.27x warm
  prompt, 2.5-3.0x decode; vs CPU-only: cold prompt 1.22-1.50x slower, cold
  decode 1.85-1.96x, warm 1.27-1.32x / 2.23-2.35x / 1.75-1.80x faster. M6 2.95
  / `round91_handoff.md`.
- Round 92 Qwen4 all-device blocks/MoE + fused GDN attn/FFN: warm prompt 235 ms,
  warm decode 41.7 ms (24 t/s), total ~0.577 s; cold prompt 384-464 ms, decode
  ~51 ms/step; serve 0.849/0.576 s. Profile gdn_ffn 25.8 / qsa 3.7 / ffn 2.1 /
  moe 12.0 / head 2.2 / ple 1.0 ms. vs llama GPU 4.7-5.8x cold prompt, 1.37-1.40x
  warm prompt, 3.34-3.36x decode; vs CPU-only cold prompt 1.12-1.40x slower,
  cold decode 2.0-2.1x, warm 1.40-1.46x / 2.45-2.60x / 1.90-1.97x faster. M6
  2.96 / `round92_handoff.md`.
- Round 93 Qwen4 GEMV small-in_dim lane utilization (mHC up 4 rows/wave, MoE
  down 2 rows/wave); f16 mHC experiment reverted: warm prompt 228 ms, warm
  decode 40.8 ms (24.5 t/s), total ~0.562 s; cold prompt 380-457 ms, decode
  50.5-55.0 ms/step; serve 0.847/0.561 s. Profile gdn_ffn 25.2 / qsa 3.5 /
  ffn 2.0 / moe 11.8 / head 2.24 / ple 1.0 ms. vs llama GPU 4.7-5.8x cold
  prompt, 1.40-1.43x warm prompt, 3.42-3.45x decode; vs CPU-only cold prompt
  1.11-1.38x slower, cold decode 1.87-2.14x, warm 1.44-1.50x / 2.51-2.67x /
  1.95-2.03x faster. M6 2.97 / `round93_handoff.md`.
- Round 94 Qwen4 MTP/prompt-batching assessment (no engine change): blk.40 is
  a full MTP QSA+MoE layer + nextn head; draft ~3.2-3.7 ms, but sequential
  verify costs 40.8 ms/token -> needs batched verify k=3-4 + state
  snapshot/rollback (3-5 rounds, 1.2-1.35x greedy). Prompt batching needs the
  same batched forward. PLE-BF16 and Q4_K-r4 probes rejected. Details in
  `docs/QWEN4_MTP_PREFILL_ASSESSMENT.md`; M6 2.98 / `round94_handoff.md`.
- Round 95 Muse-Glimmer layer offload: `--ngl` (default 31 auto, 0 = CPU-only)
  puts the first `ngl` layers' projections/FFN + optional Q5_K head on Vulkan
  (`muse_gpu.rs`), while host attention/qk-norm/RoPE/KV/snapshots and CPU
  prefill/spec verify stay unchanged; IQ3_XXS GPU GEMV tables moved to LDS.
  Muse decode 450-460 -> 247-259 ms/step (run, VRAM free; bench 278-281 vs
  535-547 ms/tok), auto fallback 27 layers + CPU head under desktop VRAM
  pressure; llama -ngl 31 still 200-216 ms/step; ids exact. Details:
  `docs/MUSE_LAYER_OFFLOAD.md`; M6 2.99 / `round95_handoff.md`.
- Round 96 Muse hybrid tuning: 2-row IQ3_XXS GEMV with LDS tables (~106 GB/s),
  greedy VRAM fit (default 31 + GPU head; `--ngl 40` max layers), AVX2/FMA
  attention (ctx ~220: CPU attn 57 -> 37 ms; hybrid 300 -> 238 ms), Q8_K-aligned
  GPU activations; bench 234-237 vs 414-424 ms/tok when VRAM free (1.78x),
  1.32x under desktop VRAM pressure; default 31 ids exact on short/p2/24-gen,
  `--ngl 40` flips near-ties. Details: `docs/MUSE_LAYER_OFFLOAD.md`; M6 2.100 /
  `round96_handoff.md`.
- Round 97 Muse GPU attention + VRAM KV: `muse_qkprep` (qk-norm/RoPE/KV write,
  host staging) and `muse_attn` (causal GQA/SWA online softmax + sigmoid gate)
  shaders; `qkv_attn_wo` = one submit per offloaded layer; per-layer VRAM KV
  (SWA ring/full) with host KV canonical; `upload_kv` resyncs on prefill/verify/
  snapshot/threshold; dual path (host attention < 64 tokens for parity, GPU
  above); head-first fit for <= 32 layers. Long ctx ~970 tokens: hybrid 237.3 vs
  CPU 328.4 ms/step (1.38x), ids match; short bench 233-250 vs 417-458 ms/tok.
  Details: `docs/MUSE_LAYER_OFFLOAD.md`; M6 2.101 / `round97_handoff.md`.
- Round 98 Muse batched KV sync + parallel host path + metric fix: `upload_kv_all`
  (one HOST_CACHED staging buffer, one transfer submit, batched copies; SWA ring
  slot ranges; sync 1k ~20-24 ms vs ~130, first step 280 vs 256 steady; 220
  ~12-19 ms vs ~50); `attention_par` (bit-identical head split over pool,
  `scores_par` scratch; 1k attn 31-35 -> 19-20 ms; `INF_MUSE_ATTN_PAR=0`);
  parallel CPU-layer SiLU (`INF_MUSE_SILU_PAR=0`); `decode_steps` = N-1
  non-spec for run/bench metrics (round-97 restated: short16 272-280, 24-gen
  265, DFlash 2563, long 316.4 vs CPU 437.9; ratio unchanged). Quiet window:
  short16 238.5 vs CPU 409.1 (1.71x); 24-gen 241.0; p2 238.8; bench 239-242 vs
  CPU 411.5; 220 tokens 227-250 vs CPU 412-414 (1.72x); 970 tokens prompt 55.02
  vs 55.33 s, steps 256-280 vs CPU 423-428 (1.60x), ids match; DFlash 2009 ms
  ≈ CPU-only 2017. Rejected: GPU unpack/sign-table (0.565 vs 0.476 ms), db
  hoist (0.497), CPU gather (18-23 vs 22-27 GB/s), pair (3.77 vs 3.77 ms). GPU
  read ceiling ~105-112 GB/s (llm.asm desktop 6600 197-218). Details:
  `docs/MUSE_LAYER_OFFLOAD.md`; M6 2.102 / `round98_handoff.md`.
- Round 99 Muse SWA ring wrap + incremental KV sync: ~2160-token p2 x40 prompt
  at ctx 4096 (ring `cache_len` 2048 wrap): hybrid prompt 136.4 s, steps
  332.8/277.7/283.1 ms (first includes full ring sync ~53 ms) vs CPU-only
  155.1 s / 464.2/457.5/461.9 ms = 1.62x steady, ids
  `[200007,200022,140680,328]` match; ring slots 114..2161 exercised
  (upload 2 ranges [114,2048)+[0,113), qkprep slot 113, attn 114..=2161).
  `upload_kv_all(from, pos)`: SWA start `max(from, pos+1-cache_len)`, runs split
  at wrap, full `[from, pos)`, no-op if `from >= pos`; `sync_gpu_kv` uses
  `gpu_kv_pos` when valid `<= pos` (spec verify: only accepted draft rows),
  else 0. Ring prompt-lookup (k4, 12 gen): first decode step 327.9 ms (full
  sync), later 271.8-289.5 ms (delta), 5 drafted/1 accepted, greedy ids exact;
  low acceptance makes long-ctx prompt-lookup slower than plain decode (376 vs
  ~280 ms/token, verify still CPU). 2k+ costs +12 ms GPU attention (qkv 60.6 vs
  48.5) and +15 ms CPU-layer host attention (34.5 vs 19.8). Swap-ready: RX 6600
  XT auto-selected, dynamic VRAM fit, no 6600M constants; XT's ~2x GPU read
  ceiling should convert automatically (CPU layers then bottleneck). Details
  `docs/MUSE_LAYER_OFFLOAD.md`; M6 2.103 / `round99_handoff.md`.
- Round 100 Muse research-derived IQ3_XXS SoA + 256-thread WG (`llm.asm`):
  `repack_iq3xxs_soa` repacks IQ3_XXS rows in place to `[d][qs][gas]` (same
  98 B/block, even nb 26/78/16); `gemv_iq3_soa` 256-thread WG (8 waves,
  2 rows/wave sharing x, tables once/WG, 2 u32 q3 + 1 u32 aux loads per 32
  weights, local p0/p1 -> bit-identical, ignored test). Generic `gemv_iq` also
  256-WG (grid updated; Qwen4 exact). Bench N=200: gate/up 0.467 -> 0.407 ms
  (109.0 -> 124.9 GB/s), down 0.509 -> 0.404 ms (100.0 -> 126.0 GB/s), wq
  0.161 -> 0.146; m0 copy 125.77 GB/s -> IQ3_XXS read at ceiling. Default
  31+GPU head: short16 225.7 ms/step (CPU 410.6 -> 1.82x; ids exact), 24-gen
  222.8, p2 231.2; 220 tokens prompt 12.04 s, steps 224.8/231.4/236.6; lookup
  14/14 2957 ms; DFlash 14/14 2050 ms; short ffn 155-180 (was 170-193). Qwen4
  re-verified exact (57.1 ms/step vs 60.0). Tests: engine 45 + 10 ignored.
  Details `docs/MUSE_LAYER_OFFLOAD.md`; M6 2.104 / `round100_handoff.md`.
- Round 101: Q4_K r4 256-thread WG (8 waves x 4 rows = 32 rows/WG,
  bit-identical; 0.678 -> 0.619 ms, 110.3 -> 121.1 GB/s); Q5_K 2/4-row
  regressed (reverted; 1-row 110 GB/s best here); bench Q8_0 large 132.5 GB/s,
  Q6_K/IQ4_XS/BF16 small-matrix 31-69 GB/s. Muse short16 221.3 ms/step (CPU
  410.3, 1.85x), 24-gen 221.0, p2 226.9; lookup/DFlash 14/14; ids exact. Qwen4:
  GDN state transposed coalesced (q35_delta/ck/restore) -> GDN 25 -> ~13 ms,
  decode 57.1 -> 45.6 ms, prompt 225 -> 169 ms, ids/logits exact; adaptive
  expert cache 90 slots/8 GB (<4 GiB u32 cap) neutral vs 64 -> MoE ~20 ms is
  ~570 GEMV launches/token; batched expert GEMV next. Details
  `docs/MUSE_LAYER_OFFLOAD.md`; M6 2.105 / `round101_handoff.md`.
- Round 102 Qwen4 MoE batched expert GEMV: `gemv_iq_batch` /
  `gemv_iq_extra_batch` (grid z = expert, w0..w7 byte offsets, X in vec4
  units, O in float units; bit-identical); Qwen4 runs 8 routed gate/up and 8
  routed down in one launch each (19 -> 7 GEMV launches/layer; fallback
  `INF_QWEN4_NO_MOE_BATCH=1`). Ids/logits exact; 48-gen 42.2/42.0 vs 42.4/
  42.6 ms (~0.4 ms/token). Slot sweep 90/24/8/1 = 44.9/52.4/71.0/93.6 ms
  (16 gen) -> expert DMA ~6.5 GB/s PCIe = ~7.6 ms/token at 90 slots; next:
  split cache >4 GiB u32 cap, fused gate+up+SwiGLU, down-copy overlap.
  Details `docs/MUSE_LAYER_OFFLOAD.md`; M6 2.106 / `round102_handoff.md`.
- Round 103 Qwen4 GPU submit polling: `PollSync` (barrier + `WRITE_VALUE`
  marker in device-coherent memory -> `submit_poll_wait` -> fence) for all
  Qwen4 compute submits; 48-gen 42.0/41.6/42.4/43.2 -> **38.6/39.0/38.9/39.6
  ms/step** (~3.5 ms/token, 8%), prompt 157.5 ms, ids/logits exact;
  `INF_GPU_POLL=0` fallback; Muse poll neutral, reverted. Opt-in lossy DLD
  `INF_QWEN4_DLD=k` (6 -> 37.2 ms but diverges at token 5; default off).
  `INF_QWEN4_MOE_NODMA` timing-only -> ~6 ms/token DMA; bench burst mode adds
  true kernel times. Details `docs/MUSE_LAYER_OFFLOAD.md`; M6 2.107 /
  `round103_handoff.md`.
- Round 104 Qwen4 exact fusions: `q4_delta_gnorm` (delta+gnorm, 30 GDN layers;
  `INF_QWEN4_GDN_OLD` fallback) and `gemv_iq_gateup`/`gemv_q8_gateup` (routed
  IQ + shared Q8_0 gate+up+SwiGLU, 30/40 layers, 5 kernels/2 barriers vs 7/3;
  `INF_QWEN4_NO_GATEUP_FUSE` fallback). Ids/logits exact; 48-gen ~38.2-38.5
  vs old 38.3-38.5 ms (~0.1-0.3 ms only). LFU cache / decay-write negatives;
  NODMA DMA ~6.0 ms/token; non-DMA MoE small-kernel row work (~50-70 GB/s);
  GDN near DRAM floor. `docs/MUSE_LAYER_OFFLOAD.md`; M6 2.108 /
  `round104_handoff.md`.
- Round 105 Qwen4 exact speedups: `gemv_iq_down8` (8 rows/wave, x reused x4;
  0.054 -> 0.036 ms/layer; `INF_QWEN4_NO_DOWN8=1`), low-register
  `gemv_q8_gateup` (0.036 -> 0.018 ms/layer), deferred MoE submit on a second
  `moe_cmd`/`moe_fence` (`moe_gate_dispatch(cmd)` fix; defer 35.1/36.5/37.3 vs
  sync 37.7/37.8/38.7 ms 48-gen; prompt 144.7 ms; exact, 24-gen exact,
  poll-off exact). mHC fusion tried/reverted (0.0164 vs 0.0160/0.0151
  ms/stage). `docs/MUSE_LAYER_OFFLOAD.md`; M6 2.109 / `round105_handoff.md`.
- Round 106 Qwen4 GPU-decided MoE + deferred GDN/QSA-ffn: `moe_select`
  (256-thread top-8 + lane-0 softmax/DLD/CPU-LRU cache, 64-word meta),
  `moe_cache_copy` (arena->cache uvec4; 7.0-7.25 GB/s = PCIe ceiling),
  meta-driven `gemv_iq_gateup_dev`/`gemv_iq_down8_dev`/
  `gemv_iq_extra_batch_dev`/`moe_reduce_mix_dev` (`gen_dev_moe.py`);
  `router_dev`, `moe_meta`, device cache state, 8-slot ring; `gdn_layer_gpu`
  and `qsa_ffn_moe_gpu` deferred; syncs/token ~51 -> ~13. 48-gen 33.7/34.3
  vs host r105 35.5/35.9 ms; greedy ids exact (8/24/48-gen), logits drift
  2-3e-6 (GPU exp vs CPU expf; ws <= 1.49e-8); `INF_QWEN4_HOST_MOE=1` keeps
  bit-exact r105. `docs/MUSE_LAYER_OFFLOAD.md`; M6 2.110 /
  `round106_handoff.md`.
- Round 107 Qwen4 QSA attention on GPU + one wait per token: `qsa_prep`
  (RoPE/norm/pool/history), `qsa_select` (dense <=2051 cells; sparse top-512
  pools), `qsa_attend` (16-head GQA -> `qsa_attn`), `wo` reads `qsa_attn`;
  `qsa_layer_gpu` whole QSA layer deferred; `write_residual_deferred` +
  `ple_pipe_deferred` -> only `finish_head` waits. QSA f32 K/V 40 KB/token
  (660 MiB at ctx 16384; cache auto 90 -> 76 slots; ctx 32768 -> 59 slots);
  `INF_QWEN4_HOST_QSA=1`/ctx>32768 -> r106 host attention. 48-gen 32.3/32.4
  vs 34.0/34.2 ms r106 default; greedy ids exact (8/24/48-gen; gpu==host 48);
  logits +4e-6/+1e-6/0; `qsa_gpu_bench` dense 6e-8 / sparse 2100-cell 2.8e-7.
  `docs/MUSE_LAYER_OFFLOAD.md`; M6 2.111 / `round107_handoff.md`.
- Rounds 108-111: QSA K/V history f16 (340 MiB @16k, cache 83) then q8_0
  (200 MiB @16k / 400 @32k, cache 87/82; `INF_QWEN4_QSA_KV=f16` near-lossless);
  GQA-shared 2-WG attention kernel correct (<=3.7e-7) but slower -> env
  opt-in; 2058-token sparse end-to-end (host f32 127.3 s/96.5 ms, GPU q8
  60.5 s/35.5 ms, f16 62.6 s/37.4 ms, GQA 64.9 s/39.8 ms; identical greedy
  ids; raw logits 0.1-0.5 apart from long-prefix sensitivity); Qwen4 `Q4SN`
  full-state snapshots (GDN conv/delta, PLE hist, QSA K/V 0..pos + pooled +
  raw ring, tokens) + Session prefix reuse (identical prompt 17/17, turn2
  13/40, long-prefix 64/90; ~40 ms save/~15 ms restore; ~67 MiB short prefix).
  `docs/MUSE_LAYER_OFFLOAD.md`; M6 2.112-2.115 / `round108..111_handoff.md`.

- Round 112: femto-mini-1.0_26B (`inkling2_loop`) CPU reference phase 1.
  New GGUF quant type PTQ1_0 (143), Inkling2 config + prism Hadamard folding
  (193 folded weights, per-weight blocks 32/256/1024, inverse token_embd),
  tokenizer `inkling2` + `ignore_merges`, full f32 reference (24 layers, loop
  core x3 = 48 slots, rel-bias/sink/clip/tau attention, shortconv, depth mix,
  control MLPs, sigmoid MoE + route_scale 8 + SiTU, softcap 30/unpad 200058).
  Validated vs locally patched llama.cpp master 70138320 oracle: prompt1 8/8
  and "Hello" 16/16 greedy ids exact; first-step logits r=0.99997, top-20
  20/20. CPU only (~4.3 s/token); no Vulkan/serve/bench/vision yet.
  `docs/MUSE_LAYER_OFFLOAD.md`; M6 2.116 / `round112_handoff.md`
  (`round112_femto.md`, `femto_oracle.md`).
   - The flow's fast/missing split records the reusable capability pattern and
  the genuine gaps now closed for Muse (`flow`: gaps none). The vertical `muse_cpu.rs` is the
  current per-arch implementation before shared runtime extraction; a future
  recipe should reuse the attention/GQA/KV/snapshot/schedule blocks and add
  vision/DFlash2 as new capabilities.
- Same-window CPU results vs llama: short prompt 1.27 s (round 70 window
  1.84 s llama), decode ~1.14-1.23x slower; p2 prompt now **3.91-4.12 s** vs
  same-window b13565 llama **4.06-4.07 s** = **~1.00x parity** (round 78
  1.20x, round 77 loaded 1.65-2.2x, round 70 2.5-2.7x). Ids exact on
  p2/short; 5-prompt text parity 4/5 vs b13565 (short = known b13565 anomaly;
  tiled matches llama on `primes`, many did not); tiled-vs-many logits drift
  up to 0.53 from ~5e-6 matrix rounding amplified over 52 layers. Serve
  reuse regression (round 79): completion first 4.13 s -> repeat 2.95 s
  (cached 6); chat 153-tok first 13.47 s -> repeat 3.09 s (cached 153) ->
  follow-up 178/153 cached 5.07 s; identical outputs. Prompt-lookup p2
  16-gen 2.40 s gen; DFlash p2 16-gen 2.49 s gen, wall 10.8 vs 11.7 s.
  Round 80 quiet re-measure: warm prompt median 4108.9 ms vs llama 4087.0 ms
  (1.005x; cold first run 24.6 s after idle). Serve `--spec` verified (DFlash
  p2 6.43/6.08 s; prompt-lookup p2 6.73/2.40 s cached 55); serve image
  multi-turn 26.72 -> 3.08 -> 5.16 s outputs match round 76;
  `dflash_long_ring_smoke` base 2049 (ring wrap) deterministic. Q4_K×Q8_K K/V
  kernel implemented but opt-in (`INF_MUSE_Q4K_Q8K=1`) because it flips
  `primes` away from llama; default f32 K/V keeps 4/5 parity. Residual
  Round 81: Muse block-major `q1b[b][t][256]` cut p2 prompt to 3.42 s vs
  same-window llama 4.09 s (1.19x faster; short 1.18 vs 1.69); DFlash gen
  2.03 s, prompt-lookup 2.35 s; base greedy decode remains slower (~430 vs
  ~340 ms/step). qwen35moe grouped MoE fixed/default-on: p2 prompt 1.92-1.97 s
  vs llama 2.07 s (1.05x), gen 0.66 vs 2.63 s (4.0x), total 1.79x; ids exact.
  Qwen3-30B-A3B 5.6x prompt / 5.2x decode vs llama. Qwen4-35B-A3B has no
  forward engine yet (`docs/QWEN4_BRINGUP_PLAN.md`). Optional levers: fusion
  polish, DFlash reuse/adaptive-k/compressed weights, pool error as Session
  Err, semantic long-context run, Vulkan Muse; Qwen4 bring-up 4-7 rounds.

## 5. Rules for adding work

1. **New model, existing blocks/formats**: add a recipe + tensor role map +
   oracle ids. No engine/kernel copy.
2. **New quant format**: one format entry in the dequant/table layer +
   generated/pushed GEMV/GEMM variants; register a `ModuleCard` with formats.
   All models gain it; do not add a per-arch format branch.
3. **New block type** (e.g. QSA selection/sparse attention, Mamba): one module
   with CPU reference + oracle test + kernels; register its capability and
   state needs; recipes pick it up.
4. **New optimisation** (grouped experts, staging overlap, CPU-share,
   macro-chunk): attach to the capability/service, not to an arch file; the
   planner should select it wherever the feature vector matches.
5. **Keep the hot path specialised**: fusion lives inside modules/kernels;
   the recipe/registry is static and resolved once into a plan. Never trade a
   fused fast path for generic dispatch.
6. **Fallback + oracle first**: new primitives may start CPU/generic and
   report `partial`; promote to `fast` only with measured numbers.

## 6. Sequence (from round 67 onward)

1. **Generic grouped IQ MoE + layer-major macro-chunk** (in progress next):
   port `moe.rs` grouping pattern to qwen35moe, add IQ2_S `ty=1`; then add
   IQ1_M/IQ2_XXS/IQ2_XS grouped kernels for qwen4. Measure qwen35moe read
   (target â‰¤ ~2.1 s; then staging/arena next) and qwen3-30B unchanged.
2. **Extract the shared runtime** (weight store/placement, expert cache +
   staging, KV/state stores, batched/layer-major scheduler) out of
   `qwen35moe.rs`/`moe.rs`; port one arch at a time, delete duplicated loops.
3. **Recipes on the runtime**: express qwen3/qwen3moe/ERNIE/qwen35/qwen35moe
   as first recipes; add mHC/PLE/GDN/QSA/MoE blocks and make qwen4exp the
   first *new* recipe, validated block-by-block against the reference
   (`S:\tandem.cpp\src\models\qwen4exp.cpp` + llama b13413 qwen4 output).
4. **Scheduler/perf**: host arena/direct streaming, CPU-share, grouped expert
   waves, batched BF16/indexer attention, autotune, MTP.

Success metric for modularisation: adding a new architecture with existing
blocks/formats costs a recipe + oracle, and its flow shows only genuinely new
capabilities as gaps.

