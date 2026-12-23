# Round 117 handoff — P7 prior art verified + Qwen4 headless prefill

Follow-up to round 116 (`a631284`). Two deliverables: (1) deep-read verification
of the three highest-value P7 clusters against the actual repos (three tracked
reports; lists corrected); (2) a small code win from finding #1 — non-final
prompt tokens skip the Qwen4 248k head/readback.

## 1. Qwen4 headless prefill (code)

- **Change:** `Qwen4Cpu::prefill` calls `step_inner(t, false)` for non-final
  prompt tokens; those skip the final mHC/lm_head combine + 248,320-logit read
  + device->host readback and its per-token host wait. Since the next token
  writes host-mapped staging buffers (`res_host`, `ple.emb`) and snapshots read
  device state, `Qwen4Gpu::wait_deferred()` (`device_wait_idle`) drains the
  deferred queue at the start of the next step / before snapshot/restore.
  `prefill_with_snapshots` uses the same path and drains before any checkpoint;
  `step`/`decode_token` unchanged (head always on). Own code; idea from the
  scan (Citron/Talus prefill observation), no external code copied.
- **A/B on the same window (RX 6600M, q8, ctx 1024/4096, greedy):**

| Test | Before | After | Delta |
|---|---:|---:|---:|
| 512-token prompt (`--ids-file`, ctx 1024) | 14786.8 ms | 13539.6 ms | **−1247 ms (−8.4 %)** |
| 2058-token prompt (ctx 4096) | 62357.6 ms | 57198.4 ms | **−5159 ms (−8.3 %)** |
| 8-gen output after 512 prompt | ` Paris. The capital of France is Paris` | identical | — |
| 2-gen output after 2058 prompt | ` The capital` | identical | — |
| Decode step (512 / 2058) | 28.7 / 36.3 ms | 28.8 / 36.3 ms | unchanged |

- **Serve regression (ctx 1024, real template, q8):** turn1 1488 ms; repeat
  identical 28/28 `cached_tokens=28` 294 ms; turn-2 35/53 `cached_tokens=35`
  893 ms; content `"The capital of France is **Paris**."` /
  `"The capital of Germany is **Berlin**."` unchanged. Snapshot save/restore
  logs show unchanged paths.
- **Tests:** `cargo test --release --workspace` → engine 60 passed + 13 ignored,
  gguf 10, model 3, serve 6, tokenizer 4 (unchanged, green).
- Baseline binary copied to `target\release\inferdna2_base.exe` for A/B
  (ignored); ids fixtures under `tools/ref/scan_work/` (ignored).

## 2. Deep-read verification reports (P7 clusters)

Three subagents fetched the repos (pins in reports), read source/docs, and wrote
tracked reports. Clones live under `tools/ref/scan_work/` (ignored). No code
copied; no BUSL project used. All list claims checked; corrections applied to
`PRIOR_ART.md` §6 and model/plan docs.

- **[scan_qwen4_prefill_spec.md](scan_qwen4_prefill_spec.md)** (Citron/Citri,
  PolyStrata/Strata, Strix, Talus, Radiance):
  - Citron is now **Citri** (`kazuho/citri-qwen4-rx7900xtx`, MIT, commit
    `001f2f50`): Vulkan Qwen4 on RDNA3 `gfx1100`, **DFlash2 default-on** with an
    0.8 GB drafter (Q8 272 MiB + 242.5 MiB selector tables; 5 layers, block 8,
    2048 ring, selector rank 256/top-16, taps at blocks 20/24/28/32/36). The
    list's "deferred-commit drafting" is actually `commit(count, defer:true)`
    folding accepted-prefix restore into the next target submit (`c4465db`) —
    a verifier scheduling trick, not draftless. `--looped` = three-pass quality
    adapter; `--langfix` = token table. 2,036-token prompt 0.55 s vs 1.70 s.
    WMMA matrix paths not transferable; non-matrix `qwen4_sparse_tiles` geometry
    (8 query heads/KV head, 16 cells × 16 residues, ~8 KiB LDS) and Q8 head
    layout (68 vs our 72 words) are applicable.
  - PolyStrata QSA prefill verified: tiled FP32 scorer (32 rows × 64 pools) +
    4-pass radix top-k, bit-for-bit; RDNA1 RX 5700 XT 8 GB indexer+top-k
    104.3→30.4 s and prompt 462.6→589.5 tok/s (+27.4 %) at 157,755 tokens;
    gfx103x 32/128/16/8 tiling +15 % at 128K on RX 6900 XT (no RDNA2 Qwen4 run).
    BasinKV, Looped Qwen4 (three-pass quality adapter, ~1.8× prefill) and
    `--stage-ring/--stage-next` overlap noted.
  - Strix "QSA FP32 strip budgets" = key-chunk byte budget (16 query rows ×
    64-key strips; BF16 pool clamp(strips/64,1,4), FP32 half; 35 KiB LDS / 241
    VGPR). "Wave32 DPP zero-spill prefill attention" = DPP reductions +
    VGPR/occupancy policy + 4-row union-tiled attend (compile-covered only).
  - Talus "Prompt-Split" is Loop4-HC looped prompt/generation depth split (prompt
    runs every pass; slower than stock) — **not** prefill batching.
  - Radiance `libr2d` covers gfx1032 (wave32 VALU, no matrix cores, no bf16,
    64 KiB LDS, no async global→LDS) but QSA kernels are libr4d/libhalo and no
    RDNA2 Qwen4 run exists; `docs/QSA.md` is the best QSA spec (exactness bound
    2051; 8-row union tiling; R9700 2.81→1.59 ms at 10K, exact-to-rounding, "no
    faster within 0.5 %" served).
- **[scan_magnitude_llama.md](scan_magnitude_llama.md)** (Magnitude + upstream
  llama.cpp):
  - Magnitude is one monorepo `magnitudedev/magnitude` (Apache-2.0, latest tag
    0.3.51); Seismic is kernel language/compiler/runtime; backends CPU/Metal/
    CUDA/**Vulkan**; tiers VRAM→RAM→file (`O_DIRECT`); installer caveat stands.
    Prefetch = measured interest ledger (front-ring ahead rows, token/bigram/
    span routing history 16 MiB, cross-layer co-activation `P(e_{L+1}|e_L)`
    top-16) + economic gate `saving = p·s_demand − w_net`, admit iff
    `p ≥ w_net/s_demand`; waste/telemetry; gate-ahead hints legacy/unwired.
    Auto-tune = per-kernel search in separate process before load, 60 s budget,
    device/driver/toolchain/shape keyed. KV slabs + expert bank share a granule
    pool; retained prefixes yield; context fallback largest pow2 ≥32K. Prefix
    cache = path-keyed tree, shared rows, 2048-token checkpoints, worth
    `saved_tokens·(hits+1)/(lookups+2)`. Vulkan real (Vulkan 1.3, 32 KiB LDS,
    `VK_EXT_memory_budget`, integer dot), **not tested on gfx1032**.
  - llama.cpp: pinned `70138320` vs master `8fc6620` (2026-12-23) = **20
    commits, 0 behind**; no femto/prism/HRX/prefix/MoE-cache change after pin.
    `--moe-cache-fit` (dry-run fitter, 64 MiB guard band, CUDA-only in-graph
    ops; Vulkan PRs #34984 open), shared-prefix slots PR #32358 (merged 12-17;
    donor sharing, wait only if ≥256 tokens saved, global `server_prompt_cache`
    `--cache-ram`/`--cache-disk`), `GGML_HRX` default **OFF** (TinyStories/
    F32–BF16 experimental; #35134 open), `am17an` fork branches stale.
    Upstream femto/prism unchanged (no `weight_block_sizes`/`attn_rel`/inkling
    whitelist; PTQ1_0 CPU+SYCL only).
- **[scan_femto_prior.md](scan_femto_prior.md)** (PrismML fork, Arcan, Maya,
  BitNet):
  - `PrismML-Eng/llama.cpp` (`prism`, MIT, `d9963a7`): **Vulkan PTQ1_0 shaders
    exist** (`mul_mat_vec_ptq1_0.comp` f32/f16; `mul_mat_vecq_ptq1_0.comp` q8_1
    integer dot gated on `VK_KHR_shader_integer_dot_product`; on AMD `k<2048`
    stays f32 → gate_up 2304 eligible, down 1152 f32; `CG=3` RDNA2 claim, no
    RDNA2 numbers). Backends CPU/CUDA/HIP(generic)/Vulkan/SYCL/Metal. PTQ1_0 =
    type 143, same 28-B block/element map as our oracle; PQ2_0=142. Fork has
    **no Inkling arch, no weight blocks, no 32-wide FWHT (64..8192 only), sign
    widths fail 1152 % block_size** → cannot load femto; still useful as shader
    design/format reference. Our own shaders + a **32-wide FWHT** (`ffn_down`
    block 32) are the phase-2 start.
  - Arcan (MIT, RDNA3 HIP Inkling-2-Mini v0.36): same architecture semantics
    (48 visits, 4 loop streams rank 64, 40 sliding + 8 global, constants) but
    only dense Q8_0/BF16 + experts {Q8_0,Q5_K,IQ4_NL,NVFP4}, **no PTQ1_0/prism**
    → un-folded GGUFs only; transferable: 2-stage Q2→Q8 LM head bit-exact
    (0.633→0.207 ms), 40/8 KV layout, per-visit fusion. Project Maya `maya-ik2`
    (CUDA+HIP, no Vulkan; no PTQ1_0/prism) independently agrees on semantics;
    `src/qwen4moe/` not read (`LicenseRef-Maya-Attribution-1.0`). BitNet
    TL1/TL2 = CPU LUTs for 2-bit I2_S, low relevance.

## 3. Docs updated

- `docs/PRIOR_ART.md` §6 rewritten with verified facts + round-117 report links,
  corrected list claims, headless-prefill note.
- `docs/MODELS/qwen4.md` (headless prefill table/A-B/serve; verified spec/DFlash2
  decision; source map), `docs/MODELS/femto.md` (phase-2 pre-study section),
  `docs/STATUS.md` (milestone 117, performance, next steps), `docs/OPERATIONS.md`
  (timings), `docs/IMPLEMENTATION_PLAN.md` (P1/P2/P7 verified status),
  `README.md` (rounds 1–117), `tools/ref/README.md`, `docs/HISTORY/ROUNDS.md`,
  `tools/ref/engine_list_scan.md` (verified-follow-up banner),
  `tools/ref/femto_oracle.md` (PrismML Vulkan/backends verified).
- `check_links.py --all`: 36 files, 0 problems.

## Files changed

- code: `crates/inferdna2-engine/src/qwen4_cpu.rs` (headless prefill +
  `sync_gpu_before_host`/`step_inner`), `crates/inferdna2-engine/src/qwen4_gpu.rs`
  (`wait_deferred`).
- new reports: `tools/ref/scan_qwen4_prefill_spec.md` (350 lines),
  `tools/ref/scan_magnitude_llama.md` (95), `tools/ref/scan_femto_prior.md`
  (303), `tools/ref/round117_handoff.md`.
- docs list above.

## Next

1. Qwen4 batched prefill (B=8..32 on existing 16-token GEMMs; BF16 GEMM missing)
   + grouped token-expert loads; then row-oriented QSA attention / tiled-radix
   select; MTP first (DFlash2 only if ≥0.3 GiB free at ctx 4096).
2. Magnitude-style prefetch offline replay (2–4 d) before wiring; multi-track
   prefix experiment; `/metrics`+`/slots`.
3. femto phase 2: port Vulkan PTQ1_0 GEMV pair + 32-wide FWHT, golden blocks vs
   `femto_cpu`.
4. Read-only open: verify list/scan claims against actual gfx1032 where no
   measurements exist (all external perf claims are self-reported).
