def rw(p, pairs):
    s = open(p, encoding='utf-8').read()
    for old, new in pairs:
        assert old in s, f'{p}: anchor not found: {old[:110]!r}'
        s = s.replace(old, new, 1)
    open(p, 'w', encoding='utf-8', newline='').write(s)


def rbetween(p, start, end, new):
    s = open(p, encoding='utf-8').read()
    i = s.index(start)
    j = s.index(end, i + len(start))
    open(p, 'w', encoding='utf-8', newline='').write(s[:i] + new + s[j:])


# ------------------------------------------------------------------ README
rw('README.md', [
    ('and femto-mini-1.0_26B (`inkling2_loop`, CPU reference). See',
     'and femto-mini-1.0_26B (`inkling2_loop`, CPU reference + GPU forward prototype). See'),
    ('| Qwen3-30B-A3B | `models\\Qwen3-30B-A3B-IQ3_XXS.gguf` (11.38 GiB, profile auto-load) | Vulkan MoE streaming | Mature; ~33 ms/step; 26–28 tok/s 64-gen |',
     '| Qwen3-30B-A3B | `models\\Qwen3-30B-A3B-IQ3_XXS.gguf` (11.38 GiB, profile auto-load) | Vulkan MoE streaming | Mature; ~33 ms/step; 26–28 tok/s 64-gen; `--expert-cache-mib 6144`/auto-fit −3–4 %/step (r130) |'),
    ('| Qwen4-35B-A3B (`qwen4exp`) | `S:\\qwen4\\qwen4-35b-iq3\\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` (2 shards, 34.7 GiB) | Vulkan dense/MoE/QSA/GDN/PLE/head | Mature; **~32.5–33 ms/step** 48-gen, prompt ~284 ms, prefix reuse |',
     '| Qwen4-35B-A3B (`qwen4exp`) | `S:\\qwen4\\qwen4-35b-iq3\\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` (2 shards, 34.7 GiB) | Vulkan dense/MoE/QSA/GDN/PLE/head | Mature; **~32.5–33 ms/step** 48-gen, prompt ~284 ms, prefix reuse; `INF_QWEN4_BATCH=1` prefill −7–8 % (r130) |'),
    ('| femto-mini-1.0_26B (`inkling2_loop`) | `S:\\qwen4\\femto-mini-1.0_26B.gguf` (5.76 GiB) | CPU reference (`FemtoCpu`) | Phase 1: loads/runs & matches oracle ids; ~4.25 s/tok; no Vulkan/serve yet |',
     '| femto-mini-1.0_26B (`inkling2_loop`) | `S:\\qwen4\\femto-mini-1.0_26B.gguf` (5.76 GiB) | CPU reference (`FemtoCpu`) + GPU forward prototype (`FemtoGpuForward`, not wired) | Phase 1 oracle ids; ~4.25 s/tok CPU; GPU prototype ~287 ms/tok (5.0× in-run CPU; expert-upload bound; r130); no serve yet |'),
    ('- **Qwen4:** `INF_QWEN4_QSA_KV=f16` (near-lossless K/V history) vs default q8;\n  `INF_QWEN4_CACHE_SLOTS`, `INF_QWEN4_HOST_QSA=1` / `INF_QWEN4_HOST_MOE=1`\n  fallbacks; `INF_SNAP_DEBUG=1` for prefix-reuse snapshots.',
     '- **Qwen4:** `INF_QWEN4_QSA_KV=f16` (near-lossless K/V history) vs default q8;\n  `INF_QWEN4_CACHE_SLOTS`, `INF_QWEN4_HOST_QSA=1` / `INF_QWEN4_HOST_MOE=1`\n  fallbacks; `INF_QWEN4_BATCH=1` layer-major B=16 prefill (round 130,\n  default off; GDN qkv/ssm_out batched; 2058 −7.8 %, 4096 −7.1 %);\n  `INF_SNAP_DEBUG=1` for prefix-reuse snapshots.'),
    ('- **Defaults:** `--kv q8`; `--ctx 16384` (MoE/Qwen4) / `4096` (dense/Muse);',
     '- **Qwen3-30B cache:** `--expert-cache-mib 6144` gives 69–70 slots/layer and\n  −3–4 % decode step vs default 5632/65 (round 130; identical ids);\n  `INF_MOE_CACHE_FIT=1` auto-fits to the device budget (opt-in, default off;\n  leaves little free VRAM); load-time tradeoff documented in OPERATIONS.\n- **Defaults:** `--kv q8`; `--ctx 16384` (MoE/Qwen4) / `4096` (dense/Muse);'),
    ('| Qwen3-30B-A3B IQ3_XXS | ~33 ms/step (30 tok/s 8-gen; 26–28 tok/s 64-gen) | p2 70–160 tok/s prefill with profile; expert misses ≈ PCIe-bound |',
     '| Qwen3-30B-A3B IQ3_XXS | ~33 ms/step; **30.4 ms/step / 14.6 misses/tok** at 128-gen with 6144 MiB cache (r130; 31.3/18.9 at 5632) | p2 70–160 tok/s prefill with profile; expert misses ≈ PCIe-bound |'),
    ('| Qwen4-35B-A3B IQ3_XXS | **32.5–33 ms/step** 48-gen (q8 K/V; f16 ~32.8–32.9) | prompt ~284 ms; 2058-tok: 32.7 ms/step, prefill 52.6 s (r122 split-K QSA; 60.5 s pre-r117; host QSA: 96.5 ms / 127.3 s); 4096-tok ctx8192: 30.2 ms/ste',
     '| Qwen4-35B-A3B IQ3_XXS | **32.5–33 ms/step** 48-gen (q8 K/V; f16 ~32.8–32.9) | prompt ~284 ms; 2058-tok: 32.7 ms/step, prefill 52.6 s (r122 split-K QSA; 60.5 s pre-r117; host QSA: 96.5 ms / 127.3 s); 4096-tok ctx8192: 30.2 ms/ste; **r130 `INF_QWEN4_BATCH=1`: 2058 46.6 s, 4096 96.6 s (−7.8/−7.1 %)**'),
    ('| femto-mini-1.0_26B PTQ1_0 | ~4.25 s/token warm CPU (16 threads) | prompt1 5 tok ~14.5 s warm, ~125 s cold (5.76 GiB read); reference only |',
     '| femto-mini-1.0_26B PTQ1_0 | ~4.25 s/token warm CPU (16 threads; in-run 1.44 s/token); **GPU forward prototype ~287 ms/token** (ctx 32, 5.0× in-run CPU; expert-upload bound; r130, not wired) | prompt1 5 tok ~14.5 s warm, ~125 s cold (5.76 GiB read); reference/prototype only |'),
])

# ------------------------------------------------------------------ OPERATIONS
rw('docs/OPERATIONS.md', [
    ('- `--expert-cache-mib <n>` — Qwen3-family MoE VRAM expert-cache budget\n  (default 5632, auto-capped to fit; qwen35moe uses `INF_Q35MOE_CACHE_MB`,\n  default 4096).',
     '- `--expert-cache-mib <n>` — Qwen3-family MoE VRAM expert-cache budget\n  (default 5632, auto-capped to fit; qwen35moe uses `INF_Q35MOE_CACHE_MB`,\n  default 4096). **Round-130 tuning (Qwen3-30B IQ3_XXS):** 6144 MiB fits\n  69–70 slots/layer (vs 65 at 5632) and gives 36.2→34.8 ms/step at 24-gen\n  (40.9→36.0 misses/tok) and 31.3→30.4 ms/step at 128-gen (18.9→14.6\n  misses/tok), identical greedy ids; exact slot count depends on the live\n  budget (6144→69–70). Load time is ~0.4–0.9 s higher and very short runs can\n  be net slower in wall time; sustained decode/serve reuse benefits. Protect/\n  preload/prefill-scoring changes gave no gain (protect `slots/8` optimal;\n  full preload best). `INF_MOE_CACHE_FIT=1` raises the request to the current\n  budget fit (≤ one slot/expert) automatically — **opt-in, default off**\n  (untested on Q4_K_M/ERNIE; leaves little free VRAM under pressure).'),
    ('  `INF_MOE_ROUTE_TRACE=<path>` writes JSONL per-(token,layer) expert routes\n  (experts/hit/resident; round 126; default off, behavior unchanged).',
     '  `INF_MOE_ROUTE_TRACE=<path>` writes JSONL per-(token,layer) expert routes\n  (experts/hit/resident; round 126; default off, behavior unchanged).\n  `INF_MOE_CACHE_FIT=1` auto-fits the expert cache to the device budget\n  (round 130; opt-in, default off; `0/off/false/no` disables).'),
    ('- `INF_QWEN4_CACHE_SLOTS <n>` — explicit expert-cache slots (overrides the\n  format/ctx auto-reserve; too high may make QSA state allocation fail →\n  host QSA fallback).',
     '- `INF_QWEN4_CACHE_SLOTS <n>` — explicit expert-cache slots (overrides the\n  format/ctx auto-reserve; too high may make QSA state allocation fail →\n  host QSA fallback).\n- `INF_QWEN4_BATCH=1` — round-130 layer-major batched prefill (B=16,\n  remainder m<B same path; default **off**; `0`/unset = token path). Batches\n  GDN `attn_qkv_gate` + `ssm_out` over rows in one ring command buffer per\n  layer/chunk with per-row mHC/beta_alpha/conv/delta/router/routed-MoE/combine;\n  QSA layers + PLE stay per row; snapshots clamp chunks to boundaries and\n  match token output. Greedy A/B identical: 32 ids 1,127.7→1,062.7 ms\n  (−5.8 %); 2058 50,600.1→46,631.7 ms (**−7.8 %** prefill, wall 62.15→58.02 s);\n  4096 ctx8192 103,975.5→96,628.3 ms (**−7.1 %**, wall 116.03→108.03 s);\n  decode unchanged. Requires GPU MoE+QSA+PLE, single PLE layer, `!trace`,\n  fits ctx; otherwise silently token path. `INF_QWEN4_BATCH_DEBUG=1` logs the\n  eligibility check.'),
])

# ------------------------------------------------------------------ qwen3
rw('docs/MODELS/qwen3.md', [
    ('- **30B expert cache:** default `--expert-cache-mib 5632`, auto-fitted to the VRAM budget; 36–37 slots/layer on this card for Q4_K_M (1.17 MiB slots); IQ3_XXS auto-fit landed at **46 slots/layer** (2208 slots × 1.79 MiB ',
     '- **30B expert cache:** default `--expert-cache-mib 5632`, auto-fitted to the VRAM budget; 36–37 slots/layer on this card for Q4_K_M (1.17 MiB slots); IQ3_XXS auto-fit landed at **46 slots/layer** (2208 slots × 1.79 MiB '),
    ('- **Decode is expert-miss upload bound** (~6.9 GB/s PCIe), not FFN compute:',
     '- **Round-130 cache tuning (IQ3_XXS, 29-token prompt, greedy):** cache capacity is the lever; protect/preload/prefill-scoring policy changes are not. `--expert-cache-mib 6144` fits **69–70 slots/layer** (65 at 5632; 70 is the ceiling, 71 fails) and gives 24-gen **36.20→34.75 ms/step** (40.87→36.00 misses/tok, hit 89.4→90.6 %) and 128-gen **31.30→30.4 ms/step** (18.90→14.64 misses/tok, hit 95.1→96.2 %), identical ids on all recommended-config runs; total upload 5245→4112 MB. `INF_MOE_CACHE_FIT=1` auto-fits to the device budget (opt-in, default off; leaves only 0.02–0.07 GiB free and overshoots in load attempts; untested on Q4_K_M/ERNIE). Load wall is ~0.4–0.9 s higher, so short one-shot runs can be wall-slower; sustained decode/serve wins. `INF_MOE_PROTECT` default `slots/8` optimal; `INF_MOE_PRELOAD=0`/partial preload cut decode misses slightly but cost prefill/upload; CPU-share unsupported for IQ3 experts. Near-tie greedy drift can occur with different slot layouts (5/43 128-gen runs in non-recommended configs; recommended configs matched). Report `tools/ref/scan_work/tune13/REPORT.md`.\n- **Decode is expert-miss upload bound** (~6.9 GB/s PCIe), not FFN compute:'),
])

# ------------------------------------------------------------------ qwen4
rbetween('docs/MODELS/qwen4.md',
         '- **Batched prefill (round 129 primitive only; e2e not wired):**',
         '- **QSA GPU limit**:',
         '''- **Batched prefill (round 130 e2e, default off):** `INF_QWEN4_BATCH=1` enables a layer-major B=16 path (`Qwen4Cpu::prefill`/`prefill_with_snapshots`; `=0`/unset = token path; eligibility needs GPU MoE+QSA+PLE, single PLE layer, `!trace`, fits ctx; else silently token path). Per chunk: initial residuals staged in `batch_res[16]`, one ring command buffer per layer; **GDN layers** batch `attn_qkv_gate` (hidden→12288) and `ssm_out` (4096→hidden) over rows via `record_batch_proj` (round-129 `batch_x`/`batch_o`), with per-row mHC/`beta_alpha`/`q35_conv`/`q4_delta_gnorm`/router/routed-MoE/combine; **QSA layers** and the **PLE layer** stay per row (`ple_embedding`+`ple_pipe` host syncs); final row of the final chunk skips its MoE combine so `finish_head` matches the token path. Snapshots clamp chunks to `snap_after` boundaries and match token output; remainder `m<16` uses the same path; scratch is non-stateful. Greedy A/B (identical outputs): 32 ids 1,127.7→1,062.7 ms (−5.8 %); **2058 50,600.1→46,631.7 ms (−7.8 %; 40.7→44.1 tok/s; wall 62.15→58.02 s)**; **4096 ctx8192 103,975.5→96,628.3 ms (−7.1 %; wall 116.03→108.03 s)**; decode unchanged. Batched mHC was tried and **reverted**: correct but +15.7 % at 2058 (62.4 vs 53.5 s) due to 32 KB per-row copies/barriers and low-occupancy down GEMM. Not batched yet: mHC (40×2), QSA 5 projections+wo (10), router F32, shared expert, `beta_alpha`; routed MoE/QSA attention per row; grouped MoE/async per-row MoE. Next slice: QSA projections + true batched mHC norm/lo/mixed + router/shared expert (est. +10–20 % more; target 12–20 s needs grouped MoE). Default stays off pending that; report [qwen4_batch_e2e_r130.md](../../tools/ref/qwen4_batch_e2e_r130.md) (round-129 primitive: `batch_gemm`/`batch_project`, hybrid 1.36× fair m=16, [qwen4_batch_prefill_r129.md](../../tools/ref/qwen4_batch_prefill_r129.md)).
- **No prompt batching (token path)**: prefill is still the default token-by-token path; round 117 removed the per-token head/readback for non-final prompt tokens and round 122 added split-K QSA attention (2058 tokens = 52.6 s; 4096 = 110.4 s; 8000 = **213.3 s** / 32.2 ms; rows default on r128).
'''),
rw('docs/MODELS/qwen4.md', [
    ('- **Tests.** `cargo test --release --workspace` (round 129: engine **61 passed + 20 ignored**, gguf 10, model 3, serve **54**, tokenizer 7; **135 passed total**).',
     '- **Tests.** `cargo test --release --workspace` (round 130: engine **61 passed + 23 ignored**, gguf 10, model 3, serve **55**, tokenizer 7; **136 passed / 23 ignored**; the extra ignored are femto GPU tests).'),
    ('| 2058-token prompt, ctx 4096 | prefill **52.6 s** (r122 split QSA; 56.9 s split-off, 60.5 s pre-r117), decode **32.7 ms/step** (36.7 split-off) | 62.6 s, 37.4 ms/step | 127.3 s, 96.5 ms/step |',
     '| 2058-token prompt, ctx 4096 | prefill **52.6 s** (r122 split QSA; 56.9 s split-off, 60.5 s pre-r117); **r130 batch 46.6 s** (token 50.6, −7.8 %), decode **32.7 ms/step** (batch 29.0) | 62.6 s, 37.4 ms/step | 127.3 s, 96.5 ms/step |'),
    ('| 4096-token prompt, ctx 8192 | prefill **104.8 s** (r128 rows on; 109.2 s rows-off; r125 110.4 s), decode **30.2 ms/step** (31.4 rows-off) | — (not measured) | — (not measured) |',
     '| 4096-token prompt, ctx 8192 | prefill **104.8 s** (r128 rows on; 109.2 s rows-off; r125 110.4 s); **r130 batch 96.6 s** (token 104.0, −7.1 %), decode **30.2 ms/step** (batch 29.0) | — (not measured) | — (not measured) |'),
])

# ------------------------------------------------------------------ femto
rw('docs/MODELS/femto.md', [
    ('# femto-mini-1.0_26B (`inkling2_loop`) — Inkling-2 looped MoE: CPU reference',
     '# femto-mini-1.0_26B (`inkling2_loop`) — Inkling-2 looped MoE: CPU reference + GPU forward prototype'),
    ('| Backend | **CPU reference engine** (`FemtoCpu` f32 token-by-token with threaded matvecs; `Runner::FemtoCpu`); standalone **Vulkan PTQ1_0 GEMV + 32-wide FWHT** kernels validated on gfx1032 (round 126, not wired); no expert cache/serve yet |',
     '| Backend | **CPU reference engine** (`FemtoCpu` f32 token-by-token with threaded matvecs; `Runner::FemtoCpu`); **GPU forward prototype** `FemtoGpuForward` (round 130, not wired to Runner/serve; ~287 ms/tok at ctx 32, 5× in-run CPU; expert-slice upload bound) |'),
    ('| Status | Phase-1 reference, validated against a locally patched llama.cpp oracle: greedy ids exact prompt1 **8/8**, "Hello" **16/16**, chat start exact; first-step logits r=0.99997. No serve/bench/calibrate, no vision, no Inkling parser |',
     '| Status | Phase-1 reference, validated against a locally patched llama.cpp oracle: greedy ids exact prompt1 **8/8**, "Hello" **16/16**, chat start exact; first-step logits r=0.99997. **Round-130 GPU forward prototype matches CPU logits/argmax/greedy** (worst max_abs 4.86e-5, r=1.0; 5× CPU in-run) but is not wired. No serve/bench/calibrate, no vision, no Inkling parser |'),
    ('- **Arcan / Maya confirm semantics, not formats:**',
     '''- **Round-130 GPU forward prototype (validated, not wired):** `FemtoGpuForward` in `femto_gpu.rs` (+12 `shaders/femto_*.comp`) runs a complete token forward on gfx1032: embedding (Q3_K dequant + inverse FWHT + norm) → prelude → loop core ×3 (depth mix, loop-control MLPs, shortconv, GQA attention with relative bias/sink/clips/SWA, output gate, folded output proj, post-conv, router top-8) → postlude → MoE (8 expert PTQ1_0 GEMV + SiTU + FWHT32 fold, weighted accumulate) → depth mix → output norm + folded 200058-row Q3_K head + softcap. All 48 slot visits run on GPU; per-slot K/V history + shortconv state live in device buffers; only the 16-word router result is read back; 8 routed expert slices (13.9 MB) streamed from mmap per visit; dense Q3_K/F32/BF16 (826 MB) uploaded once into 3 offset-addressed buffers + 12 cached fold/sign buffers. **Validation** (`gpu_femto_forward_matches_cpu`, prompt "The capital of France is" + 3 greedy steps): full 200058 post-softcap logits vs CPU worst max_abs **4.86e-5**, max_rel 1.8e-6, Pearson r=1.00000000; argmax equal every step; greedy ids `[152717, 13, 68014]` = oracle-validated CPU greedy; `reset()` first-token logits bit-exact. **Bench:** CPU 1442 ms/tok vs GPU **287 ms/tok (~5.0×)**; bench mean ~294–344 ms (269–389 range, ctx 32). Trace: 0.0–0.1 ms record, 0.5–0.9 phase-1, 0.4–0.5 router readback, **4.5–6.5 ms expert-slice upload (dominant)**, 0.6 phase-2. Ops validated vs CPU: RMSNorm 3.8e-6/7.2e-7, clip Q/R/K bit-exact (V 3.6e-7), shortconv 4.8e-7/7.2e-7 + state bit-exact, depth mix 5.4e-7, attention 2.4e-7, SiTU 6.0e-7, gate 6.0e-8, softcap 1.3e-6, router ids exact/weights 1.2e-7, gemv_f32 2.7e-6, gemv_bf16 1.4e-6, Q3_K GEMV 4.1e-6 (head 1.1e-6), embedding row+inverse FWHT bit-exact, control MLP 3.3e-6. 7 ignored `femto_gpu::tests` pass (`--ignored --nocapture`, 15 s; `INF_FEMTO_GPU_TRACE=1` prints trace). **Not wired**: no Runner/serve/snapshots, no batched prefill, no "Hello" 16/16 oracle run, K/V capacity fixed at open (25 MB at ctx 64), full-attention tile caps pos+1 ≤ 4096; expert upload dominates (~280 ms/tok now, ~40–60 ms projected with a cache/pool). Logs `r130_femto_all.log`, `r130_femto_fwd_bench.log`.
- **Arcan / Maya confirm semantics, not formats:**'''),
])
rbetween('docs/MODELS/femto.md',
         '- **CPU reference engine only**: standalone Vulkan PTQ1_0 GEMV + FWHT kernels exist/validate (round 126) but the forward is **not wired**;',
         '- **Snapshots**:',
         '''- **GPU forward prototype not wired**: `FemtoGpuForward` (round 130) runs the full token forward on GPU and matches CPU logits/argmax/greedy, but it is **not wired into `Runner`/serve/snapshots/bench**; no batched prefill; no expert cache/pool — per-visit expert-slice upload (4.5–6.5 ms/layer) dominates (~287 ms/tok vs 1.44 s/tok in-run CPU; CPU reference ~4.25 s/tok default 16 threads is still the usable path for exact oracle runs). K/V capacity fixed at open (25 MB at ctx 64); full-attention shared tile caps `pos+1 ≤ 4096`; no "Hello" 16/16 oracle run yet. Next: expert-slice cache/pool (projected ~40–60 ms/tok), batched visit scheduling, Runner/serve wiring, oracle gate.
''')

print('round 130 docs part 1 updated')
