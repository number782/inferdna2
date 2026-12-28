# inferdna2 — a Vulkan inference engine for the RX 6600 XT / 6600M

A single-device, low-level Vulkan compute inference engine for GGUF LLMs on an
8 GiB RDNA2 card (`gfx1032`), written in Rust with `ash` raw Vulkan bindings.
It is an engineering-first engine: custom kernels for the RX 6600 family,
GGUF-compatible quantization, expert streaming for MoE models, and a
measured, documented performance story on one machine (Ryzen 7 5700X + RX
6600M 8 GiB + 96 GB RAM, Windows/Adrenalin).

**Status: M0–M5 functionally complete; optimization rounds 1–131 done; docs restructured (goal 6).** It runs
Qwen3 dense/MoE, ERNIE-4.5-MoE, Qwen35 dense/MoE, Muse-Glimmer-1.5-30B (text +
vision + DFlash2/prompt-lookup speculation), Qwen4-35B-A3B (GDN/QSA/mHC/PLE/MoE
on GPU) and femto-mini-1.0_26B (`inkling2_loop`, CPU reference + GPU forward prototype). See
[docs/STATUS.md](docs/STATUS.md) for the canonical current state.

## Models at a glance

| Family | Local model (this machine) | Backend | Status |
|---|---|---|---|
| Qwen3 dense | `models\Qwen3-0.6B-Q4_K_M.gguf` (0.37 GiB) | Vulkan | Mature; ~210–240 tok/s decode; serve ~0.1 s/turn |
| Qwen3-30B-A3B | `models\Qwen3-30B-A3B-IQ3_XXS.gguf` (11.38 GiB, profile auto-load) | Vulkan MoE streaming | Mature; ~33 ms/step; 26–28 tok/s 64-gen; **default `--expert-cache-mib 6144` since r132** (r133 128-gen validated: IQ3 31.3 ms/step, misses −18.2 %, upload −17.4 %, ids identical; Q4_K_M 41.1 ms, misses −12.8 %, ids identical; Q4 64-gen flips at 41 slots → use 5632 if exact old long output needed) |
| ERNIE-4.5-21B-A3B | `S:\qwen4\ERNIE-4.5-21B-A3B-Thinking-UD-IQ3_XXS.gguf` (not currently on disk) | Vulkan MoE streaming | Supported/tested round 23; ~18.7 tok/s |
| Qwen35 dense | `S:\qwen4\Qwen3.5-4B-UD-Q5_K_XL.gguf` (3.08 GiB) | Vulkan hybrid, CPU fallback | Mature; **r136: decode 18.2–18.5 ms/step (54–55 tok/s; −25 % vs r134; tg8 beats/ties llama 54–55 t/s, llama still 2–5 % faster on tg16/64/128)**; **int8-dot prefill pp5 43 ms, pp16 50 ms (beats llama 82), pp64 276 ms, pp512 1.76 s**; llama b13413 pp5/pp64/pp512 27/110/600 ms; exact P1 8/P2 16; longer P1 near-tie drift (`INF_Q35_GEMM_FAST=0` exact) |
| Qwen35-MoE | `S:\qwen4\Cyber-Tiel-Coder-35B-A3B-MTP-UD-IQ3_XXS.gguf` (12.67 GiB) | Vulkan hybrid MoE | Mature; ~39 ms/step (25.7 tok/s); MTP wired; **r134 batched-MTP opt-in tested net slower** (P1 +3.7 %, P2 +22.7 %, P3 −7.1 %; aggregate +7.6 %) → default sequential MTP unchanged; k-adaptation/resident-MTP/catch-up patch saved (`qwen35_mtp_r134.md`) |
| Muse-Glimmer-1.5-30B | `S:\qwen4\Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_XXS.gguf` (10.42 GiB) + DFlash2 draft + `mmproj` | CPU AVX2 + Vulkan layer offload (`--ngl`), **GPU verify default ON since r134** (auto gate + near-tie fallback), GPU prefill opt-in; **r133 packed Q4_K DFlash draft (2.5 GiB RAM)** | Mature; ~230–250 ms/step, DFlash2/prompt-lookup, vision, serve; **r134 verify default: p2 DFlash n16 gen 1960→1749 ms (−10.8 %), verify 1413→1206 ms (−14.7 %), 19/19 sweep exact**; short prompts (<32 ctx) stay CPU baseline; packed draft draft −22 %/16-gen −8.2 %; prefill gate m≤16 |
| Qwen4-35B-A3B (`qwen4exp`) | **standard `c:\llm\Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf`** (2 shards, 47.5 GiB) · IQ3_XXS oracle `S:\qwen4\qwen4-35b-iq3\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` (34.7 GiB) | Vulkan dense/MoE/QSA/GDN/PLE/head | **Q6_K_XL standard — default `-Mode auto`: fast ≤8192 ctx / chat above.** **fast** (short prompts): host f32 QSA + CPU-share MoE (admit=4 decode / admit=12 prompt phase) + int8-dot Q8_0 head + **Q4HS host-QSA snapshots**, **20.9–21.9 cold / 26.1–26.3 repeat / 25.8–26.0 warm64 / 22.9 at 128-gen @37** (p61 repeat 0 ms cached=61; Germany→Berlin, France→"Paris…Spain…Madrid…" coherent; `-FastQsa q8` 17.8–18.7 France matches llama, CPU-Q8K noise flips Germany); prefill p61 ~2.8–3.3 s, **p257 13.93 s** (15.15 at admit=4), p617 **37.7 s** (admit=16; 40.4 at admit=12) — **use chat for prompts >~150 tokens**; **chat**: GPU QSA+GPU MoE+Q8 PLE+snapshots+head int8, **18.1 tok/s @41 slots** (36: 17.7; `-HeadQ6`: 38 = 17.4, 41 = 17.8; Q6_K int8 head −117.5 MiB; auto 32 16.8; p61 cold 3.15 s / repeat 0 ms; q8 branches match llama; exact repeats), batch prefill **p257 12.97 s** (**11.57 s hybrid** at 41) / **p617 30.6 s** (**27.63 s hybrid** at 38); 38–41 slots via staging reuse + QSA keys sized to ctx + BATCH_M=15; GPU QSA covers **ctx ≤131072** (65k: 800 MiB, 24 slots; 131k: 1600 MiB, 20 quiet / 16 safe slots; >131k host f32 fallback; >32k kernel bench shows near-tie pool swaps from f32 indexer accumulation (attention 2.8e-4 at pos 33000, within tolerance) — e2e long positions not exercised; ctx131072 compact serve with 20 slots: 14.2 t/s short decode, p61_repeat 0 ms cached=61). Ms: dev MoE PCIe cache fill ≈28 ms/token (NODMA 28.8 vs 57.0), MoE compute ~6 ms, non-MoE 23 ms; **prefill p257 13.24 s = DMA 8.07 s (61 %)** + MoE compute 1.76 s + batched non-MoE 3.41 s. vs llama MTP 20.8–24.5 / no-MTP 16.4–17.3; cold p617 30.6 s vs 3.73 s; MTP host reference+`mtpcheck` merged (GPU draft/verify pending; needs expert-grouped CPU MoE). See [qwen4.md](docs/MODELS/qwen4.md), [standard report](tools/ref/qwen4_q6xl_standard_report.md) |
| femto-mini-1.0_26B (`inkling2_loop`) | `S:\qwen4\femto-mini-1.0_26B.gguf` (5.76 GiB) | CPU reference (`FemtoCpu`) + **GPU engine default for run/chat/serve since r133** (`--femto-cpu`/`INF_FEMTO_GPU=0` = CPU reference; Vulkan/alloc fallback); fused 8-expert MoE + resident expert preload | Oracle ids; **r136: Hello16 18.1 t/s (55 ms/tok, 830 ms), prompt1 8-gen 18.1 t/s (387 ms), 64-gen 17.9 t/s (3.51 s)** at ctx64/128 — all 3072 expert slices resident (preload ~1.2 s at open, two <4 GiB buffers), exact ids; default ctx4096 falls back to 10–13 t/s (f32 K/V leaves no room for full preload); `--femto-cpu` CPU ref; snapshots replay (cached 0) |

Each family has a focused page under [docs/MODELS/](docs/MODELS/) with
architecture, exact commands, performance, memory, correctness/oracle notes
and limitations. Histories and round-by-round engineering logs are in
[docs/HISTORY/](docs/HISTORY/).

## Quick start

```powershell
cargo build --release                     # glslang is vendored in tools/glslang (or on PATH)
.\target\release\inferdna2.exe info       # device, queues, features, memory heaps
.\target\release\inferdna2.exe gguf models\Qwen3-0.6B-Q4_K_M.gguf
.\target\release\inferdna2.exe tok  models\Qwen3-0.6B-Q4_K_M.gguf "Hello, world!"

# generation (greedy by default; --raw = no chat template)
.\target\release\inferdna2.exe run models\Qwen3-0.6B-Q4_K_M.gguf --prompt "What is 2+2?" --max-new 32
.\target\release\inferdna2.exe run models\Qwen3-30B-A3B-IQ3_XXS.gguf --prompt "The capital of France is" --raw --max-new 16 --token-ids

# interactive chat / benchmark / calibration
.\target\release\inferdna2.exe chat models\Qwen3-0.6B-Q4_K_M.gguf --max-new 128
.\target\release\inferdna2.exe bench models\Qwen3-30B-A3B-IQ3_XXS.gguf --runs 1 --max-new 8 --json
.\target\release\inferdna2.exe calibrate models\Qwen3-30B-A3B-IQ3_XXS.gguf --max-new 8

# OpenAI-compatible server
.\target\release\inferdna2.exe serve models\Qwen3-30B-A3B-IQ3_XXS.gguf --port 8080
# GET /health, /v1/models, /slots, /metrics; POST /v1/chat/completions, /v1/completions (SSE streaming)
```

`inferdna2 --help` lists every flag; [docs/OPERATIONS.md](docs/OPERATIONS.md)
is the full command/serving/environment reference (defaults, model-specific
options, env vars, troubleshooting). Highlights:

- **Model flags:** `--ctx`, `--kv q8|f16|q4`, `--chunk`, `--moe-chunk`,
  `--expert-cache-mib`, `--yarn-*`, `--profile`, `--cpu-share`, `--ngl`,
  `--spec off|prompt|draft|auto|mtp`, `--draft`, `--spec-k`, `--mmproj`, `--image`.
 - **Qwen4:** `INF_QWEN4_QSA_KV=f16` (near-lossless K/V history) vs default q8;
  `INF_QWEN4_CACHE_SLOTS`, `INF_QWEN4_HOST_QSA=1` / `INF_QWEN4_HOST_MOE=1`
  fallbacks; `INF_QWEN4_HEAD_Q6=1` re-quantizes the Q8_0 output head to
  Q6_K (515→398 MiB, −117.5 MiB; greedy ids identical on Germany/France;
  +3.5–6.5 s load; intended 38-slot headroom, fit unverified under current
  external VRAM pressure); `INF_QWEN4_BATCH` layer-major B=16 prefill (round 130; **round
  132 default ON for prompt chunks ≥24 tokens**, `=0` off, `=1` forces;
  `INF_QWEN4_BATCH_DEBUG=1` logs policy; short <24 stays token path; 2058
  50.6→46.3 s quiet −7.8 %, 4096 104.0→96.6 s −7.1 % r130; 4096 default-on
  r133 96.95 s; snapshot/default serve PASS). **Round-133 QSA fast path**
  (automatic inside batch prefill; log `[qwen4-batch] QSA fast path: ...`):
  device-local per-row `qsa_in` block (5 O slots) + per-row prep/attention-
  output descriptor sets, attention writes `batch_x` rows for batched `wo`,
  per-row BF16 GEMV projections, batched `wq`→`batch_o`→`qsa_in` copy burst,
  per-row combine reading `batch_o`; old loop fallback. Clean A/B: 2058
  45.04→41.54 s / 45.18→41.63 s (**−7.8 %**, identical `The capital`), 4096
  96.95→86.90 s (**−10.3 %**, `is Paris`), 32 ids `[11751,13]` same; snapshots
  PASS (cached 62/62 etc). **Batch CPU MoE (default-on since round 20)**:
  `INF_QWEN4_BATCH_CPU_MOE=0` restores GPU batch; runs routed Q6_K experts on the CPU pool
  (grouped per unique expert, weight-row reuse; shared stays GPU); `auto` is
  on when cache slots ≤ 12; experts read from the GGUF mmap by default
  (`INF_QWEN4_BATCH_CPU_MOE_MMAP=0` → arena, mmap ~10–18 % faster). 8 slots
  p61 prompt 3.43 s vs 8.58 s GPU (2.5×), 16-gen 8.3 vs 6.4 t/s, ids exact
  vs arena; **p257 9.78 s / p617 22.38 s at 36 slots** (GPU batch
  13.26 / 38.56 s), greedy ids match, 128-gen decode 17.0 t/s.
  `INF_QWEN4_BATCH_HYBRID=1` row-splits GDN MoE (odd rows CPU, even rows GPU
  cache, overlapped; QSA all-GPU): **p257 12.97→11.81 s (38 slots) / 11.57 s
  (41)**, **p617 30.6→27.63 s (38)**, p61 at 38 3.05 s; still not 8–10 s /
  20 s. **38–41 slots (round 18)**: staging-buffer reuse + QSA keys sized to
  ctx + `BATCH_M=15` + optional `-HeadQ6` (Q6_K int8 head, −117.5 MiB, ids
  identical on Germany/France) give **41 slots at ~7.0 GiB free = 18.1 t/s**
  (Q8 int8 head) or 17.8 (Q6 int8), and 38 slots at ~6.2 GiB free = 17.4.
  Not implemented/closed: cache slots >90 blocked by
  hard u32 4 GiB−1 MiB offset cap (clamp 90; needs u64/segmented offsets);
  grouped/async MoE per-row (≈660k dispatches at 2058; needs multi-row router/
  union cache plan/grouped GEMMs); mHC multi-row down kernel; Qwen4 MTP/DFlash2
  (blk.40 464 MiB 41st layer + batched verify, no local oracle → research
  backlog); `INF_SNAP_DEBUG=1` for prefix snapshots.
- **Qwen3-30B cache:** **default `--expert-cache-mib 6144` since round 132**
  (CLI + serve; r133 128-gen validated): IQ3_XXS 69 slots 31.3 ms/step,
  misses 18.90→15.46 (−18.2 %), upload 5245→4332 MB (−17.4 %), 128/128 ids
  identical to r130 baseline; Q4_K_M 42 slots 41.1 ms/step (AI 43.3→41.1,
  −5.1 %), misses 43.24→37.72 (−12.8 %), upload 18.8→16.7 GB (−11.3 %),
  128/128 identical; clean Q4 decode 42–46 ms/step (r132 142–813 ms was
  IO/co-tenant confounded). **Near-tie verdict:** 24-gen 11/11 identical; Q4
  64-gen at 41 slots flips at tokens 61–63 for 5/5 runs (`due to Rayleigh
  scattering` → `due to the scattering of`); 128-gen IQ3 p2 67/68-slot
  layouts flip at 124/36; layout-deterministic and coherent, not corruption.
  If long greedy output must match old 5632, pass `--expert-cache-mib 5632`
  (65/40 slots matched every prompt/length). `INF_MOE_CACHE_FIT=1` stays
  opt-in (6144 reaches same slots with fewer failed allocs; fit only adds
  1–3 failed allocs); `=0/off/false/no` disables. Reports
  `qwen3_cache_r133.md`, `qwen3_cache_r132.md`.
- **femto GPU (rounds 131–136):** since round 133 **GPU is the default** for
  `run`/`chat`/serve (`FemtoCpu::open_default_gpu`); `--femto-cpu` or
  `INF_FEMTO_GPU=0` selects the CPU reference; Vulkan/alloc failure logs and
  falls back to CPU. LRU expert-slice cache `INF_FEMTO_GPU_EXPERT_MB` (default
  min(free−384 MiB, 3072 MiB) → **1849 slots/3071 MiB** here; 0 ⇒ min 8; alloc
  failure halves+retries, exercised live). **Round-133 upload overlap:**
  double-buffered HOST_CACHED staging (2 persistent mapped buffers, chunked
  4 MiB, split >3 MiB), transfer-queue async chunk k while host copies k+1,
  parallel host memcpy (default 4 threads; `INF_FEMTO_GPU_UPLOAD_THREADS`,
  `_CHUNK_KB`, `_SPLIT_MIN_KB`, `_PIPE=0`, `_TRACE=1`). Clean sequential A/B
  (Hello16, ctx64, exact ids): gen **144.8/144.5 → 120.9/121.0 ms/tok
  (−16.3 %)**; prompt1 148.0 ms/tok gen (exact 8/8); default ctx4096 Hello4
  141.2 ms/tok (exact). **GPU serve replay fix:** inkling2 without state
  snapshots forces full replay (`cached_tokens=0`); repeated identical
  requests deterministic (raw Inkling tokens, no parser). 7/7 ignored GPU
  tests pass serialized (`--test-threads=1`; parallel opens OOM). Trace
  `INF_FEMTO_GPU_TRACE=1`; snapshots disabled on GPU (replay); token-stage
  trace: emb 0.24, layers 137.5 (sub1 54.5 incl merged phase2+phase1, upload
  72.7), out+head 5.24, read 0.99 ms/fwd (warm ~100–104 ms/fwd high-hit);
  cold 758 ms/fwd (upload 678 = S: disk). **r134 64-gen/pool validation:** 64-gen @3072 5771–5905 ms, 217 evictions, ids identical 3×; @3584 (2157 slots) 0 evictions, 5960 ms, same ids (no speed gain); 3840/4096 alloc-fail (`vkAllocateMemory 800232 type=3`); keep 3072, 4096 unsafe (`femto_gpu_r134.md`).
  **Round-136 fast path (18 t/s):** fused 8-expert MoE (`femto_ptq_gemv8`/`femto_situ8`/`femto_sum8`: 5 dispatches/visit vs 40+40 barriers; bit-identical trit decode/sum order) + two-buffer resident expert pool (`EXPERT_POOL_SPLIT=2048`, each <4 GiB; the >4 GiB bug is the device `maxStorageBufferRange=2^32−1`, not VRAM) + **full preload of all 3072 slices at open** (5103 MiB in 2 buffers, preload 1.17–1.30 s warm) when `ctx ≤ 128` and free ≥ ~6144 MiB; pread file-read upload path; host-visible logits + persistent readback staging (read 1.0→0.1 ms; fixes the 800232 `type=3` host allocation). Clean A/B medians: Hello16 ctx64 1647.5→**824.8 ms** (19.4 t/s total / 18.1 CLI, 55–56 ms/step), prompt1 8-gen 755.1→**387.1 ms** (20.7 t/s total), 64-gen ctx128 5630.2→**3508.6 ms** (18.2 t/s total / 17.9 CLI, 55.7 ms/step); prompt 175→55 ms (Hello16), 769→275 ms (64-gen); preload adds ~1.2 s at open (Hello16 wall 3.12→3.32 s; 64-gen wall 7.84→6.13 s); all ids exact. **Fallbacks:** `INF_FEMTO_GPU_PRELOAD=loop|0`, `INF_FEMTO_GPU_EXPERT_MB` (5120 tested; >4 GiB requires two-buffer split), auto guard skips full preload if headroom <1 GiB; default **ctx4096** auto has free 5013 MiB → falls back to 3072 pool/no preload: Hello16 1583 ms (10.1 t/s), 64-gen 4869 ms (13.1 t/s); `PRELOAD=loop` at ctx4096: 13.3 / 15.5 t/s. 7/7 ignored GPU tests pass serialized (46 s), workspace 203 passed/26 ignored. Report `r136_femto_report.md`.
- **Qwen35 dense GPU (round 136):** decode **24.5→18.2–18.5 ms/step** (54.0–55.2 t/s; **−25 %**): **int8-dot GEMV** for all 4 quant types (`gemv_i8_{q5k,q4k,q6k,q8_0}`; 16 rows/128-thread WG; x quantized **per-16** to int8 in LDS with exact f32 sums; packed weights decoded on the fly + `dotPacked4x8AccSatEXT`; `INF_Q35_INT8` default ON, `=0` f32 fallback, `INF_Q35_INT8_MASK` ablation) + **fused residual-add-into-RMSNorm** (`q35_rmsnorm_add.comp`; 2 add kernels + 2 barriers/layer removed; `INF_Q35_ADDNORM=0` restores; bitwise identical) + `q35_delta` pass-1 store removal (8→6 MB/layer) + FP32 GEMV `gemv_q5k_r4`/`gemv_q6k_r2` fallback; `INF_Q35_PROF`/`INF_Q35_ABLATE`/`INF_Q35_GEMV_R4` env-gated. **Int8-dot prefill** (`gemm_i8_{q5k,q6k,q4k,q8_0}`; q8 per-32 X + exact f32 sums; 16 tok ×128 rows/WG; `BATCH_MAX` 16→64; `INF_Q35_GEMM_FAST=0` old f32 kernels, `INF_Q35_GEMM_ONLY=` debug): pp5 **115→43.3 ms**, pp16 **130→50.5 ms (1.62× faster than llama 82)**, pp64 **595→276 ms**, pp512 **4832→1763 ms (2.74×; 290 t/s)**. **Same-window llama b13413 Vulkan:** tg8 54.2–54.7 / tg16 55.7–56.1 / tg64 56.9 / tg128 57.1 t/s (17.5–18.4 ms/step), pp5 27.5 / pp16 81.8 / pp64 109.8 / pp512 600 ms → **tg8 we beat/ tie llama; tg16/64/128 we are 0.25–1.0 ms behind (54–55 vs 56–57 t/s); pp16 beats llama; pp5/pp64/pp512 still trail (1.6× / 2.5× / 2.9×)**. **Exactness:** default P1 8-gen `[11751,13,198,32,13,2912,198,33]` and P2 16-gen exact; P1 16/64/128 diverge at lone near-tie token 11 due to int8 prefill drift (base `…198,15666,25…` vs `…271,248068…`); **`INF_Q35_GEMM_FAST=0` + int8 GEMV: P1 64/128 exact at 18.3 ms/step** (prompt slower 4.8 s); `INF_Q35_INT8=0`: exact baseline ids 23.4 ms/step; P2 64 diverges at token 37 (int8 GEMV drift); logit drift rms 0.06 / top-1 ≤0.09. No MTP tensors in this GGUF. Reports `r136_qwen35_report.md`, `r136_qwen35_gemm_report.md`, `r136_qwen35_int8_report.md`.
- **Muse GPU verify/prefill + packed draft (rounds 131–134):**
  **Round-134 verify is default ON** (`INF_MUSE_GPU_VERIFY` unset → on;
  `0/off/false/no/empty` → CPU baseline, allocation-free). Auto gate: GPU
  verify only for chunks `start >= 32` by default; explicit `=1` forces all
  chunks; `INF_MUSE_GPU_VERIFY_MIN_CTX` overrides. Near-tie fallback: margin
  threshold **0.5** (`INF_MUSE_GPU_VERIFY_MARGIN`, 0 disables) with a
  rollback-journal replay on the CPU-baseline path (plain same-chunk replay
  was measured insufficient). r134: 19/19 sweep exact incl. r131 short-DFlash
  case (`…11698…`); p2 DFlash n16 off 1960.4/1413 ms → default **1748.5/1206
  ms (−10.8 % gen, −14.7 % verify)**, ids identical; forced `=1` exact (1
  fallback, verify2 CPU==GPU maxdiff 0.0); short prompts stay CPU baseline.
  `INF_MUSE_GPU_PREFILL=1` prompt chunks **m≤16 by default**
  (`INF_MUSE_GPU_PREFILL_MAX` 1..64); back-to-back r132 p2 verify
  1916→1351 ms, 16-gen 2729→2163 ms, 14/14 ids identical; prompt-lookup
  2927→2391 ms; short prefill −17.4 %; p2 55-tok stays CPU. **Packed Q4_K
  DFlash draft (r133, automatic):** 2.5 GiB RAM vs ~11; draft 778.6→604.7 ms
  (−22 %), 16-gen 2168→1990 ms (−8.2 %); root A/B base 2177.4 → new
  1789.2/1765.8 ms, 14/14 ids identical. GEMM variants aligned/n32/m8/LDS
  parity-clean but slower/noise → r131 kernel kept. Draft-on-GPU blocked by
  VRAM (1.75 GB > free ~1.2 GB); chunk attention ~30 ms. Reports
  `muse_verify_r134.md`, `muse_gpu_r133.md`.
- **Defaults:** `--kv q8`; `--ctx 16384` (MoE/Qwen4) / `4096` (dense/Muse);
  greedy for `run`/`bench`/`calibrate`, temperature 0.7 / top-p 0.8 for
  `chat`/`serve`; YaRN auto-enabled only when `--ctx` exceeds native context;
  femto GPU default (`--femto-cpu` / `INF_FEMTO_GPU=0` = CPU reference);
  Qwen4 batch default ON for prompts ≥24 tokens (`INF_QWEN4_BATCH=0` off);
  Qwen3 author cache 6144 MiB.

## Serving (short version)

`inferdna2 serve <model.gguf> [--host 127.0.0.1 --port 8080 --ctx N --mmproj … --draft …]`
exposes `GET /health`, `GET /v1/models`, `POST /v1/chat/completions`,
`POST /v1/completions`, diagnostics `GET /slots` (prefix-snapshot pool and
request counters, JSON) and `GET /metrics` (Prometheus text), SSE streaming,
`logprobs`/`top_logprobs` (non-streaming and **streaming since round 132** for
chat and completions baseline path; `logprobs: N` for completions; streaming
entries one per generated token, identical to non-stream),
`response_format: {"type":"json_object"}` constrained JSON-object decoding and
`response_format: {"type":"json_schema"}` schema-constrained decoding for a
documented subset (r129/132/133/134; **r134 adds object/array `anyOf`/`oneOf`/
`allOf`** (union machine; oneOf only when branches provably disjoint; object/
array merge of required/additionalProperties/min-max properties/items),
**regex `\p{...}`/`\P{...}`** (general categories, scripts, binary props,
Unicode 16 via cached regex-syntax), **`\b`/`\B`**, and fixes `not` on object/
array + sibling allOf+anyOf/oneOf to clear 400; `pattern`, `format`,
`multipleOf`, scalar `uniqueItems`, `not` literal exclusion, leading-whitespace
cap 32 bytes; lookaround/backrefs stay 400 with documented blockers; byte/NFA
grammar + token mask; streaming; order-preserving; schema-constrained, no
general JSON Schema; live 54/54 + 16/16 checks),
sampling (`temperature`, `top_p`, `top_k`, `min_p`, penalties, `seed`, `stop`,
`stop_token_ids`, `echo` on completions incl. **prompt-position logprobs (r134)**: `echo:true`+`logprobs`/`top_logprobs` now 200 with prompt entries — first prompt token null, prompt j≥1 exact log-softmax from a token-by-token replay pass; generated logprobs self-consistent with that pass (greedy tokens/top-1 equal to normal prefill; max Δ 0.036 Qwen3 / 0.002 Qwen4; cost ~10× batched prefill)), `n` choices 1..=8
(**streaming since round 133**: per-choice indexed chunks, each own finish,
final `choices:[]` usage chunk + `[DONE]`; n=1 path unchanged; invalid n 400),
`logit_bias` (round 127), `usage` with `cached_tokens`, GGUF Jinja chat
templates (`enable_thinking`), OpenAI `tools` /
`tool_choice` pass-through with `<tool_call>` parsing into `message.tool_calls`
+ tool-result round-trips (**round-131 incremental streaming tools**: prose
deltas as generated, JSON name/start chunk + argument fragments at
argument/top-level close, XML calls at block close; round-129 prose around
`<tool_call>` kept as `content`; **round-133 `tool_choice` enforcement**:
`required`/named enforced via up to 3 attempts with a directive + validation
(Qwen3 JSON + Qwen4 XML, non-stream + stream; failure 500 or SSE error +
`[DONE]`; `auto`/`none` unchanged)), and Muse vision
`image_url` (data/file/local; no HTTP fetch). It is a
**single-flight worker** (one request at a time) with no auth, no
general JSON Schema beyond the documented subset (streaming tool calls are
incremental since round 131: JSON args at argument/top-level close, XML at
block close) and no batching; one model per process. Qwen3/30B/Qwen35/Muse
reuse prompt prefixes automatically; Qwen4 does so via full-state snapshots
since round 111 and a multi-track self-keyed snapshot pool since round 118
(identical prompts get 100% reuse; switching tracks restores each). Assistant
token-id history (round 131; `INF_TOKEN_HISTORY=0` disables) splices exact
generated content ids when the template renders assistant history verbatim;
canonical generations show delta 0 (Qwen4 43→43, Qwen3 21→21; r133 tool turns
ON==OFF cached 245/308), but a forced non-canonical Qwen4 turn (`logit_bias`
`"is"`×24 → 24 ids vs 12 re-encoded) gave **cached 36→59 (+23), new 33→22,
identical output** (round 132 demo). **Round-133 tool-call history:** Qwen4
effort-off tool-call turns (prose+XML) recorded/replayed via PUA sentinel
(answers/calls identical ON/OFF; tool sanitize overrides 1/2). **Round-134
think turns:** Qwen3/Qwen3-MoE thinking turns now record/replay full raw turn
ids incl. hidden reasoning (runtime-gated by `think_template_compatible`;
Qwen3 live ON cached 168 vs OFF 22; edited/unmatched → canonical fallback);
Qwen4 high-effort and Qwen3.5 remain excluded with template evidence
(`serve_r134.md`). Full details and
caveats: [docs/OPERATIONS.md](docs/OPERATIONS.md) and
[docs/STATUS.md](docs/STATUS.md).

## Current performance snapshot

Same-machine measurements (RX 6600M 8 GiB, desktop loaded; treat as ±5–10 %,
see the model pages and history for exact windows/conditions):

| Workload | Decode | Prompt / notes |
|---|---|---|
| Qwen3-0.6B Q4_K_M | ~210–240 tok/s | ~1.1 s cold load; serve 17-tok + 8-gen ≈ 0.1 s |
| Qwen3-30B-A3B IQ3_XXS | ~33 ms/step; **128-gen: 31.3 ms/step, misses 18.90→15.46 (−18.2 %), upload −17.4 %, 128/128 ids identical** at 6144/69 slots; Q4_K_M 41.1 ms, misses −12.8 %, ids identical 128/128 (Q4 64-gen flips at 41 slots) | p2 70–160 tok/s prefill with profile; expert misses ≈ PCIe-bound |
| ERNIE-4.5-21B-A3B IQ3_XXS | ~18.7 tok/s | 42 tok/s prefill |
| Qwen35-4B Q5_K_XL | **18.2–18.5 ms/step (54–55 tok/s)** r136; llama b13413 Vulkan tg8 54.2–54.7 / tg16 55.7–56.1 / tg64 56.9 / tg128 57.1 t/s (we beat/tie tg8, trail 0.25–1.0 ms on tg16/64/128) | **r136 int8 GEMM: pp5 43 ms, pp16 50 ms (llama 82 — faster), pp64 276 ms, pp512 1.76 s** (llama 27/82/110/600 ms; trail on pp5/pp64/pp512); exact P1 8/P2 16, `INF_Q35_GEMM_FAST=0` restores exact long P1 |
| Qwen35-MoE 35B-A3B IQ3_XXS | 39.0 ms/step (25.7 tok/s) | prompt ~304 ms short; MTP wired (r134 batched-MTP opt-in negative: aggregate +7.6 % slower; default sequential); p2 16-gen ~2.63 s vs llama 4.71 s |
| Muse-Glimmer-1.5-30B IQ3_XXS | 230–250 ms/step (short 8-gen 233.7 ms) | prompt ~1.2 s warm short / ~3.4 s p2; DFlash2 k14 14/14; **r134 verify default: p2 n16 gen 1960→1749 ms, verify 1413→1206 ms (−14.7 %), 19/19 exact; r133 packed draft 2.5 GiB RAM (−22 % draft, −8.2 % 16-gen)**; prefill gate m≤16 |
| Qwen4-35B-A3B IQ3_XXS | **32.5–33 ms/step** 48-gen (q8 K/V; f16 ~32.8–32.9) | prompt ~284 ms; 2058-tok: 52.6 s prefill / 32.7 ms/step (r122 split-K); **r130 batch: 46.6 s; r133 default batch + QSA fast path: 45.0→41.5 s (−7.8 %)**, 4096 96.9→**86.9 s (−10.3 %)**, snapshots PASS, identical greedy; 8000 213.3 s / 32.2 ms; 16000 451.8 s / 34.5 ms; 32000 1026.5 s / 41.2 ms |
| femto-mini-1.0_26B PTQ1_0 | ~4.25 s/token warm CPU (16 threads); **GPU default; r136: Hello16 18.1 t/s (55 ms/tok, 0.83 s), prompt1 8-gen 18.1 t/s (0.39 s), 64-gen 64 tok 17.9 t/s (3.51 s)** at ctx64/128 with all-3072-slice preload (1.2 s at open); exact ids; preload fallback/ctx4096 10–13 t/s; `--femto-cpu` CPU ref | prompt Hello ~55 ms / prompt1 ~275 ms (preload full); 64-gen 3.51 s vs base 5.63 s; fallback ctx4096 no-preload Hello16 1.58 s / 64-gen 4.87 s |

## Documentation

Everything is indexed in **[docs/INDEX.md](docs/INDEX.md)**. The short map:

- **[docs/STATUS.md](docs/STATUS.md)** — canonical current state: model matrix,
  capabilities, performance, known limitations, next steps. *Read this first.*
- **[docs/OPERATIONS.md](docs/OPERATIONS.md)** — build, CLI, serving API,
  model flags, environment variables, troubleshooting.
- **[docs/MODELS/](docs/MODELS/)** — [qwen3](docs/MODELS/qwen3.md),
  [qwen35](docs/MODELS/qwen35.md), [qwen4](docs/MODELS/qwen4.md),
  [muse](docs/MODELS/muse.md), [femto](docs/MODELS/femto.md).
- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** — engine design: Vulkan
  layer, expert cache/scheduler, KV/attention, kernels/quantization, server,
  performance model; **[docs/DECISIONS.md](docs/DECISIONS.md)** — compact ADR
  table (details in [docs/HISTORY/ADR_LOG.md](docs/HISTORY/ADR_LOG.md)).
- **[docs/ENGINE_FLOW.md](docs/ENGINE_FLOW.md)** — the feature → capability →
  reusable-module model and how to add a new architecture.
- **[docs/REQUIREMENTS.md](docs/REQUIREMENTS.md)** — agreed requirements,
  hardware facts, budgets, acceptance targets.
- **[docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md)** — milestone
  status, current roadmap/next actions, risks, validation methodology.
- **[docs/PRIOR_ART.md](docs/PRIOR_ART.md)** — survey of related engines and
  research, what was borrowed/rejected.
- **[docs/HISTORY/](docs/HISTORY/)** — archived round logs (rounds 1–112:
  [ROUNDS.md](docs/HISTORY/ROUNDS.md) index, M6/Muse/Qwen4 details, validation
  logs, milestone reports, old plans and README). Historical, not current.
- **`tools/ref/round*_handoff.md`** — per-round handoff notes (the most
  detailed engineering record for rounds 80–112); `tools/ref/investigate_*.md`
  — research reports (femto-mini, KV-cache compression).

## Repository layout

- `crates/inferdna2-{gguf,tokenizer,model,vulkan,kernels,engine,serve,cli}` —
  library and binary crates (`inf-gguf`/`inf-*` are the older crate names for
  the GGUF/tokenizer/model layer; see `Cargo.toml`).
- `shaders/*.comp` — GLSL compute kernels, compiled to SPIR-V by the build
  script with vendored glslang.
- `models/` — local small models/test fixtures (untracked); Qwen4/Muse/femto
  models live under `S:\qwen4` (untracked).
- `docs/` — current docs + `docs/HISTORY/` archive; `tools/ref/` — handoffs,
  research, helper scripts; `tools/glslang/` — vendored compiler.

## Provenance

See [docs/PRIOR_ART.md](docs/PRIOR_ART.md) for the technologies studied and the
borrow/attribution policy. All model weights and third-party artifacts remain
under their own licences; this repository contains engine code and notes only.
