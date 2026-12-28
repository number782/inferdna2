# Qwen4-35B-A3B UD-Q6_K_XL — standard path, ms attribution, speed (2026-12-28)

Follow-up to [qwen4_q6xl_replication.md](qwen4_q6xl_replication.md). User goal:
make this Q6_K pack the **new standard Qwen4 model** and get as much speed as
possible out of `inferdna2`. This report records what was built, where the
milliseconds go, what was validated, and the remaining gaps to llama.cpp.

## TL;DR

- **GPU-decided Q6_K MoE is the default standard**: new
  `gemv_q6k_gateup_dev`/`gemv_q6k_down_dev` kernels run the UD-Q6_K_XL pack
  with GPU QSA, full-state snapshots/prefix reuse and batch-prefill
  eligibility; no `INF_QWEN4_HOST_MOE` needed.
- **Validated standard config** (ctx 4096, quiet desktop): **36 slots,
  17.5 tok/s short decode** (57.0 ms/step; 32-gen) is the reliable quiet
  default; **37 slots 17.9** (55.7 ms) when it fits (opportunistic — a launcher
  test at free=6996 MB saw 37 fail QSA state alloc and retry 36; 38 **fails**
  with CPU fallback 0.4 tok/s; 40/41 fail); **32 slots 16.8** (59.6 ms) is the
  safe auto default. p61 cold prefill ~3.1 s; repeated p61 **0 ms, cached=61**,
  gen ~19.8 tok/s.
- **Q8_0 PLE projections** (new this round): PLE key/value weights 84 MiB f32 →
  **22 MiB Q8_0**, read by `gemv_q8_0`; same outputs on Berlin/France. Frees
  63 MiB so GPU PLE + GPU QSA fit with a 37-slot cache; PLE GPU submit is
  **~0.05 ms** vs **~10 ms** for the host PLE fallback. Before this change a
  37-slot run under desktop load silently fell back to host PLE (10 ms/token)
  and host QSA; now 37 fits on a quiet desktop.
- **No host-QSA bug**: host/CPU **f32** QSA matches GPU **f16** QSA to
  max|Δlogit| = 0.00185; emulating the GPU Q8_0 K/V round-trip on the host
  reproduces GPU q8 logits to max|Δ| = 0.00007. The default **q8_0 QSA K/V** is
  simply lossy and llama-like at near-ties (`Germany`: f32/f16 `Ġ__` 16.2404 vs
  `ĠBerlin` 16.2220; q8 → Berlin, matching llama q4_0). No q8 kernel bug.
- **Where the ms go** (37 slots, France, 32-gen, 55.7 ms/step): decode is
  **GPU-compute bound**, not DMA-bound. `INF_QWEN4_MOE_NODMA=1` (wrong output,
  timing only) measured 58.3 ms vs 55.7 ms normal ⇒ expert-cache DMA is fully
  hidden. Serial per-layer profile: ~1.1–1.2 ms per GDN/QSA layer (MoE is most
  of it), PLE layer ~2 ms (PLE itself 0.05 ms), head ~3 ms. Misses at 37 slots
  are ~55–130/token (avg ~80); at 32 slots ~90–110/token.
- **llama.cpp still wins**: no-MTP flat 16.4–17.3 tok/s; MTP greedy steady
  20.8–24.5; cached 61/617-tok 22.3–22.5; cold prefill 61/262/617 tok
  2.16/2.91/3.73 s vs inferdna2 ~3.1/13.1/30.6 s. Remaining levers: MTP GPU
  draft + batched verify (math/acceptance validated), Q6_K GEMV efficiency
  (compute-bound), batched MoE prefill.
- **Auto-fit cap 32** remains for large-expert packs (prevents late
  `vkAllocateMemory` → silent CPU fallback). `INF_QWEN4_CACHE_SLOTS=36` (quiet
  standard) / `37` (opportunistic) are opt-in; `tools/ref/qwen4_serve.ps1`
  picks 36 (37 only at free ≥ 7.1 GiB), then 32/24, and retries on
  PLE/QSA/CPU fallback. Real launch test: picked 37 → QSA alloc failed →
  retried 36 → READY, `/health` ok.

## 1. Engine changes

- `shaders/gemv_q6k_gateup_dev.comp`, `shaders/gemv_q6k_down_dev.comp` (new):
  meta-driven device-decided fused gate+up+SwiGLU and down for Q6_K routed
  experts (256-thread WG = 8 rows/WG, grid z = 8 experts, per-row math from
  `gemv_q6_k`).
- `crates/inferdna2-kernels/src/lib.rs`: register both kernels (`Some(32)`
  subgroup, 4 bindings, 24/28 B push).
- `crates/inferdna2-engine/src/qwen4_gpu.rs`:
  - Q6_K branches in `record_moe_gpu` (gate/up + shared `gemv_q8_gateup`, down
    + shared Q8_0, shared `moe_reduce_mix_dev`); default dev path now runs Q6_K.
  - **Q8_0 PLE projections** in `init_ple`: `quant_q8_0_weights` converts PLE
    key/value f32 → Q8_0 blocks; `gemv_q8_0` reads f32 activations; PLE key+val
    VRAM 84 MiB → 22 MiB.
  - Auto-fit cap 32 for >64 MiB/slot packs (old auto picked 41 → alloc failure
    → 0.4 tok/s CPU fallback).
  - Opt-in host CPU-share (`INF_QWEN4_CPU_SHARE=1`; Q6_K×Q8_K AVX2 fused CPU
    pool, fill-then-admit cache, `INF_QWEN4_CPU_SHARE_TRACE`). Default **off**;
    it did not beat the GPU path (host path 17.4–17.5 vs 18.9–20.5 tok/s).
- `crates/inferdna2-engine/src/cpu_share.rs`: ported llama Q6_K×Q8_K AVX2 dot +
  fused in-task expert task (q4-cpufast d52386f/a627738 via patches), yield-safe
  barrier, persistent pool. 0.087–0.096 ms/expert sequential, 0.071–0.075
  layer-batched (8 threads; old f32 0.145–0.162).
- `crates/inferdna2-engine/src/qwen4_cpu.rs`: profiler instrumentation:
  `INF_QWEN4_PROF_LAYER=1` per-layer `submit/wait` lines, `INF_QWEN4_PROF_SYNC=1`
  serializes each layer for true GPU attribution, `INF_QWEN4_PLE_TRACE=1` PLE
  rows/embedding/pipe split; `INF_QWEN4_MOE_STATS`/`MOE_TRACE` work on the dev
  path too.
- `tools/ref/qwen4_serve.ps1`: standard dev-path launcher (free-VRAM slot pick,
  ctx-aware, rejects host PLE/QSA/CPU fallbacks for ctx ≤ 32768, retries lower
  slots).
- Branch `q4-mtp` (cb446b4, not yet merged): Qwen4 MTP host reference +
  `mtpcheck`; acceptance validation only (see §5).
- Branch `q4-hostmoe` (ff602f3, not merged): instrumentation + opt-in host
  fused kernels / direct arena; no win.

## 2. Standard configuration

```powershell
$m = 'c:\llm\Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf'

# Recommended (quiet desktop; launcher picks 36, or 37 if free >= 7.1 GiB,
# then 32/24; retries PLE/QSA/CPU fallbacks):
.\tools\ref\qwen4_serve.ps1 -Ctx 4096 -Port 8080

# Explicit equivalents:
$env:INF_QWEN4_CACHE_SLOTS = '36'; .\target\release\inferdna2.exe serve $m --ctx 4096 --port 8080  # 17.5 tok/s, 5.89 GiB (standard quiet)
$env:INF_QWEN4_CACHE_SLOTS = '37'; .\target\release\inferdna2.exe serve $m --ctx 4096 --port 8080  # opportunistic 17.9 when it fits; can fail to host fallback
.\target\release\inferdna2.exe serve $m --ctx 4096 --port 8080                                   # auto 32 = 16.8 tok/s, safe

# Longer context: GPU QSA up to 32768 (QSA state 400 MiB at 32768)
$env:INF_QWEN4_CACHE_SLOTS = '24'; .\target\release\inferdna2.exe serve $m --ctx 32768 --port 8080
```

- Slot ceilings (with Q8 PLE + q8 QSA): **36** is the reliable quiet standard;
  **37** fits only with enough free VRAM (launcher test: 6996 MB free → QSA
  state alloc failed at 37, worked at 36); 32 is safe auto; **38 fails**
  (cache alloc → CPU fallback 0.4 tok/s); 40/41 fail.
- `--ctx` > 32768 has no GPU QSA (`QSA_MAX_CTX=32768`); falls back to f32 host
  QSA (valid reference; slower at long positions; no snapshots; near-ties may
  differ from q8/llama). Keep `--ctx ≤ 32768` for GPU QSA + snapshots.
- `INF_QWEN4_QSA_KV=f16`: near-lossless QSA (+50 MiB at ctx4096 → use 36 slots,
  not 37). Default q8_0 matches llama at near-ties.
- `INF_QWEN4_HOST_MOE=1`: f32 host QSA + host MoE; no snapshots; 32 slots
  18.9–19.5 tok/s, 38 slots 20.5 short (needs QSA off/quiet desktop), p617
  decode 11.6 tok/s. `INF_QWEN4_CPU_SHARE=1` on that path is opt-in only.
- MTP `-md mtp-Qwen4-35B-A3B-Q8_0.gguf` is not wired to `--spec mtp` yet.

## 3. Correctness: f32/f16 vs q8_0 QSA K/V (near-tie, not a bug)

Q6_K_XL, ctx 4096, greedy, first-token logits for `"The capital of Germany is"`:

| QSA path | top-2 logits | result |
|---|---|---|
| host f32 (also CPU ref) | `Ġ__` 16.2404, `ĠBerlin` 16.2220 | `" ____________."` |
| GPU f16 (`INF_QWEN4_QSA_KV=f16`) | `Ġ__` 16.2399, `ĠBerlin` 16.2217 | `" ____________."` |
| GPU q8_0 (default) | `ĠBerlin` 16.2997, `Ġ__` 16.2195 | `" Berlin. …"` (matches llama q4_0) |
| host f32 + Q8_0 K/V round-trip emulation | `ĠBerlin` 16.2997, `Ġ__` 16.2195 | matches GPU q8 to max|Δ| 0.00007 |

- `host − gpu_f16`: **max|Δ| 0.00185, RMS 2.5e-4** → host/CPU f32 QSA is the
  reference; GPU f16 is near-lossless.
- `gpu_q8 − gpu_f16`: **max|Δ| 0.971, RMS 0.162** logits; the host Q8_0
  round-trip reproduces GPU q8 within 7e-5 ⇒ **q8 kernel is faithful**; the
  difference is Q8_0 K/V quantization (per-block rel RMS ~0.5–0.8 % K, ~0.5–0.8 %
  V, amplified through 40 layers and near-ties).
- Near-ties flip: Germany (`Ġ__` vs `ĠBerlin`, margin 0.018 f32); France f32
  `"…Spain…"` vs q8/llama `"…France is not London…"`; 2+2 f32 `" 2.\n\n2…"` vs
  q8 `" 2 = 4…"`; on the 8-token 2+2 prompt host/f16/q8 top-5 agree.
- No token-for-token parity claim for this pack at low-margin branches; f32 is
  the reference, q8_0 is llama-like. Host-mode numbers are numerically valid
  (f32 reference), not broken.
- `tools/ref/q4_qsahost_report.md`; logs `q4_qsa_L_*`, `q4_qsa_germany_emu.*`,
  `q4_qsa_two_*`, `q4_qsa_cmp_logits.py`.

## 4. Speed and ms attribution

### 4.1 Short decode (France, 32-gen, ctx4096, Germany output verified separately)

| config | tokens | time | tok/s | ms/step | notes |
|---|---|---|---|---|---|
| 37 slots, Q8 PLE (opportunistic) | 32 | 1728 ms | **17.9** | 55.7 | 5.98 GiB; fits only on a quiet desktop |
| 36 slots, Q8 PLE (**quiet standard**) | 32 | 1767 ms | 17.5 | 57.0 | 5.89 GiB; launcher default |
| 32 slots (auto), Q8 PLE | 32 | 1847 ms | 16.8 | 59.6 | safe default |
| 37 slots, **before** Q8 PLE (f32 PLE) | 32 | 1836 ms | 16.9 | 59.2 | PLE fit depended on desktop |
| 37 slots under load, f32 PLE + host QSA fallback | 3 | 231 ms | 13.0 | 77.1 | host PLE 10 ms/token |
| 38 slots, Q8 PLE | 16 | 38951 ms | 0.4 | 2597 | cache alloc fail → CPU fallback |

- 36 slots ≈ **+4.2 %** over auto 32; 37 ≈ **+6.5 %** over auto 32 (when it
  fits). Pre-Q8-PLE 37 (f32 PLE, 59.2 ms) was only +0 over 36 and could fall
  back to 10 ms host PLE under desktop load.
- Prefill (37 slots): p61 ~3.15 s (`run`), 2.82 s (`serve` cold); p257 13.08 s;
  p617 30.62 s; repeat p61 **0 ms, cached=61**, gen 19.8 tok/s.
- ctx32768: QSA GPU 400 MiB, 24 slots works (13.8 tok/s 8-gen in earlier run);
  auto 32 at ctx32768 ran Berlin but load took 48 s under load — use 24.
- Host-mode reference: 32 slots 18.9–19.5 tok/s; 38 slots 20.5 (short; 38 needs
  quiet desktop with QSA off); p617 11.6 tok/s; CPU-share 17.4–17.5.

### 4.2 Where the ms go (37 slots, 55.7 ms/step; 32 slots similar)

- **DMA is hidden**: `INF_QWEN4_MOE_NODMA=1` (skips cache copies; timing only)
  58.3 ms vs 55.7 ms normal at 37 slots. The device-side `moe_cache_copy` runs
  off the critical path; reducing misses is not a direct DMA saving, though
  larger caches still help (~2 ms per 5 slots; less copy traffic / scheduling).
- **Serial per-layer profile** (`INF_QWEN4_PROF_SYNC=1 INF_QWEN4_PROF_LAYER=1`,
  32 slots, 8 gen; each layer sliced by `wait_deferred`):
  - GDN layers (29): avg **~1.1–1.2 ms** each at steady state (MoE FFN is most
    of it; includes GDN conv/delta/gnorm/ssm_out + mHC + router + 8 experts +
    shared).
  - QSA layers (10): avg **~1.1–1.2 ms** each; GPU QSA attention + projections
    + wo/ffn + MoE.
  - PLE layer (layer 1): ~1.7–3 ms incl. its GDN layer; **PLE kernel itself
    0.04–0.05 ms** (Q8 PLE) vs **~10 ms** for the host PLE fallback (f32
    `matvec_rows` over 84 MiB: rows 0.00, emb 0.06, pipe 10.0–10.9 ms).
  - Head (lm_head 248320×2048 Q6_K + mHC/readback): **~3 ms**.
  - Steady sum ~50–53 ms; non-serial wall ~56–60 ms (driver/ring overhead).
- **Compute bound**: 40 layers × ~1.1–1.2 ms + head 3 ms ≈ 50 ms of GPU
  compute; Q6_K expert GEMV integer unpacking and underutilized weight
  bandwidth dominate. Next speed lever is kernel efficiency (multi-row/wave,
  x-reuse), not cache DMA.
- Q8 PLE also avoids the f32 PLE bandwidth (84→22 MiB); at 32 slots it took
  16.8 vs 15.8 tok/s pre-change (some run variance).

## 5. MTP foundation (validated, merged; not wired for speed)

`q4-mtp` (`cb446b4`) is merged into main as `3d1fca2`: `qwen4_mtp.rs` host
reference + `inferdna2 mtpcheck <target.gguf> --mtp <mtp.gguf>`; exact llama
draft-mtp semantics verified (MTP consumes target
residual `h_{p-1}` + token; one QSA layer; own KV/indexer pool; top-8 Q8_0 MoE
+ shared; own head). Greedy acceptance on Q6_K_XL: France 69.2 % (3.25
tok/round), Germany 92.9 % (4.25), Python 65.2 % (3.50). Host draft is
~500 ms/draft (oracle only). Production needs GPU draft + batched Qwen4 verify
(dense/MoE/head + GDN/QSA rollback) and `--spec mtp` wiring; existing batch
prefill is not a verify win.

## 6. Open gaps / next steps

1. **Q6_K GEMV kernel efficiency** (biggest decode lever now): compute-bound;
   try 2/4-row-per-wave with shared x (like `gemv_q6k_r2`), 128-thread WGs,
   or fusing down+reduce; measure against 55.7 ms.
2. **MTP**: host reference + `mtpcheck` are merged; GPU draft engine + real
   batched target verify + `--spec mtp` wiring remain.
3. **Cold prefill**: batched MoE / grouped expert GEMM for prompt rows (p617
   30.6 s vs llama 3.73 s; batch prefill only helps dense).
4. **VRAM ceiling**: 37 slots max with Q8 PLE + GPU QSA; 38 fails. Could try
   smaller QSA state (further quantization) or host-visible QSA pool, but
   37/36 is fine. Auto stays 32; launcher retries 37→36→32→24.
5. **Host PLE fallback**: 10 ms/token if PLE GPU alloc fails; launcher rejects
   and retries. A faster host PLE (persistent AVX2 pool, fewer than 16 threads)
   would harden fallback.
6. **QSA >32k**: host f32 fallback has no snapshots and slows at long positions;
   GPU QSA state at 131072 (1.6 GiB) would force very few slots.
7. **Parity**: Q8 QSA is llama-like at near-ties; f16 near-lossless option;
   no bitwise claim for arbitrary prompts.

## 7. Evidence index

- Engine: `shaders/gemv_q6k_{gateup,down}_dev.comp`,
  `crates/inferdna2-kernels/src/lib.rs`,
  `crates/inferdna2-engine/src/{qwen4_gpu.rs,qwen4_cpu.rs,cpu_share.rs}`.
- Profiling logs: `q6dev_serialprof.log` (37, fallbacks),
  `q6dev_serialprof32.log` (32, clean), `q6dev_pletrace*.log`,
  `q6dev_s37_q8ple*.log`, `q6dev_s36_q8ple_fr.log`, `q6dev_s32_q8ple_fr.log`,
  `q6dev_s36.log`, `q6dev_s37_nodma.log`, `q6dev_auto_ctx32k.log`,
  `q6dev_ctx32k_s24.log`, `q6dev_prof37_*.log`, `q6_layer_agg.py`.
- Correctness: `q4_qsa_L_{gpu_q8,gpu_f16,host}.{log,bin}`,
  `q4_qsa_germany_emu.{log,bin}`, `q4_qsa_two_{q8,f16,host}.*`,
  `q4_qsa_cmp_logits.py`, `q4_qsa_hostqsa.log`, `q4_qsa_hostmoe.log`.
- Bench: `q4_bench/report.md`, `q4_bench/baseline.json`, `lead_dev_*.json`,
  `lead_dev_serve_compact.json`; tracked copy `tools/ref/q4_bench_report.md`.
- Reports: `q4_cpufast_report.md`, `q4_hostmoe_report.md`, `q4_mtp_report.md`,
  `q4_qsahost_report.md` (tracked copies under `tools/ref/`).
- Branches: main `e23c9d9` + MTP `3d1fca2`; `q4-mtp` cb446b4 merged;
  `q4-hostmoe` ff602f3; `q4-cpufast`
  d52386f/a627738; `q4-qsahost` (diagnostic only, no source fix needed).
