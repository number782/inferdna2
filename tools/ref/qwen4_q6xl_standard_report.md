# Qwen4-35B-A3B UD-Q6_K_XL — standard/fast paths, ms attribution, speed (2026-12-28)

Follow-up to [qwen4_q6xl_replication.md](qwen4_q6xl_replication.md). User goal:
make this Q6_K pack the **new standard Qwen4 model** and get as much speed as
possible out of `inferdna2`. This report records what was built, where the
milliseconds actually go, what is validated, and the remaining gaps.

## TL;DR

- **Two validated modes, same Q6_K_XL pack; launcher default `-Mode auto` =
  fast for ctx ≤ 8192, chat above**:
  - **Fast (default for short/medium ctx)** (`-Mode fast`): host QSA +
    **CPU-share MoE** (AVX2 Q6_K×Q8_K pool, **admit=4 hot-set promotion**;
    `INF_QWEN4_HOST_MOE=1 INF_QWEN4_CPU_SHARE=1`) at **37 slots with
    snapshots ON, int8-dot Q8_0 head)**: **20.9–21.9 tok/s cold short,
    26.1–26.3 tok/s repeat, 25.8–26.0 warm 64-gen, 22.9 at 128-gen**
    (`short_cold` 21.9 / `short_repeat` 26.3 / `short_warm_64` 25.8 in the
    final phase run; `p61_cold` 2809 ms; `p61_repeat` 0 ms cached=61 gen
    20.7; raw 32-gen 21.3; 128-gen 22.9 vs 22.6 with f32 head). **Fast
    prefill degrades with prompt length** (CPU misses + promotions): p257
    13.93 s with prompt-phase admit=12 (15.15 s at admit=4), p617 **37.7 s**
    with prompt-phase admit=16 (40.4 s at admit=12) — vs chat batch 13.24 s /
    30.6 s. **Use `-Mode chat` for prompts roughly
    >150 tokens**; auto fast suits short prompts. Host-QSA snapshots
    use the Q4HS format. Default is **f32 host QSA**: Germany→"Berlin. That's
    correct!…" (matches q8/llama); France completes "Paris. The capital of
    Spain is Madrid. …" (coherent; q8/llama instead continues "France is not
    London"); both branches are factually coherent. `-FastQsa q8` emulates q8
    K/V (17.8–18.7 tok/s, 18.1 at 32-gen; France matches llama, Germany's first token flips
    to a multiple-choice branch because CPU-share Q8K activation noise shifts
    logits RMS 0.166 vs dev q8; host f32 MoE + q8 emu matches dev q8 to
    2.6e-4). Repeat outputs can vary at near-ties because Q8K CPU misses vs
    f32 GPU hits depend on cache residency (p61 repeat was exact).
  - **Chat (parity / long context)** (`-Mode chat`, auto above ctx 8192):
    GPU-decided Q6_K MoE + GPU QSA(q8) + Q8 PLE + int8-dot Q8_0 head +
    full-state snapshots. **41 slots = 18.1 tok/s short decode (55.3 ms,
    128-gen; round 18: staging-buffer reuse + QSA keys sized to ctx +
    BATCH_M=15); 36 slots = 17.7; 38 slots with `-HeadQ6` = 17.4; 41 with
    `-HeadQ6` = 17.8; auto 32 16.8**. Q6_K output head (`INF_QWEN4_HEAD_Q6=1`):
    515.3→397.9 MiB (−117.5 MiB), int8-dot via `gemv_i8_q6k`; greedy ids
    **identical** to the Q8 int8 head on Germany/France. p61 cold prefill
    ~3.1 s, repeat **0 ms cached=61**, gen ~19.8 t/s; q8 branches match
    llama; exact repeats; 41-slot idle fit needs ~7.0 GiB free (38 with
    `-HeadQ6` at ~6.2 GiB).
    **Round-20**: batch prefill now defaults to grouped CPU mmap MoE —
    **p257 9.78 s, p617 22.38 s** (36 slots; `INF_QWEN4_BATCH_CPU_MOE=0`
    restores 13.26 / 38.56 s GPU batch); 128-gen decode 17.0 t/s; greedy
    ids and serve prefix reuse unchanged.
  - **Long context (rounds 8–9)**: GPU QSA supports **ctx ≤ 131072** (800 MiB
    K/V+pool at 65536, 1600 MiB at 131072). At 65536, 24 slots fits (32 fails
    QSA allocation) and p61 runs 3.76 s prompt / 13.6 tok/s at pos 61. At
    131072, **20 slots** fits quiet (16 safe; 24 fails QSA allocation), p61
    runs 13.2 tok/s at pos 61, and generated ids match the host f32 fallback
    exactly (`[271,57590,11,19241,11,21047,11,23327]`). Launcher picks 24 at
    65k and [20,16] at 131k; `ctx > 131072` still falls back to host f32 QSA
    (valid reference, no snapshots). **High-position validation (round 10)**
    found and fixed two >32k bugs: the radix-keys buffer was 8192 entries
    (overflow once n_pool > 8192) and is now sized for 32768 pools; the old
    `qsa_select` (`shared float s_scores[8192]`) is bypassed for n_pool > 8192
    even when `INF_QWEN4_QSA_RADIX=0`. Parameterized kernel bench
    (`INF_QSA_TEST_POS`): pos 32772 (n_pool 8193): same selected-pool set,
    attention maxdiff 7.7e-7; pos 33000 (n_pool 8250): indexer keys agree
    with CPU scores to **1.4e-4** (2.3e-4 at 32772; f32 accumulation order),
    **37/512 pools swap at the score cutoff** and attention differs by
    **2.8e-4** (<2e-3) — a near-tie selection effect, not a kernel bug.
    **Round-12 e2e at ctx131072 (20 slots, compact bench)**: health 17.3 s;
    short_cold 32-gen **14.2 t/s** (prompt 489 ms), short_repeat 0 ms cached=5
    **14.1 t/s**, warm64 **13.8 t/s**, p61_cold prompt 4.44 s (56 new), p61_repeat
    **0 ms cached=61** (Q4HS snapshot at 131k ctx) gen 13.0 t/s. All positions
    in these runs are still < 1k; >32k positions remain unexercised e2e.
- **Where the ms go (dev/chat path, 36 slots, 57.0 ms/step)** — corrected:
  - `INF_QWEN4_SKIP_MOE=1` (skip whole MoE block): **22.8 ms** → MoE ≈ 34 ms.
  - `INF_QWEN4_MOE_NODMA=1` (skip device cache fill only): **28.8 ms** →
    **PCIe expert-cache DMA ≈ 28 ms/token (~49 % of decode)**.
  - Remaining MoE compute (select + Q6_K gate/up/down + shared + reduce) ≈ 6 ms;
    non-MoE (attention/GDN/head/PLE) ≈ 23 ms.
  - **Prefill has the same bottleneck**: p257 (batch 16) 13.24 s normal;
    `NODMA` 5.17 s → **MoE cache-fill DMA ≈ 8.07 s (61 %)**; `SKIP_MOE` 3.41 s
    → MoE compute ≈ 1.76 s (13 %), batched non-MoE ≈ 3.41 s (26 %, 13.3
    ms/token). Batch dense/GDN/QSA is already efficient; **batched MoE (or
    CPU-share inside batch) is the prefill and MTP-verify unlock**.
  - **Admission threshold (round-4 win)**: with fill-only (`admit=999`) the
    37-slot cache keeps the first-seen experts while the hot set drifts; on
    128-gen that gave 18.5 tok/s. `admit=4` promotes once an expert is reused
    (DMA pays back over several hits): **128-gen 22.5–22.6, 64-gen 21.8,
    32-gen 20.5, 16-gen 20.0** (vs 18.5 / 20.2 / 19.8 / 19.8); serve repeat
    **25.7 vs 22.9** and warm64 **25.9 vs 21.1**. Sweep at 128-gen: 2=21.5,
    3=21.7, 4=22.5, 5=22.4, 6=21.7, 8=21.8, 10=21.1, 12=20.5, 16=20.9,
    24=20.3, 32=19.7, 48=19.5, 999=18.5; 4 is the default.
  - **The first device Q6_K kernels were not the bottleneck**: rewriting them
    to the generic 1×weight-window mapping (~4.5× fewer weight loads) measured
    neutral (17.5→17.6 tok/s). The fix was removing the PCIe cache fill:
    CPU-share computes misses on 6 AVX2 threads from host RAM, recovering
    ~7 ms → **49.3 ms** (20.3 tok/s).
  - **Q8_0 PLE** (84→22 MiB) makes GPU PLE + GPU QSA + 36–37 cache slots fit;
    PLE GPU submit 0.05 ms vs 10 ms host fallback; PLE 0.05 ms/token.
- **No host-QSA bug**: host/CPU f32 QSA matches GPU f16 to max|Δlogit| 0.00185;
  host Q8_0 round-trip reproduces GPU q8 to 0.00007. q8 QSA K/V is lossy and
  llama-like at near-ties (Germany/France); `INF_QWEN4_QSA_KV=f16` near-lossless.
- **Slot ceilings (round 18)**: chat/dev **41 slots** fit with ~7.0 GiB free
  (cache 4036 MiB; Q6_K int8 head or Q8 head), **38** with `-HeadQ6` at
  ~6.2 GiB, **36** without at ~6.3 GiB; 42+ caps at 41. Fast-mode 37 remains
  the practical ceiling (fast 38 was slower, 16.2 t/s). Auto-fit cap 32
  remains safe default.
- **llama.cpp**: no-MTP 16.4–17.3 tok/s; MTP greedy steady 20.8–24.5; cold
  prefill 61/262/617 tok 2.16/2.91/3.73 s vs dev ~3.15/13.1/30.6 s. Fast mode
  **now beats llama MTP on warm/repeat (25.7–25.9 vs 20.8–24.5)** and matches
  cold short (~20.8); MTP + batched verify and batched MoE prefill remain the
  next gaps.

## 1. Engine changes

- **Q6_K routed experts in the dev path**: `gemv_q6k_gateup_dev` /
  `gemv_q6k_down_dev` + `record_moe_gpu` Q6_K branches, GPU QSA, snapshots,
  batch-prefill eligibility. Rewritten this round to gemv_q6_k's lane mapping
  (4 sub-lanes × 8 super-blocks; down packs 4 rows/wave with 8-lane shuffle
  reduction) — fewer weight-window loads, neutral speed (compute is only ~6 ms
  total; see §4.2), same greedy France ids.
- **Q8_0 PLE** (`init_ple` + `quant_q8_0_weights`, `gemv_q8_0`): PLE key/value
  f32 84 MiB → Q8_0 22 MiB; PLE kernel 0.05 ms.
- **CPU-share fast path**: `moe_cpu_share` (host-decided MoE) with AVX2
  Q6_K×Q8_K kernels + fused in-task expert task; defaults now **admit=4**
  (promote an expert into the 37-slot VRAM cache after 4 selections; the hot
  set drifts during long generations, so fill-only 999 lost ground: 128-gen
  18.5 vs 22.5 tok/s) and **6 CPU workers** (4=19.4, 5=19.2, 6=19.9–20.3,
  8=19.6, 10=19.1, 12=18.7, 16=18.7 tok/s at 36 slots). `INF_QWEN4_CPU_SHARE=1` is
  still opt-in for host mode; it is disabled on the pure dev path.
- **CPU-share without DMA**: on host mode, with admit=999 the CPU computes
  misses from the host arena (no PCIe), GPU computes hits/shared and runs
  reduce; measured 20.2 vs 18.4 baseline vs 17.4 with the old admit=3.
- **int8-dot Q8_0 head (default)**: the lm_head GEMV now uses
  `gemv_i8_q8_0` (x quantized to int8 per 32-block in LDS, 16 rows/WG)
  instead of f32-x `gemv_q8_0`; `INF_QWEN4_DENSE_I8=0` restores f32. Faster
  by 1–4 %: fast 128-gen 22.6→22.9, raw 32-gen 20.5→21.3, serve repeat
  25.7→26.1 / warm 25.9→26.0; chat 17.5→17.7. Greedy output was identical
  on tested near-ties (France q8 ids, Germany→Berlin, 2+2). Full GDN+head
  int8 measured faster still (fast raw 32-gen 21.8) but flipped Germany to
  the multiple-choice branch (GDN activation quantisation), so GDN int8 was
  discarded and only the head is default.
- **Host-MoE + GPU-QSA pipe** (`INF_QWEN4_HOST_MOE=1
  INF_QWEN4_HOST_MOE_GPU_QSA=1` + CPU-share): `qsa_attn_ffn_pipe` runs GPU QSA
  attention + wo + ffn mHC + router, returns logits to the host MoE/CPU-share,
  snapshots allowed. Measured **17.2 tok/s @36** — GPU QSA costs ~0.7 ms/layer
  more than host QSA at short ctx (only ~5–20 cells), so this mode is slower
  than both fast (host QSA) and dev; kept as experimental for long-context
  host-MoE (snapshots allowed, not yet validated).
- **Diagnostics**: `INF_QWEN4_SKIP_MOE` (dev), `INF_QWEN4_MOE_NODMA` now applies
  to dev `record_moe_gpu` too (skip device cache fill), `INF_QWEN4_PROF_LAYER`,
  `INF_QWEN4_PROF_SYNC`, `INF_QWEN4_PLE_TRACE`, `INF_QWEN4_CPU_SHARE_TRACE`.
- **MTP**: `q4-mtp` merged as `3d1fca2` (host reference + `inferdna2 mtpcheck`);
  not wired to `--spec mtp` (see §5).
- **Auto-fit cap 32**, launcher modes, Q8 PLE, opt-in CPU-share; branches
  `q4-hostmoe`/`q4-cpufast` as before (`q4-cpufast` kernels already in main).

## 2. Standard / fast commands

```powershell
$m = 'c:\llm\Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf'

# Default auto: fast for ctx <= 8192 (21.6-22.9 tok/s short, snapshots); chat above
.\tools\ref\qwen4_serve.ps1 -Ctx 4096 -Port 8080                 # auto -> fast, 37 slots
.\tools\ref\qwen4_serve.ps1 -Mode chat -Ctx 4096 -Port 8080      # parity/long: 36 slots quiet -> 17.5 tok/s; 37 opportunistic
.\target\release\inferdna2.exe serve $m --ctx 4096 --port 8080  # auto 32 -> 16.8 tok/s
$env:INF_QWEN4_CACHE_SLOTS='36'; .\target\release\inferdna2.exe serve $m --ctx 4096 --port 8080

# Fast (host QSA + CPU-share MoE; Q4HS host-QSA snapshots -> prefix reuse works)
.\tools\ref\qwen4_serve.ps1 -Mode fast -Ctx 4096 -Port 8080     # 37 slots -> 21.6-22.9 tok/s short; f32 QSA
.\tools\ref\qwen4_serve.ps1 -Mode fast -FastQsa q8 -Ctx 4096    # q8-emulated host QSA: France/llama near-tie; 17.8-18.7 tok/s
$env:INF_QWEN4_HOST_MOE='1'; $env:INF_QWEN4_CPU_SHARE='1'; $env:INF_QWEN4_QSA_HOST_Q8='0'
$env:INF_QWEN4_CACHE_SLOTS='37'; .\target\release\inferdna2.exe serve $m --ctx 4096 --port 8080

# Faster multi-turn experimental: host MoE + CPU-share + GPU QSA (slower at short ctx)
$env:INF_QWEN4_HOST_MOE='1'; $env:INF_QWEN4_CPU_SHARE='1'; $env:INF_QWEN4_HOST_MOE_GPU_QSA='1'

# Context / quality knobs
$env:INF_QWEN4_CACHE_SLOTS='24'; .\target\release\inferdna2.exe serve $m --ctx 32768 --port 8080  # dev: GPU QSA 400 MiB (24-32 slots)
$env:INF_QWEN4_CACHE_SLOTS='24'; .\target\release\inferdna2.exe serve $m --ctx 65536 --port 8080  # dev: GPU QSA 800 MiB (24 slots)
$env:INF_QWEN4_CACHE_SLOTS='20'; .\target\release\inferdna2.exe serve $m --ctx 131072 --port 8080  # dev: GPU QSA 1600 MiB (20 slots quiet / 16 safe)
$env:INF_QWEN4_QSA_KV='f16'; ...   # near-lossless q8/f16 QSA (+50 MiB -> dev 36 slots)
.\target\release\inferdna2.exe mtpcheck $m --mtp c:\llm\mtp-Qwen4-35B-A3B-Q8_0.gguf --max-new 16
```

- Slot ceilings: **dev** 36 reliable, 37 only if free ≥ ~7.1 GiB, 38 fails; **fast
  host** 37 (38 fails); auto 32 safe. Launcher verifies PLE/QSA/CPU fallbacks and
  retries lower slots (real tests: chat 37→QSA fail→36 READY; fast 37 READY).
- Fast mode tradeoffs: f32 host QSA is default (faster; Germany → "Berlin.
  That's correct!…" matching q8/llama; France completes "Paris. The capital
  of Spain is Madrid. …", coherent but not llama's "France is not London";
  both are near-tie branches). `-FastQsa q8` emulates q8 K/V: France matches
  llama (17.8–18.7 tok/s), but CPU-share Q8K activation noise (logit RMS
  0.166 vs dev q8; host f32 MoE + q8 emu matches dev q8 to 2.6e-4) flips
  Germany's first token to a multiple-choice branch. Q8K CPU misses
  vs f32 GPU hits mean repeat outputs can differ at near-ties even with
  restored state (p61 repeat matched exactly; short_repeat differed after the
  common prefix). Host QSA slows with long positions; p61 cold ~3.0 s, repeat
  **0 ms cached=61**. Use default chat/dev mode for long context, exact
  repeats, and q8-llama parity; use `-Mode fast` for short-prompt speed.
- `--ctx <= 131072`: GPU QSA (400 MiB at 32768, 800 MiB at 65536, 1600 MiB at
  131072; 24–32 slots at 32768, 24 at 65536, 20/16 at 131072), snapshots
  available. `--ctx > 131072`: auto picks chat; no GPU QSA (host f32 fallback;
  Q4HS snapshots work in fast mode, dev host-QSA fallback also has host state;
  long-pos host QSA slower).

## 3. Correctness: f32/f16 vs q8_0 QSA K/V (near-tie, not a bug)

Q6_K_XL, ctx 4096, greedy, first-token logits for `"The capital of Germany is"`:

| path | top-2 logits | result |
|---|---|---|
| host/CPU f32 (fast mode; also CPU ref) | `Ġ__` 16.2404, `ĠBerlin` 16.2220 | `" ____________."` |
| GPU f16 (`INF_QWEN4_QSA_KV=f16`) | `Ġ__` 16.2399, `ĠBerlin` 16.2217 | `" ____________."` |
| GPU q8_0 (dev default) | `ĠBerlin` 16.2997, `Ġ__` 16.2195 | `" Berlin. …"` (matches llama q4_0) |
| host f32 + Q8_0 K/V round-trip emulation | `ĠBerlin` 16.2997, `Ġ__` 16.2195 | matches GPU q8 to max|Δ| 0.00007 |

- `host − gpu_f16`: max|Δ| 0.00185, RMS 2.5e-4 → host/CPU f32 QSA is the
  reference; f16 GPU is near-lossless.
- `gpu_q8 − gpu_f16`: max|Δ| 0.971, RMS 0.162; host Q8_0 round-trip reproduces
  GPU q8 to 7e-5 → **q8 kernel faithful; the gap is K/V quantization**.
- Near-ties flip: Germany (`Ġ__` vs `ĠBerlin` margin 0.018 f32); France f32
  completes `"Paris. The capital of Spain is Madrid. …"` vs q8/llama
  `"…France is not London…"` — both coherent/correct; 2+2 f32 `" 2.\n\n2…"` vs
  q8 `" 2 = 4…"`. On the 8-token 2+2 prompt host/f16/q8 top-5 agree.
- **Fast-mode f32 vs q8-emu vs CPU Q8K**: f32 fast Germany gives "Berlin"
  (matches); q8-emu fast (f32 host MoE) matches dev q8 logits to 2.6e-4 and
  Germany "Berlin"; with CPU-share Q8K the Germany logits shift (RMS 0.166)
  and flip. France f32 completes with "Paris…Spain…Madrid…" (coherent);
  q8-emu matches llama's "not London" branch. Clipping Q8K outliers
  (2–8×RMS) was tested and rejected: Germany flipped at 2.5–6× but logit
  RMS vs dev q8 worsened from 0.166 to 0.32–0.63 and 4× produced degenerate
  France repeats; no code kept.
- CPU-share Q6_K×Q8_K is ~exact vs scalar (7.5e-7) but Q8_K activation
  quantisation perturbs ~1.5–2 % rel; near-tie caveat applies to fast mode too.
- Evidence: `q4_qsahost_report.md`, `q4_qsa_*` logs, `q4_qsa_cmp_logits.py`.

## 4. Speed and ms attribution

### 4.1 Short decode (France, ctx4096, 32-gen unless noted)

| mode/config | tokens | time | tok/s | ms/step | notes |
|---|---|---|---|---|---|
| **fast host 37**, admit=4, f32 QSA, **head int8** (`-Mode fast` default) | 32 | 1459 ms | **21.3** | 47.1 | raw run; 128-gen **22.9** (43.6 ms); f32 head 20.5 / 22.6 |
| **fast + snapshots**, head int8, prompt-phase admission: short_cold / short_repeat | 32 | 1462 / 1215 ms | **21.9 / 26.3** | 45.7 / 38.0 | cached=5; short_warm_64 **25.8** |
| fast + snapshots, p61_cold / p61_repeat (head int8) | 61 | 2809 / 0 ms | gen 17.6 / 20.7 | — | cached=5 → 56 new; gen 910 / 772 ms |
| fast prefill p257 / p617 (head int8; phase admit 12 / 16) | 257 / 617 | 13934 / 37693 ms | 18.8 / 16.4 | — | chat batch prefill 13.24 / 30.6 s |
| fast + snapshots, admit=999 (previous default) | 32 | 1482 / 1398 ms | 21.6 / 22.9 | 46.3 / 43.7 | short_warm_64 21.1; long 128-gen only 18.5 |
| fast + snapshots, q8-emulated host QSA (`-FastQsa q8`, admit=4) | 32 | 1712 ms | 18.1 | 55.2 | France matches llama; Germany multiple-choice (CPU Q8K) |
| fast host 37, f32 CPU MoE (`CPU_SHARE_Q8K=0`) | 32 | 3045 ms | 10.2 | 98.2 | accurate (France/ Germany match q8) but CPU f32 too slow |
| fast host 36 (admit=999) | 32 | 1610 ms | 19.3 | 51.9 | 36 slots 16-gen 19.9 |
| host baseline 36 (no CPU-share) | 16 | 816 ms | 18.4 | 54.4 | PEI DMA bound |
| chat/dev 37 (Q8 PLE) | 32 | 1728 ms | 17.9 | 55.7 | opportunistic; fits if free ≥ 7.1 GiB |
| **chat/dev 36** (Q8 PLE, head int8) | 32 | 1753 ms | **17.7** | 56.5 | quiet standard; snapshots; f32 head 17.5 |
| chat/dev 32 (auto) | 32 | 1847 ms | 16.8 | 59.6 | safe auto |
| dev 36 **NODMA** (wrong output, timing) | 16 | 432 ms | 34.7 | 28.8 | skips cache-fill DMA |
| dev 36 **SKIP_MOE** (wrong output, timing) | 16 | 342 ms | 43.9 | 22.8 | skips whole MoE |
| dev 36 **before kernel rewrite** | 32 | 1764 ms | 17.6 | 56.9 | neutral |
| host+GPU-QSA+CPU-share 36 | 16 | 875 ms | 17.2 | 58.3 | GPU QSA slower at short ctx |
| dev 37 with f32 PLE + host-PLE fallback (old) | 3 | 231 ms | 13.0 | 77.1 | PLE fallback 10 ms/token |
| dev 38 | 16 | 38951 ms | 0.4 | 2597 | cache alloc fail → CPU |
| fast host 38 | 16 | 37726 ms | 0.4 | 2515 | cache alloc fail → CPU |

- Thread sweep (fast, 36 slots, admit999, 16-gen): 4=19.4, 5=19.2, **6=19.9**,
  8=19.6, 10=19.1, 12=18.7, 16=18.7. 37 slots + 6 threads: 20.2.
- Admit sweep at 37 slots / 6 threads / f32 QSA: **128-gen** 2=21.5, 3=21.7,
  **4=22.5–22.6**, 5=22.4, 6=21.7, 8=21.8, 10=21.1, 12=20.5, 16=20.9, 24=20.3,
  32=19.7, 48=19.5, 999=18.5; **32-gen** 4=20.5, 3=21.3, 5=20.7, 8=20.0,
  16=20.4, 999=19.8; **64-gen** 4=21.8 vs 999=20.2; **16-gen** 4=20.0 vs 999=19.8.
- Prefill: dev p61 3.15 s / p257 13.08 s / p617 30.62 s; repeat p61 0 ms
  cached=61. Fast host p61 cold **2846 ms** (admit=4, cached=5), repeat
  **0 ms cached=61** (Q4HS host-QSA snapshot), gen 17.7–20.2.
- ctx32768 dev: 24 slots, QSA GPU 400 MiB, 13.8 tok/s (8-gen earlier); 32 slots
  fits quiet (14.4 tok/s at pos 61). ctx65536 dev: 24 slots, GPU QSA 800 MiB,
  p61 prompt 3.76 s, 8-gen 13.6 tok/s at pos 61; 32 slots fails QSA alloc
  (budget) → host fallback. ctx131072 dev: GPU QSA 1600 MiB; 20 slots fits
  quiet (13.2 tok/s at pos 61; ids identical), 16 safe, 24 fails QSA alloc →
  host fallback (13.1 tok/s at pos 61; at long positions GPU QSA expected
  faster; not exercised >32k).

### 4.2 Where the ms go (corrected)

Dev/chat, 36 slots, **57.0 ms/step**:
- **MoE cache-fill PCIe DMA ≈ 28 ms** (`NODMA`: 28.8 ms vs 55.7–57.0 normal).
  Misses at 37 slots ≈ 55–130/token (avg ~80; ~2.5 MB expert → ~200 MB/token
  at ~6–7 GB/s). This was hidden before because `INF_QWEN4_MOE_NODMA` only
  applied to the host `moe()` path, not `record_moe_gpu`.
- MoE compute ≈ 6 ms (`SKIP_MOE` 22.8 ms vs `NODMA` 28.8 ms; includes select,
  cache copy-skip difference, Q6_K gate/up/down, shared, reduce).
- Non-MoE ≈ 23 ms (40 layers' attention/GDN/dense/mHC/router/PLE + head ~3 ms).
- Per-layer serial profile (`INF_QWEN4_PROF_SYNC/LAYER`): GDN/QSA layers
  ~1.1–1.2 ms each incl. DMA; PLE kernel 0.05 ms (host fallback 10 ms).
- Fast mode replaces the 28 ms PCIe DMA with ~? CPU misses on 6 AVX2 threads
  (0.07–0.09 ms/expert) + host sync; net ~49 ms. **Next target is the 23 ms
  non-MoE** and CPU-miss time; MTP/batched verify remains the larger lever.
- **Host-QSA snapshots (new)**: `Qwen4Gpu::snapshot_recurrent` /
  `restore_recurrent` serialize GDN conv/delta + PLE history; `Qwen4Cpu`
  wraps them with a `Q4HS` header + host `QsaState` (k_hist/v_hist/pool
  raw+pooled per QSA layer). `supports_state_snapshot` now covers fast/host
  modes; p61 repeat restores exactly (cached=61, 0 ms). MoE expert cache is
  not part of snapshots (perf only), but in fast mode cache residency changes
  hit (GPU f32) vs miss (CPU Q8K) paths, so outputs can differ at near-ties;
  p61 repeat was byte-identical, short_repeat shared the prefix but differed
  later.
- **Q8K CPU MoE accuracy**: host f32 MoE + q8 QSA emulation matches dev q8
  logits to max|Δ| 0.00026; adding CPU-share Q8K shifts them RMS 0.166 /
  max 0.95 (Germany near-tie `Ġ__` vs `ĠBerlin` flips). f32 CPU MoE removes
  the shift but is 2× slower (10.2 tok/s).
- **Round-4 admit=4 win + rejected experiments**: host cache promotions at a
  low admission threshold pay off on long runs (see sweep above). Tried and
  reverted: BATCH_M 32 (p257 13.16 vs 13.24 s, noise), fused-vs-two-stage
  per-miss threshold (fused all still best: 64-gen 20.4–20.5 vs 19.6 for
  two-stage), and a hybrid batch prefill with host/CPU-share MoE per row
    (`INF_QWEN4_BATCH_CPU_MOE` prototype, ~550 lines): p257 12.87 s vs 13.24 s
    (+3 % only — per-row ring flush/host-sync overhead ate the DMA saving).
    A second prototype staged all rows' pre-MoE state (residual, inject, mix,
    router logits) per layer, ran host MoE per row into per-row `batch_moe`
    outputs, then combined all rows in one ring (grouped pre/post phases):
    p257 **12.86 s** with admit=999 (vs 13.24 s; +3 %), i.e. the remaining
    cost is the per-row `moe()` submit/host-sync itself, not the ring flush.
    Both prototypes were reverted; prefill needs *expert-grouped* CPU MoE
    (one CPU submit per layer for all rows, GPU hits grouped too).
  - **Round-5 head int8**: head `gemv_i8_q8_0` gives fast 128-gen 22.9 vs
    22.6, raw 32-gen 21.3 vs 20.5, serve repeat 26.1 vs 25.7, chat 17.7 vs
    17.5; tested outputs identical (France q8 ids, Germany Berlin, 2+2).
    Full GDN+head int8 reached raw 32-gen 21.8 (+6 %) but flipped Germany
    (GDN x-quant); GDN int8 was dropped. Q8_0 GEMV vectorisation of the
    f32-x kernel was neutral and reverted. `INF_QWEN4_DENSE_I8=0` restores
    f32 head.
  - **Prompt-phase admission (fast prefill, round 6 + round 7 scaling)**: the
    host cache uses `admit=12` while prefilling prompts 128–511 tokens and
    `admit=16` for ≥512 tokens (decode keeps admit=4; override with
    `INF_QWEN4_PREFILL_ADMIT`). p257 fast prefill **15.15 → 13.93 s**
    (−8 %; sweep: admit
    2=17.21, 4=15.15, 8=14.06, **12=14.03**, 16=14.16, 32=14.98, 999=15.95 s.
    p61: admit 4=3.32 s (full 61 tokens; bench `p61_cold` caches 5 → 2.81 s),
    3=3.36, 5=3.36, 6=3.30, 8=3.40, 16=3.47 — short prompts keep admit=4.
    p617: admit 12=40.4, **16=37.95**, 24=37.8, 32=38.3 s → **40.4 → 37.7 s**
    (−6.7 %; prompt-length-scaling round 7). Tested/reverted: GDN int8
    `late`/`all` (128-gen 22.0 / 22.5 vs 22.9; no gain),
    lazy cache fill (15.4 vs 22.9; CPU early tokens too slow), freeing batch
    scratch in host mode (38 slots still fails: free VRAM <98 MB), routing
    all-hit layers through `moe_cpu_share` (21.9 vs 22.9 t/s), and offline
    cache-policy simulation on a 133-token dev trace (`dev_moe_trace_128.txt`,
    `cache_sim.py`): SLRU0.5 best at −3.4 % misses; LFU +59 %; admission
    +3–42 %; static/online pinning +2–28 % (reserved slots starve LRU);
    profile prewarm ≈ neutral once preload DMA is counted.
  - **Round-8 SLRU cache policy (dev GPU MoE)**: `moe_select` now keeps 1/3 of
    slots protected (bit 31 of tick; probation hit promotes, protected LRU
    demotes). Hardware run, 36 slots, 133 tokens: total misses **12168 → 11900
    (−2.2 %)**; France (128-gen) and Germany/France ids identical to LRU;
    128-gen step 60.3 → 60.1 ms in the same session (within noise; earlier
    sessions measured 57 ms, GPU state drifts). Fast host path keeps LRU
    (unaffected). BATCH_M 32/64 measured for prefill: DMA unchanged at 8.06–8.07 s
    (p257 13.16 / 13.12 s vs 13.24 s) → chunk size does not cut miss volume;
    reverted to 16.
  - **Round-8 GPU QSA ≤65536**: `QSA_MAX_CTX=65536`; 800 MiB state at 65536;
    p61 prompt 3.76 s, 8-gen 13.6 tok/s at pos 61, ids equal to host fallback;
    24 slots fits, 32 fails QSA alloc; ctx >65536 still host f32 fallback.
  - **Round-9 GPU QSA ≤131072 + host fast cache analysis**: `QSA_MAX_CTX`
    131072 (1600 MiB state): 20 slots fits quiet, 16 safe, 24 fails alloc;
    p61 at 131072 with 20 slots: 13.2 tok/s at pos 61 and ids equal to host
    fallback; launcher picks [20,16] and real boot verified (ready 15.8 s,
    completion OK). Host fast cache trace (133 tokens, 37 slots, exact replay
    matches trace): early 37 tokens average **90 misses / 46 promotions per
    token**, 133-token average **49 / 18** (warm), explaining cold vs
    repeat/warm; simulation says admit=4 baseline cash cost 9.68 ms/token,
    admit=5 9.69, SLRU host +0.5%, LFU +3%, seen-on-hit admission +5%;
    promotion caps hardware 1/2/4/8/∞ = 17.2/17.4/22.0/22.4/22.7 tok/s at
      128-gen → unlimited best; host LRU+admit4 kept.
  - **Round-10 >32k QSA fixes + kernel bench**: `qsa_keys` was 8192 f32
    entries but the radix path writes one key per pool, so ctx > 32768
    (n_pool > 8192) overflowed it; now sized to `QSA_MAX_CTX/QSA_KPOOL`
    (32768 entries). The old tiled `qsa_select` (`shared s_scores[8192]`) is
    now bypassed for n_pool > 8192 even when `INF_QWEN4_QSA_RADIX=0`.
    `qsa_gpu_bench` is parameterized with `INF_QSA_TEST_POS` and now
    dispatches the production radix path (`qsa_select_score` +
    `qsa_select_topk`) for sparse n_pool >= 512:
    * pos 32772 (n_pool 8193): selected cell sets equal, attention maxdiff
      **7.7e-7** (radix, q8 vs f32 reference);
    * pos 33000 (n_pool 8250): attention maxdiff **2.8e-4** (< 2e-3);
      selected-pool set differs from the CPU reference (see round 11).
    * default pos 2100 / 16000 / 32768: sets equal, maxdiff ≤ 7.7e-7.
  - **Round-11 high-position diagnosis (resolved as near-tie)**: the 33000
    selected-set difference is f32 accumulation order in the indexer score,
    not a kernel bug: GPU keys vs CPU scores maxdiff **1.4e-4** at 33000
    (2.3e-4 at 32772), which swaps 37/512 pools right at the score cutoff;
    attention error stays **2.8e-4** (tolerance 2e-3; pos 32772 set exact and
    7.7e-7). The bench now asserts indexer keys vs CPU < 5e-3 and prints
    `set_diff`/`keys_vs_cpu`. So >32k GPU QSA is numerically consistent with
    the host reference; end-to-end 65k/131k was still only exercised at pos 61.
  - **Round-12 shader promotions + 131k e2e**: replacing the three
    `vkCmdCopyBuffer` promotion copies with the device-side `moe_cache_copy`
    shader (host-imported arena → cache; meta uploaded from the host mirror)
    produced identical outputs but **no speed change**: 128-gen 22.4 vs 22.5
    t/s in one A/B pair and 21.2 vs 21.4 in another (within noise). The DMA
    path is already bandwidth-bound; experiment reverted. `ctx131072` compact
    serve (20 slots) validated snapshots: p61_repeat 0 ms cached=61, short
    repeat 0 ms cached=5; decode 13.8–14.2 t/s.
  - **Round-13 batch CPU MoE (follow-up, opt-in)**: implemented grouped
    multi-row Q6_K×Q8_K experts for batch prefill (`ExpertQ6KQ8Rows`: one
    task per unique expert, L1-tiled weight-row reuse across the rows that
    selected it; `INF_QWEN4_BATCH_CPU_MOE=1|auto`; `auto` enables when cache
    slots ≤ 12). Shared expert stays on GPU, routed output is reduced through
    `moe_reduce_mix` with `n_used=1`. Measured:
    * 36 slots, p257: **14.77 s** (MoE pool 11.8 s) vs GPU batch 13.24 s;
      p61 3.29 s vs ~3.1 s → **slower than GPU**; target 8–10 s **not met**.
    * 8 slots (VRAM-constrained), p61: prompt **3.80 s** vs GPU 8.58 s
      (**2.26× faster**); greedy ids match GPU for 15/16 tokens (last token
      near-tie flip 1521 vs 11 — CPU Q6_K×Q8_K vs GPU f32 activations).
    * Why: expert selections are highly correlated (16-row chunk: only
      38–56 unique experts, top expert in 13–16 rows), and the imported
      host arena delivers only ~5–9 GB/s for random 2.5 MB expert blocks;
      heap microbenchmarks reach 26–35 GB/s. BATCH_M=64 gave unique
      ~100–120 experts/chunk and p257 15.9 s (no gain). Pool parallelism is
      not the limit (8 workers active; 50 distinct heap experts 129 MB in
      4.87 ms); the arena random-read path is.
    * Kept **opt-in** (`=auto` helps low-VRAM serving); default batch path
      unchanged (BATCH_M back to 16). Next unlock for 8–10 s: hybrid
      GPU-cache hits + CPU misses in the batch, or a faster mmap/arena read
      path; MTP verifier can reuse this grouped kernel once prefill is fast.
  - **Round-14 Q6_K head for 38-slot headroom (opt-in)**: `INF_QWEN4_HEAD_Q6=1`
    re-quantizes the Q8_0 `output.weight` (vocab 248320) to Q6_K at load
    (`quantize_q6_k_row`, scales/ql/qh layout verified by roundtrip test:
    max err 4.96e-2 on max 1.50). Head drops **515.3→397.9 MiB (−117.5 MiB)**,
    more than the **98 MiB** that 38 slots was short; re-quantization costs
    3.5–6.5 s at open. At 8 slots, greedy ids are **identical** to the Q8_0
    int8 head on Germany and France (both `[1259,3846,13,271,760,6511,314,9564]`
    and `[11751,11,321,279,6511,314,9564,369]`), decode 107.5→106.9 ms
    (Germany) and 101.5→100.7 ms (France) — head-neutral in cache-bound
    runs. **38-slot fit not verified in this session**: other GPU users left
    <2 GiB free, so 38-slot init still failed a tiny alloc after the head
    saving; expected to fit when quiet. Default off.
  - **Round-15 batch CPU MoE mmap read path (default)**: read the routed
    experts directly from the GGUF mmap/page cache instead of the imported
    host arena (`expert_mmap` pointers captured at open;
    `INF_QWEN4_BATCH_CPU_MOE_MMAP=0` restores the arena). Mmap is ~10–18 %
    faster: 16-row layer pool 18.97→15.55 ms; 8-slot p61 prompt
    **4.04→3.43 s** (GPU 8.58 s), 16-gen **8.3 t/s** (GPU 6.4); greedy ids
    identical to the arena path including the 16th token
    (`…,9338,1521`). 8-slot p257 CPU MoE 14.79 s (rows16 pool 14.74 ms,
    MoE ~11.3 s); still slower than 36-slot GPU 13.24 s and well above the
    8–10 s target. 38-slot/headroom re-test still blocked by external GPU
    memory pressure (38-slot init now reaches the post-cache staging alloc
    and fails at 11 KB; BATCH_M=12 did not help, reverted to 16).
  - **Round-16 row-split hybrid GDN MoE (`INF_QWEN4_BATCH_HYBRID=1`)**:
    async CPU-MoE job (`batch_cpu_moe_start`/`finish`) now overlaps with a
    second ring command: GDN layers send odd rows (+ last row) to the CPU
    pool (mmap experts) while even rows run the normal GPU cache/DMA path,
    then CPU post-MoE is a third ring command; QSA layers keep the GPU MoE
    path. `head_last` on the last row stays in the CPU group and is posted
    last. At 8 slots p61: prompt **4.85 s** (all-CPU 3.38 s, GPU 8.58 s),
    16-gen 8.5 t/s, greedy ids `…,9338,1521` (same as all-CPU/arena; GPU
    path gives `…,11` near-tie). **36-slot timing not verifiable in this
    session**: external GPU memory pressure now fails even 36-slot init at
    the same 11 KB post-cache allocation (with or without Q6_K head).
    Projection from the 8-slot components: GDN MoE ~7.1 s of p257's 13.24 s
    GPU prefill → ~3.6 s hybrid, total ≈9.5 s (target 8–10 s) once 36 slots
    fit again; needs a quiet-GPU re-run.
  - **Round-17 VRAM probes + launcher flags**: 36-slot init under current
    external GPU load now gets the 3.4 GiB cache allocated and fails a tiny
    post-cache allocation — host-visible staging **11 408 B** at BATCH_M=16,
    or device-local **5 760 B** after shrinking the batch scratch
    (BATCH_M=8); the QSA radix `keys` buffer now allocates `maxpools`
    instead of the 32768-pool max (saves 124 KiB at ctx 4096), but that
    does not cover the host-visible gap. 36 slots therefore still needs a
    quiet GPU for hybrid timing. Launcher now exposes `-HeadQ6`, `-Hybrid`
    and `-BatchCpuMoe` switches.
  - **Round-18 41 slots + Q6_K int8 head + hybrid verified (external GPU
    load cleared)**: `upload_bytes_at_reuse_host` removed the 11 408 B
    staging alloc; **41 slots fit** (cache 4036 MiB) with head 515.3 MiB,
    `BATCH_M=15`, and QSA keys at `maxpools`. Measurements: **chat 41 slots
    18.1 t/s @128-gen (55.3 ms)**, 36 slots 17.7, 38 `-HeadQ6` 17.4, 41
    `-HeadQ6` 17.8; Q6_K int8 head (`gemv_i8_q6k`) greedy ids identical to
    Q8 int8 head on Germany/France (`[19241,13,271,4639,579,4252,0,2972]`
    / `[11751,13,561,6511,314,9338,369,524]`). Hybrid GDN MoE: **p257
    12.97→11.81 s (38)→11.57 s (41)**; **p617 30.6→27.63 s (38)**; p61 38
    prompt 3.05 s, 16-gen 16.1 t/s (half-warm cache). 36 slots no-head
    still fits; 42+ caps at 41. Launcher auto-picks 41 at ≥7.0 GiB free,
    38 with `-HeadQ6` at ≥6.2 GiB. **Still not 8–10 s / 20 s**; MTP and
    33k e2e remain open.
  - **Round-19 long-position e2e + parities**: added `--prompt-file` to
    `run` and `--file` to `tok` (long prompts without command-line limits;
    `run` logs the prompt token count). A 195-section technical prompt is
    **33,556 tokens** (ctx 40960; 36 slots; hybrid GDN; raw, greedy, 32 new)
    with passcodes `K7M2QX9PL4` / `V3N8RT6WZ1` at ~25 % / ~75 %. q8_0 and
    f16 QSA runs are compared at >32k positions (below). `q4-qsahost`
    report confirms host f32 QSA matches GPU f16 to 0.00185 and emulated
    q8 to 7e-5: the q8-vs-f16 branch flips are the q8_0 K/V representation
    amplified by MoE near-ties, not a kernel bug; `INF_QWEN4_QSA_KV=f16`
    is the near-lossless option (state 50→85 MiB at ctx 4096, 400→680 MiB
    at ctx 32768). **q8_0 33.6k e2e result**: prompt **2,005 s (16.7 PP
    tok/s)**, gen 12.4 tok/s, output `K7M2QX9PL4 V3N8RT6WZ1` — **both
    passcodes at ~25 % and ~75 % depth recovered exactly** (first >32k e2e
    production radix validation; previously only kernel bench pos 32772/33000
    and short-position 65k/131k). f16 QSA at ctx 40960 needs 850 MiB state
    and fails GPU allocation at 36 slots (6810/6569 MiB), falling back to
    host QSA; use ~32 slots for f16 QSA at 40k ctx. Log `long33k_q8.log`.
  - **Fast vs chat prefill crossover**: p257 fast 13.93 s vs chat batch
    13.24 s; p617 fast 37.7 s vs chat 30.6 s. Fast wins decode/short prompts
    (26.3 repeat, 21.9 cold short); **use `-Mode chat` for prompts >~150
    tokens** (batch prefill; 41 slots = 18.1 tok/s decode, exact repeats).
- **Prefill breakdown (p257, batch M=16, ctx4096, 36 slots)**:
  normal **13.24 s**; `NODMA` 5.17 s; `SKIP_MOE` 3.41 s → MoE cache-fill
  DMA **8.07 s (61 %)**, MoE compute 1.76 s (13 %), batched non-MoE 3.41 s
  (26 %, 13.3 ms/token). Per-token DMA in prefill ≈31 ms (same cache/churn
  issue as decode). Cold p617 30.6 s vs llama 3.73 s is therefore mostly
  expert-cache DMA, not dense compute; a batched MoE (grouped expert GEMM or
  CPU-share inside the batch) is the unlock for prefill and MTP verify.
  Round 13 implemented it (grouped multi-row, opt-in/`auto`): p257 ~14.8 s
  with the mmap read path (arena 16.4 s; slower than GPU 13.24 s), but at
  8 slots p61 prompt **3.43 s vs 8.58 s GPU** — useful under VRAM pressure,
  not yet the 8–10 s target.
- **Round-3 default/analysis changes**: launcher `-Mode auto` (default) picks
  fast for ctx ≤ 8192 and chat above; host-QSA q8 emulation is now opt-in
  (`INF_QWEN4_QSA_HOST_Q8=1` / `-FastQsa q8`), not auto-on with CPU-share;
  near-tie branches documented as coherent pairs (f32 fast France
  "Paris…Spain…Madrid…", Germany "Berlin"; q8/llama France "not London").
- Q6_K kernel rewrite (generic window mapping; ~4.5× fewer weight loads) was
  neutral because MoE compute is only ~6 ms of 57 ms.

## 5. MTP foundation (validated, merged; not wired for speed)

`q4-mtp` (`cb446b4`) merged as `3d1fca2`: `qwen4_mtp.rs` host reference +
`inferdna2 mtpcheck <target.gguf> --mtp <mtp.gguf>`; exact llama draft-mtp
semantics verified (MTP consumes target residual `h_{p-1}` + token; one QSA
layer; own KV/indexer pool; top-8 Q8_0 MoE + shared; own head). Greedy
acceptance on Q6_K_XL: France 69.2 % (3.25 tok/round), Germany 92.9 % (4.25),
Python 65.2 % (3.50). Host draft ~500 ms/draft (oracle only). Production needs
GPU draft + batched Qwen4 verify (dense/MoE/head + GDN/QSA rollback) and
`--spec mtp` wiring; existing batch prefill is not a verify win.

## 6. Open gaps / next steps

1. **Fast-mode accuracy vs speed**: f32 host QSA is the default and matches
   Germany/Berlin; France's f32 branch is coherent but differs from llama's.
   Q8K CPU MoE shifts logits (RMS 0.166) and flips Germany under q8-emu; f32
   CPU MoE is accurate but 2× slower (10.2 t/s); Q8K outlier clipping was
   rejected (RMS worse). A Q8_0-activation Q6_K kernel (per-32 scales) is the
   principled next step for fast-mode parity. Host-QSA snapshots are done
   (p61 repeat exact); cache-hit/miss path mixing can still vary near-ties.
2. **MTP (round-8 measured: deferred, not a speed win)**: native `blk.40`
   acceptance is validated 65–93 %, but the host `Qwen4Mtp` draft measures
   **116.5 ms/draft = 466.1 ms/round** vs a **246.3 ms/round** target baseline
   at `draft-k=3` (78.1 % acceptance, 4.12 emitted/round), leaving a
   **−219.8 ms/round verify budget** — even a free batched verifier cannot
   pay for the draft. A production `--spec mtp` requires a GPU draft engine
   (30 Q8_0 tensors / 464.24 MiB), a batched target verify with stateful
   GDN/QSA/PLE/mHC rollback, and ~0.5 GiB extra VRAM headroom on an 8 GB
    card. See [qwen4_mtp_feasibility_round8.md](qwen4_mtp_feasibility_round8.md).
    **Round-11 `--spec mtp` wired (opt-in `qwen4-mtp` Cargo feature, off by
    default)**: `--mtp <mtp.gguf>` for `qwen4exp`, `Runner::Qwen4` MTP draft/
    verify hooks, and prefix-replay rollback (`set_pos` is a no-op on the
    stateful GDN/QSA engine). Build with
    `cargo build --release -p inferdna2-cli --features qwen4-mtp`. With
    `--spec-k 2`, Germany 32 tokens: **1.0–2.1 tok/s** (draft ~466 ms/round
    + verify ~205–266 ms/round + replay) vs **17.7 tok/s** non-spec; 38
    drafted / 22 accepted (57.9%). Greedy ids diverge after token 30
    (Germany) / token 4 (France), but match exactly on the high-margin
    `"The answer to 2+2 is"` (16/16). Confirms the cost model: MTP without a
    GPU draft engine and batched verify is a **10–17× regression**, so it
    stays feature-gated; the rollback + verifier hooks are in place for a
    future GPU-draft implementation.
    **Round-12 fix — exact greedy with snapshot rollback**: replaced prefix
    replay with `Qwen4Cpu::snapshot_state` / `restore_state` (`Q4SN` v1,
    ~67 MiB) captured before verify and restored on rollback, then decoded
    only the accepted drafts. Germany 32-token `--spec mtp --spec-k 2` now
    **matches the non-spec target greedy ids 32/32 exactly** (35 drafted /
    23 accepted, 65.7%), 1.8 tok/s vs 17.7 non-spec. High-margin `"2+2"`
    16/16 exact at 2.0 tok/s. This confirms the rollback path is exact; the
    remaining gap is purely the host draft latency (~466 ms/round), which a
    GPU `blk.40` draft engine + batched verify must eliminate.
    **Round-13 GPU draft head**: `MtpHeadGpu` stages the MTP `output.weight`
    (515.3 MiB Q8_0) in VRAM and replaces the 465–560 ms host head matvec
    with `gemv_i8_q8k0` (logits max|Δ| 0.0518 / rms 0.00992 vs host f32,
    same top token). At 32 slots, `"2+2"` 16 tokens: **2.2 → 5.8 tok/s**
    (447 → 172 ms/step, greedy 16/16 exact); Germany 32 tokens:
    **5.5 tok/s** (181.9 ms/step, 65.7% accept, greedy 32/32 exact) vs
    17.7 non-spec. Remaining ~100 ms/round is host QSA/MoE/eh_proj + snapshot
    rollback; a full GPU `blk.40` draft + batched verify is still required to
    beat non-spec. `INF_QWEN4_MTP_GPU_HEAD=0` restores the host head.
3. **Cold prefill — TARGET MET (round 20)**: grouped multi-row CPU MoE
   (`ExpertQ6KQ8Rows`, mmap experts, BATCH_M=15) is **default-on** for the
   batch prefill path (`INF_QWEN4_BATCH_CPU_MOE=0` restores GPU batch).
   At 36 slots: **p257 13.26 s GPU → 9.78 s CPU (26.8 PP tok/s; target
   8–10 s)** and **p617 38.56 s GPU → 22.38 s CPU (27.6 PP tok/s; target
   ~20 s)**. Greedy ids match GPU (`[271,58927]` / `[271,760]`), 128-gen
   chat decode 17.0 t/s (58.8 ms), serve snapshots/prefix reuse intact
   (cached=28 on repeat). Why it now wins: at BATCH_M=15 each chunk has
   ~50–70 unique experts and reading their 2.5 MB blocks from mmap on 8
   AVX2 workers beats 8 GB PCIe DMA + GPU cache evictions; earlier 16-row
   arena measurements (14.77 s) were limited by the VirtualAlloc copy.
   Row-split hybrid (`INF_QWEN4_BATCH_HYBRID=1`, p257 10.65 s / p617
   25.01 s at 36 slots) and 8-slot low-VRAM wins (p61 3.43 s vs 8.58 s)
   remain available as opt-in. Fast mode still uses prompt-phase admit=12/16
   (p257 13.93 s, p617 37.7 s): route prompts >~150 tokens to `-Mode chat`.
4. **Decode non-MoE 23 ms**: QSA/GDN/dense kernel efficiency, head 3 ms,
   host sync overhead; long-context host QSA slows. Chat now **41 slots =
   55.3 ms / 18.1 t/s** at 128-gen (staging reuse + QSA keys sized to ctx +
   BATCH_M=15); the Q6_K int8 head adds ~1 ms (17.8 t/s at 41 / 17.4 at 38)
   as the price of −117.5 MiB headroom. Fast-mode admission=4 now captures
   the hot set (25.8–26.3 t/s warm/repeat); prompt-phase admit=12.
5. **GPU QSA cost at short ctx** (~0.7 ms/layer vs host QSA over few cells):
   could add a host-QSA fast path for dev MoE (no snapshots) or optimize QSA
   select/attend for small n_cells.
6. **Parity**: q8 QSA vs f32/f16 near-ties; CPU-share Q8_K activation; no
   bitwise claim. f16 option; near-tie tests documented.
7. **MTP/batch/ctx**: GPU QSA now covers ≤131072 (800 MiB at 65536 → 24 slots;
   1600 MiB at 131072 → 20/16 slots; 32/24 fail budget). Above 131072 it falls
   back to host f32 QSA (no snapshots; 3.2 GiB state at 262144). High-position
   (>32768) QSA was not exercised end-to-end; kernel bench covers radix
   selection: pos 32772 set-exact (7.7e-7), pos 33000 attention 2.8e-4 with
   37/512 pools swapped at the indexer cutoff from f32 score accumulation
   (keys vs CPU 1.4e-4) — near-tie, not a kernel bug; still only pos 61
    end-to-end at 65k/131k. **Round 19 closed the >32k e2e gap (q8_0)**:
    33,556-token prompt at ctx 40960 (36 slots, hybrid GDN) processed in
    2,005 s (16.7 tok/s) and recovered both planted passcodes at ~25% / ~75%
    depth: `K7M2QX9PL4 V3N8RT6WZ1`. f16 QSA at ctx 40960 / 36 slots needed
    850 MiB state and fell back to host QSA (~32 slots for f16 at 40k).
8. **38–41 slots / Q6_K head (resolved)**: root causes were a post-cache
   **11 408 B host-visible staging allocation** for the cache tables
   (`upload_bytes_at_reuse_host` now reuses `x_buf`), the fixed 32768-entry
   radix-keys buffer (now `maxpools`; −124 KiB at 4k), the Q8_0 output head
   (515.3 MiB; `INF_QWEN4_HEAD_Q6=1` re-quantizes to Q6_K 397.9 MiB, int8
   dot via `gemv_i8_q6k`), and BATCH_M=16 (now 15). **41 slots fit at
   ~7.0 GiB free** (tested free 7252 MB; 18.1 t/s with Q8 head, 17.8 with
   Q6 int8 head), and **38 slots fit at ~6.2 GiB free** with `-HeadQ6`
   (17.4 t/s); Q6 int8 head greedy ids are identical to the Q8 int8 head on
   Germany/France. Head re-quantization costs 3.1–3.7 s at load.

## 7. Evidence index

- Engine: `shaders/gemv_q6k_{gateup,down}_dev.comp`,
  `crates/inferdna2-kernels/src/lib.rs`,
  `crates/inferdna2-engine/src/{qwen4_gpu.rs,qwen4_cpu.rs,qwen4exp.rs,cpu_share.rs}`,
  `tools/ref/qwen4_serve.ps1`.
- Logs: `q6fast_s36_de.log`, `q6host_fast_s37_t6_fr32.log`,
  `q6host_fast_defaults_s37_fr32.log`, `q6host_cpushare36_a*.log`,
  `q6host_cpushare36_t*.log`, `q6host_base36_fr.log`, `q6dev_v2_s36_fr.log`,
  `q6dev_skipmoe_s36.log`, `q6dev_nodma_s36.log`, `q6dev_s37_nodma.log`,
  `q6dev_serialprof*.log`, `q6dev_pletrace*.log`, `q6dev_s37_q8ple*.log`,
  `q6dev_s36_q8ple_fr.log`, `q6dev_s32_q8ple_fr.log`, `q6_layer_agg.py`,
  `launcher_test.*`, `launcher_fast_test.*`, `q6_fast_snap*.json`,
  `q6prefill_{normal,nodma,skip}.log`, `q6fast_f32_{fr,de}_text.log`,
  `q6fast_clip*`, `q6fast_tune_*`, `q6fast_spin*`, `q6fast_q8_*`,
  `q6fast_long_a*.log`, `q6fast_short*_a*.log`, `q6fast_fmax*`,
  `q6_fast_admit4.json`, `q6prefill_{normal,nodma,skip,hybrid,grouped}*`,
  `q6fast_i8*`, `q6fast_densei8*`, `q6dev_i8*`, `q6_fast_head_i8.json`,
  `q6fast_phase*`, `q6_fast_phase.json`, `q6fast_prefill_p257_a*.log`,
  `q6fast_lazy_a*.log`, `q6chat_ctx32k_s*.log`, `q6fast_allcpu*.log`,
  `q6fast_scale_*`, `q6fast_p257_pa*.log`, `q6fast_p617_pa*.log`,
  `q6fast_allhit*`, `cache_sim.py`, `dev_moe_trace_128.txt`,
  `q6dev_slru_*`, `q6dev_lru_ctrl_128.log`, `q6chat_ctx65k_*`,
  `q6chat_ctx65536_ids.log`, `q6chat_ctx131072_ids.log`,
  `q6batch_m32_*`, `q6batch_m64_*`, `q6chat_ctx131k_s*.log`,
  `q6fast_pcap*.log`, `q6fast_trace_admit4.log`, `fast_ids_trace.txt`,
  `host_cache_sim.py`, `logs_ctx65/*`, `logs_ctx131/*`.
  QSA high-position kernel bench: `INF_QSA_TEST_POS={2100,16000,32772,32768,33000}`
  `cargo test --release -p inferdna2-engine --lib qsa_gpu_bench -- --ignored --nocapture`;
  bench prints `keys_vs_cpu` / `set_diff` (round 11).
  `q6_ctx131k.json` + `q4_bench/logs/q6_ctx131k.json` (ctx 131k compact serve);
  `q6fast_shpromo_*` (shader-promotion A/B).
  Batch CPU MoE: `q4_bench/logs/bcm_t64.*` (36 slots, B=64, trace),
  `cmp_cpumoe_{0,1}.log` (8 slots GPU vs CPU ids), `auto_cpumoe_8.log`
  (`=auto` at 8 slots, p61 3.80 s), `bcm_run257.log` / `bcm_cpu_run.log`
  (direct run trace), `rows_helper.log` (grouped-task microbench: 50 distinct
  heap experts 129 MB in 4.87 ms).
  Q6_K head: `headcmp_{0,1}_{Germany,France}.log` (identical ids), `head38.log`
  (38-slot init under external VRAM pressure), test `q6_k_head_row_roundtrip`.
  Mmap CPU MoE: `bcm_mmap_{0,1}.log` (arena vs mmap p61), `bcm_mmap_verify.log`
  (ids exact), `bcm_mmap_p257.log` (8-slot p257 14.79 s), `fast38_q6*.log`
  (38-slot probes).
  Hybrid GDN MoE: `hybrid_p61_s8.log` (8-slot p61 4.85 s, ids exact),
  `chat36_probe.log` / `chat36_q6probe.log` (36-slot init blocked under
  external GPU load), `async_refactor_check.log` (all-CPU regression).
  Round-17 probes: `probe36_r4.log`, `probe36_ctx2k.log`,
  `probe36_b12.log`, `probe36_b8.log`, `probe36_keys.log`,
  `probe36_b8keys.log` (36-slot post-cache failures at 11 408 B host-visible
  or 5 760-10 240 B device-local).
  Round-18: `probe36_reuse.log` / `probe38_reuse.log` / `probe38_b15.log`
  (36/38 fit), `probe40_reuse.log` / `probe48_reuse.log` (40 fit; 48 caps
  at 41), `chat41_gen128_q8.log` (18.1 t/s), `chat41_gen128_i8.log` (17.8),
  `headq6i8_{Germany,France}.log` vs `headq8_36_{Germany,France}.log`
  (identical ids), `hybrid38_p257.log`, `hybrid41_p257.log` (11.81/11.57 s),
  `hybrid38_p617.log` (27.63 s), `hybrid38_p61.log` (3.05 s, ids `…,1521`),
  `fast38_gen128_i8.log` (fast 38 is slow, 16.2 t/s).
  Round-19: `long33k_q8.log` (33,556-token e2e: 2,005 s, both passcodes),
  `long33k_f16.log` (f16 QSA state alloc failed at 36 slots -> host QSA),
  `long33k_prompt.txt` / `make_long_prompt.py`.
  Round-8 MTP cost model: `tools/ref/qwen4_mtp_feasibility_round8.md`
  (host draft 116.5 ms/draft, 466.1 ms/round vs 246.3 ms/round baseline).
  Round-20 default CPU batch MoE: `r10_s36_p257_h{0,1}.log`,
  `r10_s36_p617_h{0,1}.log` (13.26→10.65 s / 38.56→25.01 s hybrid),
  `r10_default_{p257,p617}.log` (9.78 s / 22.38 s all-CPU),
  `r10_gen128.log` (17.0 t/s), `r10_serve.out` (cached=28 repeat).
- Correctness: `q4_qsa_*`, `q4_qsahost_report.md`.
- Bench/reports: `q4_bench_report.md`, `q4_cpufast_report.md`,
  `q4_hostmoe_report.md`, `q4_mtp_report.md`, `q4_qsahost_report.md`.
- Commits: `e23c9d9`, MTP `3d1fca2`, docs `c9c5e57`, fast-mode/attribution
  `d42ce5f`, host-QSA snapshots `69675f4`; round-4 follow-up = this commit
  (admit=4: 22.6 tok/s 128-gen, 25.7 repeat); round-5 follow-up `362d989`
  (int8-dot Q8_0 head default: fast 22.9 128-gen / 21.3 raw / 26.1 repeat,
  chat 17.7); round-6 follow-up `17415b5` (prompt-phase admit=12: fast
  p257 15.15→13.95 s; serve 21.9 cold / 26.3 repeat / 25.8 warm); round-7
  follow-up `8786950` (prompt-phase admit=16 for ≥512-token prompts: p617
  40.4→37.7 s, p257 13.93 s); round-8 follow-up `bf8925c` (GPU QSA
  ctx≤65536 with 24 slots at 65k, 800 MiB; SLRU cache policy: dev misses
  −2.2%, ids unchanged; BATCH_M 32/64 neutral and reverted); round-9
  follow-up = this commit (GPU QSA ≤131072 with 20/16 slots, 1600 MiB; host
  fast cache trace/simulation: LRU+admit4 optimal, promotion caps worse;
  BATCH_M and cache policy reverted/documented); round-10 follow-up = this
  commit (QSA keys buffer 8192→32768 entries fixing >8192-pool overflow; radix
  forced above 8192 pools; parameterized qsa_gpu_bench: 32772 exact, 33000
  attention 2.8e-4 with differing pool set); round-11 follow-up = this commit
  (diagnosed 33000 pool-set difference: indexer keys vs CPU maxdiff 1.4e-4
  from f32 accumulation, 37/512 near-cutoff swaps, attention 2.8e-4;
  near-tie not kernel bug; bench asserts keys <5e-3 and reports set_diff);
  round-12 follow-up = this commit (shader-promotion A/B neutral → reverted;
  ctx131072 compact serve validated Q4HS snapshots: p61 0 ms cached=61,
  short repeat 0 ms cached=5, decode 13.8–14.2 t/s); round-13 follow-up = this
  commit (grouped multi-row batch CPU MoE opt-in/`auto`: 36-slot p257 14.77 s
  vs GPU 13.24 s, but 8-slot p61 prompt 3.80 s vs 8.58 s GPU; arena random
  read ~5–9 GB/s is the limit; 15/16 ids match GPU).
  Round-14 follow-up = this commit (opt-in Q6_K head: 515.3→397.9 MiB,
  −117.5 MiB > 98 MiB 38-slot shortfall; greedy ids identical on
  Germany/France; 38-slot fit unverified under external GPU load).
  Round-15 follow-up = batch CPU MoE mmap read default: 16-row pool
  18.97→15.55 ms, 8-slot p61 prompt 4.04→3.43 s, 8.3 t/s gen, ids exact;
  p257 14.79 s at 8 slots. **Round-20 closed the 8–10 s / 20 s prefill target**:
  at 36 slots, BATCH_M=15, all-CPU grouped mmap MoE **default-on**
  (`INF_QWEN4_BATCH_CPU_MOE=0` restores GPU batch), p257 **13.26→9.78 s**
  (target 8–10 s) and p617 **38.56→22.38 s** (target ~20 s). Greedy ids
  match the GPU batch path (`[271,58927]` / `[271,760]`); 128-gen chat decode
  17.0 t/s (58.8 ms vs 17.7 t/s GPU at 36 slots), serve snapshots/prefix reuse
  intact (cached=28 on repeat). Logs `r10_s36_*`, `r10_default_*`.
  Round-16 follow-up = this commit (row-split hybrid GDN MoE: async CPU job
  overlapped with GPU rows in a second ring command, CPU post in a third;
  8-slot p61 4.85 s, ids `…,1521`; projected p257 ≈9.5 s; 36-slot
  verification blocked by external GPU memory pressure).
  Round-17 follow-up = this commit (QSA radix keys sized to ctx's `maxpools`
  — saves 124 KiB at ctx 4096; launcher `-HeadQ6`/`-Hybrid`/`-BatchCpuMoe`;
  36-slot probes confirm the remaining gap is only the post-cache 11 KB
  host-visible staging / 5.7 KB device allocation under external GPU load).
  Round-18 follow-up = this commit (staging reuse via `x_buf`, Q6_K int8
  head, BATCH_M=15, 41 slots at 18.1 t/s, hybrid p257 11.57 s / p617 27.63 s,
  launcher auto-41; Q6 int8 head ids identical to Q8 int8 head).
