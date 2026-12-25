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
| Qwen35 dense | `S:\qwen4\Qwen3.5-4B-UD-Q5_K_XL.gguf` (3.08 GiB) | Vulkan hybrid, CPU fallback | Mature; ~24.5 ms/step (40.8 tok/s) |
| Qwen35-MoE | `S:\qwen4\Cyber-Tiel-Coder-35B-A3B-MTP-UD-IQ3_XXS.gguf` (12.67 GiB) | Vulkan hybrid MoE | Mature; ~39 ms/step (25.7 tok/s); MTP wired |
| Muse-Glimmer-1.5-30B | `S:\qwen4\Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_XXS.gguf` (10.42 GiB) + DFlash2 draft + `mmproj` | CPU AVX2 + Vulkan layer offload (`--ngl`), GPU verify/prefill opt-in; **r133 packed Q4_K DFlash draft (2.5 GiB RAM)** | Mature; ~230–250 ms/step, DFlash2/prompt-lookup, vision, serve; **r133 packed draft: draft 778→605 ms (−22 %), 16-gen 2168→1990 ms (−8.2 %)**; `INF_MUSE_GPU_VERIFY=1` opt-in (verify 1916→1351 ms, 16-gen 2729→2163; short-DFlash near-tie caveat); prefill gate m≤16 |
| Qwen4-35B-A3B (`qwen4exp`) | `S:\qwen4\qwen4-35b-iq3\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` (2 shards, 34.7 GiB) | Vulkan dense/MoE/QSA/GDN/PLE/head | Mature; **~32.5–33 ms/step** 48-gen, prompt ~284 ms, prefix reuse; **r132 batch default ON ≥24 tokens; r133 QSA fast path: 2058 45.0→41.5 s (−7.8 %), 4096 96.9→86.9 s (−10.3 %), snapshots PASS, identical greedy** (cache slots max 90/u32; grouped MoE/MTP not implemented) |
| femto-mini-1.0_26B (`inkling2_loop`) | `S:\qwen4\femto-mini-1.0_26B.gguf` (5.76 GiB) | CPU reference (`FemtoCpu`) + **GPU engine default for run/chat/serve since r133** (`--femto-cpu`/`INF_FEMTO_GPU=0` = CPU reference; Vulkan/alloc fallback); upload-overlap pipeline | Oracle ids; **GPU Hello16 120.9 ms/tok** (vs 144.8 r132; −16.3 %), prompt1 129.5, default-ctx Hello4 141.2; 1849 slots/3072 MiB; Hello 16/16 + prompt1 8/8 exact; snapshots replay (cached 0) |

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
  fallbacks; `INF_QWEN4_BATCH` layer-major B=16 prefill (round 130; **round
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
  PASS (cached 62/62 etc). Not implemented/closed: cache slots >90 blocked by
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
- **femto GPU (rounds 131–133):** since round 133 **GPU is the default** for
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
  cold 758 ms/fwd (upload 678 = S: disk). Pool 4096 not made default (<1 GiB
  at ctx4096; c3072 already 0 evictions for Hello16).
- **Muse GPU verify/prefill + packed draft (rounds 131–133):**
  `INF_MUSE_GPU_VERIFY=1` (opt-in; verify m≤16 + head on GPU) and
  `INF_MUSE_GPU_PREFILL=1` (prompt chunks **m≤16 by default**,
  `INF_MUSE_GPU_PREFILL_MAX` 1..64; 64 = r131 all chunks). Back-to-back on
  the 55-tok p2 (r132): verify 1916.0→1350.9 ms, 16-gen 2729.0→2163.4 ms,
  14/14 ids identical; prompt-lookup 2927→2391 ms; short prefill 1401.7→
  1157.1 ms; p2 55-tok stays CPU. **Round-133 packed Q4_K DFlash draft**
  (automatic; `muse_dflash.rs` + `muse_cpu.rs`): Q4_K weights stay packed
  (1.44 GiB), RG8 tiled dequant + AVX2 dot; BF16 selector tables raw; RAM
  ~2.5 GiB vs ~11 GiB; draft **778.6→604.7 ms (−22 %)**, 16-gen
  **2168→1990 ms (−8.2 %)**; root A/B base 2177.4 → new 1789.2/1765.8 ms
  (ids identical `[589,…,290]`, 14/14). **GEMM variants negative/reverted:**
  aligned/n32/m8 bit-exact but slower e2e (n32 ffn +10–18 %, gen 2260 vs
  2292); LDS variant parity-clean but noise-level → reverted to r131 kernel.
  Verify stays opt-in: exact failing short-DFlash case (CPU
  `[13796,26,589,7963,323,11698,373,13796]` vs GPU `[13796,26,589,7963,323,
  26049,373,30827]`, GPU == base greedy; token 5 near-tie 0.0018 vs 0.0765).
  Draft-on-GPU blocked by VRAM (1.75 GB doesn't fit free ~1.2 GB); chunk
  attention only ~30 ms; CPU 21 layers ~560 ms. Reports `muse_gpu_r133.md`.
- **Qwen3-30B cache:** **default `--expert-cache-mib 6144` since round 132**
  (CLI + serve); IQ3_XXS 68–69 slots/layer, −3–4 % decode step vs old 5632/65
  (r130; identical ids); Q4_K_M auto-caps to 41 slots (vs 40; −6.7 % misses,
  −4.5 % upload, identical ids; r132); `INF_MOE_CACHE_FIT=1` stays opt-in
  auto-fit (default off; 6144 reaches the same slots with fewer failed
  allocs); load-time/Q4-IO caveats in OPERATIONS.
- **femto GPU (rounds 131–132):** `--femto-gpu` on `run`/`chat` or
  `INF_FEMTO_GPU=1` (serve via env; default off, falls back to CPU if GPU
  init/alloc fails); LRU expert-slice cache `INF_FEMTO_GPU_EXPERT_MB` (default
  min(free−384 MiB, 3072 MiB) → **1849 slots/3071 MiB** here; 0 ⇒ min 8 slots;
  alloc failure halves+retries and was exercised live). **Hello 16/16 and
  prompt1 8/8 exact; 121.2–123.5 ms/tok Hello16** (vs 145.0 r131), prompt1
  97.4–100.0 (vs 181.6), default ctx4096 Hello4 119.1 (vs 132.9); merged
  phase2(i)+phase1(i+1) submit + direct-mapped host meta; 79.7 % hits, upload
  129.6 MB/tok; per-visit 8/8-hit 1.31 ms; snapshots replay;
  `INF_FEMTO_GPU_TRACE`/`INF_FEMTO_GPU_CACHE_TRACE`.
- **Muse GPU verify/prefill (rounds 131–132):** `INF_MUSE_GPU_VERIFY=1` runs
  offloaded layers' verify matmuls (+ head) on GPU (DFlash/prompt-lookup
  chunks m≤16); `INF_MUSE_GPU_PREFILL=1` GPUs prompt chunks **m≤16 by default**
  (`INF_MUSE_GPU_PREFILL_MAX` 1..64; 64 = r131 all chunks); opt-in, default
  off. Back-to-back r132 on the 55-tok p2: verify **1916→1351 ms (−29.5 %)**,
  16-gen **2729→2163 ms (−20.7 %)**; prompt-lookup 2927→2391 ms; short
  prefill 1401.7→1157.1 (−17.4 %); p2 55-tok stays CPU; ids identical on p2
  n16 + prompt-lookup; short-prompt DFlash near-tie caveat → keep opt-in. The
  r132 LDS/SoA GEMM variant was parity-clean but not a reliable win → reverted
  (docs/MODELS/muse.md).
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
documented subset (round 129; r132 **`const`, `minLength`/`maxLength` in Unicode
code points, exact-decimal `minimum`/`maximum`/`exclusiveMinimum`/
`exclusiveMaximum` incl. draft-04 boolean, `minProperties`/`maxProperties`**;
r133 **`pattern` (regex subset), `format` (date-time/date/time/email/uuid/
ipv4/ipv6/hostname), `multipleOf` exact decimal, `uniqueItems` scalar arrays,
`anyOf`/`oneOf`/`allOf`/`not` literal/scalar subsets, leading-whitespace cap 32
bytes**; byte/NFA grammar + token mask; streaming; order-preserving properties;
schema-constrained, no general JSON Schema; live 53/53 checks),

sampling (`temperature`, `top_p`, `top_k`, `min_p`, penalties, `seed`, `stop`,
`stop_token_ids`, `echo` on completions), `n` choices 1..=8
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
(answers/calls identical ON/OFF; tool sanitize overrides 1/2); think turns
excluded as unsafe (Qwen3 strips/relocates think scaffold; Qwen4 high-effort
reasoning not returned). Qwen3 non-think's think scaffold is not part of
history rendering. Full details and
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
| Qwen35-4B Q5_K_XL | 24.5 ms/step (40.8 tok/s) | prompt ~115 ms |
| Qwen35-MoE 35B-A3B IQ3_XXS | 39.0 ms/step (25.7 tok/s) | prompt ~304 ms short; MTP wired; p2 16-gen ~2.63 s vs llama 4.71 s |
| Muse-Glimmer-1.5-30B IQ3_XXS | 230–250 ms/step (short 8-gen 233.7 ms) | prompt ~1.2 s warm short / ~3.4 s p2; DFlash2 k14 14/14 accepted; **r133 packed draft: draft 778→605 ms, 16-gen 2168→1990 ms (−8.2 %), RAM 2.5 GiB**; `INF_MUSE_GPU_VERIFY=1` opt-in: verify 1916→1351 ms, 16-gen 2729→2163 ms |
| Qwen4-35B-A3B IQ3_XXS | **32.5–33 ms/step** 48-gen (q8 K/V; f16 ~32.8–32.9) | prompt ~284 ms; 2058-tok: 52.6 s prefill / 32.7 ms/step (r122 split-K); **r130 batch: 46.6 s; r133 default batch + QSA fast path: 45.0→41.5 s (−7.8 %)**, 4096 96.9→**86.9 s (−10.3 %)**, snapshots PASS, identical greedy; 8000 213.3 s / 32.2 ms; 16000 451.8 s / 34.5 ms; 32000 1026.5 s / 41.2 ms |
| femto-mini-1.0_26B PTQ1_0 | ~4.25 s/token warm CPU (16 threads; in-run 1.44 s/token); **GPU default since r133: Hello16 120.9 ms/token** (vs 144.8 r132; −16.3 %), prompt1 129.5, default ctx4096 Hello4 141.2; `--femto-cpu` CPU ref; 1849 slots/3072 MiB; Hello 16/16 + prompt1 8/8 exact | prompt1 5 tok ~14.5 s CPU / GPU prompt ~0.18–0.4 s; upload overlap: 135 MB/tok, host copy ∥ PCIe |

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
