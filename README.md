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
| Qwen3-30B-A3B | `models\Qwen3-30B-A3B-IQ3_XXS.gguf` (11.38 GiB, profile auto-load) | Vulkan MoE streaming | Mature; ~33 ms/step; 26–28 tok/s 64-gen; **default `--expert-cache-mib 6144` since r132** (IQ3 68–69 slots; Q4_K_M auto-caps 41; ids identical; −3–4 %/step) |
| ERNIE-4.5-21B-A3B | `S:\qwen4\ERNIE-4.5-21B-A3B-Thinking-UD-IQ3_XXS.gguf` (not currently on disk) | Vulkan MoE streaming | Supported/tested round 23; ~18.7 tok/s |
| Qwen35 dense | `S:\qwen4\Qwen3.5-4B-UD-Q5_K_XL.gguf` (3.08 GiB) | Vulkan hybrid, CPU fallback | Mature; ~24.5 ms/step (40.8 tok/s) |
| Qwen35-MoE | `S:\qwen4\Cyber-Tiel-Coder-35B-A3B-MTP-UD-IQ3_XXS.gguf` (12.67 GiB) | Vulkan hybrid MoE | Mature; ~39 ms/step (25.7 tok/s); MTP wired |
| Muse-Glimmer-1.5-30B | `S:\qwen4\Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_XXS.gguf` (10.42 GiB) + DFlash2 draft + `mmproj` | CPU AVX2 + Vulkan layer offload (`--ngl`), GPU verify/prefill opt-in | Mature; ~230–250 ms/step, DFlash2/prompt-lookup, vision, serve; **r131/r132 `INF_MUSE_GPU_VERIFY=1`: p2 verify 1916→1351 ms, 16-gen 2729→2163 ms; prefill gate m≤16** |
| Qwen4-35B-A3B (`qwen4exp`) | `S:\qwen4\qwen4-35b-iq3\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` (2 shards, 34.7 GiB) | Vulkan dense/MoE/QSA/GDN/PLE/head | Mature; **~32.5–33 ms/step** 48-gen, prompt ~284 ms, prefix reuse; **r132 `INF_QWEN4_BATCH` default ON for prompts ≥24 tokens** (2058 46.3 s; −7–8 % quiet, 4096 −7.1 % r130; r131 QSA/mHC attempts slower → reverted) |
| femto-mini-1.0_26B (`inkling2_loop`) | `S:\qwen4\femto-mini-1.0_26B.gguf` (5.76 GiB) | CPU reference (`FemtoCpu`) + GPU engine (`FemtoGpuForward` + expert cache; `--femto-gpu`/`INF_FEMTO_GPU=1`, opt-in) | Oracle ids; CPU ~4.25 s/tok; **GPU `--femto-gpu` ~143–145 ms/tok** (79.7 % cache hit; Hello 16/16, prompt1 8/8 exact; r131); no GPU snapshots |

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
  fallbacks; `INF_QWEN4_BATCH` layer-major B=16 prefill (round 130; GDN qkv/ssm_out
  batched; **round 132 default ON for prompt chunks ≥24 tokens**, `=0` off,
  `=1` forces; device-local batch scratch; 2058 46.3 s vs off 56.0 in a
  loaded same-window run, −7–8 % quiet, 4096 −7.1 % r130; identical greedy;
  short prompts <24 stay token path; r131 QSA/mHC attempts were +2.2–2.7 s
  slower → reverted; `INF_QWEN4_BATCH_DEBUG=1` logs policy);
  `INF_SNAP_DEBUG=1` for prefix-reuse snapshots.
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
  `chat`/`serve`; YaRN auto-enabled only when `--ctx` exceeds native context.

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
documented subset (round 129; **round 132 adds `const`, `minLength`/`maxLength`
(Unicode code points), exact-decimal `minimum`/`maximum`/`exclusiveMinimum`/
`exclusiveMaximum` (draft-07 + boolean draft-04), `minProperties`/`maxProperties`**;
byte/NFA grammar + token mask; streaming; order-preserving properties;
schema-constrained, no general JSON Schema),

sampling (`temperature`, `top_p`, `top_k`, `min_p`, penalties, `seed`, `stop`,
`stop_token_ids`), `n` choices (round 130; non-streaming chat/completions), `logit_bias` (round 127), `usage` with `cached_tokens`, GGUF Jinja chat templates (`enable_thinking`), OpenAI `tools` /
`tool_choice` pass-through with `<tool_call>` parsing into `message.tool_calls`
+ tool-result round-trips (non-streaming; **round-131 incremental streaming
tools**: prose deltas as generated, JSON name/start chunk + argument fragments
at argument/top-level close, XML calls at block close; round-129 prose around
`<tool_call>` kept as `content`), and Muse vision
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
canonical generations show delta 0 (Qwen4 43→43, Qwen3 21→21), but a forced
non-canonical Qwen4 turn (`logit_bias` `"is"`×24 → 24 ids vs 12 re-encoded)
gave **cached 36→59 (+23), new 33→22, identical output** (round 132 demo);
Qwen3 non-think's think scaffold is not part of history rendering. Full details and
caveats: [docs/OPERATIONS.md](docs/OPERATIONS.md) and
[docs/STATUS.md](docs/STATUS.md).

## Current performance snapshot

Same-machine measurements (RX 6600M 8 GiB, desktop loaded; treat as ±5–10 %,
see the model pages and history for exact windows/conditions):

| Workload | Decode | Prompt / notes |
|---|---|---|
| Qwen3-0.6B Q4_K_M | ~210–240 tok/s | ~1.1 s cold load; serve 17-tok + 8-gen ≈ 0.1 s |
| Qwen3-30B-A3B IQ3_XXS | ~33 ms/step; **30.4 ms/step / 14.6 misses/tok** at 128-gen with 6144 MiB cache (r130; 31.3/18.9 at 5632); **6144 default since r132**; Q4_K_M auto-caps 41 slots (misses −6.7 %, ids identical) | p2 70–160 tok/s prefill with profile; expert misses ≈ PCIe-bound |
| ERNIE-4.5-21B-A3B IQ3_XXS | ~18.7 tok/s | 42 tok/s prefill |
| Qwen35-4B Q5_K_XL | 24.5 ms/step (40.8 tok/s) | prompt ~115 ms |
| Qwen35-MoE 35B-A3B IQ3_XXS | 39.0 ms/step (25.7 tok/s) | prompt ~304 ms short; MTP wired; p2 16-gen ~2.63 s vs llama 4.71 s |
| Muse-Glimmer-1.5-30B IQ3_XXS | 230–250 ms/step (short 8-gen 233.7 ms) | prompt ~1.2 s warm short / ~3.4 s p2; DFlash2 k14 14/14 accepted; **r131/r132 `INF_MUSE_GPU_VERIFY=1`: p2 verify 1916→1351 ms, 16-gen 2729→2163 ms; prefill GPU gate m≤16** |
| Qwen4-35B-A3B IQ3_XXS | **32.5–33 ms/step** 48-gen (q8 K/V; f16 ~32.8–32.9) | prompt ~284 ms; 2058-tok: 52.6 s prefill / 32.7 ms/step; 4096-tok ctx8192: 104.8 s / 30.2 ms/step (r128 rows on; 109.2 s / 31.4 rows-off); 8000: 213.3 s / 32.2 ms; 16000: 451.8 s / 34.5 ms; 32000: 1026.5 s / 41.2 ms; **r130 batch: 2058 46.6 s, 4096 96.6 s (−7.8/−7.1 %); r132 default ON ≥24 tokens: same-window 2058 56.0→46.3 s (loaded); r131 QSA/mHC attempts slower → reverted** |
| femto-mini-1.0_26B PTQ1_0 | ~4.25 s/token warm CPU (16 threads; in-run 1.44 s/token); **GPU `--femto-gpu` ~121–124 ms/token r132** (Hello16; prompt1 97–100 ms/tok; default ctx Hello4 119.1; pool 3072 MiB/1849 slots; 79.7 % hit; Hello 16/16 + prompt1 8/8 exact; opt-in) | prompt1 5 tok ~14.5 s warm, ~125 s cold (5.76 GiB read); GPU upload 129.6 MB/tok, 0 evictions at 3072 MiB |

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
