# Qwen4-35B-A3B UD-Q6_K_XL — llama.cpp baseline vs `inferdna2` host-MoE benchmark

**Date:** 2026-12-27 23:03 – 2026-12-28 00:20 (Australia/Sydney) · **Author:** q4-bench (benchmark agent)
**Scope:** decide whether `Qwen4-35B-A3B-UD-Q6_K_XL` (+ `mtp-Qwen4-35B-A3B-Q8_0.gguf`) should become the new standard/fast model on this box; replicate the user's llama.cpp numbers; characterise `inferdna2`'s host-MoE path; recommend an out-of-box config; leave a reusable A/B harness.
**Constraint:** no repository source/docs/tracked files edited, nothing committed. All artifacts are under `tools\ref\scan_work\q4_bench\`.

**Bottom line (short):**
- The user's **~25 t/s** is reproducible, but only as **llama.cpp MTP + greedy + warm + long-enough generation**: 5-token prompt, prompt cache warm, 128 generated tokens → **24.5 t/s** (draft acceptance 0.60); 32 tokens → **20.8**; cached 61/617-token prompt, 64 tokens → **22.3 / 22.5**. With `temp 1.0` (the user's server default) the number is **seed/trajectory-dependent: 12.3–27.8 t/s**, because MTP acceptance swings 0.23–0.78. Without MTP it is a flat **16.4–17.3 t/s**. Chat (reasoning on) hits **31.7 / 27.5 t/s** with MTP because acceptance is 0.85 / 0.69.
- The current `inferdna2` host-MoE path (baseline `f1747c6`), ctx 4096, greedy: **32 slots** → **18.9–19.5 t/s** short decode (5-token prompt), **15.1 t/s** after a 61-token prompt, **13.6 t/s** at 262, **11.6 t/s** at 617; **38 slots** (quiet desktop, ~0.5–0.7 GB headroom) → **20.5 t/s** short / 48.7 ms step, the best stable config measured. **`--ctx 131072` has no penalty at short context** (18.73 vs 18.45 t/s, same 16 s load, QSA state on host) — the prior check's 14.7 t/s was almost certainly contention; decode falls with **actual sequence length**, not `--ctx`. **No prompt cache** (every repeat/multi-turn replays the full prompt), **no MTP**; prefill is **~16 t/s** for 61 tokens (3.76 s), **15.0 t/s** for 262 (17.5 s), **13.8 t/s** for 617 (44.8 s) versus llama's **28 → 165 t/s** batching plus cache hits. At 32 slots it is **~75–80 % of llama-MTP decode** for short prompts (84 % at 38 slots), **~68–76 %** after a 61-token prompt, and **~56–65 %** at 617 tokens; the gap is largest on prefill/cache and on long contexts.
- The host path's ~54 ms step splits roughly **~25 ms expert-cache DMA** (62 misses/token = 153 MB/token at ~6.4 GB/s PCIe, lead's `q4_hostmoe` instrumentation) + **~26 ms non-MoE** (host GDN/QSA attention, head, PLE, mixes) + **~3 ms MoE GEMV kernels**. The `INF_QWEN4_PROF` `moe=` field only measures submit time when the deferred submit is on and the wait is charged to the next stage; the sync-split measurement exposes it (`moe≈51 ms`, `attn≈20 ms`). So **more expert-cache slots is the main lever inside this path** (41 slots measured 48.4 ms/20.7 t/s once vs 55.3 ms/18.1 t/s at 32, but 40/41 do not fit reliably; 38 is the quiet-desktop ceiling). Larger wins need the **GPU-decided Q6_K path** (root), **CPU-share of missed experts** (lead's prototype), **MTP**, or **prefix snapshots**.
- **Recommendation (final):** use `INF_QWEN4_HOST_MOE=1`, `INF_QWEN4_CACHE_SLOTS=32` by default and **38** when the desktop is quiet, `--ctx 131072` (free at short context; no reason to cap at 4096 unless RAM matters); keep llama.cpp as the faster server for this pack; do not standardise on Qwen4 Q6_K as "fast model" on the current host path alone — see §4 for the wrapper and verdict.

---

## 0. Environment, binaries and method

| item | value |
|---|---|
| CPU / RAM | AMD Ryzen 7 5700X (8 cores / 16 threads), 95.9 GiB RAM |
| GPU | AMD Radeon RX 6600M, 8 GiB, driver 32.0.21045.29003 |
| Desktop GPU baseline | ~1.15–2.0 GB dedicated (`dwm` ~1.2 GB, `steamwebhelper` ~0.36, `chrome` ~0.3, `msedgewebview2` ~0.2, `FanControl` ~0.08) |
| Model | `c:\llm\Qwen4-35B-A3B-UD-Q6_K_XL-0000{1,2}-of-00002.gguf` — 28.36 + 20.27 GiB, Q6_K routed experts (2 shards) |
| MTP draft | `c:\llm\mtp-Qwen4-35B-A3B-Q8_0.gguf` — 1.87 GiB |
| llama.cpp | `s:\qwen4\llama\llama-server.exe`, version 1.2.0-dev **build 13729**, commit `a7309679f` |
| inferdna2 baseline | `q4_bench\inferdna2_base_f1747c6.exe` — frozen copy of `target\release\inferdna2.exe` mtime **2026-12-27 22:46:11**, `git rev-parse HEAD` = **f1747c6133a1**; sha256 `6B2844CFDD7A89AB48462263199050C3A68719E5743D5ADB358A76EA5F560D2F` |
| inferdna2 improved | **not frozen / no stable winner during the window**: `target\release\inferdna2.exe` was rebuilt several times (last seen 00:03:49) and is what the lead's prototypes ran from; none beat baseline 38 slots (see §3). A/B recipe ready. |

**Hardware discipline.** Every GPU run went through `python tools\ref\scan_work\gpu_lock.py <wait> -- <cmd>` (llama and inferdna2 both use the GPU). The harness itself does not lock; `bench.ps1` wraps it. No process was killed except the ones this agent started. VRAM was sampled from `\GPU Adapter Memory(*)\Dedicated Usage` and `\GPU Process Memory(*)\Dedicated Usage`, plus a 5 s timeline (`logs\vram_timeline.csv`).

**Contamination caveat (important for anyone re-running).** Host-MoE Qwen4 decode is CPU-sensitive: host GDN/QSA attention runs on the CPU inside the step, so a concurrent `cargo`/`rustc` build cuts throughput 4–10×. Two `inf-serve` runs were discarded for exactly this reason:

| run | window | what happened | evidence |
|---|---|---|---|
| `inf_serve_ctx4k_s32` | 23:37–23:40 | `cargo`/`rustc` burst | short 32-gen decode fell to **3.9 t/s**, p617 64-gen to **3.0 t/s**; VRAM steady 7133 MB, load normal 16.6 s |
| `inf_serve_ctx4k_s32_clean1` | 23:46–23:53 | `cargo`/`rustc` started 23:50:25 mid-run | first 4 requests already 3.8 t/s; p257_cold prefill 30.2 s (vs 17.2 s clean), p257_repeat 112.1 s, p61 warm 15.9 s; killed at 23:53 to release the lock |

Both are excluded from all tables (and `analyze.py` ignores them by tag). `bench.py` now runs a `ContentionMonitor` (samples `tasklist` for `rustc.exe`/`cargo.exe` every 2 s) and records `contention.build_seen_pct` / `likely_contaminated` in every JSON; `--wait-quiet N` waits up to N s for builds to stop before starting. Use these when re-running. All headline numbers below are from windows without `cargo`/`rustc` (verified from the timeline and the monitor where available).

**Prompt set** (`prompts.json`; token counts measured with the model's tokenizer via `inferdna2 tok`):

| key | description | tokens |
|---|---|---|
| `p5` | `"The capital of France is"` | 5 |
| `p61` | four capitals + list/explain instruction + "Be concise and fully accurate." | 61 |
| `p257` | Roman-engineering + coral-reef paragraphs + "Summarize this passage in two sentences." | 262 (closest clean build to the ~257 target) |
| `p617` | cartography + Roman + coral + astronomy + telescope paragraphs + summarise instruction | 617 exactly |
| `chat1` / `chat2` | `"Hi there!"` / `"What is 2 + 2?"` | 3 / 8 (chat template adds system+assistant markers) |

Raw completions use `--raw` for `inferdna2 run` and `/v1/completions` for `inferdna2 serve` and llama `/completion`; chat uses the model's Jinja chat template.

---

## 1. llama.cpp baseline — reproducing the user's ~25 t/s

Exact user command (MTP variant; no-MTP drops `-md`, `--spec-type`, `--spec-draft-n-max`, `--spec-draft-type-k/v`):

```
llama-server.exe -m c:\llm\Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf ^
  -md c:\llm\mtp-Qwen4-35B-A3B-Q8_0.gguf --spec-type draft-mtp --spec-draft-n-max 3 ^
  -ngl 99 -ngld 99 --cpu-moe -ot per_layer_token_embd=CPU --load-mode none -fa on ^
  -c 131072 -t 8 --threads-batch 8 -np 1 -b 1024 -ub 1024 ^
  --cache-type-k q4_0 --cache-type-v q4_0 --spec-draft-type-k q4_0 --spec-draft-type-v q4_0 ^
  --jinja --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --port 8080 ^
  --no-reasoning-preserve --alias Qwen4-35B-A3B-UD-Q6_K_X
```

Method: server started once per MTP/no-MTP; requests are sequential; per-request JSON body overrides temperature/seed/`n_predict`/`ignore_eos`; prompt cache on (`cache_prompt: true`). Timings below are llama-server's own (`timings.prompt_*`, `timings.predicted_*`), with draft acceptance from `timings.draft_n_accepted / draft_n` (cross-checked against the server's `draft acceptance = ...` log line). Warm-up: the server loads in 11.6–13.6 s; "cold" = first request ever in that process; "warm" = prompt-cache hit on the same prompt (llama re-evaluates ~4 tokens / ~0.15 s).

### 1.1 MTP vs no-MTP matrix (temp 0 greedy unless noted; logs `llama_mtp_v2`, `llama_nomtp_v2`)

| request | prompt tok | kind | MTP prompt ms | MTP prefill t/s | MTP gen tok | MTP gen t/s | MTP draft acc | no-MTP prompt ms | no-MTP gen t/s | MTP gain |
|---|---|---|---|---|---|---|---|---|---|---|
| short_cold | 5 | cold | 1192.1 | 4.2 | 32 | 18.5 | 18/37=0.49 | 1081.0 | 16.7 | +11% |
| short_warm_32 | 4 | warm | 152.2 | 26.3 | 32 | 20.8 | 18/37=0.49 | 145.3 | 16.6 | +25% |
| short_warm_128_eos | 4 | warm | 152.5 | 26.2 | 40 | 20.1 | 22/51=0.43 | 154.2 | 17.1 | +17% |
| **short_warm_128** (ignore_eos) | 4 | warm | 152.9 | 26.2 | 128 | **24.5** | 81/136=0.60 | 153.0 | 17.3 | **+42%** |
| short_warm_128_r2 | 4 | warm | 150.6 | 26.6 | 128 | 24.5 | 81/136=0.60 | 149.2 | 17.2 | +43% |
| short_temp1_seed12345 | 4 | warm | 153.1 | 26.1 | 32 | 12.3 | 12/53=0.23 | 150.0 | 16.7 | −26% |
| short_temp1_seed12345_r2 | 4 | warm | 155.3 | 25.8 | 32 | 14.5 | 12/53=0.23 | 145.0 | 16.7 | −13% |
| short_temp1_seed777 | 4 | warm | 154.5 | 25.9 | 32 | **27.8** | 21/27=0.78 | 148.3 | 16.4 | +69% |
| short_temp1_128_seed12345 | 4 | warm | 152.2 | 26.3 | 128 | 17.8 | 63/189=0.33 | 149.4 | 17.3 | +3% |
| p61_cold | 60 | cold | 2160.0 | 27.8 | 16 | 19.5 | 9/16=0.56 | 2113.1 | 15.9 | +22% |
| p61_warm_16 | 4 | warm | 165.2 | 24.2 | 16 | 19.8 | 9/16=0.56 | 156.5 | 16.0 | +23% |
| p61_warm_64 | 4 | warm | 159.3 | 25.1 | 64 | 22.3 | 38/73=0.52 | 150.2 | 17.0 | +31% |
| p61_temp1_seed12345 | 4 | warm | 154.3 | 25.9 | 16 | 19.8 | 9/16=0.56 | 148.1 | 16.0 | +24% |
| p257_cold | 262 | cold | 2912.8 | 89.9 | 16 | 14.1 | 6/21=0.29 | 2813.1 | 15.9 | −11% |
| p257_warm_16 | 4 | warm | 152.5 | 26.2 | 16 | 14.1 | 6/21=0.29 | 148.0 | 15.9 | −12% |
| p257_warm_64 | 4 | warm | 155.1 | 25.8 | 64 | 20.2 | 36/80=0.45 | 147.8 | 17.0 | +19% |
| p617_cold | 617 | cold | 3731.5 | 165.3 | 16 | 17.9 | 8/17=0.47 | 3617.2 | 15.6 | +15% |
| p617_warm_16 | 4 | warm | 166.2 | 24.1 | 16 | 17.8 | 8/17=0.47 | 154.4 | 15.8 | +13% |
| p617_warm_64 | 4 | warm | 159.5 | 25.1 | 64 | 22.5 | 39/69=0.57 | 154.5 | 16.9 | +33% |
| p617_warm_128 | 4 | warm | 158.2 | 25.3 | 128 | 20.9 | 74/154=0.48 | 158.3 | 16.5 | +27% |
| chat_turn1 | 25 | chat | 900.3 | 27.8 | 71 | **31.7** | 51/60=0.85 | 1232.6 | 16.5 | +92% |
| chat_turn2 | 45 | chat | 829.6 | 54.2 | 38 | **27.5** | 25/36=0.69 | 848.6 | 15.9 | +73% |

Notes:
- `short_warm_128_eos` is what a plain `n_predict: 128` request does on this prompt: the model emits EOS after **40 tokens**, so 128 requested → 40 achieved. `ignore_eos: true` measured the true 128-token steady state (24.5 t/s, same on repeat).
- Prompt token counts differ by 1 for `p61` (llama reports 60 evaluated; the model's tokenizer says 61) — BOS/last-token accounting in llama-server; not significant.
- Chat runs with **reasoning on** under the user's exact flags: the template says "Reasoning effort is set to off." but the model still emits `reasoning_content` (208 chars turn 1, 48 turn 2) followed by final `content` ("Hi! How's it going? …", "2 + 2 = 4. …"). With `max_tokens: 192` it finished naturally in 71 / 38 tokens. A 16-token chat budget would have returned empty `content` (all reasoning), which is a trap for user-facing tests.
- Acceptance vs decode: the MTP gain is roughly `1 + (accepted/total)`; at temp 0 it is +13–43 % on non-chat completions and +73–92 % on chat; the counter-examples are `p257` (acceptance 0.29 → MTP *slower* than no-MTP) and `temp 1.0 seed12345` (0.23 → 12–14 t/s vs 16.7 no-MTP).

### 1.2 Requested-vs-achieved summary for the user's "~25 t/s"

| what the user likely measured | measured here |
|---|---|
| MTP, greedy, warm, 5-token prompt, 128 gen tokens | **24.5 t/s** (acceptance 0.60) |
| same but 32 gen tokens | 20.8 t/s (18.5 cold; 14.9 in an earlier run) |
| cached long prompt (61/617 tok), 64 gen | 22.3 / 22.5 t/s |
| cached long prompt, 16 gen | 19.8 / 17.8 t/s |
| 2-turn chat (reasoning on), 71/38 gen | 31.7 / 27.5 t/s |
| server default `temp 1.0`, 32 gen | **12.3–27.8 t/s** depending on seed/acceptance |
| no MTP | 16.4–17.3 t/s flat |
| earlier check on same box (`qwen4_q6xl_replication.md`) | 20.5 warm short; 26.0 cached 61-tok 16-gen; 16.2 no-MTP |

So ~25 t/s sits at the top of the *steady-state greedy MTP* range; it is not what a cold first request, a short 32-token answer, a temp-1 unlucky seed, or a no-MTP build gives. Run-to-run variance on this box was ±1–2 t/s (page cache / desktop load), e.g. 24.5 vs 20.5 for the same nominal short-warm case in two sessions.

### 1.3 Prefill, prompt cache, chat

- **Cold prefill:** 5 tok → 1.19 s; 60 tok → 2.16 s (27.8 t/s); 262 tok → 2.91 s (89.9 t/s); 617 tok → 3.73 s (165.3 t/s). Short prompts are dominated by fixed graph/CPU-MoE overhead; llama batches long prompts and gets much faster with length.
- **Prompt cache (repeat identical prompt):** warm re-eval = 4 tokens, 150–166 ms; `tokens_cached` 36 / 76 / 277 / 632 / 744 for the 5 / 61 / 262 / 617 / 744-token retained states. A repeat of a 617-token prompt is therefore ~0.16 s prefill + decode, vs ~45 s for `inferdna2` (no cache).
- **2-turn chat cache:** turn 2 evaluated 45 of 66 prompt tokens; only 21 cached. Because `--no-reasoning-preserve` strips turn-1 reasoning from the history, the re-rendered assistant turn differs from the cached generated sequence, so the LCP stops at the assistant header. 45-token replay took 830 ms. With reasoning disabled (`--reasoning off` / `--reasoning-budget 0`, not in the user command) or `--reasoning-preserve`, cache reuse would improve.
- **Raw completion prompt counts:** 5 tok → 4 evaluated warm; the "4" comes from llama-server's prompt-cache bookkeeping (1 token is reused/re-evaluated); not a tokenizer mismatch.

### 1.4 llama VRAM

| config | adapter total (loaded) | llama-server process | idle before/after | headroom |
|---|---|---|---|---|
| MTP | 6733–6933 MB | 5578–5781 MB | 1154–1169 MB | ~1.3 GB (with desktop ~1.2–1.5 GB) |
| no-MTP | 5279–5330 MB | 4100–4175 MB | 1154 MB | ~2.9 GB |

MTP costs ~1.5 GB (1.87 GiB draft model on GPU via `-ngld 99`, plus draft KV). Both fit comfortably alongside the current desktop.

---

## 2. `inferdna2` current host-MoE path (baseline `f1747c6`)

**Required config (unchanged from the prior replication):** the default GPU-decided Qwen4 path rejects Q6_K routed experts (`record_moe_gpu: layer 0 routed gate type Q6_K unsupported`), so Q6_K runs only with `INF_QWEN4_HOST_MOE=1` and an explicit `INF_QWEN4_CACHE_SLOTS`; `--ctx` is explicit (4096 or 131072). In this mode there is no GPU QSA, no snapshots/prefix reuse, no batch prefill and no MTP (`blk.40` / `mtp-*.gguf` unused). Default `--ctx` is 16384 for MoE, so set it explicitly.

**Clean baseline data so far** (32 slots, ctx 4096, greedy; valid runs only):

| source | request | prompt tok | prompt ms (prefill t/s) | gen tok | gen ms | gen t/s | decode step |
|---|---|---|---|---|---|---|---|
| **clean2 23:57** (32 slots, ctx 4096; clean through p617_cold) | short cold | 5 | 473 (10.6) | 32 | 1691 | **18.9** | 54.5 ms |
| clean2 | short repeat | 5 | 364 (13.7); cached 0 | 32 | 1649 | **19.4** | 53.2 ms |
| clean2 | short warm | 5 | 360 (13.9) | 64 | 3281 | **19.5** | 52.1 ms |
| clean2 | short temp1 seed12345 | 5 | 357–368 | 32 | 1646–1713 | **19.4 / 18.7** | 53–55 ms |
| clean2 | p61 cold | 61 | 3756 (16.2) | 16 | 1056 | **15.1** | 70.4 ms |
| clean2 | p61 repeat | 61 | 3783 (16.1); cached 0 | 16 | 1060 | **15.1** | 70.7 ms |
| clean2 | p61 warm 64-gen | 61 | 3773 (16.2) | 64 | 4322 | **14.8** | 68.6 ms |
| clean2 | p257 cold | 262 | 17482 (15.0) | 16 | 1180 | **13.6** | 78.7 ms |
| clean2 | p257 repeat | 262 | 17506 (15.0); cached 0 | 16 | 1168 | **13.7** | 77.9 ms |
| clean2 | p257 warm 64-gen | 262 | 17479 (15.0) | 64 | 5039 | **12.7** | 80.0 ms |
| clean2 | p617 cold | 617 | 44816 (13.8) | 16 | 1379 | **11.6** | 91.9 ms |
| clean2 (tail contaminated) | p617 repeat | 617 | 47249 (13.1); cached 0 | 16 | 3562 | 4.5 (bad) | — |
| clean2 (tail contaminated) | p617 warm 64-gen | 617 | 78189 (7.9) | 64 | 5913 | 10.8 (bad) | — |
| clean2 | chat turn1 | 26 | 1567 (16.6) | 6 | 331 | **18.1** | 66.2 ms |
| clean2 | chat turn2 | 52 | 3097 (16.8) | 13 | 837 | **15.5** | 69.8 ms |
| smoke 23:34 (load 40.9 s under build contention; decode clean) | short cold / repeat / 64-gen | 5 | 472 / 364 / 360 | 32 / 32 / 64 | 1667 / 1633 / 3300 | **19.2 / 19.6 / 19.4** | 53.8 / 52.7 / 52.4 ms |
| smoke | p61 cold / repeat | 61 | 3756 (16.2) / 3875 (15.7); cached 0 | 16 / 16 | 1056 / 1058 | **15.2 / 15.1** | 70.4 / 70.5 ms |
| prior check (report §2) | short warm, 32 gen | 5 | 476 (10.5) | 32 | 1715 | **18.1** | 55.3 ms |
| prior check | short, 24 slots | 5 | 499 (10.0) | 8 | 491 | 14.2 | 70.2 ms |
| prior check | short, 41 slots auto | 5 | 471 (10.6) | 32 | 1501 | 20.7 | 48.4 ms |
| prior check | ctx 131072, 32 slots | 5 | 558 (9.0) | 32 | 2109 | **14.7** | 68.0 ms |
| prior check | serve short, 32 slots | 5 | 499 / 387 (replay) | 32 | 1689–1729 | 18.6–19.2 | — |
| prior check | serve p61 | 61 | 3439 (17.7) | 16 | 898 | 17.8 | — |
| prior check | serve chat turn1/turn2 | 24 / 51 | 1498 / 3223 (full replay) | 8 | 429 / 490 | 18.6 / 16.3 | — |

Key observations (clean2 + smoke):
- **No prompt cache in host-MoE mode:** every `repeat` request reports `cached=0` and re-prefills the whole prompt (p61 3.76 s → 3.78 s; p257 17.48 s → 17.51 s; p617 44.8 s → 47.2 s). This is the single biggest user-visible gap for multi-turn/agent use. Chat turns also report `cached=0` (turn1 26 tok; turn2 52 tok includes full history, 3.10 s).
- **Prefill is ~16 t/s** for 61-token prompts and does **not** batch, so 262 tokens cost ~17.5 s and 617 tokens ~45 s; llama does the same 617-token prefill in 3.7 s cold / 0.16 s warm.
- **Decode falls with actual context length, not with `--ctx`:** 19.4 t/s at pos 5 → 15.1 at pos 61 → 13.6 at pos 262 → 11.6 at pos 617 (step 52 → 70 → 79 → 92 ms). A clean profile at **ctx 131072 / 32 slots / 5-token prompt** measured **18.73 t/s / 52.9 ms** vs **18.45 t/s / 53.7 ms** at ctx 4096, with the same 16.0 s load and no VRAM increase (QSA state is on host). The prior check's 14.7 t/s / 20.2 s load at ctx 131072 is therefore attributed to run-time contention rather than to the context setting; the real cost is the number of tokens actually attended (`pos`), visible already at 61. (Caveat: only a 5-token prompt was tested at ctx 131072; a long-context test at 131k is still worth one confirmation run.)
- **`temp 1.0` works and is deterministic per seed:** seed 12345 produced `" Paris. The capital of Italy is Rome. ..."` (different from greedy `" Spain is Madrid"`), identical on repeat; decode speed unchanged (~19 t/s short) because there is no MTP/speculation to interact with sampling.
- **Chat works** (`"Hey! What's up?"`, then a reply with an emoji): turn1 6 gen tokens @18.1 t/s, turn2 13 gen @15.5 t/s, full replay.
- **GPU-init failure silently falls back to the CPU reference (~0.3 t/s):** watch stderr for `[qwen4-gpu] init failed (...); keeping CPU path`. 40/41 slots are the usual trigger; the wrapper must detect this.

### 2.1 Cache-slot sweep and VRAM

Measured footprint model from the `[qwen4-gpu] ready` line (+ measured dedicated usage):
- 32 slots: cache **3150 MiB**, model GPU 5465 MiB (cache 3150 + head 515 + shared 128 + dense 1672), scratch 19.7 MiB; **measured dedicated ≈ 5906 MB** (KV/other ≈ 440 MB); adapter total **6929–7152 MB** with desktop ≈ 1.0–1.25 GB → **~1.0–1.25 GB headroom** (clean2: 6929 MB total with a 1014 MB idle desktop).
- 24 slots: cache 2362 MiB, model GPU 4677 MiB → ~5.12 GB dedicated → ~1.9 GB headroom.
- **38 slots: cache 3741 MiB, model GPU 6056 MiB → ~6.50 GB dedicated; fits in a quiet window (~0.5–0.7 GB headroom).**
- 40 slots: ~6.69 GB dedicated; 41: cache 4036 MiB → ~6.79 GB dedicated; with desktop ≈ 1.25 GB ≈ 8.04 GB → fail under any normal desktop.
- 36 slots: ~6.30 GB dedicated (failed in the earlier check when desktop was ≈ 2 GB; "loads slowly" in the lead's sweep with other GPU work active).

Measured decode vs slots (clean profiles, p5, 32 gen, ctx 4096; `prof_base_*`):

| slots | cache MiB | model GPU MiB | decode step | steady t/s | fit |
|---|---|---|---|---|---|
| 24 | 2362 | 4677 | 65.3 ms | 15.2 | safe |
| 32 | 3150 | 5465 | 53.7 ms | 18.45 | safe (default) |
| **38** | **3741** | **6056** | **48.3 ms** | **20.5** | fits with light desktop (~0.5–0.7 GB headroom) |
| 40 | 3938 (est.) | 6694 (est.) | — | — | fails `vkAllocateMemory` → CPU fallback (lead) |
| 41 | 4036 | 6793 (est.) | 48.4 ms (prior one-off) | 20.7 (prior one-off) | auto-fit; unstable, fails under desktop load |

Cross-checks: the prior check measured 24 slots = 14.2 t/s (70.2 ms), 32 = 18.1 (55.3 ms), 41 = 20.7 (48.4 ms once), 36 = failed with desktop ≈ 2 GB. The lead's sweep in parallel: 32 safe, 36 slow/fallback, 38 fits, 40/41 fail. The 38-slot gain over 32 (+11 %) matches the DMA model: going 32→38 raises the expert-cache hit rate, cutting ~5.4 ms of DMA per token; 24→32 cuts ~11.6 ms. **38 is the practical ceiling and the fastest baseline config measured (20.5 t/s), but it is only safe when the desktop is quiet** (browser/Steam heavy ⇒ ~0.5 GB margin disappears; 36 already failed at desktop ≈ 2 GB).

Note: per-process `GPU Process Memory\Dedicated Usage` and adapter total disagree by ~10–20 % (sum of per-process > adapter total); use **adapter total** for headroom and the `[qwen4-gpu] ready` numbers for the model's own footprint.

### 2.2 Profiling (`INF_QWEN4_PROF=1`) — per-token stage breakdown

Clean profiles (all `build_seen_pct=0`, baseline `f1747c6`, p5 n=32 unless noted; decode rows only, ms; raw rows in `logs/prof_base_*.json`):

| run | rows | step | ple | attn | gdn | qsa_proj | qsa_host | ffn_mix | moe (submit) | head |
|---|---|---|---|---|---|---|---|---|---|---|
| ctx4096, 24 slots | 31 | **65.28** | 2.99 | 52.91 | 38.29 | 13.58 | 1.02 | 2.27 | 1.95 | 4.93 |
| ctx4096, 32 slots | 31 | **53.73** | 2.86 | 41.94 | 30.51 | 10.38 | 1.03 | 2.14 | 1.91 | 4.65 |
| ctx4096, 38 slots | 31 | **48.30** | 2.62 | 37.50 | 27.92 | 8.56 | 1.00 | 2.11 | 1.88 | 3.96 |
| ctx131072, 32 slots | 31 | **52.85** | 2.87 | 41.07 | 29.65 | 10.41 | 0.99 | 2.10 | 1.85 | 4.74 |
| ctx4096, 32 slots, p61 | 15 | **70.35** | 2.50 | 57.21 | 40.45 | 14.15 | 2.59 | 3.86 | 1.95 | 4.61 |

Stage interpretation:
- **Deferred submit hides MoE wait in `attn`.** At 32 slots `moe=1.9 ms` is only issue time; the ~22.5 ms DMA wait is charged to the next stage (mostly `gdn`, which reads 30.5 ms vs ~16 ms pure host GDN in the sync split). With `INF_QWEN4_MOE_DEFER=1` (sync; 17.6 t/s / 56.8 ms) and the lead's CPU-share run (`moe≈51 ms`, `attn≈20 ms`, 17.5 t/s / 57.2 ms at 32 slots) the true split is exposed: **step ≈ 22–25 ms expert-cache DMA + ~20–26 ms host attention/PLE/head/mix + ~3 ms MoE GEMV**.
- **`INF_QWEN4_MOE_NODMA=1` (diagnostic, wrong logits)**: 54.3 → 31.8 ms step (18.4 → 31.5 t/s) ⇒ **DMA ≈ 22.5 ms/token at 32 slots**, matching the lead's 25 ms estimate from 62 misses/token = 152.9 MB/token at ~6.4 GB/s.
- **Slots**: 24→32 removes ~11.6 ms (38.3→30.5 ms gdn), 32→38 removes ~5.4 ms (30.5→27.9 ms); the rest of the step is roughly constant. Consistent with DMA/miss reduction, not with attention scaling.
- **Context length**: at pos 61 (`p61`), `gdn` 40.5 ms (+10 ms vs pos 5), `qsa_proj` 14.2 (+3.8), `qsa_host` 2.6 (+1.6 ms), `ffn_mix` 3.9 — host attention grows with the number of tokens attended. Prefill rows for p61 run 149 ms at pos 0 (cold) then ~54–64 ms/token (≈ full decode-step cost; there is no batched prefill).
- **ctx 131072 vs 4096** at 32 slots: identical stage shape; the configured max ctx costs nothing at short pos.

Attribution caveat, established from the lead's `q4_hostmoe_wt` logs at 32 slots, pos 35:

- Baseline (deferred MoE submit on): `step ≈ 53.9 ms: ple 3.6, attn 41.5 (gdn 29.0, qsa_proj 11.0, qsa_host 1.4), ffn_mix 2.1, moe 1.5, head 5.0`. Here the deferred MoE submit's wait is charged to the **next** stage (`attn`), so `moe=1.5` is only issue time and `attn=41.5` includes the DMA wait.
- Sync split (CPU-share prototype, `q6_cpushare_run3.log`, pos 19): `step ≈ 77.5 ms: ple 1.0, attn 19.8 (gdn 16.0, qsa_proj 2.8), ffn_mix 2.4, moe 50.9, head 3.1` — the MoE block (DMA + CPU-share compute) is the dominant stage; pure host attention is ~17–20 ms.
- Lead's primary-source instrumentation (`q4_hostmoe_report.md`): 32 slots, ctx 4096, 32-token decode = **62.1 misses/token** (hit 0.806; last-10 52.5, hit 0.836) = **152.9 MB DMA/token ≈ 25 ms/token at ~6.4 GB/s**; non-MoE ≈ 26 ms/token; MoE GEMV kernels ≈ 3 ms. Fused Q6_K kernels were 1.3 % slower in A/B; direct-from-host-arena = 157 ms/token.
- Therefore the reported `attn`/`moe` split from `INF_QWEN4_PROF` alone **must not** be read as "attention-bound"; the step is **expert-cache DMA + non-MoE** bound. Use `MOE_NODMA`/`MOE_DEFER`/slot deltas for attribution, and `INF_QWEN4_PROF` for stage deltas between configs.

### 2.3 Knobs

Code-level applicability for **Q6_K in host-MoE mode** (`qwen4_gpu.rs`/`qwen4_cpu.rs` at `f1747c6`):

| knob | applies? | expectation / measured |
|---|---|---|
| `INF_QWEN4_HOST_MOE=1` | yes (required) | host top-k + per-expert `gemv_q6k`; disables GPU QSA, snapshots, batch prefill |
| `INF_QWEN4_CACHE_SLOTS=N` | yes | 24–38 fits depending on desktop; 40/41 fail |
| `INF_QWEN4_MOE_DEFER` | yes (default on; any value disables) | **measured: setting it (defer off) → 17.6 t/s / 56.8 ms vs 18.4 / 54.3 baseline (`knob_base_moe_defer_off_clean`)** — the deferred submit is worth ~0.8 t/s; leave unset |
| `INF_QWEN4_MOE_NODMA` | yes, **diagnostic only** | **measured: 31.5 t/s / 31.8 ms (wrong logits)** ⇒ DMA ≈ 22.5 ms/token at 32 slots; do not use for real runs |
| `INF_QWEN4_MOE_STATS` | **ignored** in host mode | printed only when `gpu_moe_on()` |
| `INF_QWEN4_THREADS` | yes (host step `nt`, default 16) | **measured: 8 → 18.42 t/s (identical to default 16); 4 → 18.15** ⇒ host-side parallel work is negligible / not on the critical path; leave default |
| `INF_QWEN4_NO_DOWN8`, `INF_QWEN4_NO_GATEUP_FUSE`, `INF_QWEN4_NO_MOE_BATCH` | **ignored for Q6_K** | **measured: 18.42 / 18.42 / 18.73 t/s vs 18.42 baseline** (within ±2 % noise) — only IQ2/IQ3/IQ4/Q4_K/Q8_0 fused/batched paths; Q6_K takes per-expert `gemv_q6k` + `silu_mul_multi` |
| `INF_QWEN4_BATCH` | **ignored** in host mode | **measured: forced `BATCH=1` → 18.73 t/s** (noise); `batch_prefill_eligible()` requires `gpu_moe_on()`, and `BATCH_DEBUG=1` confirms ineligible; no batched prefill in host mode |
| `INF_QWEN4_QSA_*`, `INF_QWEN4_GDN_OLD`, `INF_QWEN4_EXP_TYPES` | **ignored** in host mode | GPU QSA/GDN/decided-MoE paths are off |
| `--cpu-share` | **ignored for Qwen4** at baseline | no `cpu_share` reference in `qwen4_gpu.rs`/`qwen4_cpu.rs` at `f1747c6` (lead's new prototype adds it — A/B in §3) |
| `INF_QWEN4_HOST_QSA=1` | equivalent to host-MoE for QSA | already the case once `HOST_MOE=1` |
| `INF_QWEN4_PROF=1` | yes | per-token stage timings; adds minor overhead |
| `INF_QWEN4_GPU=0` | yes | pure CPU reference (~0.3 t/s; oracle) |

Measured knob matrix (clean runs, 32 slots, ctx 4096, p5, 32 gen, greedy; `logs/knob_base_*.json`; the second baseline repeat and the first `MOE_DEFER` run were contaminated by a build and are excluded):

| env | steady t/s | step ms | verdict |
|---|---|---|---|
| baseline | **18.42** | 54.3 | reference (repeats 18.40–18.45) |
| `INF_QWEN4_THREADS=8` | 18.42 | 54.3 | no-op vs default 16 |
| `INF_QWEN4_THREADS=4` | 18.15 | 55.1 | −1.5 % (noise/real small) |
| `INF_QWEN4_NO_DOWN8=1` | 18.42 | 54.3 | ignored |
| `INF_QWEN4_NO_GATEUP_FUSE=1` | 18.42 | 54.3 | ignored |
| `INF_QWEN4_NO_MOE_BATCH=1` | 18.73 | 53.4 | ignored (noise) |
| `INF_QWEN4_BATCH=1` (+DEBUG) | 18.73 | 53.4 | ignored / ineligible |
| `INF_QWEN4_QSA_KV=f16` | 18.76 | 53.3 | ignored (GPU QSA off) |
| `INF_QWEN4_GDN_OLD=1` | 18.94 | 52.8 | ignored (GPU GDN off; noise) |
| `INF_QWEN4_MOE_STATS=1` | 18.66 | 53.6 | ignored (host mode) |
| `INF_QWEN4_MOE_DEFER=1` | 17.61 | 56.8 | deferral OFF slows by 0.8 t/s; leave unset |
| `INF_QWEN4_MOE_NODMA=1` | 31.45 | 31.8 | diagnostic only (wrong logits); DMA ≈ 22.5 ms |

Conclusion: the only knobs that matter for Q6_K host mode are `HOST_MOE`, `CACHE_SLOTS` (24/32/38), `MOE_DEFER` (leave default), and `PROF`/`MOE_NODMA` (diagnostics). `--cpu-share` and all IQ-fusion/QSA/GDN/batch knobs are no-ops for Qwen4 at baseline `f1747c6`.

### 2.4 Temp/sampling in host mode

Greedy is the default and what the prior check used. `serve` supports `temperature`/`top_p`/`top_k`/`min_p`/`seed` in the OpenAI body; measured in clean2: `temperature: 1.0, seed: 12345` produced different text from greedy (`"…Italy is Rome…"` vs `"…Spain is Madrid…"`), identical across two repeats, and the **same decode speed (~19.4 t/s short)** as greedy — sampling does not interact with speed because host mode has no speculation/drafting.

---

## 3. Improved-engine A/B

**No stable improved engine was available to A/B during this window.** The lead was still iterating on three prototypes; the numbers observed in their logs / shared status, against the frozen baseline, are:

| candidate (lead's work) | config / build | measured decode | vs baseline |
|---|---|---|---|
| baseline `f1747c6`, 32 slots | frozen copy | **18.4 t/s** / 54.3 ms | reference |
| baseline `f1747c6`, **38 slots** | frozen copy | **20.5 t/s** / 48.7 ms | **+11 %** (best measured) |
| `q4_hostmoe_wt` `ff602f3`, fused Q6_K kernels (`INF_QWEN4_Q4_MOE_FUSE=1`) | 32 slots, ctx 4096 | 18.1–18.2 t/s / 54.8–55.4 ms | −0.5 % (noise; default stays per-expert) |
| CPU-share prototype, Q6_K×Q8_K AVX2 (`q6_cpushare_q8k_run1`) | 32 slots | 17.5 t/s / 57.2 ms (`moe≈25.6`, `attn≈20.3`) | −5 % |
| GPU-decided Q6_K dev path (`q6dev_run_quiet1`) | dev build, 32 slots | 15.8 t/s / 63.5 ms | −14 % |

Other findings from the lead worth recording (details in `q4_hostmoe_report.md`, `q4_cpufast_report.md`, `q4_mtp_report.md`):
- Host-MoE is **expert-cache DMA-bound**: 32 slots → 62.1 misses/token, 152.9 MB DMA/token, ~25 ms at ~6.4 GB/s; 41 slots would cut misses 31 %, 48 slots 38 % (not reachable under VRAM). **38 slots is the practical ceiling** (fits in a quiet window; 40/41 fail).
- Direct-from-host-arena Q6_K GEMV is a dead end (157 ms/token); fused Q6_K kernels are bit-identical but ~1.3 % slower; cache-policy tricks (pinned hot set) save only 6–10 % of misses.
- Qwen4 MTP: host reference draft engine works; greedy acceptance is **65–93 % per drafted token** (3.25–4.25 emitted tokens/round at k=3), but `--spec mtp` is not end-to-end wired yet (needs batched verify + GDN/QSA/MTP state rollback). llama's measured MTP gain (+27–92 % on warm/chat) shows the size of the prize.

**A/B recipe for when a faster build lands** (harness ready; keeps binary/env/prompts identical):

```powershell
$B = "S:\work\inf\target\release\inferdna2.exe"   # or a frozen copy
$Q = "S:\work\inf\tools\ref\scan_work\q4_bench"
python tools\ref\scan_work\gpu_lock.py 900 -- python $Q\bench.py inf-serve --binary $B --slots 32 --ctx 4096 --profile full --wait-quiet 60 --tag ab_new_serve_ctx4k
python tools\ref\scan_work\gpu_lock.py 900 -- python $Q\bench.py inf-run  --binary $B --slots 32 --ctx 4096 --prompt-key p5 --max-new 32 --prof --wait-quiet 60 --tag ab_new_prof_s32
python tools\ref\scan_work\q4_bench\analyze.py
```
Compare against `inf_serve_ctx4k_s32_clean2` and `prof_base_*`; check init success, `contention.build_seen_pct == 0`, decode for 5/61/257/617, prefill, `cached` (prefix reuse), temp1/chat, and greedy ids vs baseline (`[11751,13,561,6511,314,17163,369,23327,…]` for p5). Do not trust numbers from runs with `build_seen_pct ≥ 10 %` or `load` far above ~16 s.

---

## 4. Config / standardization recommendation

**Best out-of-box config for Qwen4-35B-A3B-UD-Q6_K_XL on this box (baseline engine):**

```powershell
$env:INF_QWEN4_HOST_MOE   = '1'
$env:INF_QWEN4_CACHE_SLOTS = '32'      # default: safe with browsers/Steam open
# $env:INF_QWEN4_CACHE_SLOTS = '38'    # quiet desktop only: +11% decode (20.5 vs 18.4 t/s), ~0.5-0.7 GB headroom
# leave INF_QWEN4_THREADS and all other INF_QWEN4_* unset (measured no-ops or diagnostics)

inferdna2.exe serve c:\llm\Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf --ctx 131072 --port 8080
# --ctx 131072 costs nothing at short context (18.7 vs 18.4 t/s, same load/VRAM);
# decode falls with the number of tokens actually in the sequence (15.1 @61, 13.6 @262, 11.6 @617).
```

| desktop state | slots | short decode | 61-tok decode | VRAM (adapter total) | verdict |
|---|---|---|---|---|---|
| quiet (<1.2 GB desktop) | **38** | **20.5 t/s** | ~16–17 t/s (extrapolated) | ~7.5 GB / 8 GB | fastest; ~0.5–0.7 GB margin |
| browsers/Steam open (~1.5–2 GB) | **32** | **18.4–19.5 t/s** | **15.1 t/s** | ~7.0 GB | safe default |
| heavy desktop | **24** | 15.2 t/s | ~13 t/s | ~6.1 GB | fallback |

- **Do not leave `--ctx` at its 16384 default** if you want the user's 131k window; `--ctx 131072` measured free at short context. Do not rely on auto cache slots: auto-fit picks 41 and is unstable; set `CACHE_SLOTS` explicitly. 38 only with a verified quiet desktop; 32 is the default; 24 is the fallback. `--ctx` and `CACHE_SLOTS` are the only two config decisions that matter.
- **Wrapper must detect CPU fallback:** if stderr contains `[qwen4-gpu] init failed` / `CPU reference backend` / `0.3 tok/s`, fail loudly or retry with fewer slots; otherwise the user silently gets 0.3 t/s (40/41 slots, or 38 with a heavy desktop). `bench.py` flags it in JSON; a template wrapper is in `q4_bench\qwen4_serve.ps1` (auto-picks slots from current free VRAM, watches stderr, refuses to run on CPU fallback).
- **Expected user-facing numbers** (inferdna2 baseline, 32 slots unless noted): short completion **18.4–19.5 t/s** (38 slots: 20.5); after a 61-token prompt **15.1 t/s**; after 262 → **13.6**; after 617 → **11.6**. First token: 5-tok prompt ~0.37–0.47 s; 61-tok **3.8 s**; 262-tok **17.5 s**; 617-tok **44.8 s**. **Every repeat/multi-turn replays the full prompt** (61/262/617 repeats take the same 3.8/17.5/45 s; chat turn2 3.1 s for 52 tokens). temp1 adds no cost; chat works.
- **vs llama.cpp (the user's setup):** llama MTP gives 24.5 t/s short (128-gen), 20.8 (32-gen), 22.3–22.5 cached long, 31.7/27.5 chat, and 3.7 s cold / 0.16 s warm prefill for 617 tokens. **inferdna2 host-MoE is ~75–84 % of llama-MTP short decode at 32–38 slots, 68–76 % at 61 tokens, 56–65 % at 617 tokens, and 8–10× slower on 617-token prefill with no prompt cache.** It matches or beats llama's *no-MTP* decode (16.4–17.3 t/s) at 38 slots and short context.
- **Verdict for "new standard/fast model":**
  - **Do not make Qwen4 Q6_K the default via the current host-MoE path yet** if the acceptance bar is the user's ~25 t/s interactive + multi-turn/agent UX. The model is strong, but the host path is behind llama.cpp on prefill, long context, cache and MTP, and the improved-engine prototypes measured so far are at/below baseline. Keep **llama.cpp** as the faster serving route for this pack, and keep the parity-validated **IQ3_XXS** pack as the validated `inferdna2` standard until GPU-decided Q6_K lands.
  - **Adopt Q6_K on `inferdna2` if** the workload is short-prompt/short-output interactive at ctx 131k and 18–20 t/s is acceptable: set the wrapper above (32 default, 38 when quiet, ctx 131072). Note the IQ3_XXS pack runs the GPU-decided path (GPU QSA, batched prefill, snapshots, MTP in progress), so benchmark IQ3_XXS vs this Q6_K host path on your prompts before switching the standard model — that comparison is out of scope here.
  - **Re-evaluate when** a stable improved Q6_K build lands: root's GPU-decided Q6_K path (would bring GPU QSA, batched prefill, prefix snapshots) or a wired MTP (llama's gain is +27–92 %) or CPU-share beating baseline. The harness + `analyze.py` compare it directly against `inf_serve_ctx4k_s32_clean2` / `prof_base_*`; the acceptance criteria are: init OK, decode ≥ 20.5 t/s short at 32 slots (or ≥ 24 at 38), 617-token prefill ≤ 10 s, `cached > 0` on repeat, and greedy ids unchanged.

---

## 5. Reusable harness

Location: `tools\ref\scan_work\q4_bench\`.

```powershell
# llama.cpp baseline (MTP / no-MTP; full matrix ~2.5 min each)
python tools\ref\scan_work\gpu_lock.py 900 -- python tools\ref\scan_work\q4_bench\bench.py llama --mtp 1 --tag llama_mtp_v2
python tools\ref\scan_work\gpu_lock.py 900 -- python tools\ref\scan_work\q4_bench\bench.py llama --mtp 0 --tag llama_nomtp_v2

# inferdna2 single run A/B (binary, env, prompt, max-new, repeats)
python tools\ref\scan_work\gpu_lock.py 900 -- python tools\ref\scan_work\q4_bench\bench.py inf-run ^
  --binary S:\work\inf\target\release\inferdna2.exe --slots 32 --ctx 4096 ^
  --prompt-key p5 --max-new 32 --env INF_QWEN4_CPU_SHARE=4 --tag new_s32_p5

# full serve matrix (cold/warm/repeat/temp1/chat) or compact/ctx profiles
python tools\ref\scan_work\gpu_lock.py 900 -- python tools\ref\scan_work\q4_bench\bench.py inf-serve ^
  --binary S:\work\inf\target\release\inferdna2.exe --slots 32 --ctx 4096 --profile full --wait-quiet 120 --tag new_serve_ctx4k

# slots sweep (init success + VRAM + compact probes)
python tools\ref\scan_work\gpu_lock.py 900 -- python tools\ref\scan_work\q4_bench\bench.py inf-slots ^
  --ctx 4096 --slots 24,28,30,32,34,36,38,40,41 --tag sweep_ctx4k

# summarize all logs -> summary_tables.md + baseline.json (excludes contaminated runs)
python tools\ref\scan_work\q4_bench\analyze.py
```

`bench.ps1` is the same thing under the lock: `.\bench.ps1 inf-run --slots 32 --ctx 4096 --prompt-key p5 --max-new 32 --tag x` (use `-Wait 1200` for long sweeps). Every JSON records binary path/mtime/sha256, git HEAD, command, env, VRAM snapshots, contention stats and raw timings; raw server stderr is in `logs/<tag>.stderr.log`. `--wait-quiet N` waits for `cargo`/`rustc` to be idle; `contention.build_seen_pct` flags runs to retry. `prompts.json` holds the prompt set (`p5`, `p61`, `p257`, `p617`, chat); token counts can be regenerated with `inferdna2 tok`.

---

## 6. Evidence index

- `logs/llama_mtp_v2.json` / `.stderr.log` (+ `llama_nomtp_v2.*`) — full llama matrix, raw timings, draft acceptance, VRAM.
- `logs/llama_mtp_full.json` — first MTP run (no `ignore_eos`, 16-token chat with empty content); superseded by v2.
- `logs/inf_serve_smoke.json` — clean 32-slot smoke (5/61-token prompts, repeat).
- `logs/inf_serve_ctx4k_s32*.json/.stderr.log` — **contaminated, do not use** (kept for audit; see §0).
- `logs/vram_timeline.csv` — 5 s GPU adapter/process timeline for the whole session.
- `logs/run_*.txt` — console transcripts; `logs/summary_tables.md` — generated tables.
- `baseline.json` — machine-readable baseline (llama + clean inferdna2 runs; regenerated by `analyze.py`).
- Prior check: `tools\ref\qwen4_q6xl_replication.md` and its `qwen4_q6xl_*.log` evidence.
- Clean inferdna2 baseline matrix: `logs/inf_serve_ctx4k_s32_clean2.json` (+ `.stderr.log`), `logs/inf_serve_smoke.json`.
- Profiles (24/32/38/ctx131072/p61): `logs/prof_base_*.json` (raw `[qwen4-prof]` rows + stage summaries), `logs/run_profiles.txt`.
- Knobs: `logs/knob_base_*.json` (incl. `knob_base_moe_nodma`, `knob_base_moe_defer_off_clean`), `logs/run_knobs.txt`.
- Harness: `bench.py`, `bench.ps1`, `analyze.py`, `run_knobs.ps1`, `run_profiles.ps1`, `qwen4_serve.ps1`, `prompts.json`; summary `logs/summary_tables.md`.
- Lead's work cited in §3: `tools\ref\scan_work\q4_hostmoe_report.md`, `q4_cpufast_report.md`, `q4_mtp_report.md` and their logs.

## 7. Caveats

- **Partial runs:** `inf_serve_ctx4k_s32_clean2` is clean through `p617_cold`; `p617_repeat` and `p617_warm_64` overlapped a build (~00:00:20–00:01:25) and are excluded from the numbers (their cells are marked "tail contaminated"). `knob_base_moe_defer_off` (first run) and `knob_base_baseline_r2` were contaminated and are excluded; the clean defer rerun is `knob_base_moe_defer_off_clean`. `inf_serve_ctx4k_s32` and `..._clean1` are fully excluded. `inf_serve_smoke`'s 40.9 s load was under build contention, but its decode numbers match clean2.
- **Prior ctx-131072 discrepancy:** the earlier check measured 14.7 t/s at ctx 131072; three clean profile/knob runs here measure 18.4–18.7 t/s at short context for both ctx 4096 and 131072, with 16.0 s load. We attribute the earlier 14.7 (and 20.2 s load) to contention, but only a 5-token prompt was tested at 131072 here; a clean long-prompt ctx-131072 run is the remaining confirmation.
- **Profiler attribution:** `moe=` in `[qwen4-prof]` is submit time under the default deferred submit; the DMA wait lands in `attn`/`gdn`. Use `MOE_NODMA`/`MOE_DEFER`/slot deltas for attribution (see §2.2). `MOE_NODMA` produces wrong logits.
- **Wrapper:** `qwen4_serve.ps1` auto-slot selection was validated with `-DryRun` only (no launch during the lead's build/freeze window); its launch/fallback logic mirrors the code paths exercised by `bench.py`. Test it once before shipping. Slot thresholds (38/32/24) are conservative estimates based on the measured 6.5/5.9/5.1 GB footprints.
- **38 slots is desktop-dependent:** it fit in the quiet window at ~1.0 GB desktop usage; the 40/41 failures show the margin is small. Any wrapper must keep the fallback path.
- **Correctness/parity:** `inferdna2` host path and llama differ in continuation text (`...Spain is Madrid...` vs `...France is not London...`) — as documented before, there is no token-for-token parity claim for this Q6_K pack; the IQ3_XXS pack remains the parity-validated model. Benchmarks compare speed, not output identity; greedy ids should be checked per A/B (baseline inferdna2 ids: `[11751,13,561,6511,314,17163,369,23327,...]`).
- **Tokenization counts:** `inferdna2` prompt token counts are exact for raw text; llama reports 1 token fewer for `p61` and evaluates 4 tokens on a warm prompt-cache hit. Ratios use each server's own token counts.
- **Run-to-run variance:** ±1–2 t/s on decode; page-cache/desktop load and CPU builds move prefill and host-MoE decode a lot. Load time varies 16–41 s depending on build/disk contention.
- **VRAM counters:** see §2.1; "adapter total" includes desktop; per-process numbers run high relative to total.
- **llama config sensitivity:** numbers are for the exact user command (`--cpu-moe`, `-t 8`, q4_0 KV, ctx 131072, MTP n=3, `--no-reasoning-preserve`). Changing threads, KV type, ctx, or MTP n changes the baseline.
- **Desktop state:** all fits/fails depend on the desktop GPU load at the time (≈1.2 GB quiet, ≈2 GB with browsers/Steam active). Re-run `inf-slots` before shipping a wrapper if the default desktop differs.
