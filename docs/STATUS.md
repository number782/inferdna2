# Current status

**As of round 112 (2026-12-24).** This is the canonical "what works today"
page. Architecture details per model: [MODELS/](MODELS/); usage:
[OPERATIONS.md](OPERATIONS.md); history: [HISTORY/](HISTORY/).

Machine: Ryzen 7 5700X (8C/16T, AVX2/FMA/F16C, no AVX-512/VNNI), 96 GB RAM,
RX 6600M 8 GiB (`gfx1032`/RDNA2, 7.98 GiB heap, ~6.6 GiB usable device-local
budget, documented desktop-loaded), Windows 11/Adrenalin 26.11.2. All decode
numbers below are single-stream, greedy unless noted, on that machine; treat
±5–10 % as run-to-run noise (desktop/VRAM load).

## Models

| Family / arch | Local model | Backend | Default ctx / QSA state | Status | Decode (measured) |
|---|---|---|---|---|---|
| Qwen3 dense (`qwen3`) | `models\Qwen3-0.6B-Q4_K_M.gguf` (0.37 GiB), `-IQ3_XXS` | Vulkan dense | 4096 | Mature; exact vs numpy/llama | ~210–240 tok/s; serve 17 tok+8 gen ≈ 0.1 s |
| Qwen3-30B-A3B (`qwen3moe`) | `models\Qwen3-30B-A3B-IQ3_XXS.gguf` (11.38 GiB; profile auto) / `-Q4_K_M` (17.28 GiB) | Vulkan MoE streaming + expert cache | 16384 | Mature; greedy ids exact vs llama on validation prompts | ~33 ms/step (30 tok/s 8-gen; 26–28 tok/s 64-gen) |
| ERNIE-4.5-21B-A3B (`ernie4_5-moe`) | `S:\qwen4\ERNIE-4.5-21B-A3B-Thinking-UD-IQ3_XXS.gguf` (not currently on disk) | Vulkan MoE streaming | 16384 | Supported/tested round 23; tokenizer/chat templates exact | ~18.7 tok/s |
| Qwen35 dense (`qwen35`) | `S:\qwen4\Qwen3.5-4B-UD-Q5_K_XL.gguf` (3.08 GiB); `Ornith-1.5-9B` same arch | Vulkan hybrid (GDN+full attn), CPU fallback `INF_QWEN35_CPU=1` | 4096 | Mature; snapshots/prefix reuse; MTP when block present | **r136: decode 18.2–18.5 ms/step (54.0–55.2 t/s; −25 %; tg8 beats/tie llama 54–55, llama still 2–5 % faster tg16/64/128); int8-dot prefill pp5 43 / pp16 50 (beats llama 82) / pp64 276 / pp512 1763 ms**; llama 27/82/110/600 ms; exact P1 8/P2 16, longer P1 near-tie token-11 drift (`INF_Q35_GEMM_FAST=0` exact, still 18.3 ms/step) |
| Qwen35-MoE (`qwen35moe`) | `S:\qwen4\Cyber-Tiel-Coder-35B-A3B-MTP-UD-IQ3_XXS.gguf` (12.67 GiB) | Vulkan hybrid MoE + hybrid GDN/attention + native MTP | Mature; ~39 ms/step; **r134 batched-MTP opt-in retry negative** (P1 +3.7 %, P2 +22.7 %, P3 −7.1 %; aggregate +7.6 % slower than sequential MTP; k-adaptation/resident-MTP/catch-up patch saved, default sequential MTP unchanged; MTP still slower than `--spec off` on all 3 test prompts) |
| Muse-Glimmer-1.5-30B (`muse-glimmer`) | `S:\qwen4\Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_XXS.gguf` (10.42 GiB) + `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` + `mmproj` | CPU AVX2 + Vulkan offload (`--ngl`), **GPU verify default ON since r134** (auto gate start≥32 + margin-0.5 rollback fallback), GPU prefill opt-in; packed Q4_K DFlash draft (r133) | Mature; 230–250 ms/step; **r134 verify default: p2 DFlash n16 gen 1960→1749 ms (−10.8 %), verify 1413→1206 ms (−14.7 %), 19/19 exact**; short prompts (<32 ctx) CPU baseline; packed draft −22 % draft/−8.2 % 16-gen, 2.5 GiB RAM |
| Qwen4-35B-A3B (`qwen4exp`) | **standard `c:\llm\Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf`** (+ shard 2; 47.5 GiB) · IQ3_XXS oracle `S:\qwen4\qwen4-35b-iq3\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` (34.7 GiB) | Vulkan dense+MoE+head, GPU QSA/GDN/PLE/mHC; **Q6_K dev MoE + Q8 PLE**; host CPU-share fast mode (prompt-phase admit); int8-dot Q8_0 head | 4096 std; QSA GPU ≤131072 (32768: 400 MiB, 24–32 slots; 65536: 800 MiB, 24 slots; 131072: 1600 MiB, 20/16 slots; >32k kernel-validated near-tie, e2e only pos61) | **Q6_K_XL standard — `-Mode auto`: fast ≤8192 / chat above; chat for prompts >~150 tokens**: fast = host f32 QSA + CPU-share MoE (admit=4 decode, admit=12 prompt ≥128) + int8 head + **Q4HS host-QSA snapshots**; chat = GPU QSA+GPU MoE+Q8 PLE+snapshots+head int8 (q8/llama parity) | **fast 20.9–21.9 cold / 26.1–26.3 repeat / 25.8–26.0 warm64 / 22.9 at 128-gen @37** (p61 repeat 0 ms cached=61; Germany→Berlin; `-FastQsa q8` France=llama 17.8–18.7; CPU-Q8K flips Germany); fast prefill p257 **13.93 s** (15.15 at admit=4), p617 **37.7 s** (admit=16; 40.4 at 12); **chat 18.1 @41** (36 17.7; `-HeadQ6`: 38 17.4 / 41 17.8; Q6 int8 head ids identical; auto32 16.8; exact repeats; head int8 preserves tested near-ties), **hybrid prefill p257 11.57 s / p617 27.63 s** (GPU 12.97 / 30.6); 41 slots at ~7.0 GiB free, 38 with `-HeadQ6` at ~6.2 GiB. ms: dev MoE PCIe cache fill ≈28 ms/token (NODMA 28.8 vs 57.0), MoE compute ~6 ms; **prefill p257 13.24 s → DMA 8.07 s (61 %)**; vs llama MTP 20.8–24.5 / no-MTP 16.4–17.3; cold p617 30.6 s vs 3.73 s; IQ3 oracle unchanged 32.5–33 ms/step |
| femto-mini-1.0_26B (`inkling2_loop`) | `S:\qwen4\femto-mini-1.0_26B.gguf` (5.76 GiB) | CPU reference (`FemtoCpu`) + **GPU default for run/chat/serve since r133** (`--femto-cpu`/`INF_FEMTO_GPU=0` CPU ref) | Oracle ids; **r136: Hello16 18.1 t/s (55 ms/tok, 830 ms), prompt1 8-gen 18.1 t/s (387 ms), 64-gen 17.9 t/s (3.51 s)** at ctx64/128 — all 3072 expert slices resident (preload 1.2 s at open; two <4 GiB buffers); exact ids; default ctx4096 auto fallback 10–13 t/s; r134 64-gen 5771–5905 ms @3072; replay cached 0 |

Unsupported local GGUFs (arch/quant not implemented): `deepseek2` (MLA),
`llama`/Devstral, `gemma4`/Nemotron-Bolt, `laguna`, `lfm3`, `minicpm5_moe`,
`nemochonk`, `Ternary-Bonsai*`, `Qwen3.5-4B-DFlash` (draft not wired for
qwen35 targets), `femto` vision mmproj (`inkling2v`) out of scope for phase 1.
See [HISTORY/notes/](HISTORY/notes/) and `tools/ref/investigate_*.md` for the
unimplemented-architecture assessments.

## Capabilities

| Capability | Status |
|---|---|
| `info`, `m0`, `gguf`, `tok`, `q4`, `flow`, `run`, `chat`, `bench`/`profile`, `calibrate`, `serve` | Implemented; per-arch availability below |
| OpenAI-compatible serve: `/health`, `/v1/models`, `/v1/chat/completions`, `/v1/completions`, diagnostics `/slots` + `/metrics`, SSE streaming; `logprobs`/`top_logprobs` non-stream + streaming (r132; one entry per generated token); `json_object` + `json_schema` subset (r129/132/133/134: `const`, Unicode lengths, exact-decimal bounds, property counts, `pattern`, `format`, `multipleOf`, scalar `uniqueItems`, scalar+object/array `anyOf`/`oneOf`/`allOf`, `not` literal exclusion, regex `\p{...}`/`\b`, 32-byte leading-whitespace cap; live 54/54 + 16/16); `tools`/`tool_choice` incremental stream + enforcement (r131/133); `n` 1..=8 non-stream/stream (r130/133); **`echo` completions incl. prompt-position logprobs (r134)**; `logit_bias`; assistant token-id history: content (r131/132), Qwen4 tool-call turns (r133), **Qwen3 think turns (r134)**; donor snapshot sharing measured not worth it (restore 14.8 ms/4.4 % wall) | Yes; single-flight worker, no auth; no general JSON Schema beyond subset; lookaround/backrefs 400; Qwen4 effort-high/Qwen3.5 think history excluded; tools+stream+logprobs, constrained+logprobs, spec+logprobs 400; prompt logprobs use token-by-token replay (~10× prompt cost) |
| Chat templates | GGUF Jinja (Qwen3/Qwen35/ERNIE/Muse/Qwen4) + Inkling template; Qwen4 real template renders since round 114 (generic `.get` rewrite), Muse effort fixed round 113, Inkling effort `0.9` only for `inkling2`; tool branches approximate; fallback Qwen3 template |
| Speculative decoding | `--spec prompt` (n-gram lookup: Muse, dense/Qwen3), `--spec draft` (dense draft; Muse DFlash2 `dflash` GGUF), `--spec mtp` (qwen35 dense + qwen35moe where block present; greedy; snapshots disabled; qwen35moe verify sequential = exact but no speedup yet). Not supported for Qwen4. |
| Prefix reuse / snapshots | Legacy KV rollback for Qwen3/30B; full-state snapshots for Qwen35/Qwen35-MoE/Muse; **Qwen4** `Q4SN` snapshots (GDN conv/delta, PLE hist, QSA K/V+pool, tokens; save ~40 ms, restore ~15 ms). Identical prompts: full reuse; multi-turn: LCP/assistant-header boundary. Round 114/115 with the real Qwen4 template: identical prompt 1548 → 297 ms (`cached_tokens=28`); short turn-2 `cached_tokens=35/53` (971 vs 2430 ms); long-prefix turn `cached_tokens=77/95` (989 vs 3864 ms). **Round 118:** multi-track self-keyed snapshot pool (LRU `INF_SNAP_CACHE_MIB` 2048 / `INF_SNAP_MAX` 48) — tracks coexist and restore across switches (A 28/28 298 ms; B 16/28 704 ms; A turn-2 35/53 873 ms; B turn-2 35/52 715 ms). **Round 120:** optional `INF_SNAP_DIR` persists prefill/end snapshots (4 files / ~270 MB for A+B) and reloads them after restart (A 28/28, B 28/28, A turn-2 35/53 cached). Round-111 17/17, 13/40, 64/90 used the earlier ChatML fallback prompt. |
| KV formats | `q8` default (16K / Muse), `f16`, `q4` (128K path for Qwen3-30B); Qwen35/Muse use f32 KV only (`--kv` not wired); Qwen4 uses its own QSA history (q8 default, f16 via `INF_QWEN4_QSA_KV=f16`); YaRN auto when `--ctx` > native for Qwen3 dense/MoE only (not wired for Qwen35/Qwen4/Muse). |
| MoE | Expert streaming from host arena, per-layer LRU VRAM cache, calibration hot-expert profile, CPU-share of missed experts, grouped/chunked prefill, Qwen4 GPU-decided top-8/LRU/cache-fill + deferred GDN/QSA/ffn ring. **Qwen3 cache default 6144 since r132, 128-gen validated r133:** IQ3 69 slots 31.3 ms/step, misses 18.90→15.46 (−18.2 %), upload 5245→4332 MB (−17.4 %), 128/128 ids identical; Q4_K_M 42 slots 41.1 ms, misses −12.8 %, upload −11.3 %, 128/128 identical; Q4 64-gen flips at 41 slots (layout-deterministic), `--expert-cache-mib 5632` if exact old long output needed; `INF_MOE_CACHE_FIT` stays opt-in. |
| Vision | Muse-Glimmer only: CLIP tower + injection via `--mmproj`/`--image`/serve `image_url` (data/file/local; no HTTP fetch). |
| Qwen4 | GPU QSA attention (split-K r122, tiled scorer/radix top-k r124, rows default on r128), GDN/mHC/PLE/head on GPU, prompt-prefix snapshots, q8/f16 QSA K/V, host fallbacks. **Batch prefill default ON ≥24 tokens (r132)**; **round-133 QSA fast path** (device-local `qsa_in` rows, batched wq/wo, per-row BF16 + attention output sets): 2058 45.0→41.5 s (**−7.8 %**), 4096 96.9→86.9 s (**−10.3 %**), 32 ids and `The capital`/`is Paris` identical, snapshot serve PASS (cached 62/62 etc). Cache slots >90 blocked by u32 4 GiB cap; grouped/async MoE, multi-row mHC-down, MTP/DFlash2 (blk.40 + batched verify, no local oracle) not implemented — research backlog. |
| Muse | GPU layer offload + GPU attention/KV (`--ngl`); DFlash2/prompt-lookup; vision; **packed Q4_K DFlash draft (r133, automatic):** 2.5 GiB RAM vs 11, draft 778→605 ms (−22 %), 16-gen 2168→1990 ms (−8.2 %; base 2177→1789/1766), 14/14 ids exact; **opt-in GPU verify/prefill:** `INF_MUSE_GPU_VERIFY=1` p2 verify 1916→1351 ms, 16-gen 2729→2163 ms, ids identical; `INF_MUSE_GPU_PREFILL=1` m≤16 gate default; GEMM variants (LDS/aligned/n32/m8) parity-clean but slower/noise → r131 kernel kept; verify stays opt-in (short-DFlash near-tie flip); draft-on-GPU VRAM-blocked. |
| femto-mini | Phase 1 CPU reference + **GPU engine default for run/chat/serve since r133** (`--femto-cpu`/`INF_FEMTO_GPU=0` = CPU ref; Vulkan/alloc fallback); **r136 fast path:** fused 8-expert MoE (`femto_ptq_gemv8`/`situ8`/`sum8`; 5 dispatches vs 40+40 barriers; bit-identical trit decode/sum order), two-buffer resident expert pool (`EXPERT_POOL_SPLIT=2048`, each <4 GiB; >4 GiB fails `maxStorageBufferRange=2^32−1`), **full preload of all 3072 slices at open** (5103 MiB; ctx≤128 + free ≥6144 MiB, ~1.2 s warm), pread upload path, host-visible logits + persistent readback staging (`read` 1.0→0.1 ms; fixes 800232 `type=3` host alloc); **Hello16 1647.5→824.8 ms (19.4 t/s total / 18.1 CLI; 55 ms/step), prompt1 8-gen 755.1→387.1 ms (20.7 t/s total), 64-gen 5630.2→3508.6 ms (18.2 t/s total / 17.9 CLI; 55.7 ms/step)**, prompt 175→55 ms / 769→275 ms; all ids exact; env `INF_FEMTO_GPU_PRELOAD=full|loop|0`, `INF_FEMTO_GPU_EXPERT_MB` (5120 tested); fallback ctx4096 auto (free 5013) no-preload: 1583 ms (10.1 t/s) / 4869 ms (13.1 t/s), loop: 1202 ms (13.3) / 4136 ms (15.5); 7/7 ignored GPU tests pass serialized; earlier upload overlap (r133) + serve replay fix retained; report `r136_femto_report.md`. |
| `flow` capability table | Updated round 114: Qwen4 GPU paths (engine/QSA/GDN/PLE/MoE/snapshots fast; gaps = grouped/batched prefill + MTP), Qwen35-MoE grouped fast (only MTP-generic), femto CPU reference (loop/shortconv/prism/rel-bias features; generic CPU pieces + phase-2 gaps), Muse unchanged. `Generic`/`Partial`/`Missing` rows appear under `gaps`; still a wiring diagnostic, not a speed report (e.g. femto CPU reference is `generic`). |

## Performance detail (selected)

- **Qwen4:** 48-gen `run` (prompt "The capital of France is"): q8 K/V
  32.5–33.2 ms/step, prompt 284–289 ms; f16 K/V 32.8–32.9 ms; host-QSA
  reference 34.2–34.5 ms. 2058-token prompt (ctx 4096): GPU q8 prefill **52.6 s**
  (r122 split-K QSA; 56.9 s split-off, 60.5 s pre-r117) / decode **32.7 ms/step**
  (36.7 split-off); 512-token prompt 13.16 s (13.46 split-off); f16 62.6 s /
  37.4 ms (no split for f16); host f32 QSA 127.3 s / 96.5 ms. 4096-token prompt
  (ctx 8192): prefill **110.4 s** (113.7 s radix-off), decode **31.3 ms/step**
  (34.8 radix-off), output `" is Paris"` identical (round-125 A/B, full GPU QSA;
  2058 radix off/on 52.77→52.56 s, 32.7→32.3 ms, `" The capital"`). 8000-token
  prompt (ctx 8192, round 128 quiet, rows+radix on): prefill **213.3 s**
  (37.5 tok/s), decode **32.2 ms/step** (224.1 s / 33.0–34.0 ms rows-off; r126
  299.2 s was under external load); 16000-token (ctx 16384): **451.8 s**
  (35.4 tok/s), decode **34.5 ms/step**; 32000-token (ctx 32768): **1,026.5 s**
  (31.9 tok/s), decode **41.2 ms/step**, output `" is Paris"`; 8k/16k output
  `" The capital"`. Cold serve request
  (17-token chat + 8 gen) ≈ 1.0 s; repeat identical prompt (snapshot reuse) ≈
  0.3 s. Multi-track (round 118): switching back to a
  previous conversation restores its snapshots (A 28/28 298 ms; B 16/28 704 ms;
  A turn-2 35/53 873 ms; B turn-2 35/52 715 ms).
- **Qwen3-30B-A3B IQ3_XXS:** 8-gen 29.9 tok/s (33.4 ms/step) with profile;
  64-gen 26–28 tok/s; p2 prefill 70–160 tok/s; decode is expert-miss/PCIe
  bound on 8 GB.
- **Muse:** short 8-gen 233.7 ms/step; p2 16-gen DFlash2 k14 14/14 accepted
  ≈ 2.0–2.4 s generation after ~3.4 s prompt (CPU-only DFlash verify); base
  greedy 16-gen ≈ 6.9 s after prompt.
- **Qwen35-MoE 35B-A3B:** p2 16-gen prompt 1.92–1.97 s + gen 0.66 s = 2.63 s
  vs llama b13413 4.71 s (round 81 window); decode ~39 ms/step.
- **Qwen35 dense 4B (r136):** decode **18.2–18.5 ms/step (54.0–55.2 t/s)** vs r134
  24.5 (40.8); llama b13413 Vulkan 54.2–54.7 / 55.7–56.1 / 56.9 / 57.1 t/s
  (tg8/16/64/128) → **we beat/tie tg8, trail 0.25–1.0 ms on tg16/64/128**.
  Int8-dot prefill pp5 43 / pp16 50 (beats llama 82) / pp64 276 / pp512 1763 ms
  vs llama 27/82/110/600 ms. Exact default: P1 8-gen, P2 16-gen; P1 16/64/128
  flip at lone near-tie token 11 (int8 prefill; `INF_Q35_GEMM_FAST=0` gives exact
  P1 64 at 18.3 ms/step); P2 64 flips at token 37 (int8 GEMV); `INF_Q35_INT8=0`
  exact baseline 23.4 ms/step. No MTP tensors. Reports `r136_qwen35_report.md`,
  `r136_qwen35_gemm_report.md`, `r136_qwen35_int8_report.md`.
- **femto-mini:** r136 GPU default: Hello16 **18.1 t/s** (55 ms/tok, 830 ms),
  prompt1 8-gen **18.1 t/s** (387 ms), 64-gen **17.9 t/s** (3.51 s) at
  ctx64/128 with full all-3072-slice preload; default ctx4096 fallback
  10–13 t/s. CPU ref ~4.25 s/token; oracle patched llama.cpp ~0.56 s/token.

## Memory / capacity notes

- **Qwen4 (8 GB card):** QSA history state q8 200 MiB @16k (cache auto **87
  slots**) / 400 MiB @32k (82 slots); f16 340/83 and 680/75; f32 history was
  660/76 and 1320/59. Expert-cache auto-reserve tracks the QSA format and
  `--ctx`; `INF_QWEN4_CACHE_SLOTS` overrides (may force host fallback if QSA
  state no longer fits). Host: 34.7 GB split model, ~11.3 GB expert arena,
  PLE table mmap, 96 GB RAM box; load ~8–9 s. Snapshots: ~67 MiB at short
  prefix (~270 MiB at full 16k); Session keeps prefill+end+≤8 boundary
  snapshots in host RAM.
- **Qwen3-30B:** expert cache auto-fits free VRAM (~4–5.6 GiB; profile-loaded
  hot experts preloaded; 36–48+ slots/layer depending on budget) — decode is
  dominated by expert-miss PCIe copy (~6.9 GB/s measured).
- **Muse:** CPU AVX2 + layer offload; `--ngl` default 31/52 + GPU head; VRAM
  pressure can lower it; long context (>~4k) drops to CPU-only layers; host KV
  is f32 (260 MiB @4k / ~572 @16k plus VRAM copy for offloaded layers).
- **femto-mini:** 5.76 GiB file; PTQ1_0 experts 5.35 GB; 48 cache slots; CPU
  reference keeps full-attention K/V history in host RAM (ctx 4096 default).
- **KV cache compression research:** see `tools/ref/investigate_kv_compression.md`
  (SealKV/`seal2` upstream is seppia C++20/**CUDA**; an experimental RDNA 3 HIP
  fork exists separately; no Vulkan path. For Qwen4 the practical win is q8/f16
  QSA history, already done; Muse/Qwen35 q8 KV only pays at ≥16k). Round-116
  engine-list scan adds KV tiering/Flex options (Magnitude, buun VBR KV,
  llamAmpere tiered KV, LMCache persistence) — see [PRIOR_ART.md](PRIOR_ART.md) §6 + round-117 `tools/ref/scan_*.md`.

## Correctness summary

- **Greedy ids exact** on validation prompts for Qwen3/Qwen3-MoE/ERNIE/
  Qwen35/Qwen35-MoE/Muse (vs llama.cpp or CPU reference) and Qwen4 (8/24/48-gen
  and 30-token prompt vs host-QSA; `gpu==host` 48 ids).
- **Qwen4 logits drift:** q8 K/V ~0.02–0.03 short context; f16 ~1.3e-4; f32
  GPU ~4e-6; host fallback bit-exact. At a 2058-token prefill, raw logits
  differ ~0.1–0.5 across host f32/f16/q8/GQA (recurrent + MoE near-tie
  amplification) while greedy ids agree on the tested prompt; use
  `INF_QWEN4_QSA_KV=f16` or host fallback for long-context near-tie checks.
- **Qwen4 prefix reuse:** restored state + suffix gives content identical to a
  fresh full replay in serve tests. Round 111 (ChatML-fallback prompt):
  identical prompt 17/17 cached (315 vs 1199 ms), turn-2 13/40 (~1.26 s vs
  fresh 2057 ms), long-prefix 64/90 (1060 vs 3400 ms). Round 114 (real 28-token
  template): identical prompt cached 28/28 (1548 → 297 ms); turn-2
  `cached_tokens=35/53` (971 ms vs fresh 2430 ms), both
  `"The capital of Germany is **Berlin**."`. Round 115 long-prefix (72-token
  user1, 95-token turn 2): restore pos=77, `cached_tokens=77/95`, 989 ms vs
  fresh 3864 ms, same `"The capital of Italy is **Rome"` (8-token limit).
- **Muse:** greedy parity on validation prompts; tiled numeric drift
  documented; DFlash2/prompt-lookup accepted prefixes exact.
- **femto-mini:** prompt1 8/8 and "Hello" 16/16 greedy ids exact vs a locally
  patched llama.cpp master 70138320 oracle; first-step logits r=0.999970,
  mean|diff| 0.028, top-20 20/20 (residual = oracle q8_0 expert-activation
  quantisation vs our f32); tokenizer probes match.
- `cargo test --release --workspace` green at round 114: engine 60 passed +
  13 ignored (pre-existing GPU/microbench `#[ignore]`s; +2 flow/capability
  tests), gguf 10, model 3, serve 6, tokenizer 4 (+2 chat-template tests).

## Known limitations / issues

1. **Serve is single-user:** one model per process, one generation at a time
   (FIFO queue), no auth, no continuous batching, no tool-calling/`json_schema`
   API, no streaming logprobs (non-streaming `logprobs`/`top_logprobs` since
   round 121 and `response_format: json_object` constrained decoding since
   round 123 are supported), no model hot-swap; `/v1/models` lists sibling
   GGUFs; the `model` field is ignored.
2. **Qwen4 long context:** quality is sensitive to numeric path at >2k tokens
   (see above); 1M native context is impractical on 8 GB (QSA state scaling);
   QSA GPU now covers up to 131,072 (65k: 24 slots / 800 MiB; 131k: 20/16 slots
   / 1600 MiB; low-position ids match host fallback); fixed radix keys buffer
   8192→32768 entries and forced radix for >8192 pools; kernel bench 32772
   set-exact (7.7e-7), 33000 attention 2.8e-4 with 37/512 pools swapped at the
   score cutoff from f32 indexer accumulation (1.4e-4) — near-tie, not a kernel
   bug; e2e long positions not exercised; ctx131072 compact serve (20 slots):
   short_cold 14.2 t/s, p61 repeat 0 ms cached=61, gen 13.0–14.2 t/s;
   **41 slots now fit on a quiet desktop** (cache 4036 MiB; 18.1 t/s
   @128-gen, 55.3 ms; 36 slots 17.7; 38 with `-HeadQ6` 17.4; 41 with
   `-HeadQ6` 17.8): staging-buffer reuse (`upload_bytes_at_reuse_host`
   through `x_buf`; the old failure was a post-cache 11,408 B host-visible
   staging alloc), QSA radix keys sized to ctx `maxpools` (−124 KiB at 4k),
   `BATCH_M=15`. **Q6_K head** opt-in (`INF_QWEN4_HEAD_Q6=1`): Q8_0→Q6_K
   515.3→397.9 MiB (−117.5 MiB), int8-dot `gemv_i8_q6k`, greedy ids
   identical to Q8 int8 head on Germany/France; 38 slots fit at ~6.2 GiB
    **Batch CPU MoE (default-on; `INF_QWEN4_BATCH_CPU_MOE=0` restores GPU
    batch)**: 36-slot p257 **9.78 s** / p617 **22.38 s** vs GPU batch 13.26 /
    38.56 s, greedy ids match, 128-gen chat decode 17.0 t/s, serve snapshots
    intact; 8-slot p61 prompt **3.43 s vs 8.58 s GPU** (2.5×), 16-gen 8.3 vs
    6.4 t/s, ids exact (mmap read default; `_MMAP=0` → arena; mmap 10–18 %
    faster). **Row-split hybrid GDN MoE** (`INF_QWEN4_BATCH_HYBRID=1`, opt-in):
    p257 10.65 s / p617 25.01 s at 36 slots (11.57 / 27.63 at 41/38 earlier).
    Launcher `-HeadQ6`/`-Hybrid`/`-BatchCpuMoe`; auto picks 41 at ≥7.0 GiB
    free, 38 with `-HeadQ6` at ≥6.2 GiB. **33,556-token e2e** (ctx 40960,
    q8_0 QSA): 2,005 s prefill, both planted passcodes recovered exactly.
    MTP (`blk.40`) cost measured net-negative (host draft 466 ms/round vs
    246 ms target baseline); GPU draft/verify/`--spec mtp` deferred. MoE
    cache-miss copy
   ~6–8 ms/token remains;
   long-context GQA-shared attention is slower here (env opt-in only).
3. **Qwen4 host fallbacks** (`INF_QWEN4_HOST_QSA=1`, `INF_QWEN4_HOST_MOE=1`,
   `INF_QWEN4_GPU_TRACE=1`, `INF_QWEN4_GPU=0`) disable snapshot reuse and are
   slower; they are the reference/bit-exact modes.
4. **Qwen4 snapshots:** multi-turn `cached_tokens` stops at the assistant
   header when re-tokenized assistant text differs from generated ids;
   GDN state dominates snapshot size/time (~63 MiB, ~40 ms save).
5. **Muse:** decode is CPU-bound (230–250 ms/step); DFlash verify is CPU and
   slower than CPU-only on short p2 (MTP not available); long context is
   CPU-only above the offload fit.
6. **Qwen35-MoE:** MTP verify is exact but sequential (no speedup yet);
   draft-model speculation rejected for qwen35; tested ctx 4096.
7. **femto-mini:** CPU reference only (~4.25 s/token); no Vulkan kernels/MoE
   cache/serve/bench/vision/tool parser; snapshots ≤256 positions; EOS stop
   not exercised; SWA/`dist≥1024` implemented but not e2e in inferdna2.
8. **Model files:** ERNIE-4.5-MoE, Qwen35-MoE 30B reference, Qwen3-30B Q4_K_M
   and several other local GGUFs are not all present on disk; see model pages
   for paths and the unsupported list above.
9. **Docs/history:** round logs are preserved in `docs/HISTORY/` and
   `tools/ref/round*_handoff.md`; some historical links point to old paths
   (mapping in [INDEX.md](INDEX.md)).

## Recent milestones (rounds 108–126)

- **108:** QSA K/V history f16 (660→340 MiB @16k, cache 76→83; ids exact,
  logits ~1.3e-4).
- **109:** QSA K/V history q8_0 default (200 MiB @16k, cache 87; 400 @32k,
  cache 82; `INF_QWEN4_QSA_KV=f16` near-lossless mode); ids exact, q8 logits
  drift ~0.02–0.03 short.
- **110:** GQA-shared long-context attention kernel validated (≤3.7e-7) but
  slower on RX 6600M → env opt-in; sparse >2051 path validated end-to-end on a
  2058-token prompt (host f32 / f16 / q8 / GQA identical greedy ids; GPU q8
  35.5 ms/step vs host 96.5 ms; prefill 60.5 s vs 127.3 s).
- **111:** Qwen4 `Q4SN` full-state snapshots + Session prefix reuse (identical
  prompt 17/17 cached, 315 vs 1199 ms; turn2 13/40, 1264 vs 2057 ms;
  long-prefix 64/90, 1060 vs 3400 ms; content identical to fresh replay; all
  with the then-active ChatML fallback prompt).
- **112:** femto-mini-1.0_26B (`inkling2_loop`) phase 1 CPU reference:
  PTQ1_0, Inkling2/Prism config, tokenizer, Hadamard folding, full f32
  forward; validated vs locally patched llama.cpp oracle (prompt1 8/8, Hello
  16/16 ids exact; logits r=0.99997).
- **113 (goal 6):** docs restructured: README 1433→~130 lines, active docs vs
  `docs/HISTORY/` archive, canonical STATUS/INDEX/OPERATIONS, per-model pages,
  compact ADR table, round index; all active/archive links checked. Also fixed
  a round-112 chat-template regression: `reasoning_effort => 0.9` is now
  injected only for `inkling2`, so Muse chat/serve/vision templates render
  again (verified `tok --chat`); Qwen4 startup log no longer claims no
  prefix reuse. Build/tests green.
- **114:** `flow` registry updated for Qwen4/Qwen35-MoE/femto (Qwen4:
  engine/QSA/GDN/MoE/snapshots fast; gaps grouped+batched prefill, MTP;
  Qwen35 dense GDN Q8_0; Qwen35-MoE grouped fast; femto features + CPU-ref
  generics + phase-2 gaps); Qwen4 real GGUF chat template now renders via a
  generic `.get` rewrite (`tok --chat` 28 tokens; `--think` sets effort high),
  validated end-to-end: `run` chat output `"The capital of France is
  **Paris**."`; serve identical prompt 1548 → 297 ms (`cached_tokens=28`),
  turn-2 `cached_tokens=35/53` (971 vs fresh 2430 ms, same `"Berlin"`
  answer), snapshots 44/41 ms save, 16 ms restore; tokenizer regression tests
  for `reasoning_effort` injection and map-get rewrite. Tests: engine 60 + 13
  ignored, gguf 10, model 3, serve 6, tokenizer 4.
- **115:** Qwen4 long-prefix reuse with the real template: 72-token user1 /
  95-token turn-2 → `cached_tokens=77/95`, **989 vs fresh 3864 ms**, same
  `"The capital of Italy is **Rome"`; restore 15.2 ms, saves 40.0/38.9 ms
  (67.1 MB snapshots); exercises QSA cells 0..77 + ~19 pooled blocks + GDN/PLE.
  Ignored Qwen4 oracle tests now resolve `INF_QWEN4_MODEL` → current shard
  path → old path. New `tools/ref/smoke_models.py` cross-model smoke
  (tokenizer ids/chat counts, `flow` wiring, raw8 ids);
  `--gen` 32/32 PASS and `--heavy` PASS (Qwen3-30B, Muse, femto raw8 exact).
  Tests unchanged and green.
- **116:** prior-art scan of the attached 104-item engine list (`list_of_llm_
  inference_engines.md`; list claims, no repo fetches): C 8 / P 15 / N 81;
  ~25 new adjacent items, integrated into [PRIOR_ART.md](PRIOR_ART.md) §2/§6 and
  [engine_list_scan.md](../tools/ref/engine_list_scan.md). Key leads: Magnitude
  (Vulkan MoE engine with predictive per-token expert prefetch, per-chip
  auto-tune, flexing KV), Citron (only Vulkan Qwen4 in list: deferred-commit
  drafting, `--looped`), Qwen4 QSA prefill cluster (PolyStrata/Strix/Talus),
  Qwen4 DFlash2 alternatives (Aether/Talus/Radiance/BrackWhale), PrismML
  `PTQ1_0` llama.cpp fork + Arcan Inkling-2-Mini + bitnet ternary LUTs for
  femto phase 2, llama.cpp `--moe-cache-fit`/shared-prefix slots, `/metrics` +
  grammar/JSON serving ideas. No experiments run; follow-ups in PLAN P7.
  Stale wording fixed (ExLlamaV3 RDNA/ROCm, Strata/PolyStrata stacks, Basalt
  Blackwell-only, seppia CUDA + HIP fork, PTQ1_0 upstream-only wording).
- **117:** (1) **Qwen4 headless prefill** — non-final prompt tokens skip the
  248,320-logit mHC/head + readback + per-token wait; deferred queue drained
  before next host upload. A/B: 512 tokens **14.79→13.54 s**; 2058 tokens
  **62.36→57.20 s** (−8.3 %); 8-gen continuation identical; decode unchanged;
  serve snapshot reuse revalidated (repeat 28/28 294 ms, turn-2 35/53 893 ms).
  (2) **P7 prior art verified by deep reads** (`scan_qwen4_prefill_spec.md`,
  `scan_magnitude_llama.md`, `scan_femto_prior.md`): Citron is now Citri with
  DFlash2 default-on (deferred-commit = verifier prefix-restore fold, not
  draftless; Q8 drafter 272 MiB + 242.5 MiB selector tables → 8 GB fit risk,
  MTP first unless ≥0.3 GiB free); PolyStrata tiled FP32 QSA scorer + radix
  top-k verified (+27.4 % prompt on RDNA1 at 157k; gfx103x tiling +15 % at 128K
  on RX 6900 XT); Looped Qwen4/Prompt-Split/Strix reframed; Magnitude prefetch
  is a measured interest ledger with economic gate `p ≥ w_net/s_demand`, 60 s
  pre-load auto-tune and elastic KV/prefix cache (Vulkan real; not gfx1032-
  tested); llama.cpp delta only 20 commits/0 behind — list features already in
  pinned `70138320` (HRX default off, `--moe-cache-fit` CUDA-internal, shared-
  prefix slots PR #32358); PrismML fork has Vulkan PTQ1_0 shaders but no
  Inkling/weight blocks/32-wide FWHT; Arcan/Maya confirm Inkling-2-Mini
  semantics but no PTQ1_0/prism. Docs: PRIOR_ART §6 + qwen4/femto/STATUS/PLAN
  P7; tests green (60+13, 10, 3, 6, 4).
- **118:** **multi-track prefix cache** in `Session` (serve tests 6→8): snapshots
  are self-keyed by their token prefix and kept in one LRU pool
  (`INF_SNAP_CACHE_MIB` default 2048, `INF_SNAP_MAX` default 48), so several
  conversation tracks coexist; a new request restores the longest matching
  snapshot from any track and switching back stays warm. Live Qwen4 serve
  (ctx 1024, real template): A cold 28/0 1477 ms; B 16/28 cached 704 ms (shared
  pos-16 periodic checkpoint; new Rome completion); A again 28/28 298 ms; A
  turn-2 35/53 873 ms; B again 28/28 298 ms; B turn-2 35/52 715 ms; 15 entries /
  ~954 MiB retained. Draft-attached sessions only restore along the live KV.
  Tests: engine 60+13 ignored, gguf 10, model 3, **serve 8**, tokenizer 4.
- **119:** diagnostics endpoints **`GET /slots`** (JSON: retained snapshot list
  with pos/tokens/bytes/kind/last_used, pool limits, cached prefix length,
  requests/generated/queue/errors counters) and **`GET /metrics`** (Prometheus
  text: up, uptime, request/error/prompt/cached/generated/token counters, queue
  depth, snapshot entries/bytes/budget/max, last prompt/cached/prefill/decode
  gauges). Shared `ServerState` is updated by the worker after each job and
  refreshed from Session; handlers read the last published state without
  touching the generation queue. Live Qwen4 serve (ctx 1024, A/B/A): `/slots`
  → 7 entries / 465,725,128 B, budget 2048 MiB / 48, cached_prefix 35,
  requests 3, generated 24, queue 0, errors 0; `/metrics` → 84 prompt tokens,
  44 cached, 24 generated, last cached 28, last decode 190.752 ms. Tests: engine
  60+13 ignored, gguf 10, model 3, **serve 9**, tokenizer 4 (new diagnostics
  view test).
- **120:** optional **snapshot persistence** (`INF_SNAP_DIR`): `store_snapshot`
  writes prefill/end snapshots to `snap-<hash>.bin` (magic `INFSNP01`,
  canonical model key + arch + ctx + kind/pos/tokens/logits/data); boundary
  checkpoints stay RAM-only. Startup loads matching files (incompatible/other-
  config files skipped, not deleted; newest mtime wins duplicates), LRU caps
  apply and evicted files are deleted; `reset()` memory-only. Live two-process
  Qwen4 test (ctx 1024): run 1 A/B → 4 files / 270,296,292 B; fresh process
  loaded 4 (266,322,168 B); A repeat **28/28 cached**, B repeat **28/28**, A
  turn-2 **35/53**, same content; `/slots` 8 entries / 533,748,040 B; restores
  ~16 ms, saves ~37–47 ms. Unit test for file round-trip + header validation
  (model/arch/ctx/magic/truncation) + content-keyed file names. Tests: engine
  60+13 ignored, gguf 10, model 3, **serve 10**, tokenizer 4.
- **121:** **non-streaming `logprobs`/`top_logprobs`** (chat: `logprobs: true`
  + `top_logprobs: 0..20`; completions: `logprobs: N`). `GenParams`/`GenResult`
  carry `logprobs`/`top_logprobs`; baseline loop computes raw-logit log-softmax
  (`log_softmax_topk`, chosen logprob + top-N alternatives) only when requested;
  spec+logprobs rejected (`--spec off`); stream+logprobs → 400. Chat returns
  `choices[].logprobs.content[{token,logprob,bytes:null,top_logprobs}]`;
  completions returns `{tokens,token_logprobs,top_logprobs:[map]}`. Live Qwen4
  (ctx 1024, greedy): chat 4-gen `The` −0.07411 / ` capital` −6.4e-5 / ` of`
  −2.1e-4 / ` France` −1.2e-3, top-3 each, chosen = top-1 (greedy); no-top case
  `top_logprobs: []`; completions 4 tokens with 2 alternatives each; sampled
  temp 0.7 seed 7 request returned logprobs as well (chosen still top-1 on this
  prompt); stream+logprobs 400. Unit test for `log_softmax_topk` (ordering,
  logprob = logit − lse, probabilities sum 1, top_n=0/overflow). Tests: engine
  60+13 ignored, gguf 10, model 3, **serve 11**, tokenizer 4.
- **122:** **split-K QSA attention** (q8 default): `qsa_attend_split.comp`
  splits selected cells across 4 WGs/head (64 WGs) with partial
  `(bmax, sum, V[256])` records; `qsa_attend_merge.comp` combines + gates.
  Enabled when q8, not GQA, `n_sel >= 64`; `INF_QWEN4_QSA_SPLIT=0` disables,
  `INF_QWEN4_QSA_SPLITS=2..8` picks splits. `qsa_gpu_bench`: pos 1000
  1226.8→505.4 µs, pos 2040 2402.8→889.5 µs per layer; maxdiff vs 16-WG
  1.6–3.0e-7. Production A/B (same window): 2058 prefill **56.94→52.56 s**
  (−4.38 s, −7.7 %), decode at 2058 **36.7→32.7 ms/step** (−10.9 %); 512
  prompt 13.46→13.16 s; outputs identical (8-gen + 2058 2-gen). f16/GQA
  paths unchanged. Tests unchanged/green: engine 60+13 ignored, gguf 10,
  model 3, serve 11, tokenizer 4 (ignored `qsa_gpu_bench` now also validates
  split vs 16-WG and times split=2/4/8). Docs: qwen4/STATUS/OPERATIONS/PLAN
  P2+P7/PRIOR_ART §6/ROUNDS/handoff.
- **123:** **constrained JSON-object decoding** (`response_format: {"type":
  "json_object"}`; new `crates/inferdna2-serve/src/json_grammar.rs`): byte FSM
  over object/array/strings/escapes/numbers/literals with prefix check; per-state
  allowed-token cache (raw bytes via new `Tokenizer::token_bytes`; cached per
  Session); baseline loop masks non-allowed logits to `-∞`; EOS/EOT only after
  root object closes; `json_schema`/unknown types 400; json+logprobs 400;
  json+stop 400; stream supported; SPM/spec rejected; syntax-only, truncation
  can invalidate (`length`). Live Qwen3-0.6B Q4: person `{"name":"Alice",...}`,
  capital `{"capital":"Paris"}`, nested array, types (`count/ratio/ok/nothing`),
  Japanese greeting `こんにちは`, streaming `{"answer":"4","confidence":0.95}`,
  errors 400, plain unchanged; Qwen4 GPU run blocked by `vkAllocateMemory`
  (CPU fallback); CPU-fallback first request valid `{"capital":"Paris",
  "country":"France"}` (72 s). Tests: 4 new JSON grammar unit tests; serve
  **11 → 15**; engine 60+13 ignored, gguf 10, model 3, tokenizer 4. Docs:
  OPERATIONS/README/ARCHITECTURE/qwen4/STATUS/PLAN/PRIOR_ART/ROUNDS/handoff.
- **124:** **tiled scorer + radix top-k `qsa_select`** (new
  `qsa_select_score.comp`: one thread per pool over a grid of WGs, ordered f32
  keys; `qsa_select_topk.comp`: 4-pass 8-bit MSD radix select of top 512 pools,
  ties by lower index, ascending-index output). Default on for sparse
  selection with `n_pool >= 512` (`INF_QWEN4_QSA_RADIX=0` disables); dense
  path stays `qsa_select`. New ignored `qsa_select_bench`: CPU-validated sets
  at 513/525/1024/2048/4096/8192 pools + all-equal tie case (pools 0..511);
  per-call µs old→new: 350.7→232.6 / 418.8→232.4 / 643.1→333.4 / 1582.6→623.1
  / 4894.1→787.0 / 15281.7→3323.1 (host-visible bench pool, conservative;
  production device-local). **Production e2e A/B at 4k+ not run:** Qwen4
  `vkAllocateMemory` failed at test time (CPU fallback 0.7 tok/s) for both
  serve and run; 2058 path unaffected except last ~7 sparse tokens. Tests:
  engine 60 passed + **14 ignored**, gguf 10, model 3, serve 15, tokenizer 4.
  Docs: qwen4/STATUS/OPERATIONS/PLAN/P7/PRIOR_ART §6/README/ROUNDS/handoff.
- **125:** **round-124 radix select validated end-to-end + Qwen4 JSON retest**
  (GPU allocation recovered; transient `vkAllocateMemory`/CPU/host-QSA attempts
  discarded, final runs full GPU QSA): 2058 prompt radix off→on **52,766.3 →
  52,558.1 ms**, decode 32.7→32.3 ms, both `" The capital"`; **4096-token prompt
  ctx 8192: prefill 113,675.3 → 110,364.3 ms (−3.31 s, −2.9 %), decode 34.8 →
  31.3 ms (−10.1 %), both `" is Paris"`**. Qwen4 `response_format: json_object`
  live on full GPU (248k vocab): capital `{"capital":"Paris","country":
  "France"}` 2.19 s; Japanese `{"city":"東京","country":"日本","greeting":
  "こんにちは"}` 1.80 s; nested 3-item price array 3.94 s. Tests unchanged/green:
  engine 60+14 ignored, gguf 10, model 3, serve 15, tokenizer 4. Docs:
  qwen4/STATUS/OPERATIONS/PLAN/P7/PRIOR_ART §6/README/ROUNDS/handoff +
  round124 addendum.
- **126 — four-lane sprint (see round126 handoff for details):**
  - **Long-context radix:** 8000-token prompt ctx 8192 radix-on e2e = **299.2 s**
    prefill / 32.9 ms decode / `" The capital"` (full GPU QSA, 100 MiB state).
    16k/32k runs skipped: 4k→8k scaling (110→299 s) implies ~15 / ~45–50 min
    per run; 32k select bench still 3.3 ms/layer.
  - **Qwen4 attention/spec:** `qsa_attend_rows` + merge (8 query heads/KV head,
    split-K, shared q8 K/V in LDS) validated (maxdiff ≤5.2e-7 vs 16-WG) and
    benched at device-local K/V: pos 2040 **198.1 vs 253.1 µs split4 / 525.8
    16-WG** (1.28×/2.65×), pos 2100 sparse 201.4 vs 262.4 µs; pos 1000 146.6 vs
    163.8 µs; **default OFF** (`INF_QWEN4_QSA_ROWS=1`; splits auto 8/12 or
    `INF_QWEN4_QSA_ROWS_SPLITS`); 2058-prompt same-window e2e off→on:
    **52,134→50,905 ms prefill (−2.4 %), 30.1→29.4 ms decode**, output
    `" The capital"` identical (single pair; default still off pending 4096
    A/B). Batched-prefill + MTP/DFlash2
    assessment: batched B=16 natural (all dense types except BF16 have existing
    `gemm_*`; main gap grouped IQ MoE); target 12–20 s for 2058; MTP `blk.40`
    actually **30 tensors / 464 MiB**, expected 1.1–1.3×, DFlash2 **fits memory**
    (~0.8–0.9 GiB with rollback) — MTP first, DFlash2 conditional; see
    `tools/ref/qwen4_batch_mtp_assessment.md`.
  - **Serving:** OpenAI `tools`/`tool_choice` pass-through + tool history
    rendering + Qwen3 JSON/Qwen4 XML `<tool_call>` parsing into
    `message.tool_calls`/`finish_reason:"tool_calls"` (non-streaming; 400 for
    stream+tools, json_object+tools; Qwen3-0.6B live weather tool + tool-result
    follow-up). JSON grammar **fuzz/property tests**: 9 tests, ~4.4M exhaustive
    cases + random/mutation/chunking, no FSM bug; 3 documented value-layer gaps
    (raw non-UTF8 strings, unpaired `\uXXXX` surrogates, f64 overflow) which
    syntax-only mode intentionally accepts. Tests now engine **61 passed + 19
    ignored**, gguf 10, model 3, **serve 30**, **tokenizer 7** (111 passed total).
  - **P7:** Magnitude-style **prefetch offline replay**: env `INF_MOE_ROUTE_TRACE`
    + Qwen3-30B trace (52 tok × 48 layers) + replay; verdict **TUNE / don't wire
    now** — best calibrated predictor 41% useful precision on non-resident
    experts, realized −0.15 ms/tok (oracle bound 11.18 ms/tok); precision on
    non-resident misses is the blocker. Femto phase-2 first slice: Vulkan
    **PTQ1_0 GEMV + 32-wide FWHT** kernels validated on real femto weights
    (GEMV vs CPU fold+dequant max_abs 3.1e-6; FWHT bit-exact), bench gate_up
    0.0335 ms/expert batched down 0.0264; remaining engine wiring/cache/other
    ops. Artifacts: `tools/ref/prefetch_replay.{py,md}`,
    `tools/ref/qwen4_batch_mtp_assessment.md`, `femto_gpu.rs` + shaders.
- **127 — serving polish; Qwen4 validation blocked by VRAM:**
  - **Streaming tools:** `stream:true` + active `tools` now works (previously 400):
    generation is buffered (markup parseable only at end), then SSE role chunk,
    one `delta.tool_calls` chunk per call (`index/id/type/function{name,arguments}`),
    finish chunk (`finish_reason:"tool_calls"` + usage), `[DONE]`; plain content
    is one content delta + original finish reason; no raw `<tool_call>` markup
    on the wire. Live Qwen3-0.6B: weather stream gave `get_weather` Paris
    arguments + finish `tool_calls`; plain-with-tools content equal to
    non-stream; no-tools stream still real per-token deltas; `tool_choice:"none"`
    normal stream; `json_object`+tools still 400.
  - **`logit_bias`:** chat/completions accept token-id→bias object in
    `-100..100`, added to raw logits before logprobs/JSON masking/sampling;
    invalid keys/values/range 400; rejected with speculation. Live Qwen3-0.6B:
    baseline `"The capital of France is **Paris**"`; ban `"Paris"`(59604) and
    `" Paris"`(12095) → `"**Borde"`; boost +100 → `"ParisParis..."`; completions
    ban → `"…? A) Rome B) Rome"`; stream+ban and logprobs+ban consistent.
  - **Qwen4 rows A/B and 16k/32k e2e not run:** Qwen4 GPU init failed
    `vkAllocateMemory` even at `--ctx 512` (desktop/game apps held VRAM); the
    row kernel remains default OFF and 16k/32k remain pending.
  - **Round-128 rows default + long context (see round128 handoff):**
    quiet same-window e2e A/B rows off→on (radix on, identical outputs):
    2058 52,134→50,905 ms (−2.4 %), decode 30.1→29.4 ms; 4096 109,150→104,812 ms
    (−4.0 %), decode 31.4→30.2 ms; 8000 224.1→213.3 s (−4.8 %), decode
    33.0–34.0→32.2 ms (first 8k on sample 251.9 s was under external load; rerun
    quiet = 213.3 s; three off samples 224.0/224.0/224.3 s). `qsa_attend_rows`
    **now default on** (`INF_QWEN4_QSA_ROWS=0` opts out). Long prompts rows on:
    16000 = **451.8 s** / 34.5 ms (`ctx=16384, 200 MiB`), 32000 (ctx 32768,
    400 MiB) = **1,026.5 s** / 41.2 ms (`" is Paris"`; 16k `" The capital"`).
    Tests unchanged 118 passed / 19 ignored.
  - **Prefetch longer-trace follow-up (partially salvaged):** planned 64-slot
    multi-prompt trace + held-out rewrite was blocked by VRAM pressure (64
    slots failed allocation; auto-shrank to 52/51). Three 160-decode traces at
    reduced cache were replayed with the verified r126 script: xlayer_all/N8
    admits 1.7–3.3/tok at 56–63% calibrated precision → **+0.09–0.18 ms/tok**
    full contention (+0.23–0.40 half), sign flip vs r126's −0.15 but still
    below ≥2 correct/tok and +0.5 ms/tok go/no-go; **TUNE stands**. WIP rewrite
    reverted (patch under scan_work); see `prefetch_replay.md` §11.
  - Tests now engine **61+19 ignored**, gguf 10, model 3, **serve 37**,
    tokenizer 7 (**118 passed total**); release rebuilt.
- **129 — batch primitive, json_schema subset, Qwen4 tools live, prefetch held-out:**
  - **Batched Qwen4 prefill (primitive only, no e2e path):** `batch_gemm` +
    shape-aware `batch_project` (`BatchGemm` Q4_K/IQ/mHC-up/shared, Q5_K n32;
    `PackedGemv` mHC-down/BF16/F32) validated vs per-row GEMV on real weights
    (max_abs ≤1.31e-5, rel ≤3.75e-6). Fair m=16 dense cases: packed 16×GEMV
    9.40 ms → hybrid **6.92 ms (1.36×; pure GEMM 10.15 ms 0.93×)**; qkv 2.19×,
    wq 2.10×, wo 1.50×, mHC-up 1.50×. **Not wired:** layer-major batch still
    blocked by per-token `record_moe_gpu` fixed buffers/host syncs (~480/chunk),
    per-row QSA (~160 syncs/chunk) and unbatched mHC/PLE; dense-only ~2.3 ms/tok
    (~9 %) would be eaten by syncs. No `INF_QWEN4_BATCH`; old path unchanged.
    Report `tools/ref/qwen4_batch_prefill_r129.md`.
  - **`json_schema` subset constrained decoding:** order-preserving schema
    compiler/NFA for objects (declaration-order properties, `required`,
    `additionalProperties`), nested objects/arrays (`items`, `minItems`/
    `maxItems`), string/number/integer/boolean/null, scalar `enum`; unsupported
    keywords 400; no trailing whitespace in schema mode; streaming chat+
    completions; tools/logprobs/stop 400; greedy spec 500 `--spec off`;
    non-greedy spec works. Live Qwen3-0.6B: `{"capital": "Paris", "country":
    "France", "population": 67000000}` (order/types), nested+array+enum+optional,
    completions+stream finish stop; 20 bad-schema 400s; `json_object`/text
    regressions pass. Limits: fixed order, canonical keys/enums, no
    `format`/`pattern`/numeric/length; `json_grammar` 26 tests, serve 54 total.
  - **Qwen4 tools live + prose:** parser now keeps non-whitespace prose around
    `<tool_call>` blocks as `content` (pure markup still null; stream emits
    prose content delta then tool deltas). Live Qwen4-35B: content `"I'll check
    the weather in Paris for you right away."` + `get_weather` `{"city":
    "Paris"}` finish `tool_calls` (192 prompt/37 gen); tool-result follow-up
    `"The weather in Paris is currently 15°C with cloudy conditions."` (192/53
    cached); stream 4 events (role, prose, tool_call, finish)`; no-tools
    `"The capital of France is **Paris**."`.
  - **Prefetch held-out (kills r127 positive):** production 64-slot still
    failed alloc (65/64/63 slots; WDDM 5.4–6.0 GiB), so 5×160-decode traces at
    52/51 slots (r127 p1–p3 + new civics/palindrome). Held-out calibration:
    xlayer_all/N8 within-trace admits 5.43/tok at 41.7% prec (2.27 correct/tok)
    → **−0.245 ms/tok** (p1 +0.11, p2 −0.94, p3 −0.21, p4b −0.07, p5b −0.12);
    LOPO admits 0 (cross-prompt useful precision 16.3%). Token/bigram lead:
    pooled +0.19/+0.14 ms/tok, one trace +0.50, but LOPO 0 and eviction negative
    (token −0.18, bigram −0.21). **TUNE / do not wire**; r127 +0.09–0.18 was
    LOO optimism. Report `prefetch_replay.md` §12.
  - Tests: engine **61+20 ignored** (new ignored `batch_gemm_bench`), gguf 10,
    model 3, **serve 54**, tokenizer 7 → **135 passed / 20 ignored**.
- **130 — batched Qwen4 prefill e2e, Qwen3 cache tuning, `n` choices, femto GPU forward:**
  - **Batched Qwen4 prefill e2e (`INF_QWEN4_BATCH=1`, default off):**
    layer-major B=16 path in `qwen4_cpu/gpu`; GDN `attn_qkv_gate` + `ssm_out`
    batched over rows (`record_batch_proj`), per-row mHC/beta/conv/delta/
    router/routed-MoE/combine inside one cmd per layer; QSA layers + PLE per
    row; snapshots clamp chunks to boundaries; final row mirrors token path.
    Greedy A/B (identical outputs): 32 ids 1,127.7→1,062.7 ms (−5.8 %);
    **2058 50,600.1→46,631.7 ms (−7.8 %; wall 62.15→58.02 s)**; **4096 ctx8192
    103,975.5→96,628.3 ms (−7.1 %; wall 116.03→108.03 s)**; decode unchanged.
    Batched mHC tried/correct but +15.7 % (32 KB row copies/barriers + 5-WG
    down GEMM) → reverted. Remaining: mHC, QSA projections, router, shared
    expert, `beta_alpha` per-row; routed MoE/QSA attention per row; PLE host
    syncs; grouped MoE next. Report `qwen4_batch_e2e_r130.md`.
  - **Qwen3-30B cache tuning:** `--expert-cache-mib 6144` (69–70 slots/layer;
    65 at 5632) → 24-gen 36.20→34.75 ms/step (40.87→36.00 misses/tok) and
    128-gen 31.30→30.4 ms/step (18.90→14.64); identical greedy ids on all
    recommended runs; upload 5245→4112 MB. Protect/preload/prefill-scoring
    changes no gain (protect slots/8 optimal; full preload best). `INF_MOE_CACHE_FIT=1`
    auto-fits to budget (opt-in, default off; leaves little VRAM/overshoots
    load); 6144 in load ~+0.4–0.9 s, so short one-shot wall can be slower
    while sustained decode wins; 5/43 non-recommended 128-gen runs flipped a
    near-tie id. Report `qwen3_cache_tune_r130.md`; code only `moe.rs` (+29/−4).
  - **OpenAI `n` choices:** chat/completions non-streaming `n` 1..=8; choices
    indices 0..n-1 with own message/text/logprobs/finish; sequential from
    same prompt; temp>0 seeds `seed+i`; prompt counted once, completion summed;
    `stream:true`+`n>1` 400; invalid n 400; n=1 unchanged. Live Qwen3-0.6B
    (chat n=2, logprobs, completions n=2, errors); serve 55 tests.
  - **femto GPU forward prototype (`FemtoGpuForward`):** full token forward on
    gfx1032 (embedding+inverse FWHT → prelude → loop core ×3 incl. attention/
    shortconv/depth mix/router → MoE 8 experts PTQ1_0+SiTU+FWHT → head Q3_K+
    softcap); 48 slot visits on GPU, K/V+shortconv state on device, only
    16-word router readback, expert slices streamed from mmap. Matches CPU
    logits worst max_abs 4.86e-5 / r=1.0, argmax equal every step, greedy
    `[152717,13,68014]`, reset bit-exact; **CPU 1442 vs GPU 287 ms/tok (5.0×)**;
    expert-slice upload 4.5–6.5 ms/layer dominant. 7 ignored femto tests pass;
    12 new shaders; not wired to Runner/serve/snapshots; K/V fixed at open
    (25 MB@ctx64), full-attn pos+1≤4096; no "Hello" 16/16 run yet.
  - Tests: engine **61 passed + 23 ignored** (3 new ignored femto GPU tests),
    gguf 10, model 3, **serve 55**, tokenizer 7 → **136 passed / 23 ignored**.
- **131 — streaming tools, token history, femto GPU engine, Muse GPU verify, Qwen4 batch experiments:**
  - **Incremental tool-call streaming (serve-tools, server.rs only):** removed the
    buffered handler; `ToolStreamParser` emits prose `delta.content` as
    generated (holds only partial `<tool_call>`/think suffix), Qwen3 JSON
    start chunk when `"name"` parses + canonical argument fragments at
    argument/top-level close, Qwen4 XML each call at `</tool_call>` close;
    lazy role chunk, finish `tool_calls` iff any call, usage + `[DONE]`;
    malformed falls back to raw content (malformed-after-name keeps start +
    raw span); `n>1` stream 400; no-tools/`tool_choice:none` unchanged.
    Live: Qwen3 start/name +179 ms, args +244, finish +258 (old first delta ==
    finish); Qwen4 first content 1.25 s before finish, call 70 ms before;
    streamed content+args == non-stream for both; 2-call prompts emit both.
    13 new `tool_stream_*` tests replace 7 buffered; serve 65.
  - **Assistant token-id history (serve-history + wiring):**
    `Tokenizer::encode_with_overrides` (GPT-2/SPM state semantics; 11 tokenizer
    tests) + `history.rs` (`TokenHistory` LRU cap `INF_TOKEN_HISTORY`=64/0 off;
    `sanitize_messages` PUA sentinels before last user; `derive_content_ids`;
    6 tests) wired into `handle_chat` (sanitize → render → overrides; record
    plain chat only; `INF_TOKEN_HISTORY_DEBUG=1`). Live 2-turn Qwen4/Qwen3:
    record/sanitize debug confirms `ids == re-encode`, `overrides=1`, but
    `cached_tokens` delta **0** (Qwen4 43→43, Qwen3 21→21) — canonical
    generations already matched; 6/6 sampled outputs canonical. Mechanism
    verified with differing ids in unit test; only helps non-canonical
    tokenizations; Qwen3 non-think think scaffold not in history rendering.
  - **femto GPU engine (`--femto-gpu`/`INF_FEMTO_GPU=1`, default off):** LRU
    expert-slice cache (1.74 MB/slot; default pool min(free−384 MiB, 2048 MiB)
    = 1232 slots/2046 MiB; `INF_FEMTO_GPU_EXPERT_MB`; 3072 MiB tested),
    `FemtoCpu.gpu` dispatch + CPU fallback on GPU open/alloc failure, CLI flag
    on run/chat; GPU snapshots unsupported → replay. **Hello 16/16, prompt1
    8/8 exact**; 79.7 % hits, upload 129.6 MB/tok (−80.6 %), **143–145
    ms/tok** vs 287 ms r130 and 4.04 s/tok CPU CLI; 7 ignored GPU tests +
    `expert_cache_lru_policy`; serve-env not live-tested; fallback not forced.
  - **Muse GPU verify/prefill (`INF_MUSE_GPU_VERIFY=1`/`INF_MUSE_GPU_PREFILL=1`,
    opt-in):** offloaded layers' 8 matmuls + head for verify chunks m≤16
    (DFlash/prompt-lookup) via new `muse_gemm_iq3_soa.comp` (bit-identical to
    generic on 4 shapes) + existing Q4_K/Q5_K kernels; prompt chunks m≤64;
    CPU keeps norms/attention/gate/KV. p2 DFlash k14: verify 1883→1368 ms
    (−27 %), 16-gen 2651→2196 ms (−17 %; 6.0→7.3 tok/s); n24 5093→4367, n32
    5506→4692; prompt-lookup k8 n16 gen 2784→2153 ms (−23 %); short-prompt
    prefill −22 %; p2 prefill +2–5 % (neutral); ids identical p2 n16/n24/n32
    + prompt-lookup; near-tie flip on short-prompt DFlash vs CPU verify (GPU
    matches base greedy) → keep opt-in; 2 new ignored GPU tests.
  - **Qwen4 batch next slice (batch2): NEGATIVE — r130 path retained.** QSA
    projection batching only: 2058 51,057→50,018 ms (−2.0 %), +2.67 s worse
    than r130 batch; QSA + true batched mHC (4 shaders): 50,767→49,583 ms
    (−2.3 %), +2.23 s worse; both exact `" The capital"`; 4096 run
    asymmetric/ignored. r130 GDN-only repeat 51,023→47,351 ms (−7.2 %).
    QSA `idx_q/idx_k/wk/wv` are BF16 → only wq+wo batchable; staging/copies/
    barriers exceed GEMV savings; mHC down 9-WG/low occupancy. Short default-on
    prototype: 8 ids +13.3 % slower, 16 ids −2.4 % → default-on needs ≥16–24
    tokens. `qwen4_gpu/cpu` byte-identical to a7ab820; mHC shaders moved out.
    Report `qwen4_batch_r131.md`.
  - Tests: engine **62 passed + 25 ignored** (femto cache test; 2 new ignored
    Muse GPU tests), gguf 10, model 3, **serve 65**, tokenizer **11** →
    **151 passed / 25 ignored**; release build green.
- **132 — Qwen4 batch default-on, femto speed, Muse prefill gate, cache default, JSON Schema extras, streaming logprobs, history demo:**
  - **Qwen4 batch (`INF_QWEN4_BATCH` default ON ≥24 tokens; device-local scratch):**
    policy in `qwen4_cpu.rs` (`=0/off/false/no` off, `=1`/other forces,
    `INF_QWEN4_BATCH_DEBUG=1` logs `policy: mode=default|off|forced on=… ids=…
    default_min=24`); `batch_x`/`batch_o` moved device-local, host-visible
    staging (`+1.31 MiB`) only for public `batch_gemm`/`batch_project` API.
    Same-window 2058 ctx8192: off (70.9 s cold load) **56,021.2 ms** → default
    (11.9 s load) **46,284.9 ms (44.5 tok/s)** → forced **46,284.4 ms**, all
    `" The capital"`; loaded off inflates ratio (−17.4 %), expected quiet
    −7–8 %; batch ≈ r130 46.6–47.4 s → scratch neutral-to-small. Short default:
    8/16 token path (texts equal off), 24/32 batch (` Paris.`; d24 895.4 vs
    946.7 ms, d32 1068.8 vs 1144.3, different windows). Threshold 24 from
    clean r130 sweep (5 +5.2 %, 8 +2.0 %, 12 +1.0 %, 16 −4.2 %, 24 −2.4 %,
    32 −0.9 % noisy; earlier 32 −5.8 %). Not re-run: 4096 (r130 −7.1 % stands),
    snapshot restore, cache slots. Report `qwen4_batch_r132.md`.
  - **femto GPU speed round:** host-visible `HOST_CACHED` router meta direct
    map (no staging alloc/transfer submit), `phase2(i)+phase1(i+1)` merged
    into one submit (`pending_phase2`), default pool 2048→**3072 MiB/1849
    slots** (ctx64 free 6525; ctx4096 free 5013 → ~1.9 GiB left; c3072 0
    evictions vs 16/10), token-stage trace under `INF_FEMTO_GPU_TRACE=1`.
    **Hello16 121.2–123.5 ms/tok** (vs r131 145.0; −15–16 %), **prompt1 97.4–
    100.0** (vs 181.6; −45–46 %), default-ctx Hello4 119.1 (vs 132.9; −10.4 %);
    8/8-hit visit 1.97→1.31 ms (mixed-tree base; r131 quiet 1.7 → predicted
    ~1.0–1.1 quiet); upload ~2.83/visit; Hello16/prompt1/ctx4096 exact;
    `expert_cache_lru_policy` + **7/7 ignored GPU tests**; alloc-fallback
    exercised live (1849-slot alloc failed under co-tenant VRAM → 924 slots);
    7/7 tests passed. Not measured: token-stage split, c3072 counters, true-r131
    same-window A/B (`r132_target` was a mixed-tree build; r131 recorded refs
    used). Report `femto_gpu_r132.md`.
  - **Muse prefill gate + re-validation (LDS shader negative):** `muse_cpu.rs`
    only (+14/−2): `INF_MUSE_GPU_PREFILL=1` gated to chunks **m≤16** by default
    (`INF_MUSE_GPU_PREFILL_MAX` 1..64; 64 = r131); p2 55-tok stays CPU
    (`gpu_layers=0`), short m=6 1401.7→1157.1 ms (−17.4 %), id `[13796]`.
    Back-to-back r132 on r131 55-tok prompt: DFlash k14 OFF→ON verify
    **1916.0→1350.9 ms (−29.5 %)**, 16-gen **2729.0→2163.4 ms (−20.7 %)**,
    14/14 both, ids identical/equal r131; prompt-lookup gen 2927.1→2391.1,
    verify 1302.5→1048.3; p2 prefill gate = CPU path (window noise 4142.7 vs
    4772.4; MAX=64 GPU 3711.9, not clean). LDS/SoA IQ3_XXS GEMM variant:
    parity bit-identical (`neq=0/max_diff=0e0`, 4 shapes) but **not a reliable
    win** (verify 1350.9 vs 1368, gen 2163.4 vs 2196, ffn 449.3 vs 457.6;
    chunk +1.3 %, wo +20 %, short GPU layers +25 %) → **reverted** to r131
    shader; only gate landed. Both flags remain opt-in; n24/n32/short-DFlash/
    chat parity not re-run. Report `muse_gpu_r132.md`.
  - **Qwen3-30B cache default 6144:** CLI default + help (`cli/src/main.rs`)
    and serve default (`session.rs` line 111) 5632→6144; `moe.rs` comment only;
    `INF_MOE_CACHE_FIT` stays opt-in. IQ3_XXS: 68–69 slots, 36.0–37.4
    misses/tok, upload 2333–2425 MB (vs 2671.5), ids identical. **Q4_K_M**
    (2.92 MiB/slot, 16.35 GiB arena): auto-caps 43→**41 slots** (2 failed;
    vs 40 at 5632), 46.7 misses/tok (−6.7 %), upload 6452 MB (−4.5 %), hit
    75.0 %, ids identical; Q4 decode IO-confounded (142–146 ms/step fast vs
    646–813 paged; expected ~142–150 vs ~145–152), wall dominated by 39–145 s
    preload. Near-tie caveat for long runs. Report `qwen3_cache_r132.md`.
  - **JSON Schema extras (`json_grammar.rs`):** scalar `const` (canonical
    bytes; `const`+`enum` intersection; escape-equivalents rejected);
    `minLength`/`maxLength` in **Unicode code points** (raw UTF-8, escapes,
    surrogate pair=1; strict UTF-8/no lone surrogates); **exact-decimal**
    `minimum`/`maximum`/`exclusiveMinimum`/`exclusiveMaximum` for number/
    integer (draft-07 numeric + draft-04 boolean; tightest wins; integer bounds
    normalized; no f64; >2^53 exact); `minProperties`/`maxProperties` (emitted
    count; order/required); exact prefix-reachability pruning. Still 400:
    oneOf/anyOf/allOf/not/$ref/pattern/format/multipleOf/uniqueItems/...;
    behavior change `{"type":"integer","enum":[1.0]}`/const 1.0 now 400.
    Tests: serve **74** (json_grammar 32: 26+6). Live Qwen3-0.6B: 79 checks,
    77 ok (9/10 gen requests stop with constraints verified incl. streaming;
    const/unicode/int/number/props/exclusive/SSE); 2 fails from one prompt
    emitting 130 spaces until `max_tokens` (not a violation; leading whitespace
    allowed, can eat budget); 16/16 malformed/unsupported 400s. Report
    `json_schema_r132.md`.
  - **Streaming logprobs (`server.rs`+`session.rs`):** `Session::
    generate_with_logprobs` (2-arg `generate` unchanged for CLI);
    `Event::Token` carries `Option<TokenLogprob>`; shared `chat_logprobs_with`/
    `completion_logprobs_with` builders; `StreamText` buffers entries across
    held-back/merged/stop-trimmed deltas → one entry per generated token;
    trailing empty-delta chunk for pending entries; role/finish `logprobs:null`
    when requested; non-logprobs shapes unchanged. 400: tools+stream+logprobs,
    constrained json+logprobs (stream+non-stream), n>1+stream, spec+logprobs
    existing error. 3 new tests; live Qwen3-0.6B **22 requests all pass**
    (chat 8 incl. top 0/20/25-clamp/stop/emoji/numeric; completions 6 incl.
    stop/emoji merge (12 entries/11 chunks, 2 map collisions) + top clamp;
    non-stream vs stream entries/content exact, count == completion_tokens,
    max|Δlogprob|=0; plain streams unchanged; 400 matrix). Report
    `streamlogprobs_r132.md`.
  - **Token-history positive demo:** Qwen4 turn1 `logit_bias {"284":25}`
    (token `"is"`) temp 0.6 seed 1 ×24 → content `"is"×24`, `ids=24
    reencode=12 equal=false`; turn2 cached **ON 59 vs OFF 36 (+23)**, prompt
    81 vs 69, new 22 vs 33, identical content (`The capital of Italy is
    Rome.`), `sanitize overrides=1`. Canonical generations still delta 0;
    Qwen3 non-think still no gain (scaffold; cached 21 both, overrides=1).
    Report `token_history_r132.md` (no code change beyond r131).
  - **Tests/build:** engine **62 passed + 25 ignored**, gguf 10, model 3,
    **serve 74**, tokenizer 11 → **160 passed / 25 ignored / 0 failed**;
    release build green. Logs `r132_logprobs_workspace_tests2.log`,
    `r132_tests_final.log`, `r132_final_build.txt`.

  - **133 — Qwen4 QSA fast path, femto upload overlap + default GPU, Muse packed draft, serving n>1 stream/tool_choice/echo, JSON Schema pattern/format/etc, Qwen3 128-gen, Qwen35 MTP rollback fix:**
  - **Qwen4 QSA fast path (landed after sequential clean A/B):** batch QSA
    projections write device-local per-row `qsa_in` rows (5 O slots), per-row
    prep/attention-output descriptor sets → attention writes `batch_x` rows,
    batched `wo`, per-row BF16 `idx_q/idx_k/wk/wv`, batched `wq`→`batch_o`→
    `qsa_in` copy burst, per-row combine reads `batch_o`; old loop fallback;
    log `QSA fast path`. 2058 ctx8192: base 45,176.8/45,039.9 → new
    **41,632.5/41,535.0 ms (−7.8 %)**; 4096 default-on **86,900.8 ms** vs
    r132 96,945.8 (**−10.3 %**), `is Paris`; 32 ids `[11751,13]` same;
    snapshot/default serve PASS (long1 cached 16/46, long2 62/62 0 ms,
    follow-up 67/21 token path, `Paris, Berlin, Rome,`/`Madrid, Rome,
    Berlin,`). Closed: cache slots >90 hard u32 4 GiB cap; grouped/async MoE
    (~660k dispatches; needs multi-row router/union copy/grouped GEMM);
    multi-row mHC-down; Qwen4 MTP/DFlash2 (blk.40 464 MiB 41st layer + batched
    verify + no local oracle; llama.cpp MTP wrong on this conversion) —
    research backlog. Report `qwen4_batch_r133.md`, verification
    `round133_verify.md`.
  - **femto GPU upload overlap + default + replay fix:** GPU default for
    run/chat/serve (`FemtoCpu::open_default_gpu`); `--femto-cpu` /
    `INF_FEMTO_GPU=0` = CPU ref; `--femto-gpu` forces. Upload: 2 persistent
    mapped HOST_CACHED staging buffers, 4 MiB chunks (split >3 MiB), async
    transfer chunk k ∥ host copy k+1, parallel memcpy (default 4 threads;
    `INF_FEMTO_GPU_UPLOAD_{THREADS,CHUNK_KB,SPLIT_MIN_KB}`, `_PIPE`, `_TRACE`).
    Clean A/B Hello16 ctx64: **144.8/144.5 → 120.9/121.0 ms/tok (−16.3 %)**,
    exact ids; prompt1 148.0 ms/tok exact 8/8; ctx4096 Hello4 141.2 exact.
    Serve replay: inkling2 without snapshots forces full replay
    (`cached_tokens=0`); before fix cached-33 stale looped state changed
    greedy output (`The user asks "And France` → `The user asks: "What`);
    now cached 0 and repeats byte-identical. 7/7 ignored GPU tests pass
    serialized (`--test-threads=1`; parallel opens OOM 3 GiB pools); alloc
    fallback live 1849→924. Trace warm: emb 0.24, layers 137.5 (sub1 54.5,
    upload 72.7), out+head 5.24, read 0.99 ms/fwd; cold 758 ms/fwd (upload
    678 disk-bound). Pool 4096 not default (<1 GiB at ctx4096). Report
    `femto_gpu_r133.md`.
  - **Muse packed Q4_K DFlash draft:** `muse_dflash.rs`/`muse_cpu.rs`: Q4_K
    weights stay packed (1.44 GiB), RG8 tiled dequant + AVX2 dot; BF16
    selector tables raw; RAM **2.5 GiB vs 11 GiB**; draft **778.6→604.7 ms
    (−22 %)**, ffn −31 %, 16-gen **2168→1990 ms (−8.2 %)**; root sequential
    base 2177.4 → new 1789.2/1765.8 ms, ids identical/14/14. GEMM variants
    aligned/n32/m8 bit-exact but slower e2e (n32 ffn +10–18 %) → reverted;
    r132 LDS variant noise-level → r131 kernel kept. Verify stays opt-in:
    short-DFlash near-tie (CPU `11698` margin 0.0018 vs GPU `26049` 0.0765;
    GPU == base greedy). Draft-on-GPU blocked (1.75 GB > free ~1.2 GB);
    chunk attention ~30 ms; CPU 21 layers ~560 ms. Report
    `muse_gpu_r133.md`.
  - **Serving (`server.rs` + `session.rs`):** (a) **n>1 streaming** chat +
    completions (sequential choices, per-choice indexed chunks/finish, final
    `choices:[]` usage + `[DONE]`, seed+i, n=1 unchanged; live chat n=2
    greedy/sampled, n=3+logprobs, tools auto n=2 distinct ids, completions
    n=2/n=3/logprobs; per-choice == non-stream). (b) **`tool_choice`
    enforcement** required/named: 3 attempts (directive appended to last
    user, validate Qwen3 JSON/Qwen4 XML; stream buffers per attempt then
    emits incremental), failure 500 non-stream / SSE error + `[DONE]`;
    auto/none unchanged; live Qwen3 + Qwen4 pass. (c) **`echo`** completions
    text (non-stream + first stream chunk per choice, n>1/stop);
    `echo+logprobs`/top_logprobs 400 (prompt logits unavailable; not faked);
    live pass. (d) **Qwen4 tool-call token history** (prose+XML keyed by
    canonical content+calls; tool sanitize overrides 1/2/1; answers/calls
    identical ON/OFF; cached ON==OFF 245/308 canonical; think turns excluded
    unsafe). Live scripts all assertions passed
    (`r133_serve_live_run4.log`, `r133_serve_qwen4_live_run2.log`). Report
    `serve_r133.md`.
  - **JSON Schema (`json_grammar.rs`):** `pattern` (code-point NFA over
    decoded content; regex subset; lookaround/backrefs/flags/`\p` rejected),
    `format` (date-time/date/time/email/uuid/ipv4/ipv6/hostname), `multipleOf`
    exact decimal, `uniqueItems` scalar arrays, `anyOf`/`oneOf`/`allOf`/`not`
    scalar-literal subsets, **leading-whitespace cap 32 bytes** in
    json_object+json_schema; still 400 for object/array unions/non-literal
    not/etc. `json_grammar` tests **46** (32+14), serve **98**; live Qwen3
    **53/53 checks pass** (r132 live 77/79). Report `json_schema_r133.md`.
  - **Qwen3 cache 128-gen closeout (33 runs, no code change):** IQ3 128-gen
    5632 32.2 ms/18.90 misses/5245 MB → 6144 31.3 ms/15.46 (−18.2 %)/4332 MB
    (−17.4 %), 128/128 ids identical; Q4 128-gen 43.3→41.1 ms, misses
    −12.8 %, upload −11.3 %, 128/128 identical; Q4 64-gen at 41 slots flips
    at 61–63 (5/5 deterministic); IQ3 p2 67/68-slot flips at 124/36; use
    `--expert-cache-mib 5632` for exact old long-greedy output. Auto-fit
    stays opt-in. Report `qwen3_cache_r133.md`.
  - **Qwen35-MoE MTP:** batched verify implemented/parity-exact (3 prompts)
    and 15–27 % faster per block but catch-up + high k → net flat/worse vs
    sequential → **reverted** (patch saved); **rollback-position fix landed**
    in `set_pos` (`self.pos = vs.base` before replay; latent bug); greedy
    MTP k4 ids == off ids on P1/P2/P3 (32/32 each). Report
    `qwen35_mtp_r133.md`.
  - Tests: engine **62 passed + 25 ignored**, gguf 10, model 3, **serve 98**,
    tokenizer 11 → **184 passed / 25 ignored / 0 failed**; release build
    green. Logs `r133_final_tests4.log`, `r133_final_build3.log`.

  - **134 — Tier 1 completion: Muse verify default-on, prompt logprobs, Qwen3 think history, schema unions/Unicode, Qwen35 MTP negative, femto pool:**
  - **Muse GPU verify default-on (`muse_cpu.rs`, `muse_gpu.rs`):** unset env
    → GPU verify ON; `0/off/false/no/empty` → CPU baseline (allocation-free).
    Auto gate: GPU verify only for chunks `start >= 32`; explicit `=1` forces
    all chunks (`INF_MUSE_GPU_VERIFY_MIN_CTX` overrides). Near-tie fallback
    margin **0.5** (`INF_MUSE_GPU_VERIFY_MARGIN`, 0 disables) with a
    rollback-journal replay on the CPU-baseline path (plain same-chunk replay
    measured insufficient). **19/19 sweep exact** incl. r131 short-DFlash
    case; p2 DFlash n16 off 1960.4/1413 ms → default **1748.5/1206 ms
    (−10.8 % gen, −14.7 % verify)**, ids identical; short prompts stay CPU
    baseline; forced `=1` exact (14 fallbacks/35 chunks, 40 %, all short
    prompts; slower short cases); opt-out ids equal CPU. Ignored parity test
    on main build passed (38.4 s; verify2 CPU==GPU maxdiff 0.0, top1 11698
    margin 0.001802). Report `muse_verify_r134.md`.
  - **Serving (`session.rs`, `server.rs`, `history.rs`):** (a) completions
    `echo:true`+`logprobs`/`top_logprobs` now 200: prompt-position logprobs
    (first prompt token null; prompt j≥1 exact log-softmax from token-by-token
    replay; forced `reuse=0`; streaming echo chunk carries prompt entries;
    n>1 per-choice echo chunks; echo+logprobs:0 off; echo:false unchanged).
    Generated logprobs self-consistent with replay; greedy tokens/top-1 equal
    normal prefill; first Δ 0.003858 / max Δ 0.036059 Qwen3, Qwen4 short 0 /
    long 0.001982; replay deterministic; cost 44-tok 28→278 ms. (b) **Qwen3/
    Qwen3-MoE think-turn raw full-turn history** (full raw ids incl. hidden
    reasoning; runtime-gated by `think_template_compatible`; ON turn2 cached
    **168** vs OFF 22; edited content → canonical fallback; `think=false`
    follow-up fallback; Qwen4 effort-high/Qwen3.5 excluded with template
    evidence). (c) donor sharing measured: 9 restores median **14.8 ms /
    63.9 MiB** (~4.5 GB/s), saves ~53 ms, restore 4.4 % full-reuse wall /
    0.6–1.3 % cold/turn-2 → **not worth it, no code**. Live: `r134_serve_live.py`
    A1–A9 + think ON/OFF/ON-edit/OFF PASS; updated `r133_serve_live.py`
    matrix PASS (echo+logprobs 200, echo+top_logprobs 200, n>1+stream+logprobs
    200); `r134_serve_donor.py` PASS. Report `serve_r134.md`.
  - **JSON Schema (`json_grammar.rs`, `regex-syntax 0.8` cached):** object/
    array `anyOf`/`oneOf`/`allOf` (union machine; oneOf only when branches
    provably disjoint; object/array merge; union distribution under allOf);
    regex `\p{...}`/`\P{...}` (categories/scripts/binary props Unicode 16),
    `\b`/`\B`; fixed latent `utf8_pending_range` bug; soundness fixes (`not`
    on object/array and sibling allOf+anyOf/oneOf now clear 400). Lookaround/
    backrefs stay 400 with documented blockers. json_grammar **58** tests
    (46+12), serve **116**; live `r133_schema_live.py` **54/54** + new
    `r134_schema_live2.py` **16/16** (object anyOf/oneOf/allOf, array anyOf/
    allOf, `^\p{L}+$`, `^\bcat\b$`, 400 matrix). Report `json_schema_r134.md`.
  - **Qwen35-MoE batched MTP retry — negative, not landed:** opt-in
    `INF_Q35MOE_MTP_BATCH=1` patch (k adaptation, per-prompt reset, cheap
    catch-up keep−1, resident MTP experts 330 MiB). ABBA 3 prompts 32-gen
    @3072 cache: batch vs seq **+3.7 % P1, +22.7 % P2, −7.1 % P3; aggregate
    +7.6 % slower**; batched verify only wins at block m≥6; batched rollback
    replay flat 99–128 ms vs 35–40 ms/token; P2 has 8 rollbacks keep 1–4;
    at default 86 slots resident+backups don't fit → silently degraded. k
    adaptation worked (P2 drafted 32 vs 76, acceptance 68.8 % vs 28.9 %; P3
    30 vs 45, 90.0 % vs 62.2 %); MTP still slower than `--spec off` on all 3.
    Parity exact (14 runs + r133 off ids; rollback keep 1–5 + full accepts);
    ignored test passed 97.7 s. Patch saved
    `r134_q35mtp/r134_qwen35_mtp_batch.patch`; report `qwen35_mtp_r134.md`.
  - **femto 64-gen/pool validation (no code):** 64-gen ctx128 @3072 gen
    5771–5905 ms, 217 evictions, 3.43 GB upload, ids identical 3×; @3584
    (2157 slots) 0 evictions, 5960 ms, same ids (no speed gain); 3840/4096
    alloc-fail (`vkAllocateMemory 800232 type=3`); ctx4096+3072 failed at
    load in this window; keep 3072, 4096 unsafe. Report `femto_gpu_r134.md`.
  - **Tests/build (merged main):** engine **63 passed + 25 ignored**, gguf 10,
    model 3, **serve 116**, tokenizer 11 → **203 passed / 25 ignored / 0
    failed**; release build green. Logs `r134_main_tests1.log`,
    `r134_main_build1.log`. Worktrees removed; no lock/processes.

  - **136 — Qwen35 dense int8 GEMV/GEMM + fused add-norm; femto 18 t/s:** (a) **Qwen35 dense**
    decode **24.5→18.2–18.5 ms/step (54.0–55.2 t/s, −25 %)**: int8-dot GEMV for
    Q5_K/Q6_K/Q4_K/Q8_0 (`gemv_i8_*`; 16 rows/128-thread WG; x quantized **per-16**
    to int8 in LDS with exact f32 sums; packed weights on the fly;
    `dotPacked4x8AccSatEXT`; `INF_Q35_INT8` default ON, `=0` f32 fallback,
    `INF_Q35_INT8_MASK` ablation), **fused residual-add + RMSNorm**
    (`q35_rmsnorm_add.comp`; removes 2 add kernels+2 barriers/layer;
    `INF_Q35_ADDNORM=0` restores; bitwise identical), `q35_delta` pass-1 store
    removal (8→6 MB/layer, bitwise identical), FP32 `gemv_q5k_r4`/`gemv_q6k_r2`
    fallback; `INF_Q35_PROF`/`INF_Q35_ABLATE`/`INF_Q35_GEMV_R4` env-gated. Bugs
    fixed en route: Q5_K/Q4_K high-group min nibble masked away (`c0>>4` after
    `&0x0F`), LDS sum-array offset `slices*10` overflow at in_dim 9216, Q8_0
    block-count 256 vs 32, per-32→per-16 x quant. **Int8-dot prefill**
    (`gemm_i8_{q5k,q6k,q4k,q8_0}`, q8 per-32 X + exact sums, 16 tok ×128 rows/WG,
    `BATCH_MAX` 16→64; `INF_Q35_GEMM_FAST=0` old): pp5 115→43.3 ms, pp16
    130→50.5 ms (**1.62× faster than llama 82**), pp64 595→276 ms, pp512
    4832→1763 ms (290 t/s). **Same-window llama b13413 Vulkan:** tg8
    54.2–54.7 / tg16 55.7–56.1 / tg64 56.9 / tg128 57.1 t/s (17.5–18.4 ms),
    pp 27.5/81.8/109.8/600 ms → **tg8 beats/ties; tg16/64/128 0.25–1.0 ms behind;
    pp16 beats; pp5/pp64/pp512 still 1.6×/2.5×/2.9× behind**. **Exactness
    (default):** P1 8-gen `[11751,13,198,32,13,2912,198,33]` and P2 16-gen exact;
    P1 16/64/128 flip at near-tie token 11 due int8 prefill (base `…198,15666…`
    vs `…271,248068…`; `INF_Q35_GEMM_FAST=0` → P1 64/128 exact at 18.3 ms/step);
    P2 64 flips at token 37 (int8 GEMV); `INF_Q35_INT8=0` exact at 23.4 ms/step;
    q35g drift rms 0.06 / top-1 ≤0.09. Rejected: Q6 r4 (+2.4 ms), Q5 hoist
    (+4.5 ms), conv retune (no-op). No MTP tensors in GGUF. Reports
    `r136_qwen35_report.md`, `r136_qwen35_gemm_report.md`,
    `r136_qwen35_int8_report.md`; patches `r136_q35/`, `r136_q35g/`, `r136_q35i/`.
    (b) **femto GPU ≥15 t/s:** fused 8-expert MoE (`femto_ptq_gemv8/situ8/sum8`;
    5 dispatches vs 40+40 barriers, bit-identical trit/order), two-buffer expert
    pool (`EXPERT_POOL_SPLIT=2048`, each <4 GiB; >4 GiB root cause
    `maxStorageBufferRange=2^32−1`), **full preload 3072 slices** (5103 MiB;
    ctx≤128, ~1.2 s at open), pread upload, host-visible logits + persistent
    readback (fixes 800232 `type=3` alloc; read 1.0→0.1 ms); clean A/B:
    Hello16 1647.5→**824.8 ms** (19.4 total / 18.1 CLI t/s; 55–56 ms/step),
    prompt1 8-gen 755.1→**387.1 ms** (20.7 total), 64-gen 5630.2→**3508.6 ms**
    (17.9 CLI / 18.2 total; 55.7 ms/step); prompt 175→55 / 769→275 ms; all ids
    exact; ctx4096 auto (free 5013) fallback 1583/4869 ms (10.1/13.1 t/s), loop
    preload 1202/4136 (13.3/15.5); walls: Hello16 3.12→3.32 s, 64-gen 7.84→6.13 s.
    Report `r136_femto_report.md`; patch `r136_femto/`. (c) **Tests:** main
    `target/release` build green; workspace **203 passed / 26 ignored / 0
    failed**; 7/7 ignored femto GPU tests serialized (45.49 s); engine 63/25i;
    final quiet numbers/logs `r136_final_v2.log`, `r136_final_*`,
    `r136_q35/`, `r136_femto/`, `r136_q35g/`, `r136_q35i/`. Round 135 was
    measurement-only (`r135_qwen35_dense_llama.md`).

Full round index: [HISTORY/ROUNDS.md](HISTORY/ROUNDS.md). Handoffs for these
rounds: `tools/ref/round108_handoff.md` … `round134_handoff.md`; details for
114–134: `tools/ref/round114_handoff.md` … `round134_handoff.md`; research:
[PRIOR_ART.md](PRIOR_ART.md) §6 + `tools/ref/engine_list_scan.md` + round-117
verified deep reads `tools/ref/scan_{qwen4_prefill_spec,magnitude_llama,femto_prior}.md`.

## Residual / not done (explicit decisions — no rolling promise list)

Round 134 completed the Tier-1 list (Muse verify default-on, prompt logprobs,
Qwen3 think history, object/array schema unions + Unicode properties, Qwen35
batched-MTP retry, donor measurement, femto 64-gen/pool validation). What
remains is deliberately parked, not pending:

1. **Qwen4 MTP / DFlash2 — research backlog (not scheduled):** 41st layer
   `blk.40` (464 MiB Q4_K QSA+MoE+nextn), batched verify/rollback, no local
   oracle (llama.cpp MTP produced wrong tokens on this conversion). Est. weeks.
2. **Qwen4 grouped/async MoE, multi-row mHC-down, cache slots >90:** concrete
   blockers measured (≈660k per-row MoE dispatches at 2058; mHC-down 9-WG/low
   occupancy + per-row copies; hard u32 4 GiB−1 MiB cache offset cap at 90
   slots). Needs new multi-row kernels/u64 offsets.
3. **Muse:** draft-on-GPU does not fit VRAM (1.75 GB > free ~1.2 GB); IQ3_XXS
   GEMM variants (LDS/aligned/n32/m8) all parity-clean but slower/noise →
   r131 kernel kept; chunk attention ~30 ms. Verify default-on is landed, with
   empirical margin 0.5 and auto gate start≥32 (context 20–54 untested; dirty
   snapshot cross-reuse caveat in `muse_verify_r134.md`).
4. **Qwen35-MoE batched MTP:** retry with k adaptation/resident/catch-up still
   net slower (+7.6 % aggregate; P2 +22.7 %); patch saved. Only worth
   revisiting if rollback replay becomes cheaper than flat 99–128 ms or
   acceptance at k≥6 rises. Default sequential MTP; MTP still slower than
   `--spec off` on tested prompts.
5. **Regex lookaround/backrefs** stay 400 (backrefs non-regular; lookahead
   product construction; lookbehind reverse automaton). **Qwen4 effort-high /
   Qwen3.5 think history** excluded by template evidence. **Prompt logprobs**
   use token-by-token replay (~10× prompt cost; generated-logprob drift ≤0.036
   Qwen3 / ≤0.002 Qwen4, greedy/top-1 equal). **Donor snapshot sharing** closed
   by measurement (restore 14.8 ms/4.4 % wall).
6. **Qwen3 6144 default** validated on 128-gen; near-tie layout caveat
   documented (`--expert-cache-mib 5632` for exact old long-greedy output);
   prefetch wiring remains do-not-wire per r129 held-out calibration.
