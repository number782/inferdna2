# Qwen3 family — `qwen3` (dense), `qwen3moe` (MoE), `ernie4_5-moe`

Current-state reference for the generic dense/MoE backends. Round history and raw measurements: [M6_ROUNDS.md §2.1–2.28](../HISTORY/M6_ROUNDS.md), [M6_VALIDATION.txt](../HISTORY/M6_VALIDATION.txt), handoffs [round24](../../tools/ref/round24_handoff.md)–[round27](../../tools/ref/round27_handoff.md). Status matrix: [STATUS.md](../STATUS.md); flags/serving: [OPERATIONS.md](../OPERATIONS.md).

## At a glance

| Arch | Model / params | Local GGUF(s) | Backend | Context | Quant / KV | Status |
|---|---|---|---|---|---|---|
| `qwen3` | **Qwen3-0.6B** dense: 28 layers, hidden 1024, 16 q / 8 kv ×128, FFN 3072, vocab 151936, tied head | `models\Qwen3-0.6B-Q4_K_M.gguf` (0.37 GiB), `models\Qwen3-0.6B-IQ3_XXS.gguf` (266 MiB, 3.665 BPW) | Vulkan dense (`Engine`) | default `--ctx 4096`; metadata native 40960 | Q4_K/Q6_K/F32; IQ3_XXS/IQ2_S/IQ3_S/Q5_K/Q8_0; KV `q8` default / `f16` / `q4` | Mature (bring-up/validation model); greedy ids exact vs numpy/llama |
| `qwen3moe` | **Qwen3-30B-A3B**: 48 layers, hidden 2048, 32 q / 4 kv ×128, 128 experts top-8, `moe_ffn` 768, untied head; ~30.5 B total / ~3.3 B active | `models\Qwen3-30B-A3B-IQ3_XXS.gguf` (11.38 GiB; auto profile) and `models\Qwen3-30B-A3B-Q4_K_M.gguf` (17.28 GiB) | Vulkan MoE streaming + per-layer LRU expert cache + imported host arena | default `--ctx 16384`; native metadata 40960 (Q4_K_M) / 32768 (local IQ3_XXS) | Q4_K/Q6_K; IQ3_XXS/IQ3_S/IQ2_S/Q5_K/Q8_0 mix; KV `q8` / `f16` / `q4` | Mature, primary workload; greedy ids exact vs llama on validation prompts |
| `ernie4_5-moe` | **ERNIE-4.5-21B-A3B-Thinking**: 28 layers, hidden 2560, 20 q / 4 kv ×128, 64 experts top-6, shared expert 3072, layer 0 dense | `S:\qwen4\ERNIE-4.5-21B-A3B-Thinking-UD-IQ3_XXS.gguf` (8.89 GB; **not currently on disk**) | Vulkan MoE streaming (same `MoeEngine`) | default `--ctx 16384` | IQ2_S/IQ3_S/IQ3_XXS/IQ4_XS/IQ4_NL + Q4_K/Q5_K/Q6_K/Q8_0; KV `q8`/`f16`/`q4` (parity tested `f16`) | Supported/tested round 23; greedy parity on deterministic prompts |

## Architecture

**Qwen3 dense (`qwen3`).** Standard pre-norm decoder-only transformer: RMSNorm (ε 1e-6), q/k RMSNorm, NeoX RoPE (θ 1e6), grouped-query attention, SwiGLU FFN, tied embeddings on 0.6B (`token_embd` is also lm_head). 0.6B file is Q4_K/Q6_K weights + F32 norms. Engine: token-by-token decode with split-K attention and chunked batched prefill (`--chunk`, default 128); q8/f16/q4 paged KV; YaRN; prompt-prefix KV cache rollback. The dense `qwen3` path is generic (`Engine::new`); validated on 0.6B only.

**Qwen3-30B-A3B (`qwen3moe`).** 48 layers, hidden 2048, 32 q / 4 kv ×128, q/k norm, NeoX RoPE θ 1e6, 128 experts top-8 (F32 router, `moe_ffn` 768), untied output head. Attention/router/embedding/lm_head are resident in VRAM; expert weights live in a **host-imported arena** (`VK_EXT_external_memory_host`) and are streamed by direct DMA into a per-layer LRU VRAM slot cache, so decode is dominated by expert-miss PCIe traffic (~6.9 GB/s measured). Grouped/chunked prefill (`--moe-chunk`, default 512; prompts < 24 tokens and `--moe-chunk 0` use token-by-token), DMA/compute overlap, decode overlap, value-based resident set, device-coherent router polling, 16-token grouped FFN tiles, GQA-shared q8 prefill attention and 16×64 Q4_K/IQ GEMM tiles are default. Prompt A/B and p2/p4/p8/p16 greedy ids match llama; calibrated profile auto-loads (`<model>.profile.json`) and preloads/protects hot experts. IQ3_XXS recipe: IQ3_XXS×120 (gate/up 96 + down 24), IQ3_S×25 (embed + down 24), IQ2_S×48 attn_q, Q8_0×48 attn_k, Q4_K×48 attn_v, Q5_K×49 (attn_output + output), F32×241.

**ERNIE-4.5-MoE (`ernie4_5-moe`).** 28 layers, hidden 2560, 20 q / 4 kv ×128, **no q/k norm**, **NORM-style RoPE** (interleaved pairs, θ 500000, RMS ε 1e-5); layer 0 is a dense IQ4_XS FFN; layers 1–27 are MoE: 64 experts top-6, F32 router + per-layer `exp_probs_b` selection bias (selection = softmax probs + bias; weights = unbiased probs of the selected experts, normalized; no weight scale), always-on **shared expert** `n_ff = 3072` added to the MoE output, tied Q6_K output. Per-layer quant mix: q/k IQ2_S, v Q4_K, o IQ3_S; experts IQ3_S/IQ3_XXS, down IQ4_XS/IQ3_XXS/IQ3_S; shared expert Q5_K/IQ4_NL/Q4_K/Q8_0/Q6_K; embed/out Q6_K. Required new formats: IQ4_XS (136 B/256) and IQ4_NL (18 B/32); SentencePiece tokenizer (`tokenizer.ggml.model=llama`, scores, byte/user-defined tokens) and `startswith`/`endswith` chat-template guards. The model file is not currently on disk; `--cpu-share` auto-disables for it (non-Q4_K/Q6_K experts; scalar IQ CPU ~12 ms/expert vs 0.76 ms upload).

**Generic engine scope.** `MoeEngine` is shared by `qwen3moe` and `ernie4_5-moe`; `qwen35`/`qwen35moe`, `qwen4exp`, `muse-glimmer` and `inkling2_loop` have dedicated engines and their own pages. Unknown arches (`deepseek2`, `llama`, `gemma4`, `laguna`, `lfm3`, `minicpm5_moe`, etc.) are rejected at load; see [STATUS.md](../STATUS.md).

## Running

```powershell
$exe = '.\target\release\inferdna2.exe'
& $exe run models\Qwen3-0.6B-Q4_K_M.gguf --prompt "What is 2+2?" --max-new 32
& $exe run models\Qwen3-30B-A3B-IQ3_XXS.gguf --prompt "The capital of France is" --raw --max-new 16 --token-ids
& $exe run models\Qwen3-30B-A3B-Q4_K_M.gguf --prompt "Once upon a time, in a small village by the sea," --raw --max-new 32 --kv q4
& $exe run models\Qwen3-30B-A3B-Q4_K_M.gguf --prompt "The capital of France is" --raw --max-new 8 --ctx 131072 --kv q4 --token-ids
& $exe chat models\Qwen3-30B-A3B-Q4_K_M.gguf --think --max-new 256
& $exe bench models\Qwen3-30B-A3B-IQ3_XXS.gguf --runs 1 --max-new 8 --json
& $exe calibrate models\Qwen3-30B-A3B-Q4_K_M.gguf --max-new 8     # writes <model>.profile.json
& $exe serve models\Qwen3-30B-A3B-Q4_K_M.gguf --port 8080
# opt-in CPU-share of missed Q4_K/Q6_K experts; opt-in speculation
& $exe run models\Qwen3-30B-A3B-Q4_K_M.gguf --prompt "The capital of France is" --raw --max-new 64 --kv q8 --expert-cache-mib 3500 --cpu-share 4
& $exe run models\Qwen3-30B-A3B-IQ3_XXS.gguf --prompt "The capital of France is" --raw --max-new 32 --kv f16 --ctx 4096 --spec draft --draft models\Qwen3-0.6B-IQ3_XXS.gguf --spec-k 4 --token-ids
& $exe run models\Qwen3-30B-A3B-Q4_K_M.gguf --prompt "1, 2, 3, 4, 5, 6," --raw --max-new 12 --spec prompt --spec-k 4
```

**Defaults and flags (shared model flags; full list in [OPERATIONS.md](../OPERATIONS.md)).**

- `--kv q8|f16|q4`: `q8` default; `f16` for strict parity on noisy 3-bit models; `q4` is lossy (for 128K / memory-constrained runs; see below).
- `--ctx`: 16384 MoE / 4096 dense. `--chunk` 128 (dense), `--moe-chunk` 512 (MoE grouped prefill; 0 = token-by-token; prompts < 24 tokens use token path).
- YaRN: off unless `--ctx` exceeds the GGUF's `context_length` or `--yarn-factor` is given; auto uses factor 4.0, orig 32768, βfast 32, βslow 1, mscale 1.0. Overrides: `--yarn-factor/orig-max/beta-fast/beta-slow/mscale/low/high/attn-factor`, `--no-yarn`. Because the local IQ3_XXS file declares native 32768 while Q4_K_M declares 40960, auto-YaRN triggers at different `--ctx` values for the two files.
- `--expert-cache-mib 6144` (default since round 132; auto-capped to fit VRAM; minimum ~1130 MiB); `--profile <path>` (default `<model>.profile.json`; `""` disables); `--cpu-share <n>` (default off; only Q4_K/Q6_K layers, e.g. Q4_K_M; 0 = off).
- `--spec off|prompt|draft|auto` (default off; `mtp` is qwen35-only): `prompt` = n-gram lookup (`--spec-ngram`, default 3); `draft` = dense draft model sharing target tokenizer/vocab, e.g. `Qwen3-0.6B` for 30B; `auto` = draft when `--draft` is given else prompt. `--spec-k` 1..=8, default 4, adaptive (grows to 8 on full acceptance, shrinks to `max(1, accepted)` on rejection). Greedy argmax-exact; non-greedy prompt falls back to baseline, draft uses rejection sampling. Measured **slower than baseline** on this engine (small-m verifier), so opt-in/diagnostic only.
- `--think`: Qwen3 thinking mode in the chat template (`enable_thinking`); default off for `run`/`chat`/`serve`; `/think` toggles in chat; serve `--think` sets the default and request `enable_thinking` / `chat_template_kwargs.enable_thinking` overrides (CLI help's "default thinking on" wording is stale).
- Sampling: `run`/`bench`/`calibrate` greedy by default; `chat`/`serve` default temp 0.7 / top-p 0.8 / top-k 20. `--temp`, `--top-k`, `--top-p`, `--min-p`, `--repeat/presence/frequency-penalty`, `--seed`, `--stop`, `--stop-id`, `--dump-logits`, `--token-ids`, `--raw`, `--ids-file`/`--prompt-ids`.
- Muse-only flags (`--ngl`, `--mmproj`, `--image`) do not apply here.

**Serving.** `inferdna2 serve <model> [--host 127.0.0.1] [--port 8080] [--model-id id] [--max-tokens 256] [--ctx N] [--think] [--quiet]` plus the model/spec flags above. Endpoints: `GET /health`, `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/completions` (SSE when `stream:true`); `usage.prompt_tokens_details.cached_tokens`; request fields include `model`, `messages`/`prompt`, sampling fields, `stop`, `stream`, `chat_template_kwargs.enable_thinking`, non-streaming `logprobs`/`top_logprobs`, `response_format: {"type":"json_object"}` (round-123 byte-grammar constrained decoding) and `{"type":"json_schema"}` subset (round 129, schema-compiled NFA; declaration-order props/types/enums/arrays), `tools`/`tool_choice` (round 126: pass-through to the GGUF template, `<tool_call>` parsing to `message.tool_calls`/`finish_reason:"tool_calls"`, tool-result round-trips; round-127 `stream:true`+tools buffers then emits SSE `delta.tool_calls` chunks; round-129 prose outside blocks kept as `content`), and `logit_bias` (round 127: token-id additive bias -100..100 before logprobs/masking/sampling). Limits: **single-flight** (one generation at a time, FIFO queue), one model per process, `model` field echoed but not used for routing, `/v1/models` lists sibling GGUFs, no general JSON Schema beyond the documented subset/incremental tool-call deltas/streaming-logprobs/auth. Prefix reuse: chat and server keep KV across turns/requests — canonical Qwen3 chat reuses everything up to the last assistant header; an immediate repeat of a 48-token 30B prompt served 47 cached / 1 new in 139 ms vs ~1.4–2.1 s cold; dense 0.6B 17-token chat + 8 gen ≈0.10–0.12 s (repeat 0.096 s, 16/17 cached). `run`/`bench`/`calibrate` use cold KV per run. `cached_tokens` is reported in `GenResult`, CLI logs, bench JSON and server usage.

## Performance

RX 6600M 8 GiB / Ryzen 7 5700X, desktop-loaded; ±5–10 % run-to-run noise; numbers are greedy unless noted. Comparisons are same-window llama.cpp b13413. The fair prefill baseline is eager `-lm none` (weights loaded before the timer); llama's default mmap prompt time includes ~4.8–5.0 s lazy page-in.

- **Qwen3-0.6B Q4_K_M:** decode **~210–240 tok/s**; prefill ~1.0–1.2k tok/s (55/109-token prompts, round 3–6); short prompt ~18–20 ms. IQ3_XXS: prefill 21.8 ms (229 t/s) / 32-gen 175.1 t/s (5.7 ms/step) vs llama 121.8 ms (41.1 t/s) / 150.0 t/s (6.67 ms) = **5.6× / 1.17×** (round 22); round 23 window: prompt 19.7 ms (253.3 t/s), 32-gen 170.6 t/s.
- **Qwen3-30B-A3B IQ3_XXS with calibrated profile (latest):** 8-gen **29.9 tok/s (33.4 ms/step)**; 64-gen **26–28 tok/s** (round 23: 26.7 t/s p2 / 28.0 t/s p8, 37.5 / 35.7 ms). Prefill round 23: p2 **785 ms (70.1 t/s)**, p8 **1367 ms (158.7 t/s)**, p16 **2106 ms (205.6 t/s)** (hit 73.7 / 58.4 / 50.3 %); same-window llama 30B IQ p2 64-gen 4532 ms prompt + 8307 ms gen (7.58 t/s) → **5.65× prefill / 3.52× decode**. Without the calibrated profile, round 22 gave 8-gen 32.6–36.0 t/s / 64-gen 30.3–32.2 t/s in a ~1.3× slower GPU window (prefill 44.1–126.5 t/s).
- **Qwen3-30B-A3B Q4_K_M (round 20–21 window, pre-profile):** 8-gen 23.8–28.6 t/s (35.9–42.0 ms/step) on p2–p16; 64-gen 22.3 t/s p2 / 23.4 t/s p8; prefill p2 831–850 ms, p8 1364–1375 ms, p16 1832–1841 ms. Vs eager llama same window (31.90 / 54.73 / 97.80 / 171.16 t/s): **1.38–2.40× / 2.00–2.01× / 1.63× / 1.38×** prefill; decode **2.5–3.1×** (8-gen) and ~1.4–1.5× at equal `-n 64`. `--cpu-share 4` (round 25, p2 ctx 4096 q8 cache 3500, 64-gen): 91.6 → **62.7 ms/tok (1.46×)**, uploaded bytes −22.5 %, greedy ids identical; all-miss CPU is slower.
- **ERNIE-4.5 (`--ctx 4096 --expert-cache-mib 6144` + profile, hit 79.8 %):** 38-token chat prompt + 128-gen: **895 ms prefill (42.4 t/s)** + **6844 ms gen (18.7 t/s, 53.5 ms/step)** vs llama 5272 ms (7.21 t/s) + 8209 ms (7.67 t/s, 130.3 ms) = **5.9× / 2.44×**; at default 16K ctx 5.2× / 2.07×. (Round 23; file not currently local.)

## Correctness / parity

- **Qwen3-0.6B:** 32/32 greedy ids exact vs llama.cpp b13413 on validation prompts and vs an independent numpy reference; tokenizer 17/17 vs HF (`scripts/tok_parity.py`); prompt-lookup mode preserves ids (greedy).
- **Qwen3-30B-A3B:** prompt A (`The capital of France is` → ` Paris. Which of the following is the capital of Germany? A. Berlin B`) and prompt B (32-gen story) exact vs llama; p2/p4/p8/p16 grouped vs token paths identical ids (`[576,3974,13876,38835,34208,916,279,15678]`); 64-gen prefixes exact; IQ3_XXS (round 22) and Q4_K_M ids match llama, including prompt `[12095,13,15920,315,279,2701,374,279]`.
- **KV-format caveat:** strict parity is checked with `--kv f16` (llama's default). Default `q8` legitimately flips tokens on noisy 3-bit models in both engines — e.g. Q4_K_M prompt B 32-gen q8 vs f16 diverges at token 5, and llama's own q8 vs f16 diverges too. Use `--kv f16` when exact text parity matters; `q4` is lossy (prompt B diverges after the first token vs q8/llama; use `q4` for 128K/memory-constrained runs only).
- **ERNIE:** tokenizer ids exact vs `llama-tokenize` for `The capital of France is` (`[1,526,9689,315,10298,357]`) and the 38-token chat prompt (specials + thinking); deterministic greedy prompts exact token-for-token (`The first president…` → ` George Washington, who served from 1`; `1, 2, 3, 4, 5, 6,` → ` 7 , 8 , 9`; `def add…` → ` Output: 5\n\nThe code`); p2 16-gen matches llama after the round-27 IQ4_XS `scales_l` fix. Open-ended bilingual/OOD continuations can pick a different coherent branch vs llama (near-tie FP sensitivity; llama was partly CPU).
- **Prefix cache:** dense 0.6B canonical chat output is byte-identical to a cold run; server repeat/longest-common-prefix reuse reports `cached_tokens`; repeated identical prompt resumes from `prompt.len()-1` tokens.
- **YaRN / 128K:** with full interpolation forced, our formula reproduces llama.cpp `--yarn-ext-factor 0.0` greedy output exactly; the default extrapolation mix differs from llama b13413's non-HF RoPE/YaRN convention (llama's `get_yarn_attn_factor` / in-kernel mscale / ramp indexing differ). The 128K `q4` run is coherent and memory-correct at positions ~5–12, but a long-prompt parity run under YaRN is still open.

## Memory & scaling

- **30B expert cache:** default `--expert-cache-mib 6144` since round 132 (was 5632), auto-fitted to the VRAM budget; **IQ3_XXS 68–69 slots/layer**; **Q4_K_M auto-caps to 41 slots** (2.92 MiB slots; r132; 40 at 5632). Hot experts are preloaded once at open (profile) and protected (`max(2, slots/8)` hot-protect cap; rest is dynamic LRU). Earlier 3500–4096 ranges / round-22 auto-fit (46 slots = 2208 × 1.79 MiB) are historical; see the round-130 and round-132 bullets below for measured decode/ids.
- **Round-130 cache tuning (IQ3_XXS, 29-token prompt, greedy):** cache capacity is the lever; protect/preload/prefill-scoring policy changes are not. `--expert-cache-mib 6144` fits **69–70 slots/layer** (65 at 5632; 70 is the ceiling, 71 fails) and gives 24-gen **36.20→34.75 ms/step** (40.87→36.00 misses/tok, hit 89.4→90.6 %) and 128-gen **31.30→30.4 ms/step** (18.90→14.64 misses/tok, hit 95.1→96.2 %), identical ids on all recommended-config runs; total upload 5245→4112 MB. `INF_MOE_CACHE_FIT=1` auto-fits to the device budget (opt-in, default off; leaves only 0.02–0.07 GiB free and overshoots in load attempts; untested on Q4_K_M/ERNIE). Load wall is ~0.4–0.9 s higher, so short one-shot runs can be wall-slower; sustained decode/serve wins. `INF_MOE_PROTECT` default `slots/8` optimal; `INF_MOE_PRELOAD=0`/partial preload cut decode misses slightly but cost prefill/upload; CPU-share unsupported for IQ3 experts. Near-tie greedy drift can occur with different slot layouts (5/43 128-gen runs in non-recommended configs; recommended configs matched). Report `tools/ref/scan_work/tune13/REPORT.md`.
- **Round-133 long-run closeout (33 runs, clean quiet window; 6144 default confirmed):**
  IQ3_XXS 128-gen: 5632/65 slots 32.2 ms/step, 18.90 misses/tok, 5245.5 MB →
  6144/69 **31.3 ms/step, 15.46 misses/tok (−18.2 %), 4332.1 MB (−17.4 %)**,
  128/128 ids identical to r130 baseline; at 68 slots 32.0 ms/16.31 misses.
  64-gen 26.52→21.98 misses, 3962.7→3315.8 MB, 33.7→32.6 ms; 24-gen
  40.87→37.43/36.00, 2671.5→2333.2 MB. Q4_K_M 128-gen: 5632/40 slots 43.3 ms,
  43.24 misses/tok, 18779.7 MB → 6144/42 **41.1 ms (−5.1 %), 37.72 (−12.8 %),
  16660.5 MB (−11.3 %), 128/128 ids identical**; 64-gen 48.08→41.89 misses,
  11949→10790 MB, 45.3→42.3 ms (ids flip at 61–63 at 41 slots); 24-gen
  50.04→46.70, 6753.6→6452.2 MB, 46.0→44.3 ms, ids identical. Clean Q4 decode
  is 42–46 ms/step (r132's 142–813 ms was IO/co-tenant confounded); Q4 wall is
  arena preload (8.7–10.3 s warm, 56.6 s cold). **Near-tie verdict:** 24-gen
  11/11 identical; 64-gen Q4 41-slot flips at 61–63 for 5/5 runs (`due to
  Rayleigh scattering` → `due to the scattering of`); 128-gen IQ3 p2 at
  67/68 slots flips at 124/36 — layout-deterministic and coherent, not
  corruption. If long greedy output must match old 5632: `--expert-cache-mib
  5632` (65/40 slots matched every prompt/length). `INF_MOE_CACHE_FIT`: stays
  opt-in (6144 reaches same slots with fewer failed allocs; fit only adds
  1–3 attempts). Report [qwen3_cache_r133.md](../../tools/ref/qwen3_cache_r133.md).
- **Round-132 default validation (6144 default; Q4_K_M added):** CLI `--expert-cache-mib`
  default and serve default are now **6144 MiB**; `INF_MOE_CACHE_FIT` stays
  opt-in. IQ3_XXS: 68–69 slots (2–3 failed allocs at 71/70/69), 36.0–37.4
  misses/tok, upload 2333–2425 MB vs 2671.5 at 5632, ids identical to r126/
  r130 baseline. Q4_K_M (`models\Qwen3-30B-A3B-Q4_K_M.gguf`, 16.35 GiB pageable
  arena): 40 slots at 5632 → **41 slots at 6144** (43 requested, 2 fails),
  misses 50.04→46.7/tok (−6.7 %), upload 6753.6→6452.2 MB (−4.5 %), engine hit
  74.2→75.0 %, ids identical. Q4 decode timing is IO-confounded (142–146
  ms/step in fast windows vs 646–813 when the arena pages out; expected
  ~142–150 at 41 vs ~145–152 at 40 slots); Q4 one-shot wall is dominated by
  the 39–145 s arena preload. `INF_MOE_CACHE_FIT=1`: raises 65→73 (4 fails)
  IQ3 / 40→44 (3 fails) Q4, lands 69 / 41 slots — same stats, more failed
  allocs → stays opt-in. Near-tie caveat for long runs (r130: one token-102
  flip at 128-gen in a non-default config; all 24-gen runs + r132 10/10 runs
  matched ids). Report [qwen3_cache_r132.md](../../tools/ref/qwen3_cache_r132.md).
- **Decode is expert-miss upload bound** (~6.9 GB/s PCIe), not FFN compute: round 17 64-gen total upload was 13,276 MB (p2) / 13,664 MB (p8); round 23 profile hit rates: p2 8-gen 73.7 % / 2714 MB, p8 58.4 % / 3967 MB, p16 50.3 % / 3967 MB; 64-gen p2 80.7 %, p8 64.1 %. Further gains target fewer misses/DMA, not kernel FLOPs.
- **KV sizes (30B):** q8 816 MiB @16K; f16 1536 MiB; q4 432 MiB @16K / **3456 MiB @128K** (27 KiB/token). At 128K q4 the run auto-fitted the expert cache down to **16 slots/layer** (768 slots, 2241 MiB) before fitting (budget 6.52 GiB; used 6.52 GiB, free 0.00); YaRN auto `factor=4.0, low=23, high=40, attn=1.1386`. At 16K q4: 29 slots/layer (4062 MiB) + 432 MiB KV, 12.8 tok/s decode, 9.6 tok/s prompt. Dense 0.6B at 128K q4 exceeds the 2 GiB single-allocation `maxMemoryAllocationSize` (KV not split across buffers) and errors clearly.
- **128K limits:** the 128K run only decoded at positions ~5–12; token-by-token prefill of a ~100K-token prompt is infeasible in this cut and long-position attention timing was not measured. Treat 128K as memory/KV/YaRN-capable, not throughput-validated.

## Limitations / not done

1. **Other IQ recipes** (IQ2_XXS, IQ1_S, Q3_K, IQ3_M) are not implemented; supported quant set is Q4_K/Q5_K/Q6_K/Q8_0, IQ2_S/IQ3_S/IQ3_XXS/IQ4_XS/IQ4_NL + F32/BF16 where a path uses them.
2. **q4 KV is a simple per-32 symmetric f16-scale format**, not KIVI/per-channel; SealKV/`seal2` remains research ([investigate_kv_compression.md](../../tools/ref/investigate_kv_compression.md) — upstream seppia is C++20/CUDA; an experimental RDNA 3 HIP fork exists separately; no Vulkan path). `q4` is lossy by design.
3. **Long-context parity/timing open:** YaRN long-prompt parity, long-position attention cost and batched long-prompt prefill are future work.
4. **Speculation is greedy-exact but slower** than baseline here (small-m verifier ~2× slower per token): round 24 draft on 30B IQ3_XXS 64-gen 13.8 t/s vs 30.7 baseline; prompt-lookup p2 16-gen 17.3 vs 28.7 t/s; dense 0.6B 92.0 vs 146.2 t/s. No MTP for Qwen3.
5. **CPU-share is Q4_K/Q6_K-only**; IQ CPU kernels are scalar/absent, so IQ3_XXS and ERNIE auto-disable it. ERNIE's file is not currently on disk and it was not re-validated in recent rounds.
6. **Dense model coverage:** `qwen3` is validated on 0.6B only; other Qwen3 dense sizes share the path but are untested here. Unsupported local GGUFs and other architectures are listed in [STATUS.md](../STATUS.md).
7. **Serve limitations:** single-flight, one model per process, no general JSON Schema beyond the documented subset/incremental tool-call deltas/streaming-logprobs/auth/rate limiting or continuous batching; non-streaming `logprobs`, `json_object`, `json_schema` subset, `logit_bias`, and `tools` (Qwen3 JSON `<tool_call>` form; non-stream + buffered stream) are supported; Qwen3-0.6B live weather tool + tool-result round trip validated round 126; streaming tool deltas/live Qwen3 validated round 127; `/v1/models` lists siblings though only one is served; `model` is ignored. `n` choices (1..=8) are supported non-streaming for chat/completions (round 130; `stream:true`+`n>1` 400).

## Source map

- **Engine:** `crates/inferdna2-engine/src/lib.rs` (dense `Engine`, KV formats, YaRN, attention/prefill, prefix cache), `moe.rs` (`MoeEngine`: expert cache, host arena, grouped prefill, ERNIE dense-layer/shared-expert/router-bias paths, spec verify), `cpu_share.rs` (Q4_K/Q6_K CPU-share), `sampling.rs` and `runner.rs`.
- **Model/tokenizer:** `crates/inferdna2-model/src/lib.rs` (`ModelConfig`, `ernie4_5-moe` fields, dense validation); `crates/inferdna2-tokenizer/` (`spm.rs` SentencePiece, chat templates).
- **Shaders (`shaders/`):** `gemv_q4_k*`, `gemv_q6_k`, `gemv_q5k`, `gemv_q8_0`, `gemv_iq*`; `gemm_q4_k*`, `gemm_q6_k`, `gemm_q5k*`, `gemm_q8_0*`, `gemm_iq*`; `moe_gate_up_silu_*`, `moe_down_accum_*`, `moe_group_*`, `moe_reduce_*`; `attn_prefill_gqa_q8`, `attn_decode_split_*`, `kv_store_*`, `rope*`/`qk_norm_rope`, `rope_norm` (ERNIE), `moe_select`.
- **Docs/history:** [M6_ROUNDS.md](../HISTORY/M6_ROUNDS.md) §2.1–2.28, [M3_RESULTS.md](../HISTORY/milestones/M3_RESULTS.md) (30B streaming), [M4_RESULTS.md](../HISTORY/milestones/M4_RESULTS.md) (q4/YaRN/128K), [M5_RESULTS.md](../HISTORY/milestones/M5_RESULTS.md) (CLI/calibrate/serve), [STRETCH_STATUS.md](../HISTORY/STRETCH_STATUS.md) §8, [README_OLD.md](../HISTORY/README_OLD.md) round summaries; `tools/ref/round24_handoff.md` (spec), `round25_handoff.md` (CPU-share), `round26_handoff.md`, `round27_handoff.md` (IQ4_XS/ERNIE), plus `M6_VALIDATION.txt` for raw logs.
- **Architecture/decisions:** [ARCHITECTURE.md](../ARCHITECTURE.md) §6–8, [ENGINE_FLOW.md](../ENGINE_FLOW.md), [DECISIONS.md](../DECISIONS.md) ADR-1–11.
