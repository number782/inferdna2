> **ARCHIVED (historical record, rounds 1-112).** Active current state: [STATUS.md](../STATUS.md), [INDEX.md](../INDEX.md), [MODELS/](../MODELS/). Old-path mapping: [INDEX.md](../INDEX.md). Original text below is preserved; some links may use pre-restructure paths.

# Implementation plan

Assumption: one senior engineer (possibly with AI agents), part-time-to-full-time.
Effort figures are working estimates; milestone order is firm because later milestones
depend on the measurements/artifacts of earlier ones.

## M0 — Hardware and toolchain spike (2–3 days) — **DONE**

Results: [M0_RESULTS.md](milestones/M0_RESULTS.md); raw log [m0_run.txt](milestones/m0_run.txt).
Toolchain: Rust 1.100.1 workspace (`inferdna2-vulkan` + `inferdna2-cli`), glslang 16.7.0 vendored
in `tools/glslang`, shaders compiled by `inferdna2-vulkan/build.rs`, `ash 0.38`.

Measured (RX 6600M, `gfx1032`):
- compute = QF1 (4 queues), transfer = QF2 (2 queues); **97 % overlap** of compute and DMA.
- PCIe **6.93 GB/s** upload / 7.15 GB/s download (flat 1 MiB–256 MiB).
- `VK_EXT_external_memory_host` import works at 4 KiB alignment, same 6.93 GB/s, no CPU copy.
- device-coherent polling **35 µs** per layer round-trip (vs 75 µs fence) → 1.67 ms/token.
- forced **wave32** works; 32 KiB LDS works at the driver limit.
- ALU: fp32 4.40 TFLOPS, int8 dot4 **21.5–24.4 TOPS**, fp16x2 only 2.6–3.0 TFLOPS
  (slower than fp32 — not used as a speed path).
- VRAM copy 124–132 GB/s aggregate.

Decisions taken: direct DMA from imported host arena (staging ring fallback);
device-coherent poll readback; int8 dot4 for prefill GEMM; fp32 FMA for decode GEMV;
no shared-memory limit override; separate queues mandatory.

Deferred from the original M0 list: the routing-skew probe (no llama.cpp/text model
tooling on the machine) — it moves to M3 telemetry, which measures the real hit rate
directly.

## M1 — GGUF + tokenizer + dense bring-up — **DONE**

Results: [M1_RESULTS.md](milestones/M1_RESULTS.md); raw evidence
[m1_validation.txt](milestones/m1_validation.txt).

Landed: `inferdna2-gguf` (GGUF v2/v3 mmap parser, metadata, tensor table, quant enum/layouts,
reference dequant, tests), `inferdna2-model` (qwen3/qwen3moe config + dense tensor validation),
`inferdna2-tokenizer` (byte-level BPE from GGUF metadata, Qwen2 pre-tokenizer regex, special
tokens, decode, ChatML helper; 17/17 parity vs HF `tokenizer.json`), 10 new shaders
(rmsnorm, rope, store/add/silu, fp32 GQA decode attention with `1/√d`, Q4_K/Q6_K GEMV,
Q4_K/Q6_K row dequant), `inferdna2-kernels`, `inferdna2-engine` (weight upload, f32 activations,
KV cache, token-by-token forward, greedy), and `inferdna2 gguf`/`inferdna2 tok`/`inferdna2 run`.

Validated on Qwen3-0.6B-Q4_K_M: top-5 logits and all greedy ids match an independent
numpy reference (top-5 within ~1e-5) on one-token and nine-token prompts; coherent ChatML
answers ("2 + 2 = 4.", "The capital of France is **Paris**."). Naive perf: ~12.5 ms/token
prefill (~80 tok/s), 17.3 ms/token decode (~57 tok/s; lm_head ≈5 ms, logits readback
0.2 ms). Bring-up fixes: Q6_K second-half scale offset, missing attention `1/√head_dim`,
HOST_CACHED logits readback (35 ms → 0.2 ms).

Deferred / rolled forward: multi-shard GGUF (with 30B model in M3), Q8_0/Q4_0/Q5_K/F16
GEMV (only Q4_K/Q6_K needed by the bring-up model; add on the 30B GGUF in M3), chat
template rendering from GGUF metadata with `minijinja` (M5), Qwen3-1.7B and
fp16-storage GEMM (M4), GPU-side argmax/top-k (M4; 608 KB readback is now cheap).

## M2 — Attention and KV cache — **DONE** (dense bring-up; tuning deferred to M4)

Results: [M2_RESULTS.md](milestones/M2_RESULTS.md); raw evidence
[m2_validation.txt](milestones/m2_validation.txt).

Landed: paged 64-token `q8`/`f16` KV cache (block table, `[layer][phys_block][kv_head]`
`[tok][row]` layout; `q8` = f16 scale per 32 elems + int8, 8.5 bits/elem);
`kv_store_f16/q8` append kernels; batched chunked prefill (default chunk 128) with
`gemm_q4_k`/`gemm_q6_k` (16×16 tiling, 16 KB LDS X tile), causal prefill attention
(`attn_prefill_f16/q8`, one wave32 WG per head×token, online softmax), split-K decode
attention + `attn_reduce` (~64 positions/split, up to 64 splits), grouped dispatches
with fewer barriers, and `--kv`/`--chunk`/`--ctx`/`--ids-file` CLI flags.

Validated on Qwen3-0.6B-Q4_K_M vs `scripts/qwen3_ref.py`: f16 KV top-5 order matches at
9/64/128/520 tokens (top logits within ~2–5e-3) and greedy ids match; split-K vs
`INF_MAX_SPLITS=1` identical at 520 and 4096 tokens; q8 KV keeps top-1/greedy ids but
shifts logits ~0.02–0.2 (lossy KV; use f16 for strict parity). 4K-context decode:
43 ms/token with split-K vs 298 ms without (7×); prefill 4K prompt works in 36 s
(~115 tok/s; 280–290 tok/s at 64–128 tokens). 16K `--ctx` allocation smoke OK.

Deferred to M4 per [M2_RESULTS.md](milestones/M2_RESULTS.md) §Findings: int8-dot4 GEMM, tiled
flash-attention (prefill attention is O(T²) per-head and dominates at 4K), GQA-group
sharing in decode attention (2–4× KV re-read), 128K `q4` KV + YaRN, `--vram-margin`
budget check / default 16K, multi-prompt top-1 agreement harness. M2 CLI default ctx is
4096 for quick 0.6B runs (16384 verified); M3 sets 16K for the 30B model.

## M3 — MoE expert streaming engine (2 weeks) — **DONE**

Results: [M3_RESULTS.md](milestones/M3_RESULTS.md); raw evidence
[m3_validation.txt](milestones/m3_validation.txt).

Landed as scoped below, with these outcomes/decisions:
- Qwen3-30B-A3B-Q4_K_M (17.28 GiB, 579 tensors) inspected; only Q4_K/Q6_K/F32 needed.
  `MoeEngine` (`crates/inferdna2-engine/src/moe.rs`): 951 MiB resident set in VRAM, 16.35 GiB
  expert arena preloaded into `VirtualAlloc` RAM and imported via
  `VK_EXT_external_memory_host` (direct 6.75–6.9 GB/s DMA, no per-token host copy),
  per-layer LRU slot cache (auto-fit, 29 slots/layer = 4062 MiB by default, split over
  ≤1.75 GiB buffers because `maxMemoryAllocationSize` is 2 GiB), fused MoE
  gate/up+SiLU, down+scale and reduce+residual kernels, fused attention norm+RoPE,
  K+V cache append, o-proj+residual, direct single-split decode output.
- **Parity**: exact greedy ids vs llama.cpp b13413 on the two validation prompts
  (16/16 and 32/32 tokens; q8 and f16 KV identical), coherent chat reply.
- **Performance** (this box, 16K ctx, raw greedy): 13.1 tok/s decode / 9.7 tok/s prompt
  at 76 % hit rate, 253 MB/token uploaded; llama.cpp best on this box is 11.8–12.1
  decode / 13.9–16.6 prompt tok/s with CPU experts (`-cmoe`, no GPU cache); llama.cpp's
  GPU-expert-cache streaming modes are 3.2–8.4 decode / 2.2–3.6 prompt tok/s. VRAM
  5.73 GiB used (≤7.4 target). Decode target ≥8 met (10–15 target met); prefill target
  not met by either engine on this hardware.
- **Deferred to M4/M6 optimization pass** (recorded in M3_RESULTS §Findings): fused
  transfer-queue prefetch/overlap, calibrated hot set (`inferdna2 calibrate`), word/vectorized
  GEMV loads and int8-dot4, grouped MoE prefill for long prompts, GQA decode KV sharing,
  4096-token prefill chunk, CPU cold-expert experiment. Token-by-token MoE prefill and
  compute-queue copies are the first-cut choices.
- Telemetry: hit rate, bytes/token, gpu vs host ms/token, arena/budget/slots lines;
  temporary profiling switches removed. `inferdna2 profile`/`inferdna2 bench` come with M5.

Handoff from M2: paged q8/f16 KV, batched GEMM/prefill and split-K decode exist for the
dense model; the MoE path reuses the same KV/attention and quant GEMV primitives. Known
M3 constraints from M2: (a) start the 30B GGUF download early and inspect its tensor /
quant mix — add any missing matrix GEMV/dequant paths (`Q5_K`/`Q8_0`/`F16` likely) and
verify MoE tensor naming (`ffn_gate_inp.weight`, `ffn_{gate,up,down}_exps.weight`,
3-D `[hidden, ffn, n_experts]`); (b) 16K `q8` KV on 30B is ~0.80 GiB (K+V); (c) whole-
weights single upload is M1/M2-only — M3 needs the resident pool + host arena; (d)
prefill attention/GEMM are fp32 and slow (stay token-ish or grouped fp32 in M3; M4
optimizes); (e) decode attention currently re-reads K/V per query head (GQA group 4 on
30B) — acceptable for first M3 numbers, fix in M4.

Tasks:
1. Start the Qwen3-30B-A3B Q4_K_M GGUF download (`unsloth/Qwen3-30B-A3B-GGUF`, ~18.5 GB)
   and inspect with `inferdna2 gguf` / `INF_GGUF_TENSORS=1`; add missing quant paths/tensor
   roles. Expert source: mmap slices first; then optional arena repack (`--arena`), layout
   `[layer][expert] = gate|up|down`, aligned; validation of byte sizes against GGUF
   tensor shapes.
2. Expert slot cache: slot pool from remaining VRAM; host-side table (layer, expert) →
   slot; LRU + per-layer caps; pinned hot set; slot state machine incl. timeline
   in-flight tags; eviction-safety tests.
3. Upload thread + staging ring (or external-memory path) on QF2; timeline-tagged
   copies; compute waits on the right value; multi-copy in flight.
4. Decode path: router GEMV → top-8 softmax (`norm_topk_prob`) → device-coherent
   readback → host slot resolution → upload misses → `moe_ffn_decode` fused kernel
   (gate/up/down GEMV + SiLU + weighted accumulate) → residual. Full 48-layer loop.
5. Qwen3-30B-A3B forward correctness: compare against llama.cpp on a few prompts
   (teacher-forced top-1 agreement), plus CPU reference where feasible.
6. Telemetry: hit rate, bytes/token, stall ms, round-trip ms, GPU ms; `inferdna2 profile`.
7. Decode throughput measurement (16K ctx, Q4_K_M) and cache-size sweep; tune
   `--vram-margin`; first `--kv` q8 measurements.

Exit: Qwen3-30B-A3B Q4_K_M runs greedily and coherently at 16K; top-1 agreement ≥ 95 %
on first prompts; decode ≥ 8 tok/s (target 10–15, revised for the measured 6.9 GB/s
PCIe budget); all expert copies accounted for in telemetry, with measured hit rate and
bytes/token. This is the go/no-go measurement point for the pure-GPU assumption; if
hit rate < 40 %, pull the CPU cold-expert experiment forward from M6.

## M4 — Prefill performance and long context — **FUNCTIONALLY DONE** (prefill-perf deferred)

Results: [M4_RESULTS.md](milestones/M4_RESULTS.md); raw evidence
[m4_validation.txt](milestones/m4_validation.txt).

Per the instruction "finish implementation — all phases, then come back for
optimisations/speedups", M4's long-context half is done and its prefill-performance
half is deferred to the optimization pass:
- **Done**: `--kv q4` paged 4-bit KV (f16 scale per 32 elems + packed nibbles, 72 B/row
  at head_dim 128; store/both/prefill/decode shaders incl. split-K + direct single-split
  output), 128K context path on 30B (KV 3456 MiB, auto-fits expert cache to 16/layer,
  YaRN auto-on), YaRN RoPE scaling (HF/Qwen3 `_compute_yarn_parameters`; auto factor 4 /
  orig 32768 / beta 32/1 / mscale 1.0 when ctx > native), CLI flags, budget pre-cap
  before slot allocation, dense + 30B q4 coherence tests, 128K allocation/run.
- **Deferred to the optimization pass** (tasks 1, 2, 3, 5 below): chunked/grouped MoE
  prefill, int8-dot4/tiled GEMM, transfer-queue overlap, tiled flash-attention, GQA KV
  sharing, attention budget slicing. Long-position 128K attention timing not measured
  (token-by-token prefill of a 100K prompt is infeasible in the first cut).
  *Update — optimization round 1 ([M6_RESULTS.md](M6_ROUNDS.md)):* MoE grouped/chunked
  prefill is implemented (3–6× faster prefill, 1.5–2.7× faster than llama.cpp on
  55–217-token prompts) and hot-expert preload landed; still open: faster
  GEMM/int8-dot4, DMA/compute overlap, tiled attention/GQA sharing, long-position
  128K timing.
- **Findings**: q4 KV is coherent but lossy vs q8 (diverges from llama.cpp on the 30B
  prompt after token 0); llama.cpp b13413's `ext_factor=1` YaRN output differs from the
  HF/Qwen3 formula for short prompts (full-interpolation matches exactly; see
  M4_RESULTS §Validation); a 128K run sits at the 6.52 GiB budget boundary (free 0.00);
  dense 0.6B at 128K q4 would exceed the 2 GiB single-allocation cap (KV not split).

Original tasks (history; 1/2/3/5 deferred):
1. Chunked prefill: `C` tokens (default 2048), QA/grouping on host, double/triple-
1. Chunked prefill: `C` tokens (default 2048), QA/grouping on host, double/triple-
   buffered expert ring, grouped GEMM kernels for experts, scatter-add, attention
   over chunk + prior KV; hot-set preserved via calibration/profile.
2. `moe_ffn_prefill` grouped GEMM (and quant GEMM for Q4_K/Q6_K/Q8_0; tiled fp16
   first).
3. Prefill benchmarks: pp512, pp4096, pp16384; tune `--chunk` and buffers; overlap
   upload of expert `i+1` with compute of `i`.
4. `q4` KV (KIVI-style keys per-channel, values per-token) and 128K context path;
   YaRN verified; VRAM budget validation for 128K; decode measurements at 4K/16K/128K.
5. Attention budget/slicing for long prefill (TDR safety).

Exit: 4K and 16K prompts prefill at ≥ 400 tok/s (target 600–900; 1200+ stretch with
int8-dot4 GEMM and a 4096-token chunk); 128K context runs with `q4` KV without OOM;
decode at 16K measured and documented; `inferdna2 bench` reports all numbers.

## M5 — CLI, OpenAI server, calibration — **DONE**

Results: [M5_RESULTS.md](milestones/M5_RESULTS.md); raw evidence
[m5_validation.txt](milestones/m5_validation.txt).

Landed:
- `crates/inferdna2-engine`: `Sampler`/`SamplingParams` (temperature, top-k, top-p, min-p,
  repetition / presence / frequency penalties, seeded xorshift64*; greedy fast path),
  `Runner` (dense/MoE handle), calibration histogram hooks + `MoeProfile` +
  hot-set eviction protection (top `slots_per_layer` per layer protected while any
  non-protected expert is resident), `apply_profile`.
- `crates/inferdna2-tokenizer`: stores GGUF `tokenizer.chat_template`; `render_chat()` via
  **minijinja** with `messages`, `add_generation_prompt`, `enable_thinking`, `tools`
  (empty), `bos_token`/`eos_token`; falls back to built-in Qwen3 ChatML when absent.
  Verified think off/on + multi-turn assistant history render correctly (Jinja).
- `crates/inferdna2-serve` (new): `session.rs` — shared `Session` (opens model, YaRN, KV,
  context, auto-loads `<model>.profile.json`), `GenParams`/`GenResult`, generation loop
  with sampling, stop strings/token ids, EOS stop, `stream_delta`/`stream_visible`
  (handles BPE multi-byte chars decoded as `�` then completed); `server.rs` — OpenAI
  compatible HTTP server: `GET /health`, `GET /v1/models` (model dir `*.gguf` stems +
  loaded model), `POST /v1/chat/completions` (stream SSE + non-stream), `POST
  /v1/completions` (stream + non-stream), 400/404 JSON errors; single-flight worker
  thread owning the engine, thread per connection; OpenAI-style request/view with
  usage counts.
- `crates/inferdna2-cli`: `run` refactored onto `Session` with sampling/stop/`--profile`
  flags; new `chat` (interactive multi-turn REPL streaming tokens; `/exit`, `/quit`,
  `/clear`, `/think`), `bench` (table + `--json`; alias `profile`), `calibrate`
  (routing histogram over prompts → profile JSON), `serve` (host/port/model-id/
  max-tokens/think/quiet + all model flags). All original `run` flags kept; greedy
  default preserved (dense 0.6B ids unchanged from M1).

Deviations / limitations (honest):
- **HTTP server uses `std::net` threads + mpsc worker instead of axum/tokio.** Same
  endpoints, SSE framing, usage and single-flight queue; avoids adding an async runtime;
  connection closes after each response (`Connection: close`); no chunked transfer
  encoding needed for SSE; no client-disconnect cancellation (a dropped client's
  streaming write fails but the worker finishes the queued token loop; requests queue
  FIFO behind the active one). `axum/tokio` remain optional polish if keep-alive /
  cancellation matter.
- **Model listing** scans the loaded model's directory for `*.gguf` stems (discovery
  only); one model is loaded per server (no hot-swap of a different `model` id in a
  request); requests are always served by the loaded model.
- **Calibration** collects per-layer expert counts and produces a profile with
  counts + hot order; profile is validated on `n_layers`/`n_experts` (not a full model
  hash) and auto-applied at load. Hot-set protection was verified loaded and output
  unchanged, but on the default 29-slots/layer cache the measured hit rate was 75.8 %
  vs 76.1 % baseline on prompt B — **not a measurable improvement at default cache
  size**; the mechanism targets tighter caches (e.g. 128K/16 slots) and preloading hot
  experts at startup / prefetch policy is deferred to the optimization pass. Exit
  criterion "calibration improves hit rate measurably" is therefore not met at 16K
  default; recorded as a finding rather than claimed.
- Chat multi-turn resets KV and re-prefills the full conversation each turn (correct,
  simple; KV reuse across turns deferred; slow for 30B at long histories).
- Sampling defaults: CLI `run`/`bench`/`calibrate` greedy (temp 0); `chat` and `serve`
  default temperature 0.7, top_p 0.8, top_k 20 (Qwen3 non-thinking guidance); server
  request without `seed` gets a time-derived seed; `serve`/`chat` `enable_thinking`
  default off (toggle via `--think`, request field, or `chat_template_kwargs`).
- `inferdna2 calibrate` calibrates with raw prompts per line (`--prompt`, `--prompts-file`,
  or 8 built-in prompts), greedy, max-new 8.

Original tasks (history):
1. `inferdna2-serve` (axum/tokio): `/v1/models`, `/v1/chat/completions` (stream + non-stream),
1. `inferdna2-serve` (axum/tokio): `/v1/models`, `/v1/chat/completions` (stream + non-stream),
   `/v1/completions`, `/health`; SSE framing; usage counts; single-flight queue;
   disconnect cancellation; chat template + thinking toggle; stop strings; sampling
   options (temp, top-k, top-p, min-p, repetition/presence/frequency, seed).
2. `inferdna2 calibrate`: corpus run collecting per-layer expert frequency, hot-set
   selection, prefetch stats; profile JSON keyed by model hash; auto-apply at load.
3. `inferdna2 bench` / `inferdna2 profile` polish: markdown/table output; reproducible prompts.
4. Docs: usage, flags, model notes; `THIRD_PARTY_LICENSES`/`NOTICE`.

Exit: `inferdna2 serve` answers OpenAI-compatible streaming chat requests; calibration
improves hit rate/throughput measurably on a fixed prompt set; CLI complete.

## M6 — Optimizations and stretch (ongoing) — **rounds 1–21 optimization pass + round 22 IQ3_XXS family + round 23 IQ prefill/profile + ERNIE-4.5-MoE (done)**

Per the instruction, implementation of all phases (M4 functional + M5) is complete;
the optimization pass is under way.

**Round 1 (done; results: [M6_RESULTS.md](M6_ROUNDS.md), evidence
[M6_VALIDATION.txt](M6_VALIDATION.txt)):**
- Grouped/chunked MoE prefill (`--moe-chunk`, default 256; host top-k + per-expert
  grouped GEMMs `8×32` with transposed X LDS + `gemm_f32` router + batched
  `qk_norm_rope` + `gather_rows`/`moe_group_accum`); prompt ≥ 24 tokens.
- Calibrated hot-expert **preload** at Session open (top `slots_per_layer` per
  layer; one-time 3.5–4 GiB, logged separately) + cached-last/coldest-first group
  ordering, so decode starts from a warm hot set.
- Measured (same window while a game shared the GPU; contended PCIe upload 5.3–5.8
  GB/s): prefill 55/109/217-token prompts **29.9 / 40.5 / 53.4 tok/s** vs
  llama.cpp 11.1 / 19.4 / 35.5 (1.5–2.7× faster; old token path 9.4–9.6 → 3–6×
  faster), identical greedy ids; decode 10.1–13.3 tok/s vs llama.cpp 7.1–7.9 in
  the same window; prompt B (13 tok) still token path 11.0 vs llama 14.7 tok/s.
  Calibration + preload: hit 78.9 % vs 76.1 %, 221.5 vs 253.6 MB/tok (−12.6 %).
  128K q4 still runs (8 slots/layer under the game's VRAM; 16 idle).
- Gufo (MIT Strix Halo engine) surveyed; ideas adopted/queued: grouped prefill from
  host counts, prompt-prefix checkpoint cache, quality-first validation, benchmark
  methodology — see [PRIOR_ART.md](../PRIOR_ART.md) §2.10.
- Still owed: idle re-baseline (game contention); small-prompt gap; faster GEMM;
  DMA/compute overlap; decode round-trip/GQA work.

**Round 2 (done; [M6_RESULTS.md](M6_ROUNDS.md) §2.3/§3.3, evidence
[M6_VALIDATION.txt](M6_VALIDATION.txt) §10):**
- Prompt-prefix KV cache: `Session` tracks the exact token sequence in KV and
  resumes from the longest common prefix with the new prompt (≥ last token always
  re-prefilled); positions after the reused prefix are overwritten before read;
  after generation `kv_tokens = prompt + decoded generated tokens`. Chat/server keep
  the cache; `run`/`bench`/`calibrate` reset it. `cached_tokens`/`prefill_tokens` in
  `GenResult`, CLI logs, bench JSON, server usage
  (`prompt_tokens_details.cached_tokens`).
- Canonical semantics: with the Qwen3 template, chat continuation reuses up to the
  last assistant header ("checkpoint before the last answer": previous answer + new
  turn re-prefilled canonically). Dense 0.6B prefix-resumed turn-2 output is
  byte-identical to a cold canonical run; repeated server request identical.
- Measured: server dense 45-tok prompt 120 ms cold → 22 ms repeat (44 cached);
  30B server repeat 47/48 cached, 139 ms vs 2054 ms cold; 30B chat turn 2 53 tok
  (14 cached, 39 new) 1613 ms; prompt B ids unchanged; bench `--runs 2` both cold.
- Rollback for future speculation is just `set_pos` + truncate `kv_tokens`.
- Next: faster GEMM, DMA/compute overlap, speculative n-gram verification, decode
  deep-dive, bench prompt-length/depth matrix, idle re-baseline.

**Round 3 (done; [M6_RESULTS.md](M6_ROUNDS.md) §2.4/§2.5, evidence
[M6_VALIDATION.txt](M6_VALIDATION.txt) §11):**
- Stage profiler (`INF_MOE_PROF=1`, `INF_MOE_PROF_ATTN=1`; env-gated, diagnostic):
  found the dense attention projections (q/k/v/o) were 1.53 s of the p8 217-token
  prefill; the attention kernel itself only 68 ms.
- Rewrote `shaders/gemm_q4_k.comp` / `gemm_q6_k.comp`: transposed X LDS tile
  `xs[e*16+t]` (was token-major → 16-way bank conflict on every X read) + 2
  tokens/thread (128 threads, same 16×16 tile) halving W/dequant per FMA. Dense
  outputs bitwise-compatible (ids unchanged); 30B attention+router p8 1654 → 400 ms;
  dense 0.6B prefill 275 → 1008–1183 tok/s.
- Grouped FFN 8×32 LDS-dequant kernel (W tile dequantized once per WG, 128 threads,
  2 tokens/thread): A/B only ~1–2 % over both kernels' prior broadcast version
  (LDS reads/FMA 1.0 → 1.5; 20 KB LDS/WG); kept. Old broadcast kernels in
  `tools/ref/`.
- Measured (same window vs llama.cpp): prefill **41–43 / 61 / 84 tok/s** on 55 / 109
  / 217-token prompts vs llama.cpp **11.8 / 20.7 / 37.7** (3.5× / 3.0× / 2.2×; old
  token path 9.4–9.6); decode 11.3–12.8 vs 8.0–8.9 tok/s. p8 split: attention+router
  400 ms; FFN+copies 2137 ms (DMA ≈ 1038 ms, FFN compute ≈ 1099 ms). 1-token logits
  and p2/p4/p8/prompt B greedy ids unchanged; 128K q4 sanity unchanged.
- Next: FFN 2-token **broadcast** kernel (1.0 LDS/FMA, 0.25 W loads/FMA, 8 KB LDS)
  or 2×2 register blocking (+4-row tail for small groups); transfer-queue DMA
  overlap (DMA now 35–45 % of prefill); then speculative n-gram, decode deep dive,
  `inferdna2 bench` matrix + idle re-baseline.

**Round 4 (done; [M6_RESULTS.md](M6_ROUNDS.md) §2.6/§4, evidence
[M6_VALIDATION.txt](M6_VALIDATION.txt) §12):**
- Grouped FFN rewritten to 8×32 / 128-thread / 2-token **broadcast**: W in
  global/L1 (4-lane broadcast, dequant per 2 tokens), X transposed in 8 KB LDS;
  per qb 4 FMA, 4 X reads (1.0/FMA), 1 W load (0.25/FMA), 2 dequant (0.5/FMA);
  same grid/tile padding as before, better occupancy than the 20 KB LDS variant.
- Measured: FFN compute p8 ~1099 → ~720 ms (1.55×); prefill **46–48 / 70 / 99
  tok/s** on 55 / 109 / 217-token prompts vs llama.cpp **11.4 / 20.1 / 36.8**
  (4.0–4.2× / 3.5× / 2.7×; old token path 9.4–9.6 → 4.9–10.5×); decode 11.1–12.7 vs
  llama 7.0–7.9 tok/s. Stage split (ms): p2 attn 113 / FFN+copies 1075 (DMA ≈ 766,
  compute ≈ 309); p4 194 / 1390 (943 / 447); p8 403 / 1757 (1037 / 720).
- **DMA is now 47–63 % of prefill** (5.1–6.9 GB per chunk @ ~6.9 GB/s);
  transfer-queue overlap is the next and largest prefill lever.
- Parity: 1-token logits within 1e-4, p2/p4/p8/prompt B ids identical, dense ids
  unchanged.
- Next: **transfer-queue DMA/compute overlap**; attention-projection LDS-dequant /
  FFN 2×2 + 4-row tail; speculative n-gram; decode deep-dive; bench matrix + idle
  re-baseline.

**Round 5 (done; [M6_RESULTS.md](M6_ROUNDS.md) §2.7/§2.8, evidence
[M6_VALIDATION.txt](M6_VALIDATION.txt) §13):**
- **Transfer-queue DMA/compute overlap** (`prefill_grouped_chunk_overlap`):
  balanced ping-pong slot halves + two timeline semaphores (T: transfer done,
  C: compute done); E0/E1 compute hit groups per half, miss batches alternate
  halves, T_bk waits compute E_k, compute batch j waits T_bj; last compute event
  carries fence + next-layer attention/router. `inferdna2-vulkan`:
  `submit_timeline` + `wait_fence`; MoeEngine: transfer cmd pool, `ov_t_/ov_c_cmds`
  (160 each), `tl_t`/`tl_c`. Default on (`INF_MOE_OVERLAP=0` sequential; profilers
  force sequential). `encode_expert_group`, `encode_last_head`,
  `overlap_batch_copies`, `apply_copies_transfer`.
- Cached-first processing order (sequential + overlap): p8 bytes −4 %, hit 45.0 %
  vs 43.1 %.
- Decode stage profiling: `INF_MOE_PROF_DECODE=1` (+ `INF_MOE_PROF_ATTN=1`) →
  attention+router 22–26 ms/tok (qkv ~8.5, o+add ~7.1, ffn_norm+router+copy ~1.4,
  rope/kv ~0.2, attn_decode ~0.3, attn_norm ~0.5, sync ~3.3); FFN+copies 40–60 ms
  (DMA 20–41 ms + FFN compute ~20–24 ms), serialized.
- Measured (same window, 6.93 GB/s upload): p8 2213 → **1835 ms** (98.1 → 118.3
  tok/s, +20 %); p4 1550 → **1262 ms** (70.3 → 86.0, +22 %); p2 1208 → **946–1018 ms**
  (45.5 → 54–58, +19–28 %); vs llama.cpp same window 11.7 / 20.4 / 37.0 tok/s →
  4.6–5.0× / 4.2× / 3.2×; decode 10.7–14.4 vs 7.5–8.7 t/s. 1-token logits within
  5e-5; p2/p4/p8/prompt B ids identical. 128K q4 tight slots (16/layer) runs the
  overlap path (55-token prompt 1161 ms, 47.4 tok/s). Warm repeated-run overlap
  trades decode for prefill (net neutral 1845 vs 1851 ms).
- Next: cold-byte reduction / cache retention (larger slot budget at 16K q8, warm
  final-cache composition), attention-projection/FFN 2×2 + 4-row tail, decode
  overlap + qkv/o GEMV + coherent poll, speculative n-gram, bench matrix + idle
  re-baseline.

**Round 6 (done; [M6_RESULTS.md](M6_ROUNDS.md) §2.9, evidence
[M6_VALIDATION.txt](M6_VALIDATION.txt) §14):**
- Dense/attention GEMM **2×2** (`gemm_q4_k/q6_k` 16 tokens × 32 outputs; 2 tokens ×
  2 outputs/thread; 0.5 X-LDS/FMA; accumulation order unchanged;
  `GEMM_TILE_M=16`/`GEMM_TILE_N=32`): p8 1835 → **1759 ms** (123.4 tok/s), p16
  2793 → **2699 ms** (160.5), dense p2 1010 → **1063 tok/s**; ids unchanged.
- **Decode overlap**: `append_ffn` expert slices; `filter_copies_for_slots`;
  `decode_token_inner` two 4-expert halves (T0/T1 copy on transfer queue, E0/E1
  compute + next attention/head, timeline semaphores, one fence; env
  `INF_MOE_DECODE_OV=0` falls back). Prompt B 78.1 → 74.9 ms/tok (73.3 best /
  13.6 t/s), p8 82.7 → 79.3 ms/tok; ids identical.
- **Expert cache 4608 default + cap removal** (old ~4 GiB total-offset cap was
  redundant with ≤1.75 GiB layer-group buffers): 31–32 slots/layer (was 29), p8
  hit 46.7–47.7 % vs 45.1 %, bytes 8300–8411 vs 8630 MB. 128K q4 auto-fits
  (14 slots/layer in round-6 window).
- **Default chunk 512** (CLI/session/MoeOpts): p16 433 tok one chunk **2699 ms
  (160.5 tok/s)** vs 3308 at 256; bytes 7852 MB (18.0 MB/tok); p8 unchanged; 128K
  55-token unchanged/auto-fit.
- Measured same window: llama.cpp p2/p4/p8 11.71 / 20.43 / 37.27 tok/s →
  **4.8–5.3× / 4.5× / 3.3×**; decode 12.4–13.6 vs 7.7–8.7 t/s (1.4–1.6×).
- Next: cold bytes/warm-cache composition; grouped FFN 2×2 (visible on long
  chunks); attention tiling/GQA/chunk tuning; decode qkv/o GEMV + sync/poll;
  speculative n-gram; bench matrix + idle baseline.

**Round 7 (done; [M6_RESULTS.md](M6_ROUNDS.md) §2.10, evidence
[M6_VALIDATION.txt](M6_VALIDATION.txt) §15):**
- Decode weight-streaming kernels: `gemv_q4_k`/`gemv_add_q4k` (8 `uint` word loads
  for 32 qs bytes + 16 `vec4` x loads), `gemv_q6_k` (`vec4` x), `moe_gate_up_silu_q4k`
  (word loads for gate+up + shared `vec4` x), `moe_down_accum_q6k` (`vec4` h);
  per-l FMA order preserved (ids unchanged; token-path 1-token logits 19.070675 vs
  grouped 19.070646).
- Measured: prompt B 32-gen **17.5–17.9 t/s (56–57 ms/tok, +29–31 %)**; p8
  **15.5 t/s (64.3 ms, +23 %)**; p2 14.86 (+20 %); p4 13.27 (+17.5 %); p16 14.1;
  dense 0.6B 8-gen 42.9 ms (**186 t/s**, +73 %). Prefill unchanged (p2 56–63,
  p4 92, p8 123.7, p16 159 tok/s); vs llama.cpp decode 1.6–2.0×.
- Negative experiments reverted: grouped FFN 2×2 (9–17 % slower on occupancy;
  `r6_group_*`), coalesced-lane gate_up (neutral; `r7_gate_up_q4k_coalesced.comp`).
- Decode profile after: attention+router ≈6–8 ms (qkv 2.5, o 1.9); FFN+copies
  33–51 ms serialized in prof mode; missed-expert DMA 128–236 MB/tok (18–34 ms);
  lm_head 255 MB + q6_k down 495 MB still byte-load qs.
- Next: q6_k word-load reuse; warm-run/cache composition; long-chunk compute
  alternatives; sync/poll; speculative n-gram; bench matrix + idle baseline.

**Round 8 (done; [M6_RESULTS.md](M6_ROUNDS.md) §2.11, evidence
[M6_VALIDATION.txt](M6_VALIDATION.txt) §16):**
- q6_k word-load reuse: `gemv_q6_k` (lm_head ~255 MB, v) and `moe_down_accum_q6k`
  (~495 MB) read each 16-byte qs stream (ql, ql+32, qh) as a 5-word window and
  pack 4-byte groups with `pack4` (sh = (ql&3)*8 ∈ {0,16}; qs offset mod 4 ∈
  {0,2} for stride 210 / 4-aligned starts) → 15 word loads vs 48 byte loads per
  block; `q6_dot4` helper over 4 vec4 x/h streams, same per-l FMA order. 5th word
  verified in-bounds. Q6_K gate/up kernels left on byte loads.
- Measured: prompt B 32-gen **18.8 t/s (53.2 ms/tok, +7.4 %)**; p8 **16.0 t/s
  (62.4 ms)**; p2 15.40; p4 13.76; p16 14.7; dense 0.6B **224 t/s (4.5 ms/tok,
  +20 %)**, prompt 20.0 ms (250 t/s). Prefill unchanged (p2 56–63, p4 92, p8
  123.6, p16 159 tok/s); vs llama.cpp decode 1.6–2.2×; ids identical; token-path
  Hello logits 19.070692 vs grouped 19.070646.
- Cumulative decode round 6 → 8: prompt B 73.3 → 53.2 ms (+38 % t/s), p8 79.0 →
  62.4 (+27 %), dense 9.4 → 4.5 ms (107 → 224 t/s).
- Remaining decode: missed-expert DMA 128–236 MB/tok (18–34 ms) is the largest
  serial component; warm-cache composition, sync/poll, speculation.
- Next: missed-DMA/cache composition; long-chunk compute alternatives; sync/poll;
  speculative n-gram; bench matrix + idle baseline.

**Round 9 (done; [M6_RESULTS.md](M6_ROUNDS.md) §2.12, evidence
[M6_VALIDATION.txt](M6_VALIDATION.txt) §17):**
- Value-based final resident set in `prefill_grouped_chunk_overlap`: candidate
  score `count*4 + hit*4 + hot_rank<per` (non-routed resident profile-hot = 5),
  wanted set = top `per`; kept slots never overwritten; pool of non-wanted slots
  split LRU-oldest-first into ping-pong halves (`need_pool = min(per,8)`), cold
  misses cycle first, wanted misses fill each half's pool last; kept experts
  touched after misses; batch k still half k&1 with unchanged timeline protocol.
- Fixes prefill evicting hot/preloaded hits for cold long-tail misses (p2 had
  kept 30 misses + ~2 hits): p8 decode 62.4 → **44.0 ms (22.7 t/s, +42 %)**,
  p2 64.9 → **50.4 (19.8)**, p4 72.7 → **44.0 (22.7)**, p16 68.0 → **45.6 (21.9)**,
  prompt B 52.7 ms (19.0 t/s); dense 4.4 ms (228 t/s).
- Warm `bench --runs 2` run 1 now matches run 0 decode (p2 19.97 vs 19.82 t/s;
  p4 22.21 vs 22.73); bytes p8 8301 → 7339 MB, p2 843 → 751/669 MB/tok.
- Prefill neutral (p2 957, p8 1737, p16 2675 ms); p4 +2.6 % (1187 → 1219 ms) from
  smaller pool batches. vs llama.cpp same window: prefill 4.9–5.3× / 4.4× / 3.3×;
  decode 2.3× / 2.6× / 2.9×; ids identical.
- Next: decode sync/coherent poll, residual missed DMA/prefetch, long-chunk
  compute, speculation, bench matrix + idle baseline, IQ3_XXS feature round.

**Round 10 (done; [M6_RESULTS.md](M6_ROUNDS.md) §2.13, evidence
[M6_VALIDATION.txt](M6_VALIDATION.txt) §18):**
- Device-coherent router polling: marker (`write_value`, monotonic seq) after the
  router copy in `append_pre_attn`, into `DEVICE_COHERENT_AMD` host-visible
  memory; `wait_marker` / `submit_poll_wait` in inferdna2-vulkan spin then wait/reset
  fence; used in decode layer 0, overlap E1 next-router, non-overlap branch;
  `INF_MOE_POLL=0` / unsupported → fence; profilers keep fence. Idle M0 fence
  104.7 µs vs poll 71.8 µs/layer (5.03 vs 3.45 ms/token).
- Measured: p8 **42.8 ms/tok (23.4 t/s)** vs 43.4 (23.0) off (+1.4 %), ids
  identical, prefill 1735.5 ms (125.0); prompt B prefill 718 ms (18.1), 32-gen
  **51.2 ms (19.5 t/s)** vs 52.2 (19.1) off; p2 run 49.4–49.6 vs 50.2; bench p2/p4
  gen 20.26/20.47, 23.38/22.83 t/s; p16 44.6 ms (22.4); dense 4.4 ms (228 t/s).
- **Baseline correction:** pre-round-10 vs-llama prefill ratios used default-mmap
  prompt eval (~4.8–5.0 s lazy first-touch inside the timer). Eager `-lm none`
  idle-window llama prefill 31.90 / 54.49 / 95.34 / 166.93 tok/s → ours 57.5–62.4
  / 89.4 / 125.0 / 163.2 = **1.8–2.0× / 1.64× / 1.31× / 0.98×**; decode llama
  9.25 / 9.08 / 7.89 / 7.99 → ours **2.2× / 2.6× / 3.0× / 2.8×**.
- Next: long-chunk prefill compute (parity at p16), post-marker fence wait,
  residual DMA/prefetch, speculation, bench matrix, IQ3_XXS feature round.

**Round 11 (done; [M6_RESULTS.md](M6_ROUNDS.md) §2.14, evidence
[M6_VALIDATION.txt](M6_VALIDATION.txt) §19):**
- 16-token grouped FFN tiles `moe_group_gemm_q4k_16t` / `q6k_16t`: 16 tokens × 32
  outputs/WG, 128 threads, 4 tokens/thread, 16 KB X LDS, 8 FMA per qb byte with
  2 dequant values (0.125 W/FMA, 0.25 dequant/FMA vs 0.25/0.5 in the 8-token
  tile); same per-token FMA order → bitwise equal. Used for groups count ≥12
  (`INF_MOE_GROUP16_MIN`, `INF_MOE_GROUP16_Q6K`, `INF_MOE_GROUP16_Q6_MIN`);
  per-projection grid `gy_gu`/`gy_dn` (8t down with 16t grid bug caught and fixed
  via warm-cache stat mismatch).
- Prefill: p16 2653 → **2507 ms (172.7 t/s, −5.5 %)**, p8 1736 → **1690 ms
  (128.4, −2.7 %)**, p4 ~1219 → 1202–1214, p2 unchanged (955/879); decode
  unchanged (p8 42.8 ms/23.4 t/s, p16 44.7–44.9/22.4); ids + bench stats identical
  (hit 77.0 %, 23524.9 MB). Prompt B 719 ms / 19.5 t/s.
- Eager `-lm none` llama same window 31.51/55.10/95.50/166.99 → ours 1.8–2.0× /
  1.65× / 1.34× / **1.03×** (ahead at all four); decode 2.2–3.0×.
- Next: attention prefill (~0.8 s of p16: norm+qkv 296, attn 242, o+add 224 ms),
  further FFN variants, post-marker fence wait, residual DMA/prefetch,
  speculation, bench matrix, IQ3_XXS feature round.

**Round 12 (done; [M6_RESULTS.md](M6_ROUNDS.md) §2.15, evidence
[M6_VALIDATION.txt](M6_VALIDATION.txt) §20):**
- GQA-shared q8 prefill attention `attn_prefill_gqa_q8.comp`: one WG per (token,
  kv head, 4 q-heads), K/V loaded+unpacked once per pos and shared by 4 heads,
  q hoisted to registers, explicit acc[4][4], head_dim 128; grid.x = kv-head
  groups (8 vs 32); `INF_MOE_ATTN_GQA=0` disables; q8+hd128 only.
- attn_prefill 242 → ~97 ms p16 (~39 → ~9.8 GB KV traffic), 66 → ~40 ms p8.
  p16 prefill 2507 → **2337–2343 ms (184.8–185.3 t/s, −6.6 %)**; p8 1690 →
  **1641–1684 ms (128.9–132.2)**; p4 1194–1211, p2 951/869; decode unchanged;
  ids identical; warm stats 0.2 % shift (FP reassociation, documented).
- Eager `-lm none` llama same window 31.62/54.57/95.13/166.29 → ours
  **1.83–2.0× / 1.65–1.67× / 1.36–1.39× / 1.11–1.12×**; decode 2.3–3.0×.
- Next: projection GEMMs (qkv 296 + o+add 224 ms), further FFN variants,
  GQA-8/2-token attention, q4/f16 GQA, post-marker fence wait, residual
  DMA/prefetch, speculation, bench matrix, IQ3_XXS feature round.

**Round 13 (done; [M6_RESULTS.md](M6_ROUNDS.md) §2.16, evidence
[M6_VALIDATION.txt](M6_VALIDATION.txt) §21):**
- 16×64 Q4_K projection tile `gemm_q4_k_n64.comp`: 16 tokens × 64 outputs/WG,
  128 threads, 4 tokens × 2 rows/thread, same 16 KB X LDS staging; 16 FMA per
  qb byte with 2 W bytes (0.125/FMA) and 4 dequant (0.25/FMA), 8 X LDS (0.5).
  Same accumulation order → bitwise identical (warm stats 76.9 % / 23 617.5 MB
  exact; ids unchanged). `dispatch_gemm` picks it for Q4_K when `INF_GEMM64` on
  (default; `=0` restores 16×32); q6_k stays 16×32.
- Prefill: p16 2337–2343 → **2229–2231 ms (194.1–194.3 t/s, −4.7 %)**; p8
  1641–1684 → **1593–1595 ms (136.0–136.2, −3.5 %)**; p4 1169/1179; p2 940/859;
  decode unchanged (p8 42.8–43.1, p16 44.8–45.1 ms); prompt B 721.6 ms / 19.4
  t/s; dense ids same.
- Eager `-lm none` llama same window 31.86/54.23/94.89/166.04 → ours
  **1.84–2.0× / 1.70–1.72× / 1.43× / 1.17×**; decode 2.3–3.0×.
- Next: 16×64 Q6_K projection tile (v/dense), further FFN variants (8 tokens/
  thread, 4-row tail, int8-dot4), GQA-8/2-token attention, q4/f16 GQA,
  post-marker fence wait, residual DMA/prefetch, speculation, bench matrix,
  IQ3_XXS feature round.

**Round 14 (done; [M6_RESULTS.md](M6_ROUNDS.md) §2.17, evidence
[M6_VALIDATION.txt](M6_VALIDATION.txt) §22):**
- 16×64 Q4_K grouped FFN tile `moe_group_gemm_q4k_n64.comp` (16 tokens × 64
  outputs/WG, 4 tokens × 2 rows/thread; per qb byte 16 FMA, 2 W bytes (0.125),
  4 dequant (0.25), 8 X LDS (0.5/FMA vs 1.0 in 16t); bitwise identical; Q4_K
  gate/up big groups; `INF_MOE_GROUP_N64=0` disables).
- Prefill: p16 2226.8 → **2178.2 ms (198.8 t/s, −2.2 %)**; p8 1592.4 → **1577.0
  ms (137.6, −1.0 %)**; p2/p4 unchanged (944/862, 1174/1184 ms); decode unchanged
  (p8 42.9, p16 44.5 ms); ids + warm stats identical.
- Eager `-lm none` llama 31.86/54.23/94.89/166.04 → ours **1.83–2.0× / 1.70–1.71×
  / 1.45× / 1.20×**; decode 2.3–3.0×.
- Next: 16×64 Q6_K grouped down + projection tiles, further FFN variants,
  GQA-8/2-token attention, q4/f16 GQA, decode double-buffer sync, residual
  DMA/prefetch, bench matrix, IQ3_XXS feature round.

**Round 15 (done; [M6_RESULTS.md](M6_ROUNDS.md) §2.18, evidence
[M6_VALIDATION.txt](M6_VALIDATION.txt) §23):**
- Expert-cache default **4608 → 5632 MiB** (36–37 slots/layer on this card,
  auto-fit; 6144 same 37; was 32 slots): p8 prefill 1578 → **1514 ms (143.3
  t/s)**, decode 42.8 → **38.1 ms (26.2 t/s)**, hit 52.8 %, 6569 MB; p16 prefill
  2178 → **2132 ms (203 t/s)**, decode 44.6 → **40.1 ms (25.0 t/s)**, hit 45.6 %,
  6610 MB; p4 1169 → 1115 ms / 25.9 t/s; p2 bench gen **22.1–22.9 t/s**, prefill
  899/807 ms; overall bench gen 21.45 → **23.92 t/s**; prompt B 641 ms / 21.4 t/s;
  bytes p8 7335→6569, p16 7220→6610, p4 6830→6047, p2 751/664→678/569 MB/tok.
- Q6 16×64 grouped tile negative (+5.0 % p16, +3.5 % p8; 32 acc) → opt-in only
  `INF_MOE_GROUP_Q6_N64=1`. Chunk 384 worse on p16 (2614 ms / 9445 MB) → keep
  512. 128K q4 auto-fit 18 slots; prompt 1094 ms (50.3 t/s), decode 60.1 ms
  (16.6 t/s; earlier window 47.5 ms / 21.1 t/s).
- Eager `-lm none` llama same window 31.71/54.93/95.49/166.78 prefill, decode
  8.91/8.98/7.97/7.97 → ours **1.93–2.15× / 1.77–1.78× / 1.50× / 1.22×** prefill,
  **2.5–2.6× / 2.8–2.9× / 3.3× / 3.1×** decode.
- Next: `inferdna2 bench` synthetic length/depth matrix + medians; decode double-buffer
  sync; residual missed-expert DMA/prefetch; FFN variants; IQ3_XXS feature round.

**Round 16 (done; optimization pass complete — [M6_RESULTS.md](M6_ROUNDS.md)
§2.19, evidence [M6_VALIDATION.txt](M6_VALIDATION.txt) §24):**
- Cold fresh-process length matrix (p2 ×2/4/8/16 = 108/216/432/864 tokens),
  eager `-lm none` llama fresh each, same window: ours prefill **93.0 / 141.0 /
  201.9 / 217.0 t/s**, decode **24.7 / 26.3 / 26.8 / 25.8 t/s** (40.5 / 38.1 /
  37.4 / 38.8 ms/tok); llama 54.62 / 95.67 / 168.15 / 150.51 prefill, 9.33 /
  9.54 / 8.94 / 7.25 decode → **1.70× / 1.47× / 1.20× / 1.44×** prefill,
  **2.65× / 2.76× / 3.00× / 3.56×** decode; ids identical at all lengths.
- Decode sync headroom p8: default 37.4 ms/tok vs poll off 38.1 / overlap off
  38.1 / both off 38.6 (~0.7 ms each; fence double-buffer <1 ms) → low return.
- IQ3_XXS scoping: models in `S:\qwen4` are `qwen35moe` / `ernie4_5-moe` / split
  GGUF with 8–10 quant types (IQ3_XXS 98 B/256 confirmed) → deferred future
  feature; needs grids/sign tables, IQ3_XXS+IQ2_S/IQ4_XS/IQ4_NL/Q3_K kernels and
  new architectures.
- **Stop:** returns diminished (round 14 −2 %, sync <1 ms, q6 16×64 +3.5–5 %,
  chunk 384 negative, IQ3_XXS out of scope); remaining optional levers in
  M6_RESULTS §5. Pass complete.

**Round 17 (done; pass resumed — [M6_RESULTS.md](M6_ROUNDS.md) §2.20, evidence
[M6_VALIDATION.txt](M6_VALIDATION.txt) §25):**
- Diagnostic: FFN GEMVs ~4.5 ms/tok of 38 (temporary skip-dispatch, removed);
  host ~0.3 ms/tok; long-gen decode is **expert-miss upload bound over PCIe
  (~6.9 GB/s)**.
- Hot-protect cap: 
esolve_and_stage protected all 37 slots → every miss
  evicted hot. Default now max(2, slots/8) = 4 protected + dynamic pool
  (INF_MOE_PROTECT overrides). p8 64-gen 50.8 → **44.6 ms (22.4 t/s)**,
  upload 16 312 → 13 664 MB; p2 64-gen 56.2 → **46.5 ms (21.5 t/s)**, upload
  17 456 → 13 276 MB; p8 8-gen 37.6 ms/26.6 t/s; bench overall gen 23.92 →
  **24.85 t/s**; prompt B 32-gen 21.4 → **23.1 t/s** (prefill 650→699); 128K q4
  unchanged 73–74 ms/tok.
- moe_down_accum_q6k_2r.comp (2 rows/WG, 24/32 lanes vs 12/32): ~1.5 % at
  64-gen, neutral short; kept on (INF_MOE_DOWN2R=0 off).
- llama eager -n 64 same window 63.3–63.6 ms/tok (15.7–15.8 t/s) → ours
  **1.36× / 1.42×**; equal -n 8 ratios 2.5–3.3×.
- Next: further decode miss-cost reduction (value/rank-aware pool eviction,
  next-layer miss prefetch, fewer bytes/miss); kernel tails; IQ3_XXS deferred;
  q4 quality.

**Rounds 18-20 (done; [M6_RESULTS.md](M6_ROUNDS.md) §2.21-§2.23, evidence
[M6_VALIDATION.txt](M6_VALIDATION.txt) §26-§28):**
- R18: preload tick reversal (44.6→46.1 ms p8 64-gen) / fewer preloaded experts
  (p8 prompt+gen 4484→4632–4855 ms) negative → reverted; decode breakdown:
  FFN GEMVs 4.4, qkv 8.8, head 3.0 ms of 37.2; host ~0.3.
- R19: 4-row/WG Q4_K GEMV (gemv_q4_k_r4, gemv_add_q4k_r4; bitwise identical;
  INF_GEMV_R4=0 off): p8 64-gen 44.1→43.7 ms, prompt B 42.7→42.0, p16 39.2→38.8.
- R20: word-load qs + 3-word scale/min extraction in gemm_q4_k_n64,
  moe_group_gemm_q4k_16t/n64, moe_group_gemm_q6k_16t, moe_gate_up_silu_q4k
  (bitwise identical; 8–16× fewer weight-load instructions): p16 prefill
  **1841 ms (235.2 t/s, −13.2 %)**, p8 **1375 ms (157.8)**, p4 1022 ms (106.9),
  p2 850/755 ms (64.7/72.8); p8 8-gen decode 35.9 ms; prompt B 676.5 ms / 24.0
  t/s; 64-gen p2 22.3 / p8 23.4 t/s; cold matrix 108/216/432/864: 98.4/154.4/
  232.3/256.3 t/s prefill, decode 25.8/27.6/28.2/27.3; eager llama same window
  31.90/54.73/97.80/171.16 → **2.03–2.28× / 1.95× / 1.61× / 1.37×** prefill,
  decode **2.5–3.1×** (8-gen).
- Next: small-group 8-token fallbacks (still byte-load qs), q6 GEMV scale words
  + lm_head multi-row, decode miss-cost reduction, attention/FFN tails, IQ3_XXS
  deferred, q4 quality.

**Round 21 (done; optimization pass complete — [M6_RESULTS.md](M6_ROUNDS.md)
§2.24, evidence [M6_VALIDATION.txt](M6_VALIDATION.txt) §29):**
- 8-token grouped fallbacks (moe_group_gemm_q4k/q6k, count <12) word-load qs +
  3-word scales; ids identical; warm stats shift <=0.05% (FMA contraction).
- p2 prefill **831/718 ms (66.2/76.6 t/s)**, p4 **993/996 ms (109.6-109.8)**,
  p8 **1364 ms (159.1)**, p16 **1832 ms (236.4)**; bench overall prefill **92.7
  t/s**, gen 26.31 t/s; prompt B 676.5 ms / **24.2 t/s**; dense 17.4/4.2 ms.
- Final vs eager llama same window: prefill **2.08-2.40x / 2.00-2.01x / 1.63x /
  1.38x**, decode **2.5-3.1x** (8-gen), ~1.4-1.5x (64-gen); cold matrix
  98.4/154.4/232.3/256.3 t/s.
- Round-21 gains small (+2-5% p2/p4, <1% p8/p16) -> stop. Future levers: q6
  GEMV scales + multi-row lm_head, decode miss policy/prefetch, GQA-8 / qkv-o
  fusion, speculative n-gram, q4 quality; IQ3_XXS deferred (non-Qwen3 arch).

**Round 22 (done; IQ3_XXS family: [M6_RESULTS.md](M6_ROUNDS.md) §2.26,
[M6_VALIDATION.txt](M6_VALIDATION.txt) §30):**
- Tables crates/inferdna2-gguf/src/iq_tables.rs from ggml-common.h; IQ3_XXS/IQ3_S/
  IQ2_S + Q5_K/Q8_0 kernels: dense dequant/GEMV/GEMM, MoE fused gate/up/down,
  grouped prefill via reused gemm_iq; tables appended to weights/resident/slot
  buffers (	ab push); loader accepts new types.
- 0.6B IQ3_XXS ids exact vs llama (--kv f16): 5.6× prefill, 1.17× decode.
- 30B-A3B IQ3_XXS (bartowski 11.65 GB) ids exact on "The capital..." and
  p2/p4/p8/p16; vs eager llama same window: prefill 4.56×/3.70×/3.35×/2.82×,
  8-gen decode 5.2–5.8×, 64-gen 30.3/32.2 t/s vs 8.59/8.61 (llama partly CPU).
  vs our Q4_K_M: prefill slower (1248 vs ~850 ms p2; byte-load kernels),
  64-gen decode faster (30–32 vs 22–23 t/s; 1.79 MiB slots, 46/layer auto-fit).
- Next: word/n64 IQ prefill kernels, calibrate IQ profiles, other IQ types;
  local S:\qwen4 models need qwen35moe/ernie4_5-moe architectures.

**Round 23 (done; IQ prefill/profile pass + ERNIE-4.5-MoE: [M6_RESULTS.md](M6_ROUNDS.md) §2.27,
[M6_VALIDATION.txt](M6_VALIDATION.txt) §31):**
- IQ prefill: 16×64 word-load IQ GEMMs (`gemm_iq_n64` + specialized
  IQ3_XXS/IQ3_S/IQ2_S), `gemm_q5k_n64`, `gemm_q8_0_n64`, `gemm_iq4xs_n64`,
  `gemm_iq4nl_n64`; n64 default for IQ; sequential grouped IQ path fixed;
  calibrated IQ3_XXS profile (8 prompts, 47,232 selections, 5 s).
- 30B IQ3_XXS p2/p8/p16 prefill **785/1367/2106 ms (70.1/158.7/205.6 t/s)**
  (was 1248/2236/3423; ids unchanged), 64-gen p2/p8 26.7/28.0 t/s (37.5/35.7
  ms); same-window llama p2 64-gen 4532 + 8307 ms (7.58 t/s) → 5.65×/3.52×;
  prefill now at/above Q4_K_M in the same window.
- ERNIE-4.5-MoE (`ernie4_5-moe`, 8.89 GB, IQ3_XXS): IQ4_XS (136 B/256) + IQ4_NL
  (18 B/32) kernels/tables, NORM RoPE, dense layer 0 IQ4_XS, 27 MoE layers
  (64 experts top-6, router `exp_probs_b` bias, shared expert n_ff=3072, tied
  Q6_K output), SentencePiece tokenizer + ERNIE chat template. Deterministic
  greedy prompts match llama token-for-token (token + grouped paths); chat
  prompt 38 tokens 128-gen 895 ms prefill (42.4 t/s) + 6844 ms (18.7 t/s, 53.5
  ms) vs llama 7.21/7.67 t/s (**5.9×/2.44×**, ctx 4096 + profile).
- Fixed IQ4_NL row stride in gemv_iq (`(in_dim>>5)*18`); layer-1 CPU reference
  confirms IQ3_S gate/up + IQ4_XS down. Next: `qwen35moe`/Qwen4 split/Muse,
  other IQ recipes, decode expert-miss prefetch/capacity.

Priority-ordered candidates, each gated by telemetry/measurement:
1. int8-dot4 prefill GEMM path (activations int8; weights dequant to packed int8) —
   target 1.5–2× prefill compute; validate parity.
2. Flash-attention tuning (tiles, split-K factor, GQA reuse), KV read bandwidth.
3. Prefetch policy tuning by profile: confidence-gated temporal prefetch, hot-set
   online adaptation.
4. SealKV formats `seal3` and `seal2`: sealed-block trellis quantizer + fused
   dequant-attention; validate KL/top-1 vs q8 and measure 128K memory/speed.
5. **Cold-expert CPU fallback experiment** (ADR-2): benchmark computing selected
   experts not in cache on the Ryzen 5700X (AVX2/AVX-512? Zen3 has AVX2) concurrently
   with GPU work, and/or the hybrid policy; decide whether to keep pure-GPU default.
6. Continuous batching (multiple sequences through the same expert cache, paged KV).
7. Prompt/prefix cache (KV block reuse), draft-free prompt recall.
8. Speculative decoding / MTP (only if a target model has a compatible head).
9. Grammar/JSON constrained output (XGrammar-style or a small logit-mask engine).
10. Add precision formats and extra quant types (IQ2_XXS, IQ1_S, Q3_K, IQ3_M, Q5_K_XL, etc.) for the
    common dynamic GGUFs; multi-shard convenience.
11. **IQ3_XXS feature round** (user-requested, handy for 35B-class models such as
    Qwen4-35B-A3B, which llama.cpp/tandem serve as IQ3_XXS): add the ggml IQ3_XXS
    block type (256-weight block with `iq3xxs_grid[256]`-style codebook + sign
    masks/scales), loader + f32 CPU dequant, and kernels across dense GEMV/GEMM,
    grouped MoE prefill, decode GEMV/add/gate-up/down, embedding/lm_head plus
    quantized-KV/attention unchanged. Test both regimes: fewer bytes (3.06 bpw vs
    4.5) should help upload/stream-bound prefill and decode; codebook lookup ALU
    may slow compute-bound long prefill. Verify 256-expert routing/first-class
    grouping (structurally generic but untested) and note 34.7 GiB model vs
    8 GiB VRAM / 47 GiB RAM constraints; report prefill/decode vs llama.cpp and
    tandem (with/without MTP) separately.

## Validation methodology (continuous)

- **Unit tests:** GGUF parser fields; dequant block outputs vs CPU reference; GEMV
  vs CPU for small matrices; attention vs reference; tokenizer vectors; KV quant
  round-trip; slot cache invariants (no double allocation; no evict-in-use).
- **Numerical parity:** deterministic teacher-forced runs; compare top-1 token
  agreement, top-5 overlap, mean |Δlogprob|, KLD, and corpus perplexity ratio against
  llama.cpp on the same GGUF and prompts (targets in REQUIREMENTS §8). Record the
  exact llama.cpp build and flags. Until llama.cpp is installed on the dev box, M1
  validates dense models against `scripts/qwen3_ref.py` (independent `gguf` +
  numpy forward, exact top-5/ids within fp32 accumulation) and the tokenizer against
  HF `tokenizer.json`; llama.cpp remains the acceptance oracle for M3+.
- **Performance harness:** fixed prompts, greedy, single stream; report prefill tok/s
  (pp512/4096/16384), decode tok/s after 4K (warm, steady state), peak VRAM, hit
  rate, bytes/token, PCIe GB/s, stall ms; repeat ≥3 runs and show spread.
- **Regression gate:** any kernel/quant change must pass parity and not lower decode
  tok/s by >3 % on the reference measurement.
- **Cross-check on the real XT:** the dev 6600M is same `gfx1032`; re-run the bench
  and CU-count/IC-dependent tuning on the XT when available.

## Risk register

| # | Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|---|
| R1 | Expert routing skew is low → hit rate < 40 % → decode < 12 tok/s | Medium | High | Measure skew in M0/M3; calibrate hot set; if still low, run the CPU cold-expert experiment (M6 #5) and present evidence for a hybrid default. |
| R2 | PCIe x8 4.0 bandwidth lower than expected (< 8 GB/s) or Windows driver throttles transfers | Low–Med | High | M0 measurement; coalesce copies, use external host memory, multi-slot ring; adjust targets. |
| R3 | Per-layer host round-trip > 0.2 ms → > 10 ms/token overhead | Medium | Medium | M0 measures both mechanisms; coherent-memory polling; if needed, batch two-stage submits or optimistic + replay. |
| R4 | 32 KB LDS limits flash-attn/GEMM tiles | Known | Medium | Small tiles (32–64 tokens), use registers for Q; opt-in 48 KB override test after parity. |
| R5 | AMD Windows driver quirks (pipeline cache, 32 KB report, no coop matrix, external memory host unsupported) | Medium | Medium | M0 spike; features queried and hard-fail with clear messages; keep fallbacks (staging ring, tiled attention, fp16 GEMM). |
| R6 | 128K KV still too large at q4 (3.4 GiB) shrinking expert cache | Known | Medium | Default 16K; 128K mode documented with q4/seal3/seal2; SealKV R&D; user chooses context vs cache. |
| R7 | Prefill compute-bound below target | Medium | Low–Med | Tiled fp16 first; int8-dot4 GEMM; larger chunks; overlap uploads. |
| R8 | GGUF/model variant surprises (dynamic quants, sharded files, per-tensor quant mixes) | Medium | Medium | Quant-type dispatch per tensor; arena handles arbitrary layouts; reject unknown types clearly; test several real GGUFs. |
| R9 | Driver TDR/watchdog during long prefill/attention | Low–Med | Medium | Chunked prefill; attention budget; configurable submit slicing (prior-art lesson from RustingStrata). |
| R10 | Tokenizer/chat-template mismatch | Low | Low | BPE parity tests; render from GGUF template; compare with llama.cpp outputs. |
| R11 | Scope creep (batching, grammar, speculative, extra models) before core works | Medium | Medium | Milestone gates: decode parity + throughput in M3 before any stretch work. |

## Definition of done for v1

- Single-command `inferdna2 serve` on Windows/Adrenalin, RX 6600 XT-class GPU, loads
  Qwen3-30B-A3B Q4_K_M GGUF, streams OpenAI-compatible chat replies at 16K context.
- Meets REQUIREMENTS §8 minimums (revised after M0): decode ≥ 8 tok/s (target
  10–15 tok/s), prefill ≥ 400 tok/s (target 600–900), ≤ 7.4 GiB VRAM, ≥ 95 % top-1
  parity, 128K mode runs with `q4` KV.
- `inferdna2 bench` and `inferdna2 calibrate` reproduce the numbers on a fresh machine; docs explain
  flags and the hardware budget; licence/attribution files present.

## Immediate next actions — optimization pass (in order)

Rounds 1–23 are done (grouped MoE prefill + hot preload; prompt-prefix KV cache;
dense/attention GEMM rewrite + 2×2; FFN 2-token broadcast; transfer-queue DMA
overlap; cached-first; decode overlap; cache 4608 / chunk 512; decode
weight-streaming load optimization incl. q6_k word-load reuse; value-based
post-prefill cache residency; device-coherent router polling; 16-token grouped
FFN tiles; GQA-shared q8 prefill attention; 16×64 Q4_K projection tile; 16×64
Q4_K grouped FFN tile; expert-cache default 5632 MiB; cold length matrix; round 22 IQ3_XXS family; round 23 IQ prefill/profile + ERNIE-4.5-MoE/IQ4_XS/IQ4_NL/SPM; see M6_RESULTS). Baseline
rule: compare prefill against llama.cpp
**eager `-lm none`** (weights preloaded before the timer, like us); default-mmap
prompt eval includes ~4.8–5.0 s lazy first-touch and is one-shot CLI behavior
only. Remaining:

1. **Long-chunk prefill: FFN + Q6 projections** (round 14: p16 1.20× eager
   llama, p8 1.45×; projections ~0.56 s, FFN ~1.30–1.42 s): 16×64 **Q6_K**
   grouped down tile (e.g. 2 tokens × 2 rows × 4 streams = 16 acc) and 16×64
   Q6_K projection tile (v/dense), 8 tokens/thread q4 gate/up with 2×K staging,
   4-row tail for small groups, int8-dot4 if unpack amortizes, GQA-8/2-token
   attention, q4/f16 GQA, qkv/o fusion, chunk sweep 384/512/640.
2. **Decode** (42.8–49.4 ms/tok; 20.2–23.4 t/s; compute + sync + residual DMA):
   - post-marker fence wait: double-buffer E1/attn commands/fences so the marker
     poll alone gates the next layer (poll floor 71.8 µs vs fence 104.7 µs/layer;
     ~1–1.5 ms/tok left); fuse norms/scales; GQA KV sharing at depth;
     coalesced-lane GEMV test;
   - residual missed-expert DMA on cold prompts: prefetch next-layer hot misses,
     larger cache when idle; warm-run decode fixed by the round-9 value-based
     policy (run 1 now matches run 0);
   - speculative n-gram prompt lookup (amortizes expert DMA over draft tokens):
     draft from repeated n-grams, verify batch through grouped path (per-position
     logits; KV rollback = `set_pos` + truncate `kv_tokens`), greedy-only first,
     reported separately (Gufo rule), adaptive draft length; note grouped verify
     pads groups to 8 tokens, so measure acceptance/DMA trade before committing;
   - smaller: q6_k word loads in the Q6_K gate/up kernels (other quants), 3-way
     copy/compute split; fuse qkv or norm dispatches.
3. **Cold-expert bytes / cache retention** (short/medium prefill upload-bandwidth-
   bound: p8 1.69 s = ~0.33 s attention + ~1.36 s FFN/DMA pipeline, DMA ≈ 1.04 s;
   p4 1.20 s; p2 0.88–0.96 s; 4608 MiB default → 31–32 slots/layer):
   - when the GPU is idle, test `--expert-cache-mib 5120` (33–34 slots; auto-fit
     fallback) and measure hit/bytes;
   - confidence-gated prefetch for the next chunk / next layer's hot set from the
     profile; 128K q4 tight-slot behaviour.
4. **`inferdna2 bench` upgrades + idle re-baseline**: synthetic prompt lengths
   (`--n-prompt`), depth (`--n-depth`), medians; clean idle re-baseline + llama.cpp
   matrix (numbers so far while GW2 shared the GPU; upload 6.91 GB/s).
5. **Expert cache tuning**: calibrate/preload on tighter caches (128K/8–16 slots,
   small `--expert-cache-mib`); prefetch policy; online adaptation; CPU cold-expert
   experiment if hit rate stays low.
6. **YaRN long-context parity**: long-prompt teacher-forced/top-1 comparison against
   llama.cpp under YaRN; settle correction-range/attention-factor convention;
   long-position 128K decode timing.
7. `q4` KV quality: KIVI-style per-channel keys / per-token values, or seal3/seal2
   (M6 #4); compare top-1 agreement vs q8 on the 30B prompt set.
8. Server/chat polish: prefix-cache done in round 2; remaining keep-alive,
   disconnect cancellation, multi-slot prefix cache for concurrent chats; optional
   axum/tokio migration if needed.
9. Stretch (M6 #6–#10): continuous batching, MTP/DFlash-style speculative decoding
   (draft model; Qwen3-30B has no MTP head), grammar/JSON constrained decoding,
   extra quant types, multi-shard, CPU cold-expert backend benchmark.

**Round 24 (spec v1 + spikes; see M6_RESULTS §2.28/§3.5, m6_validation round 24).** Speculative decoding v1 (prompt-lookup + dense draft) implemented and greedy-exact but slower than baseline with the current batched-prefill/grouped verifier (30B IQ draft k=4 13.8 vs 30.7 t/s; dense 0.6B prompt lookup 92.0 vs 146.2 t/s; ERNIE 11.7 vs 25.4 t/s) -> opt-in default off; next lever is a decode-shaped/fused small-m verifier or MTP/DFlash. CPU expert GEMV spike: AVX2 Q4_K one-thread 1.5x slower than 6.9 GB/s upload; batched 16/8 experts with 4-8 amortized threads 0.36-0.44x upload -> CPU-share positive only with a persistent multi-thread pool; not wired (needs IQ/Q6_K CPU kernels + exposed-stall measurement). Bench matrix/hygiene added (§3.5). Next: CPU-share persistent pool + measurement, then qwen35moe/MTP and qwen4exp/split-GGUF.

**Round 25 (CPU-share; see M6_RESULTS §2.29, m6_validation round 25).** `--cpu-share <threads>` CPU-share of missed experts on Q4_K/Q6_K layers (AVX2 kernels + persistent pool, row-split tasks, ffn-norm host copy, `resolve_and_stage_ex`, async GPU FFN + CPU pool + h-float add, auto-disable on IQ/ERNIE). Qwen3-30B Q4_K_M p2 ctx4096 q8 24 slots 64-gen: **91.6 -> 62.7 ms/tok (1.46x)**, upload -22.5 %, ids identical; default min2/max1 policy (all-miss slower). Next: IQ3_XXS/IQ3_S/IQ4_XS CPU kernels + ERNIE CPU-share, reduce pool dispatch overhead; then qwen35moe/MTP + qwen4exp/split-GGUF.

**Round 26 (prep + diagnosis; see M6_RESULTS §2.30).** qwen35/qwen4 pre-tokenizer + ids verified vs llama-tokenize; inferdna2 gguf byte sizes for IQ2_XXS/IQ2_XS/IQ1_S/IQ1_M; architecture scoping for qwen35 dense, qwen35moe, qwen4exp split; ERNIE IQ CPU kernels validated per type, IQ4_XS mirrors GPU down-kernel formula (reference mismatch open), ERNIE CPU-share stays off (scalar 12 ms/expert). Next: qwen35 (dense 4B) hybrid Gated DeltaNet + full-attention + MTP engine -> qwen35moe (IQ2_S MoE); then qwen4exp/split-GGUF; IQ4_XS GPU formula check + AVX2 IQ kernels optional.

**Round 27 (correctness fix; see M6_RESULTS §2.31).** IQ4_XS `scales_l` bug fixed in both GPU IQ4_XS kernels (decode down + grouped prefill) and CPU kernel; ERNIE p2 16-gen now matches llama exactly; numeric/code prompts match; token/grouped paths agree; CPU IQ subsets reproduce fixed baseline; ERNIE CPU-share still off (scalar slow). Round-23 ERNIE exact-match claim for first-president superseded (branch-sensitive). Next: qwen35 dense hybrid engine -> qwen35moe; qwen4exp/split-GGUF later.

**Round 28 (hybrid architecture bring-up; see M6_RESULTS §2.32).** `inferdna2-qwen35-ref` CPU reference for Qwen3.5-4B validated exactly against llama (8-gen ids + top logprobs); fixed `inferdna2-gguf` Q6_K dequant second-half scales bug with unit test. Next: Vulkan `qwen35` hybrid engine (Gated DeltaNet conv/delta-state/gated-norm + full attention head_dim 256/partial RoPE/gate + MTP), then qwen35moe (IQ2_S MoE, shared expert).

**Round 29 (rename; see M6_RESULTS §2.33).** `inf` → `inferdna2`: CLI binary `inferdna2`, crates `inferdna2-*`, qwen35 ref `inferdna2-qwen35-ref`, legacy `INF_*` env vars retained, `crates/inf-gguf` dir kept. Smoke tests pass. Next: Vulkan qwen35 hybrid engine (Gated DeltaNet + full attention head_dim 256/partial RoPE/gate + MTP) then qwen35moe (IQ2_S MoE + shared expert); qwen4exp/split-GGUF later.

**Round 30 (qwen35 CPU backend; see M6_RESULTS §2.34).** `Qwen35Cpu` in inferdna2-engine; `Runner::Qwen35Cpu`; Session selects it for arch qwen35; run/chat/bench/serve work on Qwen3.5-4B at ~2.4 s/token (f32 weights/state; ~16 GiB RAM; `--spec` rejected; MTP skipped); exact llama ids preserved. Next: Vulkan qwen35 hybrid engine (Gated DeltaNet conv/delta-state/gated-norm + full attention head_dim 256/partial RoPE/sigmoid gate + MTP) then qwen35moe (IQ2_S MoE, shared Q6_K, Q3_K/Q8_0 MTP block).

**Round 31 (qwen35 Vulkan hybrid engine; see M6_RESULTS §2.35).** `Qwen35Engine` + 7 q35 shaders; full attention every 4th + Gated DeltaNet; f32 KV/state; token-by-token; default for qwen35 (`INF_QWEN35_CPU=1` fallback); Qwen3.5-4B 30.1 ms/token gen, 31.8 tok/s prompt; exact 8-gen vs llama/CPU; CPU==Vulkan 12-gen + second prompt. Next: qwen35moe (IQ2_S MoE + shared Q6_K + MTP/Q3_K/Q8_0) and qwen35 grouped prefill/attention optimization; qwen4exp/split-GGUF later.

**Round 32 (qwen35moe Vulkan engine; see M6_RESULTS §2.36).** `Qwen35MoeEngine` (40 main layers GDN/full-attn, 256 experts top-8 IQ2_S/IQ3_XXS/IQ4_XS + gated shared Q6_K/Q8_0); mmap+resident 2036MiB+per-layer expert slot; token-by-token; 16-gen and p2 exact vs llama; 110–135 ms/token; MTP skipped. Next: expert cache/overlap or grouped prefill for qwen35moe, MTP blk.40/draft, qwen4exp/split-GGUF; optional spec rejection sampling/draft calibration, ERNIE/IQ CPU-share AVX2.

**Round 33 (qwen35moe LRU expert cache; see M6_RESULTS §2.37).** `INF_Q35MOE_CACHE_MB` default 3072 (65 slots/layer); misses-only upload; 16-gen 2159.7→1371.1 ms (1.57x; 11.7 tok/s), ids exact. Next: MTP blk.40/draft, qwen4exp/split-GGUF; optional overlap/grouped prefill, spec rejection/draft calibration, ERNIE/IQ CPU-share.

**Round 34 (qwen35moe one-submit pipeline; see M6_RESULTS §2.38).** 41 submits/token; table-only cache init (total 16-gen 5.43s); 16-gen 1328.0ms/12.0 t/s (1.63x no-cache); p2 prompt 4500.6ms (1.67x), gen 463.9ms/17.2 t/s (1.89x); ids exact. Next: MTP blk.40/draft or qwen4exp + split-GGUF; optional overlap/grouped prefill, prompt-prefix rollback, spec rejection/draft calibration, ERNIE/IQ CPU-share.

**Round 35 (hybrid state-snapshot prompt reuse; see M6_RESULTS §2.39).** Runner snapshot/restore for qwen35/qwen35moe (used KV + conv + delta state, Q35S format); Session saves after generate, restores on exact prefix-position match. Serve: 12 cached tokens → prompt 34 ms vs 158 ms (dense), 68 ms vs 808 ms (moe); outputs identical. Next: MTP blk.40/draft or qwen4exp + split-GGUF; optional qwen35moe copy/compute overlap, grouped prefill, spec rejection/draft calibration, ERNIE/IQ CPU-share.

**Round 36 (qwen35moe cache 4096 + real chat template; see M6_RESULTS §2.40).** Default 4096 MiB (87 slots/layer) with alloc-halving fallback; p2 gen 426.2 ms / 18.8 tok/s; generic `ident.startswith/endswith` template rewrite makes qwen35moe render real 192-token template ("Hi. What do you need?"). Next: MTP blk.40/draft or qwen4exp + split-GGUF; optional overlap/grouped prefill, prompt snapshot variants, spec rejection/draft calibration, ERNIE/IQ CPU-share.

**Round 37 (spec rejection sampling + adaptive draft length; see M6_RESULTS §2.41).** `build_dist/residual_dist` in sampling.rs; non-greedy `--spec draft` rejection sampling; `spec_k_cur` adaptive (cap 8); greedy exact preserved; prompt non-greedy baseline-exact; 30B+0.6B residual path exercised. Next: MTP qwen35moe blk.40 or qwen4exp + split-GGUF; optional qwen35moe overlap/grouped prefill, tests/docs.

**Round 38 (dual-snapshot hybrid prompt reuse; see M6_RESULTS §2.42).** prefill_snapshot + end_snapshot with logits; identical prompts fully cached (0 ms prefill), extended prompts reuse end state; serve numbers dense/moe; outputs identical. Next: MTP or qwen4exp/split-GGUF; optional overlap/grouped prefill, docs/tests.

**Round 39 (assistant-header boundary snapshots; see M6_RESULTS §2.43).** Multi-turn chat reuse: dense cached 0/9/34, moe cached 0/199/222; qwen35moe turns 2/3 prompt 1503/1352 ms; dense turn3 1928→1228 ms. Next: MTP or qwen4exp/split-GGUF; optional overlap/grouped prefill, snapshot capture optimization.

**Round 40 (fast snapshots; see M6_RESULTS §2.44).** Host-cached coherent snap_buf + batched region copies; save 434→24 ms; 3-turn chat dense prompt 444/946/900 ms, moe 11335/1096/938 ms; INF_SNAP_DEBUG timing. Next: MTP or qwen4exp/split-GGUF; optional overlap/grouped prefill.

**Round 41 (split-GGUF loader; see M6_RESULTS §2.45).** GgufSet + merged gguf inspection; qwen4exp 2 shards → 912 tensors; tokenizer works; next: qwen4exp config parse + BF16/IQ kernels + mHC/PLE/QSA, or MTP.

**Round 42 (qwen35moe cache cap; see M6_RESULTS §2.46).** 256 MiB fallback steps + warning; 4096 max; p2 8-gen 18.6–18.7 tok/s. Next: final validation/benchmark refresh; optional MTP/qwen4exp.

**Round 43 (boundary snapshot retention; see M6_RESULTS §2.47).** Preserve+merge header boundaries across full reuse/prefix restore; dense turn4 58/28 after identical; moe 244/20; next: final validation/benchmark refresh then goal closure.

**Round 44 (help refresh + final validation matrix; see M6_RESULTS §2.48).** Help updated; fresh parity/timing matrix and workspace tests recorded. Goal evidence assembled; remaining items are the optional stretch items (MTP, qwen4exp inference, overlap/grouped prefill).

**Round 45 (periodic prefix snapshots + best <= LCP reuse; see M6_RESULTS §2.49).** Prefix snapshots every INF_SNAP_STRIDE tokens + headers; restore max pos<=lcp; dense/moe branch cache hits 48/32; chat unchanged. Next: try MTP dense qwen35 (needs batched verify for speedup) or qwen4exp BF16/config groundwork; optional snapshot memory caps.

**Round 46 (batched dense qwen35 prefill; see M6_RESULTS §2.50).** Batched forward (16 tokens) + count-loop GDN/attention shaders; dense prompt 1.64x faster, ids exact; snapshot integration verified. Next: batched verify + dense qwen35 MTP (blk.32), then re-evaluate qwen4exp.

**Round 47 (dense qwen35 MTP + verify; see M6_RESULTS §2.51).** Implemented `blk.32` MTP forward/drafting/catch-up, batched all-logits verify, GDN/pending backup + replay rollback, `--spec mtp` (greedy, k≤15, snapshots off), `--spec prompt` on qwen35. Exact ids in all modes. MTP speedup 1.35x on p2 16-gen (all accepted); slower when blocks reject (replay) or accept poorly. Next: checkpointed rollback (or confidence stop) to cut rejection cost; qwen35moe MTP (`blk.40`) + expert routing; then qwen4exp.

**Round 48 (checkpointed verify rollback; see M6_RESULTS §2.52).** Added `q35_conv_ck`/`q35_delta_ck`/`q35_delta_restore` + lazy Ckpt (~804 MiB); rollback restores slot keep/pending without replay; fallback replay kept. MTP now faster than baseline on p2 16-gen (1.41x gen) and 32-gen (1.12x gen / 1.11x e2e), exact ids; r=10 rejection step 356.5 ms (was 625.6). Remaining: early-stop/confidence MTP, qwen35moe MTP blk.40, qwen4exp (mHC/PLE/QSA/BF16/IQ kernels), qwen35moe overlap/grouped prefill.

**Round 49 (qwen35moe MTP; see M6_RESULTS §2.53).** Implemented `blk.40` MTP with Q3_K MoE kernels, staged top-8 experts (~10.8 MiB), Q8_0 attn/shared expert, F32 router, f32 MTP KV, post-output-norm pending/chain hidden, target catch-up, and sequential exact verify (snapshot + pending restore + accepted-prefix replay). Exact ids; 81% acceptance on a 5-token prompt; speed at parity because target verify remains token-by-token. Next: grouped/batched MoE verify/prefill for qwen35moe; then qwen4exp.

**Round 50 (qwen4exp foundation; see M6_RESULTS §2.54).** Added qwen4exp ModelConfig/plan (912/912 roles on real 2-shard model), BF16 row-dequant + GEMV kernels with GPU unit test, and mHC mix/combine reference math with tests. No qwen4exp forward yet: remaining work is mHC GPU kernels, PLE hash+conv, QSA indexer/key pool, GDN/MoE with IQ1_M/IQ2_XXS/IQ2_XS decoders, and MTP. Also open: batched MoE verify/prefill for qwen35moe (MTP parity -> speedup).

**Round 51 (qwen4exp IQ dequant; see M6_RESULTS §2.55).** Ported IQ2_XXS/IQ2_XS/IQ1_M CPU dequant + ggml grid tables; bit-exact golden tests vs ggml. Next: GPU decoders for these IQ types (or generic IQ path), PLE n-gram hash+conv, mHC GPU, QSA indexer/key pool, GDN/MoE, MTP; plus qwen35moe batched MoE verify/prefill.

**Round 52 (qwen4exp extra IQ GPU GEMV; see M6_RESULTS §2.56).** Added extra IQ table packing + single-token GPU GEMV for IQ2_XXS/IQ2_XS/IQ1_M validated against CPU dequant. Next: grouped/batched MoE kernels, PLE hash+conv, mHC GPU, QSA/GDN/MTP, then qwen4exp forward; qwen35moe batched MoE verify/prefill.

**Round 53 (qwen4exp mHC GPU pipeline; see M6_RESULTS §2.57).** Ported mHC read/combine to GPU kernels + Q8_0 GEMV, validated vs CPU at real geometry (3.9e-7 / 2.4e-7). Next: PLE n-gram hash+conv+gather, QSA indexer/key pool, GDN, grouped MoE, MTP; also qwen35moe batched MoE verify/prefill.

**Round 54 (qwen4exp PLE CPU reference; see M6_RESULTS §2.58).** Ported PLE n-gram hash rows + EOS rules + full layer (grouped norms/gate/dilated conv history) as tested CPU reference. Next: PLE GPU kernels, QSA indexer/key pool, GDN, grouped MoE, MTP; qwen35moe batched MoE verify/prefill.

**Round 55 (qwen4exp PLE GPU + table gather; see M6_RESULTS §2.59).** PLE now has CPU reference, GPU kernels, and real Q8_0 table gather; next qwen4exp: QSA/GDN/grouped MoE/MTP + engine wiring. qwen35moe p2 baseline measured (prompt 4193 ms/12.9 t/s, gen 1718 ms/9.3 t/s; expert cache misses dominate prefill) → grouped prefill / batched MoE verify next.

**Round 56 (qwen4exp QSA selection reference; see M6_RESULTS §2.60).** Ported QSA lightning-indexer scoring + top-k pool/tail selection CPU reference with hand tests. Next: QSA key-pool state/GPU attention, GDN, grouped MoE, MTP, wiring; qwen35moe grouped prefill/batched MoE verify (baseline corrected: prompt 4140.6 ms/13.0 t/s, gen 954.5 ms/16.8 t/s).

**Round 57 (qwen4exp QSA GPU score kernel; see M6_RESULTS §2.61).** Added `qsa_score` GPU kernel validated vs CPU scoring. Next: QSA selection GPU/key-pool state/sparse attention, GDN, grouped MoE, MTP, engine wiring; qwen35moe grouped prefill/batched verify.

**Round 58 (qwen4exp GDN CPU reference; see M6_RESULTS §2.62).** Ported GDN single-token math to tested CPU reference. Next: GDN GPU/engine (qwen35 conv/delta/gnorm shaders + sigmoid output gate + fused projections), QSA key-pool/sparse attention, grouped MoE, MTP, engine wiring; qwen35moe grouped prefill/batched verify.

**Round 59 (qwen4exp QSA key-pool CPU reference; see M6_RESULTS §2.63).** Added `QsaKeyPool`/`qsa_query_rows`/`rope_partial` with hand test. Next: QSA selection/attention GPU (can build on `qsa_score` + pool state), GDN GPU (reuse q35 conv/delta/gnorm + sigmoid gate), grouped MoE, MTP, engine wiring; qwen35moe grouped prefill/batched verify.

**Round 60 (qwen35moe per-layer expert cache; see M6_RESULTS §2.64).** Per-layer `layer_stride`/`layer_base` gives 98 vs 87 cached experts/layer in 4055.5 MiB with absolute byte offsets; modest p2 gain (4076.3 ms prompt, 945.7 ms gen, ids exact). Next for qwen35moe: grouped prefill / batched MoE verify or 64-bit cache offsets; qwen4exp: QSA GPU selection/sparse attention, GDN GPU/engine, grouped MoE, MTP, wiring.

**Round 61 (qwen4exp MoE CPU reference; see M6_RESULTS §2.65).** Added `moe_step` with hand test. Next: QSA GPU selection/sparse attention, GDN GPU/engine, grouped MoE GPU, MTP blk.40, engine wiring; qwen35moe grouped prefill/batched verify or 64-bit cache offsets.

**Round 62 (qwen4exp QSA attention CPU reference; see M6_RESULTS §2.66).** Added `qsa_attention_step` with hand test; CPU reference layer stack complete (mHC, PLE, QSA, GDN, MoE). Remaining: GPU for QSA attention/selection, GDN, grouped MoE, MTP, and the forward engine wiring on the 35.5 GiB split model; qwen35moe grouped prefill/batched verify or 64-bit cache offsets.

**Round 63 (qwen35moe verify snapshot trimming; see M6_RESULTS §2.67).** Recurrent-only verify snapshot (no KV copy; -27% at pos54, -52% at pos1024); MTP ids exact incl. rollback. Remaining: qwen35moe batched verify/grouped prefill or 64-bit cache offsets; qwen4exp QSA GPU attention/selection, GDN GPU, grouped MoE GPU, MTP, wiring.

**Round 64 (qwen4exp GDN GPU pipeline; see M6_RESULTS §2.68).** GDN GPU step validated vs CPU (1e-9). Next: QSA GPU attention/selection, GDN real IQ4_XS/BF16 wiring, grouped MoE GPU, MTP blk.40, engine wiring; qwen35moe batched verify/grouped prefill or 64-bit cache offsets.

**Round 65 (final verification/status; see M6_RESULTS §2.69, docs/STRETCH_STATUS.md).** Re-verified build/tests/benchmarks; status table recorded. Next (open): qwen4exp forward engine wiring (QSA GPU attention/selection, GDN real IQ4_XS/BF16/Q5_K wiring, grouped MoE GPU, MTP blk.40+hc_head); qwen35moe batched MoE verify/grouped prefill or 64-bit cache offsets.

**Round 66 (qwen35moe batched prefill; see M6_RESULTS §2.70).** Implemented `MoeBatch`/`forward_batch_chunk` (batched attention/GDN/router/shared expert, per-token routed MoE with double-buffered staging overlap), parallel staging, snapshot-aware batch prefill, `INF_Q35MOE_BATCH=0`, async submit, bigger descriptor pool. p2 read 1.38× (2858–2926 ms vs 3995 ms), read gap vs llama −49%, write unchanged +187%. Next: grouped/batched routed-MoE IQ kernels, faster staging, batch prefill for MTP-active rails.

**Round 67 (engine flow/capability registry; see M6_RESULTS §2.71, docs/ENGINE_FLOW.md).** Implemented `capabilities.rs` feature probe (mHC/PLE/QSA/GDN/MoE formats/top-k/shared/MTP/quant histogram), ~40 `ModuleCard`s with formats/arches/status, `resolve()` (per-format best card, weakest status, uncovered formats → partial/missing), `build_flow`/`FlowReport` gaps + reuse plan; CLI `flow`/`plan` and help. Tests +2 resolver. Flow outputs: qwen35moe exposes `moe.grouped` partial [IQ2_S] + `moe.rs` reuse finding; qwen4exp lists partial/missing primitives + two new modules + wiring; Qwen3-30B grouped fast / only generic fallback; dense clean. Next (unchanged order): generic grouped IQ MoE + layer-major macro-chunk (qwen35moe read, then qwen4), extract shared runtime, qwen4exp recipe wiring, QSA selection/sparse attention + indexer pool, expert cache/staging, MTP.

**Round 68 (qwen35moe host arena/direct DMA; see M6_RESULTS §2.72).** Implemented imported-host-arena expert loading (120 tensors, 10.35 GiB, VirtualAlloc + `vk.import_host_buffer`, ~5.2 s), `INF_Q35MOE_ARENA=0`/auto fallback to preallocated staging, arena→VRAM gate/up/down DMA in `append_ffn`, LRU-only `stage_experts`, and budget-headroom cache cap (`INF_Q35MOE_HEADROOM_MB`, default 1024; `VK_EXT_memory_budget`). Measured A/B (86 slots): 2923.7→2173.9 ms prompt (1.34x), 968.0→652.7 ms gen (1.48x), repeat 2213.8/663.4; vs round 66 −23.3% read / −29.8% decode; llama same window read gap −49%→−30%, write +391%; ids exact incl. MTP 14/14; tests engine 24/gguf 7/model 1/serve 4/tokenizer 1. Next: grouped-by-expert routed MoE in qwen35moe (reuse `moe.rs` grouping + IQ2_S `ty=1`), then attention batching; qwen4exp recipe/runtime extraction unchanged.

**Round 70 (Muse-Glimmer-1.5-30B text decoder CPU backend; see M6_RESULTS 2.74, README, `tools/ref/round70_handoff.md`).** Added `muse-glimmer` arch/config/tokenizer (`llama4` pre, GPT-2 `add_bos_token`, `eot_token_id` 200008, chat tag handling), `MuseCpu` (`muse_cpu.rs`): Q8_K + IQ3_XXS/Q4_K/Q5_K AVX2, qk-norm, NORM RoPE on SWA layers only, causal GQA SWA attention, sigmoid output gate, SwiGLU, post norms eps 1e-8, logit_scale 0.196116138 + tanh softcap 20, f32 KV. Prompt prefill batched layer-major chunk 16 with 4-token IQ3_XXS kernel (shared grid/sign decode); decode token-by-token; Windows 11 EcoQoS disabled process-wide via `SetProcessInformation(ProcessPowerThrottling, StateMask=0)` (`INF_MUSE_ECOQOS=1` keeps default). Wired `Runner::MuseCpu`, Session/CLI run/chat/bench/serve (`--spec` rejected, eos 200001/eot 200008 stop, `<|eom|>` 200007 continues), capabilities/flow (Muse cards + missing `multimodal.vision` mmproj and `schedule.spec` DFlash2). Same-window vs llama b13413 CPU `-ngl 0 -t 8`: short 6-token prompt 1696 vs 1838 ms (ours 1.08x faster), 8-gen ids exact (~445 vs 391.5 ms/forward); p2 55-token prompt 9089 vs 2872 ms (165 vs 52.2 ms/tok, 3.2x slower; llama tiled GEMM), 16-gen ids exact (~484 vs 397.9 ms/forward). Prompt token-by-token 23.8 s -> batched M4 9.09 s. Chat default 142-token prompt 22.7 s coherent; serve 200 same text. Tests: workspace pass (engine 28, gguf 7, model 1, serve 4, tokenizer 1). Open: mmproj vision, DFlash2/MTP draft, prefix snapshots (re-prefill), Vulkan Muse path, faster prompt compute (M8/M16 IQ3 kernel or tiled GEMM). Round 69 qwen35moe grouped-MoE stays opt-in/unverified.

**Round 71 (Muse shared-decode prefill + KV snapshots; see M6_RESULTS 2.75, `tools/ref/round71_handoff.md`).** Added `iq3xxs_dot_q8k_many_avx2` (per-block grid/sign/scale decode shared across up to 16 tokens, vector float accumulators; `INF_MUSE_M4=1` keeps 4-token kernel): p2 prompt median 7.82 s (7.08-7.82) vs M4 10.00 s = 1.28x/-22%; short 1.38 s; ids exact. Added full-state Muse snapshots (`snapshot_state/restore_state`: pos + used f32 K+V prefix, 106,496 B/token, 15.1 MiB@142, ~416 MiB@4096), `prefill_with_snapshots` batched segments, Runner/Session enablement, and Muse `<|start|>assistant` header detection for chat. Serve: identical prompt 6 cached/0 ms; extended 9 cached/4 new 873 ms; chat turns 20.5 s -> 3.7 s -> 3.6 s prompt with 142/163 cached. Flow: state.snapshot fast, state.kv note fixed to ~208 MiB per K/V; remaining gaps only vision (mmproj CLIP 1.9B) and DFlash2 (no Muse draft GGUF). Tests workspace pass (engine 28, gguf 7, model 1, serve 4, tokenizer 1). Next: tiled GEMM for prompt (still 2.5-2.7x behind llama CPU), vision tower, DFlash2 when an asset exists.

**Rounds 72-73 (Muse prompt-lookup speculation + probes; M6 2.76-2.77).** Round 72: prompt kernel experiment (tiled-lite signed-weight/biased-q8 row kernel slower and logit-drifting; rejected/removed; many remains default) and probes: vision reference works on official llama.cpp b13565 (47-63 s ViT encode for 896x896 -> 1024 embeddings; b13413 rejects `muse-glimmer-1.5`); Muse DFlash2 draft published online (unsloth Q8_0 2.96 GB) but runtime missing. Round 73: prompt-lookup speculation for Muse: `verify_drafts` batched all-position logits, Runner arm, Session allow `--spec prompt`/`auto` (greedy), ctx clamp, end-snapshot rollback logits fix; capabilities `schedule.spec_prompt` fast; CLI help. p2 16-gen decode 9.18-9.69 -> k4 5.02-5.27 s (1.8-1.9x) / k8 4.01-4.18 s (2.3-2.6x), 14/14 & 15/15 accepted; 24-gen 13.55 -> 7.06/5.93 s; greedy ids exact across max-new 1..24, stop-id, short no-match, non-greedy fallback; serve repeated p2 13.9 -> 4.0 s. Workspace tests pass (engine 28 +1 ignored microbench, gguf 7, model 1, serve 4, tokenizer 1). Next: batched Q5_K head, real tiled prompt GEMM, vision implementation (plan ready), DFlash2 asset+runtime, Vulkan Muse path.

**Round 74 (batched Q5_K LM head; M6 2.78).** `q5k_dot_q8k_many_avx2` + `gemm_q5k_batch`: per-row Q5_K block decode shared across 4-token groups; verify head reads the 924 MB head once instead of k times. p2 16-gen loaded window: baseline 9.99-10.02 s -> k4 4.84-4.92 s (14/14) / k8 3.73-3.80 s (15/15, 2.63-2.69x); verify(k8) 1.72 -> 1.54 s; serve repeated p2 3.71 s (55 cached/0 ms prompt, gen 3.65 s); ids exact incl. `--spec-k 1/2/3`; q5k-many unit test; workspace pass (engine 29 +1 ignored microbench). Next: real tiled int8 prompt GEMM, vision, DFlash2 asset+runtime, Vulkan Muse path.

**Round 75 (Muse vision CPU tower + DFlash2 asset; M6 2.79).** `muse_vision.rs`: PNG/JPEG -> smart_resize/Lanczos/normalize -> folded patch conv -> border-clamp pos table -> LN pre -> window order -> 50 ViT layers (2D NORM RoPE, window/full non-causal attention, GELU-erf FFN) -> pixel shuffle -> adapter -> 1024x6656; `matrixmultiply::sgemm` over MusePool; `MuseCpu::image_ranges`/`Runner::set_image_embeddings`; CLI run/chat `--mmproj/--image` + `<|patch|>` expansion/content-parts template; weightless RMSNorm once in text embed path. Validated vs b13565 encode corners/sums (projected <=0.011, sum 0.017%; after_posemb/pre_ln <=5e-5); 896x896 encode 37-48 s; 16-gen text exactly matches b13565 reference. Prompt 1182 vs 1193 (no Current date line). DFlash2 Q4_K_M draft downloaded to `S:\qwen4\dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (1.755 GiB, sha256 verified) + `r75_dflash_asset.md`; runtime open. Tests engine 32 +2 ignored; flow 11 fast + vision partial + dflash2 missing. Next: serve image_url/multi-image + non-square validation; DFlash2 runtime; tiled prompt GEMM.

**Round 76 (Muse vision serve + non-square + date; M6 2.80).** `strftime_now` date line (prompt 681 for 896x448); engine `decode_image_bytes`/`expand_image_placeholders`; serve `--mmproj` image_url parts (data:/file:/path, no HTTP fetch), URL-hash cache, multi-turn history, worker image_ranges; 896x448 512 emb 22.9 s vs b13565 21.9 s + exact 8-gen; serve 64x64 41.0/4.8/11.4 s first/repeat/follow-up; tests engine 33+2 ignored, serve 6, tokenizer 2; flow 12 fast + dflash2 missing. Next: DFlash2 runtime (asset local), real tiled int8 prompt GEMM, serve/robustness tests, Vulkan Muse.
**Round 77 (Muse DFlash2 runtime + `--spec draft`; M6 2.81).** `muse_dflash.rs` loader/forward/selector + target taps + `verify_anchor_drafts`; Session DFlash greedy loop with anchor verify/rollback/tap injection; CLI `--spec draft --draft dflash.gguf --spec-k 1..15`; capabilities `schedule.spec` Fast; flow 13 fast / 0 gaps. Results: p2 16-gen exact 14/14 accepted gen 9.51->3.34 s (2.85x); n20 12.12->5.85 s; short exact but slower; stop-id/ctx61/image64/non-greedy/auto verified. Tests engine 37+3 ignored, serve 6, tokenizer 2. Next: prompt GEMM tiled int8, Vulkan Muse, DFlash weight-memory/adaptive-k/f32 raw head/serve spec/snapshot reuse, robustness suite.
**Round 78 (Muse tiled prompt GEMM + parallel elementwise + post-hoc snapshots; M6 2.82).** Tiled IQ3_XXS×Q8_K AVX2 GEMM (R=16 row tiles × 8-token YMM, prebias/corr), row split pool; parallel p renorm/attention/SiLU; batch 64 + post-hoc snapshots; worker-panic deadlock fix. p2 prompt 4.73-5.18 s loaded vs llama 4.06-4.20 s (1.20x; 1.65-2.2x slower before); DFlash gen 2.41 s; tests 39+4 ignored. Next: fuse gate/up & wq/wgate, parallel quantize, Q4_K tiled, quiet measure; serve/chat robustness; Vulkan Muse; DFlash memory/adaptive k.
**Round 79 (Muse prompt parity + serve regression; M6 2.83).** Parallel Q8_K row quantization + hadd-tree tiled epilogue; microbench 898/920 GFLOPS; p2 prompt 3.91-4.12 s vs b13565 llama 4.06-4.07 s = ~1.00x; DFlash gen 2.49 s (wall 10.8 vs 11.7); prompt-lookup gen 2.40 s; serve completion repeat 2.95 s (cached 6), chat repeat 3.09 s (cached 153), follow-up 5.07 s; tests 40 (+4 ignored), flow 13 fast 0 gaps. Residual optional: prompt fusion/Q4_K tiling, DFlash memory/adaptive k/serve spec, long-context/image tests, Vulkan Muse.
**Round 80 (quiet parity + Q4_K×Q8_K opt-in + serve spec/image + long-ring; M6 2.84).** Quiet median 4108.9 vs llama 4087.0 ms (1.005x; cold 24.6 s); fine timers; Q4_K×Q8_K kernel opt-in (parity); serve spec (DFlash 6.43/6.08, lookup 6.73/2.40 cached 55); serve image 26.72/3.08/5.16 s; DFlash ring base=2049 smoke; tests 41+5 ignored; flow 13 fast.
**Round 81 (Muse faster than llama; qwen35moe grouped MoE; Qwen4 plan; Reddit; GitHub; M6 2.85).** Muse block-major q1b -> 3.42 s vs llama 4.09 s (1.19×), DFlash gen 2.03 s, prompt-lookup 2.35 s; qwen35moe grouped bug fixed/default on -> prompt 1.92-1.97 vs 2.07 s (1.05×), gen 4.0×; Qwen3 MoE 5.6×/5.2×; Qwen4 no forward yet (plan); Reddit survey; repo published (SHA-256).

**Round 82 (Qwen4 prep; M6 2.86).** Config rope/kpool, head-mixer ref, extra-IQ dispatch helpers, llama oracle (`docs/QWEN4_ORACLE.md`); no forward engine yet; next `Qwen4Engine` loading/forward. Tests engine 43+5 ignored.


**Round 83 (Qwen4 CPU forward + CLI; M6 2.87).** `Qwen4Cpu` full token graph + CLI `run` greedy; oracle 7/8 exact + step8 near-tie; 4.87 s/step; next Vulkan Qwen4Engine + Runner/Session. Tests engine 43+6 ignored.


**Round 84 (Qwen4 CPU parallel; M6 2.88).** `INF_QWEN4_THREADS` matvec/mHC/head/expert parallelism; bit-identical; prompt 16.45 s, gen 2.97 s/step; MoE 2.41 s dequant bound; next Vulkan engine. Tests engine 43+6 ignored.


**Round 85 (Qwen4 GPU MoE+head; M6 2.89).** `Qwen4Gpu` arena/scratch/resident head+shared, gemv kernels; oracle unchanged; 0.93 s/step / 5.66 s prompt; attn 0.72 s dominates; dense GPU offload next. Tests engine 43+7 ignored.


**Round 86 (Qwen4 faster than llama; M6 2.90).** Dense GPU 1,173 MiB + batch slots/descriptor cache + 32-slot expert cache (1,444 MiB); GPU default; prompt 169-179 ms/tok, decode 123-125 ms/step (llama -t16 391/141); ids unchanged; Runner/Session/serve next. Tests engine 43+7 ignored.


**Round 87 (Qwen4 Runner/Session/CLI; M6 2.91).** Runner::Qwen4, Session::open_qwen4, run/bench/serve/chat; same-window prompt 2.65-3.2x / decode 1.30-1.33x / total 1.85-2.08x vs llama -t16; ids unchanged; tests green.


**Round 88 (Qwen4 GDN/mHC GPU + cache64; M6 2.92).** One-submit GDN/mHC pipelines, PLE parallel, cache 64; ids 8/8 match llama CPU-only; decode 98.8-100.1 vs llama 104-109 ms/step (faster), prompt 97-99 vs 66-70 (slower), total 1.28 vs 1.13 s; baseline corrected; overall target open.


**Round 89 (Qwen4 GPU router + GPU PLE + pre-warm; M6 2.93).** Router in ffn mHC submit, PLE GPU pipeline (BF16 conv weights), load pre-warm; ids 8/8 match llama CPU-only; cold prompt 94.6-95.1 ms/tok, decode 66.2-66.6 ms/step, total 1.00-1.01 s; warm 62.5-62.6 / 55.4-55.5 / 0.755-0.757 s; vs llama CPU-only cold prompt 1.38-1.43x slower, cold decode 1.55-1.64x faster, cold total 1.09-1.13x faster, warm all 1.06-1.95x faster; goal achieved.


**Round 90 (Qwen4 GPU-vs-GPU + fused MoE/attn + lazy dequant; M6 2.94).** llama GPU `-ngl 99`/user `-ngl 42 -ot` cold wall 3.19-3.25 s (433-444/140.3 ms/tok), warm wall 1.27 s (64.4-65.8/140.1-140.3). Ours: MoE one submit, attn mHC+GDN/QSA one submit, lazy host dequant (load ~9.1 s). Cold prompt 419-512 ms, decode 57.3-57.8 ms/step, total 0.88-0.98 s; warm 270.6-273.7 ms / 47.9-48.5 / 0.66-0.70 s. Faster than llama GPU on all; vs CPU-only cold prompt 1.22-1.49x slower, cold decode 1.78-1.89x / total 1.13-1.28x faster, warm 1.21-1.27x / 2.14-2.26x / 1.6-1.7x faster. Qwen3.8 assessment doc; Muse CPU-only smoke.


**Round 91 (Qwen4 device residual + GPU combine/norms + fused wo/head; M6 2.95).** Device-local residual, cached norms, fused mhc_combine, fused QSA wo and head. Warm prompt 260 ms / decode 46.1 ms (~0.63 s total); cold prompt 421-498 ms / decode 55.3-55.6 ms; serve 0.917/0.648 s. Profile attn 26.7 / moe 12.8 / ffn 9.0 / head 2.25 / ple 1.1 ms. Remaining: QSA host math, MTP/prefill batching, cold misses.


**Round 92 (Qwen4 all-device blocks + GPU MoE reduce + fused GDN attn/FFN; M6 2.96).** All-device blocks/MoE, GPU reduce+shared gate, combined gate/up, fused GDN attn+FFN. Warm prompt 235 ms / decode 41.7 ms (~0.577 s total); cold prompt 384-464 ms / decode ~51 ms; serve 0.849/0.576 s. Profile gdn_ffn 25.8 / qsa 3.7 / ffn 2.1 / moe 12.0 / head 2.2 / ple 1.0 ms. Remaining: kernel efficiency, MTP/prefill batching, cold misses.


**Round 93 (Qwen4 GEMV small-in_dim lane utilization; f16 mHC reverted; M6 2.97).** Warm prompt 228 ms / decode 40.8 ms (~0.562 s total); cold prompt 380-457 ms / decode 50.5-55.0 ms; serve 0.847/0.561 s. Profile gdn_ffn 25.2 / qsa 3.5 / ffn 2.0 / moe 11.8 / head 2.24 / ple 1.0 ms. Quant GEMV remains dequant-limited; f16 mHC upcast rejected. Remaining: MTP/prefill, kernel work, cold misses.


**Round 94 (MTP/prompt-batching assessment; probes rejected; M6 2.98).** No engine changes; `docs/QWEN4_MTP_PREFILL_ASSESSMENT.md` documents blk.40 MTP tensors/cost/requirements and why batched verify is the blocker; BF16 PLE and Q4_K r4 probes rejected. Baseline warm prompt 228-231.5 ms / decode 40.6-41.0 ms/step; cold 380-457 ms / 50.5-55.0 ms/step; final phase-2 summary in round94_handoff.md.


**Round 95 (Muse-Glimmer layer offload; M6 2.99).** `muse_gpu.rs` + `muse_cpu.rs`/`session.rs`/`main.rs`/`capabilities.rs` + `gemv_iq.comp` LDS tables: `--ngl` (default 31 auto) Vulkan projection/FFN/head offload for the first n Muse layers, host attention/KV/snapshots, CPU prefill/spec verify, auto fallback; decode 450-460 -> 247-259 ms/step (VRAM free) / 326-334 ms/tok bench under VRAM pressure, 278-281 ms/tok when free; llama -ngl 31 200-216 ms/step; ids exact; Qwen4 oracle re-verified; docs/MUSE_LAYER_OFFLOAD.md + round95_handoff.md.


**Round 96 (Muse hybrid tuning; M6 2.100).** `gemv_iq.comp` 2-row IQ3_XXS (`iq3xxs_pair`) + dispatch grid; `muse_gpu.rs` greedy fit + `muse_gemv_bench`; `muse_cpu.rs` `attention_avx2` + `attention_avx2_matches_scalar`, `q8k_dequant`/`gpu_input`, rmsnorm AVX2 reverted; `session.rs` default 31, `main.rs` help, `capabilities.rs`; docs/MUSE_LAYER_OFFLOAD.md round-96 section; round96_handoff.md. Bench 234-237 vs 414-424 ms/tok when VRAM free (1.78x), 19 layers + CPU head 362-405 vs 489-519 under pressure; long ctx hybrid 250-270 vs CPU 438-455; default 31 ids exact on short/p2/24-gen; `--ngl 40` flips near-ties; Qwen4 re-verified on moved path.


**Round 97 (Muse GPU attention + VRAM KV; M6 2.101).** `shaders/muse_qkprep.comp`, `shaders/muse_attn.comp`; `inferdna2-kernels` `FwdKernels.muse_qkprep`/`muse_attn`; `muse_gpu.rs` per-layer KV caches + q/k-norm upload, `qkv_attn_wo`, `upload_kv`, `qkv_host`/`wo_host`, head-first greedy fit; `muse_cpu.rs` `gpu_attn_min`, `gpu_kv_pos`, `sync_gpu_kv`, dual-path `forward_layer_gpu`, `kout`/`vout`/`rope_cs`; `main.rs` help, `capabilities.rs`; docs/MUSE_LAYER_OFFLOAD.md round-97 section; round97_handoff.md. Long ctx ~970 tokens hybrid 237.3 vs CPU 328.4 ms/step (1.38x), ids match; bench 233-250 vs 417-458 ms/tok; DFlash 14/14; prompt-lookup 14/14; Qwen4 re-verified.


**Round 98 (Muse batched KV sync + parallel host path + metric fix; M6 2.102).** `muse_gpu.rs` `upload_kv_all` (single staging/transfer submit, SWA ring ranges, batched copies); `muse_cpu.rs` `attention_heads`/`attention_par` + `scores_par` + parallel SiLU + `microbench_iq3_row` diagnostic/test cleanup; `main.rs` `decode_steps` fix; `capabilities.rs`/help; docs/MUSE_LAYER_OFFLOAD.md round-98 section; research reports `r99_research_llm_asm.md` / `r99_research_aidevgen.md` / `r99_research_prior_art.md`; round98_handoff.md. Quiet window: short16 238.5 vs CPU 409.1; 970 tokens 256-280 vs CPU 423-428 (1.60x), prompt 55.0 vs 55.3 s; DFlash 2009 vs CPU-only 2017.


**Round 99 (Muse SWA ring wrap + incremental KV sync; M6 2.103).** `muse_gpu.rs` `upload_kv_all(from, pos)` (SWA effective start, wrap-run split, full prefix, no-op), `muse_cpu.rs` `sync_gpu_kv` delta from `gpu_kv_pos` when valid; docs/MUSE_LAYER_OFFLOAD.md round-99 section; research/round99_handoff.md. Ring 2160-token test: hybrid prompt 136.4 s, steps 333/278/283 vs CPU 155.1 s, 464/458/462 (1.62x), ids match; ring lookup delta sync works (first step 328 ms full, later 272-290 ms).


**Round 100 (research-derived IQ3_XXS SoA + 256-thread WG; M6 2.104).** `shaders/gemv_iq3_soa.comp` (new), `shaders/gemv_iq.comp` 256-WG, `muse_gpu.rs` `repack_iq3xxs_soa`/`dispatch_muse_gemv`/SoA load path + `INF_MUSE_GPU_BENCH_SOA` + `muse_iq3_soa_matches_generic`, `lib.rs` `dispatch_gemv` grids + `gemv_iq3_soa` kernel, docs/round100_handoff. Bench generic -> SoA: gate/up 109.0 -> 124.9 GB/s, down 100.0 -> 126.0 GB/s (=copy ceiling 125.77); short16 225.7 ms/step (1.82x CPU, ids exact), 24-gen 222.8, p2 231.2; Qwen4 exact 57.1 ms/step.


**Round 101 (Q4_K 256-WG + Qwen4 GDN transpose + adaptive cache; M6 2.105).** `shaders/gemv_q4_k_r4.comp` 256-WG + `dispatch_gemv` grid; `shaders/q35_delta.comp`/`q35_delta_ck.comp`/`q35_delta_restore.comp` transposed state; `qwen4exp.rs` GDN state compare test; `qwen4_gpu.rs` adaptive `cache_slots` (VK_EXT_memory_budget, 4 GiB u32 cap, INF_QWEN4_CACHE_SLOTS, alloc fallback, table-only upload); `lib.rs` `upload_bytes_at`; `muse_gpu.rs` bench cases. Bench Q4_K 110.3 -> 121.1 GB/s; Qwen4 57.1 -> 45.6 ms, prompt 225 -> 169 ms, ids/logits exact; Muse short 221.3 ms, 1.85x CPU, ids exact.


**Round 102 (Qwen4 MoE batched expert GEMV; M6 2.106).** New `shaders/gemv_iq_batch.comp`, `shaders/gemv_iq_extra_batch.comp`; `FwdKernels.gemv_iq_batch`/`gemv_iq_extra_batch`; `lib.rs` `dispatch_gemv_iq_batch`/`dispatch_gemv_extra_batch`, `iq_ty_code` pub(crate); `qwen4_gpu.rs` 4 batch sets + `moe()` batched gate/up + down with `INF_QWEN4_NO_MOE_BATCH` fallback + trace miss/dips; `muse_gpu.rs` bench cases. Qwen4 exact; 48-gen 42.6 -> 42.2 ms; slot sweep shows expert DMA ~6.5 GB/s PCIe.


**Round 103 (Qwen4 GPU submit polling + opt-in DLD; M6 2.107).** `lib.rs` `PollSync` (device-coherent marker + `WRITE_VALUE`, `submit_poll_wait`, fence fallback, `INF_GPU_POLL`); `qwen4_gpu.rs` `poll` field + 11 submits -> `poll.finish`, GPU reduce `n_used=ids.len()`; `qwen4_cpu.rs` `topk_softmax_dld` + `INF_QWEN4_DLD`; `muse_gpu.rs` bench burst mode (`INF_MUSE_GPU_BENCH_BURST`). Qwen4 48-gen 42 -> ~39 ms (exact); DLD6 37.2 ms lossy opt-in.


**Round 104 (Qwen4 exact fusions; M6 2.108).** `shaders/q4_delta_gnorm.comp`, `shaders/gemv_iq_gateup.comp` (via `tools/ref/gen_gateup.py`), `shaders/gemv_q8_gateup.comp`; `FwdKernels` fields; `qwen4_gpu.rs` `gdn_delta_gnorm_set`, `moe_gateup_iq_set`, `shexp_gateup_set`, `gdn_delta_gnorm()` helper + `moe()` fused path; `muse_gpu.rs` Qwen4-shape bench cases. Exact; ~0.1-0.3 ms.


**Round 105 (down8 + shared-Q8 fix + deferred MoE; M6 2.109).** `shaders/gemv_iq_down8.comp` (via `tools/ref/gen_down8.py`), `gemv_q8_gateup.comp` rewrite; `FwdKernels.gemv_iq_down8`; `qwen4_gpu.rs` `moe_down8_iq_set`, `moe_cmd`/`moe_fence`/`moe_pending`, deferred submit + `moe_gate_dispatch(cmd)`; ignored bench `qwen4_moe_kernels_bench` in `muse_gpu.rs`. Exact, ~2.3 ms A/B.


**Round 106 (GPU-decided MoE + deferred GDN/QSA-ffn; M6 2.110).** `shaders/moe_select.comp`, `moe_cache_copy.comp`, `moe_reduce_mix_dev.comp`, `gemv_iq_*_dev.comp` (via `tools/ref/gen_dev_moe.py`); `FwdKernels` fields; `qwen4_gpu.rs` `router_dev`/`mhc_router_logits_set`/`moe_meta`/`cache_ids_dev`/`cache_tick_dev`/ring/`record_moe_gpu`/`gdn_layer_gpu`/`qsa_ffn_moe_gpu`; `qwen4_cpu.rs` `gpu_moe` branch; ignored `qwen4_select_copy_bench`. Greedy ids exact; logits drift 2-3e-6 from GPU exp; ~1.8-2.5 ms/token.


**Round 107 (QSA attention on GPU + one wait per token; M6 2.111).** `shaders/qsa_prep.comp`, `qsa_select.comp`, `qsa_attend.comp`; `FwdKernels` fields; `qwen4_gpu.rs` `QsaGpuCfg`/`qsa_slots`/`qsa_norms`/`qsa_rope_inv`/`qsa_tmp`/`qsa_sel`/`qsa_attn`/`prepare_qsa`/`wo_qsa_set`/`record_qsa_attn`/`qsa_layer_gpu`/`write_residual_deferred`/`ple_pipe_deferred`; cache reserve via `qsa_ctx_hint`; `qwen4_cpu.rs` `open_with_ctx` + `gpu_qsa` branch; `session.rs` `open_with_ctx`; ignored `qsa_gpu_bench`. Greedy ids exact; logits ~4e-6; ~1.7-1.9 ms/token.


**Rounds 108-111 (M6 2.112-2.115).** `shaders/qsa_prep.comp`/`qsa_attend.comp` K/V f16 -> q8_0 histories (`qsa_prep_f16`/`qsa_attend_f16` env-selectable), `qsa_attend_gqa` experiment, `qsa_gpu_bench` cross-checks, `Qwen4Gpu::snapshot_state`/`restore_state` (`Q4SN`), `Qwen4Cpu` snapshot hooks, `Runner`/`Session` prefix reuse. QSA state 660 -> 340 -> 200 MiB @16k; cache 76 -> 83 -> 87 slots; 2058-token sparse validated; prefix reuse 17/17, 13/40, 64/90.


**Round 112 (femto-mini phase 1; M6 2.116).** `crates/inf-gguf` PTQ1_0 dequant; `crates/inferdna2-model` Inkling2Config/PrismConfig; `crates/inferdna2-tokenizer` `inkling2`/`ignore_merges`; new `crates/inferdna2-engine/src/{femto_prism.rs,femto_cpu.rs}`; `Runner::FemtoCpu`; `Session::open_femto`; CLI help + `INF_LOGITS_OUT`. Validated against a locally patched llama.cpp 70138320 oracle (`tools/ref/femto_upstream/`): prompt1 8/8, Hello 16/16 greedy ids exact; logits r=0.99997. Next: Vulkan PTQ1_0 kernels/MoE cache, serve/bench, long-context SWA validation, Inkling chat/tool parser, vision.
