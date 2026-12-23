> **ARCHIVED milestone report (M0-M5, historical).** Active current state: [STATUS.md](../../STATUS.md), [INDEX.md](../../INDEX.md).

# M5 results — sampling, chat template, CLI (`chat`/`bench`/`calibrate`), OpenAI server

Status: **DONE functionally** (implementation phases M0–M5 complete). All M5 tasks
are implemented and exercised; limitations and the one unmet exit criterion
(calibration improving hit rate measurably) are recorded below. Raw evidence:
[m5_validation.txt](m5_validation.txt).

## What was built

### 1. Sampling (`crates/inf-engine/src/sampling.rs`)
`SamplingParams` + `Sampler` (xorshift64* seeded RNG):
- `temperature` (≤ 0 = greedy fast path), `top_k`, `top_p`, `min_p`,
  `repetition_penalty` (llama.cpp-style: positive logits `/p`, negative `*p`),
  `presence_penalty` (subtract once for tokens in history), `frequency_penalty`
  (subtract `count * f`), `seed`.
- Greedy remains the CLI default for `run`/`bench`/`calibrate`, preserving M1–M3
  outputs (dense 0.6B ids unchanged). `chat` and `serve` default to temperature 0.7,
  top-p 0.8, top-k 20 (Qwen3 non-thinking guidance); `--temp 0` gives greedy.
- Unit tests: greedy + penalties, seeded determinism/top-k membership (2 passed).
- Stop handling in `inf-serve::session::generate`: EOS (`<|im_end|>` = 151645) always
  stops; `stop_token_ids`; `stop_strings` trim the visible text at the earliest match
  and set `finish_reason = "stop"`.

### 2. Chat template from GGUF (`crates/inf-tokenizer`)
- `Tokenizer` now stores `tokenizer.chat_template` (the Qwen3 GGUF ships the Qwen3
  ChatML Jinja template with thinking toggle and tool support).
- `Tokenizer::render_chat(messages, enable_thinking)` renders it with **minijinja**
  (context: `messages` = array of `{role, content}`, `add_generation_prompt=true`,
  `enable_thinking`, `tools=[]`, `bos_token`/`eos_token`). If the GGUF has no template
  it falls back to the built-in `format_chat_qwen3`; a template render error is
  returned (not silently replaced).
- Verified: think off → `...<|im_start|>assistant\n thinking\n\n</think>\n\n`;
  think on → `...<|im_start|>assistant\n` (the model emits ` thinking` itself, matching
  the GGUF template); multi-turn history renders assistant turns as
  `<|im_start|>assistant\n{content}<|im_end|>\n`. `inf tok --chat [--think]` shows the
  rendered token pieces and round-trips.
- API toggle: `enable_thinking` (top-level) or `chat_template_kwargs.enable_thinking`
  in OpenAI requests; `--think` in CLI.

### 3. Shared session + generation (`crates/inf-serve/src/session.rs`)
- `Session::open(model, &ModelConfigOpts)`: creates the engine (dense or MoE), tokenizer,
  YaRN/context/KV/chunk/expert-cache settings, and auto-loads a calibrated profile
  (`--profile ""` disables; explicit path or auto `<model>.profile.json`).
- `Session::generate(prompt_ids, &GenParams, on_token)` → `GenResult { tokens, text,
  prompt_tokens, prefill_ms, decode_ms, finish_reason }`; resets KV per call (expert
  cache retained), samples with history penalties, stops on EOS / stop ids / stop
  strings / `max_new`, streams visible text to the callback.
- **Streaming robustness fix found during validation:** byte-level BPE can decode a
  multi-byte character split across tokens as trailing `�` and then complete it on the
  next token (e.g. emoji), making decoded text non-monotonic. `stream_visible` holds
  back trailing U+FFFD and `stream_delta` falls back to a char-boundary common-prefix
  suffix. This fixed a real panic in the chat CLI (byte index inside an emoji) and
  keeps CLI/SSE output clean (verified `😊 Hello Bob! 🌟`).
- `SendSession` wrapper lets the server move the engine into its single worker thread.

### 4. CLI (`crates/inf-cli`)
- `inf run`: refactored onto `Session`; all previous flags retained (`--prompt`,
  `--prompt-ids`, `--ids-file`, `--max-new`, `--raw`, `--think`, `--ctx`, `--kv`,
  `--chunk`, `--expert-cache-mib`, YaRN flags, `--dump-logits`, `--token-ids`), plus
  sampling flags, `--stop`, `--profile`. Output format preserved (`text`, optional
  `generated ids`, `[inf] prompt processed ...`, `[inf] generated ...`, `[moe] ...`).
- `inf chat <model>`: interactive multi-turn REPL; renders the full conversation via
  the GGUF template, resets KV and re-prefills each turn, streams tokens, prints
  per-turn timing and MoE telemetry; commands `/exit` `/quit` `/q` `/clear` `/think`.
- `inf bench <model>` (alias `inf profile`): fixed default prompts or `--prompt`
  (repeatable), `--max-new` (32), `--runs` (2), `--raw`/`--chat`, `--json`; table of
  prompt/gen tokens, prefill tok/s + ms, gen tok/s, ms/token, MoE hit %, MB/token;
  `--json` for harnesses.
- `inf calibrate <model>`: greedy raw prompts (8 built-in, or `--prompt` /
  `--prompts-file`), `--max-new` (8), `--out` (default `<model>.profile.json`); collects
  per-layer expert selection counts and writes a profile (counts + hot order per layer,
  model name/size/arch, totals); prints overall hottest experts.
- `inf serve <model>`: starts the OpenAI-compatible server (`--host` 127.0.0.1,
  `--port` 8080, `--model-id`, `--max-tokens` 256, `--quiet`, `--think`, all model
  flags).
- `inf --help` documents all commands/flags.

### 5. OpenAI-compatible server (`crates/inf-serve/src/server.rs`)
Implemented with `std::net::TcpListener`, one thread per connection, and one worker
thread that owns the engine and consumes jobs from an mpsc queue — **single-flight**
(requests queue FIFO; the worker handles one generation at a time). One added model
listing: `/v1/models` scans the loaded model's directory for `*.gguf` stems and
always includes the loaded model.

| Endpoint | Behaviour |
|---|---|
| `GET /health` | `{"status":"ok","model":...,"backend":"inf"}` |
| `GET /v1/models` | OpenAI list of discoverable model ids |
| `POST /v1/chat/completions` | non-stream JSON + SSE stream (`chat.completion.chunk`, role chunk, content deltas, final chunk with `finish_reason` + `usage`, `data: [DONE]`) |
| `POST /v1/completions` | non-stream + SSE stream (`text_completion` chunks, final + usage, `[DONE]`) |
| other | 404 JSON error; malformed JSON/messages → 400 JSON error |

Request fields: `model`, `messages` (role/content; string or text-part arrays) or
`prompt` (string, token-id array, or string array → first); `temperature`, `top_p`,
`top_k`, `min_p`, `max_tokens` / `max_completion_tokens`, `seed`, `stop` (string or
array), `stream`, `presence_penalty`, `frequency_penalty`, `repetition_penalty` /
`repeat_penalty`, `stop_token_ids` (array of ints), `enable_thinking` /
`chat_template_kwargs.enable_thinking`.
Response `usage` = prompt/completion/total token counts (and, since optimization
round 2, `prompt_tokens_details.cached_tokens` for prompt-prefix reuse stored in the
KV cache; `prompt_tokens` remains the full prompt length). Server defaults: temperature
0.7/top-p 0.8/top-k 20; unseeded requests use a time-derived seed; SM/thinking off
unless requested. `Authorization` headers are accepted and ignored.

### 6. Calibration profile + eviction protection (`inf-engine`)
- `MoeEngine` gains an optional routing histogram (`start_calibration`,
  `take_calibration`), `MoeProfile` (`hot[layer]` full expert order), and
  `apply_profile`. Eviction rule: when a slot must be evicted, prefer the LRU among
  **non-protected** experts; protected = the top `slots_per_layer` hot experts of that
  layer (if every candidate is protected, evict the LRU protected one). No change to
  routing/math, so outputs are identical.
- Profile JSON (`inf-moe-profile-v1`): model name/size/arch/time, `n_layers`,
  `n_experts`, `n_experts_used`, `tokens`, `timeout_secs`, `counts` (48×128),
  `hot` (48×128 sorted). Load validates `n_layers`/`n_experts` (not a full file hash).
- Auto-apply at `Session::open` from `<model>.profile.json` (`--profile ""` disables,
  `--profile PATH` explicit).

## Validation summary

- Build clean (`cargo build --release`); 2 new sampling unit tests pass.
- Dense 0.6B greedy regression unchanged; template rendering verified (think off/on,
  multi-turn); `run` sampling determinism with seed 42, stop-string trimming,
  `--dump-logits`; `chat` multi-turn/emoji/`--think`/`/clear`; `bench` table + 30B;
  `calibrate` 30B (8 prompts, 47,232 selections, 12 s; profile 120,892 B; 25.2 s wall
  incl. 8.7 s arena preload); profile auto-load verified (ids identical, hit 75.8 % vs
  76.1 % baseline); `serve` dense and 30B: `/health`, `/v1/models`, chat + completions
  non-stream and SSE, sampling/seed/stop/error cases, concurrent requests queued and
  both answered correctly.
- Measured (30B, 16K ctx, q8, greedy, warm): `bench` 5-token prompt 746.9 ms prefill
  (6.7 tok/s), 8 tokens at 11.96 tok/s; 13-token prompt 1057.8 ms (12.3 tok/s), 8
  tokens at 14.51 tok/s; overall 10.0 prefill / 13.11 gen tok/s, hit 70.1 %.
  `serve`: 19-token chat prompt 2078 ms prompt (9.6 gen tok/s); 17-token stream prompt
  1857 ms (12.4 gen tok/s); 30B non-stream "What is 2+2?" → `2 + 2 equals **4**.`
  Dense 0.6B: `chat` ~83–92 gen tok/s / ~180–200 prefill tok/s.

## Findings and limitations (honest)

1. **Calibration does not measurably improve hit rate at the default cache size
   (without preload).**
   With 29 slots/layer on prompt B: 75.8 % hit / 255.2 MB/tok with profile vs 76.1 % /
   253 MB/tok baseline (output identical). Protected top-29 of 128 is most of the cache
   and LRU was already retaining the hot set on this prompt. The mechanism targets
   tighter caches (128K/16 slots, `--expert-cache-mib` small), where preloading the hot
   experts at startup and protecting them should matter; preloading/prefetch policy and
   a hit-rate sweep vs cache size are deferred to the optimization pass. The M5 exit
   criterion "calibration improves hit rate measurably" is **not met at defaults**.
   **Update — optimization round 1 ([M6_RESULTS.md](../M6_ROUNDS.md) §2.2):** hot-expert
   **preload** at Session open is now implemented (top `slots_per_layer` experts per
   layer copied into slots once, 3.5–4 GiB, logged separately). Measured on prompt B
   (32 gen): hit **78.9 %** vs 76.1 % baseline, uploaded **221.5 MB/tok** vs
   253.6 MB/tok (−12.6 % DMA); the exit criterion is now met with preload, whose
   one-time load cost is the trade.
2. **Server implementation deviates from the plan's axum/tokio:** `std::net` + threads
   + mpsc worker (no async runtime dependency; only minijinja/serde/serde_json added).
   Same endpoints, SSE framing, usage and single-flight FIFO queue. Not implemented:
   keep-alive/chunked responses (each response is `Connection: close`), client-disconnect
   cancellation (worker finishes the current token loop; queued jobs still run), model
   hot-swap (single loaded model; `/v1/models` lists the models directory for
   discovery), `n>1`, grammar/`response_format`.
3. **Chat is stateless per turn (M5 state):** KV is reset and the whole rendered
   conversation is re-prefilled each turn (correct with the GGUF template; slow for
   long 30B chats). **Update — optimization round 2 ([M6_RESULTS.md](../M6_ROUNDS.md)
   §2.3):** the Session now keeps an exact prompt-prefix KV cache; chat/server
   resume from the longest common prefix with the tokens already in KV. For canonical
   chat this reuses everything up to the last assistant header (previous answer +
   new turn re-prefilled canonically; dense 0.6B output byte-identical to cold) and
   repeated prompts reuse `prompt_tokens-1`. 30B server repeat: 47/48 cached, 139 ms
   prompt; 30B chat turn 2: 14 of 53 tokens cached. Real KV reuse across turns is
   therefore implemented (canonical; not an append-only deviation).
4. **q4 KV is lossy** (M4): fine for 128K memory mode, not parity-grade; `q4`/`seal2`
   quality work is deferred.
5. **Sampling details:** `--seed 0` (CLI default) is a fixed deterministic seed;
   `chat`/`serve` vary the seed per turn/request when 0. `best_of`/`n` not supported.
   Repetition penalty follows llama.cpp's sign-dependent form (documented in code).
6. **Profile integrity:** validated against layer/expert counts and model name/size
   recorded in JSON, not a cryptographic hash; a profile from a same-shaped different
   model would load (only affects eviction order, not outputs).
7. **Prefill remains the performance gap** (see M4/M3): token-by-token MoE prefill;
   e.g. 30B chat turn = ~2 s for a 19-token prompt. Optimization pass.
   **Update — optimization rounds 1 & 3 ([M6_RESULTS.md](../M6_ROUNDS.md)):** grouped/
   chunked MoE prefill + hot preload + dense attention-projection GEMM rewrite:
   30B prompt-eval **41–43 / 61 / 84 tok/s** on 55 / 109 / 217-token prompts
   (llama.cpp 11.8 / 20.7 / 37.7 in the same window), identical greedy ids;
   13-token prompts stay on the token path. Dense 0.6B prefill 1008–1183 tok/s.
   **Round 4** adds the FFN 2-token broadcast GEMM: 46–48 / 70 / 99 tok/s (llama.cpp
   11.4 / 20.1 / 36.8). **Round 5** adds transfer-queue DMA/compute overlap +
   cached-first + decode profiling: **54–58 / 86 / 118 tok/s** (llama.cpp 11.7 /
   20.4 / 37.0; 4.6–5.0× / 4.2× / 3.2×), decode 10.7–14.4 vs 7.5–8.7 tok/s.
   **Round 6** adds dense/attention GEMM 2×2, decode overlap, expert cache 4608
   (cap removed; 31–32 slots) and chunk 512: **56–63 / 92 / 123 tok/s** on
   55/109/217 tokens and **160.5 tok/s** on 433 (llama.cpp 11.71 / 20.43 / 37.27;
   4.8–5.3× / 4.5× / 3.3×), decode **12.4–13.6 tok/s** (73–88 ms/tok) vs 7.7–8.7.
   **Round 7** optimizes decode weight-streaming kernels (word-load reuse + vec4
   x/h loads): decode **13.3–17.9 tok/s (56–75 ms/tok)** vs llama.cpp 7.7–8.6
   (1.6–2.0×; prompt B 17.5–17.9 t/s), dense 0.6B decode 186 tok/s (was 107).
   **Round 8** adds q6_k word-load reuse (5-word qs windows in `gemv_q6_k` and
   `moe_down_accum_q6k`): decode **13.8–18.8 tok/s (53–73 ms/tok)** vs llama.cpp
   7.6–8.8 (1.6–2.2×; prompt B 18.8 t/s / 53.2 ms, p8 16.0 / 62.4 ms), dense
   0.6B decode **224 tok/s**; prefill unchanged. Remaining: missed-DMA/warm-cache
   retention, cold bytes, long-chunk FFN alternatives + attention at long m,
   sync/poll, speculative n-gram, bench matrix + idle re-baseline.

## Files

- New crate `crates/inf-serve` (`Cargo.toml`, `src/lib.rs`, `src/session.rs`,
  `src/server.rs`).
- New engine modules: `crates/inf-engine/src/sampling.rs`, `runner.rs`; changes in
  `moe.rs` (calibration histogram, hot-rank eviction protection, `apply_profile`),
  `lib.rs` exports.
- `crates/inf-tokenizer/src/lib.rs`: `chat_template`, `render_chat`; deps
  `minijinja`, `serde`.
- `crates/inf-cli/src/main.rs`: `Session`-based `run`, new `chat`/`bench`/`calibrate`/
  `serve`, help text; deps `inf-serve`, `serde_json`.
- Workspace `Cargo.toml`: `serde`, `serde_json`, `minijinja`, `inf-serve` member.
- Docs/licences: `LICENSE` (Apache-2.0), `NOTICE`, `THIRD_PARTY_LICENSES`,
  `docs/M5_RESULTS.md`, `docs/m5_validation.txt`; updated `README.md`,
  `docs/ARCHITECTURE.md`, `docs/REQUIREMENTS.md`, `docs/IMPLEMENTATION_PLAN.md`.

## Next (optimization pass)

See [IMPLEMENTATION_PLAN.md](../PLAN_OLD.md) §Immediate next actions and
[M6_RESULTS.md](../M6_ROUNDS.md). Done since M5: grouped/chunked MoE prefill + hot
preload (round 1); prompt-prefix KV cache + `cached_tokens` (round 2); dense GEMM
rewrite + grouped FFN broadcast (rounds 3–4); transfer-queue DMA overlap + decode
profile (round 5); dense GEMM 2×2 + decode overlap + cache 4608/chunk 512 (round 6);
decode weight-streaming kernel load optimization (q4_k + q6_k word-load reuse,
vec4 x/h loads) and value-based post-prefill cache residency — decode
**19.0–22.7 tok/s (44–53 ms/tok)**, dense decode **228 tok/s** (rounds 7–9; warm
run 1 now matches run 0). Remaining: decode sync/coherent poll, residual
missed-DMA/prefetch, long-chunk FFN alternatives (2×2 was slower on occupancy) +
attention at long m (tiling/GQA/chunk tuning), speculative n-gram verification,
`inf bench` depth matrix + idle re-baseline, long-prompt YaRN parity and 128K
long-position timing, q4 KIVI/seal quality, server
cancellation/keep-alive/multi-slot prefix cache, **IQ3_XXS feature round**
(35B-class low-bit models; measure prefill vs decode). Round 10 adds
device-coherent router polling (p8 42.8 ms / 23.4 t/s, prompt B 51.2 ms / 19.5
t/s, +1–2 %) and corrects the llama.cpp baseline: with eager `-lm none` llama
prefill is 31.9 / 54.5 / 95.3 / 166.9 tok/s → ours 1.8–2.0× / 1.64× / 1.31× /
0.98× (parity at 433 tokens), decode ours 2.2–3.0×; default-mmap prompt-eval
ratios included ~4.8–5.0 s lazy first-touch and are one-shot CLI behavior only.

> **Round 11 note:** 16-token grouped FFN tiles (16 tokens x 32 outputs, 4
> tokens/thread, 16 KB X LDS; 0.125 W/FMA and 0.25 dequant/FMA vs 0.25/0.5 in the
> 8-token tile; bitwise-identical per-token order) for groups with count >= 12
> take prefill p16 2653 -> 2507 ms (172.7 t/s) and p8 1736 -> 1690 ms (128.4);
> decode unchanged (2.2-3.0x vs eager `-lm none` llama); p4 1202-1214, p2
> 955/879 ms. Remaining: attention prefill tiling/GQA reads, further FFN
> variants, post-marker fence wait, residual DMA/prefetch, bench matrix,
> IQ3_XXS feature round.

> **Round 12 note:** GQA-shared q8 prefill attention (4 q-heads/WG share K/V
> load+unpack; q hoisted; 39 -> ~9.8 GB KV traffic) cut p16 attn kernel 242 ->
> ~97 ms: prefill p16 2507 -> **2337-2343 ms (184.8-185.3 t/s)**, p8 1690 ->
> 1641-1684 (128.9-132.2), p4 1194-1211, p2 951/869; decode unchanged (2.3-3.0x
> vs eager llama); ids identical (0.2 % FP-reassociation cache-stat shift noted).
> Remaining: qkv/o projections, further FFN variants, decode fence wait,
> residual DMA/prefetch, bench matrix, IQ3_XXS feature round.

> **Round 13 note:** 16x64 Q4_K projection tile (16 tokens x 64 outputs, 4
> tokens x 2 rows/thread; bitwise identical) cuts p16 prefill to **2229-2231 ms
> (194.1-194.3 t/s, 1.17x eager llama)**, p8 to **1593-1595 ms (136.0-136.2,
> 1.43x)**, p4 1169-1179, p2 940/859; decode unchanged (2.3-3.0x); prompt B 721.6
> ms / 19.4 t/s. Remaining: 16x64 Q6_K projection tile, FFN variants, GQA-8/
> 2-token attention, q4/f16 GQA, post-marker fence wait, residual DMA/prefetch,
> bench matrix, IQ3_XXS feature round.

> **Round 14 note:** 16x64 Q4_K grouped FFN tile (Q4_K gate/up for big groups;
> 4 tokens x 2 rows/thread; 0.5 X-LDS/FMA; bitwise identical): p16 prefill
> **2178 ms (198.8 t/s, 1.20x eager llama)**, p8 **1577 ms (137.6, 1.45x)**;
> p2/p4 unchanged; decode unchanged (2.3-3.0x); ids identical. Remaining: 16x64
> Q6_K grouped down/projection tiles, further FFN variants, decode double-buffer
> sync, residual DMA/prefetch, bench matrix, IQ3_XXS feature round.

> **Round 15 note:** expert-cache default 4608 -> 5632 MiB (36-37 slots/layer):
> p8 decode 42.8 -> 38.1 ms (26.2 t/s), prefill 1578 -> 1514 ms, hit 52.8%;
> p16 decode 44.6 -> 40.1 ms (25.0 t/s), prefill 2178 -> 2132 ms, hit 45.6%;
> p4 decode 22.9 -> 25.9 t/s, prefill 1169 -> 1115 ms; p2 bench gen 22.1-22.9
> t/s; overall bench gen 23.92 t/s; prompt B 21.4 t/s. Q6 16x64 grouped tile
> negative (opt-in). vs eager llama same window: prefill 1.93-2.15x / 1.77x /
> 1.50x / 1.22x; decode 2.5-3.3x. 128K q4 auto-fit 18 slots, 16.6-21.1 t/s
> decode. Remaining: bench length/depth matrix, decode sync/prefetch, IQ3_XXS.

> **Round 16 note (pass complete):** cold fresh length matrix 108/216/432/864:
> prefill 93.0/141.0/201.9/217.0 t/s, decode 24.7/26.3/26.8/25.8 t/s vs eager
> llama 54.62/95.67/168.15/150.51 and 9.33/9.54/8.94/7.25 -> 1.70x/1.47x/1.20x/
> 1.44x prefill, 2.65x/2.76x/3.00x/3.56x decode; ids identical. Decode
> sync/overlap each ~0.7 ms/tok; IQ3_XXS out of scope (non-Qwen3 architectures,
> 8-10 quant types; 98 B/256 block confirmed). Pass complete; see M6_RESULTS §2.19
> and §5.

> **Round 17 note (pass resumed):** hot-protect cap max(2, slots/8)=4 (was all
> 37 slots protected -> long-gen thrash): p2 64-gen 17.8 -> 21.5 t/s (46.5 ms,
> upload 17456->13276 MB, -24%), p8 64-gen 19.7 -> 22.4 t/s (44.6 ms, -16%);
> prompt B 32-gen 21.4 -> 23.1 t/s; bench overall gen 24.85 t/s; 8-gen p8 26.6 /
> p16 25.2-25.3 t/s; 128K q4 73-74 ms unchanged. 2-row Q6_K down kernel on
> (INF_MOE_DOWN2R=0 off). llama -n64 eager 63.3-63.6 ms/tok -> ours 1.36-1.42x;
> equal-n=-n8 ratios 2.5-3.3x. `INF_MOE_PROTECT` overrides protect count.

> **Round 18-20 notes:** R19 4-row/WG Q4_K GEMV (+~1% decode); R20 word-load qs
> + 3-word scales in Q4_K/Q6_K prefill GEMMs and decode gate/up (bitwise
> identical): p16 prefill 2125 -> 1841 ms (235.2 t/s, 1.37x eager llama), p8
> 1510 -> 1375 ms (157.8, 1.61x), p4 1022 ms (106.9, 1.95x), p2 850/755 ms
> (64.7-72.8, 2.03-2.28x); p8 8-gen decode 35.9 ms (27.8 t/s), p16 38.2 ms
> (26.2); 64-gen p2 22.3 / p8 23.4 t/s; prompt B 676.5 ms / 24.0 t/s. Remaining:
> 8t grouped fallbacks, q6 GEMV scales/lm_head r4, decode miss policy, attention
> tails; IQ3_XXS deferred (non-Qwen3 architectures).

> **Round 21 note (pass complete):** 8-token grouped fallback word loads:
> p2 831/718 ms (66.2-76.6 t/s), p4 993/996 ms (109.6-109.8), p8 1364 ms
> (159.1), p16 1832 ms (236.4); ids identical; warm stats shift <=0.05%
> (documented FMA contraction). Prompt B 24.2 t/s; dense 17.4 ms / 4.2 ms.
> Final: prefill 1.38-2.40x eager llama (cold matrix 98-256 t/s), decode
> 2.5-3.1x (equal -n8), ~1.4-1.5x (equal -n64). Returns diminished -> pass
> complete; next levers in M6_RESULTS §5 (q6 GEMV scales/head, decode miss
> policy, GQA-8/fusion, speculative; IQ3_XXS deferred).

> **Round 22 note (IQ3_XXS family support):** IQ3_XXS/IQ3_S/IQ2_S grid/sign decode
> + Q5_K/Q8_0 across dense and MoE; tables from ggml-common.h. 0.6B IQ3_XXS ids
> exact vs llama (`--kv f16`), 5.6× prefill / 1.17× decode; 30B-A3B IQ3_XXS ids
> exact, prefill 2.82–4.56× and 64-gen 30.3–32.2 t/s vs llama 8.59–8.61 (12 GB
> model partly CPU on 8 GB card); 64-gen IQ decode faster than Q4_K_M. IQ prefill
> kernels byte-load (slower than Q4_K_M; optimize next); local S:\qwen4 models
> still require qwen35moe/ernie4_5-moe architectures.

> **Round 23 note (tokenizer/chat-template + ERNIE):** SentencePiece tokenizer
> (`tokenizer.ggml.model=llama`: scores, highest-score bigram merge, byte/user-
> defined tokens, `add_bos_token`, `add_space_prefix`, decode) added with an SPM
> unit test; ERNIE chat templates render via minijinja after rewriting
> `.startswith`/`.endswith` guards to functions. Verified: 38-token ERNIE chat
> prompt ids match llama-tokenize exactly; non-raw `inf run` applies the ERNIE
> template and generates; deterministic raw/chat prompts match llama greedy ids.
> Calibration works for IQ/ERNIE models (`inf calibrate` on 30B IQ3_XXS: 8
> prompts, 47,232 selections, 5 s; ERNIE: 21,222 selections, 9 s).
