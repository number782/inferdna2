# Operations: build, CLI, server, environment

This is the practical reference for building and operating inferdna2. For
model-specific architecture/numbers see [MODELS/](MODELS/); for current
status see [STATUS.md](STATUS.md). `inferdna2 --help` is authoritative for the
exact flag list.

## Build and prerequisites

- Windows 10/11 + AMD Adrenalin (Vulkan 1.4), Rust stable (edition 2024),
  `ash` raw Vulkan bindings, no Vulkan SDK required.
- GLSL compiler: vendored `tools/glslang/bin/glslang.exe` (or set
  `INF_GLSLANG` / put `glslang`/`glslangValidator`/`glslc` on `PATH`). The
  build script compiles every `shaders/*.comp` to SPIR-V (`--target-env
  vulkan1.3`); an invalid shader fails `cargo build`.
- `cargo build --release` → `target\release\inferdna2.exe`. Tests:
  `cargo test --release --workspace`. `inferdna2-qwen35-ref.exe` is a CPU
  reference tool for the Qwen35 hybrid math; `m0` runs hardware microbenchmarks.

## Model paths used on the dev machine

| Model | Path |
|---|---|
| Qwen3-0.6B | `models\Qwen3-0.6B-Q4_K_M.gguf` (0.37 GB), `models\Qwen3-0.6B-IQ3_XXS.gguf` |
| Qwen3-30B-A3B | `models\Qwen3-30B-A3B-IQ3_XXS.gguf` (11.38 GB; profile `models\Qwen3-30B-A3B-IQ3_XXS.gguf.profile.json` auto-loads), `models\Qwen3-30B-A3B-Q4_K_M.gguf` (17.28 GB) |
| ERNIE-4.5-21B-A3B | `S:\qwen4\ERNIE-4.5-21B-A3B-Thinking-UD-IQ3_XXS.gguf` (not currently on disk) |
| Qwen35-4B | `S:\qwen4\Qwen3.5-4B-UD-Q5_K_XL.gguf`; `S:\qwen4\Ornith-1.5-9B-uncensored.Q4_K_M.gguf` |
| Qwen35-MoE 35B-A3B | `S:\qwen4\Cyber-Tiel-Coder-35B-A3B-MTP-UD-IQ3_XXS.gguf` |
| Muse-Glimmer-1.5-30B | `S:\qwen4\Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_XXS.gguf`; draft `S:\qwen4\dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`; vision `S:\qwen4\mmproj-muse-glimmer-1.5-30b-f16.gguf` |
| Qwen4-35B-A3B **standard (UD-Q6_K_XL)** | `c:\llm\Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf` (+ shard 2; pass shard 1) |
| Qwen4-35B-A3B IQ3_XXS oracle | `S:\qwen4\qwen4-35b-iq3\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` (pass the first shard; shard 2 resolves automatically) |
| femto-mini-1.0_26B | `S:\qwen4\femto-mini-1.0_26B.gguf`; vision `S:\qwen4\mmproj-femto-mini-1.0_26B-Q8_0.gguf` (not wired yet) |

Other GGUFs under `S:\qwen4` (e.g. `deepseek2`, `gemma4`, `llama`, `lfm3`,
`minicpm5_moe`, `laguna`, `nemochonk`, older ternary files) are **not
supported** — see [STATUS.md](STATUS.md#models).

## Commands

| Command | Purpose |
|---|---|
| `inferdna2 info` | Device, queues, features, memory heaps, subgroup info |
| `inferdna2 m0` | Hardware microbenchmarks (PCIe, sync, ALU) |
| `inferdna2 gguf <model.gguf>` | GGUF/split-set metadata + tensor inventory |
| `inferdna2 q4 <model.gguf>` | qwen4exp plan: config, mHC/PLE/QSA/MoE roles, quant gaps |
| `inferdna2 flow <model.gguf>` | feature → capability → reusable module flow + gaps (round 114: Qwen4/Qwen35-MoE/Muse/femto-aware; `generic`/`partial`/`missing` rows are listed under gaps; wiring diagnostic, not a speed report) |
| `inferdna2 tok <model.gguf> <text…>` | Tokenizer round-trip/piece dump (`--chat`, `--think`) |
| `inferdna2 run <model.gguf> [opts]` | One-shot generation (`--raw`, `--max-new`, `--prompt`, `--prompt-ids`, `--ids-file`, `--dump-logits`, `--token-ids`) |
| `inferdna2 chat <model.gguf> [opts]` | Interactive multi-turn chat, streams tokens; `/exit /quit /clear /think` |
| `inferdna2 bench <model.gguf> [opts]` | Prefill/decode benchmark table (`--runs`, `--json`, `--prompt`, `--max-new`, spec stats) |
| `inferdna2 calibrate <model.gguf> [opts]` | MoE routing histogram → `<model>.profile.json` (`--out`, `--prompts-file`, `--max-new`) |
| `inferdna2 serve <model.gguf> [opts]` | OpenAI-compatible HTTP server (`--host`, `--port`, `--model-id`, `--max-tokens`, `--think`, `--quiet`, `--mmproj`) |

### Quick examples

```powershell
# Qwen3 / Qwen3-MoE
.\target\release\inferdna2.exe run models\Qwen3-0.6B-Q4_K_M.gguf --prompt "What is 2+2?" --max-new 32
.\target\release\inferdna2.exe run models\Qwen3-30B-A3B-IQ3_XXS.gguf --prompt "The capital of France is" --raw --max-new 16 --token-ids
.\target\release\inferdna2.exe chat models\Qwen3-30B-A3B-Q4_K_M.gguf --think --max-new 256
.\target\release\inferdna2.exe bench models\Qwen3-30B-A3B-IQ3_XXS.gguf --runs 1 --max-new 8 --json
.\target\release\inferdna2.exe calibrate models\Qwen3-30B-A3B-Q4_K_M.gguf --max-new 8

# Qwen35 / Qwen35-MoE
.\target\release\inferdna2.exe run S:\qwen4\Qwen3.5-4B-UD-Q5_K_XL.gguf --prompt "The capital of France is" --raw --max-new 8
.\target\release\inferdna2.exe run S:\qwen4\Cyber-Tiel-Coder-35B-A3B-MTP-UD-IQ3_XXS.gguf --prompt "The capital of France is" --raw --max-new 8 --ctx 4096

# Muse (CPU + Vulkan offload; DFlash2; vision)
.\target\release\inferdna2.exe run S:\qwen4\Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_XXS.gguf --prompt "The capital of France is" --raw --max-new 8
.\target\release\inferdna2.exe run <muse> --prompt "The capital of France is" --max-new 32 --spec draft --draft S:\qwen4\dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf --spec-k 14
.\target\release\inferdna2.exe run <muse> --prompt "Describe this image." --mmproj S:\qwen4\mmproj-muse-glimmer-1.5-30b-f16.gguf --image shot.png --max-new 64

# Qwen4 standard = UD-Q6_K_XL; chat/default mode = GPU QSA + GPU MoE + snapshots
$q6 = 'c:\llm\Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf'
.\target\release\inferdna2.exe run $q6 --prompt "The capital of France is" --raw --max-new 32 --token-ids --ctx 4096
.\target\release\inferdna2.exe run $q6 --prompt-file .\long_prompt.txt --raw --max-new 32 --ctx 40960   # long prompts from a UTF-8 file; logs prompt token count
.\target\release\inferdna2.exe tok $q6 --file .\long_prompt.txt   # count/tokenize a text file without loading the GPU
.\tools\ref\qwen4_serve.ps1 -Ctx 4096 -Port 8080                     # auto: fast <=8192 ctx (37 slots, ~20.9-21.9 cold / ~26 repeat t/s, Q4HS snapshots, head int8), chat above; short prompts
.\tools\ref\qwen4_serve.ps1 -Mode chat -Ctx 4096 -Port 8080          # parity/long prompts: GPU QSA+MoE, 41 slots quiet = 18.1 t/s, exact repeats; hybrid prefill p257 11.57 s / p617 27.63 s
.\tools\ref\qwen4_serve.ps1 -Mode fast -Ctx 4096 -Port 8080          # short prompts: host f32 QSA + CPU-share MoE (admit=4 decode / 12-16 prompt) + head int8 = ~21 cold / ~26 repeat; prefill p61 ~2.8 s, p257 13.93 s, p617 37.7 s
.\tools\ref\qwen4_serve.ps1 -Mode fast -FastQsa q8 -Ctx 4096         # host QSA q8-emulated: France matches llama/GPU q8; 17.8-18.7 t/s (CPU-Q8K noise)
.\tools\ref\qwen4_serve.ps1 -Mode chat -Hybrid -HeadQ6 -Ctx 4096    # chat + row-split hybrid GDN MoE + Q6_K int8 head (-117.5 MiB; 38 slots at ~6.2 GiB free, ids identical); -BatchCpuMoe forces all-CPU batch MoE
.\target\release\inferdna2.exe serve $q6 --ctx 4096 --port 8080      # auto 32-slot cache; repeat prompts cached (snapshots); 16.8 t/s
$env:INF_SERVE_LOG_STDERR='1'; ...   # restore stderr logging for serve (default: [serve] status + model line to stdout; engine init diagnostics stay stderr)
$env:INF_QWEN4_CACHE_SLOTS='41'; .\target\release\inferdna2.exe serve $q6 --ctx 4096 --port 8080   # quiet desktop: 18.1 t/s (6.31 GiB; needs ~7.0 GiB free)
$env:INF_QWEN4_CACHE_SLOTS='38'; $env:INF_QWEN4_HEAD_Q6='1'; .\target\release\inferdna2.exe serve $q6 --ctx 4096 --port 8080   # Q6_K int8 head: 38 slots at ~6.2 GiB free, 17.4 t/s; ids identical to Q8 int8 head
$env:INF_QWEN4_CACHE_SLOTS='36'; .\target\release\inferdna2.exe serve $q6 --ctx 4096 --port 8080   # 36 slots (17.7 t/s) if less free VRAM; launcher auto-picks 41/38/36
$env:INF_QWEN4_HOST_MOE='1'; $env:INF_QWEN4_CPU_SHARE='1'; $env:INF_QWEN4_CACHE_SLOTS='37'; $env:INF_QWEN4_QSA_HOST_Q8='0'; .\target\release\inferdna2.exe serve $q6 --ctx 4096 --port 8080  # fast f32 QSA + Q4HS snapshots (~21 cold/~26 repeat; admit=4 decode, 12 prompt >=128 tok; 128-gen 22.9; head int8 default)
$env:INF_QWEN4_DENSE_I8='0'; ...   # restore f32-x Q8_0 head (int8 head is default; int8 GDN was dropped: near-tie flip)
$env:INF_QWEN4_HOST_MOE='1'; $env:INF_QWEN4_CPU_SHARE='1'; $env:INF_QWEN4_CACHE_SLOTS='37'; $env:INF_QWEN4_QSA_HOST_Q8='1'; .\target\release\inferdna2.exe serve $q6 --ctx 4096 --port 8080  # opt-in q8-emulated host QSA (France=llama; 18.1)
$env:INF_QWEN4_CACHE_SLOTS='24'; .\target\release\inferdna2.exe serve $q6 --ctx 32768 --port 8080  # GPU QSA 400 MiB (24-32 slots)
$env:INF_QWEN4_CACHE_SLOTS='24'; .\target\release\inferdna2.exe serve $q6 --ctx 65536 --port 8080  # GPU QSA 800 MiB (24 slots; 32 fails QSA alloc)
$env:INF_QWEN4_CACHE_SLOTS='20'; .\target\release\inferdna2.exe serve $q6 --ctx 131072 --port 8080 # GPU QSA 1600 MiB (20 slots quiet / 16 safe; 24 fails)
$env:INF_QWEN4_QSA_KV='f16'; .\target\release\inferdna2.exe run $q6 --prompt "The capital of Germany is" --raw --max-new 8 --ctx 4096  # near-lossless QSA; +50 MiB -> 36 slots
$env:INF_QWEN4_HOST_MOE='1'; .\target\release\inferdna2.exe run $q6 --prompt "…" --raw --max-new 32 --ctx 4096   # f32 host QSA/host MoE baseline 18.4 t/s @36 (no CPU-share)
$env:INF_QWEN4_HOST_MOE='1'; $env:INF_QWEN4_HOST_MOE_GPU_QSA='1'; $env:INF_QWEN4_CPU_SHARE='1'; .\target\release\inferdna2.exe run $q6 --prompt "…" --raw --max-new 32 --ctx 4096   # experimental host MoE + GPU QSA (17.2 t/s @36 short; snapshots allowed)
$env:INF_QWEN4_CACHE_SLOTS='36'; .\target\release\inferdna2.exe run $q6 --prompt $p257 --raw --max-new 2   # default grouped CPU mmap MoE prefill: p257 9.78 s / p617 22.38 s; INF_QWEN4_BATCH_CPU_MOE=0 restores GPU batch; INF_QWEN4_BATCH_HYBRID=1 row-splits (10.65 / 25.01 s)
$env:INF_QWEN4_BATCH_HYBRID='1'; $env:INF_QWEN4_CACHE_SLOTS='41'; .\target\release\inferdna2.exe run $q6 --prompt "…" --raw --max-new 8   # row-split hybrid GDN MoE (odd rows CPU, even rows GPU cache, overlapped; QSA all-GPU); p257 11.57 s, p617 27.63 s; INF_QWEN4_BATCH_HYBRID_MOD=3 for 1/3 CPU
# Qwen4 native MTP (opt-in feature, slower than baseline; requires --features qwen4-mtp build):
cargo build --release -p inferdna2-cli --features qwen4-mtp
.\target\release\inferdna2.exe run $q6 --spec mtp --mtp 'c:\llm\mtp-Qwen4-35B-A3B-Q8_0.gguf' --spec-k 2 --prompt "The answer to 2+2 is" --raw --max-new 16   # ~6.5 tok/s (GPU head + argmax; host draft ~150 ms/round); Q4SN snapshot rollback; greedy-only; add $env:INF_QWEN4_MTP_GPU_ARGMAX='1' for 8 B argmax readback
$env:INF_QWEN4_HEAD_Q6='1'; .\target\release\inferdna2.exe run $q6 --prompt "The capital of Germany is" --raw --max-new 8   # Q6_K output head (Q8_0→Q6_K): 515→398 MiB, −117.5 MiB; ids identical; +3.5–6.5 s load
.\target\release\inferdna2.exe mtpcheck $q6 --mtp c:\llm\mtp-Qwen4-35B-A3B-Q8_0.gguf --prompt "The capital of France is" --max-new 16   # MTP math/acceptance probe (host reference; --spec mtp not wired yet)

# Qwen4 IQ3_XXS oracle / reference path (unchanged)
.\target\release\inferdna2.exe run S:\qwen4\qwen4-35b-iq3\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --prompt "The capital of France is" --raw --max-new 8 --token-ids --dump-logits
$env:INF_SNAP_DEBUG='1'; .\target\release\inferdna2.exe serve <qwen4-iq3> --ctx 4096 --port 8080
$env:INF_QWEN4_HOST_QSA='1'; .\target\release\inferdna2.exe run <qwen4-iq3> --prompt "…" --raw --max-new 8   # f32 reference attention

# femto-mini (CPU reference; slow)
.\target\release\inferdna2.exe gguf S:\qwen4\femto-mini-1.0_26B.gguf
.\target\release\inferdna2.exe tok  S:\qwen4\femto-mini-1.0_26B.gguf "The capital of France is"
.\target\release\inferdna2.exe run  S:\qwen4\femto-mini-1.0_26B.gguf --raw --prompt "The capital of France is" --max-new 8 --token-ids
```

### Common model flags

- `--ctx <n>` — KV/context length (default 16384 MoE/Qwen4, 4096 dense/Muse;
Qwen4 GPU QSA supports up to 131072 (800 MiB state at 65k → 24 slots; 1600 MiB at 131k → 20/16 slots), above → host QSA fallback; positions >32k: kernel bench 32772 set-exact (7.7e-7), 33000 attention 2.8e-4 with 37/512 near-cutoff pool swaps from f32 indexer accumulation (1.4e-4) — near-tie, not a kernel bug; e2e long positions not exercised, prefer ctx ≤32768 or host QSA for strict long-position parity; ctx131072 compact serve with 20 slots: short_cold 14.2 t/s, p61_repeat 0 ms cached=61).
- `--kv <q8|f16|q4>` — KV format (default q8; q4 for 128K Qwen3 path).
- `--chunk <n>` / `--moe-chunk <n>` — dense / grouped MoE prefill chunk sizes
  (defaults 128 / 512; 0 = token-by-token for MoE).
- `--expert-cache-mib <n>` — Qwen3-family MoE VRAM expert-cache budget
  (**default 6144 since round 132**; auto-capped to fit; qwen35moe uses
  `INF_Q35MOE_CACHE_MB`, default 4096). r130 tuning (IQ3_XXS 24-gen
  36.20→34.75 ms/step) validated on **128-gen** in r133: IQ3 5632/65 slots →
  6144/69: 32.2→**31.3 ms/step**, misses 18.90→15.46/tok (**−18.2 %**), upload
  5245.5→4332.1 MB (**−17.4 %**), 128/128 ids identical to r130 baseline;
  Q4_K_M 40→42 slots: 43.3→**41.1 ms/step**, misses 43.24→37.72 (**−12.8 %**),
  upload 18.8→16.7 GB (**−11.3 %**), 128/128 identical. Clean Q4 decode is
  42–46 ms/step (r132's 142–813 ms was IO/co-tenant confounded); Q4 one-shot
  wall still dominated by arena preload. **Near-tie verdict (r133, 33 runs):**
  24-gen 11/11 identical; Q4 64-gen at 41 slots flips at tokens 61–63 for 5/5
  runs (`due to Rayleigh scattering` → `due to the scattering of`); 128-gen
  IQ3 p2 at 67/68 slots flips at 124/36 — layout-deterministic and coherent,
  not corruption. If long greedy output must match the old 5632 layout, pass
  `--expert-cache-mib 5632` (65/40 slots matched every r133 prompt/length);
  default 6144 stays. `INF_MOE_CACHE_FIT=1` raises the request to current fit
  (≤ one slot/expert) — **opt-in, default off**: 6144 already reaches the same
  slots (or better) with fewer failed allocs (fit only adds 1–3 attempts;
  leaves little free VRAM); `=0/off/false/no` disables. Protect/preload/
  prefill-scoring changes gave no gain. Reports `qwen3_cache_r133.md`,
  `qwen3_cache_tune_r130.md`.
- `--yarn-factor`, `--yarn-orig-max`, `--yarn-beta-fast/slow`, `--yarn-mscale`,
  `--yarn-low/high/attn-factor`, `--no-yarn` — YaRN RoPE scaling (auto when
  `--ctx` > native; dense/Qwen3/Qwen35 only).
- `--profile <path>` — MoE expert profile JSON (auto `<model>.profile.json`;
  `""` disables).
- `--cpu-share <n>` — CPU-compute n threads of missed MoE experts (Q4_K/Q6_K;
  default off).
- `--spec <off|prompt|draft|auto|mtp>`, `--draft <gguf>`, `--spec-k <n>`,
  `--spec-ngram <n>` — speculative decoding; see [STATUS.md](STATUS.md).
- `--ngl <n>` — Muse layer offload count (default 31 + GPU head; 0 CPU-only).
- `--mmproj`, `--image`, `--image-max-tokens` — Muse vision (`run`/`chat`;
  requires chat template, i.e. no `--raw`).
- Sampling: `--temp`, `--top-k`, `--top-p`, `--min-p`, `--repeat-penalty`,
  `--presence-penalty`, `--frequency-penalty`, `--seed`, `--stop`, `--stop-id`.
- Qwen4 has no extra CLI flag for its K/V format; use `INF_QWEN4_QSA_KV=f16`.

## Serving

`inferdna2 serve <model.gguf> [--host 127.0.0.1] [--port 8080] [--model-id id]
[--max-tokens 256] [--ctx N] [--mmproj <clip.gguf>] [--spec …] [--draft …]
[--think] [--quiet]`

Endpoints:

- `GET /health` → `{"status":"ok","model":"<id>","backend":"inferdna2"}`
- `GET /v1/models` → loaded model `id`; **also lists sibling GGUFs in the same
  directory** (including shards/mmproj) even though only the loaded model is
  served; the request `model` field is echoed but not used for routing.
- `GET /slots` (round 119) → JSON snapshot/prefix view: `object:"list"`, `model`,
  `data` (one entry per retained snapshot: `id`, `pos`, `tokens`, `bytes`,
  `kind` = `prefill`/`end`/`boundary`, `last_used`), pool limits
  (`snapshot_entries`, `snapshot_bytes`, `snapshot_budget_bytes`,
  `snapshot_budget_mib`, `snapshot_max`), `cached_prefix_tokens` (live KV
  length), and counters (`requests_total`, `generated_tokens_total`,
  `queue_depth`, `errors_total`).
- `GET /metrics` (round 119) → Prometheus text (`text/plain; version=0.0.4`):
  `inferdna2_up`, `_uptime_seconds`, `_requests_total`, `_errors_total`,
  `_prompt_tokens_total`, `_cached_prompt_tokens_total`,
  `_generated_tokens_total`, `_queue_depth`, `_cached_prefix_tokens`,
  `_snapshot_entries`, `_snapshot_bytes`, `_snapshot_budget_bytes`,
  `_snapshot_max`, and `_last_{prompt_tokens,cached_prompt_tokens,prefill_ms,
  decode_ms}`. Counters update after each queued job finishes; `/slots` and
  `/metrics` never wait on the generation worker — they read the last
  published state even while a job is running.
- `POST /v1/chat/completions` — `messages` (OpenAI roles; Muse `image_url`
  content parts when `--mmproj`), `max_tokens`, sampling fields, `stop`,
  `stop_token_ids`, `stream`, `enable_thinking` / `chat_template_kwargs`,
  `response_format` (`{"type":"json_object"}`, `{"type":"json_schema",...}` or `{"type":"text"}`; see below), `tools`/`tool_choice`, `logit_bias` and `n` (below).
- `POST /v1/completions` — `prompt`, same sampling/stop/stream fields; also
  accepts `response_format` and `n`.
- **Constrained JSON object (round 123):** `response_format: {"type":
  "json_object"}` (or `{"type":"text"}` = normal) makes the server decode by a
  byte-level JSON grammar (`json_grammar.rs`): each step only vocabulary tokens
  whose raw bytes keep the output a valid prefix of some JSON **object** are
  allowed; all other logits are masked to `-∞` before sampling. The root must
  be an object (`{}`), nested objects/arrays/strings/numbers/booleans/null and
  escapes are supported; EOS/EOT are allowed only after the root object closes
  (trailing whitespace is fine). Streaming works (SSE deltas assemble the JSON
  text). Works on chat and completions; BPE tokenizers only (SPM rejected),
  `--spec off` required. Rejected with **400**: unknown `response_format.type`;
  `logprobs` + `json_object`; `stop`/`stop_token_ids` + `json_object`
  (`json_schema` is supported for a subset; see round-129 bullet below). It validates JSON **syntax only** (no schema/keys), and hitting
  `max_tokens` before the root closes yields truncated (invalid) JSON with
  `finish_reason: "length"`. Allowed-token sets are cached per distinct parser
  state; raw token bytes are cached per process after the first JSON request.
  Live Qwen3-0.6B Q4 (0.13–0.35 s/request): `{"name": "Alice", "age": 25,
  "city": "New York"}`; `{\n  "capital": "Paris"\n}`; nested array + numbers
  (`count/ratio/ok/nothing`); Japanese `"greeting": "こんにちは"`; streaming
  `{"answer": "4", "confidence": 0.95}`; 400s for json_schema/yaml/
  json+logprobs/json+stop; plain chat unchanged. Qwen4 live retested round 125
  on the full GPU path (248,320 vocab): `{"capital": "Paris", "country":
  "France"}` (2.19 s), `{"city": "東京", "country": "日本", "greeting":
  "こんにちは"}` (1.80 s), nested `items` of 3 `{name, price}` objects (3.94 s)
  — all valid JSON, finish `stop` (the round-123 attempt had hit transient
  `vkAllocateMemory`; retries that fall back to CPU/host QSA are not valid
  measurements). Round-126 differential fuzz (9 tests, ~4.4M exhaustive cases +
  random/mutation/chunking) found no FSM bug; three **value-layer gaps** are
  intentional syntax-only behaviour: raw non-UTF-8 bytes in strings (partial
  UTF-8 tokens), unpaired `\uXXXX` surrogates, and f64-overflowing numbers.
- **Schema-constrained JSON (round 129; r132/r133/r134 extensions):**
  `response_format: {"type":"json_schema","json_schema":{"name":str?,"schema":{...},
  "strict":bool?}}` compiles the schema to an order-preserving byte NFA + token
  mask (streaming chat+completions). Supported: root/nested `object`
  (declaration-order emission, `required`, boolean `additionalProperties`),
  `array` (single `items`, `minItems`/`maxItems`), scalar
  `string`/`number`/`integer`/`boolean`/`null`; scalar `enum`/`const`;
  Unicode `minLength`/`maxLength`; exact-decimal numeric bounds (draft-07 +
  draft-04 boolean); `minProperties`/`maxProperties`; **`pattern`** (regex
  subset: literals incl. non-ASCII, `.`, `* + ? {m,n}` ≤64, classes/negated,
  `|`, groups, `^`/`$`, `\d \w \s \D \W \S`, `\n \r \t \f \v \0
  \xHH \uHHHH`, escaped metas, **`\p{...}`/`\P{...}`** general categories/
  scripts/binary props Unicode 16, **`\b`/`\B`**; lookaround/backrefs/flags/
  named groups/`\p` invalid names/lazy/stacked/`[]` → 400; ≤1024 chars/≤4096
  states); **`format`** date-time/date/time/email/uuid/ipv4/ipv6/hostname;
  **`multipleOf`** exact decimal (0/negative 400; ≤12 sig digits/exp ±12);
  **`uniqueItems`** scalar arrays (objects/arrays 400); **`anyOf`/`oneOf`**:
  scalar literals **or object/array branches** (union machine; `oneOf` only
  when branches provably disjoint, else 400 `may overlap`; mixed literal+
  object+array unions allowed; unconstrained scalar branch 400); **`allOf`**:
  scalar merge or object/array merge (object: property union in first-
  appearance order, recursive property intersection, `required` union,
  `additionalProperties` AND, min/maxProperties tighten; array: items
  intersection, min/maxItems; `anyOf`/`oneOf` branches distributed; closed-
  branch forbidden required property / incompatible property intersection →
  400; no schema-valued `additionalProperties`/`patternProperties`); **`not`**:
  scalar literal exclusion only (object/array/non-literal → 400); **leading
  whitespace cap 32 bytes** in both json_object/json_schema. `title`/
  `description` ignored. Unsupported keywords (400): `$ref`, `$defs`/
  `definitions`, `nullable`, `default`, `examples`, `$schema`, `prefixItems`,
  `contains`, `propertyNames`, `if`/`then`/`else`, `dependent*`, tuple items,
  schema-valued `additionalProperties`, unknown keywords; `const`/`enum`+
  constraints; unsatisfiable bounds/counts; missing `type`; array without
  `items`; nesting >32; invalid wrapper; `anyOf`+`oneOf`; `allOf`+`anyOf`/
  `oneOf`; `not` on object/array; lookaround/backrefs. Also 400: `tools`+
  json_schema, `logprobs`+json_schema, `stop`/`stop_token_ids`+json_schema;
  greedy `--spec`+schema 500 `--spec off`. No trailing whitespace after root.
  **Tests:** json_grammar **58** (46+12), serve **116**; **live r134:**
  `r133_schema_live.py` **54/54** (`r134_schema_live_run.log`) + new
  `r134_schema_live2.py` **16/16** (`r134_schema_live2_run2.log`: object
  anyOf/oneOf/allOf, array anyOf/allOf, `^\p{L}+$`, `^\bcat\b$`, 400
  matrix). Reports `json_schema_r134.md`, `json_schema_r133.md`.
- **Assistant token-id history (rounds 131–133):** chat requests remember
  exact generated content ids keyed by assistant text (`INF_TOKEN_HISTORY`
  cap default 64; `0` disables; `INF_TOKEN_HISTORY_DEBUG=1` logs
  `[history] sanitize/record` + whether `ids == re-encode`). Matching plain
  assistant history before the last user is replaced by unique PUA sentinels
  (`U+E000 DSHTOK{nonce}_{k} U+E001`), rendered, then recorded ids spliced
  back (`Tokenizer::encode_with_overrides`). Enabled only for `qwen3*`,
  `qwen35*`, `qwen4exp`, `ernie4_5-moe`; **Qwen4 r133 tool-call turns:** for
  qwen4exp, assistant turns with `tool_calls` (prose + XML) are recorded
  keyed by canonical (content, ordered name+arguments) and replayed by
  replacing content with sentinels + clearing tool_calls; applies before the
  last user and for tool-result follow-ups; safety: caller-edited content/
  order never matches, and `tool_history_order_safe` skips the only case
  where clearing tool_calls would reorder tool results. **Round-134 think
  turns:** Qwen3/Qwen3-MoE thinking turns record/replay full raw turn ids
  incl. hidden reasoning (runtime-gated by `think_template_compatible`;
  replay at assistant content when current request thinks and content
  matches exactly; unmatched/edited → canonical fallback; fixes pre-existing
  Qwen3 plain-template split render error). Qwen3 live: turn1 146 gen,
  turn2 prompt 188 cached **168** ON vs 22 OFF; edited → cached 22 fallback.
  **Qwen4 effort-high and Qwen3.5 remain excluded** with template evidence
  (Qwen4 history emits `assistant\n thinking` + fixed ` réponse` while
  generation has reasoning then ` resposta`; Qwen3.5 history strips think
  scaffold) — `serve_r134.md`. **Live r133
  Qwen4 3-turn tool conversation:** `record tool ids=37/35/59`,
  `tool sanitize total_overrides=1/2/1`, answers and calls identical ON/OFF
  (`The current weather in Paris is: ...`; `I'll get the weather for Rome
  now.`), cached ON==OFF (turn2 245, turn3 308 — canonical ids; delta 0).
  **Positive non-canonical demo (r132):** Qwen4 turn1 `logit_bias {"284":25}`
  (token `"is"`)×24 temp 0.6 seed 1 → 24 generated ids vs 12 re-encoded;
  turn2 cached **ON 59 vs OFF 36 (+23)**, new 22 vs 33, identical answers;
  canonical generations remain delta 0; Qwen3 non-think cannot benefit
  (scaffold). Reports `token_history_r132.md`.
- **Logprobs (round 121; streaming round 132):** chat accepts `logprobs: true`
  and optional `top_logprobs: 0..20`; completions accepts `logprobs: N` (0 =
  off; N top alternatives). Both supported with `stream: true` on the baseline
  (non-tools/non-spec) path: chat content chunks carry `logprobs:
  {"content":[{token, logprob, bytes:null, top_logprobs:[{token, logprob,
  bytes:null}]}]}` — one entry per generated token even when visible deltas
  merge/hold back (entries buffered, flushed with next content chunk; leftovers
  in a trailing empty-delta chunk); role/finish `logprobs:null` when requested.
  Completions chunks carry `{"tokens":[...], "token_logprobs":[...],
  "top_logprobs":[{token: logprob}]}`; finish `logprobs:null` + usage. Non-
  logprobs stream shapes unchanged; non-stream shapes unchanged. Values are
  log-softmax of the raw logits before temperature/penalties; `bytes` null.
  **Still 400:** tools+stream+logprobs, constrained json_object/json_schema +
  logprobs (stream+non-stream), spec+logprobs (existing Session error),
  echo+logprobs/top_logprobs (prompt-position logits unavailable), n>1+stream
  was 400 but is **now supported** (see below). Live r132: 22 requests all
  pass (entry count == completion_tokens, max|Δlogprob| = 0; emoji merge).
- **Streaming `n>1` (round 133):** `n` 1..=8 now works with `stream:true` on
  chat and completions (`n=1` legacy path byte-identical). Choices generate
  sequentially from the same prompt (seed `seed+i` if sampled), SSE chunks
  carry per-choice `index` grouped ascending: chat role → content/tool deltas
  (or logprobs) → finish per choice; completions text/tool/logprob deltas →
  finish per choice; per-choice tool-call ids use `stamp+i`; then a final
  `choices:[]` chunk with aggregate `usage` (prompt counted once, completion
  summed) + `[DONE]` (n=1 keeps usage on finish). Invalid n → 400; error →
  SSE error + `[DONE]`. Live r133: chat n=2 greedy, n=2 sampled temp 0.8 seed
  42, n=3+logprobs top2, tools auto n=2 (distinct ids), completions n=2
  sampled / n=3 greedy / n=2+logprobs; assembled per-choice content/logprobs
  equal non-stream; usage equal; n=1 unchanged.
- **`tool_choice` enforcement (round 133):** `"required"` requires ≥1 call
  (all names must be supplied tools); named
  `{"type":"function","function":{"name":...}}` requires ≥1 call and all
  calls use that name (prompt tool list filtered to it). Up to 3 attempts:
  attempt 0 normal; attempts 1–2 append a directive to the last user message;
  responses validated via `parse_tool_response` (Qwen3 JSON + Qwen4 XML);
  streaming enforced requests are buffered per attempt, validated, then emitted
  as incremental chunks (auto stays incremental). Exhaustion: non-stream **500**
  `tool_choice 'required'/'<name>' was not satisfied after 3 attempts (last
  failure: ...)`; stream SSE error + `[DONE]`. Applies per choice for n>1;
  `auto`/absent/`none` unchanged; required-without-tools / unknown-name 400
  unchanged; retry log `[serve] tool_choice enforcement: attempt k/3 failed
  (...); retrying`. Live r133 Qwen3 and Qwen4: required/named/auto/none
  non-stream+stream pass; failure matrix (max_tokens=1) returns 500 / SSE
  error; auto prose stays prose; none suppresses calls.
- **`echo` + prompt-position logprobs (round 134, completions):** `echo:true`
  prepends prompt text (string / first string / decoded token-ids) to each
  choice's `text`, and as the first per-choice chunk in streaming; works with
  n>1 and stop strings; `usage` counts generated tokens only. **`echo:true` +
  `logprobs`/`top_logprobs` is now 200** (was 400): prompt entries + generated
  entries in `tokens`/`token_logprobs`/`top_logprobs`; first prompt token
  `null` (token text present); prompt token j≥1 = `log_softmax(logits after
  prompt[j-1])[prompt[j]]`; `top_logprobs` maps aligned. Implemented by
  forcing a token-by-token prompt replay (`reuse=0`, `logprobs`-like replay
  path; batched prefill not used) and then normal generation from the final
  prompt logits. Generated logprobs are self-consistent with that replay and
  greedy tokens/top-1 equal normal prefill; numeric drift first 0.003858 /
  max 0.036059 (Qwen3-0.6B), Qwen4 short 0 / long 0.001982; replay repeat
  byte-identical; prompt logprobs identical across max_tokens. Cost: 44-tok
  prompt 28 ms batched vs 278 ms replay (~10×; wall 53→303 ms). `echo+logprobs:0`
  off; `echo:false` + logprobs generated-only unchanged; `echo` text-only
  unchanged; chat unaffected; constrained+logprobs and tools+stream+logprobs
  remain 400. Live r134: A1–A9 + streaming n=1/n=2 echo chunks + kept 400s
  (`r134_serve_live_root.log`).
- Error responses: JSON `{"error":{"code":400,"message":"…","type":"invalid_request_error"}}`.

Behaviour and limits:

- **Single-flight worker:** one generation at a time; concurrent requests
  queue FIFO. One model per process, no hot-swap, no auth, no batching.
- **Prefix/KV reuse:** Qwen3/30B/Qwen35/Muse use KV rollback/snapshots; Qwen4
  uses `Q4SN` full-state snapshots (identical prompt ≈ full reuse; multi-turn
  reuse to the assistant-header boundary; `INF_SNAP_DEBUG=1` logs save/restore
  positions, bytes, ms). Host fallbacks for Qwen4 disable snapshots.
  Qwen4 chat prompts use the real GGUF template (round 114: 28 tokens for
  `"The capital of France is"`, system line `Reasoning effort is set to off.`;
  `--think` sets effort high). Serve tests: req1 1548 ms (`cached_tokens=0`),
  identical req2 297 ms (`cached_tokens=28`, prompt 0 ms); multi-turn turn 2
  (53-token prompt) restores pos=35 → `cached_tokens=35/53`, 971 ms vs fresh
  2430 ms, same `"The capital of Germany is **Berlin**."`; prefill/end snapshot
  save ≈ 38–44 ms, restore ≈ 16 ms. Long-prefix real-template test (round
  115): 72-token user1 / 95-token turn-2 restores pos=77 →
  `cached_tokens=77/95`, 989 ms vs fresh 3864 ms, same content; 67.1 MB
  snapshot, restore 15.2 ms. Round-111 numbers (17/17, 13/40, 64/90) were
  measured with the built-in ChatML fallback prompt. **Round 118 multi-track:**
  snapshots are keyed by token prefix in one LRU pool
  (`INF_SNAP_CACHE_MIB`/`INF_SNAP_MAX`); several conversation tracks stay warm
  and switching back restores them. Live run (ctx 1024): A cold 28/0 1477 ms;
  B 16/28 704 ms; A again 28/28 298 ms; A turn-2 35/53 873 ms; B again 28/28
  298 ms; B turn-2 35/52 715 ms. Draft-attached sessions only restore snapshots
  along the live KV sequence. `INF_SNAP_DEBUG=1` logs `restore pos=… (N tracked)`
  and `cache entries=… bytes=…` (with `INF_SNAP_DEBUG=1` it adds one line per
  stored snapshot). **Round 120 persistence:** set `INF_SNAP_DIR=<dir>` to
  persist prefill/end snapshots as `<dir>/snap-<hash>.bin` and reload matching
  ones at startup (boundary checkpoints stay RAM-only). Files carry canonical
  model path, arch, ctx, kind, pos, tokens, logits and state bytes; other
  model/ctx/versions are skipped (not deleted); newest mtime wins duplicates;
  LRU-evicted files are deleted; `reset()` is memory-only. Live two-process
  test: run 1 A+B → 4 files / 270,296,292 B; fresh process loaded 4 and A
  repeat restored 28/28, B repeat 28/28, A turn-2 35/53 cached, same content;
  restores ~16 ms, saves ~37–47 ms.
- **Speculation:** greedy (`temperature 0`) requests only; Muse DFlash2
  disables prefix reuse; prompt-lookup reuses; `--spec mtp` qwen35 + opt-in Qwen4 (`qwen4-mtp` feature).
- **Vision:** Muse only; `image_url` accepts `data:image/...;base64,`,
  `file://`, or a local path; **no HTTP fetch** server-side.
- **Not implemented / closed (round 134):** general JSON Schema beyond the
  subsets above (lookaround/backrefs, schema-valued `additionalProperties`/
  `patternProperties`, tuple items, `not` on objects/arrays, `uniqueItems`
  objects/arrays); arbitrary grammar / tool-call grammar; Qwen4 effort-high
  and Qwen3.5 think-turn history (template scaffold evidence); multi-user
  auth/rate limiting; Qwen4 DFlash2 and MTP speed (blk.40 opt-in feature wired
  with GPU head/argmax + Q4SN rollback, but still ~6.5 tok/s vs 15.6 non-spec —
  GPU draft `eh_proj` divergence + prompt catch-up + batched verify remain),
  Qwen4 grouped/async MoE and
  multi-row mHC-down kernel, cache slots >90 (hard u32 4 GiB cap); Muse
  draft-on-GPU (VRAM 1.75 GB > free ~1.2 GB), faster IQ3_XXS GEMM variants
  (all tested parity-clean but slower/noise); Qwen35-MoE batched MTP
  (r134 retry with k adaptation/resident/catch-up still net slower: P1 +3.7 %,
  P2 +22.7 %, P3 −7.1 %, aggregate +7.6 %; patch saved in
  `qwen35_mtp_r134.md`); multi-track donor snapshot sharing (measured:
  restore 14.8 ms / 4.4 % wall → not worth it); prompt-logprob replay cost
  (token-by-token; no batched prompt scoring). Supported now: `json_object`
  (123), `json_schema` subset (129/132/133/134 incl. object/array unions,
  `\p{...}`, `\b`), `tools`/`tool_calls` non-stream + incremental stream
  (126/127/131), `tool_choice` enforcement (133), `logit_bias` (127), `n`
  choices non-stream (130) and stream (133), streaming logprobs (132),
  `echo` + prompt-position logprobs (133/134), token history content
  (131/132), Qwen4 tool-call turns (133), Qwen3 think turns (134).
Typical timings on the dev box (loaded desktop): Qwen3-0.6B 17-token chat +
8 gen ≈ 0.10 s (repeat ≈ 0.096 s, 16/17 cached); Qwen3-30B IQ3 8-gen ≈ 0.4 s
after prompt; Qwen4 28-token chat + 8 gen ≈ 1.55 s cold / 0.30 s warm (repeat
identical prompt, `cached_tokens=28`); multi-turn turn-2 (53 tokens) 971 ms
with `cached_tokens=35/53` vs 2430 ms fresh; long-prefix turn-2 (95 tokens)
989 ms with `cached_tokens=77/95` vs 3864 ms fresh. Round-118 multi-track: A cold 1477 ms; B 16/28 704 ms; A again 28/28 298 ms; A turn-2 35/53 873 ms; B again 28/28 298 ms; B turn-2 35/52 715 ms (ctx 1024). Round-117 headless Qwen4
prefill (non-final tokens skip head/readback): 2058 prompt tokens 57.2 s (62.36 s
before; decode 35.5 ms/step), 512 tokens 13.54 s (14.79 s), 8-gen output identical;
serve snapshot reuse revalidated (repeat 28/28 294 ms, turn-2 35/53 893 ms).
Round-122 split-K q8 QSA attention (default on for n_sel>=64): 2058 prompt
56.94→52.56 s (decode 36.7→32.7 ms/step), 512 prompt 13.46→13.16 s, outputs
identical. Round-124/125 tiled scorer + radix select (sparse n_pool>=512):
4096-token prompt (ctx 8192) 113.68→110.36 s prefill, decode 34.8→31.3 ms,
both `" is Paris"`; 2058 prompt radix off→on 52.77→52.56 s, decode 32.7→32.3 ms,
both `" The capital"` (final runs full GPU QSA; transient alloc fallbacks
discarded). Round-128 quiet 8000-token prompt (ctx 8192, rows+radix on): prefill 213.3 s
(37.5 tok/s), decode 32.2 ms/step (224.1 s rows-off); 16000-token (ctx 16384):
451.8 s (35.4 tok/s), decode 34.5 ms/step; 32000-token (ctx 32768): 1026.5 s (31.9 tok/s), decode 41.2 ms/step,
output `" is Paris"`; 8k/16k output `" The capital"` (round-126 299.2 s 8k
run was under external load).
Round-111 fallback-prompt equivalents: 17-token 1.0 s cold / 0.64 s warm, 90-token
turn-2 with 64 cached ≈ 1.06 s vs 3.40 s fresh. First Muse request after a cold boot can be
dominated by mmap/disk reads (~9.6 s prompt).

## Environment variables

The full set is large; the ones worth knowing (defaults in parentheses):

**Build/runtime**
- `INF_GLSLANG` — path to glslang compiler.
- `INF_GPU_POLL=0` — disable device-coherent submit polling (falls back to
  fences; Qwen4 uses `PollSync` by default).

**Context / KV / snapshots**
- `INF_SNAP_STRIDE` (16; 0 = off), `INF_SNAP_KEEP` (8, 1–16),
  `INF_SNAP_DEBUG=1` — hybrid/Qwen4/Qwen35/Muse prefix snapshots (logs
  save/restore and multi-track cache entries/bytes). `INF_SNAP_CACHE_MIB`
  (default 2048) and `INF_SNAP_MAX` (default 48) bound the multi-track
  snapshot pool; least-recently-used entries are evicted (at least one is
  kept, even if it alone exceeds the byte budget). `INF_SNAP_DIR=<dir>` —
  optionally persist prefill/end snapshots to disk and reload matching ones at
  startup (see prefix-reuse notes; boundary checkpoints stay RAM-only; remove
  the dir to purge).
- `INF_SPEC_DEBUG=1` — per-step speculative diagnostics.

**Qwen4**
- `INF_QWEN4_QSA_KV=f16` (or `INF_QWEN4_QSA_F16=1`) — near-lossless f16 QSA
  K/V history (340 MiB @16k, 83 cache slots; 680/75 @32k) instead of q8 (200
  MiB, 87 slots / 400/82). `INF_QWEN4_QSA_GQA=1|auto` — opt-in GQA-shared
  long-context attention (validated, slower on RX 6600M; default 16-WG).
  `INF_QWEN4_QSA_SPLIT=0` disables split-K q8 QSA attention (round 122; default
  on, used when `n_sel >= 64` && not GQA/f16); `INF_QWEN4_QSA_SPLITS=2..8`
  (default 4) selects the split count. `INF_QWEN4_QSA_RADIX=0` disables the
  round-124 tiled scorer + radix top-k sparse selection (default on for
  `n_pool >= 512`, i.e. contexts above 2048 cells; bench 0.64→0.33 ms/layer at
  1024 pools and 4.89→0.79 ms at 4096 pools, host-visible bench pool; round-125
  4096-token prompt A/B: prefill 113.68→110.36 s, decode 34.8→31.3 ms, output
  identical; 2058: 52.77→52.56 s). Round-126
  row-oriented 8-heads/KV attention is **default on since round 128** (q8,
  `n_sel>=256`; `INF_QWEN4_QSA_ROWS=0` disables; `INF_QWEN4_QSA_ROWS_SPLITS=2..32`
  overrides auto 8/12). E2E A/B off→on (identical outputs): 2058 prefill
  52,134→50,905 ms / decode 30.1→29.4 ms; 4096 109,150→104,812 ms / 31.4→30.2 ms;
  8000 quiet 224.1→213.3 s / 33.0–34.0→32.2 ms.
  Note: `qsa_gpu_bench`
  module now has 3 ignored tests; run a single bench with `--test-threads=1`
  (or an exact filter) to avoid timing contention.
- `INF_QWEN4_MODEL <path>` — model path for the ignored Qwen4 oracle tests
  (`cargo test --release -p inferdna2-engine qwen4_ -- --ignored`).
- `INF_QWEN4_CACHE_SLOTS <n>` — explicit expert-cache slots (overrides the
  format/ctx auto-reserve; too high may make QSA state allocation fail →
  host QSA fallback).
- `INF_QWEN4_BATCH` — layer-major batched prefill (B=16, remainder m<B same
  path). **Default policy:** unset/empty → ON for prompt chunks **≥24 tokens**;
  `0`/`off`/`false`/`no` → force off; `1`/any other non-empty → force on.
  `INF_QWEN4_BATCH_DEBUG=1` logs `policy: mode=default|off|forced on=… ids=…
  default_min=24` + eligibility. GDN layers batch `attn_qkv_gate`/`ssm_out`,
  per-row mHC/beta/alpha/conv/delta/router/MoE/combine; QSA/PLE per row;
  snapshots clamp to boundaries. **QSA fast path (round 133, automatic):**
  device-local per-row `qsa_in` (five O slots), per-row prep/attention-output
  descriptor sets writing attention outputs into `batch_x` rows, batched `wo`,
  per-row BF16 projections, batched `wq`→`batch_o`→`qsa_in` one-copy burst,
  per-row combine reading `batch_o`; falls back to old loop when ineligible.
  Logs `[qwen4-batch] QSA fast path: device-local qsa_in rows, batched wq/wo,
  per-row BF16 + attention output sets`. **Numbers (greedy, identical):**
  2058 ctx8192 clean A/B base 45,176.8/45,039.9 → new **41,632.5/41,535.0 ms
  (−7.8 %)**; 4096 ctx8192 default-on **86,900.8 ms** (vs r132 96,945.8 ms,
  −10.3 %; r130 96,628.3), text `is Paris`; 32 ids `[11751,13]` same;
  snapshot/default serve PASS (`r133_snapshot_live_run2.log`: long1 cached
  16/new 46, long2 cached 62/62 0 ms same content, follow-up cached 67/new 21
  token path, `Paris, Berlin, Rome,` / `Madrid, Rome, Berlin,`). Cache slots
  >90 are **blocked by the hard u32 4 GiB−1 MiB cache offset cap** (clamp 90;
  4060 MiB/90 slots × 40 layers); raising needs u64/segmented offsets across
  MatRef/WBuf/kernels. Grouped/async MoE and multi-row mHC-down kernel are
  not implemented (see `qwen4_batch_r133.md`); Qwen4 MTP opt-in `qwen4-mtp`
  feature wired (GPU blk.40 head/argmax + Q4SN rollback; still slower than
  non-spec — see `docs/IMPLEMENTATION.md`), DFlash2 not wired.
- `INF_QWEN4_HOST_QSA=1` — reference host QSA attention (+ GPU MoE; no
  snapshots); `INF_QWEN4_HOST_MOE=1` — r105 host top-k/cache path
  (bit-exact reference; no GPU QSA); `INF_QWEN4_GPU_TRACE=1` — old host path
  with trace; `INF_QWEN4_GPU=0` — pure CPU reference.
- `INF_QWEN4_PROF=1` — per-token stage timings; `INF_QWEN4_MOE_STATS=1` —
  cache miss stats; `INF_QWEN4_DLD=6` — DLD option; `INF_QWEN4_THREADS`.
  Additional tuning toggles (`INF_QWEN4_MOE_DEFER`, `INF_QWEN4_MOE_NODMA`,
  `INF_QWEN4_NO_DOWN8`, `INF_QWEN4_NO_GATEUP_FUSE`, `INF_QWEN4_NO_MOE_BATCH`,
  `INF_QWEN4_GDN_OLD`) are for A/B diagnostics; see round handoffs.
- `INF_LOGITS_OUT=<path>` (with `--dump-logits`) — writes the full
  post-softcap logit vector (f32 LE) for oracle comparison.

**Qwen3 / MoE**
- `INF_MOE_POLL=0`, `INF_MOE_PREFILL`, `INF_MOE_OVERLAP`, `INF_MOE_PROTECT`,
  `INF_MOE_GROUP16_MIN`, `INF_MOE_GROUP16_Q6K`, `INF_MOE_ATTN_GQA=0`,
  `INF_MOE_GROUP_N64`, `INF_MOE_DECODE_OV`, `INF_MOE_PROF=1`,
  `INF_MOE_PROF_ATTN`, `INF_MOE_PROF_DECODE`, `INF_GEMM64`, `INF_GEMV_R4`.
  `INF_MOE_ROUTE_TRACE=<path>` writes JSONL per-(token,layer) expert routes
  (experts/hit/resident; round 126; default off, behavior unchanged).
  `INF_MOE_CACHE_FIT=1` auto-fits the expert cache to the device budget
  (round 130; opt-in, default off; `0/off/false/no` disables).
  `INF_TOKEN_HISTORY=<cap>` (serve; default 64; `0` disables) and
  `INF_TOKEN_HISTORY_DEBUG=1` control assistant token-id history (round 131;
  see Serving above).
- `INF_CPU_SHARE_MIN` / `INF_CPU_SHARE_MAX` / `INF_CPU_SHARE_DEBUG=1` —
  CPU-share limits/timings.

**Qwen35 / Qwen35-MoE**
- `INF_QWEN35_CPU=1`, `INF_Q35_BATCH` (default 16; 0 token-by-token),
  `INF_Q35MOE_BATCH=0`, `INF_Q35MOE_CACHE_MB` (default 4096, max 4096),
  `INF_Q35MOE_GROUP=0` (disable grouped routed MoE). **Batched MTP
  (r134):** not landed — opt-in `INF_Q35MOE_MTP_BATCH=1` patch tested net
  slower (P1 +3.7 %, P2 +22.7 %, P3 −7.1 %; aggregate +7.6 %; batched verify
  only wins at block m≥6, batched rollback replay flat 99–128 ms vs 35–40
  ms/token; default-cache 86 slots cannot fit resident slab + rollback
  backups → silently degraded); default sequential MTP unchanged; patch
  saved at `r134_q35mtp/r134_qwen35_mtp_batch.patch`.

**Muse**
- `INF_MUSE_THREADS` (default all logical CPUs, max 16), `INF_MUSE_BATCH`
  (16), `INF_MUSE_PROF=1`, `INF_MUSE_TILED=0`, `INF_MUSE_TILE_R`,
  `INF_MUSE_ECOQOS=1`, `INF_MUSE_Q8K=0`, `INF_MUSE_GPU_ATTN=0`,
  `INF_MUSE_GPU_ATTN_MIN` (64), `INF_MUSE_GPU_HEAD=0`, `INF_MUSE_ATTN_PAR=0`,
  `INF_MUSE_SILU_PAR=0`. **GPU verify is default ON since r134:**
  `INF_MUSE_GPU_VERIFY` unset/empty → on; `0/off/false/no/empty` → CPU
  baseline (allocation-free). Auto gate: GPU verify only for chunks
  `start >= 32` by default (`INF_MUSE_GPU_VERIFY_MIN_CTX` overrides; explicit
  `=1/on/...` forces all chunks `min_ctx=0`). Near-tie fallback: GPU row
  top1−top2 margin threshold **0.5** (`INF_MUSE_GPU_VERIFY_MARGIN`; 0
  disables) triggers a rollback-journal replay on the CPU-baseline path (full
  original token lists + `forward_one` decodes + normal prefill) so CPU-greedy
  is preserved (r131 case: verify2 CPU==GPU maxdiff 0.0, top1 11698 margin
  0.001802; fallback log `[muse-gpu-verify] near-tie fallback: ...`). r134
  19/19 sweep exact; p2 DFlash n16 gen 1960.4→1748.5 ms (−10.8 %), verify
  1413→1206 ms (−14.7 %), ids identical; short prompts (<32 ctx) run CPU
  baseline (near-tie prone, DFlash net loss); forced `=1` exact but slower on
  short near-tie prompts. `INF_MUSE_GPU_VERIFY_DEBUG=1` logs per-chunk
  margins. `INF_MUSE_GPU_PREFILL=1` prompt chunks **m≤16 by default**
  (`INF_MUSE_GPU_PREFILL_MAX` 1..64); `INF_MUSE_GPU_CHUNK_PROF=1` stage
  timers. Packed Q4_K DFlash draft (r133, automatic): 2.5 GiB RAM vs ~11,
  draft −22 %, 16-gen −8.2 %; GEMM variants aligned/n32/m8/LDS parity-clean
  but slower/noise → r131 kernel kept. Draft-on-GPU blocked by VRAM (1.75 GB
  > free ~1.2 GB); chunk attention ~30 ms. Reports `muse_verify_r134.md`,
  `muse_gpu_r133.md`.
- DFlash2: `INF_DFLASH_THREADS`, `INF_DFLASH_PROGRESS=1`,
  `INF_DFLASH_DEBUG=1`.

**Muse vision**
- `INF_VISION_THREADS`, `INF_VISION_PROGRESS=1`, `INF_VISION_ONLY=1`,
  `INF_VISION_DUMP=<dir>`.

**femto-mini**
- `INF_FEMTO_THREADS` (default available logical CPUs, cap 16),
  `INF_FEMTO_TRACE=1` (per-layer timings), `INF_LOGITS_OUT` as above.
- **GPU default since round 133:** `run`/`chat`/serve use the GPU forward by
  default (`FemtoCpu::open_default_gpu`; log `[femto] GPU forward backend...`
  + `[inferdna2] inkling2_loop GPU forward ...`); **`--femto-cpu`** or
  `INF_FEMTO_GPU=0/off/false/no` selects the CPU reference; `--femto-gpu`
  still forces GPU; any Vulkan init/alloc failure logs and falls back to CPU.
  LRU expert-slice cache: `INF_FEMTO_GPU_EXPERT_MB` (default
  `min(free−384 MiB, 3072 MiB)` → **1849 slots/3071 MiB**; 0 ⇒ min 8 slots;
  alloc failure halves+retries, exercised live 1849→924). **Round-133 upload
  overlap:** two persistent mapped `HOST_CACHED` staging buffers (4 MiB target
  chunks, split >3 MiB) with async transfer-queue chunk k while host copies
  k+1 + parallel host memcpy (`INF_FEMTO_GPU_UPLOAD_THREADS` default 4;
  `_CHUNK_KB` 4096; `_SPLIT_MIN_KB` 3072; `_PIPE=0` disables; `_TRACE=1`).
  Clean A/B (Hello16 ctx64, exact ids): gen 144.8/144.5 → **120.9/121.0
  ms/tok (−16.3 %)**; prompt1 148.0 ms/tok exact; default ctx4096 Hello4
  141.2 ms/tok exact; upload 135 MB/tok, host-copy ~45 ms ∥ PCIe ~50 ms.
  `INF_FEMTO_GPU_TRACE=1` adds token-stage trace (`emb/layers/out+head/read`;
  warm trace: emb 0.24, layers 137.5 [sub1 54.5, upload 72.7], out+head 5.24,
  read 0.99 ms/fwd); `INF_FEMTO_GPU_CACHE_TRACE=1` per-token hits/upload/
  evictions. GPU snapshots unsupported → session forces full replay
  (`cached_tokens=0`; repeated identical serve requests deterministic);
  `--femto-gpu`/`--femto-cpu` are not `serve` CLI flags (use env). 7/7 ignored
  GPU tests pass serialized (`--test-threads=1`; parallel opens OOM).
  **r134 64-gen/pool validation:** 64-gen ctx128 @3072 gen 5771–5905 ms,
  217 evictions, 3.43 GB upload, ids identical 3×; @3584 (2157 slots) **0
  evictions**, 5960 ms, same 64 ids (no speed gain); 3840/4096 pools
  **alloc-fail** (`vkAllocateMemory size=800232 type=3`) at token 4/load;
  ctx4096+3072 failed at load in this window (r133 earlier succeeded;
  co-tenant-sensitive). Keep default 3072; 4096 unsafe. CPU reference remains
  4.04 s/tok CLI. Report `femto_gpu_r134.md`.

## Troubleshooting

- **`ready in … cache N MiB (M slots/layer)`**: expert-cache auto-fit. Fewer
  slots than expected means VRAM is tight (desktop, QSA state, snapshots or
  other models). Qwen4's auto-reserve shrinks slots for the QSA state; see
  the log line `QSA GPU attention: ctx=… MiB K/V+pool state (q8_0|f16)`.
- **Qwen4 fell back to host QSA** (`ctx 1048576 > 32768; using host QSA
  attention` at startup, or `QSA GPU attention: state alloc failed`): the
  model was opened before `--ctx` was known (CLI passes it now), or VRAM was
  too tight; `INF_QWEN4_CACHE_SLOTS` lower (e.g. 70) or close VRAM consumers.
  Host QSA is slower but valid.
- **Qwen4 snapshot failures**: log `[snapshot] save failed` / `restore`; check
  `INF_SNAP_DEBUG=1`, free VRAM for the staging buffer, and that the engine is
  on the GPU QSA path (host fallbacks disable snapshots). Snapshot store is in
  host RAM (~67 MiB short prefix, ~270 MiB full 16k).
- **Muse first request slow**: cold mmap/disk read of 10 GiB; warm runs are
  much faster. `--ngl` may drop under VRAM pressure; `INF_MUSE_GPU_ATTN=0`
  isolates host attention.
- **femto**: first prefill reads 5.76 GiB from disk (~125 s); warm decode
  ~4.25 s/token. Set `INF_FEMTO_THREADS` to control threads.
- **PowerShell stderr noise**: PowerShell wraps native stderr lines as
  `NativeCommandError` even when the process exits 0; check `$LASTEXITCODE`
  and the output/logs rather than the red banner.
- **Qwen4 long-context near-ties**: use `INF_QWEN4_QSA_KV=f16` (near-lossless
  K/V) or `INF_QWEN4_HOST_QSA=1`; q8 K/V drift grows over long prefills.

## Verification commands used for the latest rounds

```powershell
cargo build --release
cargo test --release --workspace
python tools/ref/check_links.py --all
python tools/ref/smoke_models.py --gen        # cross-model tokenizer/flow/raw8 smoke
python tools/ref/smoke_models.py --heavy      # + Qwen3-30B, Muse, femto raw8 (slow)
.\target\release\inferdna2.exe tok <qwen4> "The capital of France is" --chat   # 28-token real template
.\target\release\inferdna2.exe flow <model.gguf>                               # Qwen4/Qwen35-MoE/Muse/femto-aware
.\target\release\inferdna2.exe run <qwen4> --prompt "The capital of France is" --raw --max-new 8 --token-ids --dump-logits
$env:INF_QWEN4_QSA_KV='f16'; .\target\release\inferdna2.exe run <qwen4> --prompt "The capital of France is" --raw --max-new 8 --token-ids
.\target\release\inferdna2.exe run S:\qwen4\femto-mini-1.0_26B.gguf --raw --prompt "The capital of France is" --max-new 8 --token-ids
.\target\release\inferdna2.exe serve <qwen4> --ctx 4096 --port 8080   # with INF_SNAP_DEBUG=1 for reuse logs
```

`cargo test --release --workspace` at round 114: engine 60 passed + 13 ignored
(GPU/microbench `#[ignore]`s), gguf 10, model 3, serve 6, tokenizer 4; all
other crates 0. See `tools/ref/round108_handoff.md` … `round114_handoff.md`
and `docs/HISTORY/M6_VALIDATION.txt` for the validation trail.
