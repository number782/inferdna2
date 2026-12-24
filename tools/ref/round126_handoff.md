# Round 126 handoff — four-lane sprint (long context / Qwen4 / serving / P7)

Follow-up to round 125 (`bcc2e7a`). This round ran 6 parallel workstreams
(Agent Teams) plus the lead; all four "Next" lanes got concrete progress.
Full reports:
- `tools/ref/qwen4_batch_mtp_assessment.md` (batched prefill + MTP/DFlash2)
- `tools/ref/prefetch_replay.md` + `prefetch_replay.py` (Magnitude-style offline replay)
- this handoff; source/scopes in `git show --stat` (commit after this file).

## Safety / incident note (read first)

While a long Qwen4 run held a shared `gpu.lock`, a teammate used the helper
`tools/ref/scan_work/gpu_lock.py`. Its stale-lock check used `os.kill(pid, 0)`
for liveness — on Windows CPython maps that to **TerminateProcess**, so it can
kill the lock holder (or an unrelated process if a stale PID was reused). One
or more processes (including `dsh web` in a cmd prompt, and the lead's in-flight
Qwen4 run) were terminated around 13:57; the teammate's own run was lost too.
`gpu_lock.py` is fixed to query state read-only via
`OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION)` + `GetExitCodeProcess`; agents
were told never to use `Stop-Process`/`taskkill`/`os.kill` on anything they did
not spawn, and the lead's runners only `Popen.kill()` their own exact child.
No unrelated process should be killed again. Background long jobs should be
avoided when a teammate needs the GPU; the lock helper is now safe but still
serialises.

## L1 — Long-context radix `qsa_select` e2e

- Fixtures `prefill8000/16000/32700.txt` = repeated 8-id phrase (scratch).
- **8000-token prompt, ctx 8192, radix on, greedy 2-gen** (full GPU QSA,
  `ctx=8192, 100 MiB` state): **prefill 299.2 s (26.7 tok/s), decode 32.9
  ms/step**, output `" The capital"`. Run had a valid GPU start; no fallback.
- **16k/32k prompt e2e are NOT run.** Measured 2058→4096→8000 scaling
  (52.6 → 110.4 → 299.2 s) implies ≈15 min (16k) and ≈45–50 min (32k) per run;
  `qsa_select_bench` shows 0.79 ms/layer at 4096 pools and 3.32 ms at 8192
  pools (host-visible pool; production device-local), so 32k selection is
  still a material cost. Next step: run 16k overnight/background, then 32k,
  with retries for transient `vkAllocateMemory`.
- Existing r125 A/B stand: 4096 radix off→on 113.68→110.36 s, decode 34.8→31.3
  ms, same output; 2058 52.77→52.56 s.

## L2 — Qwen4 attention + prefill/speculation assessment

### Row-oriented QSA attention (`qsa-rows`)

- New `shaders/qsa_attend_rows.comp` (grid [2 KV groups, splits]; WG256 = 8
  wave32 subgroups, one per query head of the GQA group; split's selected-cell
  q8 K/V rows staged in 32-cell chunks → 18 KB LDS; all 8 heads read K/V from
  shared; online softmax in registers; per-head partials) and
  `shaders/qsa_attend_rows_merge.comp` (merges up to 32 splits + gate).
- `Qwen4Gpu`: `INF_QWEN4_QSA_ROWS=1` enables (default **off**);
  `INF_QWEN4_QSA_ROWS_SPLITS=2..32` overrides auto (8 for n_sel<1500, 12
  otherwise); q8 only, `n_sel>=256`, falls back to split/16-WG otherwise;
  shared `part` scratch resized 16×32×258 floats (528 KB).
- Validation (maxdiff vs 16-WG / vs split4; tolerance 2e-3): dense pos1000
  3.43e-7/2.24e-7; dense pos2040 5.96e-7/3.28e-7; sparse pos2100
  5.22e-7/3.28e-7; all splits 2..32 pass.
- Bench (`qsa_rows_bench`, attention dispatch only incl. ~62 µs submit/fence,
  device-local K/V; `INF_ROWS_DEV_KV=1`; single-test run with `--test-threads=1`):
  - pos 1000: 16-WG 298.8 / split4 163.8 / rows s8 **146.6 µs** (1.12× / 2.04×)
  - pos 2040: 525.8 / 253.1 / rows s12 **198.1 µs** (1.28× / 2.65×)
  - pos 2100 sparse: 531.9 / 262.4 / rows s14 **201.4 µs** (1.30× / 2.64×)
  - kernel-work est. ~136 vs ~191 µs split4 vs ~464 µs 16-WG at 2040.
- 2058-prompt same-window e2e A/B (radix on; rows off → on): prefill
  **52,134.3 → 50,905.1 ms** (−1.23 s, −2.4 %), decode **30.1 → 29.4 ms**
  (−2.3 %), both `" The capital"` (full GPU QSA; single pair, run-order noise
  possible). **Not enabled by default** — keep `INF_QWEN4_QSA_ROWS=1` opt-in
  pending a 4096/8k A/B. Note `qsa_gpu_bench` module now contains 3 ignored tests
  (`qsa_gpu_bench`, `qsa_rows_bench`, `qsa_select_bench`); run individually/
  `--test-threads=1` or timings are polluted.

### Batched prefill + MTP/DFlash2 (`qwen4-plan`)

Full analysis: `tools/ref/qwen4_batch_mtp_assessment.md` (64 KB).
- **Batched prefill B=16** is the right first step: dense weight types all have
  `gemm_*` except BF16 (~68 MiB: QSA wk/wv/idx_q/idx_k, GDN beta_alpha, head
  mix); GDN kernels already accept `count=m`; QSA prep/select/attend stay
  per-row; main gap = **grouped routed MoE for Qwen4 IQ3_S/IQ2_S/IQ3_XXS/...**
  (only blk.40 is Q4_K); 16-token GEMM tile natural, B=32 needs new kernel or
  2×B=16. VRAM scratch ~10–20 MiB. Target 2058 **12–20 s** (2.6–4.4×; dense-only
  milestone ~35–42 s; conservative 20–30 s); 4096 target 25–42 s; ~2–3 weeks.
- **MTP `blk.40`:** actually **30 tensors / 464.24 MiB** in shard 1 (QSA 14.63,
  indexer 2.50, mHC 4.60, router 2.01, Q4_K routed experts 432.00, shared
  1.69, nextn.* 6.82; `nextn_predict_layers=1`; loader excludes it). No
  tokenizer change. Draft 3.5–5 ms; k=3 11–15 ms/round; expected **1.05–1.35×
  (realistic 1.1–1.3×)**; needs batched verify, 41st-layer engine, GDN
  checkpoints (~264–330 MiB) + QSA pool backup (~5–8 MiB), acceptance check.
- **DFlash2 memory fits** (external ~0.8 GB; 5-layer Q8 drafter ~272 MiB +
  242.5 MiB host selector tables; ~0.29 GiB device; ~0.8–0.9 GiB with rollback
  vs ~1.37 GiB quiet headroom; drop 10 cache slots frees ~0.45 GiB). Do not
  reject on 8 GB fit; real blockers are drafter/selector/5-tap acceptance work
  (~8–12 d) and unmeasured acceptance.
- **Recommendation:** batched B=16 first → verify/rollback → MTP → DFlash2
  conditional (fetch asset + acceptance probe first).

## L3 — Serving: tools/function calling + JSON grammar fuzz

### Tools (`tools-api`)

- `ChatMessage` gains `tool_calls`/`tool_call_id`/`name`; tokenizer
  `render_chat_with_tools` passes real `tools` into GGUF context; on-demand
  Jinja-compat filters for tools/tool messages only (no-tools path unchanged).
- Request: OpenAI `tools` validated + passed through; `tool_choice`
  `auto|none|required|{function:{name}}` validated; assistant `tool_calls`
  (arguments string→JSON for templates) and `role:"tool"` history
  (string/array content) rendered.
- Response (non-streaming with active tools): parses **both** Qwen3 JSON
  `<tool_call>{"name":...,"arguments":{...}}</tool_call>` and Qwen4/Qwen3.5 XML
  `<tool_call><function=NAME><parameter=K>V</parameter></function></tool_call>`;
  returns `message={"role":"assistant","content":null,"tool_calls":[{id:
  "call_<hex>",type:"function",function:{name,arguments:"<json>"}}]}` +
  `finish_reason:"tool_calls"`; malformed/extra text → plain content fallback.
- 400: stream+tools; json_object+tools (unless tool_choice none); invalid
  tools/tool_choice; required/named without tools. logprobs+tools works
  non-streaming (raw markup logprobs).
- Limits: no streaming tool-call deltas; `required`/named choice not enforced;
  emitted names not validated; no `json_schema`; template failure with tools
  errors (no silent ChatML fallback).
- Live Qwen3-0.6B Q4 (weather): tool_calls `get_weather` `{"city":"Paris"}`;
  tool-result follow-up `"The weather in Paris is cloudy with a temperature of
  15°C."`; tool_choice none plain; no-tools unchanged; 148/219 prompt tokens
  (144 cached follow-up). Qwen4 verified via template fixture + XML parser
  tests (no live Qwen4 tool run).

### JSON grammar fuzz (`fsm-fuzz`)

- 9 new tests in `json_grammar.rs`, ~4.4M exhaustive cases + random/mutation/
  chunking; **no FSM bug found**; 3 intentional syntax-only gaps pinned:
  raw non-UTF-8 strings, unpaired `\uXXXX` surrogates, f64 overflow.
  `json_grammar` has 13 tests; serve total 30.

## L4 — P7: prefetch replay + femto PTQ1_0/FWHT

### Magnitude-style prefetch offline replay (`prefetch-replay`)

- `moe.rs` env `INF_MOE_ROUTE_TRACE=<path>` JSONL (header + one line per
  token×layer: kind/token/layer/experts[8]/hit[8]/resident[]; default off;
  trace-off vs on byte-identical ids/text/hits/upload).
- Qwen3-30B IQ3_XXS trace: 29 prompt + 23 decode tokens × 48 layers = 2,496
  lines / 19,968 decisions; cache 64 slots/layer (3,072 × 1.793 MiB), 86.5%
  hit, decode 42.35 misses/tok = 79.6 MB/tok; 36.6 ms/step.
- Replay (causal, resident-filtered, LOO calibration): cross-layer top-8
  useful precision 41.0% (5.6% of misses), temporal 66.7% but 0.39 pred/tok
  (all at first decode token), hot 15.5%; default gate p*≥0.5 realized
  **−0.15 ms/tok** (best +0.02 expected), oracle bound 11.18 ms/tok; half/zero
  contention +0.20/+0.65 ms/tok. **Verdict: TUNE / do not wire now** — need
  longer multi-prompt traces, better non-resident predictors, and cheap
  hot-set/protect/cache tuning first.
- Reports: `tools/ref/prefetch_replay.md` + `.py` (`--self-test`).

### Femto phase-2 first slice (`femto-gpu`)

- New `shaders/ptq1_0_gemv.comp` (type-143 28 B block, exact dequant
  `q=(u8)(byte*3^n); xi=(q*3)>>8; (xi-1)*d`, `w_word_off` expert slices),
  `shaders/fwht32.comp` (subgroup XOR, `H(Dx)`/`D(Hz)` + 1/sqrt(32)),
  `shaders/fwht_block.comp` (32/256/1024), `crates/inferdna2-engine/src/femto_gpu.rs`
  standalone (`FemtoGpu`; not wired; 1 regular + 4 ignored tests).
- Validation on gfx1032: synthetic GEMV bit-exact (integer/f16 x), random x
  max_abs ≤5.34e-5; real `femto-mini-1.0_26B.gguf` weights (gate_up 2304×2304
  block 256; down 1152×2304 block 32; layers 0/6/17/23, experts 7/3/0/127):
  GPU fold+GEMV vs CPU fold+dequant+dot worst **3.099e-6 abs / 1.534e-6 rel**;
  FWHT forward/inverse **bit-exact** vs HadamardFold; no layout mismatch.
- Bench: batched PTQ1_0 gate_up 0.0262–0.0266 ms (44–45 GB/s), down 0.0246 ms,
  2048² 0.0231 ms; chained fold→GEMV 0.0335/0.0264 ms/expert; FWHT 0.24–0.28 µs
  batched (per-call ~60–90 µs submit/fence). Implication: ~23 ms/token if
  experts resident, batching per visit required; `ffn_down` only 9/32 lanes.
- Remaining phase 2: engine forward wiring (norms/attention/shortconv/loop
  MLPs/router/SiTU/head; dense Q3_K/F32/BF16 via existing kernels), expert
  pool/cache, batched visits, CPU/oracle logits gate, serve/bench.

## Tests & build

- `cargo test --release --workspace`: **111 passed / 19 ignored / 0 failed** —
  engine 61 passed + 19 ignored, gguf 10, kernels 0, model 3, **serve 30**,
  **tokenizer 7**, cli 0; doc-tests 0. Log `tools/ref/r126_tests.txt`.
- Ignored GPU tests: 5 in engine (2 qwen4 oracle + qsa_select_bench +
  qsa_rows_bench + qwen4_select_copy_bench + qwen4_moe_kernels_bench + femto
  gpu? count: engine ignored 19 includes femto 4, qsa_* 4?, oracle 2, etc.);
  run individually/`--test-threads=1`.
- Release build green (`tools/ref/r126_build.txt`), live tests as above.
- `check_links.py --all`: 36 files, 0 problems (after docs updates).

## Files changed

- **Qwen4 rows:** `shaders/qsa_attend_rows.comp`,
  `shaders/qsa_attend_rows_merge.comp`, `crates/inferdna2-kernels/src/lib.rs`,
  `crates/inferdna2-engine/src/qwen4_gpu.rs`.
- **Serving:** `crates/inferdna2-tokenizer/src/lib.rs`, `src/Cargo.toml`,
  `crates/inferdna2-serve/src/server.rs`, `crates/inferdna2-cli/src/main.rs`,
  `Cargo.lock`, `crates/inferdna2-serve/src/json_grammar.rs` (tests only).
- **Prefetch:** `crates/inferdna2-engine/src/moe.rs`,
  `tools/ref/prefetch_replay.py`, `tools/ref/prefetch_replay.md`.
- **Femto:** `shaders/ptq1_0_gemv.comp`, `shaders/fwht32.comp`,
  `shaders/fwht_block.comp`, `crates/inferdna2-engine/src/femto_gpu.rs`,
  `crates/inferdna2-engine/src/lib.rs` (`mod femto_gpu;`).
- **Assessment:** `tools/ref/qwen4_batch_mtp_assessment.md`.
- **Docs:** README, STATUS, OPERATIONS, ARCHITECTURE, PLAN, PRIOR_ART,
  qwen4/femto/qwen3 model pages, ROUNDS, tools/ref README, this handoff.
- **Scratch/ignored:** fixtures, logs, bench scripts under
  `tools/ref/scan_work/`, `target/rows_*`.

## Next (post-sprint)

1. **Qwen4 batch prefill B=16** (P0 measure routing skew → dense GEMM batch →
   grouped IQ MoE → harden); then verify/rollback → MTP → DFlash2.
2. **Rows e2e A/B** (`INF_QWEN4_QSA_ROWS=1` vs off at 2058/4096) and decide
   default; 16k/32k radix e2e runs.
3. **Serving:** `json_schema`/tool-call grammar, streaming tool-call deltas,
   tool_choice enforcement, token-id history; `template+dense` Qwen4 tool live
   test.
4. **Prefetch:** longer/multi-prompt traces + better non-resident predictors;
   cache/hot-set tuning before wiring.
5. **Femto:** wire `femto_gpu` into engine forward + expert cache; Q3_K/F32/BF16
   matvecs; batched visit schedule.
6. **Muse:** GPU prompt/DFlash verify (unchanged).
