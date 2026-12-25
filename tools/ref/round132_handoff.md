# Round 132 handoff — Qwen4 batch default-on, femto speed, Muse gate, cache default 6144, JSON Schema extras, streaming logprobs, history demo

Follow-up to round 131 (`bc8c256`). Seven workstreams in parallel ("zerg"):
Qwen4 batch **default-on** + device-local scratch, femto GPU speed round,
Muse prefill gate (LDS shader negative, reverted), Qwen3 cache default flip
with Q4_K_M validation, JSON Schema `const`/length/exact-numeric/property-count
extras, streaming `logprobs`, and a positive non-canonical token-history demo.
Tests: **160 passed / 25 ignored / 0 failed**. All agents finished clean; no
locks left held; no unrelated processes killed.

## 1. Qwen4 batched prefill: default ON ≥24 tokens + device-local scratch (`batch3`)

Files: `qwen4_cpu.rs` (+35/−10), `qwen4_gpu.rs` (+44/−8); no new shaders.

- **Policy (`qwen4_cpu.rs`):** `INF_QWEN4_BATCH` unset/empty → ON for prompt
  chunks **≥24 tokens**; `0`/`off`/`false`/`no` → forced off (token path);
  `1`/any other non-empty → forced on regardless of length; still requires GPU
  MoE+QSA+PLE, single PLE layer, `!trace`, fits ctx. `INF_QWEN4_BATCH_DEBUG=1`
  logs `policy: mode={default|off|forced} on=… ids=… default_min=24` +
  existing eligibility lines. Threshold from clean r130 short sweep: 5 +5.2 %,
  8 +2.0 %, 12 +1.0 % slower; 16 −4.2 %, 24 −2.4 %, 32 −0.9 % noisy (earlier
  32 −5.8 %). Default policy verified: d08/d16 token path (texts `. The`/`.`
  equal explicit-off), d24/d32 batch (` Paris.`; d24 895.4 vs off 946.7 ms,
  d32 1068.8 vs 1144.3, different windows, directional only).
- **Device-local scratch (`qwen4_gpu.rs`):** `batch_x`/`batch_o` moved from
  host-visible to device-local; new host-visible `batch_x_host`/`batch_o_host`
  (+1.31 MiB) used only by the public `batch_gemm`/`batch_project` API
  (upload→copy→GEMM→copy→download + barriers); e2e GDN row staging + batched
  GEMMs stay on device.
- **2058 ctx8192 same window** (14:57–15:01, lock held, builds=0, greedy, all
  `" The capital"`): off (`=0`, 70.9 s cold load) **56,021.2 ms** (36.7 tok/s,
  wall 136.17 s) / default (11.9 s load) **46,284.9 ms** (44.5 tok/s, wall
  64.05 s) / forced `=1` **46,284.4 ms** (wall 62.04 s). The loaded off
  inflates the ratio (−17.4 %); expected quiet-window gain −7–8 % (r130:
  50,600→46,632, −7.8 %; 4096 103,976→96,628, −7.1 %). Batch absolute 46.28 s
  ≈ r130's 46.6–47.4 s → **device-local scratch neutral-to-small, not a proven
  extra win** (no old-vs-new batch pair in same quiet window).
- **Not run:** 4096 ctx8192 (r130 −7.1 % evidence stands; code path unchanged
  apart from scratch), default-on snapshot restore (CLI 2058 runs created
  snapshots without error; restore not exercised), Qwen4 cache slots 90→100/110
  (auto stays 90/4060 MiB), QSA wq+wo re-attempt (needs device-local QSA prep
  input path and/or BF16 batch GEMM; r131 blocker remains).
- Report [qwen4_batch_r132.md](qwen4_batch_r132.md); logs `r132_2058b_run.log`,
  `r132_q2058_{off,def,on}.{out,err}`, `r132_shortdef_run.log`, `r132_d*.{out,err}`,
  `r132_tests_final.log`, `r132_build_sep.log`.

## 2. femto GPU speed round (`femto3`)

File: `femto_gpu.rs` (+106/−11); no new shaders; no CLI/runner/session edits.

1. Router meta now direct-mapped `HOST_VISIBLE|HOST_COHERENT|HOST_CACHED`
   (`femto_mk_f32_host`/`read_f32_host`) — removes per-visit staging alloc +
   transfer cmd + submit_wait (was 0.58 ms/visit).
2. `phase2(i)+phase1(i+1)` merged into one command buffer/submit
   (`pending_phase2`); `forward()` flushes before prelude copy, each pass's
   bank copy, postlude, output head; barrier after final `rec_add` makes the
   merge safe. Trace: `sub1` includes previous phase2; `rec2` is begin+record
   only.
3. Default pool cap 2048→**3072 MiB** (`min(free_after_arena−384, 3072)`):
   **1849 slots/3071 MiB** (ctx64 free 6525; default ctx4096 free 5013 → ~1.9
   GiB left); c3072 **0 evictions** on Hello16/prompt1 vs 16/10 at c2048; 4096
   not default (<1 GiB headroom). `INF_FEMTO_GPU_EXPERT_MB` unchanged.
4. Token-stage trace (`emb= layers= out+head= read= total=`) under
   `INF_FEMTO_GPU_TRACE=1` (gated; zero cost off).
- **Results (exact ids everywhere):** Hello16 **1,938.5 ms/16 = 121.2 ms/tok**
  (prompt 274.6, decode avg 129.2) and 1,976.6/16 = **123.5** (vs r131
  2,320.4/145.0: **−15.2 to −16.4 %**); prompt1 8 **778.8/8 = 97.4 ms/tok**
  (prompt 963.6, decode avg 111.3) and 800.2/8 = 100.0 (vs r131 1,452.8/181.6:
  **−44.9 to −46.4 %**; r131 had 10 evictions / 87.5 misses/tok); default
  ctx4096 Hello4 **476.6/4 = 119.1** (vs r131 531.5/132.9: **−10.4 %**).
  Trace (same-window; base = mixed-tree `r132_target`, structural only):
  8/8-hit visits **1.97→1.31 ms** (rec1 .03+sub1 .75+meta .58+phase2 .60 →
  sub1 1.21+rec2 0; ×48 ≈ −32 ms/tok floor); upload>0 4.68→4.02; upload ~2.83
  unchanged. r131 quiet visit was 1.7 ms → predicted r132 quiet floor ~1.0–1.1
  ms (~48–53 ms/tok).
- **A/B caveat:** `r132_target` was built 14:32 from the shared worktree with
  femto/batch WIP, not pure r131; its Hello16 9,609 ms / prompt1 2,335 ms are
  discarded (also polluted by ignored tests running without lock). r131
  recorded references are used (Hello16 2,320.4 ms, prompt1 1,452.8 ms,
  default ctx Hello4 531.5 ms). First group's base runs polluted; clean new
  runs: `r132_ab2_*`, `r132_femto_ab_run.log` / `r132_ab2_run.log`.
- **Correctness:** Hello 16/16 `[11,149904,150087,153221,149882,150643,149878,
  220,18,35,150212,149879,149878,220,18,35]`, prompt1 8/8 `[152717,13,68014,
  371,151451,149879,151194,149884]`, ctx4096 Hello4 `[11,149904,150087,153221]`.
  `expert_cache_lru_policy` passes; **7/7 ignored GPU tests pass** (62.3 s,
  `r132_femto_ignored.log`, incl. forward parity). Alloc-fallback exercised
  live: 1849-slot pool alloc failed under co-tenant VRAM → retried **924
  slots**, tests passed. CPU/default path untouched.
- **Not measured:** token-stage split (trace run timed out on lock), c3072
  per-token hit/upload counters, true-r131 same-window A/B. Remaining: token
  trace quiet (embedding/Q3_K 200k head/readback vs upload), upload overlap,
  pool 4096, GPU-side router→gather, batched visits, serve-env live test.
- Report [femto_gpu_r132.md](femto_gpu_r132.md).

## 3. Muse prefill gate + re-validation; LDS shader negative (`muse2`)

File: `muse_cpu.rs` only (+14/−2): `MuseCpu.gpu_prefill_max` parsed from
`INF_MUSE_GPU_PREFILL_MAX` (default 16, clamp 1..=64; 64 = r131 all-chunks);
gate `if all_logits { gpu_verify } else { gpu_prefill && m <= gpu_prefill_max }`.
`muse_gpu.rs`/`muse_dflash.rs` untouched; shader = r131 original (LDS variant
reverted; saved `scan_work/r132_muse_gemm_iq3_soa_lds.comp`).

- **Gate:** p2 55-token prompt takes CPU chunk path (`gpu_layers=0` in stage
  prof), so r131's p2 prefill regression no longer applies by default; short
  m=6 still GPU: prompt 1401.7→1157.1 ms (**−17.4 %**), id `[13796]` identical.
  p2 prefill: off 4142.7 vs gated 4772.4 (same CPU code path; window noise);
  `MAX=64` GPU 3711.9 (opposite to r131 +2–5 %; not clean, gate stays 16).
- **Back-to-back r132 on the r131 55-token prompt** (`bench_p2_trim.txt`, same
  flags; `r132_muse_bench2.log`): DFlash k14 OFF→ON verify **1916.0→1350.9 ms
  (−29.5 %)**, 16-gen **2729.0→2163.4 ms (−20.7 %)**, draft 755.9→752.6,
  accepted **14/14 both**, ids identical and equal r131 `[589,7202,27756,
  92637,67072,1278,290,37463,10877,2467,290,9943,9240,29756,11324,290]`;
  prompt-lookup k8 n16 gen **2927.1→2391.1 ms**, verify 1302.5→1048.3, ids
  identical; short prefill `[13796]`, p2 prefill `[589]` identical OFF/ON/64.
  (r131 reference: verify 1868–1898→1368, gen 2651→2196.)
- **LDS/SoA IQ3_XXS GEMM variant (reverted):** LDS table staging (32+256 words,
  17.1 KB/WG) + dword-aligned rows. Parity bit-identical
  (`muse_gemm_iq3_soa_matches_generic`: neq=0/max_diff=0e0 on 4 shapes:
  m=7 rows 128/64 in 6656/19968/4096/1024). But **not a reliable win**: verify
  1350.9 vs r131 1368 (−1.3 %), gen 2163.4 vs 2196 (−1.5 %), ffn 449.3 vs
  457.6 (−1.8 %), m=15 stage chunk 1350.1 vs 1332.6 (+1.3 %), wo 50.5 vs 41.9
  (+20 %), short-prompt GPU layers 496.4 vs 398.2 (+25 %); likely 3 vs 4
  WGs/CU from 17.1 KB LDS. Reverted to r131 shader → no shader diff this round.
- **Not re-run:** n24/n32 parity, short-prompt DFlash near-tie, chat. Both
  flags stay **opt-in**. Next: aligned-load-only / 8-token tile / n=32 GEMM
  variants in a quiet window; chunk attention (~30 ms only); quiet A/B; sweep
  before any default-on.
- Report [muse_gpu_r132.md](muse_gpu_r132.md).

## 4. Qwen3-30B cache default 6144 (`cache-fit`)

Files: `crates/inferdna2-cli/src/main.rs` (`expert_cache_mib` default
5632→6144 + help), `crates/inferdna2-serve/src/session.rs` (default + doc
comment 6144, applied by root after serve agent finished), `moe.rs` comments
only; `INF_MOE_CACHE_FIT` stays opt-in (`=0/off/false/no` unchanged).

- **IQ3_XXS** (29-tok prompt, 24-gen greedy): 5632 → 65 slots, 40.87 misses/tok,
  upload 2671.5 MB; 6144 → **68–69 slots** (2–3 failed allocs at 71/70/69),
  36.0–37.4 misses/tok, upload 2333–2425 MB, engine hit 88.2–88.8 % (87.1 at
  5632), ids identical to r126/r130 baseline. `FIT=1` raises 65→73 (4 fails,
  lands 69) — same stats, more failed allocs (~0.8 s) → opt-in stays.
- **Q4_K_M** (`models\Qwen3-30B-A3B-Q4_K_M.gguf`, 2.92 MiB/slot, 16.35 GiB
  pageable arena): 5632 → 40 slots, 50.04 misses/tok, upload 6753.6 MB, hit
  74.2 %; 6144 → auto-caps 43,42 failed → **41 slots** (2 fails), 46.7
  misses/tok (**−6.7 %**), upload 6452.2 MB (**−4.5 %**), hit 75.0 %, ids
  identical `[7281,11,10339,3170,279,12884,374,537,…]`; runs cleanly, not
  broken. Q4 decode timings IO-confounded (142.4/145.6 ms/step fast window vs
  646–813 when arena pages out; expected ~142–150 at 41 vs ~145–152 at 40 by
  r130 slope); Q4 wall 70–214 s dominated by 39–145 s arena preload from S:.
  `FIT=1`: 40→44 (3 fails, lands 41), same stats → opt-in.
- **Decode ms:** r132 window polluted by co-tenant Qwen4 (r130 quiet A/B is
  the reference: 24-gen 36.20→34.75 ms/step, 128-gen 31.30→30.4); counts/
  misses/upload/ids deterministic. Near-tie caveat: slot layout changes
  prefill accumulation; 24-gen ids matched 10/10 r132 runs + 18/18 r130; the
  r130 flip was one token-102 near-tie at 128-gen in a non-default config.
- Not run: default-wiring runs (q4_default killed per lead to free lock;
  `ModelFlags::default()->to_opts()` is identical to explicit 6144 measured).
- Report [qwen3_cache_r132.md](qwen3_cache_r132.md); raw `scan_work/r132_cache/`.

## 5. JSON Schema extras (`serve-schema`, json_grammar.rs only; +4588/−1829, 7441 lines, 32 grammar tests)

- **`const`:** scalar string/number/integer/bool/null; canonical JSON bytes
  (`serde_json::to_string`), e.g. `10`, `2.5`, `true`, `null`, raw UTF-8
  `"café"`; escape-equivalents rejected like enum; `const`+`type` compatible
  (integer requires integer literal; number accepts integer-valued); `const`+
  `enum` intersection (numeric equality 1==1.0, 2==2.0; emitted bytes = const
  canonical); `const` object/array or +other constraints → 400.
- **`minLength`/`maxLength`:** Unicode **code points** (raw UTF-8 = 1, simple
  escape = 1, `\uXXXX` = 1, valid surrogate pair = 1); strict UTF-8 + no lone
  surrogates for schema strings; `minLength>maxLength` 400; only on string.
- **`minimum`/`maximum`/`exclusiveMinimum`/`exclusiveMaximum`:** number/
  integer; inclusive/exclusive; numeric draft-07 + **draft-04 boolean**
  (`true` requires min/max, `false` no-op; `true` without bound 400); tightest
  wins (equality → exclusive); compared **exactly** as decimals (`Dec` sign/
  digits/exp, no f64; 2^53+1 and u64-max exact); integer bounds normalized to
  inclusive integer endpoints (min 1.5→≥2, max 2.5→≤2, exclusiveMin 2→≥3,
  exclMax 2.5→≤2); empty integer range → 400.
- **`minProperties`/`maxProperties`:** emitted-property count (skipped optional
  props don't count; declaration order; required respected); max blocks comma/
  extra keys; `minProperties>declared`, `maxProperties<required`,
  `min>max` → 400.
- **Prefix reachability pruning** in token mask is exact for supported number
  syntax: `-` dead when min≥1/excl 0; `0` dead for [1000,1999]; `2` dead for
  [1000,1999] but alive for [10,20] via `20`; `2e2`/`1e3` dead for [0,100]
  while `101e-1` alive; `-0`=0; may end only when value satisfies bounds.
- **Still 400:** oneOf/anyOf/allOf/not/$ref/$defs/definitions/pattern/format/
  multipleOf/uniqueItems/nullable/default/examples/$schema/prefixItems/contains/
  propertyNames/if-then-else/dependent*/unknown; const+constraints; enum+
  constraints; bad bound types; unsatisfiable bounds; minLength>maxLength;
  min/maxProperties conflicts; tuple items; schema-valued additionalProperties.
  **Behavior change:** `{"type":"integer","enum":[1.0]}` and integer const 1.0
  now 400 (r129 emitted `1.0` under integer).
- **Tests:** `cargo test --release -p inferdna2-serve` → **74 passed / 0 failed**
  (json_grammar 32 = 26 existing + 6 new). Earlier 5 failures seen by
  serve-logprobs were mid-edit tests; fixed.
- **Live** (Qwen3-0.6B-Q4_K_M, rebuilt binary 14:47, port 18132): **79 checks,
  77 ok**; 9/10 generation requests `finish_reason:"stop"` with every
  constraint verified incl. streaming: const+int `{"status":"ok","code":200}`;
  unicode const `{"label":"café","n":1}`; int `{"population":1234567,"rank":1}`;
  number `{"score":1,"temperature":-10}`; props `{"name":"Lena","age":28,
  "city":"New York"}`; const+enum `{"answer":"yes","confidence":0.75}`;
  exclusive `{"digit":1,"ratio":0.5}`; exact-2 `{"a":12,"b":3456789}`; SSE 18
  chunks `{"color":"green","count":2}`; 16/16 malformed/unsupported → 400.
  2 fails = one prompt emitted 130 spaces until `max_tokens` (`finish_reason:
  "length"`, no JSON) — not a constraint violation; leading whitespace before
  root is allowed by r129 grammar and can eat budget (general).
- Limits: fixed declaration order, canonical keys/enums/const, no pattern/
  format/multipleOf/uniqueItems; same value-layer gaps as json_object.
- Report [json_schema_r132.md](json_schema_r132.md).

## 6. Streaming logprobs (`serve-logprobs`, server.rs + session.rs)

- `session.rs`: new `pub Session::generate_with_logprobs(prompt, params,
  on_token: &mut dyn FnMut(u32, &str, Option<&TokenLogprob>))` containing the
  old generate body; `generate` keeps 2-arg signature (CLI untouched) and
  delegates; `emit_candidate` carries `Option<&TokenLogprob>` (baseline loop
  builds it before emit, values bit-identical to before; spec loops pass None;
  `GenResult.logprobs` unchanged; spec+logprobs existing Session error).
- `server.rs`: `Event::Token` carries `Option<TokenLogprob>`; worker uses
  `generate_with_logprobs`. Shared builders `chat_logprob_entry`/
  `chat_logprobs_with`/`completion_logprobs_with` (non-stream delegates to
  them). `StreamText` state: `prev` visible text + `pending: Vec<TokenLogprob>`;
  buffers entries across held-back U+FFFD / merged / stop-trimmed deltas → one
  entry per generated token; leftovers flushed in trailing empty-delta (chat)
  or empty-text (completions) chunk before finish; role+finish `logprobs:null`
  when requested; non-logprobs chat chunks keep no `logprobs` key, completions
  keep `null`.
- **400:** tools+stream+logprobs (`logprobs is not supported with tools and
  stream=true (omit tools or use a non-streaming request)`); constrained
  json_object/json_schema+logprobs (stream+non-stream); n>1+stream; spec+
  logprobs existing Session error. tools non-stream+logprobs and n>1 non-stream
  +logprobs unchanged.
- **Tests:** 3 new synthetic tests pass (`stream_text_buffers_one_logprob_
  entry_per_token`, `chat_stream_logprobs_shape_and_nonstream_parity`,
  `completion_stream_logprobs_shape_and_nonstream_parity`); serve 74 total.
- **Live** (Qwen3-0.6B-Q4_K_M, `gpu_lock`): **22 requests, all assertions
  passed** (`r132_logprobs_live.log`): chat 8 (greedy top3 `Paris.` 2/2;
  temp0.8 top2 9/9; top0 2/2 top []; top20 3/3; top25→20 3/3; stop `\n` 24/24
  incl trimmed stop token; emoji `🚀🌍✨` 3/3; numeric logprobs=2 top2) and
  completions 6 (greedy logprobs=3 8/8; temp0.8 logprobs=2 8/8; logprobs=1
  6/6; 25→20 3/3; stop request 28/28 len2 (didn't reach `\n`); emoji 12
  entries/11 content chunks, 2 top-map key collisions from U+FFFD decode but
  assembled tokens/token_logprobs/top_logprobs == non-stream exactly).
  Non-stream vs stream content/token order exact; entry count ==
  `usage.completion_tokens` everywhere; max|Δlogprob| = 0.00e+00. Plain chat
  stream 8 chunks no logprobs key; completions absent/0 7 chunks `logprobs:
  null`; 400s: tools+stream, json_object/json_schema+stream, n=2+stream.
  Qwen4 live not run (arch-independent baseline path; Qwen3 + unit).
  Completions stop-trim live not hit (unit covered); chat stop-trim live.
- Report [streamlogprobs_r132.md](streamlogprobs_r132.md); SSE traces
  `r132_logprobs_{chat,completions}_sse.txt`.

## 7. Token-history positive (non-canonical) demo — root; no code change

- Forced non-canonical generation: Qwen4 token `"is"` = 284; `logit_bias
  {"284":25}`, temp 0.6, seed 1, max 24 → content `"is"×24` (48 chars), 24
  generated ids vs canonical re-encode 12 (`record ids=24 reencode=12
  equal=false`).
- 2-turn Qwen4 (`r132_history_demo_q4.log`): turn1 prompt 36 / gen 24; turn2
  with that assistant content + "And Italy?": **ON prompt 81 / cached 59 / new
  22** vs **OFF prompt 69 / cached 36 / new 33** → **+23 cached tokens**;
  turn-1 and turn-2 content identical (`The capital of Italy is Rome.`);
  `sanitize enabled=true overrides=1`; without history the LCP already stops at
  the assistant header (`cached=36`). With override LCP extends through 23 of
  the 24 content tokens.
- Qwen3 non-think cannot benefit even with overrides (cached 21 ON/OFF;
  generation prompt's think scaffold `\n\n\n\n` is not in history rendering);
  canonical generations still delta 0 (Qwen4 43→43, Qwen3 21→21).
- Report [token_history_r132.md](token_history_r132.md); scripts/logs
  `scan_work/r132_{hist_probe,q4_probe,history_demo_q4}.py`, `r132_hist*.log`.

## Tests / build / docs

- `cargo test --release --workspace`: exit 0 — engine **62 passed + 25
  ignored**, gguf 10, model 3, **serve 74**, tokenizer 11 → **160 passed / 25
  ignored / 0 failed**; release build green. Logs
  `scan_work/r132_logprobs_workspace_tests2.log`, `r132_tests_final.log`,
  `r132_final_tests.txt`, `r132_final_build.txt`.
- Docs: README (models/serving/perf), OPERATIONS (cache default/Q4_K_M,
  JSON schema, history demo, streaming logprobs, Qwen4 batch, Muse gate, femto
  pool/merge), ARCHITECTURE (logprobs/schema/history), qwen3 (cache default +
  Q4_K_M), qwen4 (batch default/device-local), femto (r132 speed/pool/merge),
  muse (gate/LDS negative/re-validation), STATUS (milestone 132, rows, next
  steps), PLAN (P2/P3/P4/P7), PRIOR_ART (round-132 line), ROUNDS (title
  113–132 + round 132), tools/ref README; reports copied to
  `tools/ref/{qwen4_batch,femto_gpu,muse_gpu,qwen3_cache,json_schema,streamlogprobs}_r132.md`.
- No unrelated process kills; all GPU runs via `gpu_lock.py`; no lock left held.

## Next

1. **Qwen4:** re-run 4096 + snapshot restore with default-on batch; device-local
   QSA prep input + BF16 batch GEMM for QSA wq+wo; dedicated multi-row mHC-down
   / row-strided offsets; grouped/async MoE; cache-slot tuning; MTP verify.
2. **femto:** token-stage split in a quiet window (embedding/Q3_K head/readback
   vs upload), upload overlap, pool 4096, GPU router→gather, batched visits,
   serve-env live test, auto-enable long generations.
3. **Serving:** `tool_choice` enforcement, `n>1` streaming, `echo`/prompt
   logprobs, `pattern`/`format`/`multipleOf`/`uniqueItems`/unions, leading-
   whitespace budget guard, tools/think history shapes; non-canonical history
   measurements broader.
4. **Muse:** aligned-load-only / 8-token tile / n=32 GEMM variants (quiet A/B),
   chunk attention/KV, near-tie sweep incl. short DFlash + n24/n32/chat before
   default-on; draft on GPU.
5. **Qwen3:** default 6144 verified on Q4_K_M; keep near-tie caveat for 128-gen;
   auto-fit opt-in; long-run/other-model validation if needed.
