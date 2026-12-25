# Round 133 — sequential root verification (all GPU/inferdna2 runs one at a time)

Per user order, all subagent GPU jobs were cancelled at ~20:24 and every
`inferdna2`/GPU run below was executed sequentially by the root with no other
inference/GPU job running (`gpu_lock` used for multi-step groups; idle between).
Reports: `qwen4_batch_r133.md`, `femto_gpu_r133.md`, `muse_gpu_r133.md`,
`qwen35_mtp_r133.md`, `qwen3_cache_r133.md`, `json_schema_r133.md`,
`serve_r133.md`.

## Build / tests

- Final tree: `cargo test --release --workspace` green — engine 62 passed + 25
  ignored, gguf 10, model 3, **serve 98**, tokenizer 11 → **184 passed / 25
  ignored / 0 failed**; release build green. Logs `r133_final_tests4.log`,
  `r133_final_build3.log` (earlier runs: `r133_final_tests{,2,3}.log`).
- Femto GPU ignored tests: **7/7 pass serialized** (`--test-threads=1`;
  `r133_femto_ignored_serial.log`, 42.9 s). Running them in parallel OOMs
  `vkAllocateMemory` because each test opens its own 3 GiB pool / model — not
  a code failure; any CI invocation should pass `--test-threads=1`.

## Serving (live, Qwen3-0.6B-Q4_K_M, root sequential)

- `r133_serve_live.py` → **ALL ROUND-133 SERVE LIVE ASSERTIONS PASSED**
  (`r133_serve_live_run4.log`): n>1 streaming chat (greedy n=2, sampled n=2,
  n=3+logprobs, tools auto, distinct call ids, assembled == non-stream per
  choice, usage chunk choices=[]), completions n=2/n=3 + logprobs, n=1
  unchanged, invalid n 400; `tool_choice` required/named non-stream + stream
  (Qwen3 JSON), auto/none unchanged, enforcement failure 500 non-stream /
  SSE error + [DONE] stream, required-without-tools / unknown-name 400; echo
  non-stream + stream (n=1/n=2), echo+stop deterministic (`stop:["Paris"]`),
  echo+logprobs 400 non-stream+stream, echo+top_logprobs 400,
  echo+logprobs:0 allowed, echo:false+logprobs unchanged; 400 matrix
  (tools+stream+logprobs, constrained+logprobs, constrained+tools kept;
  n>1+stream+logprobs now 200). Script fixes: echo chunk text appended to
  assembled text; deterministic stop case; stream n>1 check uses SSE parse;
  named-failure log status saved before overwrite.
- `r133_serve_qwen4_live.py` → **ALL ROUND-133 QWEN4 LIVE ASSERTIONS PASSED**
  (`r133_serve_qwen4_live_run2.log`): 3-turn Qwen4 XML tool conversation;
  `[history] record tool ids=37/35/59`, `tool sanitize total_overrides=1/2/1`;
  ON==OFF answers (`The current weather in Paris is: ...`; `I'll get the
  weather for Rome now.`); cached ON/OFF identical (turn2 245, turn3 308 —
  canonical generations, delta 0); tool_choice required/named/auto/none on
  Qwen4 XML non-stream+stream, enforcement retries observed. Script fix:
  compare tool name+args, not call id stamp.

## JSON Schema (live Qwen3-0.6B + unit)

- `r133_schema_live.py` → **53/53 checks passed** (`r133_schema_live_run.log`):
  pattern (anchored/unanchored/alternation/classes/escapes), format
  (date-time/date/time/email/uuid/ipv4/hostname), multipleOf exact, uniqueItems
  scalar arrays, anyOf/allOf/not/oneOf subset, leading-whitespace guard (32
  spaces then `{...}`, finish stop, root object, lengths), 400 matrix
  (lookahead, backref, unknown format, multipleOf 0/negative, uniqueItems
  objects, oneOf overlap, anyOf non-literal, not unconstrained, allOf object).
- `cargo test -p inferdna2-serve`: **98 passed** (json_grammar 46 = 32 old +
  14 new). Earlier r132 failures fixed.

## Qwen4 batch: QSA fast path landed (patch from batch4 WIP, verified root) + 4096/snapshot

- QSA fast patch (`r133_qsa_fast_wip_utf8.patch`, only `qwen4_gpu.rs`,
  +371/−8): device-local `qsa_in` per-row block (5 O slots), per-row prep/
  attention-output descriptors writing `batch_x` rows, batched wo, per-row
  BF16 GEMVs, batched wq→`batch_o`→`qsa_in` copy burst; old loop fallback;
  debug log `[qwen4-batch] QSA fast path: ...`. Applied to clean HEAD + built.
- **2058 ctx8192 greedy A/B** (`r133_qsa_ab_run.log`, base = clean r133
  `r133_base2.exe`, new = patched, interleaved, identical text `The capital`):
  base 45,176.8 / 45,039.9 ms; new **41,632.5 / 41,535.0 ms → −7.8 %**.
- **4096 ctx8192 default-on** (`r133_qsa_4096.log`): **86,900.8 ms** (47.1
  tok/s), text `is Paris`; vs clean r132 96,945.8 ms (`r133_p4096_def`) =
  **−10.3 %**, vs r130 96,628.3 = −10.1 %.
- 32 ids (`r132_ids32.txt --ctx 1024`): base and new both `[11751, 13]`
  (` Paris.`); new prompt 987.8 ms vs base 1044.1 ms.
- Snapshot/default-batch serve (`r133_snapshot_live_run2.log`): **PASS**;
  log `QSA fast path`; short 24-tok token path 965 ms; long1 62-tok batch
  cached 16/new 46, `Paris, Berlin, Rome,`; long2 identical cached 62/62 0 ms,
  same content; follow-up 88-tok cached 67/new 21 token path (21<24),
  `Madrid, Rome, Berlin,`; policy off=2/on=2/enabled=1.

## Femto: upload overlap + auto default GPU + replay fix (root sequential)

- CLI/serve default **GPU** (`FemtoCpu::open_default_gpu`; `--femto-cpu` /
  `INF_FEMTO_GPU=0` forces CPU reference; direct `open` stays CPU for oracle
  tests): default `run Hello --max-new 4` → GPU 1849 slots, ids
  `[11,149904,150087,153221]`, 448.9 ms/4; `--femto-cpu` → CPU reference 16
  threads, ids `[11,149904]`.
- Serve replay fix (`session.rs`, serve-mega): for `inkling2*` without state
  snapshots force full replay (`reuse=0`, cached_tokens=0). `r133_femto_serve_run3.log`
  (env=1) and `r133_femto_serve_default.log` (default GPU): cached 0 every
  request; identical prompt repeated 3× gives byte-identical content; raw
  Inkling tokens still printed (no parser; known).
- **Upload-overlap A/B** (`r133_femto_verify_run.log`, base `r133_base.exe` =
  r132 clean, new = current, interleaved, exact ids all): Hello16 gen
  **2167.1/2171.7 → 1814.0/1815.3 ms (144.8/144.5 → 120.9/121.0 ms/tok,
  −16.3 %)**; prompt1 new 1036.1 ms/8 (148.0 ms/tok), exact
  `[152717,13,68014,371,151451,149879,151194,149884]`; default ctx4096
  Hello4 new 423.5 ms (141.2 ms/tok), exact `[11,149904,150087,153221]`.
- Ignored parity tests 7/7 pass serialized (forward worst max_abs 4.864e-5,
  r=1.0, greedy `[152717,13,68014]`).

## Muse: packed Q4_K DFlash draft (root sequential)

- `r133_muse_verify_run.log`: p2 55-tok, DFlash k14 n16, `INF_MUSE_GPU_VERIFY=1`;
  base gen 2177.4 ms vs new **1789.2 / 1765.8 ms** (ids identical expected
  `[589,7202,27756,92637,67072,1278,290,37463,10877,2467,290,9943,9240,29756,
  11324,290]`, accepted 14/14 all runs). Draft RAM ~2.5 GiB vs ~11 GiB.
  Muse GEMM variants reverted negative; verify stays opt-in (short-DFlash
  near-tie flip: CPU `[13796,26,589,7963,323,11698,373,13796]` vs GPU
  `[13796,26,589,7963,323,26049,373,30827]`, GPU == base greedy).

## Qwen35-MoE MTP rollback-position fix (root sequential)

- `qwen35moe.rs` +9/−0 landed: in `set_pos`, before replaying accepted drafts
  after `restore_verify_state`, set `self.pos = vs.base` (was still
  `base + m`; latent HEAD bug found by qwen35-mtp). Batched verify itself
  reverted negative (see `qwen35_mtp_r133.md`).
- Greedy parity `--spec off` vs `--spec mtp --spec-k 4`, ctx16384, 32 gen
  (`r133_q35_p*_*.log`, `r133_q35_rollback_run.log`): P1 ids identical
  `[11751,13,198,760,6511,314,9338,369,...] ×4`; P2 identical
  `[1017,11815,264,3777,855,6725,8105,13,...]`; P3 identical
  `[271,71093,12305,198,727,884,2784,11,...]` (32/32 each). MTP loads on this
  card sometimes fail `vkAllocateMemory` at default 86-slot cache under
  co-tenant VRAM; P1/P3 MTP runs used `INF_Q35MOE_CACHE_MB=3072` (74 slots) and
  matched the default-cache off ids.

## Qwen3 cache closeout (see qwen3_cache_r133.md; no code change)

- IQ3_XXS 128-gen: 5632/65 slots 32.2 ms, 18.90 misses/tok, 5245.5 MB →
  6144/69 **31.3 ms, 15.46 (−18.2 %), 4332.1 MB (−17.4 %)**, 128/128 ids
  identical to r130 baseline; 64-gen/24-gen also identical ids.
- Q4_K_M: 128-gen 40→42 slots 43.3→41.1 ms, misses 43.24→37.72 (−12.8 %),
  upload 18.8→16.7 GB (−11.3 %), ids identical 128/128; 64-gen 41-slot flips
  at 61–63 (`due to Rayleigh scattering` → `due to the scattering of`); clean
  Q4 decode is 42–46 ms/step (r132 142–813 ms was IO/co-tenant confounded).
- `INF_MOE_CACHE_FIT` stays opt-in (6144 already reaches same slots; fit only
  adds failed allocs); near-tie verdict/table in report; use
  `--expert-cache-mib 5632` if exact old long-greedy output required.
