# Round 131 handoff — incremental tool streaming, token history, femto GPU engine, Muse GPU verify, Qwen4 batch experiments

Follow-up to round 130 (`a7ab820`). Five workstreams; **four landed features
plus one honest negative** (Qwen4 batch next slice was slower and reverted).
Headline: **streaming tools are now truly incremental**, **femto runs on GPU
via `--femto-gpu`** (~143–145 ms/tok; Hello 16/16 + prompt1 8/8 exact with an
expert-slice cache), **Muse gets opt-in GPU verify/prefill** (p2 verify −27 %,
16-gen −17 %), **assistant token-id history** is wired but produced **0**
`cached_tokens` gain on canonical generations (mechanism verified with
differing ids), and **Qwen4 QSA/mHC batching attempts lost to r130** and were
reverted (r130 GDN-only batch retained).

## 1. Incremental tool-call streaming (`serve-tools`, task-17)

`crates/inferdna2-serve/src/server.rs` only (+~1960/−416, no other crate files).
Replaced buffered `handle_chat_tool_stream`/`chat_buffered_stream_chunks` with
`ToolStreamParser` (Start/Think/ThinkAfter/Prose/Block/RawFallback) +
incremental JSON scanners/fragment splitter + SSE writer; non-stream
`tool_calls_json` shares `tool_call_id(stamp,index)` (same
`call_<stamp:016x><index:04x>`).

- **Prose** outside `<tool_call>` streams as `delta.content` immediately; only
  a suffix that could be partial `<tool_call>`/`</think>` + trailing whitespace
  is held; markup never leaks; leading ` thinking`/`</think>` held and dropped
  when a call follows (kept raw when none follows).
- **Qwen3 JSON:** start chunk (`index`, `id`, `type`, `function.name`,
  `arguments:""`) the moment `"name"` parses; canonical argument fragments
  (sorted keys, compact; concatenation == non-stream `arguments_string()` for
  any key order; fragments split at top-level commas; validated at close
  against `parse_tool_call_body`) emitted at argument/top-level close — before
  generation ends.
- **Qwen4 XML:** each call emitted when its `</tool_call>` closes (multiple
  `<function=...>`/blocks in order; wrapper/array handled); JSON array blocks
  at close.
- Finish `tool_calls` iff any call emitted else original; `usage` + `[DONE]`;
  role chunk `{"role":"assistant","content":null}` lazy (early error = error
  event + `[DONE]` only).
- **Fallback:** malformed before any call chunk → raw text as content, no tool
  chunks, original finish; content == raw byte-exact for first-block/plain.
  Malformed AFTER a valid name was streamed keeps the start (`arguments:""`)
  and delivers the raw malformed span as content, finish `tool_calls`
  (non-stream would raw-fallback). Leading whitespace of the first prose piece
  kept raw (byte-exact fallback; later tool call keeps it where non-stream
  trims). Mid-stream `</think>` without leading think block can't retract
  streamed prose.
- Non-stream untouched; no-tools stream / `tool_choice:"none"` / `n>1` stream
  400 unchanged.
- **Live** (own server under gpu_lock): Qwen3-0.6B weather pure markup: start
  +179.1 ms, args +244.3 ms, finish +258.0 ms → name **79 ms before finish**,
  args 14 ms before; old buffered first delta == finish. Two blocks: start0
  200 / args0 267 / start1 344 / args1 409 / finish 423 ms. Qwen4-35B run2
  (30 tok/s): 12 content deltas 6.318–6.672 s, XML call 7.499 s, finish 7.569 s
  → first content **1.25 s before finish**, call 70 ms before; assembled
  content `"I'll check the weather in Paris for you right away."` + args
  `{"city":"Paris"}` == non-stream. Run1 (~9 tok/s): content 9.519–10.361,
  call 12.530, finish 12.931 → content 3.4 s / call 0.40 s before finish.
  Two-call prompts: both models emit both in order (indices 0/1, distinct ids,
  args exact); prose+tools, no-tools, `tool_choice:none` checked; streamed
  content+args == non-stream for both models.
- **Tests:** 13 new `tool_stream_*` tests replace 7 buffered ones
  (token-by-token splits of `<tool_call>`/JSON name/args/XML close, two JSON
  calls out-of-order keys → canonical sorted args, XML multi-function blocks,
  wrapper/array, prose before/between/after, malformed exact-raw fallback,
  malformed-after-name, think prefix, handler SSE shapes/ids/finish/usage/
  errors, empty gen). Serve 65 passed (24 server::tests + 35 json_grammar +
  6 history), 0 failed (+1 ignored doctest).
- Report [tools_stream_r131.md](tools_stream_r131.md); logs
  `scan_work/r131_qwen{3,4}_stream_live.log`, `r131_tools_serve_tests.log`.

## 2. Assistant token-id history (`serve-history` + lead wiring, task-18)

- `crates/inferdna2-tokenizer/src/lib.rs`: `encode_with_overrides(text,
  &[(sentinel, ids)])` — left-to-right scan; earliest start wins, ties longer
  sentinel then earlier entry; empty sentinels ignored; empty ids delete;
  unmatched entries ignored; empty overrides => `encode(text)` exactly. GPT-2:
  BOS once + text-derived double-BOS dedupe preserved (override at start never
  triggers it); SPM: `spm_add_bos`/`spm_add_space_prefix` state carried across
  segments (`encode_spm` refactored to share `encode_spm_fragment`; no behavior
  change). 4 new tokenizer tests incl. real Qwen3-0.6B template splice
  (`encode_with_overrides` matches `encode(original)`); tokenizer **11 tests**.
- New `crates/inferdna2-serve/src/history.rs` (+`pub mod history;`):
  `TokenHistory` (Arc<Mutex>, LRU cap `INF_TOKEN_HISTORY` default 64; 0
  disables), `new`, `for_arch` (enables only `qwen3*`, `qwen35*`, `qwen4exp`,
  `ernie4_5-moe`; Muse/Inkling/unknown disabled; `Default` disabled),
  `from_env_for_arch`, `record`, `lookup`, `len/cap/clear`, `sanitize_messages`
  (only assistant before last user; tool_calls empty; images 0; non-empty
  `content.trim()==content`; no ` thinking`/`</think>`; replaces content with
  `U+E000 DSHTOK{nonce}_{k} U+E001`, collision-checked against all message
  fields), `derive_content_ids` (decode all == text; else drop 1..=3 trailing
  tokens that decode empty or are all EOS/EOT; `tool_calls`/empty => None).
  6 tests (LRU/cap, arch gating, safe subset rewriting, sentinel collisions,
  real-Qwen3 sanitize+splice with native and differing recorded ids, derive
  stop/EOS/mismatch).
- **Wired by lead in `server.rs`:** `Shared.history: Arc<TokenHistory>` built
  with `from_env_for_arch(&sess.cfg.arch)`; `handle_chat` sanitizes messages
  (skipped for image requests), renders, then `encode_with_overrides`; records
  only when `!tools_on && !think && n == 1 && images.is_empty() &&
  params.stop_strings.is_empty()` (non-stream choices loop before
  `mem::take(text)`; streaming no-tools Done branch; tool-stream/completions/
  n>1 skipped). `INF_TOKEN_HISTORY_DEBUG=1` logs `[history] sanitize/record`
  + whether `ids == re-encode`.
- **Live result (honest):** `r131_history_live.py`, Qwen4 + Qwen3-0.6B,
  2-turn chat, history ON vs `INF_TOKEN_HISTORY=0`: debug confirms
  `sanitize enabled=true overrides=1`, `record ids=7 reencode=7 equal=true`;
  outputs identical; but **`cached_tokens` delta 0** (Qwen4 43→43, Qwen3
  21→21). Reason: canonical generations already re-tokenize identically and
  prefix reuse already extends through content (43 = prompt 36 + gen 7).
  A 6-prompt probe at temp 0.8–1.0 found 0/6 non-canonical (`ids == re-encode`).
  So the feature only helps when model-generated token ids differ from
  re-encoding the text (mechanism shown in unit test with differing ids:
  exact recorded ids spliced contiguously). Qwen3 non-think's think scaffold is
  not in history rendering → still no extension there. Kept wired/opt-out-able
  as a safe no-op on canonical outputs; do not claim a measured speedup.
- Report [token_history_r131.md](token_history_r131.md); live logs
  `scan_work/r131_history_live*.log`, `r131_hist_probe_run.log`.

## 3. femto GPU engine — expert cache + Runner/CLI wiring (`femto2`, task-16)

Files: `femto_gpu.rs` (+~437), `femto_cpu.rs` (+114), `cli/src/main.rs` (+12);
no new shaders. Report [femto_gpu_r131.md](femto_gpu_r131.md).

- **LRU expert-slice cache:** per slot gate_up (1,161,216 B) + down (580,608 B)
  = 1.74 MB; default pool `min(free_after_arena−384 MiB, 2048 MiB)` → **1232
  slots/2046 MiB** here (`INF_FEMTO_GPU_EXPERT_MB` 0..4096; 0 = min 8 slots;
  3072 MiB tested = 1849 slots; alloc failure halves+retries; keys
  `(phys,expert)`; loop passes/tokens hit; eviction only when full; `reset()`
  keeps cache). `INF_FEMTO_GPU_CACHE_TRACE=1` per-token hits/upload/evictions;
  `INF_FEMTO_GPU_TRACE=1` adds slice-hit counts. K/V budget clamp halves ctx
  down to 64 if needed; default ctx 4096 kept. New non-ignored
  `expert_cache_lru_policy` test.
- **Wiring:** `FemtoCpu.gpu: Option<FemtoGpuForward>`; `INF_FEMTO_GPU=1` opens
  GPU, any open/alloc error logs + falls back to CPU; prefill/decode/logits/
  pos/max_ctx/reset/set_pos dispatch; `nthreads()` = 0 in GPU; GPU snapshots
  unsupported (`supports_state_snapshot()==false`; `prefill_with_snapshots`
  returns empty → session replays). CLI `--femto-gpu` on `run`/`chat`
  (sets env; `serve` via env only, not live-tested). Note: `session.rs`
  `open_femto` still logs "CPU reference ... 0 threads"; docs updated.
- **Oracle/live:** **Hello 16/16 exact**
  `[11,149904,150087,153221,149882,150643,149878,220,18,35,150212,149879,149878,220,18,35]`
  (2,320.4 ms/16 = 145.0 ms/tok at c2048; 2,287.3 ms = 143.0 ms/tok at c3072,
  0 evictions); **prompt1 8/8 exact**
  `[152717,13,68014,371,151451,149879,151194,149884]` (1,452.8 ms/8 = 181.6
  ms/tok); default ctx4096 `Hello` 4 exact (`[11,149904,150087,153221]`,
  531.5 ms/4 = 132.9 ms/tok, prompt 292.5 ms; pool 2046 MiB); `--femto-gpu`
  flag prompt1 4 `[152717,13,68014,371]` 481.1 ms = 120.3 ms/tok; CPU default
  unchanged (`Hello` 2 8,072 ms = 4.04 s/tok); `chat --femto-gpu --ctx 64
  --max-new 2` 1 turn works (prompt cold 5,342 ms, gen 194 ms).
- **Cache/speed:** Hello 16 hits 37.0 % (t0) → 84.1 % (t5) → 91.7 % (t15),
  overall 4896/6144 = **79.7 %**; misses 78.0 slices/tok; upload **129.6 MB/tok
  vs 667 MB/tok (−80.6 %)**; evictions 16 (c2048)/0 (c3072); prompt1 77.2 %/
  145.3 MB/tok. **143–145 ms/tok vs 287 ms r130 (~2.0×)**, ~10× in-run CPU
  (1.44 s/tok), ~28× CLI CPU (4.04 s/tok). Trace after cache: 8/8-hit visit
  1.7 ms (sub1 0.5 + meta 0.5 + phase2 0.6), 6/8 3.5 ms, 4/8 5.5 ms, 2/8
  6.9 ms; upload ~19 ms/tok; **fixed per-visit ~1.7 ms × 48 ≈ 82 ms/tok floor**
  blocks the 40–60 ms projection. Next: merge phase2(i)+phase1(i+1) submits /
  overlap router readback or batched visits.
- **Tests/build:** 7 ignored `femto_gpu::tests` pass (65.6 s; forward parity
  worst max_abs 4.864e-5, r=1.0, greedy `[152717,13,68014]`, bench mean
  239.8 ms); engine 62 passed/25 ignored (incl. other agents' WIP ignored),
  workspace 151 passed. `--femto-gpu` not on serve CLI; GPU init-failure
  fallback implemented but not forced live; >3072 MiB single-alloc untested.

## 4. Muse GPU verify/prefill (`muse-gpu`, task-19) — opt-in

Files: new `shaders/muse_gemm_iq3_soa.comp`, `muse_gpu.rs` (+508/−1),
`muse_cpu.rs` (+422/−2); `muse_dflash.rs` untouched; no CLI/runner/serve edits.
Report [muse_gpu_r131.md](muse_gpu_r131.md).

- `INF_MUSE_GPU_VERIFY=1`: verify chunks (`all_logits`, m≤16: DFlash
  `[anchor]+drafts`, prompt-lookup) run offloaded layers' 8 matmuls (+ head)
  on packed VRAM weights via new IQ3_XXS SoA batched GEMM (16 tok×64 out;
  bit-identical to `gemm_iq3x_n64` on 4 shapes; `muse_gemm_iq3_soa_matches_generic`)
  + existing `gemm_q4k_n64` (wk/wv) + `gemm_q5k_n64` head; CPU keeps norms/qk/
  RoPE/attention/gate/SwiGLU/KV → state/taps/snapshots unchanged.
  `INF_MUSE_GPU_PREFILL=1`: same GPU layer path for prompt chunks m≤64.
  `INF_MUSE_GPU_CHUNK_PROF=1` stage timers; `set_gpu_chunk`; ignored
  `muse_gpu_verify_matches_cpu` parity test. Default off allocates no buffers;
  off matches pre-change binary (verify 1869.2 old vs 1867.9/1897.8 off).
- **Bench (p2 DFlash k14, ctx 2048, warm, same window, 2 runs):** verify
  1883→1368 ms (**−27 %**); 16-gen 2651→2196 ms (**−17 %**; 6.0→7.3 tok/s);
  n24 5093→4367; n32 5506→4692; rebuilt-binary smoke verify 1279.5 / gen
  2034.7 (7.9 tok/s). Ids identical on p2 n16/n24/n32 (14/14, 20/20, 28/28
  accepted) and prompt-lookup k8 n16 (15/15; gen 2784→2153 ms, −23 %).
  Short 6-tok prompt prefill 1313.6/1319.6→1022.5/1038.3 ms (**−22 %**), id
  identical; p2 55-tok prefill 4743 vs 4539 ms (+2–5 %, neutral/slower) →
  prefill only pays for short chunks; gate m≤16 if ever default-on.
  Stage prof m=15: GPU 31 layers+head 648.5 ms (qkv 76.5, attn 30.1, wo 41.9,
  ffn 457.6, head 42.4) + CPU 21 layers 684.1 ms; IQ3_XXS GEMM ~0.8 TFLOPS is
  the lever.
- **Parity caveat:** p2/n24/n32/prompt-lookup greedy exact, but short-prompt
  DFlash has one near-tie flip vs CPU verify: verify2 row1 CPU top1 `11698`
  @16.557304 margin 0.001802 vs GPU `26049` @16.557804 margin 0.076536; GPU
  matches base non-spec greedy `[13796,26,589,7963,323,26049,373,30827]` (CPU
  verify DFlash currently diverges from base there). Max scaled-logit diff vs
  CPU verify 1.62 (verify1)/0.62 (verify2); `ngl=1` gives 1.506 already; GPU
  head contributes ~0. **Keep opt-in** until broader near-tie sweep.
- Tests: 2 new ignored GPU tests; engine 62/25 ignored, workspace 151 passed;
  `muse_gpu/` logs; release bin rebuilt + smoke.

## 5. Qwen4 batch next slice (`batch2`, task-15) — NEGATIVE, r130 retained

Report [qwen4_batch_r131.md](qwen4_batch_r131.md); `qwen4_gpu.rs`/
`qwen4_cpu.rs` byte-identical to `a7ab820`; mHC shaders moved out of `shaders/`
to `scan_work/r131_mhc_shaders/`; `INF_QWEN4_BATCH` default OFF.

- Retained r130 GDN-only (quiet, same binary): 2058 token **51,023.0 ms**
  (40.3 tok/s) → batch **47,351.0 ms** (43.5 tok/s) = **−7.2 %**, `" The
  capital"` equal; decode 29.1 vs 29.3 ms (r130 original window 50,600→46,632,
  −7.8 %).
- **QSA-projection batching only:** 2058 off 51,057.0 → on 50,018.0 ms
  (−2.0 %), **+2.67 s worse than r130 batch**; 32 ids 1,076.7 vs 1,144.6;
  exact `" The capital"`.
- **QSA + true batched mHC** (4 new `mhc_*_batch.comp` shaders + flat residual
  + batched down/up/combine): 2058 off 50,767.4 → on 49,582.8 ms (−2.3 %),
  **+2.23 s worse than r130 batch**; 32 ids 1,106.8 vs 1,132.6; exact.
  4096 ctx8192 ran in an asymmetric loaded window (token 160.4 s @25.5 tok/s
  vs batch 110.7 s @37.0 tok/s; `" is Paris"` equal) — not a valid comparison.
- Short default-on prototype: 8 ids batch 436.2 vs token 384.9 ms (+13.3 %
  slower); 16 ids 628.1 vs 643.8 (−2.4 %); 5 ids ineligible → any future
  default-on needs ≥16–24-token threshold.
- **Why:** QSA `idx_q/idx_k/wk/wv` are BF16 on all 10 layers → cannot
  batch-GEMM (PackedGemv host sync); only `wq` (2048→8192) + `wo` (4096→2048)
  batch, needing host-visible `batch_o` staging + 5×16 row copies into
  device-local O slots + per-row mixed/qsa_attn copies + barriers; copy/barrier
  cost exceeds saved GEMV work (~3.4 s lost vs r130). Batched mHC recovered
  only ~0.4 s (down `[8192→260]` Q8_0 grid x=9 WGs; per-row mixed→`mhc_mix_dev`
  8 KB, qkv→`gdn_qkvz` 48 KB, gn→`batch_x` 16 KB, moe_out→`batch_moe` 8 KB
  copies + combine remain). Next ideas: device-local staging; dedicated
  multi-row mHC-down kernel; row-strided shader offsets.

## Tests / build / docs

- `cargo test --release --workspace`: exit 0 — engine **62 passed + 25
  ignored**, gguf 10, model 3, **serve 65**, tokenizer **11** → **151 passed /
  25 ignored**; release build exit 0. Logs `scan_work/r131_tests.log`,
  `r131_build_revert.log`, `r131_final_tests.txt`.
- Docs: README, OPERATIONS, ARCHITECTURE, qwen4, femto, muse, STATUS
  (milestone 131 + table + next steps), PLAN, PRIOR_ART, ROUNDS (title
  113–131 + historical mojibake repaired), tools/ref README, this handoff;
  reports copied to `tools/ref/{femto_gpu,tools_stream,token_history,muse_gpu,qwen4_batch}_r131.md`.
- No unrelated process kills; GPU runs via `gpu_lock.py`/own lock; no lock
  left held.

## Next

1. **femto:** merge phase2(i)+phase1(i+1) / batched visits (82 ms/tok floor),
   wider pool, GPU snapshot docs, serve-env live test, fallback-force test;
   then consider auto-enable for long generations.
2. **Qwen4:** r130 GDN-batch baseline; device-local staging/dedicated
   mHC-down + row-strided offsets; QSA wq+wo only after that; grouped MoE;
   MTP verify.
3. **Serving:** tool_choice enforcement, n>1 streaming, echo/prompt logprobs,
   streaming logprobs, general JSON Schema features; measure token history on
   non-canonical/adversarial generations; tools/think history shapes.
4. **Muse:** faster IQ3_XXS GEMM (~0.8 TFLOPS; ffn 457.6 ms), chunk
   attention/KV on GPU, auto m≤16 prefill gate, near-tie sweep, draft on GPU.
5. **Femto/multi-track donor sharing; Qwen3 auto-fit default decision**
   (currently opt-in; 6144 flag documented).
