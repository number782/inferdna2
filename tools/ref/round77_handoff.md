# Round 77 handoff — Muse DFlash2 draft runtime + `--spec draft` (greedy, target-exact)

Follow-up to `round76_handoff.md`. Docs updated: README, M6 §2.81 + status/log,
STRETCH §7, REQUIREMENTS, IMPLEMENTATION_PLAN, ARCHITECTURE ADR-14 (+ADR-13),
ENGINE_FLOW §4b, m6_validation, this file. **`flow` now: 13 fast, `gaps: none`,
`next: none` ("fast path complete for this architecture").**

## What landed
- **`crates/inferdna2-engine/src/muse_dflash.rs`** (new, exported `MuseDraft`,
  `DFLASH_TAP_ROW=33280`):
  - `MuseDraft::open(path)`: validates arch `dflash` + fixed geometry (5 layers
    hidden 6656, FFN 19968, 32 Q / 8 KV x128, block 16, conv kernel 2/group 16,
    selector rank 256/top-k 16, SWA 2048, rope base 500000, eps 1e-5,
    `target_layers == [2,14,26,38,50]`, non-causal, mask token from
    `tokenizer.ggml.mask_token_id`). Q4_K (36 tensors) + BF16 (13: 10 conv
    projections + selector hidden/prev/next) dequantized to row-major f32;
    F32 copied. ~11.1 GiB resident; load **2.6-3.0 s**; pool threads
    `INF_DFLASH_THREADS`/`INF_MUSE_THREADS` (max 16).
  - `encode_inject(target, taps, positions)`: taps `[n][5][6656]` (layers
    2,14,26,38,50) -> `fc` [6656,33280] -> RMSNorm `enc.output_norm` -> per
    layer `K=wk@`, `V=wv@` -> K per-head RMSNorm (`attn_k_norm`) + NeoX RoPE at
    target pos -> K/V in ring `[5][8][2048][128]` (V raw).
  - `draft_block(target, anchor, base, n_draft)`: tokens `[anchor, MASK x n]`
    at `base..base+n`, inputs = raw target `token_embd` IQ3_S rows; per layer:
    LN1 -> `attn_conv_proj` -> dynamic conv side 0 -> Q/K/V (no bias) -> Q/K
    per-head RMSNorm -> NeoX RoPE (base 500k) -> non-causal GQA (32 Q/8 KV,
    scale 1/sqrt(128), context `j >= p-2047` from ring + all block positions)
    -> Wo -> conv side 1 -> residual -> LN2 -> `ffn_conv_proj` -> conv side 0
    -> SwiGLU (`silu(gate)*up`) -> down -> conv side 1 -> residual. Dynamic conv
    exact: `out[t,ch] = sum_tap (base[ch,tap,side] + dyn[t, side*832 + tap*416 +
    ch/16]) * values[t-tap,ch]`, tap 1 zero at block start.
    Final `output_norm` -> h; raw target Q5_K head (`target.raw_head_rows`,
    Q8_K hidden, **no** logit_scale/tanh) on rows 1..n; top-16 candidates per
    row (descending logit, tie id); selector `gate = selector_hidden @ h`,
    greedy walk starting `pred=anchor`: `S(b) = U_i(b) + <A(pred)*gate_i, B(b)>`
    (A/B from BF16 tables, row `id*256`); emits candidate ids.
  - `gemm` = `matrixmultiply::sgemm` split over output rows across `MusePool`.
- **`muse_cpu.rs`**: `TARGET_TAP_LAYERS=[2,14,26,38,50]`; fields `tap_capture`,
  `taps`; captures residual `x` at top of those layers in both
  `forward_chunk_opts` (chunk path: prefill/verify) and `forward_one` (decode);
  `set_tap_capture`, `take_taps`; `token_embd_rows_raw` (raw IQ3_S rows),
  `raw_head_rows` (raw Q5_K, no transforms), `verify_anchor_drafts(anchor,
  drafts)` -> logits rows for `[anchor]+drafts` (<=16).
- **`runner.rs`**: `set_tap_capture`, `take_taps`, `verify_anchor_drafts`.
- **`session.rs`**: `muse_draft: Option<MuseDraft>`. Draft load: `arch ==
  "dflash"` requires Muse target (`MuseDraft::open`), Muse requires dflash;
  other targets keep the dense draft path. `--spec draft|auto` with a dflash
  draft → `SpecMode::Draft`; `spec_k` capped to 15. `spec_active` for Muse Draft
  requires greedy (`--temp 0`); non-greedy falls back to the baseline loop with
  tap capture off. `hybrid=false` and `reuse=0` while `muse_draft.is_some()`
  (no KV snapshot restore; prompt is always fully re-prefilled and prompt taps
  injected). DFlash greedy branch in the spec loop:
  - anchor=`argmax(logits)` at `base=kv_tokens.len()`;
    `k=min(spec_k, n_draft_max=15, remaining-2, ctx_room-1)`;
  - draft block; target verify `[anchor]+drafts`; `lds[0..k]` after anchor..;
    accept prefix `r` (compare `argmax(lds[i])` to `drafts[i]`),
    `next = argmax(lds[r])` (r==k → bonus `lds[k]`);
  - emit anchor, accepted drafts up to `r`, `next` (stop/max handling as
    generic spec: stop token not emitted/kept; anchor always kept);
  - rollback target to `new_pos = base+1+keep` (`keep`=emitted accepted drafts),
    `kv_tokens = prefix+anchor+drafts[..keep]`, `logits = lds[keep]`;
  - inject verify taps for anchor+kept drafts; if continuing, decode `next`,
    capture its tap, inject at `new_pos`; else stop/max break;
  - single-token path when `k==0` (decodes/injects anchor tap too);
  - `--spec draft --draft <dflash.gguf> --spec-k 1..15`; `--spec auto --draft`
    selects DFlash. `chat` needs `--temp 0` for DFlash (default 0.7 → fallback).
- **CLI help/banner**, **capabilities** (`schedule.spec` Fast; `flow` 13 fast,
  gaps none, next none).
- **Tests**: fast unit tests in `muse_dflash` (`q4k_dequant_known_block`,
  `topk_candidates_order_and_ties`, `conv_dflash_formula`,
  `neox_rope_rotates_halves`) + ignored `dflash_smoke_short_prompt`
  (target prefill 1.88 s + 199,680 taps; draft load 3.0 s; encode 53 ms; block
  n=6 680 ms; verify 1/6 accepted). Workspace: engine 37 + 3 ignored (microbench,
  vision synthetic, dflash smoke), gguf 7, model 1, serve 6, tokenizer 2.

## Validation (greedy ids exact vs baseline everywhere; loaded GW2 window)
Reference b13565 `llama-server` CPU (`-dev none -ngl 0`; see `r77_llama_*`):
- DFlash2 server (8099, `--spec-type draft-dflash2 -md dflash-Muse...Q4_K_M
  --spec-draft-n-max 15 --spec-draft-n-min 1`):
  - short: prompt 2174 ms, predicted 8 in **5416 ms** (773.8 ms/tok), draft 10 /
    accepted 4, text ` Paris. The capital of Italy is Rome`.
  - p2: prompt 5482 ms, predicted 16 in **2056 ms** (137.1 ms/tok), draft 14 /
    accepted 14, text ` The quick brown fox jumps over the lazy dog while the
    sun sets slowly behind the`.
- baseline server (8100): short 2971 ms (424 ms/tok), ` Paris. The capital of
  France is Paris` (differs from inferdna2/b13413/DFlash reference!); p2 6503 ms
  (433.6 ms/tok), same p2 text.
- `llama-completion.exe` crashed 0xC0000409; server used as oracle.
- fetched `r77_b13565_server_context.cpp`: `pos0 = prompt.tokens.pos_next()`,
  `id_last = slot.sampled`, verify batch = `[sampled, spec_draft...]` → confirms
  anchor+next semantics implemented here.

Ours:
| case | ids | accepted | gen ms (ours / baseline) | notes |
|---|---|---|---|---|
| p2 16-gen k14 | exact `[589,7202,27756,92637,67072,1278,290,37463,10877,2467,290,9943,9240,29756,11324,290]` | 14/14 (100%) | **3341.5 / 9513.4 (2.85x)** | draft block 756 ms (FFN 542, attn 103); prompt 10.95 s vs 9.86 s; wall 19 vs 21 s |
| p2 8-gen k8 | exact first 8 | 6/6 | 2300.1 / — | one block |
| p2 20-gen k14 | exact `[...,56037,51407,341,290]` | 16/16 (14+2) | **5849.1 / 12124.9 (2.07x)** | round 2 anchor=56037 k2 drafts [51407,341] next=290 |
| p2 stop-id 92637 | `[589,7202,27756]` | 14/14 before stop | 3840.8 / — | text `The quick brown`, finish stop |
| p2 ctx61 max6 | exact `[589,7202,27756,92637,67072,1278]` | 4/4 | 1931.7 / 3191.5 | context boundary |
| 64x64 image + DFlash k3 | exact `[328,19669,200023,2991]` | 2/2 | 1777.6 / 1999.2 | wall 46.9 vs 37.0 s (vision+prompt) |
| short 6-tok 8-gen | exact `[13796,26,589,7963,323,26049,373,30827]` | 2/9 (22%) | 5957.8 / 4389.8 (**slower**) | text ` Paris. The capital of Italy is Rome`; reference DFlash also slower (5.42 vs 2.97 s) |
| non-greedy temp0.7 seed1 | same text `Paris. The capital of the United States` | fallback | 4374.0 / 4371.9 | baseline loop |
| `--spec auto --draft` p2 n8 | exact first 8 | 6/6 | 2330.8 | selects DFlash |
- `bench --spec draft`: `drafted 9 accepted 2 (22.2%) over 8 generated`.
- Flow `r77_muse_flow.txt`: 13 fast, gaps none, next none.

## Bugs found/fixed
- Test expectation for Q4_K low/high nibbles (fixed test; dequant matches known
  block).
- DFlash non-greedy fallback failed `dflash prompt taps: got 0 tokens` because
  prompt tap injection ran even when tap capture was disabled (`spec_active`
  false); gate `if dflash && spec_active` fixed. Fallback verified identical to
  baseline.
- `llama-server` needs `--spec-type draft-dflash2`; default `--spec-type`
  otherwise does nothing (observed draft_n only with explicit type). Its
  `dflash requires ctx_other` message is normal memory-fit noise.

## Limits / notes
- Draft weights are f32 (~11.1 GiB + 84 MiB ring; 2.6-3.0 s load). Keep Q4_K
  compressed and dequant rows into a GEMM tile would cut memory/bandwidth;
  bring-up chose f32 for simplicity/exactness.
- `raw_head_rows` quantizes draft hidden to Q8_K (target head's normal kernel)
  while b13565 applies f32 hidden × Q5_K; selector U_t differs slightly →
  acceptance can differ on uncertain prompts (short 2/9 vs ref 4/10); p2
  14/14 matches reference exactly. Output is always target-exact.
- Short/uncertain prompts are slower (fixed k, draft 0.6-0.76 s/block + verify
  overhead); no adaptive k or auto-disable. `--spec-k 14` gives the p2 result;
  default `--spec-k` 4 under-uses the block. `--spec prompt` remains an option.
- Snapshots/prefix reuse disabled under DFlash (`reuse=0`, `hybrid=false`):
  every request re-prefills the prompt (with DFlash p2 prompt is ~10 s loaded,
  dominating wall); draft context built from prompt taps each time.
- Only single sequence; no `serve --spec/--draft` flags; no rejection sampling
  for non-greedy; no DFlash1/DSpark/LiliCorr; SWA boundary (`j >= p-2047`) not
  directly tested beyond 2048 context; `MuseDraft` dequant/loader assumes fixed
  geometry and shared target token_embd/output; `target_layers` fixed.
- b13565 baseline server short-output disagreement noted; DFlash reference
  matches inferdna2 and b13413.
- Draft load + target model fit in the 96 GB box; target mmap 10.7 GiB (no
  Vulkan Muse path).

## Next round candidates
1. **Prompt GEMM**: real tiled IQ3_XXS×Q8_K AVX2 (or wider rows×tokens register
   tile) — still 2.5-2.7x behind llama on p2 prompt (7.1-7.8 vs 2.87 s quiet);
   dominates DFlash wall (p2 wall 19 s = ~10 s prompt + 7 s load + 3.3 s gen).
2. **DFlash polish**: compressed Q4_K draft + batched f32-dequant GEMM; adaptive
   k (shrink on rejection / grow on accept, or disable on low acceptance);
   f32 activation Q5_K raw head for selector fidelity; re-enable prefix/snapshot
   reuse under DFlash by replaying draft injection from cached taps or
   checkpointing draft ring; `serve --spec draft`; multi-sequence.
3. **Vision polish**: Lanczos/Pillow non-square exactness, optional HF pos
   variant, image part ordering, HTTP fetch policy; robustness tests for
   image snapshots/serve.
4. **Snapshot/robustness suite**: formal tests for prefix reuse, stop tokens,
   ctx boundaries, DFlash rollback, image+snapshot+serve; Vulkan Muse path.

## Quick commands
- DFlash p2: `$p2=(Get-Content tools\ref\bench_p2_trim.txt -Raw); .\target\release\inferdna2.exe run <Muse> --prompt $p2 --raw --max-new 16 --temp 0 --token-ids --ctx 2048 --spec draft --draft S:\qwen4\dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf --spec-k 14`
  with `INF_SPEC_DEBUG=1 INF_DFLASH_PROGRESS=1 INF_DFLASH_DEBUG=1`.
- short: `--prompt 'The capital of France is' --raw --max-new 8 --spec-k 6`.
- b13565 reference:
  `llama-server.exe -m <Muse> -md S:\qwen4\dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf --spec-type draft-dflash2 --spec-draft-n-max 15 --spec-draft-n-min 1 -c 4096 -t 16 -dev none -ngl 0 --host 127.0.0.1 --port 8099 --no-warmup`
  then POST `/v1/completions` `{max_tokens:16, temperature:0, top_k:1, seed:1, cache_prompt:false}`; compare `timings.draft_n/draft_n_accepted`.
- Engine smoke: `cargo test --release -p inferdna2-engine muse_dflash::tests::dflash_smoke_short_prompt -- --ignored --nocapture`.
- Kill own servers: `Get-Process inferdna2,llama-server -ErrorAction SilentlyContinue | Stop-Process -Force` (check first).

## Logs / artifacts
`r77_build.err`, `r77_workspace_tests.txt`, `r77_engine_tests.txt`,
`r77_muse_flow.txt`, `r77_dflash_*.txt` (short_run, smoke_short, p2_k14,
p2_n8, p2_n20, p2_stop, ctx61_n6, short_nongreedy, auto_p2_n8, img64),
`r77_base_*.txt` (p2, p2_n20, short_nongreedy, ctx61_n6, img64),
`r77_bench_dflash_short.txt`, `r77_llama_dflash_server.log`,
`r77_llama_dflash_ref*.txt/json`, `r77_llama_dflash_{short,p2}_full.json`,
`r77_llama_base_server.log`, `r77_llama_base_ref.txt`,
`r77_llama_base_{short,p2}_full.json`, `r77_b13565_server_context.cpp`,
`round77_handoff.md`.
