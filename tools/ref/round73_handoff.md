# Round 73 handoff — Muse prompt-lookup speculative decoding

> Follow-up: round 74 (`round74_handoff.md`) landed the batched Q5_K LM head
> (priority 1 below): k8 verify 1.72 -> 1.54 s, k8 16-gen 3.73-3.80 s. Round-73
> numbers below are the pre-head baseline.

Follow-ups: `round70_handoff.md` (text decoder), `round71_handoff.md` (many-token
prefill + snapshots), `round72_handoff.md` (kernel experiment + vision/DFlash2
probes). Current docs: README, M6_RESULTS §2.74-§2.77 + status, STRETCH_STATUS §7,
REQUIREMENTS, IMPLEMENTATION_PLAN, ARCHITECTURE ADR-12, ENGINE_FLOW §4b,
m6_validation round 72/73, and `round72_{vision,spec}_probe.md`.

## What landed in round 73
- `crates/inferdna2-engine/src/muse_cpu.rs`
  - `forward_chunk` -> `forward_chunk_opts(tokens, want_logits, all_logits)`;
    `all_logits` computes the Q5_K head at every chunk position and pushes into
    `verify_logits` (new scratch field on `MuseCpu`; not in snapshots).
  - `pub fn verify_drafts(&mut self, drafts: &[u32]) -> Result<Vec<Vec<f32>>, String>`:
    validates non-empty, `<=16` tokens, capacity (via forward_chunk_opts), feeds
    all drafts as one batched causal/SWA chunk, returns `logits` after each draft
    (logits[i] predicts the token after draft i), advances `pos` by k. Empty
    drafts -> Ok(empty).
  - The batched path uses the default shared-decode many kernel; verify is
    causal/SWA correct with no mask changes (attention at position p reads keys
    <= p; chunk KV writes beyond p are ignored by the causal bound; SWA start
    slides per token).
  - No snapshot format change: `snapshot_state` copies pos + used K+V prefix, and
    `set_pos(base+keep)` is a complete rollback for Muse (append-only f32 KV, no
    recurrent state; stale tail beyond pos is never read/restored).
- `crates/inferdna2-engine/src/runner.rs`: `Runner::MuseCpu(e) => e.verify_drafts(drafts)`.
- `crates/inferdna2-serve/src/session.rs`
  - Muse open: allow `Off`, `Prompt`, `Auto` with no `--draft`; reject `Draft`,
    `Auto`+`--draft`, `Mtp` with "muse-glimmer CPU supports only --spec prompt
    (greedy; no draft model/MTP)". CPU-backend rejection narrowed to
    `Qwen35Cpu` only.
  - Spec loop: `ctx_room = ctx - kv_tokens.len()`, `k_eff = min(spec_k_cur,
    remaining, ctx_room)` (0 room -> no drafts -> normal path/error).
  - End-snapshot logits fix: after verify/rollback, local `logits` is set to
    `keep_drafts==0 ? pre-verify logits : lds[keep_drafts-1]`; end snapshot stores
    local `logits` instead of `runner.last_logits` (the latter may be stale after
    partial acceptance or a stop token in the draft block). Applies to all
    backends using the spec path.
- `crates/inferdna2-engine/src/capabilities.rs`: new Muse `schedule.spec_prompt`
  Fast card; flow step `spec_prompt` for muse arches; `engine.forward` notes;
  `schedule.spec` DFlash2 stays Missing with updated note; `collect_next`
  updated. `flow` now has **11 fast steps** (embedding, residual, mixer.full, head,
  state.kv, state.snapshot, schedule.read, spec_prompt, engine.wiring + loader/
  tokenizer) + gaps **vision, dflash2**.
- `crates/inferdna2-cli/src/main.rs`: `--spec` help notes Muse only prompt/off/
  auto-no-draft; backend line mentions shared-decode many prefill + prompt-lookup.
- Ignored microbench `microbench_iq3_batch` kept (round 72) for prompt-kernel work.

## Measured (GW2 desktop game was running; loaded window; ratios within window)
- p2 55-token prompt + 16-gen greedy, interleaved A/B:
  - baseline: 8.86 / 9.18 / 9.69 s (median 9.18; r75 quiet window was 7.36)
  - `--spec prompt --spec-k 4`: 4.75 / 5.02 / 5.27 s (median 5.02) = **1.83-1.93x**, 14/14 accepted
  - `--spec prompt --spec-k 8`: 3.44 / 4.01 / 4.18 s (median 4.01) = **2.30-2.58x**, 15/15 accepted
- p2 24-gen: baseline 13.55 s -> k4 7.06 s (1.92x, 21/21) / k8 5.93 s (2.29x, 22/22).
- verify k8: first 8-draft verify 1.72 s (~215 ms/pos incl. unbatched Q5_K head
  ~35-45 ms/token); second verify ~1.5 s + bonus feed ~0.6 s.
- end-to-end p2 16-gen: wall 19.4-21.5 s baseline -> 14.1-14.9 s k8 (1.36-1.45x;
  prompt unchanged); repeated serve completion: first 13.86 s (prompt 9.78 +
  gen 4.01), requests 2/3 restore prefill pos55 in 0.6 ms, 55 cached/0 new,
  wall 4.10/3.99 s, same text (baseline gen 8.8 s -> 2.2x).
- Edge parity: all max-new 1,2,3,4,5,7,11,24 prefix/full exact for k4 and k8;
  `--stop-id 92637` => `[589,7202,27756]` for base/k4/k8 (partial keep 3<k);
  short no-match => 0 drafts, ids exact; non-greedy temp0.7 seed1 identical
  ids with/without spec; `--spec auto` p2 n2 exact; guards reject draft/mtp/
  auto+draft.
- 3-turn chat with spec enabled (`--spec-k 8`, snapshots): turn1 142 new prompt
  24.4 s + gen 1.6 s; turn2 142 cached/21 new prompt 4.2 s + gen 2.2 s;
  no drafts matched in chat (baseline path).
- Tests: workspace pass; engine 28 passed + 1 ignored microbench, gguf 7,
  model 1, serve 4, tokenizer 1. Flow: 11 fast + 2 gaps.

## Key gotchas
- GW2 (PID at 22:00) and prior subagents made timing noisy; always compare
  within a window (interleaved baseline/spec); quiet-window r75 numbers differ
  (~7.3 s base prompt, 7.36 s base 16-gen).
- PowerShell: `Get-Content -Raw` attaches PS note properties; `ConvertTo-Json`
  then serializes a string as `{"value":...,"PSPath":...}`. Use
  `[IO.File]::ReadAllText(...)` or `[string]$p` for JSON bodies; for CLI args it
  is fine. Avoid `Set-Content -Encoding UTF8` (PS5 adds BOM) for JSON.
- `run --token-ids` prints `generated ids:`; `--max-new 1` triggers no draft
  (remaining=1 -> k_eff=0). `--stop-id` semantics: stop token not emitted; keep
  `emitted` accepted drafts; end snapshot logits are at `base+keep` (for stop at
  draft index 3, keep=3, logits = lds[2]).
- `Session::spec_active` for Prompt requires greedy; non-greedy `--spec prompt`
  falls back to baseline silently (spec_mode still Prompt, only `[spec]
  prompt-lookup mode` line prints).
- Muse `verify_drafts` does NOT set `last_logits`; Session's local `logits` is
  authoritative for the end snapshot. If adding another spec loop, keep this.
- No tiled kernel in current source; `INF_MUSE_M4=1` is the only kernel A/B;
  `INF_MUSE_TILED`/`INF_MUSE_MANY` are gone. Do not resurrect the removed
  tiled-lite (slower + logit drift).
- `forward_chunk_opts` head is per-token unbatched (`head_from_x`); for k=8
  ~0.3 s is head. Batched Q5_K head is the next easy verify win.

## Next priorities (in order)
1. **Batched Q5_K head** (`q5k_dot_many` + `head_from_many`): share Q5_K row block
   decode (d/dmin/scales/qh/qs/bsums) across k<=8 rows; return k logit vectors.
   Expected save ~0.3-0.5 s per k8 verify (~10-15% of spec decode; p2 16-gen k8
   ~4.0 -> ~3.5 s). Must preserve argmax parity (top-5 logits) vs `head_from_x`;
   unit test synthetic Q5_K rows vs per-row `q5k_dot_q8k`; p2 ids exact.
2. **DFlash2 draft for Muse** (bigger): download `dflash/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf`
   (~2.96 GB, unsloth; Q4_K_M 1.88 GB) — confirm URL/licenses before download;
   implement a separate `muse_dflash2` draft runtime from `round72_spec_probe.md`
   (dflash arch loader, target-layer taps [1,13,25,37,49] = layer inputs at
   indices 2,14,26,38,50 in 1-based layers, fc/encoder/conv/selector, block 16,
   mask 201818, draft KV injection, target head) then block draft -> existing
   `verify_drafts` (greedy) and Session `--spec draft` path (currently rejects
   Muse draft; needs Runner/draft block API + `--draft` arch check). This is the
   real decode multiplier beyond prompt-lookup (~2-3x further expected on
   non-repetitive prompts).
3. **Vision** (`round72_vision_probe.md` §5): image decode crate or minimal
   PNG/JPEG reader, smart_resize/LANCZOS/normalize, `muse_vision.rs` CPU ViT
   (fold w0+w1, 50 blocks, 37 window/13 global, 2D RoPE pairs, LayerNorm,
   GELU-erf, pixel-shuffle 2x2 -> 6144 -> mm0/1/2 -> 6656, weightless RMSNorm),
   `<|patch|>` expansion `<|image_start|>+N<|patch|>+<|image_end|>`, embedding
   override in `muse_cpu.rs` (`x` from image vectors at image positions; skip
   token_embd lookup; apply weightless RMSNorm). Validate first against
   `llama-mtmd-debug -p encode -n 896 --image ...` tensor dumps from b13565 and
   deterministic caption. CPU ViT ~47-63 s/image (16 threads), 1024 embeddings;
   CLI `--mmproj`/`--image`, serve `image_url`.
4. **Prompt compute** (if still chasing llama): real tiled int8
   IQ3_XXS x Q8_K GEMM (llama's `tiled_run_microtile_avx2` pattern: unpack
   weights to unsigned bytes + biased q8 once per 16x16 tile, 8-token register
   groups) to approach ~1 TFLOPS; currently 349-387 GFLOPS (2.5-2.7x behind on
   prompt).
5. Other: snapshot/CLI integration tests; `--spec prompt --spec-k 4` vs 8
   adaptive tuning; DFlash2 non-greedy rejection sampling later; optional Vulkan
   Muse path.

## Useful commands
- Build: `cargo build --release 2> tools\ref\r73_build2.err`
- Tests: `cargo test --release --workspace *> tools\ref\r73_workspace_tests.txt`
- p2 prompt: `$p2=(Get-Content tools\ref\bench_p2_trim.txt -Raw)`
- Baseline/spec:
  `.\target\release\inferdna2.exe run 'S:\qwen4\Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_XXS.gguf' --prompt $p2 --raw --max-new 16 --temp 0 --token-ids`
  add `--spec prompt --spec-k 4` or `8`; `INF_SPEC_DEBUG=1` for per-step
  `base/drafts/lds_argmax/r/next/verify_ms`; `INF_SNAP_DEBUG=1` for snapshots.
- Microbench: `cargo test --release -p inferdna2-engine microbench_iq3_batch -- --ignored --nocapture` (+ `INF_MUSE_MICRO_M`, `INF_MUSE_THREADS=16`).
- Serve spec: `INF_SNAP_DEBUG=1 .\target\release\inferdna2.exe serve <model> --host 127.0.0.1 --port 8099 --max-tokens 16 --spec prompt --spec-k 8`.
  JSON body via `[IO.File]::ReadAllText`/`curl --data-binary` (avoid PS5 BOM).
- Flow: `.\target\release\inferdna2.exe flow <model>` (save `r73_muse_flow.txt`).
- Kill test servers: `Get-Process inferdna2 -ErrorAction SilentlyContinue | Stop-Process -Force` (only your own).

## Logs (tools/ref/)
- `r73_build.err`, `r73_build2.err`, `r73_test_engine.txt`,
  `r73_workspace_tests.txt`, `r73_muse_flow.txt`
- `r73_p2_{base,k4,k8}.txt`, `r73_ab_r{1,2}_{base,k4,k8}.txt`,
  `r73_edge_base24.txt`, `r73_edge_k{4,8}_n{1,2,3,4,5,7,11,24}.txt`,
  `r73_edge_stop_{base,k4,k8}.txt`, `r73_short_{base,spec}.txt`,
  `r73_ng_{base,spec}.txt`, `r73_auto_p2.txt`, `r73_spec_debug_k8.txt`
- `r73_serve_spec4.{out,err}` (working serve completion + chat earlier in
  `r73_serve_spec.{out,err}`), `r73_comp_body.json`
- `r72_vision*`, `r72_spec*`, `r72_test_iq3.txt`, `r72_build.err`,
  `r72_asm_build*.txt`
- `round72_handoff.md`, `round72_vision_probe.md`, `round72_spec_probe.md`,
  `round73_handoff.md`.
