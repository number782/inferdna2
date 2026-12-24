# Round 124 handoff — tiled scorer + radix top-k `qsa_select`

Follow-up to round 123 (`83ae3b4`): Qwen4 long-context selection kernel.
No change to the 2058-token main path except the last ~7 sparse tokens
(`n_pool >= 512`); end-to-end 4k+ A/B was blocked by GPU allocation failure
(see Validation caveat).

## What

Old `qsa_select` scored all `n_pool` pools inside one workgroup and then ranked
them with an O(n_pool²) loop in shared memory (34 KB LDS). Round 124 splits it:

- `shaders/qsa_select_score.comp` — grid `ceil(n_pool / 256)` × 256 threads;
  one thread per pool, reuses the 128-float pooled row for all 4 indexer heads:
  `score = (1/sqrt(128)) * sum_h max(q_h . pooled, 0)`; writes an
  order-preserving u32 key (`bits | 0x80000000` for non-negative, `~bits` for
  negative f32). Push: `n_pool, pooled_off, idx_scale_bits, pad`.
- `shaders/qsa_select_topk.comp` — one WG 256: 4-pass 8-bit MSD radix select
  over the keys, choosing the 512th key (`prefix`) and the number of threshold
  ties needed (`remaining`); then fills the top 512 pools in ascending index
  order (`k > prefix`, then `k == prefix` until `remaining` ties taken; ties by
  lower index) and emits cells + tail/sentinels. Push: `n_cells, n_pool, n_sel,
  pad`. Shared: 256-bin histogram + 512 selected pools only (~3 KB).
- Kernels `qsa_select_score` (3 bindings, push 16) and `qsa_select_topk`
  (2 bindings, push 16) in `inferdna2-kernels`; old `qsa_select` stays for
  dense fill and as fallback.
- `Qwen4Gpu`: `QsaGpu` gains a `8192`-u32 device `_keys` buffer + `score_set`/
  `topk_set`; `prepare_qsa` builds them (alloc failure falls back to host QSA
  like other Qwen4 state). `record_qsa_attn`: when sparse (`!dense`),
  `qsa_radix_on()` (`INF_QWEN4_QSA_RADIX=0` disables) and
  `n_pool >= QSA_RADIX_MIN_POOL (512)`, dispatch score → barrier → topk; else
  old `qsa_select` (dense and small sparse).
- Selected pool order changed from rank order to ascending pool index. The
  selected **set** is identical (ties by lower index); attention is
  order-insensitive, so only f32 reduction-order differences are expected.
- New ignored `qsa_select_bench` (in `qwen4_gpu.rs`): CPU ranking reference
  computes the same f32 score/key order; validates old and new selection sets
  at `n_pool` 513/525/1024/2048/4096/8192 (with `n_cells = n_pool*4+1`, tail
  cell + 2 sentinels) and an all-equal-scores tie case at 2048 pools (must pick
  pools 0..511). Timing includes dispatch + submit/wait + host readback.

## Bench (`qsa_select_bench`, RX 6600M; pool/keys buffers are host-visible in
the bench, so absolute times are conservative — production pool is
device-local)

| n_pool (ctx cells) | old O(n²) µs | new tiled+radix µs | speedup |
|---|---|---|---|
| 513 (2053) | 350.7 | 232.6 | 1.51× |
| 525 (2101) | 418.8 | 232.4 | 1.80× |
| 1024 (4097) | 643.1 | 333.4 | 1.93× |
| 2048 (8193) | 1582.6 | 623.1 | 2.54× |
| 4096 (16385) | 4894.1 | 787.0 | 6.22× |
| 8192 (32769) | 15281.7 | 3323.1 | 4.60× |

Tie case: both kernels select pools 0..511 (CPU-validated). No assertion
failures; old and new sets equal to CPU at all sizes.

## Validation caveat (important)

During this round the dev box could not allocate Qwen4 GPU memory: both
`serve` and `run` fell back with `vkAllocateMemory failed (size=11408 ... type=1)`
(host CPU reference, 0.7 tok/s). The earlier 2058-token A/B run started in this
window and fell back to CPU (34 GB WS, killed after >7 min); the 4096-token
`run` and Qwen4 JSON retest (from round 123) were also blocked. Therefore:

- **No end-to-end 4k/32k prompt A/B was run** for round 124.
- The 2058-token main path is unchanged except the last ~7 tokens
  (`n_cells > 2051` → sparse select) which now take the new path; that path
  could not be re-validated end-to-end in this round either.
- `qsa_select_bench` runs small allocations and did run (numbers above).
- `qsa_gpu_bench` still validates the split attention path (uses old select
  directly; unchanged).
- Re-run when VRAM is free:
  - `cargo test --release -p inferdna2-engine qsa_select_bench -- --ignored --nocapture`
  - `run` a 4096/4100-token prompt (`--ctx 8192 --max-new 2`) with
    `INF_QWEN4_QSA_RADIX=0` vs default; compare ids and wall/prefill times.
  - 2058 prompt 2-gen should still produce `" The capital"`.

## Tests

`cargo test --release --workspace`: engine **60 passed + 14 ignored** (new
`qsa_select_bench` ignored), gguf 10, model 3, serve 15, tokenizer 4 — green.
Release binary rebuilt. `qsa_select_bench` run separately (`--ignored
--nocapture`); `qsa_gpu_bench` unchanged (still available to re-run).

## Files changed

- `shaders/qsa_select_score.comp` (new), `shaders/qsa_select_topk.comp` (new);
  superseded `qsa_select_radix.comp` prototype removed
- `crates/inferdna2-kernels/src/lib.rs` (kernel handles/init)
- `crates/inferdna2-engine/src/qwen4_gpu.rs` (`QSA_RADIX_MIN_POOL`,
  `qsa_radix_on`, QsaGpu keys/sets, `record_qsa_attn` dispatch,
  `qsa_select_bench`)
- docs: `docs/MODELS/qwen4.md`, `docs/STATUS.md`, `docs/OPERATIONS.md`,
  `docs/IMPLEMENTATION_PLAN.md`, `docs/PRIOR_ART.md`, `README.md`,
  `docs/HISTORY/ROUNDS.md`, `tools/ref/README.md`, this handoff
- scripts: `tools/ref/r124_docs*.py`, bench log (ignored)

## Next

- **First:** retry Qwen4 GPU when memory is available — validate 2058 outputs
  with radix on/off and run a 4k/8k prompt A/B (`INF_QWEN4_QSA_RADIX=0` vs on);
  fix bookkeeping in docs with measured prefill/decode numbers.
- Long context still has row-oriented 8-heads/KV QSA attention + split-K
  scoring/selection cost at 16k–32k; tiled scoring could go further (one WG per
  64-pool tile, multi-head pooling load) if 32k select remains hot.
- Qwen4 prefill batching B=8..32 (main remaining prefill win), MTP vs DFlash2.
- Serving: tools/function-call pass-through, `json_schema`; FSM property/fuzz
  test against serde_json prefixes; Qwen4 JSON live retest.
- P7: Magnitude-style prefetch offline replay; femto phase-2 Vulkan PTQ1_0 +
  FWHT.

## Addendum (round 125) — end-to-end validation done

GPU allocations recovered; transient `vkAllocateMemory`/CPU/host-QSA attempts
were discarded and final runs used full GPU QSA:

- 2058-token prompt ctx 4096: radix off 52,766.3 ms → on **52,558.1 ms**
  (−0.4 %), decode 32.7→32.3 ms, both `" The capital"`.
- 4096-token prompt ctx 8192: radix off 113,675.3 ms → on **110,364.3 ms**
  (−3.31 s, −2.9 %), decode 34.8→31.3 ms (−10.1 %), both `" is Paris"`.

No code change in round 125; see `round125_handoff.md`.
