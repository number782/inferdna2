# Round 122 handoff — split-K QSA attention (q8 default)

Follow-up to round 121 (`b80e10e`, addendum `f41af4e`): GPU performance work on
the Qwen4 QSA attention kernel. No API/serve behavior change.

## What

Qwen4 QSA attention (10 layers, 16 query heads / 2 KV heads, head_dim 256,
q8_0 K/V history) ran one 256-thread workgroup per query head; each WG scanned
all selected cells with a serial V-accumulation loop per thread, so at 2040
cells a layer cost ~2.4 ms and only 16 of 28 CUs were used. Round 122 splits
the selected cells across `N` workgroups per head (default **N=4**, 64 WGs) and
merges partials:

- `shaders/qsa_attend_split.comp` — one WG per (query head, split): contiguous
  chunk of selected cells (`n_splits` in push constants); computes q8 K dot
  scores, local softmax max/sum, and partial V accumulators; writes one
  `(bmax, sum, V[256])` record (258 floats) to `part[(h*n_splits+sp)*258]`.
  Shared `s_sel`/`s_scores` sized 1030 (supports `n_splits >= 2` for
  `n_sel <= 2051`).
- `shaders/qsa_attend_merge.comp` — one WG per query head: global max over
  splits, weights `exp(bmax_sp - gmax)`, combines sum + V accumulators, divides
  by total weight, applies the sigmoid gate `tmp[4608 + h*256 + d]`, writes
  `attn`.
- `inferdna2-kernels`: `qsa_attend_split` (5 bindings, push 20) and
  `qsa_attend_merge` (3 bindings, push 16).
- `Qwen4Gpu`: `QsaGpu` gains a 16×8×258-float device scratch buffer + split/
  merge descriptor sets, built in `prepare_qsa` after `qsa_tmp`/`qsa_attn`.
  Scratch alloc failure falls back to host QSA, like the history buffers.
- `record_qsa_attn`: split path used when **q8** (`q.fmt == 0`), not
  `qsa_use_gqa(n_cells)`, `qsa_split_on()`, and `n_sel >= 64`. Otherwise old
  `qsa_attend` / f16 / GQA path unchanged.
- Env: `INF_QWEN4_QSA_SPLIT=0` disables split; `INF_QWEN4_QSA_SPLITS=2..8`
  selects split count (default 4). Values cached in `OnceLock` (no per-layer
  env lookup).
- `qsa_gpu_bench` (ignored test) now also validates split vs 16-WG at dense
  pos 50/200/1000/2040 (maxdiff assert `< 2e-3`) and times split=2/4/8.

## Bench (`qsa_gpu_bench`; per layer inclusive of prep + select + attend +
submit/wait/readback; RX 6600M, same run)

| pos / n_sel | 16-WG | split=2 | split=4 | split=8 | maxdiff split4 vs 16-WG |
|---|---|---|---|---|---|
| 50 / 51 | 214.9 µs | 189.0 | 209.1 | 217.0 | 3.7e-9 |
| 200 / 201 | 352.4 µs | 273.6 | 261.8 | 258.8 | 6.7e-8 |
| 1000 / 1001 | 1226.8 µs | 762.6 | **505.4** | 537.2 | 1.6e-7 |
| 2040 / 2041 | 2402.8 µs | 1373.4 | **889.5** | 880.9 | 2.7e-7 |

Split=4 chosen: best at 1000, tied with 8 at 2040; split=2 slightly better at
50 cells but production threshold is 64 (so 50 stays old). Existing dense/sparse
CPU validations remain green (dense worst 9.68e-4; sparse 6.41e-7).

## Production A/B (same window, loaded desktop, greedy)

- **2058-token prompt, ctx 4096** (`prefill2058.txt`, max-new 2):
  - `INF_QWEN4_QSA_SPLIT=0`: prefill **56.94 s** (36.1 tok/s), decode **36.7 ms/step**
  - default (split on): prefill **52.56 s** (39.2 tok/s), decode **32.7 ms/step**
  - Δ prefill **−4.38 s (−7.7 %)**, Δ decode **−10.9 %**; output `" The capital"`
    identical both.
- **512-token prompt, ctx 1024** (`prefill512.txt`, max-new 8):
  - off: 13.46 s, 8 gen 200.6 ms; on: **13.16 s**, 8 gen 190.6 ms;
    output `" Paris. The capital of France is Paris"` identical both.
  - Threshold 64: only cells ≥64 use split on this prompt; compare threshold
    256 measured 13.56→13.20 s in an earlier window — same ~2–3 % gain.
- f16 (`INF_QWEN4_QSA_KV=f16`) and GQA (`INF_QWEN4_QSA_GQA=1/auto`) paths do
  not use split; their numbers are unchanged from round 117.
- Short prompt / short decode (`n_sel < 64`) unchanged path; serve snapshot
  reuse behavior untouched (QSA state format unchanged).

## Tests

`cargo test --release --workspace`: engine 60 passed + 13 ignored, gguf 10,
model 3, serve 11, tokenizer 4 (all green). `qsa_gpu_bench` re-run explicitly
with `--ignored --nocapture` (output above; `r122_qsa_bench.txt`). Build release
green.

## Files changed

- `shaders/qsa_attend_split.comp` (new), `shaders/qsa_attend_merge.comp` (new)
- `crates/inferdna2-kernels/src/lib.rs` (kernel handles + creation)
- `crates/inferdna2-engine/src/qwen4_gpu.rs` (constants/env, QsaGpu scratch +
  sets, `record_qsa_attn` split dispatch, `qsa_gpu_bench` validation/timing)
- docs: `docs/MODELS/qwen4.md`, `docs/STATUS.md`, `docs/OPERATIONS.md`,
  `docs/IMPLEMENTATION_PLAN.md` (P2/P7), `docs/PRIOR_ART.md` §6, `README.md`,
  `docs/HISTORY/ROUNDS.md`, `tools/ref/README.md`, this handoff
- scripts: `tools/ref/r122_docs*.py`, scratch bench log/scripts (ignored)

## Next

- Further attention: row-oriented 8-heads/KV geometry (16 cells × 16 residues,
  ~8 KiB LDS) for more K/V reuse; f16 split if f16 becomes default.
- Bigger Qwen4 prefill: batch B=8..32 on existing 16-token GEMMs (only BF16
  GEMM missing) + grouped token-expert loads (est. ~12–20 s prefill); then MTP
  vs DFlash2 (MTP first unless ≥0.3 GiB VRAM free at ctx 4096).
- `qsa_select` tiling/radix for ≥4k contexts (not exercised by 2058 prompt).
- Serving: tools/function-calling pass-through, JSON mode, token-id history.
- P7: Magnitude-style prefetch offline replay; femto phase-2 Vulkan PTQ1_0 +
  32-wide FWHT.
