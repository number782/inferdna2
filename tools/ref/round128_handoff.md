# Round 128 handoff — row-oriented QSA default on + quiet 4k/8k/16k/32k e2e

Follow-up to round 127 (`d71bfa4`). The GPU became quiet (Guild Wars 2/Steam
released VRAM), so this round completed the row-attention A/B and long-context
runs that were blocked in round 127. A first 8k rows-on sample was measured
while the system was busy (251.9 s) and was rerun quiet (213.3 s); all numbers
below are from the quiet window unless noted.

## Row-oriented QSA e2e A/B (rows off → on; radix on; default flags)

| prompt (ctx) | rows off | rows on | delta | decode off → on | output |
|---|---:|---:|---:|---|---|
| 2058 (4096) — r126 | 52,134.3 ms | 50,905.1 ms | −1,229.2 ms (−2.4 %) | 30.1 → 29.4 ms | `" The capital"` both |
| 4096 (8192) | 109,150.0 ms | **104,811.6 ms** | −4,338.4 ms (−4.0 %) | 31.4 → **30.2 ms** | `" is Paris"` both |
| 8000 (8192) | 224,055.5 / 223,951.6 / 224,306.0 ms (mean 224.1 s) | **213,265.6 ms** (37.5 tok/s) | −10.84 s (−4.8 %) | 33.2/34.0/33.0 → **32.2 ms** | `" The capital"` both |

- 8k rows-off repeats agree within 0.16 %; quiet rows-on is 213.3 s. The first
  rows-on sample (251,941.8 ms, 31.8 tok/s) was under external host load and is
  excluded from the A/B; rerunning quiet reproduced 213.3 s.
- 4096 rows-off 109.15 s / rows-on 104.81 s; r125's 110.4 s is consistent.
- r126's 8k 299.2 s / 32.9 ms was also under external load (quiet baseline now
  224.1 s / 33.0–34.0 ms).
- Validation for the 8000/16000/32000 runs: stderr `QSA GPU attention: ctx=...`
  with full GPU state (`ctx=8192, 100 MiB`; `ctx=16384, 200 MiB`;
  `ctx=32768, 400 MiB`), no fallback.

## Default change

- `crates/inferdna2-engine/src/qwen4_gpu.rs`: `qsa_rows_on()` now defaults to
  **true** (`unwrap_or(true)`); `INF_QWEN4_QSA_ROWS=0` disables (back to
  per-head split-K), `=1` still enables, `INF_QWEN4_QSA_ROWS_SPLITS=2..32`
  unchanged. Comment updated with the r128 A/B results.
- Scope unchanged: q8 only (`fmt==0`), `n_sel >= 256`; GQA/f16 paths untouched.
- Tests/build after the change: `cargo test --release --workspace` green —
  engine **61 passed + 19 ignored**, gguf 10, model 3, serve 37, tokenizer 7
  (**118 passed / 19 ignored**); `cargo build --release` green. Logs
  `tools/ref/r128_tests.txt`, `r128_build.txt`.

## Long-context e2e (rows default on + radix on)

| prompt | ctx | state | prefill | decode | output |
|---|---:|---|---:|---:|---|
| 16000 | 16384 | `200 MiB K/V+pool state` | **451,849.3 ms** (35.4 tok/s; 2.12× the 8k 213.3 s) | **34.5 ms/step** | `" The capital"` |
| 32000 | 32768 | `400 MiB K/V+pool state` | **1,026,489.2 ms** (1026.5 s; 31.9 tok/s) | **41.2 ms/step** | `" is Paris"` |

- Harness: `qwen4_ab.py tools\ref\scan_work\prefill{N}.txt {ctx} 2 on` (greedy,
  2 generated tokens; `on` = radix on; rows now default on; repeated 8-id
  fixtures; `prefill16000.txt`/`prefill32700.txt` built in r126).
- Wall times: 16k run `wall=464.2 s`; 32k `wall=1038.2 s`. The 32k greedy
  output is `" is Paris"` (8k/16k gave `" The capital"`); output differs because
  the repeated 8-id fixture at 32700 tokens changes the context, not a fallback
  (stderr shows `ctx=32768, 400 MiB K/V+pool state`, full GPU QSA).
- No rows-off comparison was run at 16k/32k (time); 8k/4k/2k A/B and the
  kernel bench cover the rows change. `qsa_select` radix remains default on
  (validated r125 at 4k; bench 3.32 ms/layer at 8192 pools).

## Files / artifacts

- `crates/inferdna2-engine/src/qwen4_gpu.rs` — rows default on + comment only.
- Docs: README, STATUS, OPERATIONS, PRIOR_ART, PLAN, qwen4, ROUNDS, tools/ref
  README, this handoff.
- Scratch (ignored): `tools/ref/scan_work/r128_4096_{off,on}.log`,
  `r128_8000_{off,off2,off3,on,on2}.log`, `r128_16000.log`, `r128_32000.log`,
  `ab_radix_on_prefill*.txt.{out,err}`; live `r128_probe.err`.
- No serving/prefetch/femto changes this round; no process kills (all runs used
  `qwen4_ab.py`, which kills only its own failed child and owns the lock).

## Next

1. **Batched Qwen4 prefill B=16** — now the top perf item (assessment target
   12–20 s for 2058 vs 52 s; dense GEMMs except BF16 + grouped IQ MoE).
2. Rows e2e at 16k/32k off comparison if desired; keep default on.
3. Serving: `json_schema`/tool-call grammar, incremental tool deltas,
   `tool_choice` enforcement, token-id history.
4. Prefetch: production-64-slot longer traces + held-out evaluation (r127
   reduced-cache traces: +0.09–0.18 ms/tok full contention, still TUNE).
5. Femto engine wiring; Muse GPU verify.
