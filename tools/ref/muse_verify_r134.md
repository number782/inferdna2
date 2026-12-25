# Round 134 — Muse GPU verify default-on + near-tie fallback (`muse-verify`, task-33)

**Verdict: DONE — `INF_MUSE_GPU_VERIFY` defaults ON, exact CPU-greedy parity on the
r134 sweep (19/19 cases, including the r131 failing short-DFlash case), the
near-tie fallback is measured/rollback-capable, env opt-out is allocation-free,
and the p2 DFlash/prompt-lookup speedup is retained. Default auto-gating keeps
the measured short-prompt cases on the CPU baseline (no regression); explicit
`INF_MUSE_GPU_VERIFY=1` forces the GPU path on every verify chunk and is still
exact via the rollback fallback.**

Tree: worktree `tools/ref/scan_work/r134_muse_wt` at HEAD `9936388`; patch
`tools/ref/scan_work/r134_muse/r134_muse_verify.patch` (37 KB, applies cleanly
to the main tree: `muse_cpu.rs` +588/−60, `muse_gpu.rs` +33/−4;
`muse_dflash.rs` untouched). No main-tree edits, no commit.

---

## 1. What landed

### 1.1 Default-on + opt-out (`muse_gpu.rs`, `muse_cpu.rs`)

- `INF_MUSE_GPU_VERIFY` is read by one shared helper `verify_env_value`
  (`muse_gpu.rs`): unset → **on**; explicit `0`, `off`, `false`, `no`, or empty
  (trimmed, case-insensitive) → **off**; any other value → on.
- `MuseGpu::open` batch staging (`batch_on`) uses the same helper, so the
  default allocates the ~36 MB staging + SoA batch kernel; `=0/off/false/no/empty`
  keeps the old allocation-free path (`INF_MUSE_GPU_PREFILL=1` still allocates
  independently). Measured VRAM split unchanged: `31/52 layers + GPU head` in
  every run.
- Default auto-gate: when `INF_MUSE_GPU_VERIFY` is **unset**, only verify chunks
  with `start >= 32` (context length before the chunk) use the GPU path.
  Explicit `INF_MUSE_GPU_VERIFY=1/on/...` forces all chunks (`min_ctx = 0`);
  `INF_MUSE_GPU_VERIFY_MIN_CTX` overrides either. Rationale in §3: the measured
  short-prompt cases (context 2–19) are near-tie prone and DFlash is already a
  net loss there, while p2 (context 55) is the measured GPU win.
- One config line at open when verify is active:
  `[muse] GPU verify: on (chunks start>=32, default auto gate; near-tie fallback margin 0.50)`.

### 1.2 Near-tie fallback with rollback replay (`muse_cpu.rs`)

`INF_MUSE_GPU_VERIFY_MARGIN` (default **0.5**, `0` disables) is the top-1 minus
top-2 margin (on the scaled/softcapped logits) below which a GPU verify chunk is
considered unsafe. After the GPU chunk's logits are computed, every row's
margin is checked (`top1_margin`/`worst_near_tie`); if the least-safe row is
below the threshold, the chunk is replayed on the CPU baseline path.

**A plain "replay the same chunk on the CPU" was measured NOT to be enough**, so
the fallback also rolls back the dirty prefix:

1. *r131 evidence:* verify1 (m=7) GPU rows differ from CPU verify1; replaying
   verify2 alone on that GPU-perturbed state gave `top1=26049` margin `0.0516`,
   while the true CPU baseline picks `11698` margin `0.0018` (r131 flip).
2. *CPU batch-width evidence:* replaying only the retained rows (`[13796,26]`,
   m=2) of verify1 on the CPU still gave `top1=26049` margin `0.0342`: the CPU
   batch GEMM path depends on `m` (m=2 vs m=7), so trimmed replay does not
   reproduce the baseline rows bit-for-bit.
3. *Fix:* `MuseCpu` keeps a rollback journal (`VerifyOp::{Chunk,Decode}`) of
   ops applied since `verify_dirty_from` (the first position whose host
   KV/taps may differ from the CPU-verify baseline). On a fallback, the journal
   is replayed on the CPU-baseline path — **full original token lists** for
   verify chunks (same `m` → same CPU kernels), `forward_one` for decodes,
   normal prefill mode for prefill chunks — with taps truncated per op, then the
   risky chunk itself is replayed on the CPU. `set_pos` trims rolled-back ops;
   rewinding to/before `verify_dirty_from` makes the state clean; `reset`/
   `restore_state` clear the journal. Journal bookkeeping is skipped for the
   internal replay (`allow_gpu_chunk=false`).
4. After rollback, the r131 verify2 replay reproduces the CPU baseline exactly:
   margins `[5.1009, 0.0018, 4.9404, 2.4908]` vs CPU
   `[5.1009, 0.0018, 4.9404, 2.4908]`, row max diff **0.0**, picks `11698`.

Diagnostics: fallback lines are printed to stderr
(`[muse-gpu-verify] near-tie fallback: ...` + `[muse-gpu-verify] rollback replay:
restored CPU-verify prefix up to start=... in ... ms`); `INF_MUSE_GPU_VERIFY_DEBUG=1`
prints one `[muse-verify-dbg] start= m= path=gpu|cpu top1=[...] margins=[...]`
line per verify chunk (GPU attempt and CPU replay), used by the sweep.

API/test hooks: `gpu_verify_enabled()`, `gpu_verify_min_ctx()`,
`gpu_verify_margin()`, `verify_fallback_count()`.

---

## 2. r131 failing case reproduced + fixed

Command (worktree build `r134_new_gate.exe`; model `S:\qwen4\Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_XXS.gguf`,
draft `S:\qwen4\dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`, `--ctx 2048 --raw
--token-ids --prompt "The capital of France is" --max-new 8 --spec draft --draft
<draft> --spec-k 14`), all under `gpu_lock.py`:

| mode | generated ids | fallback | gen ms |
|---|---|---|---|
| `INF_MUSE_GPU_VERIFY=0` (CPU verify baseline) | `[13796, 26, 589, 7963, 323, 11698, 373, 13796]` | – | 2500–2845 |
| raw GPU (`INF_MUSE_GPU_VERIFY=on INF_MUSE_GPU_VERIFY_MARGIN=0`) | `[13796, 26, 589, 7963, 323, 26049, 373, 30827]` | 0 | 2880–2956 |
| forced GPU + fallback (`INF_MUSE_GPU_VERIFY=1`, final build) | `[13796, 26, 589, 7963, 323, 11698, 373, 13796]` | 1 (verify2, row1 GPU margin 0.0765) | 4216 |
| default auto (env unset, final build) | `[13796, 26, 589, 7963, 323, 11698, 373, 13796]` | 0 (start=6/9 < 32 → CPU baseline) | 2337–2517 |

Logs: `r134_repro_{cpu_off,gpu_on}.log` (HEAD baseline build),
`r134_rb_paris_n8_def3.log` (rollback replay, exact), `r134_muse/sweep/short_df_paris_n8_*`,
`r134_muse/sweep/short_df_paris_n8_on_0.5.log`.

---

## 3. Near-tie sweep: flips, margins, threshold

Sweep `r134_sweep.py` (19 cases: 14 short-prompt DFlash k14, p2 DFlash k14
n16/n24/n32, p2 prompt-lookup k8/k4, short prompt-lookup k8; raw logs in
`r134_muse/sweep/`, JSON `r134_muse/sweep_{raw,def,final,forced,optout,ab}.json`).
`off` = `INF_MUSE_GPU_VERIFY=0`; `raw` = `on` + `MARGIN=0`; `def` = default
(final auto gate); `on:0.5` = explicit forced all-chunks with fallback.

### 3.1 CPU-vs-raw-GPU flipped rows (aligned chunks, `r134_analyze.py`)

| case | chunk | row | CPU top1 (margin) | GPU top1 (margin) |
|---|---|---|---|---|
| short_df_paris_n8 | start=9 m=4 | 1 | 11698 (0.0018) | 26049 (0.0765) |
| short_df_paris_n16 | start=6 m=15 | 12 | 290 (0.0985) | 1063 (0.0480) |
| short_df_paris_n24 | start=6 m=15 | 12 | 290 (0.0985) | 1063 (0.0480) |
| short_df_hello_n8 | start=2 m=7 | 2 | 1933 (0.0133) | 5042 (0.0413) (ids unchanged) |

Max GPU margin among observed flips: **0.0765**. Default threshold **0.5** =
6.5× that. Every p2 chunk's min margin was **≥ 2.4137** (p2 DFlash n16 6.79,
n24 6.79/7.20, n32 6.79/2.41, prompt-lookup k8 7.29/8.26, k4 7.29/6.83/8.26);
short-prompt min margins ranged 0.0043–5.38 (table in `r134_stats.py` output).
Threshold is empirical, not a proof: GPU-vs-CPU scaled-logit diffs reach ~1.6
(r131 verify1), so a theoretical flip bound is ~2×diff; the sweep is the
evidence base, `INF_MUSE_GPU_VERIFY_MARGIN` is the knob, `=0` gives raw GPU.

### 3.2 Fallback rates

- **All-chunks GPU mode** (no auto gate; `r134_new_rb.exe`, equivalent to
  explicit `=1`; `sweep_def.json`): **35 GPU verify attempts, 14 fallbacks
  (40%)** — all 14 on short-prompt cases; p2 cases 0 fallbacks (10/10 chunks
  safe). Per case: 1492 2/2, germany 1/2, hello 2/2, once 2/2, paris_n8 1/2,
  paris_n16 2/2, paris_n24 3/4, sky 1/2; code/fox/count/math/abc and all p2
  cases 0.
- **Default auto-gate mode** (final build, `sweep_final.json`): 10 GPU attempts
  (all p2), **0 fallbacks**; 25 short-prompt chunks stayed CPU (no GPU attempt).

---

## 4. Default auto-gate parity + same-window A/B (`sweep_final.json`)

19/19 cases: **ids identical to `INF_MUSE_GPU_VERIFY=0`**, fallback count 0 in
all cases. Same-window `off → def` (single run per case; quiet window; `gen` =
`generated N tokens in ... ms`, `ver` = sum of `verify_ms`):

| case | ids | gen ms off → def | verify ms off → def | fallback |
|---|---|---|---|---|
| p2_df_n16 | MATCH | 1828.9 → 1685.3 (**−7.9%**) | 1306.4 → 1146.8 (**−12.2%**) | 0 |
| p2_df_n24 | MATCH | 3296.1 → 3027.5 (**−8.1%**) | 2249.1 → 1981.3 (**−11.9%**) | 0 |
| p2_df_n32 | MATCH | 3968.6 → 3639.1 (**−8.3%**) | 2638.0 → 2311.7 (**−12.4%**) | 0 |
| p2_pl_k4_n16 | MATCH | 2900.0 → 2695.4 (**−7.1%**) | 2449.5 → 2264.8 (**−7.5%**) | 0 |
| p2_pl_n16 | MATCH | 2089.7 → 2020.5 (**−3.3%**) | 1843.4 → 1786.4 (**−3.1%**) | 0 |
| short_df_* (14 cases) | all MATCH | CPU path both sides, ±11% noise | CPU path both sides | 0 |

p2 DFlash n16 detail: `sweep_final.json` off CPU verify chunk m=15 start=55
**1306.4 ms**, def GPU chunk **1146.8 ms** → verify **−12.2%**, gen
**−7.9%** (1828.9 → 1685.3 ms, 8.7 → 9.5 tok/s), ids exact, r=14/14. Warm A/B
rep 1 (current `r134_muse/sweep/p2_df_n16_{off,def}.log`): CPU chunk
**1326.8 ms** vs GPU chunk **1141.5 ms** (qkv 80.5, attn 37.7, wo 43.4,
ffn 441.9, head 42.5), gen 1890.0 → 1663.8 ms. p2 DFlash n24/n32: verify
−11.9/−12.4%, gen −8.1/−8.3%, ids exact.

Warm A/B repeats (interleaved `off, def, off, def`, 2 reps each;
`sweep_ab.json`, `r134_extras_stats.py`): p2 DFlash n16 gen **1897 → 1679 ms
(−11.5%)**, verify **1321 → 1148 ms (−13.1%)**; p2 prompt-lookup k8 gen
**2071 → 1964 ms (−5.2%)**, verify **1845 → 1727 ms (−6.4%)**; short
`paris_n8` gen 2505 → 2340 ms (−6.6%) / verify 1812 → 1701 ms (−6.1%) — but
both verify chunks are CPU in both modes (`gpu_layers=0`), and draft/prefill/
decode also measured slightly faster in the `def` runs, so this is not a
verify-path saving; treat short-case timing as equal (ids identical).

**Why smaller than r131/r132's −20…−30%:** this window is quiet; CPU verify
measured 1306 ms (r131/r132 saw 1865–1916 ms under multi-agent CPU load) while
GPU verify is ~1.15 s in both. Same-window is the honest comparison: the GPU
verify win is ~12% on quiet CPU (and ~25–30% when the CPU is contended), gen
−8% (was −17…−21% loaded). The win is real and repeatable across n16/n24/n32
and k4; prompt-lookup k8 is only −3% on quiet CPU (GPU verify chunk m=8/7 is
small; −5% in the warm repeats).

Short-prompt cases under the default auto gate are **the same CPU verify path
as `INF_MUSE_GPU_VERIFY=0`** (same binary, gated per chunk; 0 fallbacks, ids
bit-identical in the ignored test; gen differences in the table are ±11% run
noise, e.g. count +11% with both sides CPU). So default-on does not regress
short-prompt DFlash; it also does not speed it up.

---

## 5. Forced mode (`INF_MUSE_GPU_VERIFY=1`) parity via rollback fallback

All-chunks GPU + fallback (`on:0.5`, final build; logs `r134_muse/sweep/*_on_0.5.log`):

| case | ids vs off | fallbacks | gen ms (off in §4) | verify ms |
|---|---|---|---|---|
| short_df_paris_n8 (r131) | MATCH (`…11698,373,13796`) | 1 (row1 margin 0.0765) | 2670 → 4216 (+57.9%) | 1970 → 3470 |
| short_df_paris_n16 | MATCH | 2 (margins 0.0111, 0.0150) | 3815 → 5725 (+50.1%) | 2640 → 4681 |
| short_df_paris_n24 | MATCH | 3 (0.0111, 0.0150, 0.0137) | 8194 → 10996 (+34.2%) | 5698 → 8610 |
| short_df_hello_n8 | MATCH | 2 (0.0043, 0.3045) | 3128 → 4594 (+46.9%) | 1950 → 3366 |
| p2_df_n16 | MATCH | 0 | 1829 → 1712 (−6.4%) | 1306 → 1141 |

Full all-chunks sweep (`sweep_def.json`, `r134_new_rb.exe`, same semantics as
forced mode): **19/19 ids MATCH**; 14 fallbacks on short-prompt cases. Cost:
each fallback pays the GPU attempt + the CPU replay, so near-tie short prompts
are slower than plain CPU verify: paris_n8 gen 2602 → 4301 (+65%), paris_n16
3710 → 5791 (+56%), paris_n24 8353 → 11426 (+37%), hello 3081 → 5047 (+64%),
once 2938 → 4573 (+56%), 1492 3603 → 5422 (+50%), germany 3195 → 3838 (+20%),
sky 2984 → 3752 (+26%). Non-near-tie short prompts were faster on GPU in that
window (code −19%, math −25%, count −10%, fox −2%, abc +1%). p2 in that
window: gen −19…−21%, verify −24…−29%, 0 fallbacks.

This is why the default auto gate keeps short-context chunks on the CPU
baseline: in all-chunks mode the fallback is exact but can cost up to ~2× on
near-tie short prompts, while it is not needed for the p2 win. Explicit
`INF_MUSE_GPU_VERIFY=1` remains the way to force GPU verify everywhere (exact
via rollback, slower on near-tie short prompts); `=1` + `INF_MUSE_GPU_VERIFY_MARGIN=0`
reproduces raw GPU (r131 flip).

---

## 6. Env opt-out

- Unit test `verify_near_tie_and_env_defaults`: `None`/`1/on/ON/true/yes/anything`
  → on; `0/off/OFF/false/False/no/NO/""/"  "` → off.
- Ignored GPU test part 2: `INF_MUSE_GPU_VERIFY=0` → `gpu_verify_enabled()==false`,
  `gpu.has_batch()==false` (batch staging allocation-free), CPU verify logits
  bit-identical to baseline (`max_abs_diff=0.0` both verify chunks),
  `verify_fallback_count()==0`; `INF_MUSE_GPU_VERIFY_MARGIN=0.25` parsed.
- CLI `val:off/false/no/empty/OFF` runs on `short_df_paris_n8` (`sweep_optout.json`,
  logs `r134_muse/sweep/short_df_paris_n8_val_*.log`): all five spellings equal
  the CPU baseline ids `[13796,26,589,7963,323,11698,373,13796]`, gen
  2359–2432 ms, verify 1704–1762 ms, fallbacks 0, and none prints the
  `[muse] GPU verify: on` line (batch staging off). `p2_df_n16` with
  `INF_MUSE_GPU_VERIFY=off`: ids MATCH, gen 1848 ms, verify 1305 ms (same CPU
  baseline, no GPU verify).

---

## 7. Tests

- `cargo test --release --workspace` in the worktree: **see §7.1**.
- Ignored `muse_gpu_verify_matches_cpu` (GPU + real model, under `gpu_lock.py`):
  **passed** on the final build (`r134_muse_verify_test_final.log`, 35.92 s,
  1 passed; `r134_muse_verify_test3.log` was the same test on the prior build,
  38.15 s). It covers:
  1. forced mode (`INF_MUSE_GPU_VERIFY=1`, min_ctx 0): verify1 runs GPU
     (`max_abs_diff=1.6177`, argmax 7/7 match), verify2 hits the r131 near tie
     and the rollback fallback makes it **bit-identical** to CPU verify
     (`row_maxdiff=0.000000` all 4 rows, picks 11698, margins 5.1009/0.0018/
     4.9404/2.4908), `verify_fallback_count()==1`;
  2. opt-out (`=0`): no batch staging, logits identical to baseline;
  3. default (env unset): verify on, `min_ctx==32`, batch staging allocated,
     short chunks stay CPU, fallback count 0, logits identical to baseline.
- New non-ignored unit test `verify_near_tie_and_env_defaults`: margin/tie/
  worst-row detection (incl. 202k-vocab sparse row) + env parsing.

### 7.1 Workspace tests

`cargo test --release --workspace` in `r134_muse_wt` with
`CARGO_TARGET_DIR=...\r134_muse_target`, under `gpu_lock.py`:
**rc=0, 0 failed** (`r134_muse_workspace_tests.log`):

| crate | result |
|---|---|
| inferdna2-engine | **63 passed, 25 ignored** (was 62+25 in r132; +1 new unit test) |
| inferdna2-gguf | 10 passed |
| inferdna2-model | 3 passed |
| inferdna2-serve | 98 passed |
| inferdna2-tokenizer | 11 passed |
| inferdna2-cli / kernels / vulkan | 0 tests |

Note: the first workspace-test attempt failed to *compile* `inferdna2-tokenizer`
tests because two untracked test fixtures (`tools/ref/qwen3_chat_template.jinja`,
`tools/ref/qwen4_chat_template.txt`, `include_str!` from the tokenizer tests)
are not in the clean worktree; they were copied from the main tree into
`r134_muse_wt/tools/ref/` (untracked, not part of the patch) and the rerun was
green. The main tree already has them, so this only affects the isolated
worktree.

---

## 8. Limits / notes

- **Threshold is empirical.** 0.5 is 6.5× the worst measured flip margin
  (0.0765) and all p2 chunks are ≥2.41, but GPU-vs-CPU logit diffs reach ~1.6
  on some rows, so no finite threshold is a proof; the sweep (19 cases, 35 GPU
  chunks, 4 flips) is the evidence. `INF_MUSE_GPU_VERIFY_MARGIN` tunes it; `0`
  disables the fallback (raw GPU).
- **Rollback cost.** A fallback pays the wasted GPU chunk plus the CPU replay
  of the current chunk and of every journaled op since the state became dirty.
  That is why all-chunks mode can be ~2× slower than CPU verify on near-tie
  short prompts; the default auto gate avoids it for short-context prompts.
- **Auto gate is a heuristic.** `start >= 32` separates the measured short
  prompts (context 2–19, all CPU) from p2 (context 55, GPU). Context 20–54 was
  not measured; `INF_MUSE_GPU_VERIFY_MIN_CTX` overrides it, `=1` forces all
  chunks. Auto gate affects only the default (unset env); `=1` forces all.
- **Snapshots / multi-turn.** Within a generation the journal + rollback make
  decisions exact. End-of-generation snapshots taken while the state is dirty
  (e.g. after a non-fallback p2 verify chunk) contain GPU-derived KV rows; a
  later request that reuses that snapshot starts from those rows. `restore_state`
  clears the journal (a restored snapshot is treated as baseline). CPU-baseline
  snapshots differ by GPU-vs-CPU rounding (~0.05–0.1 logit scale on the
  r131 prefix); near-ties on reused dirty prefixes are not covered by the
  within-generation rollback. Single-request CLI/sweep parity (this report) and
  multi-turn reuse are therefore different guarantees; the p2 margins are large
  (≥2.4), so the practical risk is low, but it is not proven.
- **Draft taps.** Non-fallback GPU verify chunks also produce GPU taps for the
  DFlash draft encoder; in the r131 case the draft lists were identical between
  CPU and GPU runs, and the sweep ids matched, but a tap near-tie could in
  principle change a draft list (the fallback only replays the verify chunk;
  draft proposals are generated by the session). Not observed in the sweep.
- **Short-prompt n16/n24** are not sped up by the default auto gate (they run
  the CPU baseline); forced `=1` is exact but slower when near ties trigger.
- `INF_MUSE_GPU_VERIFY_DEBUG=1` is diagnostic only; default runs print just the
  fallback/config lines.

---

## 9. Artifacts / commands

Worktree + build (never touched main tree; `INF_GLSLANG` needed because the
worktree has no `tools/glslang`):

```
git -C S:\work\inf worktree add tools/ref/scan_work/r134_muse_wt 9936388
# in worktree:
$env:CARGO_TARGET_DIR='S:\work\inf\tools\ref\scan_work\r134_muse_target'
$env:INF_GLSLANG='S:\work\inf\tools\glslang\bin\glslang.exe'
cargo build --release --bin inferdna2
cargo test --release --workspace
cargo test --release -p inferdna2-engine muse_gpu_verify_matches_cpu -- --ignored --nocapture
```

GPU runs/tests were all wrapped in
`python tools\ref\scan_work\gpu_lock.py 900 -- <cmd>` (one inferdna2 at a time;
only worktree binaries: `r134_base.exe`, `r134_new.exe`, `r134_new_rb.exe`,
`r134_new_gate.exe`).

| file | what |
|---|---|
| `r134_muse/r134_muse_verify.patch` | deliverable unified patch vs `9936388` (`muse_cpu.rs`, `muse_gpu.rs`) |
| `r134_muse/sweep/*.log` | per-case per-mode raw logs |
| `r134_muse/sweep_raw.json` | `off` + `raw` (`MARGIN=0`) margins/flips, 19 cases |
| `r134_muse/sweep_def.json` | all-chunks GPU + fallback (`r134_new_rb.exe`), 19 cases |
| `r134_muse/sweep_final.json` | final auto-gate default vs off, 19 cases (same window) |
| `r134_muse/sweep_{forced,optout,ab}.json` | forced `=1`, opt-out spellings, warm A/B repeats |
| `r134_sweep.py`, `r134_extras.py`, `r134_analyze.py`, `r134_stats.py`, `r134_compare.py` | sweep/analysis drivers |
| `r134_muse_verify_test3.log` | ignored parity/fallback/opt-out/default test (passed) |
| `r134_muse_verify_test_final.log` | same ignored test on the final build (passed, 35.92 s) |
| `r134_muse_workspace_tests.log` | `cargo test --release --workspace` |
| `r134_muse_build_final.log`, `r134_muse_testbuild_final.log` | final build logs |
| `r134_base.exe`, `r134_new.exe`, `r134_new_rb.exe`, `r134_new_gate.exe` | frozen binaries (HEAD baseline, simple-fallback, all-chunks rollback, final auto-gate) |
| `r134_repro_{cpu_off,gpu_on}.log`, `r134_rb_paris_n8_def3.log` | r131 reproduction / rollback proof |
