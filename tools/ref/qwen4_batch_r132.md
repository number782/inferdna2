# Round 132 — Qwen4 batch default-on (>= 24 tokens) + device-local batch scratch

**Outcome:** `INF_QWEN4_BATCH` is now **default ON for eligible prompt chunks of
>= 24 tokens** (was default off); `INF_QWEN4_BATCH=0` forces off, `=1` (or any
other non-empty value) forces on regardless of length. The r130 GDN-only batch
path is intact. `batch_x`/`batch_o` scratch moved from host-visible to
**device-local** so row staging copies and the batched qkv_gate/ssm_out GEMMs no
longer touch PCIe; the public `batch_gemm`/`batch_project` API stages through new
host-visible buffers. 2058 same-window A/B: off 56,021 ms → default 46,285 ms
(−17.4 %, identical `" The capital"`), but the off run followed a cold 70.9 s
load and r130's quiet-window numbers were off 50.6–51.0 s / batch 46.6–47.4 s,
so the ratio **overstates** a quiet-window gain; batch absolute 46.28 s is
≈ r130's batch, i.e. **device-local is neutral-to-small-win in this window, not
a proven extra −10 %**. Short default-policy check: 8/16 default→token (off),
24/32 default→batch (on), texts identical to explicit-off. Short sweep (clean
window, r130 path, explicit off/on):
5 +5.2 %, 8 +2.0 %, 12 +1.0 %, 16 −4.2 %, 24 −2.4 %, 32 −0.9 % (noisy; r130
earlier 32 −5.8 %) → **threshold 24** (conservative; 16 also won but by less and
the r131 prototype saw 16 borderline). 4096, live snapshot reuse and cache-slot
stretch were **not run** (lock contention: a 466 s wait for the 2058 pair; lead
approved skipping 4096; no cache tuning). Tests: see below.

## 1. Default policy + threshold (`qwen4_cpu.rs`)

`batch_prefill_eligible(ids)` (round-132 rewrite; comment updated):

```rust
const BATCH_DEFAULT_MIN_TOKENS: usize = 24;
let (on, mode) = match std::env::var("INF_QWEN4_BATCH") {
    Ok(v) => {
        let t = v.trim().to_ascii_lowercase();
        if t.is_empty() { (ids.len() >= 24, "default") }
        else if matches!(t.as_str(), "0" | "off" | "false" | "no") { (false, "off") }
        else { (true, "forced") }            // =1, any other non-empty value
    }
    Err(_) => (ids.len() >= 24, "default"),
};
```

- Unset/empty: default ON only when the **prompt chunk** passed to `prefill`
  has >= 24 tokens (still requires GPU MoE+QSA+PLE, single PLE layer, `!trace`,
  fits ctx, `batch_ready`; otherwise token path silently, debug via
  `INF_QWEN4_BATCH_DEBUG=1`).
- `INF_QWEN4_BATCH=0` (also `off`/`false`/`no`): force off.
- `INF_QWEN4_BATCH=1` (or any other non-empty string): force on regardless of
  length — kept for A/B; still requires the batch-eligible GPU path.
- Debug lines: `[qwen4-batch] policy: mode={default|off|forced} on={bool}
  ids={n} default_min=24 trace={bool}`, existing `ineligible` / `eligible
  check` lines, and the one-time `enabled (B=16; default >= 24 tokens,
  INF_QWEN4_BATCH=0 disables)` log.
- Note: `prefill_with_snapshots`/`prefill` call eligibility **before** any
  work; a 1-token call in a run (observed `ids=1` with `on=false`/`ineligible` in
  debug output) does not start batch mode; the full prompt call does.
- The r130 GDN-only path itself is unchanged: `gdn_layer_batch_gpu` batching
  `attn_qkv_gate` + `ssm_out`, per-row mHC/beta/conv/delta/router/MoE/combine,
  QSA/PLE per row, `snap_after` chunk clamping, `head_last`/`finish_head`
  handling, 16-row chunks, remainder `<16`.
- Default-on effect: paths that call `prefill`/`prefill_with_snapshots` with
  >= 24 prompt tokens (CLI `run`, serve/chat, snapshots) now use batch without
  env; short prompts stay on the token path; `=0` is the escape hatch.

## 2. Device-local batch scratch (`qwen4_gpu.rs`)

- `batch_x`/`batch_o` (`16 × 8192` / `16 × 12288` f32) were allocated
  **host-visible** in r129/r130 even though the e2e batch path only touches them
  from the GPU (vkCmdCopyBuffer row staging + batched GEMM). Round-132 change:
  - `batch_x`/`batch_o` now `alloc_f32(..., false)` (device-local);
  - new `batch_x_host`/`batch_o_host` host-visible staging buffers (same size,
    +1.31 MiB) used **only** by the public `batch_gemm`/`batch_project` API:
    upload x → copy host→`batch_x` → GEMM → copy `batch_o`→host → download, with
    `batch_post_transfer`/`batch_pre_transfer` barriers around the copies;
  - e2e path (`gdn_layer_batch_gpu`/`qsa_layer_batch_gpu` → `record_batch_proj`
    → `batch_copy_slice` device→device, `batch_pre_transfer`/`post_transfer`
    already present) now does all staging and GEMMs in device-local memory.
- Semantics/API unchanged; `batch_gemm`/`batch_project` tests/benches still go
  through the host staging path (unchanged results, extra two copies).
- **Measured effect:** batch 2058 default **46,284.9 ms** / forced **46,284.4
  ms** in this window vs r130 quiet-window batch 46,631.7–47,351.0 ms (repeat
  −7.2 % window: 47.35 s). The current off run was 56,021.2 ms (36.7 tok/s) vs
  r130 off 50,600–51,023 ms — the window's token path was ~10 % slower (cold
  70.9 s load, page-cache/arena pressure), so the −17.4 % off→on delta is not a
  clean quiet-window number. Can't isolate the device-local gain without an
  old-vs-new batch pair in the same window (not run; time/lock). Kept: it is
  the correct direction, removes PCIe traffic from the batch path, adds no
  e2e cost, and implements r131's "device-local staging" recommendation.

## 3. A/B results

### 3a. Short prompts — r130 baseline (clean window 14:15–14:19, `a7ab820` path, explicit off/on)

Same binary, `--ids-file` prefixes of the repeated `"The capital of France is
Paris"` token sequence (`11751,13,561,6511,314,9338,369,11751`), ctx 4128,
max-new 2, greedy (`--temp 0`); load ~10–12 s; lock held for whole sweep.
Prompt-processed times (ms); text identical for every off/on pair:

| ids | off (token) | on (batch) | delta | text |
|---|---|---|---|---|
| 5 | 269.6 | 283.5 | **+5.2 %** (slower) | ` France,` |
| 8 | 393.2 | 401.0 | **+2.0 %** (slower) | `. The` |
| 12 | 520.8 | 526.2 | **+1.0 %** (slower) | ` of France` |
| 16 | 664.7 | 637.0 | **−4.2 %** | `.` |
| 24 | 946.7 | 923.9 | **−2.4 %** | ` Paris.` |
| 32 | 1144.3 | 1133.6 | **−0.9 %** (this run loaded/outlier; r130 earlier 1127.7→1062.7 = −5.8 %) | ` Paris.` |

→ `threshold 24`: 16/24/32 win or tie, 5/8/12 lose. 24 gives more margin than
16. (In a later loaded window, forced 8-ids batch measured 863 ms vs 480 ms off
but decode 118 vs 70 ms → not usable as a clean short sample; excluded.)
Second short sweep with the new binary (default policy) was started but
aborted: one case took 163 s wall from cold load under 8 build processes.

### 3b. 2058 tokens, ctx 8192 — same window (14:57–15:01, lock held throughout, builds=0)

`prefill2058.txt`, max-new 2, greedy; off = `INF_QWEN4_BATCH=0`; default =
unset; forced = `INF_QWEN4_BATCH=1`; all text `' The capital'` (identical);
`INF_QWEN4_BATCH_DEBUG=1` on default/forced.

| case | prompt processed | tok/s | wall | load | text |
|---|---|---|---|---|---|
| off (`=0`, token path, no `[qwen4-batch]` lines) | **56,021.2 ms** | 36.7 | 136.17 s | 70.9 s (cold) | ` The capital` |
| **default** (`mode=default on=true ids=2058`, batch enabled) | **46,284.9 ms** | 44.5 | 64.05 s | 11.9 s | ` The capital` |
| forced (`=1`, `mode=forced on=true ids=2058`) | **46,284.4 ms** | 44.5 | 62.04 s | 11.0 s | ` The capital` |

- default vs forced: **46,284.9 vs 46,284.4 ms** (0.5 ms) — same path.
- default vs off: **−17.4 %** (9,736 ms) in this window; caveat above (off ran
  right after the cold 70.9 s load; r130 quiet window was off 50.6–51.0 s vs
  batch 46.6–47.4 s = −7.2–7.8 %). Use **−7–8 % as the expected quiet-window
  gain; −17 % is the loaded-window observation**.
- Forced-on log also shows an `ids=1` policy call (`on=true`, ineligible
  `qsa_on=false`) before the 2058 call; token-specific probe, harmless.
- Wall time includes model load; off's wall (136 s) is inflated by the cold
  load; load excluded, prefill only: 56.02 vs 46.28 s.

### 3c. Short default-policy check (`r132_cases_shortdef.json`, default env, debug)

One lock group 15:06:52–15:09:51 (`--ids-file` prefixes, ctx 4128, max-new 2,
greedy; all 4 texts equal the explicit-off sweep texts):

| ids | default-env policy line | path | prompt processed | text | off sweep (clean window) |
|---|---|---|---|---|---|
| 8 | `mode=default on=false ids=1`, `ids=8`; `ineligible` | token (no batch line) | 716.6 ms (load 94.4 s cold; decode 71.5 ms → loaded window) | `. The` | 393.2 ms |
| 16 | `mode=default on=false ids=16`; `ineligible` | token | 655.9 ms (load 11.3 s warm) | `.` | 664.7 ms |
| 24 | `mode=default on=true ids=24`; `eligible check: qsa_on=true batch_ready=true`; batch enabled | batch | 895.4 ms (load 11.3 s warm) | ` Paris.` | 946.7 ms |
| 32 | `mode=default on=true ids=32`; batch enabled | batch | 1068.8 ms (load 11.3 s warm) | ` Paris.` | 1144.3 ms |

- Boundary works: **8/16 default → off (token path), 24/32 default → on
  (batch path)**; default texts identical to the explicit-off sweep texts.
- Default-on short times (895.4 / 1068.8 ms) vs clean-window off (946.7 /
  1144.3 ms): −5.4 % / −6.6 %, but the windows differ (and d16 default token
  655.9 vs off 664.7 = noise); treat as directional, consistent with the
  threshold-24 choice.
- d08's 716.6 ms prompt is inflated by its 94.4 s cold load (Muse/engine-test
  page-cache eviction) and 2× slower decode (71.5 vs 32 ms); d08's text and
  policy lines are the valid evidence (off path).

### 3d. Not run (time/lock contention)

- **4096 ctx 8192**: skipped per lead (the lock was held by another agent for
  466 s before the 2058 pair; 4096 needed 2 runs). r130 evidence remains
  104.0→96.6 s (−7.1 %, identical); default policy applies identically
  (4096 >= 24), and the r130 GDN batch path + snapshot clamp are unchanged
  apart from device-local scratch. **Not revalidated this round.**
- **Snapshot live reuse**: not run (serve scenario needs one cold load; lock
  contention); batch `snap_after` clamp code unchanged from r130/r131; the 2058
  CLI runs did create periodic snapshots without error, but restore/replay with
  default-on batch was not exercised live. Treat as unvalidated-this-round.
- **Cache-slot stretch (90→100/110 at ctx4096)**: skipped per lead; not tested;
  auto slots remain 90/4060 MiB at ctx4096. No auto-slot change.
- **QSA wq+wo device-local re-attempt**: not implemented. r131 analysis still
  applies: BF16 `idx_q/idx_k/wk/wv` cannot batch-GEMM and `qsa_prep` reads the
  per-row projections from **host-visible `o_buf`**, so batching wq+wo alone
  still pays per-row o_buf copies; a real win needs a device-local QSA prep
  input path (shader/set change) or batching the BF16 projections too.

## 4. Tests / build

- `cargo test --release --workspace` (separate target `scan_work/r132_target`):
  **exit 0**, log `scan_work/r132_tests_final.log`:
  - engine **62 passed + 25 ignored** (10.20 s; the non-ignored `qwen4exp` GPU
    tests ran and passed, unlike earlier runs where they returned early);
  - gguf 10; model 3; **serve 74** passed (+1 ignored doctest) — this includes
    concurrent teammates' serve additions this round (serve was 65 at r131),
    so the serve count is not solely from this task; tokenizer **11**.
  - → **160 passed / 25 ignored / 0 failed** total (other crates 0).
- `cargo build --release --bin inferdna2` exit 0 in `scan_work/r132_target`
  (`r132_build_sep.log`; cold 5m26s). The default `target\release` build was
  blocked by other agents' executable locks / WIP serve compile errors
  (`r132_build1.log`), hence the separate target dir; no source changes were
  needed to make it build.
- Note: tests must not run concurrently with locked GPU A/B: the non-ignored
  `qwen4exp` GPU tests run real Vulkan work; my first test run overlapped the
  warm-up A/B and inflated `p2058_off` (killed; excluded).

## 5. Files / artifacts

- Code: `crates/inferdna2-engine/src/qwen4_cpu.rs` — default policy +
  threshold 24 in `batch_prefill_eligible` (comment/log updates; r130 batch
  path unchanged). `crates/inferdna2-engine/src/qwen4_gpu.rs` — `batch_x`/
  `batch_o` device-local, `batch_x_host`/`batch_o_host` staging for public
  `batch_gemm`/`batch_project`, barriers, comments. No new shaders, no
  runner/serve/moe/femto/muse/CLI/docs edits.
- Scratch: `scan_work/r132_ab.py` (group A/B runner, holds lock across group,
  `R132_EXE` override), `r132_ids{5,8,12,16,24,32}.txt` (fixtures),
  `r132_cases_{short,short2,shortdef,2058,2058b,core,4096,cache}.json`,
  logs `r132_short_run.log` (clean r130 sweep), `r132_2058b_run.log` (+
  `r132_q2058_{off,def,on}.{out,err}`), `r132_shortdef_run.log` (+
  `r132_d{08,16,24,32}.{out,err}`, `r132_cases_shortdef_res.json`),
  `r132_build_sep.log` (`scan_work/r132_target` separate target dir to avoid
  exe-lock contention), `r132_tests_final.log`.
- Build: separate target `scan_work/r132_target` `cargo build --release --bin
  inferdna2` exit 0 (5m26s cold, 14:32); default target was blocked by other
  agents' WIP/executable locks.

## 6. Next (if batch work resumes)

1. Quiet-window old-vs-new batch pair (old qwen4_gpu staged through host
   buffers vs device-local) to isolate the device-local gain; and 2058/4096
   default-on off/default pairs in a quiet window (expected −7–8 %).
2. 4096 + snapshot live validation of default-on (CLI + serve identical-prompt
   replay/follow-up).
3. Cache slots 100/110 at ctx4096 (decode ms/tok + fit); auto formula uses
   `avail = budget − usage − 512 MiB` → 90 slots; explicit override bypasses
   the reserve, so test fit before touching auto.
4. QSA wq+wo batching only with a device-local QSA input path (avoid o_buf
   host-visible reads in `qsa_prep`) or a dedicated BF16 batch GEMM; grouped
   routed MoE remains the big lever (12–20 s target).
