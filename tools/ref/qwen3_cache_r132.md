# Round 132 - Qwen3-30B-A3B MoE expert-cache default validation (task-25, `cache-fit`)

**Goal:** make the r130 cache win the default: validate `--expert-cache-mib 6144` (and
`INF_MOE_CACHE_FIT=1`) on **both** local Qwen3-30B models, flip the CLI default if safe, keep
`INF_MOE_CACHE_FIT` opt-in/opt-out semantics, and report the exact `session.rs` serve default line.
Scope: `crates/inferdna2-engine/src/moe.rs` (comment only) + `crates/inferdna2-cli/src/main.rs`;
report and runner scripts under `tools/ref/scan_work/r132_cache/`.

## Verdict (decisions)

1. **CLI default flipped 5632 -> 6144 MiB - DONE.**
   `crates/inferdna2-cli/src/main.rs`: `ModelFlags::default().expert_cache_mib = 6144` (was 5632);
   `--expert-cache-mib` help text updated (default 6144, auto-capped to fit VRAM, notes
   `INF_MOE_CACHE_FIT=1` and the measured 69-70 slots IQ3_XXS / 41 slots Q4_K_M).
   - **IQ3_XXS:** 6144 fits to **68-69 slots/layer** (2-3 failed allocation attempts at 71/70[/69]),
     vs **65 slots** at 5632 (0 fails). Decode misses **40.87 -> 36.0-37.43 /tok** (-8.4...-11.9 %),
     uploaded **2671.5 -> 2333.2-2425.3 MB** (-9.2...-12.7 %), engine hit **87.1 -> 88.2-88.8 %**,
     decode hit **89.36 -> 90.25-90.62 %**; ids identical to 5632 / r126 baseline. r130 quiet-window
     decode 36.20 -> 34.75 ms/step at 65 -> 69 slots (r132 window is co-tenant-polluted; see caveats).
   - **Q4_K_M:** 6144 safely **auto-caps 43 -> 42 -> 41 slots/layer** (2 failed allocs; `43, 42`);
     5632 gives **40 slots** (0 fails). Decode misses **50.04 -> 46.7 /tok** (-6.7 %), uploaded
     **6753.6 -> 6452.2 MB** (-4.5 %), engine hit **74.2 -> 75.0 %**, decode hit **86.97 -> 87.84 %**;
     ids identical (all 24 tokens) to 5632. Runs cleanly; not slower/broken (see Q4 timing caveat).
   - Tradeoff: free VRAM after allocations is **0.02-0.11 GiB** at 6144 (IQ3: 68 slots @0.11,
     69 slots @0.02; Q4: 41 slots @0.10-0.11) vs **0.24-0.37 GiB** at 5632. Both were exercised
     under 6-agent co-tenant load in r132 without failure; the extra VRAM is real and intentional
     (71 requested on IQ3 / 43 on Q4 are rejected and walked down).
2. **`INF_MOE_CACHE_FIT` stays opt-in (default OFF); no behavioural `moe.rs` change** (comment
   updated only). Measured: with `INF_MOE_CACHE_FIT=1`, IQ3_XXS raises 65->**73** (budget allows 73)
   and fails 73,72,71,70 before landing on **69 slots** (4 failed allocs, ~0.8 s extra load);
   Q4_K_M raises 40->**44** and fails 44,43,42 before landing on **41 slots** (3 failed allocs).
   Both land on the **same slots and identical stats/ids as the 6144 default**, with **1-2 more
   failed allocations**. Making auto-fit default-on would therefore add load time and risk
   changing the slot layout with the budget hint, with no decode benefit over 6144.
   `INF_MOE_CACHE_FIT=0` (and unset) keeps the request at the default; `=1` raises to the hint fit.
   The WDDM budget hint overshoots the true fit by ~0.25-0.34 GiB on IQ3_XXS and ~0.4-0.55 GiB on
   Q4_K_M (see caveats); a larger reserve would underfill IQ3 in the 6.74 GiB window, so the
   walk-down was left unchanged.
3. **Serve default (one line for `session.rs`, applied by root/owner - NOT edited by me):**
   `crates/inferdna2-serve/src/session.rs`, `impl Default for ServeOptions`, **line 111**:
   `            expert_cache_mib: 5632,` -> `            expert_cache_mib: 6144,`
   (and the doc comment at line 61: `expert cache 5632 MiB` -> `expert cache 6144 MiB`).
   With that line, `serve` gets the same 68-69 IQ3_XXS / 41 Q4_K_M slots and the same per-token
   gains; the request still auto-caps to the VRAM budget. `INF_MOE_CACHE_FIT=1` remains available
   as an opt-in env for serve too.

**Near-tie caveat (from r130, still applies):** different slot layouts change the grouped-prefill
expert accumulation order -> tiny logit differences -> occasional near-tie top-k order flips. All
r130 24-gen runs and all r132 runs (24-gen, both models) matched the baseline ids; the r130 flip
was seen only at one near-tie argmax at token 102 of a 128-gen IQ3 run, in a few non-default
configs. Keep the caveat for long/128-gen runs; 24-gen greedy ids are stable across 5632/6144/fit
on both models (r130: 18/18 24-gen runs identical; r132: 7/7 IQ3_XXS and 4/4 Q4_K_M completed
runs identical).

## Protocol / environment

- Model IQ3_XXS: `models\Qwen3-30B-A3B-IQ3_XXS.gguf` (11.7 GB; 48 layers, 128 experts, top-8,
  moe_ffn 768; slot_bytes 1,880,064 B = 1.793 MiB; resident 845 MiB; arena 10.55 GiB).
- Model Q4_K_M: `models\Qwen3-30B-A3B-Q4_K_M.gguf` (17.7 GB; same shape; slot_bytes 3,059,712 B =
  2.918 MiB; resident 951 MiB; arena 16.35 GiB).
- Command (all runs, 24-gen greedy, prompt 29 tok): `inferdna2 run <model> --prompt "The sky looks
  blue at noon because air scatters short wavelengths of sunlight much more strongly than long
  ones. List three simple experiments that show this." --raw --ctx 256 --max-new 24 --temp 0
  --token-ids [--expert-cache-mib N]` under `python tools\ref\scan_work\gpu_lock.py 900 -- ...`.
  `INF_MOE_ROUTE_TRACE` enabled on every run; decode misses/tok and decode hit% are computed from
  the trace (`kind=decode` hit flags; 23 decode tokens), engine hit%/upload from the `[moe] hit`
  line. r130 trace-overhead check (<0.3 %) applies.
- GPU: AMD Radeon RX 6600M, 8 GB device-local heap (7.98 GiB), VK_EXT_memory_budget; WDDM
  device-local budget observed **6.73-6.75 GiB**. Host: 95.9 GiB RAM, 8C/16T. S: volume reads
  large files at **~180-250 MB/s**; the 10.55/16.35 GiB expert arenas are copied from the GGUF at
  load (IQ3 11.4-55.5 s; Q4 38.8-144.9 s depending on page cache/IO contention).
- Contention caveat: 6 agents share the GPU. During 14:38-14:42 a co-tenant (`r132_ab.py` /
  Qwen4 35B) ran concurrently with my `gpu.lock` hold, stretching several decode timings by
  2-8x (IQ3: 64.2 ms clean, 126.1, 482.7, 541.4 ms polluted; r130 quiet reference 34.75-36.2 ms).
  **Counts, misses, uploaded bytes, hit% and token ids are deterministic and unaffected**; only
  the ms/step and wall numbers are noisy. r132's IQ3 5632 runs (70.1-77.2 ms) and the clean 68-slot
  6144 run (64.2 ms) are from the same contended window; r130's quiet-window A/B is the reference
  for decode delta.
- Q4_K_M caveat: its 16.35 GiB host arena is pageable; under co-tenant RAM/IO pressure its pages
  can be paged out during decode, and the copies then run at S: disk speed. Both 5632 (40-slot)
  runs landed in slow windows (646-813 ms/step) and both 41-slot runs in fast windows
  (142-146 ms/step), so **the Q4 decode ms/step A/B is confounded by host-IO/co-tenant state, not
  cache slots** (upload bytes differ only 4.5 %; same kernels). Q4_K_M is inherently ~4x slower
  than IQ3_XXS here (2.92 vs 1.79 MiB/slot, 50 vs 41 misses/tok, 6.5 GB vs 2.3 GB upload) and its
  one-shot wall is dominated by the arena preload (39-145 s of 70-214 s). Expected quiet Q4 decode
  at 41 slots ~ 142-146 ms/step; at 40 slots ~ 145-152 ms/step (by r130's ~0.3 ms/step per
  missed-expert-per-token slope x 3.3 misses/tok ~ -1 ms, plus -4.5 % upload).

## Results - Qwen3-30B-A3B **IQ3_XXS** (24-gen; 23 decode steps)

| config (env / flag) | slots/layer | slots | failed allocs | dec ms/step | dec misses/tok | dec hit% | engine hit% | upload MB | prefill ms | gen ms | arena load s | wall s | ids |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5632 (old default) a | 65 | 3120 | 0 | 77.2* | 40.87 | 89.36 | 87.1 | 2671.5 | 730.0 | 1775.0 | 55.5 | 77.38 | baseline |
| 5632 (old default) b | 65 | 3120 | 0 | 70.1* | 40.87 | 89.36 | 87.1 | 2671.5 | 682.3 | 1611.7 | 11.8 | 23.34 | baseline |
| 6144 (new default) a | 68 | 3264 | 3 (71,70,69) | **64.2** | 37.43 | 90.25 | 88.2 | 2425.3 | 702.7 | 1477.6 | 28.1 | 41.35 | identical |
| 6144 (new default) b | 69 | 3312 | 2 (71,70) | 126.1* | 36.00 | 90.62 | 88.8 | 2333.2 | 757.3 | 2900.6 | 19.8 | 42.79 | identical |
| 6144 (new default) c | 69 | 3312 | 2 (71,70) | 541.4* | 36.00 | 90.62 | 88.8 | 2333.2 | 886.5 | 12451.5 | 11.4 | 44.34 | identical |
| `INF_MOE_CACHE_FIT=1` (5632 request) | 69 | 3312 | 4 (73,72,71,70) | 482.7* | 36.00 | 90.62 | 88.8 | 2333.2 | 952.3 | 11101.2 | 11.4 | 44.89 | identical |

\* polluted by co-tenant work; see contention caveat. r130 quiet-window reference (same prompt,
24-gen, budget 6.74-6.85 GiB): 5632/65 slots **36.20 ms/step** [36.1-36.3] n=2 -> 6144/69 slots
**34.75 ms/step** [34.5-35.0] n=8 (-4.0 %), misses 40.87 -> 36.00, upload 2671.5 -> 2333.2 MB,
identical ids; 128-gen: 31.30 -> 30.4 ms/step (70 slots) or 30.2-30.5 (69 slots), 18.90 -> 14.64/15.46
misses/tok. Slot delta in r132 is 68-69 (not 70) because 69/70 need ~6.73-6.82 GiB free at alloc
time and co-tenant GPU memory (Chrome ~225 MiB, other processes ~0.1-0.4 GiB) leaves 6.73-6.75 GiB
budget with 0.02-0.11 GiB free: at 6.73 GiB budget 69 fits (free 0.02), at 6.74 with 68 slots free
0.11 (69 failed).

**Default-wiring runs (new binary, no `--expert-cache-mib`):** not completed in r132 because the
GPU lock was held by co-tenant batches; see "Post-build default validation" below. The explicit
`--expert-cache-mib 6144` rows above are the effective default validation (identical code path).

## Results - Qwen3-30B-A3B **Q4_K_M** (24-gen; 23 decode steps)

| config (env / flag) | slots/layer | slots | failed allocs | dec ms/step | dec misses/tok | dec hit% | engine hit% | upload MB | prefill ms | gen ms | arena load s | wall s | ids |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5632 (old default) a | 40 | 1920 | 0 | 813.4* | 50.04 | 86.97 | 74.2 | 6753.6 | 1869.7 | 18707.8 | 71.5 | 128.05 | baseline |
| 5632 (old default) b | 40 | 1920 | 0 | 646.3* | 50.04 | 86.97 | 74.2 | 6753.6 | 985.4 | 14864.2 | 144.9 | 213.60 | baseline |
| 6144 (new default) | 41 | 1968 | 2 (43,42) | **142.4**^ | 46.7 | 87.84 | 75.0 | 6452.2 | 808.4 | 3275.8 | 38.8 | 70.32 | identical |
| `INF_MOE_CACHE_FIT=1` (5632 request) | 41 | 1968 | 3 (44,43,42) | **145.6**^ | 46.7 | 87.84 | 75.0 | 6452.2 | 1012.2 | 3349.5 | 103.3 | 128.46 | identical |

\* slow window (host arena pages paged out / co-tenant load; copies ran at ~180-230 MB/s).
^ fast window (arena resident). 40-slot vs 41-slot ms/step is not a clean A/B (see Q4 caveat);
deterministic metrics are: 41 slots -3.34 misses/tok (-6.7 %), -301.4 MB upload (-4.5 %),
+0.8 pt decode hit, +0.8 pt engine hit, and identical ids. Q4_K_M runs without crash at 6144,
auto-capping 43 -> 41 with 2 failed allocs; free VRAM 0.10-0.11 GiB (vs 0.24-0.25 at 5632).

**Q4_K_M arena/IO note:** arena preload time varied 38.8-144.9 s across Q4 runs (S: volume
read speed and page-cache state); decode copies read the 16.35 GiB pageable host arena, so
co-tenant RAM/disk pressure can inflate decode to 0.65-0.81 s/step. This is a host-residency
property of the 16.35 GiB Q4_K_M arena, not of the cache budget. `nvidia-smi`/GPU counters are
not available (AMD); the correlation is from arena-load times, free-RAM readings (27.6-38.8 GiB),
disk throughput (~195-220 MB/s during load, 1-7 MB/s otherwise), and the 4-5x uniform slowdown
of both 40-slot runs. In a quiet single-process setting Q4_K_M decode is expected ~142-150 ms/step.

## Id parity (r132)

- IQ3_XXS: 1 distinct 24-id sequence across all 7 completed runs (5632 a/b, 6144 a/b/c, fit):
  `[760, 19173, 905, 198, 35400, 198, 785, 12884, 5868, 6303, 518, 37145, 1576, 3720, 1136,
  10175, 2805, 92859, 315, 39020, 1753, 803, 16510, 1091]` - identical to the r126/r130 baseline.
- Q4_K_M: 1 distinct 24-id sequence across all 4 completed runs (5632 a/b, 6144, fit):
  `[7281, 11, 10339, 3170, 279, 12884, 374, 537, 6303, 518, 63819, 476, 42984, 13, 22406, 11,
  10339, 3170, 279, 12884, 374, 6303, 304, 279]`.
- Generated text identical per model as well (Q4: "Also, explain why the sky is not blue at
  sunrise or sunset. Additionally, explain why the sky is blue in the" - 24 ids).

## Post-build default validation (new binary `target\release\inferdna2.exe`, built 14:37:25)

- **Default value validated without a GPU run:** the rebuilt binary's `--help` prints
  `--expert-cache-mib <n>  MoE expert VRAM cache budget in MiB (default 6144; auto-capped to fit VRAM)`;
  `git diff crates/inferdna2-cli/src/main.rs` shows `ModelFlags::default().expert_cache_mib = 6144`
  (was 5632), and `to_opts()` copies that field straight into `ModelConfigOpts.expert_cache_mib`
  -> `MoeOpts.expert_cache_mib` -> `moe.rs` `req = opts.expert_cache_mib * 1048576`. There is no
  other path for the flag/default. Therefore the explicit `--expert-cache-mib 6144` rows above
  (68-69 IQ3_XXS slots, 41 Q4_K_M slots, identical ids) are exactly what the no-flag default runs.
- **No-flag GPU runs were started but did not complete before the deadline/lock crunch:**
  `iq3_default` and `q4_default` were queued behind co-tenant GPU batches; the lead asked to kill
  the Q4 default run (mid arena preload, at 14:51) and skip further GPU runs because the default
  is code-identical to the already-measured explicit 6144 config. No result row is claimed for
  them; the aborted `q4_default.log` (empty) and `q4_default.out` remain as artifacts.
- **`INF_MOE_CACHE_FIT=0` opt-out:** parser/branch unchanged from r130 (`moe.rs` changed only its
  comment in r132; `=1` was exercised in the fit rows above, unset in every other row). `=0`
  maps to false exactly like unset (`"" | "0" | "off" | "false" | "no"`), so it keeps the request
  at the default 6144. Not separately run in r132 (GPU queue); no behavioural change was made to
  that code path.

## Code changes

Only two files (other agents' files untouched; `session.rs` NOT edited):

- `crates/inferdna2-cli/src/main.rs` (+5/-2): `expert_cache_mib: 5632` -> `6144` in
  `impl Default for ModelFlags`; `--expert-cache-mib` help updated (default 6144, auto-cap,
  `INF_MOE_CACHE_FIT=1` note, 69-70 / 41 slot examples).
- `crates/inferdna2-engine/src/moe.rs` (+10/-4, **comment only**): updated the Round 130
  auto-fit comment to document that the default is now 6144, that it reaches the same slots
  (IQ3 69-70, Q4 41 auto-capped from 43) with fewer failed allocations than auto-fit, that
  auto-fit stays opt-in with `INF_MOE_CACHE_FIT=0` opt-out, and the WDDM overshoot
  (~0.25-0.55 GiB). No executable change; `INF_MOE_CACHE_FIT` parsing/semantics unchanged.
- Behaviour of `--expert-cache-mib` and all env knobs is otherwise unchanged.

## Per-token decode evidence (trace, `kind=decode` misses per token)

Decode misses per token (23 decode tokens) are lower on 6144 at essentially every token, not just
on average:

- IQ3_XXS 5632/65 slots: mean 40.9, first 8 = `[83, 88, 103, 44, 44, 17, 35, 50]`, last 8 =
  `[26, 32, 23, 42, 9, 42, 19, 22]`; 6144/69 slots: mean 36.0, first 8 =
  `[76, 77, 95, 39, 41, 18, 35, 37]`, last 8 = `[25, 30, 19, 36, 8, 39, 16, 18]`;
  6144/68 slots: mean 37.4.
- Q4_K_M 5632/40 slots: mean 50.0, first 8 = `[132, 59, 57, 39, 58, 64, 38, 51]`; 6144/41 slots:
  mean 46.7, first 8 = `[121, 61, 53, 38, 56, 62, 37, 52]`; last 8 =
  `[24, 38, 24, 42, 37, 33, 28, 40]` vs 5632 `[27, 41, 26, 50, 44, 36, 32, 45]`.
- Per-token miss series/analysis: `r132_cache/per_token.py`.

## Tests / build

- `cargo build --release --bin inferdna2`: **OK** (warnings pre-existing in `m0.rs`); binary
  `target\release\inferdna2.exe` rebuilt 14:37:25 (10,181,632 B); `--help` now prints
  `--expert-cache-mib <n>  MoE expert VRAM cache budget in MiB (default 6144; auto-capped to fit VRAM)`
  plus the `INF_MOE_CACHE_FIT=1` / 69-70 slots / 41 slots note.
- `cargo test --release --workspace`: **exit 0**, all suites ok - **160 passed, 0 failed,
  26 ignored** (engine lib 62 passed/25 ignored; serve 74; tokenizer 11; gguf 10; model 3;
  cli bins 0; doctests 1 ignored). First invocation built the shared worktree's current WIP
  (including teammates' changes) in 3m47s; clean re-run for exit code:
  `r132_cache/workspace_tests2.log`. The first run's log is `workspace_tests.log`; its PowerShell
  pipeline reported exit 1 although the log contains no `error:`/`FAILED` line and every suite is
  `test result: ok` (heavy pre-existing `warning[E0133]` noise from the AVX2 code was in that
  log); the clean rerun returned **EXIT=0**. Counts include teammates' WIP in the
  shared worktree; my changes add no tests and touch no other file than the two listed below.
- No commit; no docs edited. Build/test commands: `cargo build --release --bin inferdna2`,
  `cargo test --release --workspace`.

## Artifacts

- `tools/ref/scan_work/r132_cache/run_cfg.py` (single run; trace stats; prints JSON, appends
  `results.jsonl`), `batch.py` (runs a JSON list under one lock), `batch_*.json`,
  `summarize.py`, `per_token.py`, `results.jsonl`, `<label>.log/.out/.trace.jsonl` for every run,
  `workspace_tests.log`, `workspace_tests2.log`.
- `results.jsonl` has 10 completed records: `q4_5632`, `q4_5632_b`, `q4_6144`, `q4_fit`,
  `iq3_5632_a`, `iq3_5632_b`, `iq3_6144_a`, `iq3_6144_b`, `iq3_6144_c`, `iq3_fit_a`.
  Aborted/no-result artifacts (empty `.log`/`.out`, no record, not counted above):
  `iq3_fit_b` (redundant duplicate of `iq3_fit_a`, killed during arena load to release the GPU
  lock for the queued agents) and `q4_default` (killed during arena load at the lead's request;
  default wiring = explicit 6144, already measured).
- r130 reference: `tools/ref/scan_work/tune13/REPORT.md` (quiet-window sweep, 128-gen, policy).
