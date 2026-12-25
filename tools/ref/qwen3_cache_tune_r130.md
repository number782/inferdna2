# Round 130 — Qwen3-30B-A3B IQ3_XXS MoE cache / hot-set / preload tuning (task-13)

Model `models\Qwen3-30B-A3B-IQ3_XXS.gguf` (qwen3moe, 48 layers, 128 experts, top-8, moe_ffn 768),
prompt (29 tok, same as r126): *"The sky looks blue at noon because air scatters short wavelengths of
sunlight much more strongly than long ones. List three simple experiments that show this."*,
`inferdna2 run ... --raw --ctx 256 --temp 0 --token-ids` under `gpu_lock.py 900`, quiet window
device-local budget 6.74–6.85 GiB. `INF_MOE_ROUTE_TRACE` on for every sweep run (trace known
bit-cost ~0: b_base1 trace-off vs b128_base_t trace-on: same 31.3 ms/step, same 4044 misses, same
5245.5 MB; trace overhead <0.3 %). Decode misses/tok and decode hit are counted from the trace
(`kind=decode` hit flags); engine hit% includes prompt tokens. Raw artifacts in this directory
(`results.jsonl`, `summary.txt`, `*.log`, `*.trace.jsonl`, `sim.py`, `offline_combo.txt`,
`sim_validation.txt`, `workspace_tests.log`).

## Verdict

**Capacity is the lever; hot-set/protect/preload/prefill-scoring policy changes are not.**
Raise the cache request from the default 5632 MiB (65 slots/layer here) to **6144 MiB**
(auto-fits to 69–70 slots/layer; 6400/6656 give the same 70) → identical greedy ids and:

| metric (same quiet window) | 24-gen baseline 5632 / 65 slots | 24-gen 6144 / 69 slots | 128-gen baseline 5632 / 65 slots | 128-gen 6144 / 69–70 slots |
|---|---|---|---|---|
| decode ms/step (mean, range) | 36.20 [36.1–36.3] n=2 | **34.75 [34.5–35.0]** n=8 | 31.30 [31.2–31.5] n=5 | **30.4 [30.2–30.5]** n=7–8 |
| decode misses/tok | 40.87 | **36.00** (−4.87) | 18.90 | **14.64** (70 sl) / 15.46 (69 sl) |
| decode hit % | 89.36 | 90.62 | 95.08 | 96.19 (70) / 95.97 (69) |
| engine hit % (incl. prompt) | 87.1 | 88.8 | 93.2 | 94.6 (70) / 94.4 (69) |
| uploaded MB (whole run) | 2671.5 | 2333.2 (−12.7 %) | 5245.5 | 4111.8 (70) / 4332.1 (69) |
| generated ids | r126 24 ids exactly | identical | base 128 ids | identical |

This is the prefetch report's "5 fewer misses/tok ≈ 1.36 ms/tok" estimate realised with the
existing `--expert-cache-mib` knob alone: **−4.87 misses/tok / −1.2…−1.8 ms/tok at 24-gen**
(−4.0 %), **−4.26 misses/tok / −0.9 ms/tok at 128-gen** (−2.8 %). No new wiring, no policy change.

Best verified config: `--expert-cache-mib 6144`. It is **not enabled by default** (CLI/serve
defaults 5632 live in `main.rs`/`session.rs`, outside the allowed `moe.rs`+scan_work scope).
A new opt-in env knob `INF_MOE_CACHE_FIT=1` in `moe.rs` (default off) raises the default 5632
request to the current device-budget fit: measured 69 slots at budget 6.74 GiB, same numbers
(30.3–30.5 ms/dec, 15.46 misses/tok; 34.5–34.9 ms, 36.0 at 24-gen), identical ids in 9 runs.

### Important caveats

1. **One-time load cost, not decode cost.** With the dynamic WDDM budget hint the pre-cap fit
   overshoots (auto-fit asks 73, 69 fits), and each failed whole-cache attempt allocates three
   ~1.7 GiB buffers then fails the 4th and frees: ~0.2 s each. Non-arena wall (includes
   preload_hot + prefill + gen + teardown): 24-gen baseline (0 fails) 4.7–4.9 s; `6144` at
   69 slots (2 fails) 5.2–5.3 s (+0.4 s); `INF_MOE_CACHE_FIT=1` (4 fails) 5.7–5.8 s (+0.9 s).
   128-gen: baseline 7.8–8.2 s; `6144` 70 slots (1 fail) 8.2 s, 69 slots (2 fails) 8.3–8.4 s;
   `6400`/`6656` (3 fails) 8.6–8.7 s; auto-fit (4 fails) 8.8–9.0 s. So for a **one-shot short
   run** the gen saving (0.11–0.12 s at 128-gen, 0.03–0.04 s at 24-gen) is smaller than the extra
   load time; wall time is flat to ~+0.9 s worse (24-gen `6144` 10.0–10.1 → 10.5–10.6 s; 128-gen
   baseline 13.1–13.4 → 13.4–13.7 s `6144`, 14.0–14.2 s auto-fit). The gain is per-token decode
   latency and is net-positive for sustained decode / serve reuse (load once; −0.9 ms × N
   tokens), or if the allocator walk-down is avoided. Recommended CLI/serve default change
   (outside scope): 5632 → 6144 (only 1–2 failed attempts), not auto-fit-to-hint; or simply pass
   `--expert-cache-mib 6144`.
2. **The extra VRAM is real.** `--expert-cache-mib 6144` leaves only 0.02–0.07 GiB free
   (used 6.71–6.80 / budget 6.74–6.85 GiB); 71 slots fails. Under the lower-budget window
   (6.74 GiB) it auto-fits to 69. With a 5.96 GiB budget (r129) the same request walks down
   into the 50s. That is why `INF_MOE_CACHE_FIT` stays default-off (Q4_K_M/ERNIE untested, and
   near-zero free VRAM under co-tenant/desktop pressure is a risk).
3. **Greedy-id parity caveat (FP, not cache corruption).** Same-config repeats are bit-identical
   (0 route diffs over 6,096 decode route lines for 5632 repeats; 24-gen repeats identical).
   Different slot layouts change the grouped-prefill expert accumulation order → tiny logit
   differences → occasional near-tie top-k order flips, and at one near-tie argmax (token 102 of
   128) an alternate coherent continuation `[576, 13255, 62969, 71816, 374, …]` instead of
   `[1752, 3110, 11, 13255, …]`. Seen in 5 of 43 128-gen runs: `INF_MOE_PROTECT=70` ×2,
   first `INF_MOE_PRELOAD=0` (70 slots), first `INF_MOE_PRELOAD=16` (70 slots), and the 61-slot
   `--expert-cache-mib 5250` run. All 18 24-gen runs and **all other 38** 128-gen runs (including
   every 5632-default, 6144/6400/6656 and `INF_MOE_CACHE_FIT` run) match the baseline ids.

## Cache sweep (slots/layer vs decode)

24-gen (`--max-new 24`, 23 decode steps; r126 protocol):

| cache MiB | slots/layer | decode ms/step | misses/tok | hit% all | dec hit% | uploaded MB |
|---|---|---|---|---|---|---|
| 4096 | 47 | 43.5 | 70.52 | 75.5 | 81.63 | 4693.1 |
| 4608 | 53 | 40.6 | 58.09 | 80.1 | 84.87 | 3859.4 |
| 5250 | 61 | 37.7 | 46.39 | 85.2 | 87.92 | 3051.1 |
| 5632 (default) | 65 | 36.1–36.3 | 40.87 | 87.1 | 89.36 | 2671.5 |
| 6144 | 69 | 34.5–35.0 | 36.00 | 88.8 | 90.62 | 2333.2 |

r126 reference (64 slots, different window): 36.6 ms, 42.35 misses/tok, 86.5 %, 2778.1 MB.
The reproduced 24-gen baseline matches r126's 24 ids exactly and extends to the same 128-gen ids.

128-gen steady state:

| cache MiB | slots/layer | decode ms/step | misses/tok | hit% all | dec hit% | uploaded MB |
|---|---|---|---|---|---|---|
| 4096 | 47 | 38.0 | 45.71 | 84.9 | 88.10 | 12068.4 |
| 4608 | 53 | 34.8 | 33.09 | 88.6 | 91.38 | 8917.9 |
| 5250 | 61 | 32.1 | 22.15 | 92.2 | 94.23 | 6129.6 |
| 5632 (default) | 65 | 31.2–31.5 | 18.90 | 93.2 | 95.08 | 5245.5 |
| 6144/6400/6656 | 70 | 30.3–30.5 | 14.64 | 94.6 | 96.19 | 4111.8 |
| 6144 (budget 6.74) | 69 | 30.2–30.5 | 15.46 | 94.4 | 95.97 | 4332.1 |

Ceiling: **70 slots/layer** in the 6.82–6.85 GiB window (71 fails), 69 in the 6.74 window;
`slot_bytes` 1,880,064 (24 layers IQ3_S down) / avg preload 1.793 MiB; 4 buffers.

## Hot-protect sweep (`INF_MOE_PROTECT=<n>`, 70 slots, 128-gen; default `slots/8` = 8)

| protect n | 0 | 2 | 4 | 8 (default) | 12 | 16 | 24 | 32 | 48 | 69 (all) |
|---|---|---|---|---|---|---|---|---|---|---|
| misses/tok | 14.28 | 14.37 | 14.43 | 14.64 | 14.78 | 15.24 | 15.67 | 16.15 | 18.39 | 30.71 |
| decode ms/step | 30.4 | 30.5 | 30.9 | 30.3–30.5 | 30.4 | 30.5 | 30.5 | 30.5 | 34.5* | 34.5–37.2* |
| uploaded MB | 4032.6 | 4052.4 | 4066.3 | 4111.8 | 4143.3 | 4245.5 | 4343.5 | 4450.6 | 4954.1 | 7737.4 |

*contention-elevated runs. Quiet repeat at 69 slots: p0 15.12 misses/tok (30.6 ms) vs default
15.46 (30.2–30.5); p2 at 24-gen identical misses to default (827). top-8 hot experts account for
only 6 of 1859 decode misses; protecting rank 16–69 pins upper-middle experts that do miss, hence
the monotonic loss. protect=0 saves ~0.3–0.4 misses/tok (~0.1 ms, inside noise).
**No protect-formula change** (round-17 prior that protection helps small caches still holds;
the default `max(2, slots/8)` = 8 at 70 slots is fine, and protect=0 buys no measurable time).

## Preload / profile sweep (128-gen unless noted)

Full preload best overall; fewer preloads move uploads from the one-time load into the prompt:

| config | prefill ms | decode misses/tok | 24-gen prompt+gen | note |
|---|---|---|---|---|
| profile + preload all (default) | 643–665 | 14.64 (70) / 15.46 (69) | 655+800 = 1455 ms | best total |
| `INF_MOE_PRELOAD=0` (profile kept) | 1082–1099 | 13.96 (70) / 14.76 (69) | 1082+790 = 1872 ms | prefill +0.43 s, total upload +~4 GB |
| `INF_MOE_PRELOAD=8/16/32` | 996–1009 | 14.24–15.07 | — | prefill slower, no decode win |
| `INF_MOE_PRELOAD=48/56` | 679–754 | 15.99–16.37 | — | 69-slot runs |
| `--profile ""` (no profile/preload) | 1087–1089 | 13.85 (70) / 14.51 (69) | 1088+781 = 1869 ms | decode misses lowest, 33.9/30.1 ms, but total bytes +~3 GB, prompt +0.44 s |

Decode-time differences between these are inside the 0.3–0.5 ms/step quiet-window noise (e.g.
quiet 69-slot repeats: preload=0 30.1–30.3 ms, no-profile 30.1, preload=8 30.1, preload=16 30.2,
default 30.2–30.5). Several preload runs were hit by external GPU contention (`pl16` 91 ms/step,
`pl32` 101 ms/step, `pl8` 37.4, `np` first 33.0); their miss counts stayed normal, so only
timing is contaminated. **No preload/profile default change** (preload=all wins prompt+gen and
prefill latency; no-profile's decode miss edge does not translate into decode time).

## CPU-share

`--cpu-share 4` logs `[moe] cpu-share: no Q4_K/Q6_K expert layers in this model; disabled` and
produces byte-identical stats to the same cache config (1963 decode misses, 4332.1 MB, same
trace/ids). IQ3_XXS/IQ3_S/IQ2_S/IQ5_K experts have no CPU-share kernels; `INF_CPU_SHARE_MIN/MAX`
are irrelevant. `INF_CPU_SHARE_TYPES` is an undocumented diagnostic for the drafted IQ dots that
`cpu_share.rs` documents as wrong-ids/too-slow → not used.

## Offline cache-policy simulator (validation + why no policy change)

`sim.py` re-implements the overlap prefill planner + decode LRU/protect and was validated
**exactly** against 14 captured traces (misses/tok, resident sets, per-token series; see
`sim_validation.txt`): 65/69/70 slots, protect 0/8, preload 0/all, no-profile, 24/128-gen,
47/53/61/69/70 slots.

Policy sweep on those traces (misses/tok; c6144 = 70 slots, 128-gen):
- current prefill score (`count*4 + hit*4 + hot*1`, non-routed hot 5): 14.64
- non-routed hot score ≤3 / prompt-first scoring: 14.43; hit-bonus tweaks: 14.43–14.54
- add protect=0: 14.14 (best); prompt-first + protect=0 at 69 slots: 15.05 vs 15.46; at 65: 18.24 vs 18.90; 24-gen 65: 39.96 vs 40.87.
So all prefill-scoring + protect tweaks together are ≤0.5–0.9 misses/tok ≈ 0.14–0.24 ms/tok —
inside noise, not "clearly beneficial", and `protect=0`/prompt-first change hot-set semantics
across prompts/models; **not implemented**.
Why: decode-miss composition at 70 slots is ~64 % cold experts (profile rank ≥70), 7.4 %
repeat/eviction misses; a static oracle holding the 70 most-used decode experts/layer would
still have 4.37 misses/tok, and the profile top-70 covers 78.8 % of decode uses. The remaining
misses are first-time cold experts; only capacity/prefetch moves them, not eviction order.

## Code change (only file: `crates/inferdna2-engine/src/moe.rs`, +29/−4)

`INF_MOE_CACHE_FIT` env (default off; `0/off/false/no` disables): when set, the pre-cap step
raises `expert_cache_mib` to the current device-budget fit, capped at one slot per expert
(`n_experts`, 128/layer). With the env unset the code path/semantics are unchanged (verified:
base runs after rebuild identical stats/ids). Validated A/B on Qwen3-30B IQ3_XXS: 69 slots at
6.74 GiB, 30.3–30.5 ms/dec & 15.46 misses/tok (128-gen), 34.5–34.9 ms & 36.0 (24-gen), identical
ids in 9/9 runs; equivalent to `--expert-cache-mib 6144` apart from 4 vs 1–2 failed alloc
attempts at load (see caveat 1). Not default-on (see caveats 1–2 and untested Q4_K_M/ERNIE).
Recommendation for the lead: either pass `--expert-cache-mib 6144` (zero code risk, 1–2 failed
allocs) or flip the CLI/serve default 5632 → 6144 in `main.rs`/`session.rs` (out of allowed
scope); keep `INF_MOE_CACHE_FIT` as the no-flag opt-in.

## Tests / files

- `cargo build --release --bin inferdna2`: OK (warnings pre-existing in `m0.rs`).
- `cargo test --release --workspace`: **exit 0; 136 passed, 0 failed, 23 ignored** across 16
  test binaries (engine 61 passed/23 ignored; other crates 10+3+55+7; log
  `workspace_tests.log`). Counts include teammates' current WIP in the shared worktree; the
  moe.rs change adds no tests and touches no other file. No commit; no docs edited.
- Modified by me: `crates/inferdna2-engine/src/moe.rs` only. Artifacts: `tools/ref/scan_work/tune13/`.
- `p70` (all-protected) also deterministically flips the near-tie continuation (caveat 3) and is
  ~+6.7 ms/tok; it is not a candidate.
