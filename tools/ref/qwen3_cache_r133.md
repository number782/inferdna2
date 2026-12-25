# Round 133 — Qwen3-30B-A3B expert-cache closeout (task-32, `qwen3-close`)

**Window:** 2026-12-25 19:45–20:25 AEDT (quiet GPU window; RX 6600M 8 GB, S: page cache warm).
**Halt:** at 20:25 the lead ordered all GPU/build runs stopped; at that moment none of my runs
was active, the GPU lock was free of my processes, and the queued optional Q4 second-prompt
batch was not started (see §6). Everything below is from the 33 completed r133 runs.
**HEAD / binary:** clean `6eb92ae` (r132). Binary used: `target/release/inferdna2.exe`,
10,183,680 B, mtime 15:19:30 — the r132 build of this HEAD. **No source change this round**
(no rebuild, no `cargo test`; see §7). Everything is measurement + report; artifacts under
`tools/ref/scan_work/r133_qwen3/`.

## Decisions (bottom line)

1. **Keep `--expert-cache-mib` default 6144; no code change.** 128-gen validation passes on both
   models and really generates 128 tokens (128 ids, 127 decode steps, 156 engine tokens =
   29 prompt + 127 decode). IQ3_XXS prompt1: all 128 ids identical across 5632 (65 slots),
   6144 (69 and 68 slots) and `INF_MOE_CACHE_FIT=1` (68), and identical to r130's `base128`
   baseline (0/128 diffs). Q4_K_M 128-gen: identical 128/128 at 5632 (40 slots) vs 6144
   (42 slots); 24-gen identical too. In this clean window 6144 cuts misses, upload bytes and
   decode ms at every length on both models (tables §1–2).
2. **`INF_MOE_CACHE_FIT` stays opt-in (default OFF) — "6144 default is the right setting".**
   With default 6144, `=1` raised the request 71→73 (IQ3) / 43→44 (Q4) and always landed on
   the **same slots / stats / ids** as 6144, with 1–3 **extra failed allocations** (and on
   128-gen IQ3 landed 68 where 6144 landed 69 — dynamic budget, no upside). The default
   6144 request (71/43) already exceeds the real fit in every observed window (max landing
   69/42 at budget 6.66–6.78 GiB), so auto-fit cannot add slots here. No `moe.rs` change;
   `INF_MOE_CACHE_FIT=0`/`false` confirmed equal to unset.
3. **Near-tie verdict: real, rare, coherent and deterministic per slot layout — and now
   observed on Q4_K_M too.** 24-gen: 11/11 runs identical per model (0 flipped tokens).
   128-gen: IQ3 prompt1 4/4 identical (0 flipped); Q4 prompt1 at 42 slots identical 128/128;
   but at **41 slots** (the default's usual Q4 landing, budget 6.70–6.75) Q4 flips at token 61
   (`...due to Rayleigh scattering` → `...due to the scattering of`; 3/64 tokens at 64-gen,
   65/128 positions at 128-gen); IQ3 prompt2 at **67 slots** flips at 124–125
   (`For each of these` → `The squares of these`) and at **68 slots** from token 36 (21/128
   positions). Same-layout repeats are bit-identical; different layouts deterministically
   pick the other side of a near-tie. All flips are coherent continuations (no corruption),
   and 24-gen parity holds. Default 6144 remains the right performance default; the precise
   long-greedy caveat is in §5.
4. **Default wiring confirmed end-to-end.** No-flag CLI runs on both models show trace meta
   `expert_cache_mib:6144` (69 slots IQ3, 42 slots Q4 in that window) and baseline ids;
   `--help` prints "default 6144"; serve default is already 6144 at HEAD
   (`session.rs:111` / doc `:61`). `INF_MOE_CACHE_FIT=0`/`false` with no cache flag equals
   unset default.
5. **No tests/build were required** (no source change). The binary is the unchanged r132
   build; I deliberately did not rebuild, so the CLI was not rebuilt with other agents'
   concurrent WIP (`muse_*`, `qwen35moe`, `json_grammar`, `server`, `session` are modified
   in the shared worktree right now; none of that is in this binary or used by the Qwen3 CLI
   runs).

## Protocol & environment

- **Prompt 1 (p1)** = r126/r130/r132 prompt (29 tok): *"The sky looks blue at noon because
  air scatters short wavelengths of sunlight much more strongly than long ones. List three
  simple experiments that show this."*
  Command: `inferdna2.exe run <model> --prompt <p1> --raw --ctx 256 --max-new N --temp 0
  --token-ids [--expert-cache-mib M]`, `INF_MOE_ROUTE_TRACE=<r133_qwen3>/<label>.trace.jsonl`.
- **Prompt 2 (p2)** (27 tok, other-prompt sanity): *"Write a short Python function that
  returns the sum of the squares of the first n positive integers. Explain how it works in
  two sentences."*
- **Q4 prompt 2 (q4p2)** (ice floats): *"Explain in three sentences why ice floats on water."*
- Models: `models\Qwen3-30B-A3B-IQ3_XXS.gguf` (slot 1,880,064 B = 1.793 MiB),
  `models\Qwen3-30B-A3B-Q4_K_M.gguf` (slot 3,059,712 B = 2.918 MiB); 48 layers × 128 experts,
  top-8, moe_ffn 768.
- All GPU work serialized with `python tools\ref\scan_work\gpu_lock.py 900 -- python
  tools\ref\scan_work\r133_qwen3\batch.py ...`; one `inferdna2.exe` child per run; no other
  PID touched. Completed batches: `batch_iq3.json` (10), `batch_q4.json` (8),
  `batch_extra.json` (5), `batch_neartie.json` (6), `batch_p2.json` (4) = **33 runs, all
  rc=0**. `batch_final.json` (5 Q4 prompt-2 + 1 IQ3 p2 69-slot retry) was queued under
  `gpu_lock.py 900` from 20:18 but the lock stayed with other agents' r133 runs and the batch
  was halted before starting; no result is claimed for it.
- **Token accounting (verified on every run):** 24-gen → 24 ids, 23 decode steps, 52 engine
  tokens; 64-gen → 64 ids, 63 decode steps, 92 engine tokens; 128-gen → **128 ids, 127 decode
  steps, 156 engine tokens (29+127)** (p2: 154 = 27+127). Trace decode lines = 127×48 = 6096;
  decode accesses = 6,096 × 8 = 48,768 (127 tokens × 48 layers × 8 experts) and
  misses/tok = (48,768 − decode hits)/127. `--max-new 128` really emits 128 tokens; token 128
  comes from the normal step-127
  argmax (no truncation).
- **Timing/IO caveat.** r133's window was quiet and the S: page cache warm: Q4 arena preload
  8.7–10.3 s (one cold first run: 56.6 s), IQ3 5.7–7.0 s. Q4 decode came out **42–46 ms/step**
  — 3–4× faster than r132's "fast" 142.4 ms/step and ~15× faster than r132's slow 646–813
  ms/step. **r132's Q4 timings were all host-IO/co-tenant-confounded; r133 is the clean Q4
  A/B** (same 2.92 MiB slots; upload 6.5–18.8 GB). IQ3 decode ms are still window-noisy
  (first 24-gen run cold: 58.5 ms; warm 35.8–37.5; 128-gen 31.2–32.2), so for IQ3 ms the r130
  quiet-window reference (24-gen 36.20→34.75; 128-gen 31.30→30.4) remains the best estimate;
  r133's deterministic miss/upload/hit numbers reproduce r130/r132 **exactly**.
- **Dynamic WDDM budget caveat.** The budget hint changes run to run with co-tenant GPU
  memory: observed **6.66–6.78 GiB**, free after alloc 0.00–0.40 GiB. 6144 MiB requests
  71 slots/layer (IQ3) / 43 (Q4); actual landing was **67–69 slots IQ3** and **41–42 Q4**
  (`68` and `69` both seen at printed budget 6.72; `67` seen at 6.76 with 0.22 free because
  the budget dipped during the walk-down; Q4 `42` only at 6.76–6.77, `41` at 6.70–6.75).
  Slot count therefore varies with co-tenant load, not with the cache request alone.
  `[moe] expert cache N slots (S/layer...)` and trace meta `slots_per_layer` agree in all runs.

## 1. IQ3_XXS — prompt 1 (r126 prompt), 24 / 64 / 128-gen, 6144 vs 5632

All IQ3_XXS prompt1 runs: **one id sequence per length; identical across every config** and
equal to the r130 baseline (`tune13/base128_3.out` for 128; r130/r132 24 ids for 24; 64 is the
128 prefix). `*` = cold/noisy ms (first run: arena 38.1 s, GPU cold).

| label | gen | cache / env | slots/layer | fails | dec ms/step | dec misses/tok | dec hit% | engine hit% | upload MB | ids |
|---|---|---|---|---|---|---|---|---|---|---|
| iq3_24_5632 | 24 | 5632 | 65 | 0 | 58.5* | 40.87 | 89.36 | 87.1 | 2671.5 | baseline |
| iq3_24_6144 | 24 | 6144 | 68 | 3 (71,70,69) | 40.3* | 37.43 | 90.25 | 88.2 | 2425.3 | identical |
| iq3_24_default_fit0 | 24 | default + FIT=0 | 69 | 2 (71,70) | 37.5 | 36.00 | 90.62 | 88.8 | 2333.2 | identical |
| iq3_24_fit1 | 24 | default + FIT=1 | 69 | 4 (73,72,71,70) | 35.9 | 36.00 | 90.62 | 88.8 | 2333.2 | identical |
| iq3_default_24 | 24 | no flag, no env | 69 | 2 (71,70) | 35.9 | 36.00 | 90.62 | 88.8 | 2333.2 | identical |
| iq3_24_fitfalse | 24 | default + FIT=false | 69 | 2 (71,70) | 35.8 | 36.00 | 90.62 | 88.8 | 2333.2 | identical |
| iq3_64_5632 | 64 | 5632 | 65 | 0 | 33.7 | 26.52 | 93.09 | 90.6 | 3962.7 | = 128 prefix |
| iq3_64_6144 | 64 | 6144 | 69 | 2 (71,70) | 32.6 | 21.98 | 94.27 | 92.1 | 3315.8 | = 128 prefix |
| iq3_128_5632 | 128 | 5632 | 65 | 0 | 32.2 | 18.90 | 95.08 | 93.2 | 5245.5 | baseline |
| iq3_128_6144 | 128 | 6144 | 69 | 2 (71,70) | 31.3 | 15.46 | 95.97 | 94.4 | 4332.1 | identical 128/128 |
| iq3_128_6144_b | 128 | 6144 | 68 | 3 (71,70,69) | 32.0 | 16.31 | 95.75 | 94.1 | 4557.3 | identical 128/128 |
| iq3_128_fit1 | 128 | default + FIT=1 | 68 | 5 (73,72,71,70,69) | 31.2 | 16.31 | 95.75 | 94.1 | 4557.3 | identical 128/128 |

- **128-gen at 6144 vs 5632 (same 69-slot landing, fair pair):** decode misses
  **18.90 → 15.46 /tok (−18.2 %)**, upload **5245.5 → 4332.1 MB (−17.4 %)**, decode hit
  **95.08 → 95.97 %**, engine hit **93.2 → 94.4 %**, decode **32.2 → 31.3 ms/step (−2.8 %)**.
  At the 68-slot landing (6144_b): 18.90 → 16.31 misses (−13.7 %), 5245.5 → 4557.3 MB
  (−13.1 %), 32.2 → 32.0 ms. Both beat 5632; more slots is monotonically better.
- **64-gen:** 26.52 → 21.98 misses (−17.1 %), 3962.7 → 3315.8 MB (−16.3 %), decode
  33.7 → 32.6 ms (−3.3 %), hit 93.09 → 94.27 / 90.6 → 92.1.
- **24-gen:** deterministic stats 40.87 → 37.43 (68 slots) → 36.00 (69 slots) misses;
  upload 2671.5 → 2425.3 → 2333.2 MB; hit 89.36 → 90.25 → 90.62; engine 87.1 → 88.2 → 88.8.
  r130's quiet-window A/B (36.20 → 34.75 ms) is the ms reference; r133 agrees to ~2–4 %.
- **ids:** `iq3_128_5632`, `_6144`, `_6144_b`, `_fit1` all 128/128 identical to each other and
  to r130 `base128_3` (diffs = 0). 24 ids = r130/r132 baseline `[760, 19173, 905, 198, 35400,
  198, 785, 12884, 5868, 6303, 518, 37145, …]`; 64 ids = 128 prefix.
- **Per-token misses (127 decode tokens; deterministic — same first-8 as r132's report):**
  5632/65: mean 18.90, first8 `[83, 88, 103, 44, 44, 17, 35, 50]`, last8 `[8, 1, 9, 10, 13, 8, 11, 11]`;
  6144/69: mean 15.46, first8 `[76, 77, 95, 39, 41, 18, 35, 37]`, last8 `[5, 1, 6, 9, 4, 4, 11, 7]`;
  6144/68: mean 16.31, first8 `[79, 79, 99, 41, 43, 18, 35, 41]`, last8 `[7, 1, 6, 10, 7, 5, 11, 8]`.
  The 6144 layouts have fewer misses at essentially every step, not just on average.

## 2. Q4_K_M — prompt 1, 24 / 64 / 128-gen, 6144 vs 5632 (clean window)

`*` = cold arena preload run (56.6 s; first run only). In this round Q4 arena preload was
8.7–10.3 s and decode 42–46 ms/step; miss/upload/hit are deterministic.

| label | gen | cache / env | slots/layer | fails | dec ms/step | dec misses/tok | dec hit% | engine hit% | upload MB | ids |
|---|---|---|---|---|---|---|---|---|---|---|
| q4_24_5632 | 24 | 5632 | 40 | 0 | 46.0* | 50.04 | 86.97 | 74.2 | 6753.6 | baseline 24 |
| q4_24_6144 | 24 | 6144 | 41 | 2 (43,42) | 44.3 | 46.70 | 87.84 | 75.0 | 6452.2 | identical 24/24 |
| q4_24_default_fit0 | 24 | default + FIT=0 | 41 | 2 (43,42) | 44.7 | 46.70 | 87.84 | 75.0 | 6452.2 | identical 24/24 |
| q4_24_fit1 | 24 | default + FIT=1 | 41 | 3 (44,43,42) | 44.1 | 46.70 | 87.84 | 75.0 | 6452.2 | identical 24/24 |
| q4_default_24 | 24 | no flag, no env | 42 | 1 (43) | 42.6 | 43.13 | 88.77 | 76.0 | 6126.6 | identical 24/24 |
| q4_64_5632 | 64 | 5632 | 40 | 0 | 45.3 | 48.08 | 87.48 | 80.1 | 11949.3 | baseline 64 |
| q4_64_5632_b | 64 | 5632 | 40 | 0 | 45.1 | 48.08 | 87.48 | 80.1 | 11949.3 | identical to 5632 |
| q4_64_6144 | 64 | 6144 | 41 | 2 (43,42) | 42.3 | 41.89 | 89.09 | 81.5 | 10789.5 | **alt: 61,62,63 differ** |
| q4_64_6144_b | 64 | 6144 | 41 | 2 (43,42) | 42.6 | 41.89 | 89.09 | 81.5 | 10789.5 | alt, identical to 6144 |
| q4_64_c5800_a/b | 64 | 5800 (41) | 41 | 0 | 42.9 / 43.2 | 41.89 | 89.09 | 81.5 | 10789.5 | alt, identical to 6144 |
| q4_64_c6000 | 64 | 6000 (42→41) | 41 | 1 (42) | 43.7 | 41.89 | 89.09 | 81.5 | 10789.5 | alt, identical to 6144 |
| q4_128_5632 | 128 | 5632 | 40 | 0 | 43.3 | 43.24 | 88.74 | 84.2 | 18779.7 | baseline 128 |
| q4_128_6144 | 128 | 6144 | 42 | 1 (43) | 41.1 | 37.72 | 90.18 | 85.7 | 16660.5 | identical 128/128 |
| q4_128_c5800 | 128 | 5800 (41) | 41 | 0 | 45.4 | 39.37 | 89.75 | 85.1 | 17337.0 | alt: 65/128 differ, first 61 |

- **128-gen 6144 vs 5632 (40 → 42 slots):** misses **43.24 → 37.72 /tok (−12.8 %)**,
  upload **18779.7 → 16660.5 MB (−11.3 %)**, decode **43.3 → 41.1 ms (−5.1 %)**, hit
  88.74 → 90.18, engine 84.2 → 85.7; **ids identical 128/128**. (41 slots: 39.37 misses,
  17337.0 MB — between the two, alt continuation.)
- **64-gen 6144 vs 5632:** misses **48.08 → 41.89 (−12.9 %)**, upload **11949.3 → 10789.5 MB
  (−9.7 %)**, decode **45.3 → 42.3 ms (−6.6 %)**, hit 87.48 → 89.09, engine 80.1 → 81.5.
- **24-gen 6144 vs 5632:** misses **50.04 → 46.70 (−6.7 %)**, upload **6753.6 → 6452.2 MB
  (−4.5 %)**, decode **46.0 → 44.3 ms (−3.7 %)**, hit 86.97 → 87.84, engine 74.2 → 75.0.
  42-slot pure default: 43.13 misses, 6126.6 MB, 42.6 ms, hit 88.77 / 76.0.
- **Q4 timing note:** r133 is the first clean Q4 A/B — r132's Q4 ms (142–146 "fast",
  646–813 "slow") were IO/co-tenant artifacts, as r132 itself flagged. The deterministic
  gains (misses −6.7…−12.9 %, upload −4.5…−11.3 %) and the clean ms deltas (−3.7…−6.6 %) all
  favor 6144 at every length.
- **Q4 near-tie:** at 41 slots the 64-gen output diverges at token 61; at 42 slots 128-gen is
  identical to 40 slots. Details and coherence in §5.
- **Per-token misses (trace):** Q4 128-gen 5632/40 first8 `[132, 59, 57, 39, 58, 64, 38, 51]`,
  last8 `[34, 15, 11, 19, 9, 7, 10, 13]`; 6144/42 first8 `[116, 57, 51, 37, 52, 61, 35, 51]`,
  last8 `[29, 13, 11, 16, 6, 6, 9, 10]`; 41-slot first8 `[121, 61, 53, 38, 56, 62, 37, 52]`,
  last8 `[12, 15, 16, 13, 18, 29, 21, 41]`. 40→42 improves misses throughout. At 64-gen the
  41-slot flip sits exactly at generated token 61: the baseline token (`Rayleigh`) routes to
  **133 misses**, the alt token (`the`) to **22** (token 62: 95 vs 50) — the alternate
  continuation is the better-cached one, consistent with an FP near-tie (the cheaper route
  wins when the logits are within FP noise), not degradation.
- **24 ids** match r130/r132 baseline `[7281, 11, 10339, 3170, 279, 12884, 374, 537, 6303,
  518, 63819, 476, 42984, 13, 22406, 11, 10339, 3170, 279, 12884, 374, 6303, 304, 279]`.

## 3. `INF_MOE_CACHE_FIT` vs default 6144, and `=0` opt-out

| model / gen | config | slots | fails (slots tried) | dec ms/step | misses/tok | upload MB | hit% | ids |
|---|---|---|---|---|---|---|---|---|
| IQ3 24 | default 6144 (no flag, no env) | 69 | 2 (71,70) | 35.9 | 36.00 | 2333.2 | 88.8 | baseline |
| IQ3 24 | 6144 explicit | 68 | 3 (71,70,69) | 40.3* | 37.43 | 2425.3 | 88.2 | baseline |
| IQ3 24 | `FIT=1` | 69 | 4 (73,72,71,70) | 35.9 | 36.00 | 2333.2 | 88.8 | baseline |
| IQ3 24 | `FIT=0` (no flag) | 69 | 2 (71,70) | 37.5 | 36.00 | 2333.2 | 88.8 | baseline |
| IQ3 24 | `FIT=false` (no flag) | 69 | 2 (71,70) | 35.8 | 36.00 | 2333.2 | 88.8 | baseline |
| IQ3 128 | 6144 | 69 | 2 (71,70) | 31.3 | 15.46 | 4332.1 | 94.4 | baseline |
| IQ3 128 | 6144 | 68 | 3 (71,70,69) | 32.0 | 16.31 | 4557.3 | 94.1 | baseline |
| IQ3 128 | `FIT=1` | 68 | 5 (73,72,71,70,69) | 31.2 | 16.31 | 4557.3 | 94.1 | baseline |
| Q4 24 | 6144 | 41 | 2 (43,42) | 44.3 | 46.70 | 6452.2 | 75.0 | baseline |
| Q4 24 | `FIT=1` | 41 | 3 (44,43,42) | 44.1 | 46.70 | 6452.2 | 75.0 | baseline |
| Q4 24 | `FIT=0` (no flag) | 41 | 2 (43,42) | 44.7 | 46.70 | 6452.2 | 75.0 | baseline |

Log evidence (`iq3_24_fit1.log`): `[moe] cache auto-fit: raising request from 71 to ~73
slots/layer (budget allows ~73, cap = 128/layer)`, then failed attempts at 73 (1.15 GiB), 72
(1.13 GiB), 71 (0.75 GiB), 70 (0.74 GiB), then 69 slots. Q4 (`q4_24_fit1.log`): raises
43→44, fails 44 (1.13 GiB), 43, 42, lands 41. Default 6144 fails only 71,70 (IQ3) / 43,42
(Q4). For 128-gen IQ3 `FIT=1` (`iq3_128_fit1.log`): raises 71→73, fails 73,72,71,70,69 and
lands 68 — **exactly** the same 68-slot state/stats/ids as the 6144_b 68-slot run (which
failed 71,70,69; both printed budget 6.72 GiB). Adjacent `iq3_128_6144` landed 69 slots at
the same printed budget and was strictly better (15.46 vs 16.31 misses, 4332.1 vs 4557.3 MB).
So the 68-vs-69 difference is the dynamic WDDM budget, not auto-fit.

**Auto-fit robustness:** `FIT=1` is functionally safe — never crashed/hung, always respected
the budget, and always ended at the same or (one run) fewer slots than 6144 under the same
budget with 1–3 more failed allocations (IQ3 24/128: 4 vs 2, 5 vs 2/3; Q4 24: 3 vs 2).
Wall evidence at 128-gen: `FIT=1` 15.68 s vs 14.63 s (`6144`, 69 slots) and 14.94 s
(`6144_b`, 68 slots), consistent with r130's +0.4–0.9 s for the longer walk-down; Q4 24-gen
wall is flat (16.21 vs 16.34 s). The budget hint overshoots the true fit by 2–3 slots
(73 vs max 69; 44 vs max 42), matching r132's ~0.25–0.55 GiB overshoot; the walk-down handles
it. **But it gives no benefit once the default is 6144**: 6144 asks 71/43, already above the
real fit in every window observed here (budget 6.66–6.78 GiB; max landing 69/42), so auto-fit's
extra 73/44 can only add failed allocations (and, if the budget dips during the longer
walk-down, can end on fewer slots). Auto-fit also applies to every MoE model (ERNIE,
Qwen35-MoE, …), where it was not validated. `FIT=0`/`false` were verified identical to unset
default (69 slots IQ3 / 41 slots Q4, same stats/ids) — parser unchanged
(`"" | "0" | "off" | "false" | "no"` disables).

**Decision: keep `INF_MOE_CACHE_FIT` opt-in; no `moe.rs` change; 6144 default is the right
setting.** Opt-in is genuinely useful on other GPUs/budgets where a 6144 MiB request would be
below the real fit; on this 8 GB card with 6144 default it is redundant overhead.

## 4. Default wiring, help text, no-flag runs

- **CLI:** `crates/inferdna2-cli/src/main.rs`: `ModelFlags::default().expert_cache_mib = 6144`
  (line 251; was 5632), parsed at `--expert-cache-mib` (line 307), copied in `to_opts()` (279).
  Help text (lines 91–94):
  `--expert-cache-mib <n>  MoE expert VRAM cache budget in MiB (default 6144; auto-capped to
  fit VRAM)` / `(auto-reduced to fit the VRAM budget; minimum ~1130 MiB; env
  INF_MOE_CACHE_FIT=1 raises the request to the current VRAM-budget fit)` / `6144 -> 69-70
  slots/layer on Qwen3-30B IQ3_XXS, 41 slots on Q4_K_M (auto-capped)`.
  Verified with `target\release\inferdna2.exe --help`.
- **Serve:** `crates/inferdna2-serve/src/session.rs`: `ServeOptions::default()
  expert_cache_mib: 6144` (line 111; doc line 61 "expert cache 6144 MiB"), copied to
  `ModelConfigOpts.expert_cache_mib` (1091). Not edited by me; read-only check at HEAD.
- **No-flag run A (`iq3_default_24`):** no `--expert-cache-mib`, no env → trace meta
  `"expert_cache_mib":6144`, `"slots_per_layer":69`, 36.00 misses/tok, 2333.2 MB, 88.8 % hit,
  24 ids = baseline.
- **No-flag run B (`q4_default_24`):** no flag, no env → trace meta `"expert_cache_mib":6144`,
  `"slots_per_layer":42` (budget 6.76, one failed alloc at 43), 43.13 misses/tok, 6126.6 MB,
  76.0 % hit, 24 ids = baseline. (Default lands 41 or 42 depending on the dynamic budget;
  both are 6144 requests and both match 24-gen baseline.)
- **No-flag + `FIT=0` run C (`q4_24_default_fit0`):** 41 slots, 46.70 misses, 6452.2 MB,
  identical ids to explicit 6144.
- **No-flag + `FIT=false` (`iq3_24_fitfalse`):** 69 slots, 36.00 misses, 2333.2 MB, identical
  ids. `FIT=0`/`false` opt-out confirmed.

## 5. Near-tie verdict

**What was compared.** All r133 runs against each model/prompt's 5632 (40/65-slot) baseline.
A "flip" = id difference at a position; same-layout repeats are deterministic (no run-to-run
variance within a layout).

| prompt / model / gen | layout | run(s) | vs 5632 baseline | first diff | differing positions | text at the tie |
|---|---|---|---|---|---|---|
| IQ3 p1 24-gen | 65, 68, 69, fit(69/68) | 6 | **identical 24/24** | — | 0 | — |
| IQ3 p1 64-gen | 65, 69 | 2 | **identical 64/64** | — | 0 | — |
| IQ3 p1 128-gen | 65 baseline; 69 (6144); 68 (6144_b, fit) | 4 | **identical 128/128** (also = r130 base128) | — | 0 | — |
| Q4 p1 24-gen | 40 baseline; 41 (6144×3, fit); 42 (default) | 5 | **identical 24/24** | — | 0 | — |
| Q4 p1 64-gen | 40 baseline; 41 (6144×2, c5800×2, c6000) | 7 | 40 = baseline 2/2; **41 flips** 5/5 | **61** | 3 (61–63) | `…blue due to Rayleigh scattering` → `…blue due to the scattering of` |
| Q4 p1 128-gen | 40 baseline; 41 (c5800); 42 (6144) | 3 | 42: **identical 128/128**; **41 flips** | **61** | 65 (61–119, 122–127) | `Rayleigh scattering, here are three simple experiments:` → `the scattering of shorter wavelengths of sunlight, here are three simple experiments:` (and experiment 1 reworded) |
| IQ3 p2 128-gen | 65 baseline ×2; 67 (6144, c5800); 68 (c5900, c6000) | 6 | 65 = baseline 2/2; **67 flips** 2/2; **68 flips** 2/2 | 67: **124**; 68: **36** | 67: 2 (124–125); 68: 21 (36, 108–127) | 67: `For each of these` → `The squares of these`; 68: `Your function should be named…` → `The function should be named…`, and `For each of these` → `The first thing that comes to mind…` |
| Q4 p2 (ice floats) | not run (GPU lock contended, then halt) | — | — | — | — | — |

**Totals for r133 (33 completed runs; Q4 prompt 2 not run):**
- **24-gen: 11/11 runs identical** to their model baseline (IQ3 6/6, Q4 5/5) — 0 flipped tokens.
- **64-gen: 9 runs** — IQ3 2/2 identical; Q4 2/2 at 40 slots identical, 5/5 at 41 slots flip
  at 61–63.
- **128-gen: 13 runs** — identical to baseline: IQ3 p1 4/4 (0 flipped); IQ3 p2 2/6 (the two
  65-slot runs; 2/2 at 67 flip 2 tokens; 2/2 at 68 flip 21 tokens); Q4 p1 2/3 (40 and 42
  identical; 41 flips 65 tokens). So 8/13 runs identical, 5/13 flipped, for the layouts
  exercised; **every flip is layout-deterministic and repeated identically** (41-slot Q4:
  5 runs; 67-slot IQ3: 2 runs; 68-slot IQ3: 2 runs), and **every flip has a coherent
  continuation on both sides**.
- **r130 history** (for context): 38/43 128-gen runs matched the baseline; the 5 flips were at
  70-slot non-default `INF_MOE_PROTECT`/`INF_MOE_PRELOAD` configs and 61-slot `--expert-cache-mib
  5250` (token 102). r133 adds flips at 41, 67 and 68 slots (tokens 36/61/124), i.e. the
  phenomenon is not limited to extreme layouts or to late tokens.

**Why:** the cache slot layout changes which experts are grouped together in the grouped
prefill and the order their outputs are accumulated → tiny FP logit differences → on prompts
with a near-tie argmax, the top-1 token can flip. Same layout → same accumulation order → same
ids (verified: every repeat). Different slot count → different order → may flip. In r133 the
6144 default lands on 67/68/69 (IQ3) or 41/42 (Q4) depending on the dynamic WDDM budget, so
the default is **not guaranteed bit-identical to 5632 on long greedy runs**:
- Canonical r126 prompt: IQ3 128-gen matched at every landing (65/68/69); Q4 128-gen matched
  at 42, but the common 41-slot landing flips Q4 at token 61 (3 tokens at 64-gen, 65 positions
  at 128-gen);
- IQ3 second prompt: 67-slot landing flips at 124 (2 tokens); 68-slot landing flips from 36
  (21 tokens); only 65 (and untested 69) matched.
This is FP near-tie sensitivity, not cache corruption: outputs are deterministic per layout,
grammatical/coherent, 24-gen always matches, and deterministic miss/upload/hit follow slot
count monotonically (41-slot Q4 actually has fewer misses than 40-slot: 39.37 vs 43.24 at
128-gen — the alt output is the "better-cached" path).

**Recommendation:** keep 6144 default. If a workflow needs long greedy output identical to
the old 5632 default, pass `--expert-cache-mib 5632` (65/40 slots; matched the baseline on
every r133 prompt/length); note any non-default layout can hit its own near-tie on some
prompt. No mitigation implemented (not in scope); an optional future knob would be logging
the top-2 logit margin at each step to flag near-ties, or pinning slots per prompt — neither
is needed for correctness.

## 6. Other prompt sanity

**IQ3_XXS prompt 2, 128-gen slot sweep** (27-token prompt; 128 ids; 127 decode steps):

| label | cache | slots/layer | fails | dec ms/step | dec misses/tok | dec hit% | engine hit% | upload MB | ids |
|---|---|---|---|---|---|---|---|---|---|
| iq3_p2_128_5632 | 5632 | 65 | 0 | 37.3 / 40.6 (2 runs) | 40.18 | 89.54 | 87.2 | 10198.8 | baseline |
| iq3_p2_128_6144 | 6144 | 67 | 4 (71,70,69,68) | 36.4 | 37.43 | 90.25 | 88.0 | 9516.1 | alt: 124–125 |
| iq3_p2_128_c5800 | 5800 (67) | 67 | 0 | 57.9* | 37.43 | 90.25 | 88.0 | 9516.1 | alt: identical to 6144 |
| iq3_p2_128_c5900 | 5900 (68) | 68 | 0 | 36.6 | 34.43 | 90.84 | 88.7 | 8822.3 | alt: 21 positions, first 36 |
| iq3_p2_128_c6000 | 6000 (69→68) | 68 | 1 (69) | 36.6 | 34.43 | 90.84 | 88.7 | 8822.3 | alt: identical to c5900 |

Same cache benefit on a different prompt: 40.18 → 37.43 (67) → 34.43 (68) misses/tok,
10198.8 → 9516.1 → 8822.3 MB upload, hit 87.2 → 88.0 → 88.7. Near-tie behavior per layout as
in §5: 65 pure baseline (2/2), 67 deterministic alt at 124–125 (2/2), 68 deterministic alt
from 36 (2/2).

**Q4_K_M prompt 2 (ice floats), 64/128-gen, 5632 vs 6144 vs 41-slot: not run.**
The optional Q4 second-prompt batch (`batch_q4p2.json`, then `batch_final.json` with an extra
IQ3 p2 69-slot retry) was queued twice under `gpu_lock.py 900` (20:02 and 20:18), but the GPU
lock was held almost continuously by other agents' r133 runs (Qwen4 4096/2058 QSA A/B via
`r133_ab.py`, Muse A/B, Qwen35-MTP benches, serve live) and the batches never acquired it;
the 20:25 halt order then ended the queue. `batch_final.log` is empty and there are no
`q4_p2*` artifacts; **no Q4 prompt-2 ids/metrics are claimed.** Other-prompt sanity is covered
by the IQ3 prompt-2 slot sweep above; Q4 near-tie behavior is characterized on prompt 1 at
40/41/42 slots. The one open check is whether IQ3 prompt 2 at 69 slots (only 65/67/68 were
landed there) matches the 65-slot baseline; it is not claimed either way.

## 7. Tests / build

- **No source files changed** this round: `git diff` for `crates/inferdna2-engine/src/moe.rs`,
  `crates/inferdna2-cli/src/main.rs` and the HEAD versions of `session.rs` is empty relative to
  `6eb92ae`; no code edit was justified (6144 default stands; auto-fit stays opt-in).
  Therefore no rebuild and no `cargo test --release --workspace` were run, per the task's
  "tests/build if code changed". The binary used for all 33 runs is the r132 build of clean
  HEAD `6eb92ae` (`target\release\inferdna2.exe`, 10,183,680 B, 15:19:30), verified by its
  `--help` text and by the trace meta (`expert_cache_mib:6144`, slots as logged).
- The shared working tree currently carries other agents' uncommitted WIP
  (`muse_cpu.rs`, `muse_dflash.rs`, `muse_gpu.rs`, `qwen35moe.rs`, `json_grammar.rs`,
  `server.rs`, `session.rs`, new `shaders/muse_*`); none of it is in the binary or used by
  the Qwen3 CLI runs. I did not rebuild so as not to mix their WIP into this binary.
- All 33 completed runs returned rc=0; no crash, no allocation dead-end, no timeout; the GPU
  was held only for each batch and released; no unrelated PIDs touched. The optional
  `batch_final.json` queue was halted before starting (see §6).

## 8. Artifacts (`tools/ref/scan_work/r133_qwen3/`)

- Runner/analysis: `run_cfg.py` (single run; parses `[moe]`/perf lines + trace + trace meta;
  appends `results.jsonl`), `batch.py`, `batch_iq3.json`, `batch_q4.json`, `batch_extra.json`,
  `batch_neartie.json`, `batch_p2.json`, `batch_q4p2.json`/`batch_final.json` (queued, not
  run), `summarize.py` (tables + id equality), `analyze.py` (verdict numbers), `per_token.py`
  (per-token decode miss series), `verify.py` (id/determinism checks quoted in §5),
  `help_snapshot.txt` (`--help` output used in §4).
- Per-run artifacts: `<label>.log` (stderr: preload/alloc/expert-cache/hit lines),
  `<label>.out` (text + `generated ids`), `<label>.trace.jsonl` (route trace; meta line +
  `kind=prefill/decode` hit flags). `results.jsonl` = one JSON record per run; `summary_all.txt`
  = generated table + id groups.
- Batch logs: `batch_iq3.log`, `batch_q4.log`, `batch_extra.log`, `batch_neartie.log`,
  `batch_p2.log`; `batch_q4p2.log` (empty), `batch_final.log` (empty; halted before start).
- References: `tools/ref/scan_work/r132_cache_report.md` (r132), `tools/ref/scan_work/tune13/`
  (r130 sweep + `base128_3.out`), `tools/ref/prefetch_replay.md` (r126–r129 prefetch).
