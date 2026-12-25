# r134 — Qwen35-MoE MTP: opt-in batched verify with k adaptation/reset + cheap catch-up (task-34)

Date: 2026-12-26 (round 134). Base: HEAD `9936388` in isolated worktree
`tools/ref/scan_work/r134_q35_wt` (target `tools/ref/scan_work/r134_q35_target`); main tree untouched.
Model: `S:\qwen4\Cyber-Tiel-Coder-35B-A3B-MTP-UD-IQ3_XXS.gguf` (12.67 GiB, 40 layers, 8/256 experts, vocab 248320).
GPU: AMD Radeon RX 6600M, exclusive GPU-lock window (Muse/serving finished; `gpu_lock.py 900` around every run).
Binary: `tools/ref/scan_work/r134_q35_target/release/inferdna2.exe` (release, exit 0; measurement build also
carries a 3-line `INF_BENCH_IDS` eprintln in `main.rs`, reverted before the saved patch).
Patch: **`tools/ref/scan_work/r134_q35mtp/r134_qwen35_mtp_batch.patch`** (44 032 B, UTF-8, `git diff` against
9936388; touches only `crates/inferdna2-engine/src/qwen35moe.rs` (+648/-?) and
`crates/inferdna2-serve/src/session.rs` (+76/-?); verified with `git apply --check` on a clean 9936388 worktree:
exit 0).

## TL;DR / verdict

- **Batched MTP verify (`INF_Q35MOE_MTP_BATCH=1`) is NOT a net win → keep default sequential, opt-in patch saved
  (not landed).** Same-window ABBA at 74-slot cache / MTP experts resident, decode ms/tok:
  P1 **+3.7 % slower** (1575 vs 1519 ms), P2 **+22.7 % slower** (2682 vs 2185 ms), P3 **−7.1 % faster**
  (1703 vs 1834 ms); aggregate 5960 vs 5538 ms = **+7.6 % slower** than sequential MTP.
- **Both MTP modes are still slower than `--spec off` on all 3 prompts** in the clean exclusive-GPU window
  (off 33.7 / 31.8 / 36.2 ms/tok vs seq MTP 47.3 / 67.4 / 54.1 and batch MTP 49.2 / 83.9 / 53.2 ms/tok).
  r133's `before_off` P1/P2 (60.7/70.3 ms/tok) were measured under co-tenant load; a direct r133 off run
  (`r133_q35_p1_off.log`) was already 35.1 ms/tok, matching our clean-window off (33.7).
- **What did win (and is in the patch, benefiting the default sequential MTP too):**
  per-prompt `spec_k_cur` reset + rejection shrink (drafted tokens P2 76→32, P3 45→30, acceptance 28.9→68.8 %
  and 62.2→90.0 %), cheap MTP catch-up (skip redundant `j=0`; `keep-1` forwards, 0 when `keep==1`), and
  resident MTP Q3_K experts in VRAM (330 MiB; draft mean P1 13.8 vs 25.7 ms, P3 18.0 vs 31.5 ms; seq MTP
  −11.4 / −9.4 / −7.4 % decode). Versus r133 (same 3072/74-slot-resident-off comparison is in §C; r133 seq
  P2/P3 were never measured): seq MTP P1 1892→1519 ms (59.1→47.5 ms/tok); batched k=4 P1 1893→1575 ms
  (59.2→49.2), P2 3939→2682 ms at the same 4-draft seed (123.1→83.8; r133 had k=8 momentum, 76 drafted
  vs 32 now), P3 2506→1703 ms (78.3→53.2).
- **Correctness: exact.** Greedy text + token ids of `off`, `seq` and `batch` are identical to each other and
  to the r133 `--spec off` ids on P1/P2/P3 at 32-gen in all 14 runs (86- and 3072-slot windows, resident on/off,
  both ABBA orders): `parity_r134.py` → `ALL PARITY OK`. Ignored test
  `qwen35moe_mtp_batched_verify_matches_sequential` PASSED: rollback keep=2, full-accept keep=5, zero-keep:
  target argmax + next MTP draft identical to token-by-token replay, `max|dlogit| ≤ 0.00001`.
- **Default-cache caveat:** at the default 86-slot cache, resident MTP (330 MiB) leaves too little VRAM for the
  batched path's 84 MiB device-side rollback backups, so `ensure_verify_bak()` fails and logs
  `batched verify rollback backups unavailable; using sequential verify` on every step → batched ON silently
  degrades to sequential (measured at 86 slots: batch 1531/2167/1748 ms = sequential 1510/2155/1732 ms + ~1.5 %
  failed-alloc overhead). Batched verify was therefore measured in a **74-slot window with
  `INF_Q35MOE_CACHE_MB=3072`**, where backups fit and every step uses the batched path; `INF_Q35MOE_MTP_RESIDENT=0`
  also frees the 330 MiB (staging MTP; measured in the attribution runs).

## What changed (patch contents)

`crates/inferdna2-engine/src/qwen35moe.rs` (r133 batched verify, reworked):
1. **Gating:** batched verify only if `INF_Q35MOE_MTP_BATCH` is set and `!= "0"`; unset/`=0` = sequential
   token-by-token verify (default); `INF_Q35MOE_MTP_SEQ=1` forces sequential even with batch on.
   Dropped the r133 "batched by default / `INF_Q35MOE_MTP_SEQ` restore" semantics. HEAD's rollback-position
   fix (`self.pos = vs.base`) is kept as-is; the r133 patch hunk that duplicated it was dropped.
2. **Batched verify machinery (from r133):** `BatchOut` {None, Last, Norm, All}, per-row logits buffer
   (`blogits[_host]` + `set_lm_b`), `MoeVerify.batched`, device GDN backups (`conv_bak`/`delta_bak`),
   `forward_batch_chunk_mode(All)` for the draft block; rollback = restore backups + one `BatchOut::Norm` replay
   chunk; full acceptance skips replay and uses the verify batch's normalized rows.
3. **Cheaper catch-up (new in r134):** `mtp_catchup` no longer re-runs the MTP block at `base`: `mtp_draft_first`
   already wrote position `base` with the same pre-verify pending (target hidden at `base-1`, saved in
   `pending_save`) and the same first token (`drafts[0]` = target's greedy token, always accepted first).
   Catch-up rewrites only `base+1 .. base+keep` with `batch.bxn[j-1]` → `keep-1` MTP forwards, **0 when
   `keep == 1`**; `keep == 0` just restores `pending_save`. Measured catch-up mean: 3.7 ms (P1), 2.1 ms (P2),
   3.5 ms (P3) resident-on vs 12.5 / 8.3 / 18.4 ms resident-off.
4. **Resident MTP experts (new in r134):** all 256 Q3_K `blk.40` experts packed once into a contiguous
   `256 × exp_stride` VRAM slab (330 MiB) and indexed by expert id in `mtp_forward` (no per-forward 10.8 MiB
   host→device staging); `INF_Q35MOE_MTP_RESIDENT=0` or allocation/upload failure falls back to the r132
   per-draft staging path. Benefits seq and batch MTP equally (draft and catch-up are MTP forwards).
5. **Debug:** `INF_Q35MOE_MTP_DEBUG=1` prints `[mtp-batch] verify base m save_bak_ms batch_ms` and
   `[mtp-batch] set_pos base keep rollback replay_ms catchup_ms`.
6. **Ignored test** (one engine load): `mtp_batched_verify_tests::qwen35moe_mtp_batched_verify_matches_sequential`
   enables `INF_Q35MOE_MTP_BATCH=1`, asserts `conv_bak.is_some()` (proves the batched path was taken), and
   checks rollback keep=2, full-accept keep=5 and zero-keep=0 against token-by-token replay.

`crates/inferdna2-serve/src/session.rs`:
1. `adapt_spec_k(cur, drafted, accepted, cap)`: grow +1 on full acceptance, shrink to `max(1, accepted)` on
   rejection, clamp to `1..=cap`; unit test
   `spec_tests::adapt_spec_k_grows_on_full_accept_and_shrinks_on_rejection` (passes).
   MTP now uses the same rule (r133 kept block length on rejection). For MTP `spec_k_cur` counts the MTP drafts
   after the target's greedy token, so next block = `accepted + 1` (min 2 tokens; greedy MTP always accepts
   `drafts[0]`).
2. Per-prompt reset: `spec_k_cur = spec_k` in `Session::reset()`, `reset_state()`, and the
   `generate_with_logprobs` fresh-prompt branch (`reuse == 0`). Fixes the r133 bench momentum bug where P2/P3
   inherited P1's k=8 (P2 drafted 76 tokens at B=9 vs 32 now).
3. `INF_BENCH_IDS` (measurement only) was added to `inferdna2-cli/src/main.rs` to eprintln generated ids from
   `bench`; **not part of the patch** (reverted before `git diff`).

## Method

- `bench_ab.ps1`: 3 prompts (P1 `The capital of France is`, P2 `Once upon a time, in a small village by the sea,`,
  P3 `Write a Python function that returns the sum of two integers.`), `--max-new 32 --runs 1 --json`,
  `INF_SPEC_DEBUG=1 INF_Q35MOE_MTP_DEBUG=1 INF_BENCH_IDS=1`; each invocation loads the model fresh and is wrapped
  in `python tools/ref/scan_work/gpu_lock.py 900 -- <exe> bench <model> ...`.
- Same-window interleaved ABBA: `off1, seq1, batch1, batch2, seq2, off2` (runs at 23:52–23:54 for the 86-slot
  default window and 23:56–23:57 for the 3072-slot window; each invocation 15–20 s once page cache was warm).
- `off` = `--spec off`; `seq` = `--spec mtp` (batched verify unset); `batch` = `--spec mtp` +
  `INF_Q35MOE_MTP_BATCH=1`. `--spec-k` default 4 (block = k+1 = 5 at each prompt start after reset).
- `analyze_r134.py` / `steps_r134.py`: JSON + `[spec-debug]`/`[mtp-batch]`/`[bench-ids]` parsers.
  `parity_r134.py`: text/ids parity across all runs and vs `r133_q35_p{1,2,3}_off.log` ids.

## Results

### A. Valid batched window — 3072 MiB cache (74 slots), MTP experts resident ON (`c3072_*`)

End-to-end decode (32 gen; mean of the two interleaved runs; prefill ~300/485/457 ms for off/seq/batch):

| Config | P1 decode | P2 decode | P3 decode | drafted / accepted (P1,P2,P3) | prefill ms |
|---|---|---|---|---|---|
| `--spec off` | **1055 ms / 34.0 ms/tok** | **1011 ms / 32.6** | **1172 ms / 37.8** | – | 305 / 357 / 346 |
| `--spec mtp` seq (default) | 1519 / 47.5 | 2185 / 68.3 | 1834 / 57.3 | 30/27, 32/22, 30/27 | 301 / 485 / 455 |
| `--spec mtp` + BATCH=1 | 1575 / 49.2 | 2682 / 83.8 | 1703 / 53.2 | 30/27, 32/22, 30/27 | 296 / 486 / 457 |
| BATCH vs seq | **+3.7 %** (1574.5 vs 1518.5) | **+22.7 %** (2682 vs 2185.5) | **−7.1 %** (1703 vs 1834.5) | same drafts/accepts | – |

Batch step shapes (identical for seq and batch): P1 blocks `[5,3,4,5,6,7]` r `[2,3,4,5,6,7]`;
P2 blocks `[5,5,4,3,2,2,3,4,4]` r `[4,3,2,1,1,2,3,3,3]`; P3 blocks `[5,6,7,6,6]` r `[5,6,5,5,6]`.
So batch/small-k adaptation is doing what it should: P2 acceptance 68.8 % (r133 28.9 % with k=8 momentum),
P3 90.0 % (r133 62.2 %).

Batch internals (`c3072_batch1`; `batch_ms` = batched target forward incl. head for all rows; `save_bak` ≈ 1.0 ms/step;
`catchup` = cheap MTP catch-up after verify; `replay` = rollback replay chunk):

| step | B / r | seq verify ms | batch batch_ms | replay (batch, keep) | catchup ms |
|---|---|---|---|---|---|
| P1 b5 | 5 / 2 | 248.5 | 241.8 | 106.1 (keep=2) | 1.0 |
| P1 b8 | 3 / 3 | 116.8 | 152.6 | 0 (full) | 2.2 |
| P1 b12 | 4 / 4 | 154.9 | 172.0 | 0 | 3.2 |
| P1 b17 | 5 / 5 | 192.0 | 191.1 | 0 | 4.2 |
| P1 b23 | 6 / 6 | 221.5 | 206.5 | 0 | 5.1 |
| P1 b30 | 7 / 7 | 259.2 | 221.7 | 0 | 6.1 |
| P2 b13 | 5 / 4 | 189.8 | 188.3 | 117.7 (keep=4) | 3.0 |
| P2 b18 | 5 / 3 | 212.8 | 209.3 | 112.5 (keep=3) | 2.0 |
| P2 b22 | 4 / 2 | 151.4 | 164.4 | 105.4 (keep=2) | 1.0 |
| P2 b25 | 3 / 1 | 120.2 | 154.8 | 99.4 (keep=1) | 0.1 |
| P2 b27 | 2 / 1 | 82.6 | 137.3 | 99.5 (keep=1) | 0.1 |
| P2 b29 | 2 / 2 | 82.4 | 136.8 | 0 (full) | 1.3 |
| P2 b32 | 3 / 3 | 126.0 | 164.7 | 0 | 2.2 |
| P2 b36 | 4 / 3 | 154.1 | 171.4 | 112.0 (keep=3) | 2.0 |
| P2 b40 | 4 / 3 | 145.0 | 163.0 | 111.9 (keep=3) | 2.0 |
| P3 b12 | 5 / 5 | 218.4 | 215.7 | 0 | 4.1 |
| P3 b18 | 6 / 6 | 265.6 | 246.3 | 0 | 5.2 |
| P3 b25 | 7 / 5 | 289.5 | 251.6 | 127.9 (keep=5) | 4.1 |
| P3 b31 | 6 / 5 | 259.1 | 235.0 | 125.3 (keep=5) | 4.3 |
| P3 b37 | 6 / 6 | 249.1 | 230.0 | 0 | 5.3 |

**Why batched loses / wins (crossovers measured here):**
- **Batched target verify only wins for blocks ≳ 6 tokens**: m=6 −14 to −19 ms; m=7 −37 ms; m=5 ≈ tie;
  m=4 +13…+17 ms; m=3 +35…+36 ms; m=2 +54…+55 ms slower than token-by-token (which benefits from the
  resident-MTP-cheap per-token loop and the expert LRU cache). P3's full-accept long blocks (m=6,7) drive its
  −7.1 % win; P1's early small blocks (m=3,4) and P2's short blocks (m=2..5) lose.
- **Rollback replay:** batched replay chunk is ~flat 99 ms (keep=1) → 118 ms (keep=4) → 128 ms (keep=5);
  token replay costs ~30–40 ms/token on these prompts (P1/P3) → batch replay only wins for **keep ≥ 4**.
  P2 has 8 rollbacks with keep 1–4: batch replay sum 886 ms vs token replay ≈ 8×35–40×keep, plus batch
  verify overhead at m=2..5 → P2's +497 ms.
- **Catch-up is no longer the problem:** cheap catch-up + resident experts = 0.1–6.1 ms/step
  (3.7 / 2.1 / 3.5 ms mean), vs 12.5 / 8.3 / 18.4 ms mean with resident off (staging path).
- **Adaptation/reset itself is a win for both modes:** vs r133 k=4 batched-with-momentum
  (P1 1893 ms/59.2 ms/tok, P2 3939/123.1, P3 2506/78.3): r134 batch = 1575/49.2, 2682/83.8, 1703/53.2
  (−17 %, −32 %, −32 %). But the clean-window `--spec off` is only 34–38 ms/tok, so MTP still loses to off
  on every prompt (1.45–2.65× decode).

### B. Default 86-slot window (`off1,seq1,batch1,batch2,seq2,off2`; resident ON) — batch falls back

| Config | P1 | P2 | P3 |
|---|---|---|---|
| off | 1046 / 33.7 ms/tok | 987 / 31.8 | 1120 / 36.2 |
| seq MTP | 1510 / 47.3 | 2155 / 67.4 | 1732 / 54.1 |
| BATCH=1 (fallback → sequential) | 1531 / 47.9 | 2167 / 67.7 | 1748 / 54.6 |

Every `batch` run logged `batched verify rollback backups unavailable; using sequential verify` 20× (once per
verify); the +1.5 % is the failed 84 MiB allocation attempt per step. Resident MTP fits at 86 slots
(330 MiB), but 330 + 84 MiB exceeds the remaining headroom on this 8 GB card; r133's batched verify had fit at
86 slots only because it had no resident MTP slab.
→ For the opt-in batched path, either `INF_Q35MOE_CACHE_MB=3072` (measured above) or
`INF_Q35MOE_MTP_RESIDENT=0` is required at the default cache. Not fixed in the saved patch
(suggested fix if ever revisited: reserve `ensure_verify_bak()` before the resident slab in `enable_mtp` when
`INF_Q35MOE_MTP_BATCH=1`, and/or skip resident if free VRAM < slab + 128 MiB).

### C. Attribution — resident MTP off (`INF_Q35MOE_MTP_RESIDENT=0`, 3072 cache; `nr_*`)

| Config | P1 | P2 | P3 | draft mean P1/P2/P3 |
|---|---|---|---|---|
| seq, resident ON (`c3072_seq`) | 1519 / 47.5 | 2185 / 68.3 | 1834 / 57.3 | 13.8 / 9.3 / 18.0 |
| seq, resident OFF (`nr_seqnr1`) | 1715 / 53.6 | 2411 / 75.4 | 1981 / 61.9 | 25.7 / 17.0 / 31.5 |
| batch, resident ON (`c3072_batch`) | 1575 / 49.2 | 2682 / 83.8 | 1703 / 53.2 | 13.9 / 9.4 / 17.4 |
| batch, resident OFF (`nr_batchnr1`) | 1703 / 53.2 | 2787 / 87.1 | 1834 / 57.3 | 25.3 / 18.5 / 31.7 |

Resident MTP saves 7–11 % decode for seq and 4–8 % for batch; verify times are unchanged (target path only);
batch verify still beats seq on P1 (1703 vs 1715, −0.7 %) and P3 (1834 vs 1981, −7.4 %) and loses on P2
(2787 vs 2411, +15.6 %) with resident off — same crossover pattern. Draft means show the staging cost
(≈10–14 ms per MTP forward vs ≈2.5–3 ms resident); catch-up sums resident-off: 87/75/92 ms vs 26/23/28 ms on.

## Correctness

- `parity_r134.py` on all 14 completed bench runs (`off1,seq1,batch1,batch2,seq2,off2`, `c3072_*`,
  `nr_seqnr1`, `nr_batchnr1`): text + 32-token ids **identical** across off/seq/batch and equal to the r133
  `--spec off` ids in every run → `ALL PARITY OK`. This includes real rollbacks in every batch run
  (P1 keep=2; P2 keep=4,3,2,1,1; P3 keep=5,5) and full-accept steps (P1 keep=5,6,7; P2 keep=2,3; P3 keep=5,6), so
  batched rollback/replay/catch-up/keep=1/zero-catch-up paths are covered by end-to-end greedy identity.
- Ignored test (`INF_Q35MOE_ARENA=0 INF_Q35MOE_CACHE_MB=3072`, worktree test binary under `gpu_lock.py`):
  ```
  [mtp-batched-verify] rollback:    keep=2 target argmax 279 vs 279,   max|dlogit|=0.00001, mtp draft 804 vs 804
  [mtp-batched-verify] full-accept: keep=5 target argmax 11751 vs 11751, max|dlogit|=0.00001, mtp draft 264 vs 264
  [mtp-batched-verify] zero-keep:   keep=0 target argmax 11751 vs 11751, max|dlogit|=0.00000, mtp draft 11751 vs 11751
  test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 87 filtered out; finished in 97.70s
  ```
  (Asserted `conv_bak.is_some()`; log shows `MTP experts resident in VRAM: 330.0 MiB` and no fallback warning.)
- Unit test: `cargo test --release -p inferdna2-serve --lib adapt_spec_k` → 1 passed.
- Builds: `cargo build --release -p inferdna2-cli` exit 0 (worktree, `INF_GLSLANG=...`, target
  `r134_q35_target`); `cargo test --release -p inferdna2-engine --lib --no-run` exit 0.
  Note: `gpu_lock.py` forces `cwd=S:\work\inf`, so `gpu_lock ... cargo test` compiles/runs the **main tree**;
  the ignored test was therefore run from the rebuilt worktree test binary by absolute path
  (`...\r134_q35_target\release\build\inferdna2-engine\3063d16586ab67e8\out\inferdna2_engine-3063d16586ab67e8.exe`).
- Not run: full `cargo test --release --workspace` (main tree carries concurrent r134 edits; out of scope for the
  isolated worktree).

## Verdict / recommendation

1. **Do not enable batched MTP verify by default; keep sequential MTP default (as in HEAD).** The opt-in patch
   is saved at `tools/ref/scan_work/r134_q35mtp/r134_qwen35_mtp_batch.patch` for a future round.
2. Batched verify's only measured win is on long, fully-accepted blocks (P3 −7.1 %; m≥6 verify −14…−37 ms per
   block). Its losses are structural for short blocks/replays: batched verify m=2 is +55 ms, and batched
   rollback replay is ~99 ms even for keep=1 vs ~36 ms for a token replay. A hybrid gate
   (`batch only if drafts.len() >= 6`, token replay for `keep <= 2`) would make batched ≥ sequential on these
   prompts (P1/P3 small wins, P2 ≈ tie, no loss), but P2 would remain unimproved; not landed/measured as a
   separate round.
3. **MTP itself is still not a win over `--spec off` on this model in a clean GPU window** (off 32–38 ms/tok,
   seq MTP 47–68 ms/tok). r133's P1/P2 "before_off" numbers were contended; P3 already lost. Any future MTP
   round should be judged against off in the same exclusive window.
4. If anything from this round is landed independently, the non-batched pieces are the clear wins for the
   default sequential MTP: per-prompt `spec_k_cur` reset + rejection shrink, cheap catch-up (though it only
   applies to the batched path; the sequential path's catch-up is inside `forward_token`), and resident MTP
   experts (−7…−11 % seq MTP decode; 330 MiB VRAM, with staging fallback; fits at the default 86-slot cache).
   The ignored test (rollback keep=2 / full-accept / zero-keep) is worth keeping if the batched path is kept.

## Artifacts (`tools/ref/scan_work/r134_q35mtp/`)

- `r134_qwen35_mtp_batch.patch` — final patch vs 9936388 (only `qwen35moe.rs` + `session.rs`; applies cleanly).
- `bench_ab.ps1` (ABBA runner; kinds off/seq/batch/seqnr/batchnr/seqk8/batchk8), `analyze_r134.py`,
  `steps_r134.py`, `parity_r134.py`.
- Raw runs: `off1_off1`, `seq1_seq1`, `batch1_batch1`, `batch2_batch2`, `seq2_seq2`, `off2_off2` (86-slot window);
  `c3072_off1`, `c3072_seq1`, `c3072_batch1`, `c3072_batch2`, `c3072_seq2`, `c3072_off2` (3072-slot batched window);
  `nr_seqnr1`, `nr_batchnr1` (resident-off attribution); each `.json` (UTF-16 from PowerShell redirect) + `.err`.
- `test_ignored.log`, `test_serve_adapt.log`, `test_engine_build*.log`, `build_cli*.log`.
- Worktree: `tools/ref/scan_work/r134_q35_wt` (HEAD 9936388 + patch; main tree untouched by this task).
