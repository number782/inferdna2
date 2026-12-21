### 2.49 Round 45: periodic prefix snapshots + best-snapshot `<= LCP` reuse

**Motivation.** Hybrid snapshot reuse previously restored only a snapshot at an
exact position matching the common prefix (end-of-generation, post-prefill,
assistant header). Completions/branches that share a prefix but diverge between
those points (e.g. two prompts sharing the first 40 tokens of a 54-token prompt)
still reset to position 0 and re-prefilled everything.

**What landed (`Session::generate`).**
- **Best snapshot at or before the LCP**: candidate selection now sorts all
  retained snapshots (`end`, `prefill`, prefix snapshots) by position descending
  and restores the greatest position `p` with `0 < p <= lcp(prompt, kv_tokens)`
  (an exact-LCP match wins naturally; `p == prompt.len()` still requires stored
  logits). The remainder `prompt[p..]` (shared prefix tail + new suffix) is
  prefilled from the restored state. Snapshots at the same position keep the
  previous priority (end, prefill, boundary/periodic).
- **Periodic snapshot points**: during suffix prefill, snapshot points are
  assistant-header ends (`assistant_header_ends`) **plus** every
  `INF_SNAP_STRIDE` tokens (default 16; `0` disables periodic points). Points
  are filtered to `reuse < p < prompt.len()`. Headers are prioritized (up to
  `INF_SNAP_KEEP`); remaining slots are filled with periodic points spread
  evenly over the suffix (`pick_spread`); points are sorted/deduped and at most
  `INF_SNAP_KEEP` (default 8, clamped 1..=16) are captured. Existing prefix
  snapshots `<= reuse` are retained and merged with the new ones (dedup by
  position, keep the latest `keep`).
- Snapshot capture cost is paid during the first prefill (each capture ~24 ms
  dense / ~35 ms qwen35moe); later branch requests restore and prefill only the
  suffix after the chosen snapshot. Periodic capture can be disabled with
  `INF_SNAP_STRIDE=0`; `INF_SNAP_KEEP` bounds host snapshot memory (up to
  `keep + 2` snapshots/session; ~70 MiB each dense, ~95 MiB qwen35moe at short
  contexts).

**Validation (`inferdna2 serve`, greedy `/v1/completions`, ctx 512, token-id
prompts: `A` = 54-token p2 prompt; `C = A[0..48] + other6`; `B = A[0..40] +
other6`).**
- Qwen3.5-4B dense:
  - `A` (54 tok): 0 cached / 54 new, prompt 1862 ms, gen 246 ms (32.5 tok/s),
    `" The quick brown fox jumps over the lazy"`.
  - `C` (54 tok, shares 48): **48 cached / 6 new, prompt 193 ms** (9.6x faster
    than A), gen 246 ms (32.5 tok/s).
  - `B` (46 tok, shares 40): **32 cached / 14 new, prompt 438 ms**.
  - `A` again after B: 32 cached / 22 new, 720 ms (largest valid snapshot
    `<= lcp=40` is 32).
- qwen35moe 35B-A3B (clean run; mmap 1.8 s):
  - `A` (54 tok): 0 cached / 54 new, prompt 4916 ms, gen 447 ms (17.9 tok/s),
    same output.
  - `C` (54 tok, shares 48): **48 cached / 6 new, prompt 275 ms** (17.9x faster),
    gen 376 ms (21.3 tok/s).
  - `B` (46 tok, shares 40): **32 cached / 14 new, prompt 524 ms**, gen 326 ms
    (24.5 tok/s).
  - (One earlier run under external load measured 21.5 s for `A`; relative
    cached-prefix gains were identical. Numbers vary with system load.)
- Chat regression (dense 3-turn + identical turn3 + turn4): cached 0/9/34,
  identical 62/0 (0 ms), turn4 58/28; replies unchanged. Capturing periodic
  points added ~50–70 ms to turns 2–4 prompt time in exchange for branch reuse.
- `snapshot_points_prioritize_headers_then_spread_periodic` unit test added
  (serve tests: 3 passed); build clean.

**Notes.** Restoring a snapshot earlier than the LCP is safe because the state
at `p` is exactly the state after the first `p` prompt tokens; the remaining
tokens are prefilled normally. Snapshots still only exist at selected positions
(headers / stride multiples / end / prefill). MTP `blk.40`/`blk.32`, qwen4exp
inference and qwen35moe overlap/grouped prefill remain unimplemented.

'''
