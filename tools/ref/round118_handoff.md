# Round 118 handoff — multi-track prefix cache (snapshot pool across conversations)

Follow-up to round 117 (`659cf24`). Implements P7 #4 / P3's multi-track prefix
cache: previously Session kept one active track of snapshots, so a request from a
different conversation discarded the old track's reusable state. Now snapshots
are self-keyed by their token prefix in one LRU pool.

## Change (`crates/inferdna2-serve/src/session.rs`)

- `StateSnapshot` now carries `tokens` (the exact token prefix `0..pos` it
  restores), `kind` (`End`/`Prefill`/`Boundary`) and a monotonic `last_used`.
- Replaced the `prefill_snapshot` / `end_snapshot` / `boundary_snapshots` fields
  with `snapshots: Vec<StateSnapshot>` + `snap_clock`. `Session::reset()` /
  `reset_state()` still clear the pool; ordinary requests no longer discard
  unrelated tracks.
- Restore selection (`snapshot_candidates`): every retained snapshot whose
  `tokens` are a prefix of the new prompt (or exact) is a candidate; sorted by
  longest `pos`, then `End > Prefill > Boundary`, then most recently used.
  `pos == prompt.len()` requires logits (prefill/end; boundary without logits is
  only valid for a longer prompt). With a draft model attached, only snapshots
  along the live KV sequence are eligible (draft KV is rewound with `set_pos`).
  All candidates are tried in order until `restore_state` succeeds.
- New snapshots are deduped by `(kind, tokens)` inside `store_snapshot` (a
  repeated request replaces its own prefill/end entries instead of growing) and
  the pool is LRU-pruned to `INF_SNAP_CACHE_MIB` (default **2048**) and
  `INF_SNAP_MAX` (default **48**), always keeping ≥1 entry. `INF_SNAP_DEBUG=1`
  logs `restore pos=… (N tracked)` and `cache entries=… bytes=…` (one line per
  stored snapshot; noisy but debug-only).
- `INF_SNAP_STRIDE` (16) / `INF_SNAP_KEEP` (8) still bound new boundary/periodic
  snapshots per request; the pool now retains them across tracks.

## Live test (Qwen4 q8, ctx 1024, real template, `INF_SNAP_DEBUG=1`)

| Request | Prompt | Cached | Time | Content |
|---|---:|---:|---:|---|
| A cold: user `"The capital of France is"` | 28 | 0 | 1477 ms | `The capital of France is **Paris**.` |
| B cold: user `"The capital of Italy is"` | 28 | **16** | 704 ms | `**Rome** (Roma).\n\n` (new; restored A's periodic pos-16 checkpoint on the shared prefix) |
| A again | 28 | **28** | 298 ms | same Paris (A's prefill snapshot kept across B) |
| A turn 2 (+ assistant reply + `"The capital of Germany is"`) | 53 | **35** | 873 ms | `The capital of Germany is **Berlin**.` |
| B again | 28 | **28** | 298 ms | same Rome |
| B turn 2 (+ assistant reply + `"The capital of Spain is"`) | 52 | **35** | 715 ms | `**Madrid**.` |

Pool after 7 requests: 15 entries / ~954 MiB, no eviction under the 2 GiB
default. Restores ~15 ms; prefill/end saves ~40 ms (unchanged).

## Tests

- New unit tests in `session.rs` (`spec_tests`): candidate ordering (longest
  prefix, kind tie-break, boundary-without-logits at prompt length, draft
  filter along live KV, exact match) and LRU prune (entry cap, byte cap, tiny
  budget keeps newest single).
- `cargo test --release --workspace`: engine 60 + 13 ignored, gguf 10, model 3,
  **serve 8** (6→8), tokenizer 4 — all green.
- `check_links.py --all`: 36 files, 0 problems.
- Rebuild release; `serve118.py` rerun with the final default caps: A 1475 ms,
  B 16/28 676 ms, A again 295 ms, A turn-2 874 ms, B again 298 ms, B turn-2
  695 ms (within a few % of the table); 15 entries / ~954 MiB, max 48 /
  2048 MiB — no eviction.

## Limits / not done

- State is host-RAM only; lost on process restart (no disk persistence).
- No `/slots` or `/metrics` endpoint yet (introspection is via `INF_SNAP_DEBUG`
  logs); token-id history for assistant-boundary multi-turn reuse is unchanged.
- Donor-slot sharing / radix tree (llama.cpp PR #32358, Magnitude) not
  implemented — this is a self-keyed snapshot pool, not shared KV cells.
- Draft-attached sessions do not gain cross-track restore (only live-sequence
  snapshots); Muse DFlash (`dflash`) and other reuse=0 paths unchanged.
- Multiple Qwen4 tracks cost ~67 MiB per short snapshot (host RAM), hence the
  LRU caps; a 16k-context snapshot is ~270 MiB.

## Files changed

- `crates/inferdna2-serve/src/session.rs` (multi-track snapshot pool, helpers,
  2 tests)
- docs: `docs/MODELS/qwen4.md`, `docs/STATUS.md`, `docs/OPERATIONS.md`,
  `docs/IMPLEMENTATION_PLAN.md`, `docs/HISTORY/ROUNDS.md`, `README.md`,
  `tools/ref/README.md`, `tools/ref/round118_handoff.md`
- scripts: `tools/ref/r118_docs.py`; local scratch `tools/ref/scan_work/`
  (`serve118.py`, logs; ignored)

## Next

1. `/slots` + `/metrics` (snapshot pool, cache, request counts) — the natural
   introspection companion; then optional snapshot persistence.
2. Qwen4 batched prefill / row-oriented QSA attention / tiled-radix select
   (P2); Magnitude-style prefetch replay; femto phase-2 PTQ1_0 + 32-wide FWHT.
