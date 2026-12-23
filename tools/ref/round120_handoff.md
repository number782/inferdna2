# Round 120 handoff — persisted prefix snapshots (`INF_SNAP_DIR`)

Follow-up to round 119 (`33d3e69`): the multi-track prefix cache (round 118) was
RAM-only, so a server restart lost every conversation track. Setting
`INF_SNAP_DIR=<dir>` now persists prefill/end snapshots and reloads matching
ones at startup.

## Design / code (`crates/inferdna2-serve/src/session.rs`)

- **Format** (`snap-<fnv64>.bin`): magic `INFSNP01`; canonical model path key;
  arch; ctx; kind (`end`/`prefill`/`boundary`); pos; tokens; f32 logits; state
  bytes. Filename is content-keyed (model+arch+ctx+kind+tokens).
- **Write:** `store_snapshot` persists only `Prefill` and `End` snapshots
  (boundary/periodic checkpoints stay RAM-only and are rebuilt on suffix
  prefill). File name deterministic → repeats overwrite in place. `store_snapshot`
  sets `StateSnapshot.file`.
- **Load:** `Session` constructors call `load_persisted_snapshots()` at open.
  Reads `*.bin` sorted by mtime (newest gets the highest LRU clock), validates
  magic/model/arch/ctx, rejects mismatched/corrupt files **without deleting
  them** (another model/ctx/version may use them), dedups `(kind,tokens)` and
  runs the usual LRU caps (`INF_SNAP_CACHE_MIB` 2048, `INF_SNAP_MAX` 48).
  Evicted entries delete their files. Logs `[snap] loaded N persisted
  snapshots (bytes) from <dir> (M retained)`.
- **Reset semantics:** `reset()` / `reset_state()` clear memory only; persisted
  files survive (remove the directory or let LRU evict). LRU eviction and
  dedupe replacement delete old files when the path changes.
- **Security/robustness:** model identity is the canonicalized path; ctx and
  arch are checked; pos/token counts bounded; trailing/truncated bytes rejected.
- **Tests:** `persisted_snapshot_round_trip_and_header_validation` — encode/decode
  round trip (tokens, logits, data), rejection on wrong model/arch/ctx/magic/
  truncation, stable content-keyed filenames. Serve tests **9 → 10**.

## Live two-process test (Qwen4 q8, ctx 1024, real template, `INF_SNAP_DEBUG=1`)

Run 1 (empty `INF_SNAP_DIR`):

| Request | Prompt | Cached | Content |
|---|---:|---:|---|
| A cold `"The capital of France is"` | 28 | 0 | `The capital of France is **Paris**.` |
| B cold `"The capital of Italy is"` | 28 | 16 (A pos-16 checkpoint) | `**Rome** (Roma).\n\n` |

Persisted: **4 files / 270,296,292 B** — A and B prefill+end snapshots
(~66–67 MB each). Boundary checkpoints were not written.

Run 2 (fresh process, same dir):

- Startup: `[snap] loaded 4 persisted snapshots (266,322,168 bytes)`.
- A repeat: restore pos=28 (16.7 ms) → **`cached_tokens=28/28`**, 0 ms prompt,
  same Paris.
- B repeat: restore pos=28 (15.9 ms) → **`cached_tokens=28/28`**, same Rome.
- A turn-2 (+ assistant reply + `"The capital of Germany is"`): restore pos=35
  (16.3 ms) → **`cached_tokens=35/53`**, same `"The capital of Germany is
  **Berlin**."`.
- `/slots` after: 8 entries / 533,748,040 B; restores ~16 ms; prefill/end saves
  ~37–47 ms (file write on top of the snapshot save).
- First requests in the fresh process were a little slower in wall time
  (generation 22–30 tok/s vs ~38 tok/s warm; loaded desktop / cold first use);
  the persistence proof is the cached-token counts and restore logs.

## Limits / notes

- Boundary checkpoints are not persisted (only prefill/end); after a restart a
  longer prompt can still restore a persisted prefill/end and prefill the suffix,
  but the intermediate periodic checkpoints of the old track are gone until
  re-prefilled.
- Files from another model/ctx/version are left on disk (skipped), so a shared
  directory can accumulate stale files; they are not auto-deleted.
- No size/index file; startup scans `*.bin` and reads each (large dirs load
  slowly; ~67 MB per short snapshot). LRU cap applies after load.
- Persistence is opt-in (env unset = previous RAM-only behavior); writing ~2
  files per request adds ~75 ms when enabled (SSD; slower on HDD).
- Cache state (experts) is not persisted, only Session prefix snapshots.
- No `/slots` field exposing file paths yet (deliberately avoided in HTTP
  output; logs show the dir).

## Files changed

- `crates/inferdna2-serve/src/session.rs` (persistence encode/decode, load,
  store, clear semantics, 1 test)
- docs: `docs/MODELS/qwen4.md`, `docs/STATUS.md`, `docs/OPERATIONS.md`,
  `docs/IMPLEMENTATION_PLAN.md`, `docs/PRIOR_ART.md`, `docs/HISTORY/ROUNDS.md`,
  `README.md`, `tools/ref/README.md`, `tools/ref/round120_handoff.md`
- scripts: `tools/ref/r120_docs.py`; scratch `tools/ref/scan_work/serve120.py`
  + logs (ignored; snapshot dir cleaned after the test)

## Next

- P3: token-id history for assistant-boundary multi-turn `cached_tokens`;
  grammar/JSON-constrained decoding (~1–2 wk).
- P2: Qwen4 batched prefill / row-oriented QSA attention / tiled-radix select;
  MTP vs DFlash2 decision after batched verify.
- P7: Magnitude-style prefetch offline replay; femto phase-2 Vulkan PTQ1_0 +
  32-wide FWHT.
