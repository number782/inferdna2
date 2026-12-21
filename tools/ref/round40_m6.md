### 2.44 Round 40: fast hybrid state snapshots (host-cached staging + batched region copies)

**Diagnosis.** `INF_SNAP_DEBUG=1` on the round-39 chat path showed snapshot **save**
cost ~434 ms for a ~71 MiB dense state (stable across positions: 433.6–459.6 ms),
while restore was only ~15 ms. The staging buffer was `HOST_VISIBLE |
HOST_COHERENT` without `HOST_CACHED` (write-combined on this GPU), so mapping and
`memcpy`-ing the 70 MiB state into a host `Vec` ran at ~160 MB/s. Snapshot saves
happen up to 4× per request (boundary snapshots during suffix prefill, prefill
snapshot, end snapshot), which dominated short multi-turn chat prompt time.

**What landed.**
- `snap_buf` allocation now prefers `HOST_VISIBLE | HOST_COHERENT | HOST_CACHED`
  and falls back to plain coherent if unsupported (both `Qwen35Engine` and
  `Qwen35MoeEngine`). Map+read of the staging buffer is now cached (~24 ms for
  70 MiB instead of ~434 ms).
- Snapshot copy helpers were replaced by batched region copies:
  `snap_read_regions` / `snap_write_regions` pack as many `(offset, len)` regions
  per submit as fit in `snap_buf`, so a snapshot is 4 submits (K group, V group,
  conv, delta) instead of one submit per region (18 for dense, 22 for qwen35moe).
  In-memory snapshot layout is now header + K-used regions for all slots +
  V-used regions for all slots + conv + delta (save and restore updated
  together; snapshots are never persisted, so no compatibility concern).
- `INF_SNAP_DEBUG=1` prints `[snap]` timings for prefill boundary snapshots,
  prefill/end saves, and restores (useful for future tuning).

**Validation.** Greedy 3-turn chat (`hi` → `What is 2+2?` → `And 3+3?`), same
outputs as round 39 (`Hello! How can I help you today` / `2 + 2 = **4**` /
`3 + 3 = **6**` for dense; `Hi. What do you need?` / `4.` / `6.` for qwen35moe):
- Dense Qwen3.5-4B: snapshot save **23.5–26.6 ms** (was 433.6–459.6 ms; ~17×),
  restore 14.8–15.3 ms. Prompt times: turn1 **444 ms** (was 735), turn2 **946 ms**
  (was 1239, cached 9/29 new), turn3 **900 ms** (was 1228, cached 34/28 new;
  0-cached baseline was 1928 ms). Gen unchanged (240 ms, 33.3–33.5 t/s).
- qwen35moe 35B-A3B: snapshot save **34.8–36.6 ms** (~95 MiB state with KV at
  those positions), restore 20.1–20.4 ms. Prompt times: turn1 **11335 ms** (was
  11730), turn2 **1096 ms** (was 1503, cached 199/21 new), turn3 **938 ms** (was
  1352, cached 222/20 new). Gen unchanged (18.2–22.6 t/s).
- `cargo build --release` clean; tests pass (gguf 3, engine 5, serve 2,
  tokenizer 1).

**Notes.** Round-39 prompt times in §2.43 were measured before this fix and are
superseded by the numbers above. Snapshot staging memory is still one buffer of
`max(conv, delta, KV-slot)` (~70–95 MiB at these positions); host snapshot
storage remains up to 4 boundary + prefill + end snapshots per session. Further
ideas: reuse/copy-on-write snapshot buffers, snapshot at arbitrary prefix depth
(rolling snapshot ring), and MTP qwen35moe `blk.40` / qwen4exp + split-GGUF.

'''
