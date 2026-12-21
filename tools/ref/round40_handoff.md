# Round 40 handoff (fast hybrid state snapshots)
## Done (round 40)
- Root cause: snap_buf was HOST_VISIBLE|HOST_COHERENT (write-combined on this
  AMD GPU); map+memcpy of 70 MiB state cost ~434 ms per save. Restore ~15 ms.
- Fix: snap_buf creation tries HOST_VISIBLE|HOST_COHERENT|HOST_CACHED, fallback
  plain coherent (both engines). Save now 23.5-26.6 ms dense (~71 MiB),
  34.8-36.6 ms qwen35moe (~95 MiB); restore 14.8-15.3 ms dense, 20.1-20.4 ms moe.
- Batched region copies: snap_read_regions / snap_write_regions pack regions
  per submit up to snap.size; in-memory format: header + K-used all slots +
  V-used all slots + conv + delta (restore updated; snapshots not persisted).
  4 submits per snapshot instead of 18 (dense) / 22 (moe).
- INF_SNAP_DEBUG=1 -> [snap] timing lines (prefill boundary snapshot, prefill
  save, end save, restore).
- 3-turn chat validation (greedy, ctx 512, same outputs/cached as round 39):
  * dense: prompt 444 / 946 / 900 ms (was 735 / 1239 / 1228); cached 0/9/34;
    gen ~240 ms (33.3-33.5 t/s); replies "Hello! How can I help you today" /
    "2 + 2 = **4**" / "3 + 3 = **6**".
  * qwen35moe: prompt 11335 / 1096 / 938 ms (was 11730 / 1503 / 1352); cached
    0/199/222 (21/20 new); gen 18.2-22.6 t/s; replies "Hi. What do you need?" /
    "4." / "6.".
- Docs: M6 2.44 (flags 2.45), validation round40, README, ARCH, REQ, PLAN.
- Build clean; tests pass (gguf 3, engine 5, serve 2, tokenizer 1).
## Next
- MTP blk.40 (qwen35moe: Q3_K expert kernels, nextn weights) / blk.32 (dense:
  Q5_K/Q6_K/Q8_0; reference graph_mtp mapped in tandem qwen35.cpp) — needs
  MTP KV/context handling + verify path.
- qwen4exp + split-GGUF: multi-shard GgufSet loader + BF16 kernels + mHC/PLE/
  QSA indexer/IQ1_M/IQ2_XXS.
- Optional: qwen35moe copy/compute overlap or grouped prefill; snapshot ring
  (arbitrary prefix depth); snapshot buffer copy-on-write to cut memory/saves.
## Notes
- Snapshot data never leaves the process; K-group/V-group layout change is
  internal.
- Snapshot capture during suffix prefill counts in prompt_ms; restore and
  prefill/end saves are outside the timer.
- Test servers killed (ports 8088-8090).
