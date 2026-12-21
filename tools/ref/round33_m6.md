### 2.37 Round 33: qwen35moe per-layer LRU expert cache (1.57x; 11.7 tok/s)

**What landed.** Replaced the round-32 always-upload expert slot with a per-layer
LRU expert cache in `Qwen35MoeEngine`:
- `INF_Q35MOE_CACHE_MB` (default **3072**; 0 keeps the minimum 8 slots/layer).
  Cache buffer = `n_layers x slots_per_layer x slot_stride` in VRAM, where
  `slot_stride` = 1.17 MiB (max of gate+up+down over layers, IQ4_XS down on
  34/38/39); IQ tables live at the end of the cache buffer. On this card 3072
  MiB gives **65 slots/layer x 40 layers = 3046.9 MiB**; 4096 MiB gives 87
  slots/layer (4078.1 MiB) and also allocates cleanly alongside the 2036 MiB
  resident weights.
- Each layer keeps `slot_expert` (expert id per slot, `u32::MAX` empty) and
  `slot_tick` (LRU timestamp; global tick increments per layer call). Selected
  top-8 experts hit their existing slot or take a free/LRU slot; only misses
  are copied from the mmap'd GGUF into the host staging buffer (`[i*stride]`
  gate/up/down) and uploaded with one `cmd_copy_buffer` batch (one copy per
  miss) to the cache slot. Kernel offsets (`goff/uoff/doff`) now point at the
  absolute cache slot of each selected expert. The cache persists across
  `reset()` / prompt boundaries (no reload cost after the first prompt).
- `QWEN35MOE_CACHE_DEBUG=1` prints per-token time and cumulative hit rate.

**Measured (Qwen3.5-MoE 35B-A3B, raw 5-token prompt, 16 gen, greedy; identical
ids `[11751,13,198,760,6511,314,9338,369,11751,13,198,760,6511,314,9338,369]`
in every configuration):**

| `INF_Q35MOE_CACHE_MB` | slots/layer | cache MiB | gen 16 tokens | tok/s | ms/tok |
|---:|---:|---:|---:|---:|---:|
| round 32 (no cache) | — | — | 2159.7 ms | 7.4 | 135.0 |
| 0 | 8 | 375.0 | 1909.7 ms | 8.4 | 119.4 |
| 1024 | 21 | 984.4 | 1628.0 ms | 9.8 | 101.8 |
| 2048 | 43 | 2015.6 | 1405.0 ms | 11.4 | 87.8 |
| **3072 (default)** | **65** | **3046.9** | **1371.1 ms** | **11.7** | **85.7** |
| 4096 | 87 | 4078.1 | 1370.4 ms | 11.7 | 85.7 |

Default 3072 MiB improves 16-gen generation from 2159.7 ms (7.4 tok/s) to
1371.1 ms (11.7 tok/s, 85.7 ms/tok) = **1.57x**; 4096 gives no further gain on
this prompt. Per-token debug trace (3072 MiB): pos 0 = 0% hit / 262.5 ms (all
320 expert slots cold), pos 4 = 28% hit / 121.2 ms, pos 9 = 46% / 91.3 ms,
pos 15 = 61% / 69.6 ms, pos 19 = 65% / 76.0 ms; cumulative expert hit rate
reaches ~65% by token 19. Prompt 5 tokens: 1105.4 ms (4.5 tok/s; cold cache +
3 GiB zero-fill cache upload adds ~1 s load; total run ~7.3 s vs 6.1 s at
`=0`). Cache init is a single zero-filled host buffer + table upload; no
snapshot/rollback (prefix reuse remains off) and MTP/expert-overlap remain
open.

**Next:** consider expert cache + transfer overlap / router readback batching
(2 submits/layer), MTP `blk.40`/draft, or start qwen4exp + split-GGUF
(hyper-connections, PLE/indexer, IQ1_M/IQ2_XXS/IQ2_XS/Q3_...; 2 shards). Also
remaining optional items: spec rejection sampling/draft-length calibration,
ERNIE/IQ CPU-share.

'''
