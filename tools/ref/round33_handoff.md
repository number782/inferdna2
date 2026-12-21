# Round 33 handoff (qwen35moe LRU expert cache; 1.57x)
## Done (round 33)
- Qwen35MoeEngine expert cache: INF_Q35MOE_CACHE_MB default 3072 -> 65
  slots/layer x40 x1.17MiB = 3046.9 MiB in VRAM (+2036 MiB resident); 0 keeps
  min 8 slots/layer. Per layer slot_expert/slot_tick LRU; miss takes free/LRU
  slot; only misses copied mmap -> host staging -> expert cache (one
  cmd_copy_buffer per miss); kernel goff/uoff/doff point at absolute cache
  slots; IQ tables at cache_bytes/4. Cache persists across reset/prompts.
  QWEN35MOE_CACHE_DEBUG=1 per-token ms + hit%.
- Sweep (raw 5-tok prompt, 16 gen, ids unchanged exact
  [11751,13,198,760,6511,314,9338,369,11751,13,198,760,6511,314,9338,369]):
  no-cache 2159.7 ms / 7.4 t/s; 0 MiB (375 MiB, 8/layer) 1909.7 ms / 8.4;
  1024 MiB (21/layer) 1628.0 ms / 9.8; 2048 MiB (43/layer) 1405.0 ms / 11.4;
  3072 MiB (65/layer) 1371.1 ms / 11.7 (1.57x, 85.7 ms/tok); 4096 MiB (87/layer)
  1370.4 ms same. Hit trace 3072: pos0 0% 262.5ms, pos4 28% 121.2, pos9 46%
  91.3, pos15 61% 69.6, pos19 65% 76.0. Prompt 5 tok 1105.4 ms (cold + 3GiB
  zero-fill upload ~1s); total run ~7.3s vs 6.1s at 0.
- Docs: M6 2.37 (flags 2.38), validation round33, README, ARCH, REQ, PLAN.
- Build clean; tests pass.
## Next
- qwen35moe: transfer overlap / router readback batching (currently 2 submits
  per layer + full router copy/wait); cache eviction tuning; grouped prefill.
- MTP blk.40 (Q3_K experts; Q8_0 attn/shared; nextn.eh_proj/enorm/hnorm/
  shared_head_norm) and spec draft path (needs verify path for qwen35moe).
- qwen4exp + split-GGUF: 2 shards; 41 blocks (40 main + MTP); hyper-connections
  (4/256, 8192-wide hc_* tensors, BF16/Q8_0); PLE (embedding_length_per_layer_input
  128, ngram 3, huge head tables, per_layer_token_embd in shard2 20.8GB Q8_0);
  attention indexer 4 heads x128 top_k 2048; compress_ratios; expert types
  IQ2_XXS (gate/up) + IQ3_S/IQ2_XXS (down); token_embd BF16 248320x2048; etc.
  Very large; likely multi-round; first step multi-shard Gguf loader.
- Optional: spec rejection sampling/draft-length calibration; ERNIE/IQ
  CPU-share AVX2; prompt-prefix rollback for qwen35/qwen35moe/ERNIE.
## Notes
- Cache cap formula floor(cache_mb*MiB/(n_layer*slot_stride)); cache_bytes+
  table_bytes must stay < 4 GiB (tab_word = cache_bytes/4).
- 3GiB zero-fill init could be replaced by copying only tables to cut load ~1s.
