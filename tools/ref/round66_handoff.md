
# Round 66 handoff (qwen35moe chunked layer-major batched prefill)
## Done (round 66)
- qwen35moe.rs: MoeBatch (16 rows) with bx/bxn/projections/router host/shared
  buffers+sets; MoeRowSets per-row sets (byte offsets) for routed MoE; batched
  attention/GDN/router + batched shared expert in append_attn_router_batch;
  forward_batch_chunk: per layer one attention+router+shared submit, then
  per-token routed MoE with double-buffer staging overlap (submit_async t,
  stage t+1, wait_fence); parallel fill_staging (4 threads, >=3 misses);
  HOST_CACHED staging/staging2; prefill + prefill_with_snapshots batch path
  (chunks end at snapshot points; token fallback for mtp_active or n==1;
  INF_Q35MOE_BATCH=0 disables); QWEN35MOE_PROF batch summary.
- inferdna2-vulkan: submit_async; descriptor pool 1024/4096.
- CLI help: INF_Q35MOE_BATCH.
## Measurements (default ctx, p2 54-token, 16-gen, same window)
- Batch prompt 2857.7/2925.7/2877.6 ms (18.9/18.5/18.8 t/s) vs token
  3994.6/3995.3 ms (13.5 t/s) => 1.38x, -27.8% latency.
- Decode unchanged: 942.5-946.3 ms/16 (16.9-17.0 t/s, 58.9-59.1 ms/step).
- vs llama b13413 same window: read 1477-1484 ms (36.4-36.6 t/s) => gap -66%
  -> -49% (1.96x slower); write 169.8 ms/tok (5.89 t/s) => +187% (2.87x).
- Long 162-token: 6891.3 ms (23.5 t/s) vs 9480.7 ms (17.1 t/s) 1.38x; ids exact.
- Chunk profile: 1060 / 745 / 755 / 321 ms (m16 x3 + m6); attn+shared ~290-307,
  stage 624/293/283/86, routed loop 681/425/426/140.
- Correctness: p2/short/MTP k4 ids exact; snapshots pos16/32/48 verified;
  workspace tests pass (engine 22, gguf 7, model 1, serve 4, tokenizer 1);
  dense ids unchanged; q4 plan 912/912.
## Notes / next
- Remaining read gap ~2x vs llama: routed MoE per-token IQ kernels
  (~0.66 ms/layer/token, ~1.4 s) and cold chunk-0 staging (~0.6 s, 3.6k unique
  expert loads at ~2.5 GiB/s). Next: grouped/batched routed-MoE IQ2_S/IQ3_XXS/
  IQ4_XS kernels over tokens x experts (single launch per layer/chunk, maybe
  split-K/rows), faster staging (preload/pinned host arena/direct DMA),
  batch prefill for MTP-active rails (currently token path when --spec mtp).
- Write remains ~2.87x llama; decode ~59 ms/step at p2, ~39 ms/step after
  162-token prompt.
- Docs: M6 §2.70 (flags §2.71), m6_validation, README (rounds 1-66), ARCH,
  REQ, PLAN, STRETCH_STATUS, round66_handoff.md.
