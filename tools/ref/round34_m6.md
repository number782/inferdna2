### 2.38 Round 34: qwen35moe single-submit layer pipeline + table-only cache init

**What landed.**
- `Qwen35MoeEngine::forward_token` restructured from 2 queue submits per layer
  (attention+router wait, then expert copy+FFN wait) to **one submit per layer**:
  submit 0 = embedding row + layer-0 attention/GDN + router-0 readback; then for
  each layer l: submit = expert-copy misses + FFN(l) + shared expert + (if
  l+1<n) attention/GDN(l+1) + router(l+1) readback; for the last layer the
  same submit also appends the final RMSNorm + LM-head + logits copy. Router
  host readback still happens between submits (needed to select experts).
  Total submits/token: 41 instead of 81; helpers `append_attn_router`,
  `stage_experts`, `append_ffn`, `append_head`, `read_router`.
- Expert cache initialization no longer zero-fills/upload the multi-GiB cache:
  only the IQ tables are copied to `cache_bytes` via `upload_at` (small host
  staging + one transfer copy). Saves ~3 GiB host allocation + ~2 s load.
- Stage debug prints (`QWEN35MOE_DBG`) were removed from the hot path by the
  refactor; `QWEN35MOE_CACHE_DEBUG=1` per-token ms/hit trace and
  `INF_Q35MOE_CACHE_MB` remain.

**Measured (Qwen35moe 35B-A3B, greedy; cache default 3072 MiB / 65 slots/layer):**
- Raw `"The capital of France is"`, 16-gen: ids unchanged exact
  `[11751,13,198,760,6511,314,9338,369,11751,13,198,760,6511,314,9338,369]`;
  prompt 5 tok **818.3 ms** (6.1 tok/s), 16 gen **1328.0 ms** (12.0 tok/s,
  **83.0 ms/tok**); whole process **5.43 s** (load: resident 2036.0 MiB +
  mmap 12.7 GiB in 1.7 s). Round 33 was 1371.1 ms / 11.7 tok/s (~3% faster
  from the submit reduction); round 32 no-cache was 2159.7 ms / 7.4 tok/s
  (1.63x).
- p2 raw (55-token prompt), 8-gen: `" The quick brown fox jumps over the lazy"`,
  ids `[561,3841,13477,37550,33075,888,279,15217]` (same as llama / round 32);
  prompt **4500.6 ms** (12.2 tok/s) vs 7533.6 ms (7.3 tok/s) in round 32
  (1.67x); 8 gen **463.9 ms** (17.2 tok/s, 58.0 ms/tok) vs 876.3 ms (9.1 tok/s)
  in round 32 (1.89x). The longer prompt fills the 65-slot/layer cache, so
  generation hits are higher than on the 5-token prompt (17.2 vs 12.0 tok/s).
- Load path total run 5.43 s (16-gen) after removing the 3 GiB zero-fill.

**Still open:** no transfer/compute overlap (copy and FFN still serialize in
the same submit), no grouped prefill, no MTP `blk.40`, no CPU-share for
IQ2_S/IQ3_XXS/IQ4_XS, prompt-prefix cache disabled. qwen4exp + split-GGUF
remains the last major architecture item; MTP needs Q3_K kernels + a batched
verify path.

'''
