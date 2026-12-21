# Round 36 handoff (qwen35moe cache 4096 default + real chat template)
## Done (round 36)
- Qwen35MoeEngine expert cache default INF_Q35MOE_CACHE_MB=4096 -> 87
  slots/layer = 4078.1 MiB; alloc retry loop halves cache_mb and recomputes
  cap/cache_bytes/tab_word/expert_total down to 8 slots on alloc failure;
  >4GiB total-offset targets halved first; log prints final values. 16-gen
  1324.9 ms (12.1 t/s, 82.8 ms/tok), ids exact; p2 prompt 4418.7 ms (12.4 t/s),
  8-gen 426.2 ms (18.8 t/s, 53.3 ms/tok) vs 3072 MiB 4500.6/463.9 ms.
- Tokenizer rewrite_py_str_methods: generic rewrite ident.startswith(...) /
  ident.endswith(...) -> startswith(ident,...)/endswith(ident,...); existing
  specific rules kept; fallback ChatML kept for chained split/rstrip/lstrip.
  qwen35moe real template renders: tok --chat hi = 192 tokens (built-in system
  prompt); run --prompt hi --max-new 8 --ctx 256 -> "Hi. What do you need?"
  (7 tok, stop); prompt 12075.5 ms (15.9 t/s cold), gen 404.0 ms (17.3 t/s).
  Dense qwen35 tok --chat hi unchanged 13 tokens.
- Docs: M6 2.40 (flags 2.41), validation round36, README, ARCH, REQ, PLAN.
- Build clean; tests pass.
## Next (round 12+)
- qwen4exp + split-GGUF: huge (tandem qwen4exp.cpp 1653 lines; mHC 4 streams,
  PLE layer1 with per_layer_token_embd 20.8GiB Q8_0 in shard2 + ple_key/value/
  conv/norms, QSA indexer 4x128 + kpool compress ratio 4, expert types
  IQ1_M/IQ2_XXS/IQ2_S/IQ3_S/IQ4_XS, BF16/Q8_0 hc/indexer/attn tensors; 41
  blocks incl MTP). Not feasible as a quick add; needs multi-round build
  starting with multi-shard Gguf loader + BF16 kernels + scoped reference.
- Or MTP blk.40 (Q3_K experts + Q8_0 attn/shared + nextn.eh_proj/enorm/hnorm/
  shared_head_norm) and/or dense blk.32 MTP; needs batched verify for speedup.
- Optional: qwen35moe copy/compute overlap (hard: selection depends on router
  computed in same layer pipeline), grouped prefill, identical-prompt snapshot
  (reuse=len-1), prompt snapshot for CPU fallback not needed, spec rejection
  sampling/draft-length calibration (Sampler has no public distribution API yet),
  ERNIE/IQ CPU-share AVX2 (likely not beneficial: CPU ~12ms/expert vs upload
  <1ms/expert), qwen35moe cached-expert placement tuning.
## Notes
- Real qwen35moe chat prompt is ~192 tokens due to built-in system prompt;
  first turn slow (cold 12s), follow-ups benefit from state snapshot when
  prefix matches exactly.
- fallback log line: "[qwen35moe] expert cache allocation failed (...); retrying
  with N slots/layer (... MiB)".
