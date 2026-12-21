# Round 34 handoff (qwen35moe one-submit pipeline + table-only cache init)
## Done (round 34)
- forward_token pipeline: submit0 = embed + attn0 + router0 readback; per layer
  l: submit = expert miss copies + FFN(l) + shared expert + next layer
  attn/GDN(l+1) + router(l+1) (last layer appends head+logits). 41 submits/token
  vs 81. Helpers append_attn_router, read_router, stage_experts, append_ffn,
  append_head. QWEN35MOE_DBG stage prints removed; QWEN35MOE_CACHE_DEBUG trace
  remains.
- Cache init: only IQ tables copied at cache_bytes via upload_at; no 3GiB
  zero-fill; total 16-gen process 5.43s (was ~7.3s).
- Measured (default cache 3072MiB/65 slots):
  * 16-gen raw: ids exact [11751,13,198,760,6511,314,9338,369]x2; prompt 5 tok
    818.3ms (6.1 t/s); gen 1328.0ms (12.0 t/s, 83.0ms/tok) -> 1.63x vs round32
    no-cache (2159.7ms/7.4 t/s); round33 was 1371.1ms.
  * p2 55 tok: prompt 4500.6ms (12.2 t/s) vs round32 7533.6ms (7.3 t/s) 1.67x;
    8 gen 463.9ms (17.2 t/s, 58.0ms/tok) vs 876.3ms (9.1 t/s) 1.89x; output
    " The quick brown fox jumps over the lazy", ids [561,3841,13477,37550,
    33075,888,279,15217] exact as before.
- Docs: M6 2.38 (flags 2.39), validation round34, README, ARCH, REQ, PLAN.
- Build clean; tests pass.
## Next (Rounds 9+)
1. Last major architecture: qwen4exp + split-GGUF. Requires: multi-shard Gguf
   loader; BF16 deq/gemv (token_embd, hc_* some layers, output_hc); mHC
   hyper-connection mix (4 streams x 2048, low_rank 256; hc_* norm/down/up/
   inject/combine; output_hc_*); PLE (only layer 1; per_layer_token_embd
   [128,160003584] Q8_0 in shard2 ~20.8GB; ngram hash heads; ple_conv); QSA
   attention indexer (4 heads x128, top_k 2048, compress_ratio 4); expert types
   IQ2_XXS gate/up + IQ3_S/IQ2_XXS down (need IQ2_XXS kernels: gemv/deq/moe);
   IQ1_M (2 tensors), IQ2_XS, IQ3_XXS, IQ2_S, Q4_K/Q5_K/Q6_K/Q8_0; compress
   ratios/recurrent layers; MTP blk.40. Reference: S:\tandem.cpp\src\models\
   qwen4exp.cpp (1653 lines) + llama-completion in tandem build (WSL
   /mnt/s/tandem.cpp/build/bin). Very large; likely multi-round; start with
   multi-shard loader + BF16 + tensor scoping/CPU checks.
2. Alternative/next: qwen35moe MTP blk.40 (Q3_K experts kernels, Q8_0
   attn/shared, nextn.eh_proj/enorm/hnorm/shared_head_norm) + batched verify;
   dense qwen35 blk.32 MTP.
3. Optional: qwen35moe transfer/compute overlap or grouped prefill; prompt
   prefix rollback for hybrid engines; spec rejection sampling / draft-length
   calibration; ERNIE/IQ CPU-share AVX2.
## Notes
- Qwen35MoeEngine dbg_host/dbg_read fields remain but unused (warnings only).
- Cache init helper upload_at uses transfer queue + staging copy at offset.
