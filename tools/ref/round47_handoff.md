
# Round 47 handoff (dense qwen35 native MTP + batched verify/rollback)
## Done
- Qwen35Engine: Batch blogits/blogits_host/set_lm_b + bx/bxn named; forward_batch_impl
  modes 0/1/2; forward_batch_logits; verify_drafts (backup conv/delta/pending,
  batched all-logits, VerifyState); set_pos rollback (restore GDN/pending, replay
  accepted prefix batched mode0).
- Mtp (blk.32): eh_proj Q8_0, attn q/k/v/o+FFN+nextn norms, own f32 KV
  [max_ctx][1024], pending/pending_save/hidden, sets; mtp_forward(chain,
  want_logits); catch-up in forward_token (before layers) and forward_batch
  (after layers; rmsnorm(bx,out_norm)->bxn then loop t, copy bxn row t-1 to
  pending, pending=last row); pending = post-output-norm h_nextn (tandem main
  graph); draft_first(pending) / draft_next(mtp.hidden chain); snapshots disabled
  when active; reset zeroes pending; enable_mtp; Runner forwarding.
- Session: SpecMode::Mtp parse; MTP_MAX_DRAFTS=15; spec_k_cap 15 mtp else 8;
  drafts=[argmax]+m MTP (m=min(k_cur,15,remaining-1)); adaptive mtp grows on full
  acceptance / keeps on reject; snapshots disabled via supports_state_snapshot;
  prompt spec allowed on qwen35; qwen35moe spec rejected; CPU fallback spec
  rejected; CLI help/banner updated; unit test for parse.
## Validation (dense Qwen3.5-4B, greedy, ctx256; p2 54-tok prompt)
- p2 16-gen baseline: prompt 1084.4 ms, gen 525.4 ms/30.5 t/s. MTP k15: prompt
  1015.5 ms, gen 388.8 ms/41.2 t/s (1.35x), 16/16 accepted, ids exact.
- p2 32-gen baseline: prompt 1117.4, gen 1085.1 ms/29.5 t/s. MTP k15: 1406.9 ms/
  22.7 t/s, 35 drafted/29 accepted; r=10 step replay ~255 ms. MTP k8: 1497.6 ms/
  21.4 t/s, 34/28.
- short 8-gen baseline 242.2 ms/33.0 t/s; MTP k8 996.3 ms/8.0 t/s, 16/6 accepted.
  ids exact [11751,13,198,32,13,2912,198,33].
- prompt spec qwen35 p2 16-gen: ngram3 635.9 ms, 14/14; ngram1 1009.9 ms, 12/16.
- serve MTP k15: 2 requests 54 prompt+16 gen: prompt 1016/1014 ms, gen 395/386 ms
  (40.5/41.5 t/s), 0 cached, identical text.
- baseline 8-gen/p2 16 ids unchanged; build/tests clean (serve 4/engine 5/gguf 4/
  tokenizer 1).
## Next
- Cut rejection penalty: checkpoint conv/delta per verify token in q35 GDN
  shaders (or a separate checkpoint kernel) so rollback restores state at
  base+keep without replay; allocate ~0.9GB VRAM at BATCH_MAX=16 (delta ~48MB +
  conv ~3MB per token) - check 8GB budget. Alternative: confidence-based draft
  stop / smaller sub-blocks on uncertain tokens.
- MTP for qwen35moe (blk.40): inspect tensors/types & expert routing; MTP block
  has MoE FFN? validate; then enable --spec mtp for qwen35moe.
- qwen4exp inference beyond split loader; qwen35moe overlap/grouped prefill.
- Docs updated: M6 §2.51 (flags §2.52), m6_validation, README, ARCH, REQ, PLAN.
