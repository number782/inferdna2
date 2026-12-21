
# Round 48 handoff (checkpointed verify rollback)
## Done (round 48)
- New shaders: q35_conv_ck.comp (W,QKV,STATE,Y,CKPT; push 28), q35_delta_ck.comp
  (W,Y,ALPHA,BETA,STATE,OUT,CKPT; push 40), q35_delta_restore.comp (CKPT,STATE;
  push 16). Delta checkpoint layout [slot][gdn_idx][hv][i/4][j][4] vec4 stores;
  conv plain [slot][gdn_idx][channel][k-1]; slots 1..15 written (t<15 guard).
- Kernels: q35_conv_ck (5,28), q35_delta_ck (7,40), q35_delta_restore (2,16).
- Qwen35Engine: Ckpt struct + ensure_ckpt (lazy, 16 slots, n_gdn=24, ~804 MiB;
  falls back to replay on alloc failure); forward_batch_impl(...,use_ckpt);
  GDN branch uses ck kernels; verify_drafts backs up GDN/pending and runs
  batched verify with use_ckpt; set_pos rollback: checkpoints -> conv copy +
  q35_delta_restore + pending from bxn row keep-1 / pending_save; no replay;
  all-accepted/no-ckpt paths preserved.
- Batch named bqkv/bconv/balpha/bbeta/bdelta.
## Validation (dense Qwen3.5-4B, greedy, ctx256, p2 54-tok):
- p2 16-gen MTP k15: prompt 1013.6 ms, gen 373.1 ms/42.9 t/s vs baseline
  525.4 ms/30.5 t/s (1.41x), 16/16 accepted, ids exact.
- p2 32-gen MTP k15: prompt 1014.8 ms, gen 970.7 ms/33.0 t/s vs baseline
  1117.4+1085.1 ms/29.5 t/s (1.12x gen, 1.11x e2e); 35/29 accepted; step1
  424.6 ms; step2 r=10 356.5 ms (draft 55.7 + verify 261.2 + rest 39.6), no
  replay (was 625.6 ms); ids exact.
- short 8-gen MTP k8: 779.4 ms/10.3 t/s (was 996.3; baseline 242.2), 16/6
  accepted, ids exact.
- prompt ngram1 k4 16-gen: ids exact, 990.2 ms (was 1009.9).
- default ctx4096 MTP k8 4-gen: prompt 1014.3, gen 219.0 ms, 4/4 accepted.
- baseline 8-gen ids unchanged; build clean; cargo test --workspace passes
  (gguf 4, engine 5, serve 4, tokenizer 1).
## Notes / next
- Checkpoint VRAM only when verify runs; default ctx4096 fits. Scalar delta
  checkpoint stores were uncoalesced (~87 ms/16-token verify); vec4 transposed
  groups removed the overhead. If VRAM tight, alloc fails -> replay fallback.
- MTP still spends full 16-token verify when a mismatch occurs early; MTP draft
  cost ~55-70 ms/block. Next ideas: confidence/early-stop drafting (needs care:
  target batch cost is flat <=16 so smaller blocks are not cheaper; could
  instead truncate verify? no), or overlap MTP draft chain with target forward.
- qwen35moe MTP (blk.40): MoE MTP block (256 experts Q3_K, shared expert Q8_0,
  gate_inp F32), attn Q8_0; needs Q3_K dequant/gemv/grouped kernels + batched
  MoE target verify or sequential exact fallback; qwen35moe currently
  token-by-token. qwen4exp untouched this round.
- Docs: M6 §2.52 (flags §2.53), m6_validation, README (rounds 1-48), ARCH, REQ,
  PLAN.
