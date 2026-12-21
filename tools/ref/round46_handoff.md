# Round 46 handoff (batched dense qwen35 prefill)
## Done (round 46)
- Shaders: q35_conv/q35_delta/q35_gnorm/q35_qprep/q35_kprep/q35_vstore/q35_attn
  take trailing `count`; loop tokens inside WG; delta/gnorm end-of-token
  barrier; push sizes 20/32/20/24/28/12/28; call sites pass count=1.
- Qwen35Engine: BATCH_MAX=16 Batch (20 buffers, 25 sets); forward_batch(tokens,
  want_last_logits): deq m embeddings, per-layer batched rmsnorm, dispatch_gemm
  projections/FFN, gemm_f32 alpha/beta, count-loop GDN/attention, silu/add, head
  last token only; one submit; pos += m. prefill_with_snapshots chunks by
  INF_Q35_BATCH (default 16, 0=token path), break at snapshot points;
  prefill() delegates.
- Validation:
  * count=1 parity: dense 8-gen ids [11751,13,198,32,13,2912,198,33]; qwen35moe
    p2 ids [561,3841,13477,37550,33075,888,279,15217].
  * dense p2 54-tok: batched prompt 1119.8 ms/48.2 t/s, gen 240.9 ms; token
    1828.7 ms/29.5 t/s; ids/text identical.
  * 5-tok: 160.2 vs 158.0 ms; ids exact.
  * serve A(54)/C(48 shared)/B(32 shared): 1137 / 170 / 249 ms prompt; cached
    0/48/32; outputs unchanged.
- Docs: M6 2.50 (flags 2.51), validation round46, README, ARCH, REQ, PLAN.
- Build clean; cargo test --workspace passes.
## Next (MTP dense qwen35)
- Add batched all-logits head (blogits [16][vocab], host copy) for verify.
- Qwen35Engine::verify_drafts: save conv/delta backups + mtp pending; forward_batch
  drafts; set_pos rollback: restore backups, pending, pos=base, replay accepted
  drafts via forward_batch (MTP catch-up auto) -> correct GDN/MTP state.
- MTP (blk.32) state: refs (eh_proj Q8_0, attn_norm/post_norm, q/k/v/o, q/k norm,
  ffn, nextn.enorm/hnorm/shared_head_norm), own K/V cache [max_ctx*n_kv*hd],
  hidden buffers, pending target hidden; cache [e_norm,h_norm] copy; auto
  catch-up after main forward(s): MTP at pos uses target h_{pos-1} + token;
  draft chain: first MTP pos target_pos with pending h, then chain via mtp
  hidden; head via shared_head_norm + tied token_embd Q6_K.
- Session: SpecMode::Mtp (--spec mtp), greedy-only; drafts=[argmax(logits)]
  + m MTP drafts; verify via batched forward logits; rollback/replay via
  set_pos; snapshot disable when mtp active (or extend snapshot later).
- Validate greedy ids exact vs --spec off; measure acceptance/speed; compare
  MTP draft behavior if reference available (tandem WSL MTP context).
## Notes
- Batch chunks break at snapshot positions; periodic snapshots still exact.
- INF_Q35_BATCH=0 restores token-by-token.
- qwen35moe uses same q35 shaders with count=1.
- Tests must not leave servers/processes running.
