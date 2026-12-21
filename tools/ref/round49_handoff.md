
# Round 49 handoff (qwen35moe native MTP + Q3_K MoE)
## Done
- shaders/moe_gate_up_silu_q3k.comp, moe_down_accum_q3k.comp; kernels
  moe_gate_up_q3k/moe_down_q3k (3 bindings, 72 B push). Q3_K layout: hm[32],
  qs[64], scales[12] (6-bit unpacked like ggml/inf-gguf), d f16 @108; per
  32-value sub-block = two 16-value groups.
- qwen35moe.rs: MtpMoe (blk.40) with res pack (~34 MiB: Q8_0 attn/eh/shexp,
  F32 norms/router/gate vecs), Q3_K expert staging (host-visible + device,
  n_used*3*450560 ~10.8 MiB) filled per draft from g.tensor_data_section(),
  f32 MTP KV [max_ctx][512], pending/pending_save/hidden, router/logits host
  ptrs, ~25 sets.
- enable_mtp (builds MtpMoe, zero pending), mtp_forward (cmd A embed+attn+
  router readback; cmd B stage copy+MoE+shared+head), mtp_draft_first/next,
  mtp_available; target forward_token: MTP catch-up at start, normalized
  h_nextn into pending after last layer; reset clears pending/verify;
  supports_state_snapshot = !mtp_active; restore_state clears verify.
- Sequential verify_drafts: snapshot target state + pending_save; forward_token
  per draft with logits; set_pos: restore snapshot (restores base pos) +
  pending_save, replay accepted prefix, set pos. All-accepted no-op.
- Runner: Qwen35Moe arms for verify/mtp_available/enable_mtp/drafts. Session:
  qwen35moe only allows --spec mtp; Mtp enabled for Qwen35Moe runner; help
  updated. Dense paths unchanged.
## Validation (qwen35moe Cyber-Tiel 35B-A3B MTP, greedy, ctx256 unless noted)
- baseline 16-gen (5-token prompt, warm): prompt 809.8 ms, gen 1754.0 ms
  (9.1 t/s; 109.6 ms/step); ids [11751,13,198,760,6511,314,9338,369] x2.
- MTP k4 16-gen: prompt 835.6 ms, gen 1815.7 ms (8.8 t/s; 113.5 ms/step);
  16 drafted/13 accepted (81.2%; MTP-only 10/11); ids exact. Steps 783.3 ms
  (draft 30.1+verify 595.1+rest 158.1; r=2 rollback replay), 535.2 ms
  (draft 24.8+verify 422.6+rest 87.9; r=5), third all accepted. Resident
  variant earlier: 1745.1 ms (9.2 t/s).
- MTP k2 8-gen cold: ids exact; 6 drafted/5 accepted; steps 635.0/358.1 ms.
- default ctx16384 k2 4-gen: prompt 920.3 ms, gen 582.3 ms, 3/2 accepted, ids
  exact [11751,13,198,760]; resident 346 MiB variant OOM'd, staging fits.
- dense regression: p2 16-gen MTP k15 365.8 ms (43.7 t/s), 16/16 accepted, ids
  exact.
- build clean; cargo test --workspace passes (gguf 4, engine 5, serve 4,
  tokenizer 1).
## Notes / next
- Parity only: sequential verify does one full target forward per draft; high
  acceptance cannot pay off without batched MoE verify. Next: grouped/batched
  MoE target verify for qwen35moe (also enables grouped prefill / overlap);
  then MTP becomes a real speedup. Q3_K kernels are single-token MoE only.
- Staging costs ~10 ms per draft block (host 10.8 MiB copy + transfer +
  barrier); resident all-experts (346 MiB) is faster but OOMs default ctx.
- verify_drafts snapshots full target state (~70 MiB host copy) per verify
  step; acceptable for now, can be replaced by GDN checkpoints when batched.
- qwen35moe snapshots disabled while MTP active; --spec prompt/draft/auto
  rejected for qwen35moe.
- Docs: M6 §2.53 (flags §2.54), m6_validation, README (rounds 1-49), ARCH, REQ,
  PLAN.
