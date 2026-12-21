
# Round 63 handoff (qwen35moe verify snapshot trimming)
## Done (round 63)
- lib.rs snap helpers pub(crate).
- qwen35moe.rs: snapshot_verify_state/restore_verify_state (header magic
  0x51525646,pos,n_rec,conv_stride,delta_stride; conv+delta of non-full layers
  only); verify_drafts uses it; set_pos rollback uses it; public
  snapshot_state/restore_state unchanged.
- Snapshot pos54: 85.9 MiB -> 62.8 MiB (-27%); pos1024 ~130 -> 62.8 (-52%).
## Validation
- MTP k4 5-token 8-gen ids exact, drafted 10/accepted 7 (rollback exercised);
  p2 MTP k4 16-gen ids exact (14/14); prompt 4198.5 ms, gen 1308.1 ms.
- engine 21, gguf 7, model 1, serve 4, tokenizer 1; build clean; q4 plan
  912/912; dense 8-gen unchanged.
## Notes / next (rounds 18-20)
- qwen35moe MTP still parity; remaining big wins: batched verify/grouped
  prefill or 64-bit cache offsets. Per-layer cache 98 slots/layer; p2 baseline
  prompt 4076.3 ms (13.2 t/s), gen 945.7 ms (16.9 t/s, 59.1 ms/step).
- qwen4exp: all layer CPU refs complete; GPU: BF16, extra-IQ GEMV, mHC, PLE,
  qsa_score. Missing: QSA GPU attention/selection, GDN GPU, grouped MoE GPU,
  MTP, engine wiring on 35.5 GiB/2-shard model. Likely final rounds: either
  bounded GPU piece or cleanup + honest status.
- Docs: M6 §2.67 (flags §2.68), m6_validation, README (rounds 1-63), ARCH,
  REQ, PLAN.
