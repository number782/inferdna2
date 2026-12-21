
# Round 61 handoff (qwen4exp MoE CPU reference)
## Done (round 61)
- qwen4exp.rs + exports: MoeWeights/MoeShape + moe_step + topk_softmax_rows:
  router logits [n_experts] = ffn_gate_inp.x; top n_used desc (index tie) +
  softmax; routed experts: gate/up matvecs [ff], silu(gate)*up, down
  [hidden,ff], accumulate weight; shared: gate_inp_shexp vector dot with x ->
  sigmoid; gate/up/down shexp [se] -> silu(g)*u -> down -> * sigmoid added.
- Plan wording updated.
## Validation
- moe_step_hand_case passes (n_used=1 0.75*s; n_used=2 softmax weights).
- engine 20 (qwen4exp 15 = 5 GPU + 10 CPU), gguf 7, model 1, serve 4,
  tokenizer 1; build clean; q4 plan 912/912, 0 missing; dense 8-gen unchanged.
- qwen35moe no change; round-60 cache stands: p2 prompt 4076.3 ms (13.2 t/s),
  gen 945.7 ms (16.9 t/s, 59.1 ms/step).
## Notes / next (rounds 16-20)
- qwen4exp: CPU refs complete for all layer math (mHC, PLE, QSA score/select/
  key-pool, GDN, MoE); GPU pieces: BF16 GEMV/dequant, extra IQ GEMV, mHC full
  pipeline, PLE full pipeline + table gather, qsa_score. Missing big pieces:
  QSA selection/sparse attention, GDN GPU, grouped MoE GPU, MTP blk.40 +
  hc_head, and the forward engine wiring all of them. Full end-to-end qwen4exp
  remains a multi-round project (needs ~35GB model + 20.75GB PLE table).
- qwen35moe: per-layer cache now 98 slots/layer (u32 offset cap; >4GiB needs
  64-bit offsets). Big wins: grouped prefill / batched MoE verify (design in
  round-56 handoff); MTP remains parity.
- Dense MTP: 1.41x 16-gen / 1.12x 32-gen p2; checkpoint memory ~804 MiB lazy.
- Docs: M6 §2.65 (flags §2.66), m6_validation, README (rounds 1-61), ARCH,
  REQ, PLAN.
