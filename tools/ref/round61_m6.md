### 2.65 Round 61: qwen4exp MoE block (`moe_step`) CPU reference

**Goal.** Complete the qwen4exp layer-type CPU references (mHC, PLE, QSA, GDN)
with the MoE FFN that every main layer and MTP use: 256 routed experts top-8
(IQ1_M/IQ2_XXS/IQ2_XS/IQ3_S/IQ3_XXS/IQ2_S/Q4_K in the real model) plus the
always-on shared expert (512, Q8_0) with its scalar sigmoid gate.

**What landed** (`qwen4exp.rs`, exported from the engine):
- **`MoeWeights` / `MoeShape` / `moe_step(x, w, sh)`** matching
  `build_layer_ffn`: router logits `[n_experts] = ffn_gate_inp·x`, top-`n_used`
  by descending logit (tie: expert index), softmax over the selected logits
  (`expert_weights_scale` absent → 1.0); each routed expert computes
  `down_e(SiLU(gate_e·x) * (up_e·x))` and accumulates weight·output; the shared
  expert computes `down_s(SiLU(gate_s·x) * (up_s·x))` and is added scaled by
  `sigmoid(dot(x, ffn_gate_inp_shexp))` (one scalar per token).
- `inferdna2 q4` plan wording updated: MoE block CPU reference implemented;
  missing grouped/batched MoE GPU/engine, QSA GPU selection/sparse attention,
  GDN GPU/engine, MTP, wiring.

**Test** (engine qwen4exp **15** = 5 GPU + 10 CPU; engine total **20**):
- `moe_step_hand_case`: hidden=2, ff=2, shexp_ff=2, 2 experts, x=[1,0].
  Router rows [2,0]/[0,0] → logits [2,0]; expert 0 gate rows [1,0]/[0,0], up
  rows [0.5,0.5], down identity → `[0.5·s, 0]`; expert 1 all zeros; shared
  `gate_inp` zeros → sigmoid 0.5, gate [1,0], up [0.5,0.5], down identity →
  `[0.25·s, 0]` with `s=silu(1)`. `n_used=1` → `[0.75·s, 0]`;
  `n_used=2` → weight `e²/(e²+1)` on expert 0 → `[w0·0.5·s + 0.25·s, 0]`.

**Validation.**
- `cargo build --release` clean; `cargo test --workspace` passes: engine **20**,
  gguf 7, model 1, serve 4, tokenizer 1.
- `inferdna2 q4 <shard1>` exit 0: 912/912 roles, 0 missing; plan wording
  updated.
- Dense `--spec off` 8-gen ids unchanged.
- qwen35moe: no code change this round; round-60 per-layer cache stands
  (p2 prompt 4076.3 ms/13.2 t/s, gen 945.7 ms/16.9 t/s, 59.1 ms/step, ids
  exact; MTP k4 8-gen ids exact).

**Honest status / next.** All qwen4exp layer types now have tested CPU
references (mHC, PLE, QSA scoring/selection/key-pool, GDN, MoE) plus GPU pieces
for mHC, PLE, BF16, extra-IQ GEMV, and QSA scoring — but there is still no
qwen4exp forward engine/wiring. Remaining: QSA GPU selection + sparse
attention, GDN GPU, grouped MoE GPU, MTP `blk.40` + hc_head, engine wiring.
Also open: qwen35moe grouped prefill / batched MoE verify (or 64-bit cache
offsets); dense MTP checkpoint memory.

'''
