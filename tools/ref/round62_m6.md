### 2.66 Round 62: qwen4exp QSA full-attention step (`qsa_attention_step`) CPU reference

**Goal.** Close the last qwen4exp layer-type gap: one full QSA attention step
(indexer query/key + key-pool update + top-k pool/tail selection + gated GQA
attention over selected cells only + output projection), combining rounds
56/57/59/61 pieces.

**What landed** (`qwen4exp.rs`, exported from the engine):
- **`QsaAttnWeights` / `QsaAttnShape` / `qsa_attention_step(x, pos, k_hist,
  v_hist, pool, w, sh)`**:
  1. indexer query: `idx_q·x` [idx_h·idx_dim] → `qsa_query_rows` (per-head
     RMSNorm + partial NeoX RoPE at `pos`);
  2. raw indexer key `idx_k·x` pushed into `QsaKeyPool` (a completed kpool
     block is pooled: mean → RMSNorm → RoPE at first member pos);
  3. indexer scores over pooled keys (`qsa_indexer_scores`), top-k block/tail
     cell selection + dense mask (`qsa_select_cells`; tail sentinel stays in
     `sel` but is skipped by attention);
  4. current token Q (per head `q[hd]` then `gate[hd]`), K, V projections;
     per-head Q/K RMSNorm (`q_norm`/`k_norm`) + partial RoPE; gate =
     `sigmoid(gate_logits)`;
  5. GQA (n_head/n_kv groups) attention over selected live cells only
     (`k_hist`/`v_hist` hold previous cells' post-norm/RoPE K and raw V;
     current cell = `n_prev`), softmax, gate multiply, `wo` projection.
  Returns `(out[hidden], selected_cells, mask[n_cells])`.
- `inferdna2 q4` plan wording updated: QSA full-attention CPU reference
  implemented; missing QSA GPU sparse attention/top-k selection, GDN
  GPU/engine, grouped MoE GPU/engine, MTP, wiring.

**Test** (engine qwen4exp **16** = 5 GPU + 11 CPU; engine total **21**):
- `qsa_attention_step_hand_case`: hidden=2, 1 q head, 1 kv head, hd=4,
  idx_h=1 × idx_dim=4, kpool=2, top_k=2, n_rot=2; x=[1,0]; q weights row0
  [1,0], gate logits 0 (sigmoid .5), K weights zero, V row0 [1,0] →
  [1,0,0,0], `wo` row0 picks attn dim 0.
  - pos 0: no completed pool, tail cell [0] → `sel=[0]`, `mask=[0]`, out
    `[0.5, 0]`.
  - pos 1: block 0 completes (cells 0,1) and is selected; `sel=[0,1,2]`
    (pool members + tail sentinel 2), `mask=[0,0]`; both K zero, V
    [1,0,0,0] → mean V same, gate .5 → out `[0.5, 0]`.

**Validation.**
- `cargo build --release` clean; `cargo test --workspace` passes: engine **21**,
  gguf 7, model 1, serve 4, tokenizer 1.
- `inferdna2 q4 <shard1>` exit 0: 912/912 roles, 0 missing; plan wording
  updated.
- Dense `--spec off` 8-gen ids unchanged.
- qwen35moe: no code change this round; round-60 per-layer cache stands
  (p2 prompt 4076.3 ms/13.2 t/s, gen 945.7 ms/16.9 t/s, 59.1 ms/step, ids
  exact; MTP k4 8-gen ids exact).

**Honest status / next.** All qwen4exp layer types now have complete CPU step
references: mHC, PLE, QSA attention (indexer/pool/selection/attention), GDN,
MoE — plus GPU pieces for mHC, PLE, BF16, extra-IQ GEMV and QSA scoring. Still
no qwen4exp forward engine: remaining are QSA GPU attention/selection, GDN GPU,
grouped MoE GPU, MTP `blk.40` + hc_head, and the wiring that runs the 40+1
blocks on the real 35.5 GiB split model. Also open: qwen35moe grouped prefill /
batched MoE verify (or 64-bit cache offsets); dense MTP checkpoint memory.

'''
