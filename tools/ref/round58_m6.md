### 2.62 Round 58: qwen4exp Gated DeltaNet (`gdn_step`) CPU reference

**Goal.** GDN is the dominant layer type in qwen4exp (30 of 40 main layers,
full attention every 4th). Port the complete single-token layer math from
`build_layer_attn_linear` / `build_qkvz` / `build_norm_gated` (reusing the
validated Qwen3.5 delta-rule formulas from the round-28 CPU oracle, with
qwen4exp's fused tensors and sigmoid output gate) as a tested CPU reference.

**What landed** (`qwen4exp.rs`, exported from the engine):
- **`GdnWeights` / `GdnShape` / `GdnState` / `gdn_step(x, w, sh, st, eps)`**:
  - fused `attn_qkv_gate` [12288,2048] matvec: qkv = first 8192 (`q` 2048 =
    groups 16 × state 128, `k` 2048, `v` 4096 = rank 32 × state 128), z = next
    4096;
  - fused `ssm_beta_alpha` [64,2048]: beta rows 0..rank, alpha rows
    rank..2·rank; `beta = sigmoid(beta)`, `gate = softplus(alpha + dt) * a`,
    decay `exp(gate)`;
  - depthwise causal conv `ssm_conv1d` [4,8192] F32 (history `(K-1)=3` per
    channel, updated in place) + SiLU; split q/k/v;
  - per-head L2 norm of q/k (128-dim, `1/sqrt(Σx²+eps)`);
  - gated delta state `[rank][state][state]` (two v-heads share a k-head via
    `hv % groups`): `row *= dec`; `delta = (v - row·k) * beta`;
    `row += delta * k`; `out = (row·q) / sqrt(state)`;
  - gated RMSNorm per v-head with `ssm_norm` [128] and **`sigmoid(z)`** output
    gate (qwen4exp's one numerical difference from Qwen3.5's SiLU gate);
  - `ssm_out` [2048,4096] matvec → `[hidden]` (to be combined by mHC).
- `inferdna2 q4` plan wording updated: GDN single-token CPU reference
  implemented; missing GDN GPU/engine, QSA key-pool/sparse attention, grouped
  MoE, MTP, wiring.

**Test** (engine qwen4exp **13** = 5 GPU + 8 CPU; engine total **18**):
- `gdn_step_hand_case`: hidden=2, groups=1, rank=2, state=2, conv=2 (key_dim 2,
  value_dim 4, conv_ch 8, qkv_out 12); q=[0,1], k=[0,1], v=[1,0,0,1], z=0,
  beta logits 0, alpha 0, a=0 (decay 1), norm ones, ssm_out rows
  [1,0,1,0]/[0,1,0,1]. Expects out `[1/√2, 1/√2]` (eps 1e-6 moves it to
  0.7070962; tolerance 1e-4), delta state entries `[1]` and `[7]` =
  `0.5·silu(1)`, all others 0, conv history `[0,1,0,1,1,0,0,1]`.

**Validation.**
- `cargo build --release` clean; `cargo test --workspace` passes: engine **18**,
  gguf 7, model 1, serve 4, tokenizer 1.
- `inferdna2 q4 <shard1>` exit 0: 912/912 roles, 0 missing; plan wording
  updated.
- Dense `--spec off` 8-gen ids unchanged.
- qwen35moe: no code change this round; round-56 baseline stands (p2 prompt
  4140.6 ms/13.0 t/s, gen 954.5 ms/16.8 t/s, 59.7 ms/step).

**Honest status / next.** GDN is CPU-reference only; still no qwen4exp forward
engine. Remaining: QSA key-pool state/GPU sparse attention, GDN GPU kernels
(conv/delta/gnorm are qwen35-style and already exist; qwen4exp differences are
fused qkv+z, fused beta/alpha, sigmoid output gate, BF16 beta_alpha input), MoE
(shared Q8_0 + IQ experts), MTP `blk.40` + hc_head, wiring of mHC/PLE/QSA/GDN/
MoE. Also open: qwen35moe grouped prefill / batched MoE verify.

'''
