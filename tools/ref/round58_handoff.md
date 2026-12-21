
# Round 58 handoff (qwen4exp GDN CPU reference)
## Done (round 58)
- qwen4exp.rs + exports: GdnWeights/GdnShape/GdnState + gdn_step:
  * qkv_gate [conv_ch+value_dim, hidden] -> qkv = q (groups*state), k
    (groups*state), v (rank*state), z (value_dim).
  * beta_alpha [2*rank, hidden]: beta 0..rank, alpha rank..2rank; b=sigmoid,
    gate=softplus(alpha+dt)*a.
  * conv1d [conv_ch, conv] F32; history [conv_ch][conv-1]; SiLU.
  * L2 norm per head (state dims) q/k with eps.
  * delta [rank][state][state]; hv%groups; row*=exp(gate); delta=(v-row.k)*b;
    row+=delta*k; out=row.q/sqrt(state).
  * gated RMSNorm per v head: out*r*norm[d]*sigmoid(z) (NOT silu; qwen4exp
    difference); ssm_out [hidden, value_dim].
## Validation
- gdn_step_hand_case passes (out 0.7070962 vs 1/sqrt2 tol 1e-4; delta[1]/[7]
  0.5*silu(1); conv_hist [0,1,0,1,1,0,0,1]).
- engine 18 (qwen4exp 13 = 5 GPU + 8 CPU), gguf 7, model 1, serve 4,
  tokenizer 1; build clean; q4 plan 912/912, 0 missing; dense 8-gen unchanged.
## Notes / next
- GDN is CPU reference only. Real tensors: attn_qkv_gate IQ4_XS [2048,12288] ->
  qkv 8192 + z 4096; ssm_beta_alpha BF16 [2048,64] (per token: beta 32 then
  alpha 32); ssm_conv1d F32 [4,8192]; ssm_dt.bias/ssm_a [32]; ssm_norm [128];
  ssm_out Q5_K [4096,2048]; ssm state 128, groups 16, rank 32, inner 4096,
  conv 4; all 30 recurrent blocks + MTP block uses full attention/QSA instead.
- Next GDN GPU: reuse q35_conv/q35_delta/q35_gnorm (they take weights buffer
  offsets + count + state offsets) but need (a) fused qkv+z split (two GEMMs or
  one GEMM 12288 then views), (b) fused beta/alpha BF16 -> f32 or gemv_bf16
  [64,2048], (c) sigmoid output gate instead of silu in gnorm (new q35_gnorm
  variant or flag), (d) delta rule is same as qwen35? qwen4exp beta is per
  v-head and gate per v-head, k/q groups same; q35_delta assumes separate
  alpha/beta buffers and weights offsets; may need new q4_delta or adapt.
- Other next: QSA key-pool state + GPU sparse attention; grouped MoE; MTP
  blk.40 + hc_head; engine wiring (mHC + PLE + QSA/GDN + MoE + MTP).
- qwen35moe grouped prefill/batched verify still open (p2 prompt 4140.6 ms,
  gen 954.5 ms; warm decode 59.7 ms/step); design sketch in round-56 handoff.
- Docs: M6 §2.62 (flags §2.63), m6_validation, README (rounds 1-58), ARCH,
  REQ, PLAN.
