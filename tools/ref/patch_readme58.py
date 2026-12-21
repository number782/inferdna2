p='README.md'; t=open(p,encoding='utf-8').read()
t=t.replace('rounds 1–57 done (','rounds 1–58 done (',1)
old='Round 57 added the qwen4exp QSA lightning-indexer GPU score kernel'
new="Round 58 added the qwen4exp Gated DeltaNet single-token CPU reference `gdn_step`: fused `attn_qkv_gate` (12288 → qkv 8192 + z 4096), fused `ssm_beta_alpha` (32 beta + 32 alpha), kernel-4 causal conv with history + SiLU, per-head L2 norm, delta state [32][128][128] with `hv%groups` sharing, and qwen4exp's sigmoid-gated RMSNorm output (vs Qwen3.5's SiLU gate), then `ssm_out`. A hand-computed small case checks out [1/√2, 1/√2], delta entries and conv history; engine tests 18 (qwen4exp 13). q4 plan unchanged (912/912 roles). Remaining: QSA key-pool/GPU sparse attention, GDN GPU/engine, grouped MoE, MTP, wiring; qwen35moe grouped prefill/batched verify. Round 57 added the qwen4exp QSA lightning-indexer GPU score kernel"
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('readme updated')
