p=r'docs\ARCHITECTURE.md'; t=open(p,encoding='utf-8').read()
old='**Round 31:** qwen35 dense now has a Vulkan hybrid engine'
new='''**Round 32:** qwen35moe (35B-A3B) Vulkan engine (`Qwen35MoeEngine`): 40 main
layers (30 Gated DeltaNet + 10 full attention reusing the qwen35 shaders with
n_kv=2), every layer MoE with 256 experts top-8 FFN512 (IQ2_S gate/up via new
`ty=1` branch in `moe_gate_up_silu_iq.comp`; IQ3_XXS / IQ4_XS down via
`moe_down_accum_iq.comp` + `moe_reduce_residual.comp`) and an always-on shared
expert 512 (Q6_K/Q8_0) gated by `sigmoid(ffn_gate_inp_shexp . xn)` (new
`q35_shexp_add.comp`). Bring-up design: mmap'd host data + 2036 MiB resident
VRAM weights + per-layer ~9.4 MiB expert slot uploaded from a host staging
buffer (no cross-token expert cache / overlap / CPU-share; token-by-token
prompt; 2 submits/layer + router readback). MTP `blk.40` skipped; prefix reuse
off; `--spec` rejected. Qwen35moe 16-gen exact vs llama (110–135 ms/token).
**Round 31:** qwen35 dense now has a Vulkan hybrid engine'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('arch updated')
