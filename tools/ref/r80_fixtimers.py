p=r'crates/inferdna2-engine/src/muse_cpu.rs'
s=open(p,encoding='utf-8').read()
for a,b in [
 ('t_qkv += q_norm + q_quant + q_proj + q_post;','t_qkv = q_norm + q_quant + q_proj + q_post;'),
 ('t_wo += w_quant + w_gemm + w_post;','t_wo = w_quant + w_gemm + w_post;'),
 ('t_ffn += f_norm + f_quant + f_gu + f_silu + f_qact + f_down + f_post;','t_ffn = f_norm + f_quant + f_gu + f_silu + f_qact + f_down + f_post;')]:
    assert a in s, a
    s=s.replace(a,b,1)
open(p,'w',encoding='utf-8',newline='').write(s); print('fixed')
