p='README.md'; t=open(p,encoding='utf-8').read()
t=t.replace('rounds 1–52 done (','rounds 1–53 done (',1)
old='Round 52 added qwen4exp extra IQ GPU GEMV'
new="Round 53 added the qwen4exp mHC GPU pipeline: `mhc_norm` (per-stream RMSNorm with folded gamma), `mhc_lo` (1/hc fused down+inject split + SiLU), `mhc_mixed` (gated mean over streams) and `mhc_combine` (2·sigmoid(inject) scatter add) plus existing `gemv_q8k0` for the Q8_0 down [260,8192]/up [8192,256] projections with explicit pipeline barriers. A GPU test at real geometry (hc=4, hidden=2048, rank=256, Q8_0-encoded synthetic weights) matches the CPU reference (`mhc_mix`/`mhc_combine`): max mixed diff 3.87e-7, max residual diff 2.38e-7; engine tests 10. q4 plan unchanged (912/912 roles); PLE/QSA/GDN/grouped MoE/MTP still open; dense 8-gen ids unchanged. Round 52 added qwen4exp extra IQ GPU GEMV"
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('readme updated')
