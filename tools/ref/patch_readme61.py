p='README.md'; t=open(p,encoding='utf-8').read()
t=t.replace('rounds 1–60 done (','rounds 1–61 done (',1)
old='Round 60 improved the qwen35moe expert cache'
new="Round 61 added the qwen4exp MoE block CPU reference `moe_step`: router logits, top-k softmax, routed experts `down(SiLU(gate·x)·(up·x))` weighted, shared expert gated by `sigmoid(dot(x, ffn_gate_inp_shexp))`; hand test covers `n_used=1` and `n_used=2` softmax weights. All qwen4exp layer types now have CPU references (mHC, PLE, QSA, GDN, MoE) alongside the GPU pieces; engine tests 20 (qwen4exp 15). q4 plan unchanged (912/912 roles). Remaining: QSA GPU selection/sparse attention, GDN GPU/engine, grouped MoE GPU, MTP, wiring; qwen35moe grouped prefill/batched verify. Round 60 improved the qwen35moe expert cache"
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('readme updated')
