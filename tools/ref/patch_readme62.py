p='README.md'; t=open(p,encoding='utf-8').read()
t=t.replace('rounds 1–61 done (','rounds 1–62 done (',1)
old='Round 61 added the qwen4exp MoE block CPU reference'
new="Round 62 added the qwen4exp QSA full-attention step CPU reference `qsa_attention_step`: indexer query + key-pool push + pooled-key scoring + top-k pool/tail selection, gated GQA attention over selected live cells only, and output projection; a hand test covers pos 0 (tail-only) and pos 1 (completed block selected). All qwen4exp layer types now have complete CPU step references (mHC, PLE, QSA attention, GDN, MoE); engine tests 21 (qwen4exp 16). q4 plan unchanged (912/912 roles). Remaining: QSA GPU attention/selection, GDN GPU, grouped MoE GPU, MTP, engine wiring; qwen35moe grouped prefill/batched verify. Round 61 added the qwen4exp MoE block CPU reference"
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('readme updated')
