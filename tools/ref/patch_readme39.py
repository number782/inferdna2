p='README.md'; t=open(p,encoding='utf-8').read()
t=t.replace('rounds 1–38 done (','rounds 1–39 done (',1)
old='M0 hardware spike, M1 GGUF/tokenizer/dense bring-up'
new="Round 39 added multi-turn chat prompt reuse: Session scans the prompt for `<|im_start|>assistant\\n` headers and saves state snapshots after each during prefill (`Runner::prefill_with_snapshots`, last 4 kept); snapshots are tried end → prefill → header-boundary. Serve 3-turn chat cached tokens: dense 0/9/34 (turn3 prompt 1928→1228 ms); qwen35moe 0/199/222 (turn1 11730 ms; turn2 1503 ms for 21 new; turn3 1352 ms for 20 new). M0 hardware spike, M1 GGUF/tokenizer/dense bring-up"
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('readme updated')
