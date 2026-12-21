p='README.md'; t=open(p,encoding='utf-8').read()
t=t.replace('rounds 1–42 done (','rounds 1–43 done (',1)
old='M0 hardware spike, M1 GGUF/tokenizer/dense bring-up'
new="Round 43 fixed boundary-snapshot retention across full-reuse/prefix restores: identical requests and mid-prompt restores now keep assistant-header snapshots at or before the restored prefix (merged with newly captured ones, capped at 4). In a 3-turn chat followed by an identical turn3 and a 4th turn: dense cached 0/9/34 → 62/0 (0 ms prompt) → 58/28 (904 ms prompt, previously reset to 0/86 after the repeat); qwen35moe 0/199/222 → 242/0 (0 ms prompt, 76 ms gen) → 244/20 (912 ms prompt); replies unchanged. M0 hardware spike, M1 GGUF/tokenizer/dense bring-up"
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('readme updated')
