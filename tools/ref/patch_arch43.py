p=r'docs\ARCHITECTURE.md'; t=open(p,encoding='utf-8').read()
old='**Round 42:** qwen35moe cache-cap resilience'
new='''**Round 43:** boundary-snapshot retention: Session keeps old assistant-header
boundary snapshots with `pos <= reuse` across full-reuse/prefix restores, merges
them with newly captured suffix boundaries (sorted, deduped, max 4). Fixes an
identical request clearing boundaries so a following chat extension reset to 0.
3-turn chat + identical turn3 + turn4: dense cached 0/9/34 → 62/0 (0 ms) →
58/28 (904 ms, previously reset to 0/86); qwen35moe 0/199/222 → 242/0 (0 ms,
76 ms gen) → 244/20 (912 ms); replies unchanged.
**Round 42:** qwen35moe cache-cap resilience'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('arch updated')
