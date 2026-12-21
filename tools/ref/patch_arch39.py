p=r'docs\ARCHITECTURE.md'; t=open(p,encoding='utf-8').read()
old='**Round 38:** Session keeps two hybrid state snapshots'
new='''**Round 39:** multi-turn chat reuse via assistant-header boundary snapshots:
`assistant_header_ends` finds `<|im_start|>assistant\\n` token positions;
`Runner::prefill_with_snapshots` saves hybrid state after each selected token
count during suffix prefill; Session keeps at most the last 4 boundary
snapshots (no logits) and tries end → prefill → boundary candidates. 3-turn
serve chat: dense cached 0/9/34 (turn3 prompt 1928→1228 ms); qwen35moe cached
0/199/222 (turn1 11730 ms; turn2 1503 ms for 21 new; turn3 1352 ms for 20 new).
Boundary snapshots are exact-position only; capture cost during prefill is
included in prompt time.
**Round 38:** Session keeps two hybrid state snapshots'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('arch updated')
