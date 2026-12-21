p='README.md'; t=open(p,encoding='utf-8').read()
t=t.replace('rounds 1–62 done (','rounds 1–63 done (',1)
old='Round 62 added the qwen4exp QSA full-attention step CPU reference'
new="Round 63 trimmed the qwen35moe MTP verify snapshot: `snapshot_verify_state`/`restore_verify_state` copy only conv+delta state of the 30 recurrent layers and skip the append-only KV copy (accepted prefix replayed; positions past new pos never read). Snapshot at pos 54 drops from 85.9 MiB to 62.8 MiB (−27%; ~130→62.8 MiB at pos 1024). MTP k4 ids exact on 5-token 8-gen (10 drafted/7 accepted, rollback) and p2 16-gen (14/14); engine tests 21. q4 plan unchanged (912/912). Round 62 added the qwen4exp QSA full-attention step CPU reference"
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('readme updated')
