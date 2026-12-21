p=r'docs\ARCHITECTURE.md'; t=open(p,encoding='utf-8').read()
old='**Round 34:** qwen35moe one-submit-per-layer pipeline'
new='''**Round 35:** hybrid prompt-prefix reuse via full state snapshots:
`Runner::snapshot_state/restore_state`; `Qwen35Engine`/`Qwen35MoeEngine` save
used KV prefix (per full-attention slot, `pos*kv_n` floats K+V) + conv state +
delta state under magic `Q35S`; lib.rs helpers stage through a host-visible
coherent `snap_buf` with COMPUTE→TRANSFER / TRANSFER→COMPUTE barriers. Session
stores `state_snapshot: Option<(u32, Vec<u8>)>` at the end of each generate and
restores it when snapshot position == reused prefix length; otherwise qwen35
family resets to 0. Serve test: 12 cached tokens → qwen35 prompt 34 ms vs
158 ms; qwen35moe prompt 68 ms vs 808 ms; identical outputs. Exact-position only,
no disk persistence, empty-prefix `prefill` avoided by Session's len-1 rule.
**Round 34:** qwen35moe one-submit-per-layer pipeline'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('arch updated')
