p=r'docs\M6_RESULTS.md'
t=open(p,encoding='utf-8').read()
assert '### 2.45 New defaults/flags' in t
t=t.replace('### 2.45 New defaults/flags','### 2.46 New defaults/flags',1)
add=open(r'tools\ref\round41_m6.md',encoding='utf-8').read().lstrip('\ufeff').rstrip('\n')+'\n\n'
idx=t.index('### 2.46 New defaults/flags')
t=t[:idx]+add+t[idx:]
old='''- Round 40: fast state snapshots — `snap_buf` prefers host-CACHED coherent
  memory (save 434→24 ms dense; moe 35 ms) + batched region copies (4 submits
  vs 18/22; in-memory layout K-group then V-group) + `INF_SNAP_DEBUG=1` timing.
  Re-measured 3-turn chat: dense prompt 444/946/900 ms (cached 0/9/34); moe
  11335/1096/938 ms (cached 0/199/222); outputs identical. Round-39 prompt
  times superseded.'''
new='''- Round 40: fast state snapshots — `snap_buf` prefers host-CACHED coherent
  memory (save 434→24 ms dense; moe 35 ms) + batched region copies (4 submits
  vs 18/22; in-memory layout K-group then V-group) + `INF_SNAP_DEBUG=1` timing.
  Re-measured 3-turn chat: dense prompt 444/946/900 ms (cached 0/9/34); moe
  11335/1096/938 ms (cached 0/199/222); outputs identical. Round-39 prompt
  times superseded.
- Round 41: split-GGUF loader `GgufSet` + merged `inferdna2 gguf`: opens all
  `<base>-0000i-of-0000N` shards from any shard path, verifies split.no/count,
  unique tensor index across shards, metadata from the metadata shard,
  `tensor/tensor_with_shard/tensor_bytes/tensors/total_tensors/total_bytes`.
  qwen4exp 2-shard model: 912 tensors, 35570.5 MiB; shard2
  `per_layer_token_embd.weight [128,160003584] Q8_0` 21.76 GB listed as `s2`;
  shard1 tokenizer works (`"The capital of France is"` → 5 tokens); single-shard
  unchanged; unit test `split_name_parsing`; qwen4exp inference still pending
  (mHC/PLE/QSA/IQ kernels).'''
assert old in t
t=t.replace(old,new,1)
import re
m=re.search(r'Status: \*\*round 40 done[^\n]*', t)
assert m
t=t[:m.start()]+'Status: **round 41 done — split-GGUF `GgufSet` loader + merged `inferdna2 gguf` (qwen4exp 2 shards → 912 tensors, 35570.5 MiB; shard2 21.76 GB `per_layer_token_embd` merged as `s2`; any shard path resolves full set; shard1 tokenizer works; single-shard unchanged; qwen4exp inference pending); round 40 fast hybrid state snapshots; round 39 multi-turn chat reuse; round 38 dual prefill/end snapshots; round 37 spec rejection sampling + adaptive draft length; round 36 qwen35moe 4096 MiB cache + real chat template; round 35 hybrid state-snapshot reuse; round 34 qwen35moe one-submit pipeline; round 33 qwen35moe LRU expert cache; round 32 qwen35moe Vulkan engine; round 31 qwen35 Vulkan engine; round 30 qwen35 CPU backend; round 29 rename to `inferdna2`; round 28 CPU reference + Q6_K dequant fix; round 27 IQ4_XS scales_l fix; round 25 CPU-share Q4_K/Q6_K. See §2.29/§2.31/§2.32/§2.33/§2.34/§2.35/§2.36/§2.37/§2.38/§2.39/§2.40/§2.41/§2.42/§2.43/§2.44/§2.45/§2.46/§5**'+t[m.end():]
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('M6 round41 inserted')
