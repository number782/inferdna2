p=r'docs\ARCHITECTURE.md'; t=open(p,encoding='utf-8').read()
old='**Round 40:** fast hybrid state snapshots'
new='''**Round 41:** split-GGUF loader `GgufSet` (inf-gguf): detects `<base>-0000i-
of-0000N.gguf` sets from `split.count`/filename, opens all shards from any shard
path, verifies split.no/count and unique tensor names, serves metadata from the
metadata shard and tensor access from the owning shard (`tensor_bytes` points
into each shard's own mmap). `inferdna2 gguf` uses GgufSet and prints the merged
model with per-shard tags. qwen4exp 2-shard model: 912 tensors / 35570.5 MiB
(shard2 21.76 GB `per_layer_token_embd`); shard1 tokenizer works. qwen4exp
inference remains pending (mHC/PLE/QSA/IQ kernels).
**Round 40:** fast hybrid state snapshots'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('arch updated')
