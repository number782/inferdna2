p='README.md'; t=open(p,encoding='utf-8').read()
t=t.replace('rounds 1–40 done (','rounds 1–41 done (',1)
old='M0 hardware spike, M1 GGUF/tokenizer/dense bring-up'
new="Round 41 added split-GGUF support: `GgufSet` opens all `<base>-0000i-of-0000N.gguf` shards from any shard path, verifies split metadata, merges tensor indexing across shards (metadata from the metadata shard), and `inferdna2 gguf` prints the merged model with `sN` shard tags. On the 2-shard qwen4exp model this lists 912 tensors / 35570.5 MiB including the 21.76 GB shard-2 `per_layer_token_embd.weight`; shard-1 tokenizer works. qwen4exp inference (mHC/PLE/QSA/IQ kernels) is still pending. M0 hardware spike, M1 GGUF/tokenizer/dense bring-up"
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('readme updated')
