p='README.md'
t=open(p,encoding='utf-8').read()
t=t.replace('rounds 1–28 done (','rounds 1–29 done (',1)
old='round 28 added a qwen35 hybrid CPU reference (`inferdna2-qwen35-ref`) validated against llama (exact 8-gen match on Qwen3.5-4B) and fixed an `inferdna2-gguf` Q6_K dequant second-half scales bug - see `docs/M6_RESULTS.md` §2.29/§2.30/§2.31/§2.32).**'
new='round 28 added a qwen35 hybrid CPU reference (`inferdna2-qwen35-ref`) validated against llama (exact 8-gen match on Qwen3.5-4B) and fixed an `inferdna2-gguf` Q6_K dequant second-half scales bug; round 29 renamed the project and CLI binary to **`inferdna2`** - see `docs/M6_RESULTS.md` §2.29/§2.30/§2.31/§2.32/§2.33).**'
assert old in t
t=t.replace(old,new,1)
# insert Name paragraph after the status paragraph (first blank line after line 3-4)
lines=t.splitlines()
for i,l in enumerate(lines):
    if l.startswith('rounds 1–29 done'):
        j=i
        while j<len(lines) and lines[j].strip()!='': j+=1
        note=['', '**Name:** `inferdna2` (renamed from `inf` in round 29). CLI binary: `inferdna2.exe`; qwen35 reference tool: `inferdna2-qwen35-ref.exe`. Workspace crates are `inferdna2-*` (`inferdna2-gguf`, `inferdna2-model`, `inferdna2-tokenizer`, `inferdna2-vulkan`, `inferdna2-kernels`, `inferdna2-engine`, `inferdna2-serve`, `inferdna2-cli`). Internal debug/benchmark env vars keep the legacy `INF_*` prefix, and the `inf-gguf` crate directory keeps its historical path while its package is `inferdna2-gguf`.']
        lines[j:j]=note
        break
t='\n'.join(lines)+'\n'
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('README patched')
