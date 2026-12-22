import re
raw=open(r'tools/ref/r86_gpu_reuse.err','rb').read()
for enc in ('utf-16','utf-16-le','utf-8'):
    try:
        s=raw.decode(enc)
        if '[qwen4-gpu] moe' in s: break
    except Exception: pass
lines=[l for l in s.splitlines() if '[qwen4-gpu] moe' in l]
print('moe lines',len(lines))
toks=[]
for i in range(0,len(lines),40):
    chunk=lines[i:i+40]
    if len(chunk)<40: break
    ids=[]
    for l in chunk:
        m=re.search(r'ids=\[([^\]]+)\]',l); ids.append(set(int(x) for x in m.group(1).split(',')))
    toks.append(ids)
print('tokens',len(toks))
for t in range(1,len(toks)):
    hits=sum(len(toks[t][l]&toks[t-1][l]) for l in range(40))
    print(f'token {t} vs {t-1}: {hits}/320 expert hits')
# unique experts per token/layer across tokens
for l in range(0,40,5):
    print('layer',l,[sorted(toks[t][l]) for t in range(len(toks))][:2])
