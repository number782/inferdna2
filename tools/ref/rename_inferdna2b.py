import os,re
root=r'S:\work\inf'
pat_word=re.compile(r'\binf\b')
# 1. root Cargo.toml members
p=os.path.join(root,'Cargo.toml'); t=open(p,encoding='utf-8').read()
t=t.replace('"crates/inf-gguf"','"crates/inf-gguf"')
for c in ['model','tokenizer','vulkan','kernels','engine','serve','cli']:
    t=t.replace(f'"crates/inf-{c}"',f'"crates/inferdna2-{c}"')
open(p,'w',encoding='utf-8',newline='\n').write(t)
# 2. rewrite all text files under crates (incl inf-gguf dir)
changed=0
for dp,dn,fn in os.walk(os.path.join(root,'crates')):
    if 'target' in dp.split(os.sep): continue
    for f in fn:
        if not f.endswith(('.rs','.toml','.comp','.json','.md','.txt')): continue
        p=os.path.join(dp,f)
        try: t=open(p,encoding='utf-8').read()
        except UnicodeDecodeError: continue
        n=t.replace('inf_','inferdna2_')
        n=pat_word.sub('inferdna2',n)
        # inf-gguf dir kept: dependency paths still ../inf-gguf
        n=n.replace('../inferdna2-gguf','../inf-gguf')
        if n!=t:
            open(p,'w',encoding='utf-8',newline='\n').write(n); changed+=1
print('crate files changed',changed)
# 3. rename qwen35_ref bin
p=os.path.join(root,'crates','inferdna2-cli','Cargo.toml'); t=open(p,encoding='utf-8').read()
t=t.replace('name = "qwen35_ref"','name = "inferdna2-qwen35-ref"')
open(p,'w',encoding='utf-8',newline='\n').write(t)
# 4. docs
for rel in ['README.md','docs/ARCHITECTURE.md','docs/REQUIREMENTS.md','docs/IMPLEMENTATION_PLAN.md']:
    p=os.path.join(root,rel); t=open(p,encoding='utf-8').read()
    n=t.replace('inf_','inferdna2_')
    n=pat_word.sub('inferdna2',n)
    n=n.replace('../inferdna2-gguf','../inf-gguf')
    if n!=t:
        open(p,'w',encoding='utf-8',newline='\n').write(n); print('doc changed',rel)
print('done')
