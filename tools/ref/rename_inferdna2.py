import os,re,shutil
root=r'S:\work\inf'
# 1. rename crate dirs
for c in ['gguf','model','tokenizer','vulkan','kernels','engine','serve','cli']:
    old=os.path.join(root,'crates','inf-'+c)
    new=os.path.join(root,'crates','inferdna2-'+c)
    if os.path.isdir(old):
        if os.path.isdir(new): shutil.rmtree(new)
        os.rename(old,new); print('renamed',old,'->',new)
# 2. rewrite files under crates
pat_word=re.compile(r'\binf\b')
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
        if n!=t:
            open(p,'w',encoding='utf-8',newline='\n').write(n); changed+=1
print('crate files changed',changed)
# 3. rewrite selected docs
for rel in ['README.md','docs/ARCHITECTURE.md','docs/REQUIREMENTS.md','docs/IMPLEMENTATION_PLAN.md']:
    p=os.path.join(root,rel)
    t=open(p,encoding='utf-8').read()
    n=t.replace('inf_','inferdna2_')
    n=pat_word.sub('inferdna2',n)
    if n!=t:
        open(p,'w',encoding='utf-8',newline='\n').write(n); print('doc changed',rel)
print('done')
