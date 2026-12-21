p=r'docs\ARCHITECTURE.md'
t=open(p,encoding='utf-8').read()
old='**Round 28:** a CPU reference for `qwen35`'
new='''**Round 29:** project and CLI binary renamed `inf` → `inferdna2`; workspace
crates `inferdna2-*` (the `crates/inf-gguf` directory keeps its historical path
while its package is `inferdna2-gguf`); qwen35 reference tool
`inferdna2-qwen35-ref`; internal debug env vars keep the legacy `INF_*` prefix.
**Round 28:** a CPU reference for `qwen35`'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('arch updated')
