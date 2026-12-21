p=r'docs\ARCHITECTURE.md'; t=open(p,encoding='utf-8').read()
old='**Round 29:** project and CLI binary renamed'
new='''**Round 30:** qwen35 dense has a CPU fallback backend (`Qwen35Cpu` in
`inferdna2-engine`; `Runner::Qwen35Cpu`; selected by `Session::open` for arch
`qwen35`). `run`/`chat`/`bench`/`serve` work on Qwen3.5-4B at ~2.4 s/token
(16 GiB f32 weights, f32 state, `--kv` ignored, `--spec` rejected, MTP skipped,
no Vulkan hybrid kernels yet). `inferdna2-qwen35-ref` wraps the same type.
**Round 29:** project and CLI binary renamed'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('arch updated')
