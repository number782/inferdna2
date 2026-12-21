p=r'docs\ARCHITECTURE.md'; t=open(p,encoding='utf-8').read()
old='**Round 63:** qwen35moe verify snapshot trimming.'
new='''**Round 64:** qwen4exp GDN GPU pipeline. `q4_gnorm` (sigmoid gate) +
`q35_conv`/`q35_delta`/`gemv_f32`; GPU test matches CPU `gdn_step` to 1.05e-9
(out), 0 (conv), 3.49e-10 (delta state). Real IQ4_XS/BF16 wiring + forward
engine still open.
**Round 63:** qwen35moe verify snapshot trimming.'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('arch updated')
