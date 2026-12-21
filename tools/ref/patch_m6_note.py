p=r'docs\M6_RESULTS.md'
t=open(p,encoding='utf-8').read()
marker='**Next:** IQ3_XXS/IQ3_S/IQ4_XS CPU GEMV kernels + ERNIE CPU-share loop; reduce'
note='''- Attempted IQ CPU port (scalar IQ3_XXS/IQ3_S/IQ4_XS kernels added in
  `cpu_share.rs`, ERNIE `decode_token_ernie_cpu_share` loop): **disabled after
  the first test**. ERNIE 16-gen greedy ids diverged from baseline and scalar IQ
  cost was ~12 ms/expert wall (vs 0.76 ms upload for 5.21 MiB), giving 4.7 t/s vs
  17.3 t/s baseline. `supported()` therefore remains Q4_K/Q6_K only; the IQ
  kernels and ERNIE loop are left compiled but unreachable (`--cpu-share` on
  ERNIE logs auto-disable), to be validated against a per-expert reference and
  vectorized in the next round. (After the revert, an ERNIE retry hit the same
  VRAM auto-fit 35-slot/small-host-alloc failure seen on Q4_K_M; the earlier
  ERNIE benchmark ran at 34 slots/layer.)
'''
assert marker in t
t=t.replace(marker, note+marker,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('note inserted')
