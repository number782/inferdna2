p='README.md'; t=open(p,encoding='utf-8').read()
t=t.replace('rounds 1–59 done (','rounds 1–60 done (',1)
old='Round 59 added the qwen4exp QSA key-pool state'
new="Round 60 improved the qwen35moe expert cache with per-layer slot strides: `layer_stride[l] = align16(gate+up+down)` and `layer_base[l]` replace one uniform stride sized by the IQ4_XS-down layers; expert staging returns absolute byte offsets and the fused IQ kernels are unchanged. Default 4096 MiB now holds 98 slots/layer (was 87; 4055.5 MiB, per-slot total 41.38 MiB; 99 would exceed the 4 GiB u32 offset cap). p2 54-token prompt 4076.3 ms (13.2 t/s) vs 4140.6 (13.0), gen 945.7 ms (16.9 t/s, 59.1 ms/step) vs 954.5 (16.8), ids exact; 5-token baseline 8-gen and MTP k4 8-gen ids exact. Engine tests 19; q4 plan unchanged (912/912). Round 59 added the qwen4exp QSA key-pool state"
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('readme updated')
