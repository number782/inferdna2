p=r'docs\STRETCH_STATUS.md'; t=open(p,encoding='utf-8').read()
old='| Grouped prefill / batched MoE verify / 64-bit cache offsets | **Open** | p2 prompt (~4.1 s) dominated by first-token expert fills + per-token sequential submits; design sketch in `tools/ref/round56_handoff.md`. |'
assert old in t
new='''| Prompt read / prefill | **Improved (round 66)** | Chunked layer-major batched prefill: p2 54-token prompt **2858–2926 ms (18.5–18.9 t/s)** vs 3995 ms token (13.5 t/s) = **1.38×**; long 162-token 6891 vs 9481 ms (1.38×); decode unchanged ~59 ms/step (17 t/s). vs llama.cpp same window: read gap −66% → **−49%** (still ~1.96× slower), write **+187%** (2.87× faster). |
| Routed-MoE batching / MTP-active prefill / 64-bit cache offsets | **Open** | Remaining read cost: per-token routed MoE IQ kernels ~0.66 ms/layer/token (~1.4 s) + cold chunk-0 staging ~0.6 s; MTP-active (`--spec mtp`) still token prefill. Design sketch in `tools/ref/round56_handoff.md`; new batch code round 66. |'''
t=t.replace(old,new,1)
t=t.replace('| Verify snapshot | **Improved** |','| Verify snapshot | **Improved** |',1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('status updated')
