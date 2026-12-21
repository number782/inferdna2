p=r'docs\ARCHITECTURE.md'
t=open(p,encoding='utf-8').read()
marker='## 7. KV cache and attention'
spec='''### 6.6 CPU-share of missed MoE experts (round 25; opt-in)

Motivation (round-24 spike): one AVX2 Q4_K expert is ~1.5x slower than a 6.9
GB/s upload, but batched multi-thread Q4_K reaches 0.36-0.44x upload time; when
decode is upload-bound (Q4_K_M with a small cache), moving some misses to the CPU
removes PCIe traffic from the critical path. Implementation:

- `cpu_share.rs`: AVX2+FMA + scalar Q4_K/Q6_K dot kernels and a persistent
  per-worker-channel pool. Layer work is split into row-range tasks
  (`GateUp`: act[r]=silu(gate_r.x)*(up_r.x); `Down`: out[r]=down_r.act), so
  1-2 experts can use several workers.
- `MoeEngine` keeps CPU-readable host pointers for all expert arenas (imported
  and fallback). `append_pre_attn` copies the ffn-norm input `xn` (h f32, 8-10
  KB) to a mapped host buffer with the router readback.
- `resolve_and_stage_ex` assigns misses on CPU-capable layers (gate/up/down all
  Q4_K/Q6_K) to the CPU: no slot, no upload, counted as a cache miss; hits stay
  on GPU; other misses use the normal LRU slot + upload path. Default policy:
  engage when a layer has >= 2 misses, take at most 1 expert/layer
  (`INF_CPU_SHARE_MIN/MAX`); this keeps CPU work under the GPU/upload window.
- Qwen3 decode (`decode_token_qwen_cpu_share`): phase A submits GPU FFN for
  hits/uploaded misses asynchronously; the pool computes CPU misses from the
  arena while the GPU runs; after a fence wait the weighted CPU outputs are
  folded into an h-float partial, copied to the device and added to `x`
  (`set_add_cpu`), then the next pre-attn/router or head is submitted. Layers
  with no CPU work use the normal one-command path. `--cpu-share <threads>`
  enables it (0 = off, default); models with no CPU-capable layers auto-disable
  and keep the normal path (ERNIE/IQ remain GPU-only until IQ CPU kernels land).
- Measured (Qwen3-30B-A3B-Q4_K_M, p2, ctx4096 q8, 24 slots/layer, 64-gen):
  baseline 5864.5 ms (91.6 ms/tok, 24507 MB uploaded) -> `--cpu-share 4`
  4009.6 ms (**62.7 ms/tok, 1.46x**, 18991 MB uploaded, -22.5 %), ids identical;
  CPU 2045 experts / 1473.7 ms wall overlapped. All-miss CPU (`max=8`) is slower
  (80.7 ms/tok at 16-gen): in-engine CPU expert ~0.67 ms vs 0.42 ms upload, so
  only a capped share that hides under GPU time wins; IQ3_XXS (high hit, ~36
  MB/tok) has little upload to remove. Next: IQ3_XXS/IQ3_S/IQ4_XS CPU kernels
  and the ERNIE CPU-share loop; lower per-layer pool dispatch overhead.

'''
assert marker in t
t=t.replace(marker, spec+marker,1)
old2='''> **Measured revisions (M3/M4/M6, RX 6600M `gfx1032`, 16K ctx):** **round 24'''
new2='''> **Measured revisions (M3/M4/M6, RX 6600M `gfx1032`, 16K ctx):** **round 25
> (CPU-share):** `--cpu-share 4` on Qwen3-30B Q4_K_M (ctx4096 q8, 24 slots,
> 64-gen) cuts decode **91.6 -> 62.7 ms/tok (1.46x)**, upload 24507 -> 18991 MB
> (-22.5 %), greedy ids identical; default policy takes one miss per layer with
> >=2 misses (all-miss CPU is slower: CPU 0.67 ms/expert vs 0.42 ms upload).
> Auto-disables on IQ-only models (ERNIE/30B IQ) until IQ CPU kernels exist.
> **round 24'''
assert old2 in t
t=t.replace(old2,new2,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('arch updated')
