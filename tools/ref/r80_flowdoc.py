p=r'docs/ENGINE_FLOW.md'
s=open(p,encoding='utf-8').read()
s=s.replace('## 4b. Example: muse-glimmer (rounds 70-79, CPU backend)','## 4b. Example: muse-glimmer (rounds 70-80, CPU backend)',1)
old='''  Residual optional levers: fuse wq+wgate/ffn gate+up, SiLU in epilogue,
  Q4_K tiled K/V, DFlash memory/adaptive-k/serve spec, long-context tests,
  Vulkan Muse path.'''
assert old in s
new='''  Round 80 quiet re-measure: warm prompt median 4108.9 ms vs llama 4087.0 ms
  (1.005x; cold first run 24.6 s after idle). Serve `--spec` verified (DFlash
  p2 6.43/6.08 s; prompt-lookup p2 6.73/2.40 s cached 55); serve image
  multi-turn 26.72 -> 3.08 -> 5.16 s outputs match round 76;
  `dflash_long_ring_smoke` base 2049 (ring wrap) deterministic. Q4_K×Q8_K K/V
  kernel implemented but opt-in (`INF_MUSE_Q4K_Q8K=1`) because it flips
  `primes` away from llama; default f32 K/V keeps 4/5 parity. Residual
  optional levers: fusion polish (wq+wgate/ffn gate+up, SiLU in epilogue),
  DFlash reuse/adaptive-k/compressed weights, pool error as Session Err,
  semantic long-context run, Vulkan Muse path.'''
s=s.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='').write(s); print('updated flow doc')
