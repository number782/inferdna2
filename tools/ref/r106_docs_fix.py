# Remaining round-106 docs (after r106_docs.py stopped at ENGINE_FLOW anchor).

def rep(s, old, new, path=''):
    assert old in s, f'{path}: anchor not found: {old[:90]!r}'
    return s.replace(old, new, 1)

# ENGINE_FLOW
p = 'docs/ENGINE_FLOW.md'
s = open(p, encoding='utf-8').read()
s = rep(s, '## 4b. Example: muse-glimmer (rounds 70-105,', '## 4b. Example: muse-glimmer (rounds 70-106,', p)
old = '  ms/stage). `docs/MUSE_LAYER_OFFLOAD.md`; M6 2.109 / `round105_handoff.md`.'
s = rep(s, old, old + '''
- Round 106 Qwen4 GPU-decided MoE + deferred GDN/QSA-ffn: `moe_select`
  (256-thread top-8 + lane-0 softmax/DLD/CPU-LRU cache, 64-word meta),
  `moe_cache_copy` (arena->cache uvec4; 7.0-7.25 GB/s = PCIe ceiling),
  meta-driven `gemv_iq_gateup_dev`/`gemv_iq_down8_dev`/
  `gemv_iq_extra_batch_dev`/`moe_reduce_mix_dev` (`gen_dev_moe.py`);
  `router_dev`, `moe_meta`, device cache state, 8-slot ring; `gdn_layer_gpu`
  and `qsa_ffn_moe_gpu` deferred; syncs/token ~51 -> ~13. 48-gen 33.7/34.3
  vs host r105 35.5/35.9 ms; greedy ids exact (8/24/48-gen), logits drift
  2-3e-6 (GPU exp vs CPU expf; ws <= 1.49e-8); `INF_QWEN4_HOST_MOE=1` keeps
  bit-exact r105. `docs/MUSE_LAYER_OFFLOAD.md`; M6 2.110 /
  `round106_handoff.md`.''', p)
open(p, 'w', encoding='utf-8', newline='').write(s)

# QWEN4_ORACLE
p = 'docs/QWEN4_ORACLE.md'
s = open(p, encoding='utf-8').read().rstrip() + '''

## Round 106: GPU-decided MoE + deferred GDN/QSA-ffn (ids exact, logits 2-3e-6)
- Router top-8 + softmax + expert-cache LRU on GPU (`moe_select`), device
  cache fill (`moe_cache_copy`, 7.0-7.25 GB/s), meta-driven gate/up/down/
  reduce kernels (`gen_dev_moe.py`). GDN layers are one deferred ring submit;
  QSA ffn+MoE deferred after host QSA attention; syncs/token ~51 -> ~13.
- 48-gen: **33.7/34.3** vs host r105 35.5/35.9 ms (~1.8-2.5 ms/token);
  prompt neutral 289-292 ms (copy-bound; 320 cold misses = 432 MB, steady
  20-65/token on 90 slots).
- Greedy ids exact: 8-gen [11751,13,561,6511,314,9338,369,11751]; 24-gen
  ids identical; 48-gen greedy text identical. **Logits are not bit-exact:**
  17.591293/16.203793/16.121712 vs 17.591295/16.203796/16.121712; GPU exp
  vs CPU expf in the softmax (ws <= 1.49e-8; select ids/cache match CPU LRU
  over 20 near-tie steps; DLD6 ids/n_used/tail match). `INF_QWEN4_HOST_MOE=1`
  or `INF_QWEN4_GPU_TRACE=1` -> bit-exact r105 path. `INF_GPU_POLL=0` ids
  exact; `INF_QWEN4_DLD=6` works; `INF_QWEN4_MOE_STATS=1` miss stats.
- Selection kernel history: single-thread 12.1 ms/token -> 256-thread top-8
  ~0.2-0.5 ms/token.
'''
open(p, 'w', encoding='utf-8', newline='').write(s)

for path, txt in [
    ('docs/REQUIREMENTS.md', '''

**Round 106 (GPU-decided MoE + deferred GDN/QSA-ffn; M6 2.110).** Router top-8/softmax/expert-cache LRU/cache fill move to the GPU: `moe_select` (256-thread shared-mem top-8, lane-0 softmax/DLD/CPU-LRU-equivalent cache, 64-word meta/layer), `moe_cache_copy` (arena->cache uvec4; 7.0-7.25 GB/s = PCIe ceiling; arena imported STORAGE_BUFFER|TRANSFER_SRC), `gemv_iq_gateup_dev`/`gemv_iq_down8_dev`/`gemv_iq_extra_batch_dev` (gen_dev_moe.py; meta offsets/n_used; grid z=8), `moe_reduce_mix_dev`. `Qwen4Gpu`: `router_dev`/`mhc_router_logits_set`, `moe_meta`, device cache state, 8-slot async ring, `record_moe_gpu`, `gdn_layer_gpu` (whole GDN layer deferred), `qsa_ffn_moe_gpu` (deferred after host QSA attention); syncs/token ~51 -> ~13. 48-gen A/B: GPU 33.7/34.3 vs host r105 35.5/35.9 ms (~1.8-2.5 ms/token); prompt neutral 289-292 ms (copy-bound: 320 cold misses = 432 MB; steady 20-65/token on 90 slots). Greedy ids exact (8/24/48-gen; 24-gen ids identical); **logits drift 2-3e-6** (17.591293/16.203793/16.121712 vs 17.591295/16.203796/16.121712) from GPU exp vs CPU expf in the softmax (ws <= 1.49e-8; CPU-model ids/cache exact over 20 near-tie steps); `INF_QWEN4_HOST_MOE=1`/trace keep the bit-exact r105 path. `INF_GPU_POLL=0` ids exact; DLD6 works; `INF_QWEN4_MOE_STATS=1` miss stats. New ignored `qwen4_select_copy_bench`. Tests: engine 45 + 12 ignored, gguf 7, model 1, serve 6, tokenizer 2. `tools/ref/round106_handoff.md`.
'''),
    ('docs/IMPLEMENTATION_PLAN.md', '''

**Round 106 (GPU-decided MoE + deferred GDN/QSA-ffn; M6 2.110).** `shaders/moe_select.comp`, `moe_cache_copy.comp`, `moe_reduce_mix_dev.comp`, `gemv_iq_*_dev.comp` (via `tools/ref/gen_dev_moe.py`); `FwdKernels` fields; `qwen4_gpu.rs` `router_dev`/`mhc_router_logits_set`/`moe_meta`/`cache_ids_dev`/`cache_tick_dev`/ring/`record_moe_gpu`/`gdn_layer_gpu`/`qsa_ffn_moe_gpu`; `qwen4_cpu.rs` `gpu_moe` branch; ignored `qwen4_select_copy_bench`. Greedy ids exact; logits drift 2-3e-6 from GPU exp; ~1.8-2.5 ms/token.
'''),
    ('docs/m6_validation.txt', '''

Round 106 (GPU-decided MoE + deferred GDN/QSA-ffn; M6 2.110)
- New kernels: `moe_select` (local 256, 4 bindings, 40 B push): parallel top-8
  (shared-mem reduction; logit desc, id asc ties), lane-0 top-8 softmax +
  DLD k renorm + exact host-LRU-equivalent cache update; meta 64 u32/layer
  (gate_off[8], down_off[8], ids[8], miss_mask, n_used, slots[8], ws bits,
  miss_count). `moe_cache_copy` (local 256, 5 bindings, 20 B push): uvec4
  arena->cache fill for misses; grid ceil(max matrix bytes/4096) x 24.
  `gemv_iq_gateup_dev` (4 bindings, 32 B push), `gemv_iq_down8_dev`
  (4, 36), `gemv_iq_extra_batch_dev` (5, 36; gate/up and down via off_kind),
  `moe_reduce_mix_dev` (5, 12); generated by `tools/ref/gen_dev_moe.py` from
  the r105 kernels; grid z=8; w_offs/n_used from meta. Shared fused Q8
  gate/up + shared down + extra-layer shared old path unchanged.
- `Qwen4Gpu`: `router_dev` + `mhc_router_logits_set`; `moe_meta` (40x64 u32)
  + `moe_meta_host` (debug); `cache_ids_dev` init 0xFFFFFFFF, `cache_tick_dev`
  init 0; select/copy/dev descriptor sets; `moe_clock`; 8-slot ring
  (`ring_cmds`/`ring_fences`/`ring_pending`/`ring_next`, `ring_acquire`/
  `ring_submit`); `record_moe_gpu`; `gdn_layer_gpu`; `qsa_ffn_moe_gpu`;
  `gdn_delta_gnorm`/`dispatch_dev` take cmd; arena import usage now
  TRANSFER_SRC|STORAGE_BUFFER.
- `qwen4_cpu`: `gpu_moe = gpu.gpu_moe_on()` (default; false under
  INF_QWEN4_HOST_MOE=1 or INF_QWEN4_GPU_TRACE=1 or router_n>256); GDN ->
  `gdn_layer_gpu`; QSA -> `qsa_mix_pipe` (sync host attention) then
  `qsa_ffn_moe_gpu`; `dld_k` pub(crate); `INF_QWEN4_MOE_STATS=1` prints
  per-layer miss counts via `read_moe_stats`.
- Correctness: `qwen4_select_copy_bench` (ignored): 20 near-tie steps ->
  GPU top-8 ids and cache state (ids/tick/slots/miss/offsets) exact vs CPU
  model; DLD6 ids/n_used/ws-tail exact; ws max diff 1.49e-8 (GPU exp vs CPU
  expf; UCRT expf is 1 ulp below correctly rounded on ~8e-5 of inputs).
  End-to-end: greedy ids `[11751,13,561,6511,314,9338,369,11751]`, 24-gen
  ids identical to r105, 48-gen greedy text identical. Logits 17.591293/
  16.203793/16.121712 vs 17.591295/16.203796/16.121712 (2-3e-6 drift).
  `INF_QWEN4_HOST_MOE=1` -> 17.591295/16.203796/16.121712 + exact ids
  (bit-exact r105 path); trace path old (280 moe lines / 7 tokens);
  INF_GPU_POLL=0 new path ids exact; DLD6 runs.
- Perf: 48-gen A/B (same window): GPU 33.7/34.3 vs host r105 35.5/35.9 ms
  (earlier window 33.9/34.0/34.2 vs 35.2/35.9/36.7) -> ~1.8-2.5 ms/token
  (~5-6%). Prompt neutral 289-292 ms (first token 320 cold misses x 1.35 MB
  = 432 MB copy at ~7 GB/s). Copy bench: 1 miss 0.191 ms (7.09 GB/s),
  8 misses 1.55 ms (6.98 GB/s) = PCIe ceiling; old DMA ~6.5 GB/s.
  Misses over 24 gen (stats): 133,82,127,68,50,44,54,43,66,61,32,42,84,34,
  35,46,24,65,28,21,23,23,26,24.
- Selection kernel: single-thread was 12.1 ms/token (0.3 ms/layer); 256-thread
  top-8 ~0.2-0.5 ms/token (8-gen new path 49.3 -> 38.4 ms in that window).
- Tests: cargo test --release --workspace green: engine 45 passed + 12
  ignored (new ignored `qwen4_select_copy_bench`), gguf 7, model 1, serve 6,
  tokenizer 2.
'''),
]:
    with open(path, 'a', encoding='utf-8', newline='') as f:
        f.write(txt)

p = r'S:\work\inf\crates\inferdna2-engine\src\capabilities.rs'
s = open(p, encoding='utf-8').read()
old = 'deferred MoE submit (48-gen 37.7->35.1-37.3 ms; exact); mHC fusion negative; see docs/MUSE_LAYER_OFFLOAD.md" },'
new = 'deferred MoE submit (48-gen 37.7->35.1-37.3 ms; exact); mHC fusion negative; round 106 GPU-decided MoE (top-8 + LRU + device cache fill) + deferred GDN/QSA-ffn (48-gen 33.7-34.3 ms; ids exact, logits 2-3e-6 from GPU exp; exact host fallback); see docs/MUSE_LAYER_OFFLOAD.md" },'
assert old in s
s = s.replace(old, new, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)
print('r106 remaining docs updated')
