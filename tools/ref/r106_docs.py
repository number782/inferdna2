# Round 106 docs: GPU-decided MoE (top-k + LRU cache + device cache fill) +
# deferred GDN / QSA-ffn submits.

def rep(s, old, new, path=''):
    assert old in s, f'{path}: anchor not found: {old[:90]!r}'
    return s.replace(old, new, 1)

def rw(p, fn):
    s = open(p, encoding='utf-8').read()
    out = fn(s)
    assert out != s, f'no change in {p}'
    open(p, 'w', encoding='utf-8', newline='').write(out)

def muse(s):
    s = rep(s, '# Muse-Glimmer-1.5-30B layer offload (rounds 95-105)',
            '# Muse-Glimmer-1.5-30B layer offload (rounds 95-106)', 'MUSE')
    s = rep(s, '8-row routed-down batch + deferred MoE submit (round 105)**.',
            '8-row routed-down batch + deferred MoE submit (round 105), GPU-decided MoE (top-8 + LRU cache + device cache fill) + deferred GDN/QSA-ffn (round 106)**.', 'MUSE')
    s = rep(s, 'fixes the fused shared Q8 gate/up kernel, and defers the MoE submit so the\nnext pipe waits for it in queue order (48-gen ~36-37 ms, exact). Details in\nthe round-96..105 sections below.',
            'fixes the fused shared Q8 gate/up kernel, and defers the MoE submit so the\nnext pipe waits for it in queue order (48-gen ~36-37 ms, exact). Round 106\nmoves the router top-8, softmax, expert-cache LRU decision and cache fill to\nthe GPU (no router-logit host read), driving the MoE kernels from per-layer\nmetadata, and defers the GDN and QSA-ffn submits on an async command-buffer\nring (48-gen ~34 ms; greedy ids exact, logits drift 2-3e-6 from GPU exp).\nDetails in the round-96..106 sections below.', 'MUSE')
    add = '''## Round 106: GPU-decided MoE and deferred GDN/QSA-ffn submits

**Why.** Rounds 103/105 removed most submit/wake overhead, but every layer
still read the 256 router logits to the host for top-k + cache lookup: 30 GDN
pipes and 10 QSA projection pipes waited for router/projection vectors, and
the MoE was the only pipe that could be deferred. If the top-8, softmax,
expert-cache LRU and cache fill all run on the GPU, the whole GDN layer and
the QSA ffn+MoE block need no host read and can be recorded into async ring
command buffers; the next host-visible sync (QSA projection pipe, PLE pipe,
head) waits for them in queue order.

**What.**
- `shaders/moe_select.comp` (local 256, 4 bindings, 40 B push): parallel
  top-8 over the 256 logits via shared-memory reduction (logit desc, ties by
  id asc); lane 0 computes the top-8 softmax (max = top1), optional DLD k
  renormalization, and the exact host-LRU-equivalent cache update (hit ->
  tick = clock; miss -> victim = min tick, lowest slot on ties), writing
  per-layer meta (64 u32 words): gate_off[8], down_off[8], ids[8],
  miss_mask, n_used, slots[8], ws[8] (f32 bits), miss_count.
- `shaders/moe_cache_copy.comp` (local 256, 5 bindings, 20 B push): device
  cache fill for missed experts from the host-imported arena (now imported
  with STORAGE_BUFFER as well as TRANSFER_SRC) into cache slots, uvec4
  copies; grid x = ceil(max matrix bytes / 4096), z = 24 (expert k = z/3,
  matrix m = z%3); identical bytes to the old DMA copies. Bench: 1 miss
  0.191 ms (7.09 GB/s), 8 misses 1.55 ms (6.98 GB/s) -- the PCIe ceiling,
  same as the timeout-free DMA engine.
- Device-decided MoE kernels (`tools/ref/gen_dev_moe.py` from the existing
  kernels, so per-row math/reduction stay identical): `gemv_iq_gateup_dev`
  (4 bindings, 32 B push), `gemv_iq_down8_dev` (4 bindings, 36 B push),
  `gemv_iq_extra_batch_dev` (5 bindings, 36 B push, both extra-IQ gate/up
  and down); grid z fixed at 8, experts >= n_used exit, gate/down offsets
  read from meta. `moe_reduce_mix_dev` (5 bindings, 12 B push) reads n_used
  and ws from meta. Shared Q8 gate/up fusion and shared down are unchanged
  (static offsets), as is the extra-layer shared path + `silu_mul_multi`.
- `Qwen4Gpu`: `router_dev` + `mhc_router_logits_set` (router GEMV stays on
  device); `moe_meta` (40 x 64 u32) + `moe_meta_host` (debug); device
  `cache_ids_dev`/`cache_tick_dev` (init 0xFFFFFFFF/0); select/copy/dev sets;
  `moe_clock`; an 8-slot async ring (`ring_cmds`/`ring_fences`/
  `ring_pending`/`ring_next` + `ring_acquire`/`ring_submit`).
  `record_moe_gpu` records select -> barrier -> copy -> barrier -> gate/up
  (+shared) -> barrier -> down (+shared) -> barrier -> reduce.
  `gdn_layer_gpu` records the whole GDN layer (combine -> attn mHC -> GDN ->
  combine -> ffn mHC -> router -> `record_moe_gpu`) in one ring command
  buffer and submits async; `qsa_ffn_moe_gpu` uploads the host attention
  block and records wo + combine + ffn mHC + router + `record_moe_gpu`
  async. `gdn_delta_gnorm`/`dispatch_dev` take a command buffer.
- `qwen4_cpu`: `gpu_moe_on()` default; GDN layers call `gdn_layer_gpu`,
  QSA layers keep the host attention (`qsa_mix_pipe` still syncs for the five
  projection vectors) and then call `qsa_ffn_moe_gpu`; `INF_QWEN4_HOST_MOE=1`
  or `INF_QWEN4_GPU_TRACE=1` keep the round-105 host top-k/cache path
  (`moe`, `gdn_mix_pipe`, `mhc_ffn_pipe` untouched). `dld_k` is shared.
- Sync points per token drop from ~51 waits (30 GDN router + 10 QSA proj +
  10 QSA ffn + head) to ~13 (10 QSA proj, PLE, head). QSA sparse attention
  itself remains a host step; moving it to the GPU would remove the last
  10 waits + `qsa_host`.

**Correctness.**
- `qwen4_select_copy_bench` (ignored test): over 20 steps with near-tie
  logits the GPU top-8 ids and cache state (ids/tick/slots/miss mask/offsets)
  match the CPU model exactly; DLD6 ids/n_used/ws-tail match; softmax ws
  differs by at most 1.49e-8 because GPU `exp` != CPU `expf` (UCRT `expf` is
  itself 1 ulp below correctly rounded on ~8e-5 of inputs, so no GPU exp can
  be bit-identical in general).
- Greedy ids are exact: 8-gen `[11751,13,561,6511,314,9338,369,11751]`;
  24-gen ids identical to round 105; 48-gen greedy text identical.
- Logits are *not* bit-identical: 17.591293 / 16.203793 / 16.121712 vs
  17.591295 / 16.203796 / 16.121712 (drift 2-3e-6 from the 8-way softmax
  weights). `INF_QWEN4_HOST_MOE=1` keeps the bit-exact reference
  (17.591295/16.203796/16.121712, 24-gen exact). This is the first
  non-bit-exact default Qwen4 path; the trade is the GPU top-k/softmax.
- New path ids exact with `INF_GPU_POLL=0`; `INF_QWEN4_DLD=6` runs (GPU DLD
  n_used/ws); trace path still old (280 moe lines / 7 tokens).
- `INF_QWEN4_MOE_STATS=1` prints per-layer miss counts after each token.

**Measured** (loaded desktop; same-window A/B).
- 48-gen, host round-105 vs GPU round-106: host **35.5/35.9** (also
  35.2/35.9/36.7 in the previous window) vs new **33.7/34.3** (also
  33.9/34.0/34.2) ms/step -> **~1.8-2.5 ms/token (~5-6%)**; prompt neutral
  (289-292 ms; first token is copy-bound: 320 cold misses x 1.35 MB =
  432 MB at ~7 GB/s). Greedy 48-gen text identical.
- Breakdown (8-gen, earlier window): single-thread select was **12.1 ms/token
  (0.3 ms/layer)**; rewriting top-8 as a 256-thread reduction cut the new
  path from 49.3 -> 38.4 ms/step and select to ~0.2-0.5 ms/token. Cache copy
  ~9.5 ms over 8 gen with ~40-60 misses/token (cold/transitional) at
  6.8-7.0 GB/s; steady miss counts over 24 gen: 133, 82, 127, 68, 50, 44, 54,
  43, 66, 61, 32, 42, 84, 34, 35, 46, 24, 65, 28, 21, 23, 23, 26, 24 (~20-65
  per token; 90 slots cover the hot set); first prompt token 320 misses,
  then 202/271/153/141.
- Microbench: copy 1 miss 0.191 ms (7.09 GB/s), 8 misses 1.55 ms (6.98
  GB/s); old DMA ~6.5 GB/s. Cache-fill bytes are the same as round 105; the
  win is the removed host reads/top-k/cache work and ~38 fewer syncs.

'''
    s = rep(s, '## What is not done / next steps', add + '## What is not done / next steps', 'MUSE')
    old = '6. **Qwen4 / other engines**: **round 105:'
    i = s.index(old)
    j = s.index('\n', i)
    newline = ('6. **Qwen4 / other engines**: **round 106: GPU-decided MoE + deferred GDN/QSA-ffn.** Router top-8, softmax, '
               'expert-cache LRU and cache fill now run on the GPU (`moe_select` 256-thread parallel top-8 + host-LRU-equivalent '
               'cache state, `moe_cache_copy` arena->cache uvec4 at 7.0-7.25 GB/s = PCIe ceiling, `gemv_iq_gateup_dev`/'
               '`gemv_iq_down8_dev`/`gemv_iq_extra_batch_dev`/`moe_reduce_mix_dev` reading meta; `tools/ref/gen_dev_moe.py`). '
               'GDN layers are one deferred ring submit (attn+GDN+ffn+router+select+copy+MoE); QSA ffn+MoE is deferred after the '
               'host QSA attention. Syncs/token ~51 -> ~13. 48-gen: **33.7/34.3 vs 35.5/35.9 ms** host round-105 (also '
               '33.9-34.2 vs 35.2-36.7; ~1.8-2.5 ms/token); prompt neutral (289-292 ms, copy-bound). Greedy ids exact '
               '(8/24/48-gen); 24-gen ids identical; logits drift 2-3e-6 (17.591293/16.203793/16.121712 vs 17.591295/'
               '16.203796/16.121712) because GPU `exp` != CPU `expf` in the 8-way softmax (ws <= 1.49e-8; CPU model ids/cache '
               'exact over 20 near-tie steps); `INF_QWEN4_HOST_MOE=1`/`INF_QWEN4_GPU_TRACE=1` keep the bit-exact r105 path. '
               'Misses: 320 cold on token 1, then 20-65/token steady on a 90-slot cache (~6-8 ms copy; same bytes as DMA). '
               'New ignored `qwen4_select_copy_bench`; `INF_QWEN4_MOE_STATS=1` miss stats. Remaining lever: move QSA sparse '
               'attention to GPU (last 10 syncs + ~0.7 ms qsa_host); cache slots >90 need u64 cache offsets. Round 105: down8 + '
               'shared-Q8 fix + deferred MoE (~2.3 ms); mHC fusion negative. Round 104: GDN/gate-up fusions; LFU/decay-write '
               'negatives; NODMA DMA ~6 ms/token; GDN near DRAM floor. Research reports')
    s = s[:i] + newline + s[j:]
    return s

rw('docs/MUSE_LAYER_OFFLOAD.md', muse)

def m6(s):
    old = 'Status: **round 105 done:'
    new = '''Status: **round 106 done: GPU-decided MoE + deferred GDN/QSA-ffn submits.** Router top-8 + softmax + exact host-LRU-equivalent expert-cache state now run on the GPU (`moe_select`: 256-thread shared-memory top-8, lane-0 softmax/DLD/cache/meta; 64-word per-layer meta), cache misses are filled by a device copy shader (`moe_cache_copy`: arena->cache uvec4, 20 B push, grid ceil(max_matrix/4096) x 24; bench 7.09/6.98 GB/s = PCIe ceiling; arena imported with STORAGE_BUFFER), and the MoE kernels read offsets/ws/n_used from meta (`gemv_iq_gateup_dev`, `gemv_iq_down8_dev`, `gemv_iq_extra_batch_dev`, `moe_reduce_mix_dev`; generated by `tools/ref/gen_dev_moe.py`). `Qwen4Gpu` gets `router_dev`/`mhc_router_logits_set`, `moe_meta`, device `cache_ids_dev`/`cache_tick_dev`, an 8-slot async ring (`ring_acquire`/`ring_submit`), `record_moe_gpu`, `gdn_layer_gpu` (whole GDN layer in one deferred ring cmd) and `qsa_ffn_moe_gpu` (wo+combine+ffn mHC+router+select+copy+MoE deferred); `gdn_delta_gnorm`/`dispatch_dev` take a cmd. QSA host attention stays sync (10 qsa_mix waits) -> ~13 syncs/token vs ~51 in r105. 48-gen A/B: GPU **33.7/34.3** vs host r105 35.5/35.9 ms (also 33.9-34.2 vs 35.2-36.7; ~1.8-2.5 ms/token, ~5-6%); prompt neutral 289-292 ms (copy-bound; token 1 320 cold misses = 432 MB). Greedy ids exact (8/24/48-gen); 24-gen ids identical; **logits drift 2-3e-6** (17.591293/16.203793/16.121712 vs 17.591295/16.203796/16.121712) from GPU `exp` vs CPU `expf` in the 8-way softmax (ws <= 1.49e-8; CPU-model ids/cache exact over 20 near-tie steps); `INF_QWEN4_HOST_MOE=1`/`INF_QWEN4_GPU_TRACE=1` keep the bit-exact r105 path. New ignored `qwen4_select_copy_bench`; `INF_QWEN4_MOE_STATS=1` miss counts (steady 20-65/token on 90 slots; copy ~6-8 ms, same bytes as DMA). Status: **round 105 done:'''
    s = rep(s, old, new, 'M6')
    oldb = '- Round 105: 8-row routed-down batch + fixed fused shared Q8 + deferred MoE submit (all exact; ~2.3 ms A/B).'
    bullet = '''- Round 106: GPU-decided MoE (top-8 + LRU cache + device cache fill) + deferred GDN/QSA-ffn.
  - `shaders/moe_select.comp`: 256-thread shared-mem top-8 (logit desc, id asc ties), lane-0 top-8 softmax + DLD renorm + exact host-LRU cache update; meta 64 u32/layer: gate_off[8], down_off[8], ids[8], miss_mask, n_used, slots[8], ws f32 bits, miss_count. Single-thread version was 12.1 ms/token (0.3 ms/layer); parallel select ~0.2-0.5 ms.
  - `shaders/moe_cache_copy.comp`: arena->cache uvec4 copy for misses (5 bindings, 20 B push; grid ceil(max matrix/4096) x 24); 1 miss 0.191 ms (7.09 GB/s), 8 misses 1.55 ms (6.98 GB/s) = PCIe ceiling; arena now imported `TRANSFER_SRC|STORAGE_BUFFER`.
  - `gemv_iq_gateup_dev`, `gemv_iq_down8_dev`, `gemv_iq_extra_batch_dev` (from `gen_dev_moe.py`; 4/4/5 bindings, 32/36/36 B push; grid z=8; meta offsets/n_used; same row math), `moe_reduce_mix_dev` (5 bindings, 12 B push; n_used/ws from meta). Shared fused/down unchanged.
  - `qwen4_gpu.rs`: `router_dev`/`mhc_router_logits_set`; `moe_meta`/`moe_meta_host`; device `cache_ids_dev`/`cache_tick_dev`; select/copy/dev sets; `moe_clock`; ring of 8 cmd buffers+fences (`ring_cmds`/`ring_fences`/`ring_pending`/`ring_next`, `ring_acquire`/`ring_submit`); `record_moe_gpu`; `gdn_layer_gpu`; `qsa_ffn_moe_gpu`; `gdn_delta_gnorm`/`dispatch_dev` take cmd.
  - `qwen4_cpu.rs`: `gpu_moe` flag; GDN -> `gdn_layer_gpu`; QSA -> qsa_mix (sync, host attention) then `qsa_ffn_moe_gpu`; `dld_k` pub(crate); `INF_QWEN4_MOE_STATS=1` miss stats; `INF_QWEN4_HOST_MOE=1`/trace fall back to r105 path.
  - Syncs/token ~51 -> ~13 (10 QSA proj + PLE + head). 48-gen A/B: GPU **33.7/34.3** vs host 35.5/35.9 ms; earlier window 33.9/34.0/34.2 vs 35.2/35.9/36.7 (~1.8-2.5 ms/token). Prompt neutral 289-292 ms (copy-bound: 320 cold misses = 432 MB; then 202/271/153/141).
  - Correctness: greedy ids exact 8-gen `[11751,13,561,6511,314,9338,369,11751]` and 24-gen identical; **logits drift 2-3e-6** (17.591293/16.203793/16.121712 vs 17.591295/16.203796/16.121712) due GPU exp vs CPU expf; ws <= 1.49e-8; select test: ids/cache exact over 20 near-tie steps, DLD6 ids/n_used/tail exact. `INF_GPU_POLL=0` ids exact; DLD6 runs; trace old path 280 moe lines.
  - Misses (24 gen, stats): 133,82,127,68,50,44,54,43,66,61,32,42,84,34,35,46,24,65,28,21,23,23,26,24 (~20-65/token steady; copy ~6-8 ms, same bytes as r105 DMA).
  - Tests green: engine 45 passed + 12 ignored (new ignored `qwen4_select_copy_bench`), gguf 7, model 1, serve 6, tokenizer 2.
- Round 105: 8-row routed-down batch + fixed fused shared Q8 + deferred MoE submit (all exact; ~2.3 ms A/B).'''
    s = rep(s, oldb, bullet, 'M6')
    oldsec = '\n## 3. Results (same measurement window; GW2 sharing the GPU)'
    sec = '''
### 2.110 Round 106: GPU-decided MoE and deferred GDN/QSA-ffn submits

**Idea.** After r105, each layer still read the 256 router logits to the host
for top-k + cache lookup (30 GDN pipes and 10 QSA projection pipes waited), so
only the MoE submit could be deferred. Moving top-8 + softmax + expert-cache
LRU + cache fill to the GPU removes those host reads and lets the GDN layer
and QSA ffn+MoE block run as deferred ring submits.

**Kernels.** `moe_select` (256-thread shared-mem top-8, lane-0 softmax/DLD/
host-LRU-equivalent cache update, 64-word meta/layer); `moe_cache_copy`
(arena->cache uvec4; grid ceil(max matrix/4096) x 24; 7.09/6.98 GB/s =
PCIe ceiling; arena imported `STORAGE_BUFFER|TRANSFER_SRC`); dev GEMV
variants generated from the r105 kernels by `gen_dev_moe.py`
(`gemv_iq_gateup_dev`, `gemv_iq_down8_dev`, `gemv_iq_extra_batch_dev`;
grid z=8, offsets/n_used from meta) and `moe_reduce_mix_dev` (n_used/ws from
meta). Shared fused/down and the extra-layer shared path are unchanged.

**Pipeline.** `Qwen4Gpu` gains `router_dev`/`mhc_router_logits_set`,
`moe_meta`, device cache LRU state, an 8-slot async ring, `record_moe_gpu`,
`gdn_layer_gpu` (combine+attn mHC+GDN+ffn mHC+router+select+copy+MoE in one
deferred cmd) and `qsa_ffn_moe_gpu` (deferred after the host QSA attention).
Syncs/token drop from ~51 to ~13 (10 QSA projection pipes, PLE, head).
QSA sparse attention stays on the host; moving it to the GPU is the next
lever (would remove the last 10 syncs + ~0.7 ms `qsa_host`).

**Findings.**
- The first select kernel (one thread doing 8x256 argmax + LRU) cost
  **12.1 ms/token** (0.3 ms/layer); the 256-thread top-8 cut it to
  ~0.2-0.5 ms/token (new 49.3 -> 38.4 ms in that window).
- Shader cache fill runs at the PCIe ceiling (7.0-7.25 GB/s), the same as
  the old DMA copies; the miss bytes are unchanged (cold token 1: 320 misses
  = 432 MB; steady 20-65/token on the 90-slot cache, 24-gen sweep recorded
  in MUSE round 106). So cache fill is not a regression, but it is not a win
  either; >90 slots would need u64 cache offsets.
- 48-gen A/B: **33.7/34.3 vs 35.5/35.9 ms** (host r105; earlier window
  33.9-34.2 vs 35.2-36.7; ~1.8-2.5 ms/token, ~5-6%). Prompt neutral
  (289-292 ms, copy-bound).
- Correctness: greedy ids exact (8/24/48-gen; 24-gen ids identical); logits
  drift 2-3e-6 (17.591293/16.203793/16.121712 vs 17.591295/16.203796/
  16.121712) because GPU `exp` != CPU `expf` in the 8-way softmax (ws <=
  1.49e-8; UCRT expf itself is 1 ulp off correctly-rounded on ~8e-5 of
  inputs, so exact bit parity is not achievable with any GPU exp). The
  select test confirms ids/cache state match the CPU LRU exactly (20
  near-tie steps) and DLD6 ids/n_used/tail match. `INF_QWEN4_HOST_MOE=1`
  keeps the bit-exact r105 path; `INF_QWEN4_GPU_TRACE=1` implies it.
- Tests: engine 45 + 12 ignored (new `qwen4_select_copy_bench`), gguf 7,
  model 1, serve 6, tokenizer 2.

## 3. Results (same measurement window; GW2 sharing the GPU)'''
    s = rep(s, oldsec, sec, 'M6')
    return s

rw('docs/M6_RESULTS.md', m6)

def readme(s):
    s = rep(s, 'rounds 1–68 done + rounds 70-105 Muse-Glimmer', 'rounds 1–68 done + rounds 70-106 Muse-Glimmer', 'README')
    s = rep(s, '(rounds 70-105, CPU backend', '(rounds 70-106, CPU backend', 'README')
    s = rep(s, '- **Layer offload (rounds 95-105)**:', '- **Layer offload (rounds 95-106)**:', 'README')
    s = rep(s, '  and reverted (0.0164 vs 0.0160/0.0151 ms/stage). M6 §2.109.\n\n- `inferdna2-model`',
            '''  and reverted (0.0164 vs 0.0160/0.0151 ms/stage). M6 §2.109. Round 106:
  GPU-decided MoE (`moe_select` 256-thread top-8 + softmax + exact LRU cache
  state; `moe_cache_copy` arena->cache uvec4 at 7.0-7.25 GB/s; meta-driven
  `gemv_iq_gateup_dev`/`gemv_iq_down8_dev`/`gemv_iq_extra_batch_dev`/
  `moe_reduce_mix_dev`) + deferred GDN (`gdn_layer_gpu`) and QSA-ffn
  (`qsa_ffn_moe_gpu`) submits on an 8-slot async ring; syncs/token ~51 ->
  ~13. 48-gen **33.7/34.3 vs 35.5/35.9 ms** host r105 (~1.8-2.5 ms/token);
  prompt neutral 289-292 ms. Greedy ids exact (8/24/48-gen; 24-gen identical);
  logits drift 2-3e-6 (17.591293/16.203793/16.121712; GPU exp vs CPU expf in
  softmax, ws <= 1.49e-8); `INF_QWEN4_HOST_MOE=1` keeps bit-exact r105.
  New ignored `qwen4_select_copy_bench`; `INF_QWEN4_MOE_STATS=1` miss stats.
  M6 §2.110.

- `inferdna2-model`''', 'README')
    s = rep(s, 'M6 sections 2.74-2.109', 'M6 sections 2.74-2.110', 'README')
    old = 'Round 105 (8-row routed-down batch + fixed shared Q8 fusion + deferred MoE):'
    assert old in s
    s = s.replace(old, '''Round 106 (GPU-decided MoE + deferred GDN/QSA-ffn; ids exact, logits 2-3e-6):
`shaders/moe_select.comp` (256-thread top-8, lane-0 softmax/DLD/CPU-LRU-
equivalent cache update, 64-word meta/layer), `moe_cache_copy.comp` (device
arena->cache uvec4 fill for misses; 7.0-7.25 GB/s; arena imported
`STORAGE_BUFFER`), `gemv_iq_gateup_dev`/`gemv_iq_down8_dev`/
`gemv_iq_extra_batch_dev` (from `gen_dev_moe.py`; meta offsets/n_used, grid
z=8), `moe_reduce_mix_dev`; `router_dev`, `moe_meta`, device cache LRU
state, 8-slot async ring; `record_moe_gpu`, `gdn_layer_gpu` (one deferred
submit per GDN layer), `qsa_ffn_moe_gpu` (deferred; QSA host attention still
syncs); syncs/token ~51 -> ~13. 48-gen **33.7/34.3 vs 35.5/35.9 ms** host
r105 (also 33.9-34.2 vs 35.2-36.7); prompt neutral 289-292 ms (copy-bound:
320 cold misses = 432 MB; steady 20-65/token on 90 slots). Greedy ids exact:
`[11751,13,561,6511,314,9338,369,11751]`; 24-gen ids identical; logits
17.591293/16.203793/16.121712 vs 17.591295/16.203796/16.121712 (GPU exp vs
CPU expf; ws <= 1.49e-8). `INF_QWEN4_HOST_MOE=1`/trace keep bit-exact r105
path; `INF_GPU_POLL=0` ids exact; `INF_QWEN4_DLD=6` works; `INF_QWEN4_MOE_STATS=1`
miss counts. New ignored test `qwen4_select_copy_bench`. Tests: engine 45 +
12 ignored, gguf 7, model 1, serve 6, tokenizer 2. M6 §2.110,
`round106_handoff.md`.

''' + old, 1)
    old = '- **Qwen4 down8 + shared-Q8 fix + deferred MoE submit (round 105)**: exact;'
    s = s.replace(old, '''- **Qwen4 GPU-decided MoE + deferred GDN/QSA-ffn (round 106)**: top-8 +
  softmax + cache LRU + cache fill on GPU; GDN and QSA-ffn deferred;
  48-gen 33.7/34.3 vs 35.5/35.9 ms (~2 ms/token); greedy ids exact, 24-gen
  exact; logits drift 2-3e-6 (GPU exp); host fallback bit-exact.
  `docs/MUSE_LAYER_OFFLOAD.md` (round 106), M6 §2.110 /
  `tools/ref/round106_handoff.md`.

- **Qwen4 down8 + shared-Q8 fix + deferred MoE submit (round 105)**: exact;''', 1)
    s = rep(s, '`docs/MUSE_LAYER_OFFLOAD.md`, M6 §2.109 / `tools/ref/round105_handoff.md`.',
            '`docs/MUSE_LAYER_OFFLOAD.md`, M6 §2.110 / `tools/ref/round106_handoff.md`.', 'README')
    return s

rw('README.md', readme)

def stretch(s):
    s = rep(s, '# Stretch objective status (rounds 1-105)', '# Stretch objective status (rounds 1-106)', 'STRETCH')
    s = rep(s, 'M6_RESULTS 2.29-2.109', 'M6_RESULTS 2.29-2.110', 'STRETCH')
    s = rep(s, 'Docs: README rounds 1-68 + 70-105', 'Docs: README rounds 1-68 + 70-106', 'STRETCH')
    s = rep(s, 'GDN/gate-up fusions + down8 + deferred MoE (rounds 70-105;', 'GDN/gate-up fusions + down8 + deferred MoE + GPU-decided MoE (rounds 70-106;', 'STRETCH')
    s = rep(s, '| Layer offload (rounds 95-105) |', '| Layer offload (rounds 95-106) |', 'STRETCH')
    s = rep(s, 'mHC fusion tried/reverted (slightly slower); new `qwen4_moe_kernels_bench`. Qwen4 DLD/MTP. |',
            '''mHC fusion tried/reverted (slightly slower); new `qwen4_moe_kernels_bench`. Round 106: GPU-decided MoE (`moe_select` 256-thread top-8 + softmax + exact LRU; `moe_cache_copy` arena->cache 7.0-7.25 GB/s; meta-driven gate/up/down/reduce dev kernels) + deferred GDN and QSA-ffn submits on an 8-slot ring (syncs/token ~51 -> ~13): 48-gen **33.7/34.3 vs 35.5/35.9 ms** host r105 (~1.8-2.5 ms/token); prompt neutral 289-292 ms. Greedy ids exact (8/24/48-gen; 24-gen identical); logits drift 2-3e-6 (GPU exp vs CPU expf; ws <= 1.49e-8); `INF_QWEN4_HOST_MOE=1` keeps bit-exact r105. Qwen4 DLD/MTP. |''', 'STRETCH')
    s = rep(s, '`round105_handoff.md`, `round*_handoff.md`', '`round105_handoff.md`, `round106_handoff.md`, `round*_handoff.md`', 'STRETCH')
    return s

rw('docs/STRETCH_STATUS.md', stretch)

def arch(s):
    return s.rstrip() + '''

- **ADR-43 — GPU-decided MoE (top-8 + LRU cache + device cache fill) and
  deferred GDN/QSA-ffn submits (round 106).**
  - `moe_select.comp`: 256-thread shared-memory top-8 (logit desc, id asc
    ties); lane 0 computes top-8 softmax (+ optional DLD k renorm) and the
    exact host-LRU-equivalent cache update; writes per-layer meta (64 u32):
    gate_off[8], down_off[8], ids[8], miss_mask, n_used, slots[8], ws bits,
    miss_count. The single-thread version cost 12.1 ms/token; parallel
    select ~0.2-0.5 ms.
  - `moe_cache_copy.comp`: uvec4 arena->cache fill for misses (5 bindings,
    20 B push; grid ceil(max matrix bytes/4096) x 24; 7.09/6.98 GB/s = PCIe
    ceiling; arena imported `TRANSFER_SRC|STORAGE_BUFFER`).
  - Dev GEMV variants from `gen_dev_moe.py` (`gemv_iq_gateup_dev`,
    `gemv_iq_down8_dev`, `gemv_iq_extra_batch_dev`; grid z=8; offsets/n_used
    from meta) + `moe_reduce_mix_dev` (n_used/ws from meta). Shared fused/down
    and extra-layer shared path unchanged.
  - `Qwen4Gpu`: `router_dev`/`mhc_router_logits_set`, `moe_meta`,
    `cache_ids_dev`/`cache_tick_dev`, select/copy/dev sets, `moe_clock`, an
    8-slot async ring (`ring_acquire`/`ring_submit`), `record_moe_gpu`,
    `gdn_layer_gpu` (whole GDN layer deferred), `qsa_ffn_moe_gpu` (deferred
    after host QSA attention); `gdn_delta_gnorm`/`dispatch_dev` take a cmd.
  - `qwen4_cpu`: `gpu_moe` default; QSA host attention still syncs (10
    qsa_mix waits); syncs/token ~51 -> ~13. `INF_QWEN4_HOST_MOE=1` or
    `INF_QWEN4_GPU_TRACE=1` restore the r105 host top-k/cache path.
  - 48-gen A/B: GPU **33.7/34.3** vs host r105 35.5/35.9 ms (also 33.9-34.2
    vs 35.2-36.7; ~1.8-2.5 ms/token); prompt neutral 289-292 ms (copy-bound).
    Greedy ids exact (8/24/48-gen; 24-gen identical); logits drift 2-3e-6
    (17.591293/16.203793/16.121712 vs 17.591295/16.203796/16.121712) from
    GPU exp vs CPU expf in the softmax (ws <= 1.49e-8; CPU-model ids/cache
    exact over 20 near-tie steps; DLD6 exact ids/tail). `INF_GPU_POLL=0` ids
    exact; trace old path; `INF_QWEN4_DLD=6` works; `INF_QWEN4_MOE_STATS=1`
    miss counts (320 cold, then 20-65/token steady on 90 slots).
  - Tests: engine 45 + 12 ignored (new `qwen4_select_copy_bench`), gguf 7,
    model 1, serve 6, tokenizer 2.
'''
rw('docs/ARCHITECTURE.md', arch)

def ef(s):
    s = rep(s, '## 4b. Example: muse-glimmer (rounds 70-105,', '## 4b. Example: muse-glimmer (rounds 70-106,', 'ENGINE_FLOW')
    old = '  `round105_handoff.md`.'
    assert old in s
    s = s.replace(old, old + '''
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
  `round106_handoff.md`.''', 1)
    return s

rw('docs/ENGINE_FLOW.md', ef)

def oracle(s):
    return s.rstrip() + '''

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
rw('docs/QWEN4_ORACLE.md', oracle)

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
print('r106 docs updated')
