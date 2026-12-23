# Round 106 handoff — GPU-decided MoE (top-k + LRU cache + cache fill) and deferred GDN/QSA-ffn

Follow-up to round 105 (`round105_handoff.md`, commit `8949fda`). User asked to
"move top-k/cache decisions to GPU to remove router-logit host reads and defer
the GDN/QSA pipes too". Done; +~2 ms/token on 48-gen, greedy ids exact, but
logits are **not bit-identical** anymore (2-3e-6 drift from GPU exp vs CPU
expf); the round-105 host path stays available bit-exact via
`INF_QWEN4_HOST_MOE=1` (or `INF_QWEN4_GPU_TRACE=1`). Still RX 6600M, desktop
loaded; same-window A/B. `cargo test --release --workspace` green.

## 1. What landed

### GPU top-8 + LRU (shaders/moe_select.comp)
- 256 threads; 8 rounds of shared-memory max reduction (logit desc, id asc
  ties -> exactly the CPU `sort_by(partial_cmp desc, id asc)` top-8).
- Lane 0: top-8 softmax (max = top1), optional DLD k renormalization, then
  the exact host-LRU-equivalent cache update in expert order (hit -> tick =
  clock; miss -> victim = min tick, lowest slot on ties; ids/tick updated;
  miss bit).
- Per-layer meta, 64 u32 words: `[0..8)` gate_off, `[8..16)` down_off,
  `[16..24)` ids, `[24]` miss_mask, `[25]` n_used, `[26..34)` slots,
  `[34..42)` ws (f32 bits), `[42]` miss_count. Bindings Router/Meta/CacheIds/
  CacheTick; 40 B push `[meta_off, layer, n_slots, n_experts, cache_base,
  stride, ag, au, clock, n_used_req]`.
- History: the first version did top-8 + LRU on one thread and cost
  **12.1 ms/token (0.3 ms/layer)**; the parallel version is ~0.2-0.5 ms/token
  (8-gen new path 49.3 -> 38.4 ms in that window).

### Device cache fill (shaders/moe_cache_copy.comp)
- Copies gate/up/down of missed experts from the host-imported arena into
  the selected cache slots with `uvec4` loads/stores (5 bindings
  AG/AU/AD/Cache/Meta, 20 B push `[meta_off, gate_b, up_b, down_b, ag]`,
  grid x = ceil(max matrix bytes/4096), z = 24 = 8 experts x 3 matrices).
  Experts >= n_used or hit bits exit immediately.
- Arena buffers now imported with `TRANSFER_SRC | STORAGE_BUFFER`.
- Microbench: 1 miss 0.191 ms (7.09 GB/s), 8 misses 1.55 ms (6.98 GB/s) --
  the PCIe ceiling, same as the DMA engine (~6.5 GB/s). Cache-fill bytes are
  identical to round 105; no regression, just moved from DMA to shader.

### Meta-driven MoE kernels (tools/ref/gen_dev_moe.py)
Generated from the r105 kernels so per-row math/reduction stay identical:
- `gemv_iq_gateup_dev` (4 bindings, 32 B push; grid x=ceil(ff/8), z=8).
- `gemv_iq_down8_dev` (4 bindings, 36 B push; grid x=ceil(hidden/64), z=8).
- `gemv_iq_extra_batch_dev` (5 bindings, 36 B push; gate/up and down via
  `off_kind`; grid [gx,gy,8]).
- `moe_reduce_mix_dev` (5 bindings, 12 B push; `n_used` and `ws` from meta).
All expert offsets come from meta (`gate_off`/`down_off`); experts >= n_used
exit. Shared fused Q8 gate/up (`gemv_q8_gateup`), shared down and the
extra-layer shared path + `silu_mul_multi` are unchanged.

### Deferred pipeline (qwen4_gpu.rs / qwen4_cpu.rs)
- `Qwen4Gpu` new state: `router_dev` + `mhc_router_logits_set` (router GEMV
  stays on device), `moe_meta`, `moe_meta_host` (debug), `cache_ids_dev`
  (init 0xFFFFFFFF) + `cache_tick_dev` (init 0), select/copy/dev sets,
  `moe_clock`, 8-slot async ring (`ring_cmds`/`ring_fences`/`ring_pending`/
  `ring_next`, `ring_acquire`/`ring_submit`).
- `record_moe_gpu(cmd, l, hidden, ff)`: select -> barrier -> copy -> barrier
  -> gate/up (+shared; extra path: old shared gate/up + silu_mul_multi) ->
  barrier -> down (+shared) -> barrier -> reduce.
- `gdn_layer_gpu`: combine -> attn mHC -> GDN (qkv/ba, conv, delta+gnorm,
  out) -> combine GDN -> ffn mHC -> router -> `record_moe_gpu`, all in one
  ring command buffer, `submit_async`; no host read.
- `qsa_ffn_moe_gpu`: upload host attention block -> wo GEMV -> combine ->
  ffn mHC -> router -> `record_moe_gpu`, one ring cmd, async.
- QSA projection pipe (`qsa_mix_pipe`) still syncs because the host computes
  the sparse QSA attention from its 5 output vectors; PLE pipe and head stay
  sync. Syncs/token ~51 (30 GDN router + 10 QSA proj + 10 QSA ffn + head) ->
  ~13 (10 QSA proj, PLE, head).
- `gdn_delta_gnorm` and `dispatch_dev` now take a command buffer.
- `qwen4_cpu`: `gpu_moe = gpu.gpu_moe_on()` (default; false under
  `INF_QWEN4_HOST_MOE=1`, `INF_QWEN4_GPU_TRACE=1`, or router_n > 256);
  GDN calls `gdn_layer_gpu`; QSA attention unchanged, then `qsa_ffn_moe_gpu`;
  the r105 `moe`/`gdn_mix_pipe`/`mhc_ffn_pipe` path remains for the fallback
  and for trace.
- `INF_QWEN4_MOE_STATS=1`: after each token `read_moe_stats()` prints total
  per-layer miss counts (adds one small sync submit; debug only).

## 2. Correctness

- `qwen4_select_copy_bench` (ignored test in `qwen4_gpu.rs`): 20 token-steps
  with near-tie logits on a 90-slot cache: GPU top-8 ids, cache ids/ticks,
  slots, miss mask and gate/down offsets match the CPU reference exactly;
  DLD6 ids / n_used / ws tail match. Softmax `ws` differs by at most
  **1.49e-8** (GPU `exp` vs CPU `expf`).
- Why not bit-exact: the only changed numerics is `exp` in the top-8 softmax.
  UCRT `expf` itself is 1 ulp below correctly-rounded on ~8e-5 of inputs
  (163/2,000,000 sampled), so no GPU `exp` can match it in general. Greedy ids
  are exact: 8-gen `[11751,13,561,6511,314,9338,369,11751]`, 24-gen ids
  identical to r105, 48-gen greedy text identical. Logits:
  `17.591293 / 16.203793 / 16.121712` vs `17.591295 / 16.203796 /
  16.121712` (2-3e-6).
- `INF_QWEN4_HOST_MOE=1`: 17.591295/16.203796/16.121712, ids/24-gen exact
  (bit-exact r105 path). `INF_QWEN4_GPU_TRACE=1` implies host path (trace
  still works: 280 moe lines / 7 tokens).
- `INF_GPU_POLL=0` with new path: ids exact. `INF_QWEN4_DLD=6`: runs with GPU
  DLD (n_used=6, ws renorm); no crash.
- Tests: engine 45 passed + 12 ignored (new ignored test), gguf 7, model 1,
  serve 6, tokenizer 2.

## 3. Performance (loaded desktop, same-window interleaved)

- 48-gen: host r105 **35.5/35.9** vs GPU **33.7/34.3 ms/step** (earlier
  window 35.2/35.9/36.7 vs 33.9/34.0/34.2) -> **~1.8-2.5 ms/token (~5-6%)**.
  Prompt neutral: 289-292 ms both (first token is 320 cold misses x 1.35 MB =
  432 MB at ~7 GB/s; then 202/271/153/141).
- Breakdown (8-gen, earlier window): new 38.4 ms = base (no MoE, same in both
  paths) ~20.8 + select ~0.2-0.5 + copy ~9.5 (8-gen incl. cold; 6.8-7.0 GB/s)
  + dev MoE ~7.6. Copy/miss cost is unchanged from r105 DMA (~6-8 ms steady).
  The +2 ms win is the removed host reads + top-k/cache + ~38 fewer syncs.
- Miss counts, 24-gen (stats): 133,82,127,68,50,44,54,43,66,61,32,42,84,34,
  35,46,24,65,28,21,23,23,26,24 (~20-65/token steady; 90 slots cover the hot
  set; first prompt tokens 320/202/271/153/141).

## 4. Remaining levers

1. **Move QSA sparse attention/indexer to the GPU**: removes the last 10
   `qsa_mix_pipe` syncs (~0.35 ms), `qsa_host` (~0.7 ms), the 5-vector D2H and
   the host attention block upload; then every layer is one deferred submit
   and a token waits only at the head. Biggest remaining structural win but
   a separate project (indexer top-k, RoPE/norm, KV pool ring, value merge).
2. **Cache capacity**: 90 slots/layer ~30-40 misses/token = ~6-8 ms copy.
   `INF_QWEN4_CACHE_SLOTS` > 90 needs u64 cache offsets (cache data is at
   the 4 GiB u32 cap; old kernels push u32 `w_offs`). A u64-offset variant of
   the dev kernels + meta (or a larger cache budget) could cut misses.
3. Copy is at the PCIe ceiling; a transfer-queue DMA fill cannot be used
   because misses are only known on device (unless host reads the miss plan,
   which reintroduces a per-layer sync).
4. If bit-exact logits are required: `INF_QWEN4_HOST_MOE=1` (r105). Matching
   UCRT expf bit-for-bit on GPU is impractical.
