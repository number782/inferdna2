# Round 97 handoff — Muse GPU attention + VRAM KV for offloaded layers

Goal `goal-a399587e-7485-4fde-a420-e05587f1c2f2`, round 2. HEAD before this
round: `f117472` (round 96). Round 96 had hybrid layer offload with host
attention/KV; long contexts still paid host attention for all 52 layers.

## 1. What landed

- **`shaders/muse_qkprep.comp`** (10 bindings, push 32 bytes; one workgroup per
  q/kv head, wave32, 4 dims/lane): per-head RMSNorm with the layer's
  `q_norm`/`k_norm` weights and eps, NORM-RoPE (`rp[p]`, `rp[half+p]`) on SWA
  layers, and for kv heads: write K/V into the layer VRAM cache
  `[cache_len][n_kv][hd]` (SWA ring slot `pos % cache_len`, full layers slot
  `pos`) plus post-norm/rope K and raw V into host staging buffers `kout`/`vout`.
- **`shaders/muse_attn.comp`** (5 bindings, push 28; one workgroup per query
  head): GQA mapping (`kvh = h / (n_heads/n_kv)`), online softmax (no score
  buffer, any ctx), causal range `start..=pos` (SWA start = `pos+1-min(pos+1,
  cache_len)`), sigmoid output gate, write `attn`.
- **`inferdna2-kernels`**: `FwdKernels.muse_qkprep`, `FwdKernels.muse_attn`.
- **`muse_gpu.rs`**:
  - per layer: VRAM K/V caches (`cache_len = min(swa_window, max_ctx)` for SWA,
    `max_ctx` for full; 4 MB/SWA, 8 MB/full at ctx 4096) and uploaded q/k-norm
    weights; device `q/k/v/gate/attn`; host `qh/kh/vh/gh` for the short path.
  - `qkv_attn_wo` = one submit: q/k/v/gate GEMVs (device outputs) -> barrier ->
    `muse_qkprep` -> barrier -> `muse_attn` -> barrier -> `wo` (device attn ->
    host proj); reads host proj/kout/vout.
  - `upload_kv(l, kc, vc, pos)` stages the host prefix for layer `l` in ring
    order (SWA `pos >= cache_len`: slots `t % cache_len` for `t =
    pos+1-cache_len .. pos-1`, the new token's slot is written by qkprep; `pos <
    cache_len`: slots `0..pos`) and uploads K/V; full layers upload `0..pos`.
  - `qkv_host`/`wo_host`: old host-buffer path for short contexts.
  - Greedy fit: requested `ngl <= 32` reserves the GPU head **first**, then
    layers (`31 + GPU head` at ~6.8 GiB free; KV memory had made layers-first
    fall back to CPU head); `--ngl 40` fills layers first and adds the head only
    if room remains (`36 + CPU head` at ctx 4096 with VRAM KV).
- **`muse_cpu.rs`**:
  - `gpu_attn_min` (default 64; `INF_MUSE_GPU_ATTN_MIN=n`, `INF_MUSE_GPU_ATTN=0`
    = host attention always), `gpu_kv_pos`, `sync_gpu_kv(pos)`, `kout/vout`,
    `rope_cs/rope_pos` (cos/sin computed once per token per SWA layer).
  - `forward_one`: if `pos >= gpu_attn_min` and `gpu_kv_pos != pos`, call
    `sync_gpu_kv(pos)`; after the token, `gpu_kv_pos = pos+1` in GPU mode, or
    `usize::MAX` in host mode (VRAM cache stale → upload once when crossing the
    threshold or restoring).
  - `forward_layer_gpu`: below the threshold = round-96 path (GPU qkv -> host
    qk-norm/RoPE/KV/AVX2 attention/gate -> `wo_host`); at/above = GPU
    attention/KV path (`qkv_attn_wo`), then host writes K/V into the canonical
    host cache from `kout/vout`.
  - `reset` sets `gpu_kv_pos=0`; `restore_state` sets `usize::MAX` (force sync).
- CLI help/env docs + `capabilities.rs` updated.

## 2. Measurements (RX 6600M, ctx 2048 default, VRAM ~6.8-7.2 GiB free)

Short contexts use the host attention path (< 64 tokens), so the bench numbers
are round-96-like plus KV memory effects:

| config | gen ms/tok | gen t/s | note |
|---|---|---|---|
| CPU-only `--ngl 0` | 417-458 | 2.28 | same window |
| default `--ngl 31` + GPU head | **233-250** | 4.14 | ~1.8x CPU |
| `--ngl 40` (36 + CPU head) | 231-232 | 4.32 | max layers |

Runs: short 16-gen 247-255 ms/step; 24-gen 254 ms/step (CPU 536 in the round-96
window); p2 16-gen ~251 ms; DFlash k14 p2 **14/14**, exact, 2403 ms (verify CPU;
CPU-only DFlash ~2032 ms); prompt-lookup **14/14**, exact, 3183 ms (199
ms/step); serve short prompt "Paris. The capital of Italy is Rome", 2754 ms
cold; `INF_MUSE_GPU_ATTN=0` short ids unchanged.

**Long context** (the point of round 97):
- ~970 tokens (p2 × 18, ctx 2048, same window): CPU-only **328.4 ms/step**
  (prompt 59.24 s, 16.4 tok/s), hybrid default **237.3 ms/step** (prompt
  58.09 s, 16.7 tok/s) = **1.38x**, ids `[200007,200022,140680]` match.
- **llama b13171 Vulkan `-ngl 31 -c 2048 -t 8` on the same 973-token prompt**
  (`tools/ref/p2_x18.txt`): prompt 78.84 s (81.0 ms/tok, 12.34 tok/s), decode
  **633.7 ms/token** (1.58 t/s), load 78.8 s, total 80.1 s; our hybrid prompt
  58.1 s, decode 237.3 ms/step, load ~5.5 s -> **2.7x faster decode, 1.36x
  faster prefill at ~1k ctx** (short prompt: llama 200-216 vs our 233-250).
- ~220 tokens: hybrid default 233.6 ms/step avg; prof pos 218-219: total
  259-285 ms, qkv 42-44 (CPU qkv + GPU qkv/attn/wo), attn 17-19 (CPU layers'
  host attention), ffn 189-211, head 10.3; CPU 438-455 in the earlier noisy
  window. At 1k tokens the 21 CPU layers' host attention is ~37 ms/step; the
  31 GPU layers' attention/KV is inside qkv and stays ~15-35 ms total.

## 3. Parity

- Host path (< 64 tokens) reproduces round-96 ids exactly: short 16-gen
  `[13796,26,589,7963,323,26049,373,30827,26,589,7963,323,31154,373,19305,26]`;
  24-gen `[...20614,24,341,33386,10950,72179,17276,2639]`; p2 16-gen; DFlash
  14/14; prompt-lookup 14/14; serve Italy/Rome.
- GPU path (>= 64) matched CPU ids at 220 and 970 tokens.
- Without the threshold (all positions on GPU attention), 24-gen flipped at
  token 18 (`26,4802...` vs `24,341...`); p2/short stayed exact. The threshold
  was added to keep the short checks exact; long-context near-ties can still
  flip (online softmax vs host two-pass, f32 vs Q8_K). `--ngl 0` remains the
  strict reference; `INF_MUSE_GPU_ATTN=0` forces host attention.
- Ring wrap at ctx > 2048 was not live-tested (reviewed logic); `--ctx 2048`
  exercises the non-wrapped SWA range (prompt 970 < 2048).

## 4. Tests / verification

- `cargo test --release --workspace` green: engine **44 passed + 8 ignored**
  (GPU attention kernels exercised via run/bench/DFlash/long ctx, no new unit
  test), gguf 7, model 1, serve 6, tokenizer 2 (`tools/ref/r98_workspace.txt`).
- Qwen4 re-verified on round-97 binary (moved path): ids
  `[11751,13,561,6511,314,9338,369,11751]`, logits 17.591295/16.203796/
  16.121712, cold prompt 250.6 ms / decode 54.4 ms (`r98_qwen4.*`).
- Artifacts: `r98_build*.err`, `r98b_*` (dual path short/24/p2/DFlash/long),
  `r98e_long.err` (prof), `r98b_l1k_*` (1k CPU vs hybrid), `r98_bench_*`,
  `r98d_bench_auto.*`, `r98d_short/24`, `r98_lookup.*`, `r98_serve.*`,
  `r98_qwen4.*`, `r98_workspace.txt`, `r98_docs.py`.

## 5. Next levers

1. **GPU spec verify / batched forward** (DFlash 2403 ms vs 2032 CPU-only;
   prompt-lookup 3183 ms): needs batched IQ3_XXS/Q4_K/Q5_K GEMMs + GPU attention
   for the verify batch (and DFlash taps on device or copied), then DFlash/prompt
   and MTP become net wins.
2. **Drop the 64-token threshold** if a two-pass/exact-order GPU softmax matches
   host numerics closely enough; removes host KV reads for short ctx too.
3. **KV rollback on device** (avoid `upload_kv` of up to 2048 SWA slots/layer
   after verify/snapshot at long ctx).
4. **Faster CPU IQ3_XXS/Q8_K decode** (~19 GB/s vs llama CPU ~25 GB/s): row
   blocking/thread scheduling for the 21 remaining CPU layers.
