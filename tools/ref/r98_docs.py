# Round 97 docs update: GPU attention + VRAM KV for Muse offloaded layers

def rw(p, fn):
    s = open(p, encoding='utf-8').read()
    out = fn(s)
    open(p, 'w', encoding='utf-8', newline='').write(out)

def muse(s):
    s = s.replace('# Muse-Glimmer-1.5-30B layer offload (rounds 95-96)', '# Muse-Glimmer-1.5-30B layer offload (rounds 95-97)', 1)
    why = s.index('## Why')
    s = '''# Muse-Glimmer-1.5-30B layer offload (rounds 95-97)

Status: **implemented (round 95), tuned (round 96), GPU attention/KV (round 97)**.
The Muse text decoder runs the first `ngl` decoder layers' projections, FFN and
(when VRAM allows) the 924 MiB Q5_K LM head on Vulkan; round 97 also runs
qk-norm/RoPE, causal GQA/SWA attention and the KV cache for those layers in
VRAM when the context reaches `INF_MUSE_GPU_ATTN_MIN` (default 64). Below that
threshold (short prompts) the host attention path keeps the round-96 numerics
for id parity. Host norms, snapshots/prefix reuse and CPU prefill/verify remain
host-side. Details in the round-96 and round-97 sections below.

''' + s[why:]
    anchor = '## What is not done / next steps'
    add = '''## Round 97: GPU attention + VRAM KV for offloaded layers

**Shaders / kernels.** `muse_qkprep.comp` (10 bindings, push 32) runs one
workgroup per q/kv head: per-head RMSNorm with the layer's q/k-norm weights and
`eps`, NORM-RoPE on SWA layers, and for kv heads writes K/V into the layer's
VRAM cache (`[cache_len][n_kv][hd]`, SWA ring slot `pos % cache_len`, full
layers slot `pos`) plus post-norm/rope K and raw V to host staging (`kout`/
`vout`). `muse_attn.comp` (5 bindings, push 28) runs one workgroup per query
head with GQA head mapping and online softmax (no score buffer; works for any
ctx), causal/SWA range `start..=pos`, and applies the sigmoid output gate.
`FwdKernels` gains `muse_qkprep` and `muse_attn`.

**MuseGpu.** Per layer: K/V VRAM caches (`cache_len = min(swa_window, max_ctx)`
for SWA, `max_ctx` for full layers; 4 MB / 8 MB at ctx 4096) and uploaded
q/k-norm weights. `qkv_attn_wo` is one submit: q/k/v/gate GEMVs (device
outputs) -> `muse_qkprep` -> `muse_attn` -> `wo` (reads device attention,
writes host proj). Host receives only proj + kout/vout (2 KB/layer); the host
KV cache is still written every token so snapshots, rollback and CPU layers
stay canonical. `upload_kv(l, kc, vc, pos)` stages the host prefix in ring order
and uploads it when the VRAM cache is stale (first GPU-attention token after
prefill, crossing the threshold, after verify rollback, after snapshot restore);
normal decode does no KV upload. `qkv_host`/`wo_host` are the old host-buffer
path used below the threshold.

**Dual-path threshold.** `gpu_attn_min` (default 64; `INF_MUSE_GPU_ATTN_MIN=n`,
`INF_MUSE_GPU_ATTN=0` = host attention always): positions `< min` use host
attention (round-96 numerics), positions `>= min` use the GPU path. `gpu_kv_pos`
tracks the VRAM cache; host-mode steps mark it stale (`usize::MAX`) so crossing
the threshold or restoring a snapshot triggers one upload. This is what keeps
the short 16-gen, 24-gen and p2/DFlash greedy ids exact while giving the long
context the GPU attention path.

**Head-first greedy fit.** Requested splits `<= 32` layers reserve the GPU head
first, then fill layers (`31 + GPU head` when ~6.8 GiB is free); `--ngl 40`
fills layers first and adds the head only if room remains (`36 + CPU head` at
ctx 4096 with the VRAM KV). The default 31 + GPU head is restored under a tight
budget (KV memory had made layers-first fall back to CPU head).

**Measurements (RX 6600M, ctx 2048 unless noted).**
- bench (short ctx; host attention path): default 31 + GPU head **233-250
  ms/tok** (4.14 t/s) vs CPU 417-458 ms/tok (2.28 t/s) = **~1.8x**; `--ngl 40`
  (36 + CPU head) 231-232 ms/tok (4.32 t/s). Prompt ~1245-1402 ms for 6/14 tok
  (unchanged).
- short 16-gen 247-255 ms/step; 24-gen 254 ms/step (CPU 536 in the round-96
  window); p2 16-gen ~251 ms; DFlash k14 p2 **14/14 exact**, 2403 ms (verify
  CPU); prompt-lookup **14/14 exact**, 3183 ms (199 ms/step); serve short
  prompt "Paris. The capital of Italy is Rome", 2754 ms cold.
- **Long context (~970 tokens, prompt p2 x18)**: CPU-only 328.4 ms/step
  (prompt 59.2 s) vs hybrid default **237.3 ms/step** (prompt 58.1 s) =
  **1.38x**, ids `[200007,200022,140680]` match. At ~220 tokens hybrid default
  234-260 ms/step (prof pos 218-219: qkv 42-44, attn 17-19, ffn 189-211,
  head 10.3; GPU attention is inside qkv) vs CPU 438-455 in the earlier noisy
  window; the gap grows with ctx because the 21 CPU layers still run host
  attention (at 1k tokens that is ~37 ms/step) while the 31 GPU layers pay
  ~15-35 ms in total.
- `INF_MUSE_GPU_ATTN=0` (host attention): short 16-gen ids unchanged; VRAM KV
  is still allocated (the shaders/sets are built regardless).

**Parity.** Below 64 tokens the host path gives the round-96 ids exactly:
short 16-gen `[13796,26,589,7963,323,26049,373,30827,26,589,7963,323,31154,
373,19305,26]`, 24-gen `[...20614,24,341,33386,10950,72179,17276,2639]`, p2
16-gen, DFlash 14/14, prompt-lookup 14/14, serve Italy/Rome. At/above the
threshold the GPU attention path (online softmax + f32) matched CPU ids on the
220-token and 970-token checks; as before, near-ties can flip depending on
split/length (e.g. 24-gen token 18 flipped when ALL positions used GPU
attention; the threshold avoids that for short checks). `--ngl 0` remains the
strict parity reference.

**Open in this area.** Ring wrap (ctx > 2048) was reviewed but not exercised by
a live >2048-token run; GPU prompt/spec verify (batched GEMM) is still open, so
DFlash verify stays slower than CPU-only on short p2 (2.4 s vs 2.0 s).

'''
    s = s.replace(anchor, add + anchor, 1)
    ostart = s.index('## What is not done / next steps')
    s = s[:ostart] + '''## What is not done / next steps

1. **GPU prompt pass / spec verify**: prefill and DFlash verify run on CPU
   (batched layer-major GEMMs); a batched GPU forward (IQ3_XXS/Q4_K/Q5_K GEMMs
   + GPU attention/KV, taps) would make DFlash faster than CPU-only and is the
   stepping stone to GPU prompt batching/MTP.
2. **GPU attention at all lengths**: below 64 tokens the host path is kept for
   parity; a two-pass/exact-order GPU softmax might match host numerics closely
   enough to drop the threshold, and would remove the host KV read for short
   contexts too.
3. **Faster CPU layers**: 21 CPU layers at default 31 cost ~190-210 ms/token;
   our AVX2 IQ3_XXS/Q8_K decode is ~19 GB/s vs llama CPU ~25 GB/s. Row
   blocking / thread-pool tuning of `iq3xxs_dot_q8k`/`gemm_iq3xxs` is the
   direct lever without more VRAM.
4. **KV sync cost after speculative verify at long context**: `upload_kv`
   re-uploads the SWA ring (up to 2048 slots/layer) when the host `pos` moves
   after verify/snapshot; a device-side copy/rollback or keeping verify on GPU
   would remove that.
5. **Faster IQ3_XXS kernel** (2-row + LDS gets ~101-106 GB/s; llama's
   16-thread/256-block layout is ~1.5x faster per byte); fuse q/k/v/gate or
   gate+up launches.
'''
    return s

rw('docs/MUSE_LAYER_OFFLOAD.md', muse)

def m6(s):
    old = 'Status: **round 96 done:'
    assert old in s
    s = s.replace(old,
        'Status: **round 97 done: GPU attention + VRAM KV for Muse offloaded layers. `muse_qkprep`/'
        '`muse_attn` shaders (qk-norm/RoPE/KV write + causal GQA/SWA online-softmax attention + sigmoid '
        'gate + `wo` in one submit; per-layer VRAM KV, SWA ring/full; host KV kept canonical). '
        'Dual-path: host attention below 64 tokens (round-96 ids exact: short 16-gen, 24-gen, p2, '
        'DFlash 14/14, prompt-lookup 14/14, serve Italy/Rome), GPU attention at/above 64. Head-first greedy '
        'fit keeps 31 + GPU head (~6.8 GiB); `--ngl 40` = 36 + CPU head at ctx 4096. Long ctx ~970 tokens: '
        'hybrid 237.3 vs CPU 328.4 ms/step (1.38x), ids match; ~220 tokens hybrid 234-260 ms/step; bench '
        '(short ctx) 233-250 ms/tok vs 417-458 CPU (~1.8x). prompt-lookup 3183 ms; DFlash 2403 ms (verify '
        'CPU). Qwen4 re-verified (ids/logits unchanged, 250.6 ms / 54.4 ms); workspace green '
        '(engine 44 + 8 ignored). **round 96 done:', 1)
    old = '- Round 96: Muse hybrid tuning'
    assert old in s
    s = s.replace(old,
        '''- Round 97: GPU attention + VRAM KV for Muse offloaded layers (`muse_qkprep`/`muse_attn`).
  - Shaders: `muse_qkprep.comp` (per q/kv head: RMSNorm + NORM-RoPE on SWA + K/V write to
    VRAM cache [cache_len][n_kv][hd] + host kout/vout; SWA ring `pos % cache_len`, full
    `pos`); `muse_attn.comp` (per q head: GQA mapping, online softmax, causal/SWA range,
    sigmoid output gate). `FwdKernels` gains `muse_qkprep` (10 bindings, push 32) and
    `muse_attn` (5 bindings, push 28).
  - `MuseGpu`: per-layer VRAM KV (4 MB/SWA layer at ctx 4096 / 8 MB/full) + q/k-norm
    weights; `qkv_attn_wo` = one submit (qkv GEMVs -> qkprep -> attn -> wo; device
    q/k/v/gate/attn, host proj/kout/vout); host KV written every token; `upload_kv`
    syncs the host prefix in ring order when the VRAM cache is stale (prefill, threshold
    crossing, verify rollback, snapshot restore); `qkv_host`/`wo_host` are the short-ctx
    host path.
  - Dual path: `INF_MUSE_GPU_ATTN_MIN` default 64 (`=0` disables, `=n` overrides); below
    it host attention (round-96 numerics), at/above it GPU attention. `gpu_kv_pos` tracks
    validity; host-mode steps mark it stale so crossing the threshold uploads once.
  - Head-first greedy fit for requested `ngl <= 32` (reserve GPU head first, then layers)
    restores default 31 + GPU head under a tight budget; `--ngl 40` fills layers first
    (36 + CPU head at ctx 4096 with VRAM KV).
  - Long ctx (~970 tokens, p2 x18): CPU 328.4 ms/step (prompt 59.2 s) vs hybrid default
    237.3 ms/step (prompt 58.1 s) = 1.38x, ids match [200007,200022,140680]. ~220 tokens:
    hybrid 234-260 ms/step (qkv 42-44, attn 17-19 for CPU layers, ffn 189-211, head 10.3);
    CPU 438-455 in the earlier noisy window. Bench short ctx: 233-250 ms/tok (4.14 t/s)
    vs CPU 417-458 (2.28 t/s) ~1.8x; --ngl 40 (36+CPU head) 231-232 ms/tok.
  - Short 16-gen 247-255 ms/step; 24-gen 254 ms/step (CPU 536 round-96 window); p2 251;
    DFlash 14/14 exact 2403 ms (verify CPU); prompt-lookup 14/14 exact 3183 ms (199
    ms/step); serve "Paris. The capital of Italy is Rome" 2754 ms cold.
  - Parity: host path (<64 tok) exact round-96 ids on short 16, 24-gen, p2, DFlash,
    prompt-lookup, serve; GPU path matched CPU ids at 220 and 970 tokens. All-GPU-attention
    (no threshold) flipped 24-gen token 18; threshold keeps short checks exact. `--ngl 0`
    is the strict reference.
  - Qwen4 re-verified on moved path (`S:\\qwen4\\qwen4-35b-iq3\\`): ids [11751,13,561,
    6511,314,9338,369,11751], logits 17.591295/16.203796/16.121712, prompt 250.6 ms /
    decode 54.4 ms. Workspace green: engine 44 + 8 ignored; gguf 7; model 1; serve 6;
    tokenizer 2. Details `tools/ref/round97_handoff.md`.
''', 1)
    old = '\n## 3. Results (same measurement window; GW2 sharing the GPU)'
    assert old in s
    sec = '''
### 2.101 Round 97: GPU attention + VRAM KV for Muse offloaded layers, dual-path parity

**What.** Follow-up to rounds 95-96 ([docs/MUSE_LAYER_OFFLOAD.md](MUSE_LAYER_OFFLOAD.md)).
- `shaders/muse_qkprep.comp`: per q/kv head (wave32, 4 dims/lane) RMSNorm with the
  layer's q/k-norm weights + eps, NORM-RoPE on SWA layers, K/V write into the
  layer VRAM cache (`[cache_len][n_kv][hd]`; SWA ring slot `pos % cache_len`,
  full layers slot `pos`), and host staging copies (post-norm/rope K, raw V).
- `shaders/muse_attn.comp`: per query head, GQA mapping, online softmax (no
  score buffer, any ctx), causal/SWA range, sigmoid output gate.
- `MuseGpu`: per-layer VRAM KV + norm weights; `qkv_attn_wo` is one submit
  (qkv GEMVs -> qkprep -> attn -> wo; device q/k/v/gate/attn; host reads
  proj/kout/vout); host KV still written each token (snapshots/rollback/CPU
  layers canonical); `upload_kv` uploads the host prefix in ring order when the
  VRAM cache is stale (first GPU-attn token, threshold crossing, verify
  rollback, snapshot restore).
- Dual path: host attention below `INF_MUSE_GPU_ATTN_MIN` (default 64) keeps
  round-96 numerics/ids; GPU attention at/above it. `INF_MUSE_GPU_ATTN=0` =
  host only.
- Greedy fit: requested `ngl <= 32` reserves the GPU head first (default stays
  31 + GPU head under tight VRAM); `--ngl 40` fills layers first (36 + CPU head
  at ctx 4096 with VRAM KV).

**Results.** Short ctx bench: default 31 + GPU head 233-250 ms/tok (4.14 t/s)
vs CPU 417-458 (2.28 t/s) = ~1.8x; `--ngl 40` (36 + CPU head) 231-232 ms/tok.
Runs: short 16-gen 247-255 ms/step; 24-gen 254 (CPU 536 round-96 window); p2
~251; DFlash 14/14 exact 2403 ms; prompt-lookup 14/14 exact 3183 ms (199
ms/step); serve "Italy is Rome" 2754 ms cold. **Long context (~970 tokens,
ctx 2048):** CPU 328.4 ms/step (prompt 59.2 s) vs hybrid 237.3 ms/step (prompt
58.1 s) = **1.38x**, ids match. At ~220 tokens: hybrid 234-260 ms/step (qkv
42-44, attn 17-19, ffn 189-211, head 10.3; GPU attention inside qkv) vs CPU
438-455 in the earlier noisy window; at 1k tokens the 21 CPU layers' host
attention is ~37 ms/step while the 31 GPU layers pay ~15-35 ms total.

**Parity.** Host path (<64 tokens) reproduces round-96 ids exactly on short
16-gen, 24-gen, p2, DFlash, prompt-lookup and serve; GPU path matched CPU ids at
220 and 970 tokens. All-GPU-attention without the threshold flipped 24-gen token
18 (near-tie), hence the threshold; `--ngl 0` remains the strict reference.

**Verification.** Workspace green: engine **44 + 8 ignored**, gguf 7, model 1,
serve 6, tokenizer 2. Qwen4 re-verified on the moved path: ids
`[11751,13,561,6511,314,9338,369,11751]`, logits 17.591295/16.203796/16.121712,
prompt 250.6 ms / decode 54.4 ms. Ring wrap at ctx > 2048 reviewed but not
exercised live. Artifacts + next levers: `tools/ref/round97_handoff.md`.

## 3. Results (same measurement window; GW2 sharing the GPU)'''
    return s.replace(old, sec, 1)

rw('docs/M6_RESULTS.md', m6)

def readme(s):
    s = s.replace('rounds 1–68 done + rounds 70-96 Muse-Glimmer text decoder', 'rounds 1–68 done + rounds 70-97 Muse-Glimmer text decoder', 1)
    s = s.replace('rounds 70-96 Muse-Glimmer text decoder + tiled prompt GEMM (llama parity) + Vulkan layer offload', 'rounds 70-97 Muse-Glimmer text decoder + tiled prompt GEMM (llama parity) + Vulkan layer offload + GPU attention/KV', 1)
    s = s.replace('**Muse-Glimmer-1.5-30B text decoder + vision + DFlash2 speculation + tiled prompt GEMM (rounds 70-96, CPU backend + Vulkan layer offload).**',
                  '**Muse-Glimmer-1.5-30B text decoder + vision + DFlash2 speculation + tiled prompt GEMM (rounds 70-97, CPU backend + Vulkan layer offload + GPU attention/KV).**', 1)
    i = s.index('- **Layer offload (rounds 95-96)**:')
    j = s.index('\n\n- `inferdna2-model`', i)
    new = '''- **Layer offload (rounds 95-97)**: `muse_gpu.rs` keeps the first `ngl` decoder
  layers' projections + FFN (and the 924 MiB Q5_K head when VRAM allows) in VRAM;
  round 97 also runs qk-norm/RoPE, causal GQA/SWA attention and the KV cache for
  those layers on the GPU when the context reaches `INF_MUSE_GPU_ATTN_MIN`
  (default 64); below that the host attention path keeps round-96 numerics for
  id parity. Default `--ngl 31` + GPU head (greedy fit; the head is reserved
  first for requests <= 32 layers); `--ngl 0` = CPU-only; `--ngl 40` = max
  layers (~36 + CPU head at ctx 4096 with VRAM KV, faster but near-ties can
  flip). Round 96 adds a 2-row IQ3_XXS GEMV with LDS tables (~106 GB/s),
  AVX2/FMA host attention and Q8_K-aligned GPU activations. `bench` short ctx:
  CPU 417-458 ms/tok vs default **233-250** (~1.8x), `--ngl 40` 231-232.
  **Long ctx ~970 tokens (ctx 2048): hybrid 237 vs CPU 328 ms/step (1.38x)**,
  ids match. Default 31 ids exact short/p2/24-gen/DFlash/prompt-lookup; serve
  Italy/Rome. Details: `docs/MUSE_LAYER_OFFLOAD.md`, M6 §2.101.'''
    s = s[:i] + new + s[j:]
    s = s.replace('M6 sections 2.74-2.100', 'M6 sections 2.74-2.101', 1)
    old = 'M6 §2.100 / `tools/ref/round96_handoff.md`.'
    assert old in s
    s = s.replace(old, old + '''

- **Muse GPU attention + VRAM KV (round 97)**: `muse_qkprep`/`muse_attn` shaders
  run qk-norm/RoPE/KV write + causal GQA/SWA online-softmax attention + sigmoid
  gate + `wo` in one submit per offloaded layer, with per-layer VRAM KV (SWA
  ring/full) and the host KV kept canonical; dual path (host attention below 64
  tokens for exact short ids, GPU above). Head-first greedy fit keeps default
  31 + GPU head; `--ngl 40` = 36 + CPU head at ctx 4096. Long ctx ~970 tokens:
  hybrid **237.3 vs CPU 328.4 ms/step** (1.38x), ids match; ~220 tokens hybrid
  234-260 (CPU 438-455 earlier window); bench short ctx 233-250 vs 417-458
  (~1.8x); DFlash 14/14 2403 ms; prompt-lookup 14/14 3183 ms; serve Italy/Rome.
  `docs/MUSE_LAYER_OFFLOAD.md`, M6 §2.101 / `tools/ref/round97_handoff.md`.''', 1)
    old = '`--ngl 40` flips near-ties; M6 §2.100, `round96_handoff.md`.'
    assert old in s
    s = s.replace(old, old + '''

Round 97 (Muse GPU attention + VRAM KV): `muse_qkprep`/`muse_attn` in one submit
per layer; VRAM KV per layer (SWA ring/full) + host KV canonical; dual path
(host attention < 64 tokens, GPU above) keeps short/p2/24-gen/DFlash ids exact;
long ctx ~970 tokens hybrid 237 vs CPU 328 ms/step (1.38x), ids match; head-first
fit restores 31 + GPU head; bench 233-250 vs 417-458 ms/tok; M6 §2.101,
`round97_handoff.md`.''', 1)
    return s

rw('README.md', readme)

def stretch(s):
    s = s.replace('# Stretch objective status (rounds 1-96)', '# Stretch objective status (rounds 1-97)', 1)
    s = s.replace('M6_RESULTS 2.29-2.100', 'M6_RESULTS 2.29-2.101', 1)
    s = s.replace('## 7. Muse-Glimmer-1.5-30B text decoder + vision + DFlash2 + tiled prompt GEMM + prompt-lookup speculation + Vulkan layer offload (rounds 70-96; CPU backend + Vulkan layer offload)',
                  '## 7. Muse-Glimmer-1.5-30B text decoder + vision + DFlash2 + tiled prompt GEMM + prompt-lookup speculation + Vulkan layer offload + GPU attention/KV (rounds 70-97; CPU backend + Vulkan layer offload + GPU attention/KV)', 1)
    old = '| Layer offload (rounds 95-96) |'
    assert old in s
    s = s.replace(old, '| Layer offload (rounds 95-97) | **Done; GPU attention/KV** | `muse_gpu.rs` + `--ngl` (default 31 + GPU head; greedy/head-first fit; `--ngl 40` ~36 + CPU head at ctx 4096; `0` = CPU-only): first `ngl` layers\' projections/FFN (IQ3_XXS/Q4_K) + optional 924 MiB Q5_K head on Vulkan; round 97 `muse_qkprep`/`muse_attn` run qk-norm/RoPE/KV write + causal GQA/SWA online-softmax attention + sigmoid gate + `wo` in one submit, with per-layer VRAM KV (SWA ring/full) and host KV canonical; dual path: host attention < 64 tokens (round-96 ids exact), GPU >= 64. Bench short ctx: CPU 417-458 vs default 233-250 ms/tok (~1.8x); long ctx ~970 tokens hybrid 237.3 vs CPU 328.4 ms/step (1.38x), ids match; ~220 tokens hybrid 234-260 (CPU 438-455 earlier noisy window). Short 16/24-gen/p2 exact, DFlash 14/14 (2403 ms), prompt-lookup 14/14 (3183 ms), serve Italy/Rome; `--ngl 0` strict parity. `docs/MUSE_LAYER_OFFLOAD.md`, M6 2.101. |', 1)
    s = s.replace('engine **44 + 8 ignored** (new attention_avx2 test; `muse_gemv_bench` ignored)',
                  'engine **44 + 8 ignored** (GPU attention kernels exercised via runs/bench/DFlash/long ctx)', 1)
    return s

rw('docs/STRETCH_STATUS.md', stretch)

def arch(s):
    s = s.rstrip() + '''

- **ADR-34 — Muse GPU attention + VRAM KV for offloaded layers, with a
  host-attention parity threshold (round 97).** Follow-up to ADR-32/33.
  - `muse_qkprep.comp` (one workgroup per q/kv head, wave32): per-head RMSNorm
    with the layer q/k-norm weights and eps, NORM-RoPE on SWA layers, K/V write
    into the layer VRAM cache (`[cache_len][n_kv][hd]`; SWA ring slot
    `pos % cache_len`, full layers slot `pos`), and host staging copies of the
    post-norm/rope K and raw V.
  - `muse_attn.comp` (one workgroup per query head, wave32): GQA head mapping,
    online softmax (no score buffer, any ctx), causal/SWA range, sigmoid output
    gate. `FwdKernels` gains `muse_qkprep` (10 bindings, push 32) and
    `muse_attn` (5 bindings, push 28).
  - `MuseGpu::qkv_attn_wo` is one submit per offloaded layer: q/k/v/gate GEMVs
    (device outputs) -> qkprep -> attn -> `wo` (device attention -> host proj).
    Host reads proj + kout/vout only; the host KV cache is still written every
    token and stays canonical for snapshots/rollback/CPU layers. `upload_kv`
    stages the host prefix in ring order when the VRAM cache is stale (first
    GPU-attention token, threshold crossing, verify rollback, snapshot restore);
    normal decode does no KV upload.
  - Dual path: host attention below `gpu_attn_min` (default 64; env
    `INF_MUSE_GPU_ATTN_MIN`, `INF_MUSE_GPU_ATTN=0` disables) keeps round-96
    numerics and ids on short checks; GPU attention at/above it. `gpu_kv_pos`
    tracks the VRAM cache; host-mode steps mark it stale so crossing the
    threshold uploads once.
  - Greedy fit: requested `ngl <= 32` reserves the GPU head first (default 31 +
    GPU head survives a tight budget despite VRAM KV); `--ngl 40` fills layers
    first (36 + CPU head at ctx 4096 with VRAM KV; 4 MB/SWA layer, 8 MB/full).
  - Results: long ctx ~970 tokens (p2 x18, ctx 2048) CPU 328.4 ms/step (prompt
    59.2 s) vs hybrid 237.3 ms/step (prompt 58.1 s) = 1.38x, ids match; ~220
    tokens hybrid 234-260 ms/step; short-ctx bench 233-250 ms/tok vs 417-458 CPU
    (~1.8x); DFlash 14/14 (2403 ms, verify CPU); prompt-lookup 14/14 (3183 ms).
    Ring wrap at ctx > 2048 is reviewed but not yet exercised live; GPU
    prompt/spec verify and faster CPU IQ decode remain open.
'''
    return s

rw('docs/ARCHITECTURE.md', arch)

def ef(s):
    s = s.replace('## 4b. Example: muse-glimmer (rounds 70-96, CPU backend + Vulkan layer offload)', '## 4b. Example: muse-glimmer (rounds 70-97, CPU backend + Vulkan layer offload + GPU attention/KV)', 1)
    old = '  `round96_handoff.md`.'
    assert old in s
    s = s.replace(old, old + '''
- Round 97 Muse GPU attention + VRAM KV: `muse_qkprep` (qk-norm/RoPE/KV write,
  host staging) and `muse_attn` (causal GQA/SWA online softmax + sigmoid gate)
  shaders; `qkv_attn_wo` = one submit per offloaded layer; per-layer VRAM KV
  (SWA ring/full) with host KV canonical; `upload_kv` resyncs on prefill/verify/
  snapshot/threshold; dual path (host attention < 64 tokens for parity, GPU
  above); head-first fit for <= 32 layers. Long ctx ~970 tokens: hybrid 237.3 vs
  CPU 328.4 ms/step (1.38x), ids match; short bench 233-250 vs 417-458 ms/tok.
  Details: `docs/MUSE_LAYER_OFFLOAD.md`; M6 2.101 / `round97_handoff.md`.''', 1)
    return s

rw('docs/ENGINE_FLOW.md', ef)

def oracle(s):
    s = s.rstrip() + '''

## Round 97: new Muse attention shaders only; Qwen4 re-verified
- Round 97 adds `muse_qkprep.comp`/`muse_attn.comp` and does not change the
  shared `gemv_iq`/Q4_K/Q5_K shaders. Re-ran Qwen4 on the round-97 binary and
  moved model path `S:\\qwen4\\qwen4-35b-iq3\\...gguf`: ids
  `[11751,13,561,6511,314,9338,369,11751]`, logits 17.591295 / 16.203796 /
  16.121712, cold prompt 250.6 ms / decode 54.4 ms/step. The ignored oracle
  tests still hardcode the old model path.
'''
    return s

rw('docs/QWEN4_ORACLE.md', oracle)

for path, txt in [
    ('docs/REQUIREMENTS.md', '''

**Round 97 (Muse GPU attention + VRAM KV; M6 2.101).** `muse_qkprep.comp` (per q/kv head: RMSNorm + NORM-RoPE on SWA + K/V write to VRAM `[cache_len][n_kv][hd]` with SWA ring `pos % cache_len`, full `pos`; host kout/vout staging) and `muse_attn.comp` (per q head: GQA mapping, online softmax, causal/SWA range, sigmoid gate); `FwdKernels` gains both; `MuseGpu` per-layer VRAM KV (4 MB/SWA at ctx 4096, 8 MB/full), q/k-norm weights, `qkv_attn_wo` one submit (qkv -> qkprep -> attn -> wo; device q/k/v/gate/attn; host proj/kout/vout), host KV written every token, `upload_kv` resync (prefill/threshold/verify/snapshot), `qkv_host`/`wo_host` short path; dual path `INF_MUSE_GPU_ATTN_MIN` default 64 (`INF_MUSE_GPU_ATTN=0` disables); head-first greedy fit for requested `ngl <= 32` (default 31 + GPU head), `--ngl 40` = 36 + CPU head at ctx 4096. Long ctx ~970 tokens: hybrid 237.3 vs CPU 328.4 ms/step (1.38x), ids match; ~220 tokens hybrid 234-260 ms/step; bench short ctx 233-250 vs 417-458 ms/tok (~1.8x); short 16/24-gen/p2 exact, DFlash 14/14 (2403 ms), prompt-lookup 14/14 (3183 ms), serve Italy/Rome; `--ngl 0` strict parity. Qwen4 re-verified; workspace green (engine 44 + 8 ignored). `tools/ref/round97_handoff.md`.
'''),
    ('docs/IMPLEMENTATION_PLAN.md', '''

**Round 97 (Muse GPU attention + VRAM KV; M6 2.101).** `shaders/muse_qkprep.comp`, `shaders/muse_attn.comp`; `inferdna2-kernels` `FwdKernels.muse_qkprep`/`muse_attn`; `muse_gpu.rs` per-layer KV caches + q/k-norm upload, `qkv_attn_wo`, `upload_kv`, `qkv_host`/`wo_host`, head-first greedy fit; `muse_cpu.rs` `gpu_attn_min`, `gpu_kv_pos`, `sync_gpu_kv`, dual-path `forward_layer_gpu`, `kout`/`vout`/`rope_cs`; `main.rs` help, `capabilities.rs`; docs/MUSE_LAYER_OFFLOAD.md round-97 section; round97_handoff.md. Long ctx ~970 tokens hybrid 237.3 vs CPU 328.4 ms/step (1.38x), ids match; bench 233-250 vs 417-458 ms/tok; DFlash 14/14; prompt-lookup 14/14; Qwen4 re-verified.
'''),
    ('docs/m6_validation.txt', '''

Round 97 (Muse GPU attention + VRAM KV; M6 2.101)
- Shaders: muse_qkprep.comp (10 bindings, push 32; per q/kv head RMSNorm + RoPE
  on SWA + K/V cache write + host kout/vout) and muse_attn.comp (5 bindings,
  push 28; per q head GQA + online softmax + causal/SWA + sigmoid gate).
  FwdKernels: muse_qkprep, muse_attn. No change to shared gemv shaders.
- MuseGpu: per-layer VRAM KV [cache_len][n_kv][hd] (SWA ring cache_len=min(2048,
  max_ctx), full=max_ctx; 4/8 MB per layer at ctx 4096) + q/k-norm weights;
  qkv_attn_wo = one submit (qkv GEMV -> qkprep -> attn -> wo; device q/k/v/gate/
  attn; host proj + kout/vout); host KV written every token; upload_kv stages
  host prefix in ring order when gpu_kv_pos != pos; qkv_host/wo_host short path.
- Dual path: gpu_attn_min default 64; INF_MUSE_GPU_ATTN_MIN=n, INF_MUSE_GPU_ATTN=0
  host only. Host steps set gpu_kv_pos=usize::MAX so threshold crossing/restore
  uploads once.
- Head-first greedy fit for requested ngl <= 32: default 31 + GPU head at ctx
  4096 (~6.8 GiB with KV); --ngl 40 = 36 + CPU head. Default ids exact.
- Short ctx bench: CPU 417-458 ms/tok (2.28 t/s); default 31+GPU head 233-250
  ms/tok (4.14 t/s, ~1.8x); --ngl 40 (36+CPU head) 231-232 ms/tok (4.32 t/s);
  prompt 1245-1402 ms for 6/14 tok, overall prefill 9.0 tok/s.
- Runs: short 16-gen 247-255 ms/step, ids exact; 24-gen 254 ms/step, ids exact
  (CPU 536 in round-96 window); p2 16-gen ~251 ms, exact; DFlash k14 p2 14/14
  exact 2403 ms (verify CPU); prompt-lookup 14/14 exact 3183 ms (199 ms/step);
  serve short prompt "Paris. The capital of Italy is Rome", 2754 ms cold.
- Long ctx (~970 tokens, p2 x18, ctx 2048): CPU-only 328.4 ms/step (prompt 59.2 s)
  vs hybrid default 237.3 ms/step (prompt 58.1 s) = 1.38x; ids
  [200007,200022,140680] match. ~220 tokens: hybrid default 233.6 ms/step avg
  (prof pos 218-219 total 259-285, qkv 42-44, attn 17-19, ffn 189-211, head
  10.3); CPU 438-455 in earlier noisy window. INF_MUSE_GPU_ATTN=0 short ids
  unchanged.
- Parity: host path (<64 tok) reproduces round-96 ids exactly on short 16,
  24-gen, p2, DFlash, prompt-lookup, serve. GPU path matched CPU ids at 220 and
  970 tokens. All-GPU-attention without threshold flipped 24-gen token 18
  (near-tie) -> threshold kept. --ngl 0 strict reference.
- Qwen4: re-verified on moved path S:\\qwen4\\qwen4-35b-iq3\\: ids [11751,13,561,
  6511,314,9338,369,11751], logits 17.591295/16.203796/16.121712, prompt 250.6
  ms / decode 54.4 ms. Ignored oracle tests still hardcode old path.
- Tests: cargo test --release --workspace green: engine 44 + 8 ignored, gguf 7,
  model 1, serve 6, tokenizer 2; no leftover processes.
- Open: ring wrap >2048 tokens reviewed not live-tested; GPU prompt/spec verify
  still CPU (DFlash 2403 vs 2032 ms CPU-only); faster CPU IQ decode.
- Docs: docs/MUSE_LAYER_OFFLOAD.md (rounds 95-97), M6 2.101, README/STRETCH/
  ARCHITECTURE ADR-34/ENGINE_FLOW/ORACLE/REQUIREMENTS/IMPLEMENTATION_PLAN/
  capabilities, round97_handoff.md.
'''),
]:
    with open(path, 'a', encoding='utf-8', newline='') as f:
        f.write(txt)

print('r97 docs updated')
