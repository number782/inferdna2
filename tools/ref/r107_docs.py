# Round 107 docs: QSA attention on GPU + one wait per token.

def rep(s, old, new, path=''):
    assert old in s, f'{path}: anchor not found: {old[:90]!r}'
    return s.replace(old, new, 1)

def rw(p, fn):
    s = open(p, encoding='utf-8').read()
    out = fn(s)
    assert out != s, f'no change in {p}'
    open(p, 'w', encoding='utf-8', newline='').write(out)

def muse(s):
    s = rep(s, '# Muse-Glimmer-1.5-30B layer offload (rounds 95-106)',
            '# Muse-Glimmer-1.5-30B layer offload (rounds 95-107)', 'MUSE')
    s = rep(s, 'GPU-decided MoE (top-8 + LRU cache + device cache fill) + deferred GDN/QSA-ffn (round 106)**.',
            'GPU-decided MoE (top-8 + LRU cache + device cache fill) + deferred GDN/QSA-ffn (round 106), QSA attention on GPU + one wait per token (round 107)**.', 'MUSE')
    s = rep(s, 'ring (48-gen ~34 ms; greedy ids exact, logits drift 2-3e-6 from GPU exp).\nDetails in the round-96..106 sections below.',
            'ring (48-gen ~34 ms; greedy ids exact, logits drift 2-3e-6 from GPU exp). Round 107 moves the QSA\nsparse attention itself to the GPU (prep/RoPE/pool, indexer top-k, GQA,\n`wo`) and defers the residual copy and PLE too, so a token waits only at\nthe head (48-gen ~32.3 ms; greedy ids exact, logits drift ~4e-6). Details in\nthe round-96..107 sections below.', 'MUSE')
    add = '''## Round 107: QSA attention on GPU and one host wait per token

**Why.** After round 106 the QSA projection pipe still synced every QSA layer
(10 per token) because the CPU computed the sparse QSA attention from the
five projection vectors, and the residual copy + PLE pipe were still sync
submits. The QSA math is small and regular (4-head indexer, 4-cell pool,
top-512 pools, 16-head GQA over 2 KV heads, head_dim 256) and fits on the
GPU; moving it removes the last projection syncs and the host attention.

**What.**
- `shaders/qsa_prep.comp` (local 256, 7 bindings, 32 B push): per token:
  raw indexer key -> 4-cell ring; on block completion mean -> RMSNorm ->
  partial NeoX RoPE at block start -> pooled key; indexer query rows
  (RMSNorm + RoPE); K per-head RMSNorm + RoPE into the layer's K history
  cell `pos`; raw V into V history cell `pos`; query normalized `q_n` and
  sigmoid `gate` from `wq`. Host-precomputed `theta^(-2j/64)` frequencies
  are passed in a device buffer (matches CPU `powf`); `cos/sin` are GPU.
  `qg` first/second halves are q/gate as in the CPU reference; `n_rot=64`.
- `shaders/qsa_select.comp` (local 256, 3 bindings, 20 B push): **dense
  shortcut** when `n_cells <= 2051 = top_k + kpool - 1` (all pools selected +
  tail => every cell attended): fills `sel = 0..n_cells-1` directly (no
  indexer scores needed). Sparse (`n_cells > 2051`): indexer scores
  `(1/sqrt(128)) sum_h ReLU(qrows_h . pooled_p)` in shared memory, parallel
  rank by (score desc, index asc), top 512 pools (top_k/kpool) in rank order,
  then the incomplete tail cells padded with sentinel `n_cells` to kpool-1=3.
- `shaders/qsa_attend.comp` (local 256, 5 bindings, 16 B push; grid x=16):
  one WG per query head; GQA `kh = h/8`; `scale = 1/sqrt(256) = 0.0625`;
  scores = q_n . K_hist[cell]; softmax; `attn[h] = gate * sum p*V_hist[cell]`
  into device `qsa_attn`.
- `Qwen4Gpu`: `QsaGpuCfg` + `qsa_slots`; per-layer norm vectors (`q_norm`,
  `k_norm`, `idx_q_norm`, `idx_k_norm` = 768 f32/layer) and RoPE inverse
  frequencies; fixed scratch (`qsa_tmp` qrows/qn/gate, `qsa_sel`, `qsa_attn`);
  `prepare_qsa(ctx)` allocates the ctx-sized K/V history and pool state and
  builds the three sets; `wo_qsa_set` runs the `wo` GEMV reading `qsa_attn`
  directly; `record_qsa_attn` + `qsa_layer_gpu` record the whole QSA layer in
  one deferred ring submit (combine -> attn mHC -> five projections ->
  prep/select/attend -> wo -> combine -> ffn mHC -> router ->
  `record_moe_gpu`).
- `write_residual_deferred` (copy on the ring) and `ple_pipe_deferred`
  (single PLE layer: Qwen4 layer 1) are deferred too; with GDN/QSA/ffn on the
  ring a token now has **one host wait: `finish_head`** (was ~13 after r106,
  ~51 before).
- Cache reserve: the 4 GiB u32 cache cap normally fills 90 slots, leaving
  only ~160-200 MiB free on the 8 GB card. `open_with_ctx` (Session passes
  `--ctx`) and `Qwen4Gpu::open` auto-reduce the cache slots so the QSA state
  fits: ctx 16384 -> **76 slots** + 660 MiB QSA state; ctx 4096 -> 88 + 165;
  ctx 2048 -> 90 + 83; ctx 32768 -> 59 + 1320. `INF_QWEN4_CACHE_SLOTS`
  overrides the auto size (and may make QSA fall back to host if it no longer
  fits). `--ctx > 32768` or `INF_QWEN4_HOST_QSA=1` (or alloc failure) uses
  the round-106 host QSA attention + `qsa_ffn_moe_gpu` path.

**Correctness.**
- `qsa_gpu_bench` (ignored test): dense 8 tokens vs CPU `qsa_attention_pre`
  max diff **6e-8**; sparse 2100-cell history max diff **2.8e-7**; selected
  cell *sets* equal (one near-tie pool pair swapped rank by indexer FMA
  rounding; sel first 12 identical).
- End-to-end greedy ids exact: 8-gen `[11751,13,561,6511,314,9338,369,11751]`;
  24-gen ids identical; 48-gen ids identical to host-QSA
  (`gpu==host` over 48 tokens); a 30-token prompt 16-gen ids identical.
- Logits drift: 17.591297 / 16.203794 / 16.121712 vs round-106
  17.591293 / 16.203793 / 16.121712 (+4e-6/+1e-6/0); 30-token prompt first
  logits 23.300217 vs 23.300215, 15.661877 vs 15.661871. Sources: GPU
  `exp`/`cos`/`sin` and FMA contraction in indexer GQA dots (the round-105
  host path with `INF_QWEN4_HOST_MOE=1` is still bit-exact:
  17.591295/16.203796/16.121712).
- Fallbacks verified: `INF_QWEN4_HOST_QSA=1` (host attention + GPU MoE),
  `--ctx 512` (48-gen ids equal), explicit `INF_QWEN4_CACHE_SLOTS=90`
  (alloc fails -> host QSA, ids exact), trace path old (280 moe lines / 7
  tokens), `INF_QWEN4_HOST_MOE=1` exact.

**Measured** (loaded desktop; same-window A/B, 48-gen).
- GPU QSA (cache 76): **32.3/32.4 ms**/step, prompt 284.0/284.1 ms.
  Host QSA cache 76: 33.6 ms, prompt 287-288 ms.
  Host QSA cache 90 (= round-106 default): 34.0/34.2 ms, prompt
  287.8/288.1 ms. -> **~1.7-1.9 ms/token** vs r106 (~1.2-1.3 ms QSA gain
  plus the cache reserve), prompt ~4 ms faster.
- Attention shape: dense (n_cells <= 2051) is all cells; sparse top-k =
  2048 cells + 3 tail. Short-context per-layer K/V traffic is tiny; at the
  top-k limit the 16-head GQA kernel re-reads K/V 8x (2 KV heads) ->
  ~650 MB/token at pos ~2048, so a GQA-shared (2 WG, 8 heads per KV head)
  variant is the natural next optimisation for long contexts.

'''
    s = rep(s, '## What is not done / next steps', add + '## What is not done / next steps', 'MUSE')
    old = '6. **Qwen4 / other engines**: **round 106:'
    i = s.index(old)
    j = s.index('\n', i)
    newline = ('6. **Qwen4 / other engines**: **round 107: QSA attention on GPU + one wait per token.** '
               '`qsa_prep` (RoPE/norm/pool/history), `qsa_select` (dense fill for n_cells <= 2051; sparse indexer '
               'top-512 pools + tail), `qsa_attend` (16-head GQA, 2 KV heads, hd 256, scale 0.0625, sigmoid gate) write '
               '`qsa_attn`; `wo` GEMV reads it directly; `qsa_layer_gpu` records the whole QSA layer as one deferred ring '
               'submit; `write_residual_deferred` + `ple_pipe_deferred` mean **one host wait per token (head)**. QSA K/V '
               'history f32: 40 KB/token -> 660 MiB at ctx 16384; `open_with_ctx` auto-shrinks cache 90 -> 76 slots to '
               'fit (ctx 32768 -> 59 slots/1320 MiB; ctx 2048 -> 90/83 MiB); `INF_QWEN4_HOST_QSA=1` or ctx>32768 -> r106 '
               'host QSA path. 48-gen **32.3/32.4 vs 34.0/34.2 ms** r106 default; prompt 284 vs 288 ms (~1.7-1.9 '
               'ms/token). Greedy ids exact (8/24/48-gen; 30-token prompt identical; gpu==host 48 ids); logits drift '
               '4e-6/1e-6/0 (17.591297/16.203794/16.121712 vs 17.591293/16.203793/16.121712); ignored `qsa_gpu_bench` '
               'dense diff 6e-8 / sparse 2100-cell 2.8e-7. Remaining: GQA-shared long-context attention (8x less K/V '
               'traffic), MoE cache-miss copy (~6-8 ms, >90 slots need u64 offsets), bit-exact only via host path. '
               'Round 106: GPU-decided MoE + deferred GDN/QSA-ffn (~1.8-2.5 ms; ids exact, logits 2-3e-6). Round 105: '
               'down8 + shared-Q8 fix + deferred MoE. Round 104: GDN/gate-up fusions; LFU/decay-write negatives; GDN near '
               'DRAM floor. Research reports')
    s = s[:i] + newline + s[j:]
    return s

rw('docs/MUSE_LAYER_OFFLOAD.md', muse)

def m6(s):
    old = 'Status: **round 106 done:'
    new = '''Status: **round 107 done: QSA attention on GPU + one host wait per token.** `qsa_prep` (local 256, 7 bindings, 32 B push: raw-key 4-cell ring + block mean/RMSNorm/RoPE pooling, indexer q rows, K norm+RoPE, V raw, q_n + sigmoid gate; host-computed theta^(-2j/64) frequencies), `qsa_select` (dense `sel=0..n_cells-1` when n_cells <= top_k+kpool-1 = 2051; sparse indexer scores `(1/sqrt128) sum_h ReLU(qrows.pooled)` + parallel rank top-512 pools in rank order + tail cells, 3 bindings, 20 B push), `qsa_attend` (grid 16, 5 bindings, 16 B push; GQA 8, hd 256, scale 0.0625, sigmoid gate, -> `qsa_attn`). `Qwen4Gpu`: `QsaGpuCfg`/`qsa_slots`, per-layer norm buffer (768 f32) + rope-inv, fixed scratch, `prepare_qsa(ctx)` ctx-sized K/V history+pool state, `wo_qsa_set` (wo GEMV reads `qsa_attn`), `record_qsa_attn`/`qsa_layer_gpu` (whole QSA layer in one deferred ring submit). `write_residual_deferred` + `ple_pipe_deferred` (single PLE layer) -> **one host wait per token (`finish_head`)**. `open_with_ctx`/`qsa_ctx_hint`: cache auto-shrinks to leave VRAM for QSA (ctx 16384 -> 76 slots + 660 MiB; 4096 -> 88 + 165; 2048 -> 90 + 83; 32768 -> 59 + 1320); `INF_QWEN4_HOST_QSA=1`/ctx>32768/alloc failure -> r106 host QSA + `qsa_ffn_moe_gpu`. 48-gen A/B: GPU QSA cache76 **32.3/32.4** vs host QSA cache90 34.0/34.2 ms (r106 default; host cache76 33.6); prompt 284 vs 288 ms (~1.7-1.9 ms/token). Greedy ids exact: 8-gen `[11751,13,561,6511,314,9338,369,11751]`, 24-gen identical, 48-gen identical to host (`gpu==host`), 30-token prompt 16-gen identical. Logits 17.591297/16.203794/16.121712 vs r106 17.591293/16.203793/16.121712 (+4e-6/+1e-6/0; GPU exp/cos/sin + FMA); host fallback bit-exact 17.591295/16.203796/16.121712. New ignored `qsa_gpu_bench`: dense 8-token 6e-8; sparse 2100-cell 2.8e-7; sel sets equal. Trace 280 lines/7 tokens; ctx512 48-gen ids equal; cache90 explicit -> host fallback. Tests: engine 45 + 13 ignored, gguf 7, model 1, serve 6, tokenizer 2. Status: **round 106 done:'''
    s = rep(s, old, new, 'M6')
    oldb = '- Round 106: GPU-decided MoE (top-8 + LRU cache + device cache fill) + deferred GDN/QSA-ffn.'
    bullet = '''- Round 107: QSA attention on GPU + one host wait per token.
  - `shaders/qsa_prep.comp` (local 256, 7 bindings, 32 B push): raw-key ring + block mean/RMSNorm/RoPE pooling; indexer q rows; K norm+RoPE into K hist at pos; raw V into V hist; q_n + sigmoid gate from wq; host-precomputed `theta^(-2j/64)` frequencies in a device buffer (CPU `powf` match); GPU cos/sin.
  - `shaders/qsa_select.comp` (local 256, 3 bindings, 20 B push): dense shortcut `sel=0..n_cells-1` for n_cells <= 2051 (all cells attended); sparse indexer scores in shared memory + parallel rank by (score desc, index asc) -> top 512 pools (rank order) + tail cells (sentinel n_cells).
  - `shaders/qsa_attend.comp` (local 256, 5 bindings, 16 B push, grid 16): GQA kh=h/8, hd 256, scale 0.0625, sigmoid gate -> `qsa_attn` device buffer.
  - `qwen4_gpu.rs`: `QsaGpuCfg`/`qsa_slots`, `qsa_norms` (768 f32/layer), `qsa_rope_inv`, `qsa_tmp`/`qsa_sel`/`qsa_attn`, `prepare_qsa(ctx)`, `wo_qsa_set`, `record_qsa_attn`, `qsa_layer_gpu` (combine -> attn mHC -> 5 projections -> prep/select/attend -> wo -> combine_wo -> ffn mHC -> router -> MoE; one deferred ring submit); `write_residual_deferred`, `ple_pipe_deferred`; cache reserve via `qsa_ctx_hint` in `open`.
  - `qwen4_cpu.rs`: `open_with_ctx`, `gpu_qsa` branch: QSA layer -> `qsa_layer_gpu`, residual + PLE deferred; `INF_QWEN4_HOST_QSA`/ctx>32768 -> r106 host QSA path. `session.rs` uses `open_with_ctx`.
  - Correctness: `qsa_gpu_bench` dense 8-token maxdiff 6e-8; sparse 2100-cell 2.8e-7; sel sets equal (one near-tie pool rank swap). Greedy ids exact 8/24/48-gen (`gpu==host` 48) and 30-token prompt 16-gen. Logits 17.591297/16.203794/16.121712 vs r106 17.591293/16.203793/16.121712 (+4e-6/+1e-6/0); host fallback bit-exact. Trace old path 280 lines; ctx512 48-gen ids equal; `INF_QWEN4_CACHE_SLOTS=90` -> QSA alloc fallback host, ids exact.
  - Perf: 48-gen GPU QSA cache76 **32.3/32.4** vs host QSA cache90 34.0/34.2 ms (host cache76 33.6); prompt 284 vs 288 ms -> **~1.7-1.9 ms/token**. QSA state: 40 KB/token f32 -> 660 MiB at ctx 16384 (cache 90 -> 76 slots); ctx 4096 -> 88 slots/165 MiB; ctx 2048 -> 90/83; ctx 32768 -> 59/1320.
  - Tests green: engine 45 + 13 ignored (new ignored `qsa_gpu_bench`), gguf 7, model 1, serve 6, tokenizer 2.
- Round 106: GPU-decided MoE (top-8 + LRU cache + device cache fill) + deferred GDN/QSA-ffn.'''
    s = rep(s, oldb, bullet, 'M6')
    oldsec = '\n## 3. Results (same measurement window; GW2 sharing the GPU)'
    sec = '''
### 2.111 Round 107: QSA attention on GPU and one wait per token

**Idea.** After r106 the QSA projection pipe still synced on every QSA layer
(10/token) because the CPU computed the sparse QSA attention from the five
projection vectors, and the residual copy + PLE pipe were still sync submits.
The QSA math is small and regular, so moving it to the GPU removes the last
projection syncs and the host attention.

**Kernels.** `qsa_prep` (raw-key ring/block pool, indexer q, K norm+RoPE, V,
q_n + gate; host-computed RoPE frequencies); `qsa_select` (dense `sel=0..n-1`
when n_cells <= 2051; sparse indexer scores + parallel rank top-512 pools +
tail); `qsa_attend` (16 WGs, GQA 8, hd 256, scale 0.0625, sigmoid gate ->
`qsa_attn`). `wo` GEMV reads `qsa_attn` directly; `qsa_layer_gpu` records the
whole QSA layer in one deferred ring submit. `write_residual_deferred` and
`ple_pipe_deferred` defer the remaining sync submits -> a token waits only at
`finish_head`.

**Memory.** QSA f32 K/V history is 40 KB/token (10 layers x 2 KV heads x 256
x K+V); 660 MiB at ctx 16384. The 4 GiB u32 cache cap normally fills 90 slots
and leaves only ~160-200 MiB free on the 8 GB card, so `open_with_ctx` tells
the cache auto-sizer the context up front and it reserves space: ctx 16384 ->
76 slots; 4096 -> 88; 2048 -> 90; 32768 -> 59. `INF_QWEN4_HOST_QSA=1` or
ctx > 32768 keeps the host attention path (`--ctx 32768` fits with 59 slots).
Explicit `INF_QWEN4_CACHE_SLOTS` overrides (and may force the host fallback).

**Validation.** New ignored `qsa_gpu_bench`: dense 8 tokens maxdiff 6e-8 vs
CPU `qsa_attention_pre`; sparse 2100-cell history 2.8e-7; selected cell sets
equal (one near-tie pool rank swap from indexer FMA). End-to-end: greedy ids
exact 8/24/48-gen (`gpu==host` 48), 30-token prompt 16-gen exact; logits
17.591297/16.203794/16.121712 vs r106 17.591293/16.203793/16.121712
(+4e-6/+1e-6/0; GPU exp/cos/sin + FMA); 30-token prompt 23.300217 vs
23.300215 and 15.661877 vs 15.661871. `INF_QWEN4_HOST_MOE=1` keeps the
bit-exact r105 path 17.591295/16.203796/16.121712.

**Measured** (48-gen, same window): GPU QSA cache 76 **32.3/32.4 ms** vs
r106 default (host QSA cache 90) 34.0/34.2 ms; host QSA cache 76 33.6 ms;
prompt 284.0/284.1 vs 287.8/288.1 ms -> **~1.7-1.9 ms/token**, ~4 ms prompt.
Remaining: long-context QSA attention (16 heads re-read K/V 8x; a GQA-shared
2-WG kernel would cut K/V traffic 8x at the top-k limit), MoE cache-miss copy
(~6-8 ms; >90 slots needs u64 offsets), bit-exact only via host path.

## 3. Results (same measurement window; GW2 sharing the GPU)'''
    s = rep(s, oldsec, sec, 'M6')
    return s

rw('docs/M6_RESULTS.md', m6)

def readme(s):
    s = rep(s, 'rounds 1–68 done + rounds 70-106 Muse-Glimmer', 'rounds 1–68 done + rounds 70-107 Muse-Glimmer', 'README')
    s = rep(s, '(rounds 70-106, CPU backend', '(rounds 70-107, CPU backend', 'README')
    s = rep(s, '- **Layer offload (rounds 95-106)**:', '- **Layer offload (rounds 95-107)**:', 'README')
    s = rep(s, '  New ignored `qwen4_select_copy_bench`; `INF_QWEN4_MOE_STATS=1` miss stats.\n  M6 §2.110.\n\n- `inferdna2-model`',
            '''  New ignored `qwen4_select_copy_bench`; `INF_QWEN4_MOE_STATS=1` miss stats.
  M6 §2.110. Round 107: QSA attention on GPU (`qsa_prep` RoPE/pool/history,
  `qsa_select` dense shortcut <=2051 cells or indexer top-512 pools,
  `qsa_attend` 16-head GQA, `wo` reads `qsa_attn`) + deferred residual/PLE ->
  **one host wait per token (head)**. QSA f32 K/V 40 KB/token (660 MiB at ctx
  16384); cache auto-reserved 90 -> 76 slots (ctx 32768 -> 59; 2048 -> 90).
  48-gen **32.3/32.4 vs 34.0/34.2 ms** r106 default; prompt 284 vs 288 ms
  (~1.7-1.9 ms/token). Greedy ids exact (8/24/48-gen; 30-token prompt
  identical; gpu==host 48 ids); logits 17.591297/16.203794/16.121712
  (+4e-6/+1e-6/0 vs r106); `INF_QWEN4_HOST_QSA=1`/ctx>32768 -> r106 host
  attention. New ignored `qsa_gpu_bench` (dense 6e-8, sparse 2100-cell
  2.8e-7). M6 §2.111.

- `inferdna2-model`''', 'README')
    s = rep(s, 'M6 sections 2.74-2.110', 'M6 sections 2.74-2.111', 'README')
    old = 'Round 106 (GPU-decided MoE + deferred GDN/QSA-ffn; ids exact, logits 2-3e-6):'
    assert old in s
    s = s.replace(old, '''Round 107 (QSA attention on GPU + one wait per token; ids exact, logits ~4e-6):
`shaders/qsa_prep.comp` (7 bindings, 32 B push: raw-key ring/block
mean+RMSNorm+RoPE pool, indexer q rows, K norm+RoPE, V, q_n + sigmoid gate;
host-precomputed `theta^(-2j/64)` freq buffer), `qsa_select.comp` (3
bindings, 20 B push: dense `sel=0..n-1` for n_cells <= 2051; sparse indexer
scores + parallel rank top-512 pools + tail), `qsa_attend.comp` (5 bindings,
16 B push, grid 16: GQA 8, hd 256, scale 0.0625, sigmoid gate -> device
`qsa_attn`); `wo_qsa_set`; `qsa_layer_gpu` (one deferred ring submit per QSA
layer); `write_residual_deferred` + `ple_pipe_deferred` -> only `finish_head`
waits. QSA f32 K/V 40 KB/token -> 660 MiB at ctx 16384; `open_with_ctx`
auto-shrinks cache 90 -> 76 slots (ctx 4096 -> 88, 2048 -> 90, 32768 -> 59);
`INF_QWEN4_HOST_QSA=1` or ctx>32768 -> r106 host attention. 48-gen
**32.3/32.4 vs 34.0/34.2 ms** r106 default (host cache76 33.6); prompt 284 vs
288 ms. Greedy ids exact 8/24/48-gen; `gpu==host` 48 ids; 30-token prompt
16-gen identical; logits 17.591297/16.203794/16.121712 vs 17.591293/
16.203793/16.121712. Ignored `qsa_gpu_bench`: dense 6e-8, sparse 2100-cell
2.8e-7, sel sets equal. `--ctx 512` 48-gen ids equal; trace old 280 lines;
`INF_QWEN4_HOST_MOE=1` bit-exact. Tests: engine 45 + 13 ignored, gguf 7,
model 1, serve 6, tokenizer 2. M6 §2.111, `round107_handoff.md`.

''' + old, 1)
    old = '- **Qwen4 GPU-decided MoE + deferred GDN/QSA-ffn (round 106)**: top-8 +'
    s = s.replace(old, '''- **Qwen4 QSA attention on GPU + one wait per token (round 107)**: QSA
  prep/select/attend on GPU, whole QSA layer deferred, residual+PLE deferred;
  48-gen 32.3/32.4 vs 34.0/34.2 ms (~1.7-1.9 ms/token); greedy ids exact
  (8/24/48-gen), logits drift ~4e-6; QSA K/V 660 MiB at ctx 16384 (cache
  90 -> 76 slots); `INF_QWEN4_HOST_QSA=1` fallback. `docs/MUSE_LAYER_OFFLOAD.md`
  (round 107), M6 §2.111 / `tools/ref/round107_handoff.md`.

- **Qwen4 GPU-decided MoE + deferred GDN/QSA-ffn (round 106)**: top-8 +''', 1)
    s = rep(s, '`docs/MUSE_LAYER_OFFLOAD.md`, M6 §2.110 / `tools/ref/round106_handoff.md`.',
            '`docs/MUSE_LAYER_OFFLOAD.md`, M6 §2.111 / `tools/ref/round107_handoff.md`.', 'README')
    return s

rw('README.md', readme)

def stretch(s):
    s = rep(s, '# Stretch objective status (rounds 1-106)', '# Stretch objective status (rounds 1-107)', 'STRETCH')
    s = rep(s, 'M6_RESULTS 2.29-2.110', 'M6_RESULTS 2.29-2.111', 'STRETCH')
    s = rep(s, 'Docs: README rounds 1-68 + 70-106', 'Docs: README rounds 1-68 + 70-107', 'STRETCH')
    s = rep(s, 'GDN/gate-up fusions + down8 + deferred MoE + GPU-decided MoE (rounds 70-106;', 'GDN/gate-up fusions + down8 + deferred MoE + GPU-decided MoE + GPU QSA attention (rounds 70-107;', 'STRETCH')
    s = rep(s, '| Layer offload (rounds 95-106) |', '| Layer offload (rounds 95-107) |', 'STRETCH')
    s = rep(s, '`INF_QWEN4_HOST_MOE=1` keeps bit-exact r105. Qwen4 DLD/MTP. |',
            '''`INF_QWEN4_HOST_MOE=1` keeps bit-exact r105. Round 107: QSA attention on GPU (`qsa_prep`/`qsa_select`/`qsa_attend`, `qsa_layer_gpu`) + deferred residual/PLE -> one host wait per token (head); QSA f32 K/V 40 KB/token (660 MiB at ctx 16384; cache auto 90 -> 76 slots; `INF_QWEN4_HOST_QSA=1`/ctx>32768 -> host attention). 48-gen **32.3/32.4 vs 34.0/34.2 ms** r106 default (~1.7-1.9 ms/token); prompt 284 vs 288 ms. Greedy ids exact (8/24/48-gen, 30-token prompt; gpu==host 48 ids); logits drift 4e-6/1e-6/0; `qsa_gpu_bench` dense 6e-8, sparse 2100-cell 2.8e-7. Qwen4 DLD/MTP. |''', 'STRETCH')
    s = rep(s, '`round106_handoff.md`, `round*_handoff.md`', '`round106_handoff.md`, `round107_handoff.md`, `round*_handoff.md`', 'STRETCH')
    return s

rw('docs/STRETCH_STATUS.md', stretch)

def arch(s):
    return s.rstrip() + '''

- **ADR-44 — QSA attention on GPU and one host wait per token (round 107).**
  - `qsa_prep.comp` (7 bindings, 32 B push): raw-key 4-cell ring + block
    mean/RMSNorm/RoPE pooling, indexer query rows, K norm+RoPE into K history
    at `pos`, raw V into V history, q_n + sigmoid gate; host-precomputed
    `theta^(-2j/64)` frequencies in a device buffer (matches CPU `powf`);
    GPU cos/sin.
  - `qsa_select.comp` (3 bindings, 20 B push): dense shortcut `sel=0..n-1`
    for n_cells <= top_k+kpool-1 = 2051 (all cells attended); sparse indexer
    scores in shared memory + parallel rank (score desc, index asc), top 512
    pools in rank order, tail cells + sentinel.
  - `qsa_attend.comp` (5 bindings, 16 B push, grid 16): one WG per query
    head; GQA 8, hd 256, scale 0.0625, sigmoid gate -> `qsa_attn`.
  - `Qwen4Gpu`: `QsaGpuCfg`, `qsa_norms` (768 f32/layer), `qsa_rope_inv`,
    fixed scratch, `prepare_qsa(ctx)` (ctx-sized K/V history + pool state),
    `wo_qsa_set`, `record_qsa_attn`, `qsa_layer_gpu` (whole QSA layer in one
    deferred ring submit); `write_residual_deferred`, `ple_pipe_deferred`
    (single PLE layer) -> only `finish_head` waits per token.
  - `open_with_ctx`/`qsa_ctx_hint`: cache auto-shrinks for QSA state
    (ctx 16384 -> 76 slots + 660 MiB; 4096 -> 88 + 165; 2048 -> 90 + 83;
    32768 -> 59 + 1320). `INF_QWEN4_HOST_QSA=1`/ctx>32768/alloc failure ->
    round-106 host QSA + `qsa_ffn_moe_gpu`.
  - Validation: ignored `qsa_gpu_bench` dense 8 tokens 6e-8, sparse 2100-cell
    history 2.8e-7 vs CPU, sel sets equal (one near-tie pool rank swap).
    Greedy ids exact 8/24/48-gen (`gpu==host` 48), 30-token prompt 16-gen
    identical; logits 17.591297/16.203794/16.121712 vs r106 17.591293/
    16.203793/16.121712 (+4e-6/+1e-6/0); bit-exact host path unchanged.
  - Perf: 48-gen GPU QSA cache 76 **32.3/32.4** vs r106 default (host QSA
    cache 90) 34.0/34.2 ms (host cache 76 33.6); prompt 284 vs 288 ms ->
    ~1.7-1.9 ms/token. Remaining: GQA-shared long-context attention (8x less
    K/V traffic at the top-k limit ~650 MB/token), MoE cachemiss copy (~6-8 ms;
    >90 slots needs u64 offsets), bit-exact only via host path.
  - Tests: engine 45 + 13 ignored (new `qsa_gpu_bench`), gguf 7, model 1,
    serve 6, tokenizer 2.
'''
rw('docs/ARCHITECTURE.md', arch)

def ef(s):
    s = rep(s, '## 4b. Example: muse-glimmer (rounds 70-106,', '## 4b. Example: muse-glimmer (rounds 70-107,', 'ENGINE_FLOW')
    old = '  `round106_handoff.md`.'
    assert old in s
    s = s.replace(old, old + '''
- Round 107 Qwen4 QSA attention on GPU + one wait per token: `qsa_prep`
  (RoPE/norm/pool/history), `qsa_select` (dense <=2051 cells; sparse top-512
  pools), `qsa_attend` (16-head GQA -> `qsa_attn`), `wo` reads `qsa_attn`;
  `qsa_layer_gpu` whole QSA layer deferred; `write_residual_deferred` +
  `ple_pipe_deferred` -> only `finish_head` waits. QSA f32 K/V 40 KB/token
  (660 MiB at ctx 16384; cache auto 90 -> 76 slots; ctx 32768 -> 59 slots);
  `INF_QWEN4_HOST_QSA=1`/ctx>32768 -> r106 host attention. 48-gen 32.3/32.4
  vs 34.0/34.2 ms r106 default; greedy ids exact (8/24/48-gen; gpu==host 48);
  logits +4e-6/+1e-6/0; `qsa_gpu_bench` dense 6e-8 / sparse 2100-cell 2.8e-7.
  `docs/MUSE_LAYER_OFFLOAD.md`; M6 2.111 / `round107_handoff.md`.''', 1)
    return s

rw('docs/ENGINE_FLOW.md', ef)

def oracle(s):
    return s.rstrip() + '''

## Round 107: QSA attention on GPU + one wait per token (ids exact, logits ~4e-6)
- `qsa_prep` (RoPE/norm/pool/history), `qsa_select` (dense sel=0..n-1 when
  n_cells <= 2051; sparse indexer top-512 pools + tail), `qsa_attend`
  (16-head GQA, 2 KV heads, hd 256, scale 0.0625, sigmoid gate) ->
  device `qsa_attn`; `wo` GEMV reads it; `qsa_layer_gpu` is one deferred ring
  submit; residual copy + PLE deferred -> only `finish_head` waits.
- QSA f32 K/V history 40 KB/token (10 layers x 2 KV heads x 256 x K+V) =
  660 MiB at ctx 16384; cache auto-reserved 90 -> 76 slots (ctx 4096 -> 88,
  2048 -> 90, 32768 -> 59). `INF_QWEN4_HOST_QSA=1` or ctx>32768 -> r106 host
  QSA attention; explicit `INF_QWEN4_CACHE_SLOTS` may force that fallback.
- 48-gen: **32.3/32.4** vs r106 default 34.0/34.2 ms (host QSA cache 76
  33.6); prompt 284 vs 288 ms.
- Greedy ids exact: 8-gen [11751,13,561,6511,314,9338,369,11751]; 24-gen
  identical; 48-gen identical to host (`gpu==host`); 30-token prompt 16-gen
  identical. Logits 17.591297/16.203794/16.121712 vs 17.591293/16.203793/
  16.121712 (+4e-6/+1e-6/0; GPU exp/cos/sin + FMA); 30-token prompt
  23.300217/18.476009/15.661877 vs 23.300215/18.476009/15.661871.
- `qsa_gpu_bench` (ignored): dense 8 tokens 6e-8; sparse 2100-cell history
  2.8e-7; selected cell sets equal (one near-tie pool rank swap).
- `INF_QWEN4_HOST_MOE=1`/trace keep the bit-exact r105 path; `--ctx 512`
  48-gen ids equal; `INF_QWEN4_CACHE_SLOTS=90` -> QSA alloc fails -> host
  fallback, ids exact.
'''
rw('docs/QWEN4_ORACLE.md', oracle)

for path, txt in [
    ('docs/REQUIREMENTS.md', '''

**Round 107 (QSA attention on GPU + one wait per token; M6 2.111).** `qsa_prep` (7 bindings, 32 B push: raw-key 4-cell ring/block mean+RMSNorm+RoPE pooling, indexer q rows, K norm+RoPE into history, raw V, q_n + sigmoid gate; host-computed `theta^(-2j/64)` freq buffer), `qsa_select` (3 bindings, 20 B push: dense `sel=0..n-1` for n_cells <= 2051; sparse indexer scores + parallel rank top-512 pools + tail), `qsa_attend` (5 bindings, 16 B push, grid 16: GQA 8, hd 256, scale 0.0625, sigmoid gate -> `qsa_attn`); `wo_qsa_set`; `qsa_layer_gpu` (whole QSA layer in one deferred ring submit); `write_residual_deferred` + `ple_pipe_deferred` -> only `finish_head` waits per token. QSA f32 K/V 40 KB/token -> 660 MiB at ctx 16384; `open_with_ctx` auto-shrinks cache 90 -> 76 slots (ctx 4096 -> 88, 2048 -> 90, 32768 -> 59); `INF_QWEN4_HOST_QSA=1` or ctx>32768 -> r106 host attention. 48-gen: GPU QSA cache76 **32.3/32.4** vs r106 default 34.0/34.2 ms (host cache76 33.6); prompt 284 vs 288 ms (~1.7-1.9 ms/token). Greedy ids exact 8/24/48-gen (`gpu==host` 48), 30-token prompt 16-gen identical; logits 17.591297/16.203794/16.121712 vs 17.591293/16.203793/16.121712 (+4e-6/+1e-6/0; GPU exp/cos/sin + FMA); `INF_QWEN4_HOST_MOE=1` bit-exact 17.591295/16.203796/16.121712. New ignored `qsa_gpu_bench`: dense 6e-8, sparse 2100-cell 2.8e-7, sel sets equal. `--ctx 512` 48-gen ids equal; trace old path 280 lines; explicit cache90 -> QSA alloc fallback host, ids exact. Tests: engine 45 + 13 ignored, gguf 7, model 1, serve 6, tokenizer 2. `tools/ref/round107_handoff.md`.
'''),
    ('docs/IMPLEMENTATION_PLAN.md', '''

**Round 107 (QSA attention on GPU + one wait per token; M6 2.111).** `shaders/qsa_prep.comp`, `qsa_select.comp`, `qsa_attend.comp`; `FwdKernels` fields; `qwen4_gpu.rs` `QsaGpuCfg`/`qsa_slots`/`qsa_norms`/`qsa_rope_inv`/`qsa_tmp`/`qsa_sel`/`qsa_attn`/`prepare_qsa`/`wo_qsa_set`/`record_qsa_attn`/`qsa_layer_gpu`/`write_residual_deferred`/`ple_pipe_deferred`; cache reserve via `qsa_ctx_hint`; `qwen4_cpu.rs` `open_with_ctx` + `gpu_qsa` branch; `session.rs` `open_with_ctx`; ignored `qsa_gpu_bench`. Greedy ids exact; logits ~4e-6; ~1.7-1.9 ms/token.
'''),
    ('docs/m6_validation.txt', '''

Round 107 (QSA attention on GPU + one wait per token; M6 2.111)
- New kernels (all local 256, None subgroup): `qsa_prep` (7 bindings, 32 B
  push): raw-key 4-cell ring; on block completion mean -> RMSNorm -> partial
  NeoX RoPE at block start -> pooled; indexer q rows (RMSNorm+RoPE); K
  norm+RoPE into K history cell pos; raw V into V history cell pos; q_n +
  sigmoid gate from qg; host-precomputed theta^(-2j/64) freq buffer; GPU
  cos/sin. `qsa_select` (3 bindings, 20 B push): dense sel=0..n_cells-1 when
  n_cells <= top_k+kpool-1 = 2051; sparse indexer scores in shared memory
  (8192 floats) + parallel rank (score desc, index asc), top 512 pools in
  rank order, tail cells + sentinel n_cells. `qsa_attend` (5 bindings, 16 B
  push, grid 16): one WG per query head; GQA kh=h/8, hd 256, scale 0.0625,
  sigmoid gate -> qsa_attn.
- qwen4_gpu.rs: QsaGpuCfg, qsa_slots, qsa_norms (768 f32/layer: q_norm,
  k_norm, idx_q_norm, idx_k_norm), qsa_rope_inv, qsa_tmp (qrows/qn/gate),
  qsa_sel, qsa_attn, prepare_qsa(ctx) (ctx-sized khist/vhist/pool + sets),
  wo_qsa_set, record_qsa_attn, qsa_layer_gpu (combine -> attn mHC -> 5
  projections -> prep/select/attend -> wo -> combine_wo -> ffn mHC -> router
  -> MoE; one deferred ring submit); write_residual_deferred;
  ple_pipe_deferred (single PLE layer). qwen4_cpu: open_with_ctx (Session
  passes --ctx), gpu_qsa branch; residual + PLE deferred; only finish_head
  waits. Cache auto-reserve when qsa_ctx_hint given: ctx 16384 -> 76 slots,
  4096 -> 88, 2048 -> 90, 32768 -> 59.
- Correctness: `qsa_gpu_bench` (ignored): dense 8 tokens maxdiff 6e-8 vs CPU
  qsa_attention_pre; sparse 2100-cell history 2.8e-7; sel sets equal (one
  near-tie pool pair swapped rank by indexer FMA; first 12 equal). End-to-end:
  greedy ids exact 8-gen `[11751,13,561,6511,314,9338,369,11751]`, 24-gen
  identical, 48-gen identical to host (`gpu==host`), 30-token prompt 16-gen
  identical. Logits 17.591297/16.203794/16.121712 vs r106 17.591293/
  16.203793/16.121712 (+4e-6/+1e-6/0); 30-token prompt 23.300217/18.476009/
  15.661877 vs 23.300215/18.476009/15.661871. INF_QWEN4_HOST_MOE=1 ->
  17.591295/16.203796/16.121712 bit-exact. Trace old path 280 moe lines/7
  tokens; --ctx 512 48-gen ids equal; INF_QWEN4_CACHE_SLOTS=90 -> QSA alloc
  fails -> host fallback, ids exact; @ctx 32768 -> 59 slots, QSA fits
  (1320 MiB).
- Perf (48-gen, same window): GPU QSA cache76 32.3/32.4 ms vs host QSA
  cache90 (r106 default) 34.0/34.2 ms; host QSA cache76 33.6 ms; prompt
  284.0/284.1 vs 287.8/288.1 ms. QSA state 40 KB/token f32 -> 660 MiB at
  ctx 16384.
- Tests: cargo test --release --workspace green: engine 45 passed + 13
  ignored (new ignored `qsa_gpu_bench`) + qwen4_select_copy_bench, gguf 7,
  model 1, serve 6, tokenizer 2.
'''),
]:
    with open(path, 'a', encoding='utf-8', newline='') as f:
        f.write(txt)

p = r'S:\work\inf\crates\inferdna2-engine\src\capabilities.rs'
s = open(p, encoding='utf-8').read()
old = 'exact host fallback); see docs/MUSE_LAYER_OFFLOAD.md" },'
new = 'exact host fallback); round 107 QSA attention on GPU (prep/select/attend) + deferred residual/PLE -> one host wait per token (48-gen 32.3-32.4 ms; ids exact, logits ~4e-6; 660 MiB QSA state at ctx 16384, cache 90->76 slots; INF_QWEN4_HOST_QSA fallback); see docs/MUSE_LAYER_OFFLOAD.md" },'
assert old in s
s = s.replace(old, new, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)
print('r107 docs updated')
