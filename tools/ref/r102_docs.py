# Round 102 docs: batched expert GEMV for Qwen4 MoE (bit-identical; small gain) + DMA/slot-sweep findings

def rw(p, fn):
    s = open(p, encoding='utf-8').read()
    out = fn(s)
    assert out != s, f'no change in {p}'
    open(p, 'w', encoding='utf-8', newline='').write(out)

def rep(s, old, new, path=''):
    assert old in s, f'{path}: anchor not found: {old[:80]!r}'
    return s.replace(old, new, 1)

def muse(s):
    s = rep(s, '# Muse-Glimmer-1.5-30B layer offload (rounds 95-101)',
            '# Muse-Glimmer-1.5-30B layer offload (rounds 95-102)', 'MUSE')
    s = rep(s, 'Q4_K 256-thread WG (round 101)**.', 'Q4_K 256-thread WG (round 101), Qwen4 MoE batched expert GEMV (round 102)**.', 'MUSE')
    s = rep(s, 'Q5_K 2/4-row negative results. Details in the round-96..101 sections below.',
            'Q5_K 2/4-row negative results. Round 102 batches Qwen4 MoE routed experts\n(grid z = expert, bit-identical) and records the expert-DMA findings. Details in\nthe round-96..102 sections below.', 'MUSE')
    add = '''## Round 102: batched expert GEMV for Qwen4 MoE (grid z = expert) + DMA findings

**What.** Qwen4 MoE routed 8 experts through 19 small GEMV launches per
layer (8 fused gate+up, 8 down, 3 shared); a round-101 trace suggested launch
overhead. Round 102 adds two batch kernels sharing the IQ/extra-IQ math:
- `gemv_iq_batch.comp` (from `gemv_iq`): grid z = expert; `w0..w7` push array
  of byte offsets into bound W; `x_base/x_stride` in vec4 units; `o_base/
  o_stride` in float units; 17 u32 push (68 B), 3 bindings.
- `gemv_iq_extra_batch.comp` (from `gemv_iq_extra`): same idea for
  IQ2_XXS/IQ2_XS/IQ1_M; 16 u32 push (64 B), 4 bindings (incl. extra table).
  Both keep the exact 1-expert row math/lane mapping -> bit-identical.
- `dispatch_gemv_iq_batch` / `dispatch_gemv_extra_batch` in `lib.rs`;
  `FwdKernels` fields; `iq_ty_code` pub(crate).
- Qwen4 `Qwen4Gpu`: 4 prebuilt batch sets (gate/down x iq/extra: W=cache,
  X=`mhc_mix_dev` (gate) / `x_buf` (down), O=`o_buf` at 0). `moe()` runs the 8
  routed gate/up in one dispatch (out=2*ff, in=hidden, shared x, O stride
  `O_SLOT`) and the 8 routed down in one dispatch (out=hidden, in=ff, X stride
  `X_SLOT/4`, O stride `O_SLOT`), with per-expert fallback for >8 or non-IQ
  types and for shared Q8_0 experts. `INF_QWEN4_NO_MOE_BATCH=1` restores the
  old per-expert path; `INF_QWEN4_GPU_TRACE` now reports `gate_disp/down_disp/
  miss`; `calls` counter is dynamic.

**Results.** Qwen4 ids `[11751,13,561,6511,314,9338,369,11751]` and logits
17.591295 / 16.203796 / 16.121712 exact; 24-gen ids identical with and
without batching (`[...11751,13,271,760,6511,314,9338,369,11751,13]`).
48-gen A/B (same window): **42.2/42.0 ms/step batched vs 42.4/42.6 ms
unbatched** (~0.4 ms/token, ~1%); 24-gen 43.1 vs 43.4 ms. So batching 19 -> 7
GEMV launches/layer is a real but small win: launches are only ~1-2 us each.

**Why small / where MoE time really goes.** Cache-slot sweep (16-gen, slots
forced with `INF_QWEN4_CACHE_SLOTS`): slots 90 = **44.9 ms/step**, 24 = 52.4,
8 = 71.0, 1 = 93.6. The ~49 ms delta for ~7 extra misses/layer x 1.13 MB x 40
layers = ~316 MB is **~6.5 GB/s**, i.e. host-arena -> VRAM PCIe DMA. Trace
misses: prompt tokens 8.0/5.05/6.78/3.83/3.53, steady ~1.1-3.2 per layer
(avg 1.25/layer) -> ~7.6 ms/token DMA at 90 slots. Remaining MoE ~14 ms/token
is small-kernel GPU work (8-experts batch, Q8_0 shared, silu, reduce) plus
per-layer barriers/submit latency. Expert-shape microbench (`muse_gemv_bench`,
N=200; each point includes the ~54 us submit_wait): gate/up 1024x2048
IQ2_S/IQ3_S/IQ3_XXS 0.070/0.071/0.067 ms; down 2048x512 0.058-0.059 ms;
Q8_0 512x2048 0.065 ms / 17.0 GB/s; Q8_0 2048x512 0.058 ms / 19.1 GB/s.

**Next MoE levers (M6 2.106).** (1) split the expert cache into two <4 GiB
buffers to lift the 90-slot u32 cap to ~120-125 slots on 8 GiB (usage now
~5.7 GiB of 7.21 budget; steady 1.25 misses/layer -> ~2-3 ms); (2) fused
gate+up+SwiGLU (write X slot directly, drop O roundtrip + silu + half the
rows); (3) overlap down-expert DMA on the transfer queue with gate/up compute
(`submit_async`/`wait_fence`); (4) GDN fusions (fold decay write, delta+gnorm);
(5) opt-in DLD top-6 (lossy, ~25% of MoE DMA+compute).

'''
    s = rep(s, '## What is not done / next steps', add + '## What is not done / next steps', 'MUSE')
    s = rep(s, '6. **Qwen4 / other engines**: round 101: GDN state transposed (coalesced; GDN 25 -> ~13 ms, decode 57.1 -> 45.6 ms, prompt 225 -> 169 ms, ids/logits exact), adaptive expert cache (90 slots/8 GB, neutral vs 64), MoE ~20 ms = ~570 small GEMV launches/token -> batched expert GEMV next (M6 2.105); research reports',
            '6. **Qwen4 / other engines**: round 101: GDN state transposed (coalesced; GDN 25 -> ~13 ms, decode 57.1 -> 45.6 ms, prompt 225 -> 169 ms, ids/logits exact), adaptive cache 90 slots/8 GB; round 102: routed gate/up + down batched (grid z = expert; bit-identical; 19 -> 7 launches/layer; 42.6 -> 42.2 ms 48-gen; ids/logits exact). Slot sweep 1/8/24/90 = 93.6/71.0/52.4/44.9 ms shows expert DMA ~6.5 GB/s PCIe = ~7.6 ms/token at 90 slots; launches only ~0.4 ms -> next: split cache >4 GiB u32 cap (~125 slots), fused gate+up+SwiGLU, transfer-queue down-copy overlap, GDN fusions, DLD/MTP (M6 2.105-2.106); research reports', 'MUSE')
    return s

rw('docs/MUSE_LAYER_OFFLOAD.md', muse)

def m6(s):
    old = 'Status: **round 101 done: Q4_K 256-thread WG + Qwen4 GDN coalesced state + adaptive expert cache.**'
    assert old in s
    new = '''Status: **round 102 done: batched expert GEMV for Qwen4 MoE (grid z = expert, per-expert W/X/O offsets) + expert-DMA findings.** `gemv_iq_batch.comp` / `gemv_iq_extra_batch.comp` adapt the IQ2_S/IQ3_XXS/IQ3_S/IQ4_XS/IQ4_NL and IQ2_XXS/IQ2_XS/IQ1_M kernels (same row math/lane mapping -> bit-identical); `dispatch_gemv_iq_batch`/`dispatch_gemv_extra_batch`; Qwen4 `Qwen4Gpu` prebuilds 4 batch sets (gate/down x iq/extra) and `moe()` runs 8 routed gate/up in one launch and 8 routed down in one launch (19 -> 7 GEMV launches/layer); `INF_QWEN4_NO_MOE_BATCH=1` restores per-expert; trace adds `gate_disp/down_disp/miss`. Qwen4 ids `[11751,13,561,6511,314,9338,369,11751]` and logits 17.591295/16.203796/16.121712 **exact**; 24-gen ids identical batched vs unbatched; 48-gen A/B **42.2/42.0 ms vs 42.4/42.6 ms** (~0.4 ms/token, ~1%); 24-gen 43.1 vs 43.4 ms. Why small: slot sweep (`INF_QWEN4_CACHE_SLOTS`, 16 gen) 90=44.9, 24=52.4, 8=71.0, 1=93.6 ms -> expert DMA at **~6.5 GB/s PCIe**, steady ~1.25 misses/layer = ~7.6 ms/token at 90 slots; the rest is small-kernel GPU work + per-layer sync; launches are only ~1-2 us. Expert-shape bench added: gate/up 1024x2048 IQ2_S/IQ3_S/IQ3_XXS 0.070/0.071/0.067 ms; down 2048x512 0.058-0.059 ms; Q8_0 512x2048 0.065 ms (17.0 GB/s), Q8_0 2048x512 0.058 ms (19.1 GB/s) - each includes ~54 us submit_wait. Next: split cache buffers >4 GiB u32 cap (~125 slots), fused gate+up+SwiGLU, transfer-queue down-copy overlap, GDN fusions, opt-in DLD top-6. Tests green: engine 45 + 10 ignored, gguf 7, model 1, serve 6, tokenizer 2. **round 101 done: Q4_K 256-thread WG + Qwen4 GDN coalesced state + adaptive expert cache.**'''
    s = s.replace(old, new, 1)
    oldb = '- Round 101: Q4_K 256-thread WG + Q5_K 2/4-row negative + Qwen4 GDN coalesced state / adaptive expert cache.'
    assert oldb in s
    bullet = '''- Round 102: batched expert GEMV for Qwen4 MoE (grid z = expert) + expert-DMA findings.
  - `shaders/gemv_iq_batch.comp` (from gemv_iq; 256-thread WG, 8 waves, pair/non-pair/small paths; w0..w7 push, x_base/x_stride vec4, o_base/o_stride float; 17 u32 = 68 B, 3 bindings) and `gemv_iq_extra_batch.comp` (from gemv_iq_extra; 16 u32 = 64 B, 4 bindings incl extra table). Generated by transforming the 1-expert kernels so per-row math/lane mapping is unchanged.
  - `lib.rs`: `dispatch_gemv_iq_batch` / `dispatch_gemv_extra_batch` (grid x/y per-expert same as single kernels, z = n_exp); `iq_ty_code` pub(crate). `FwdKernels.gemv_iq_batch` / `gemv_iq_extra_batch`.
  - `qwen4_gpu.rs`: 4 batch sets built at open: gate iq/extra (W=cache, X=mhc_mix_dev, O=o_buf, +extra_tab), down iq/extra (W=cache, X=x_buf, O=o_buf, +extra_tab). `moe()`: 8 routed gate/up -> one batch (in=hidden, out=2*ff, x shared, o_stride=O_SLOT), 8 routed down -> one batch (in=ff, out=hidden, x_stride=X_SLOT/4, o_stride=O_SLOT); per-expert fallback (ids>8 or non-IQ); shared experts unchanged; `INF_QWEN4_NO_MOE_BATCH=1` restores; trace adds gate_disp/down_disp/miss; calls counter dynamic (g_disp+d_disp+5).
  - Qwen4 ids [11751,13,561,6511,314,9338,369,11751], logits 17.591295/16.203796/16.121712 exact; 24-gen ids identical batch vs nobatch ([...11751,13,271,760,6511,314,9338,369,11751,13]).
  - A/B 48-gen: batch 42.2/42.0 ms vs nobatch 42.4/42.6 ms (~0.4 ms/token, ~1%); 24-gen 43.1 vs 43.4 ms. 8-gen known 45.5 ms (batch).
  - Trace misses (8-gen): prompt tokens 8.0/5.05/6.78/3.83/3.53 per layer avg; steady 2.05/3.18/1.70/1.25/1.10/1.35/1.08 across-all-layers? (per-layer averages from totals/40: 1.25 steady) -> ~7.6 ms/token DMA at 90 slots.
  - Slot sweep 16-gen (INF_QWEN4_CACHE_SLOTS): 90=44.9, 24=52.4, 8=71.0, 1=93.6 ms -> ~6.5 GB/s PCIe DMA; at 90 slots steady misses ~1.25/layer (~50 MB/token).
  - Bench cases added (N=200, incl. ~54 us submit_wait): IQ2_S/IQ3_S/IQ3_XXS gate/up 1024x2048 0.070/0.071/0.067 ms; down 2048x512 0.058-0.059 ms; Q8_0 512x2048 0.065 ms/17.0 GB/s; Q8_0 2048x512 0.058 ms/19.1 GB/s.
  - Tests: cargo test --release --workspace green: engine 45 passed + 10 ignored, gguf 7, model 1, serve 6, tokenizer 2.
  - Next MoE levers: split cache into two <4GiB buffers (lift 90-slot u32 cap to ~125 on 8 GiB; ~5.7 GiB used of 7.21), fused gate+up+SwiGLU, transfer-queue down-copy overlap (submit_async/wait_fence), GDN fusions, opt-in DLD top-6; docs state.
- Round 101: Q4_K 256-thread WG + Q5_K 2/4-row negative + Qwen4 GDN coalesced state / adaptive expert cache.'''
    s = s.replace(oldb, bullet, 1)
    oldsec = '\n## 3. Results (same measurement window; GW2 sharing the GPU)'
    sec = '''
### 2.106 Round 102: batched expert GEMV for Qwen4 MoE (grid z = expert) + expert-DMA findings

**What.** Routed experts ran 19 small GEMV launches/layer (8 fused gate+up,
8 down, 3 shared). Added `gemv_iq_batch.comp` and `gemv_iq_extra_batch.comp`
(transformed from `gemv_iq`/`gemv_iq_extra`; grid z = expert; `w0..w7` push
offsets into bound W; X offsets in vec4 units, O in float units; bit-identical
row math). `dispatch_gemv_iq_batch`/`dispatch_gemv_extra_batch` in `lib.rs`;
Qwen4 prebuilds 4 batch sets; `moe()` runs 8 routed gate/up in one launch and
8 routed down in one launch (per-expert fallback for >8/non-IQ; shared Q8_0
unchanged); `INF_QWEN4_NO_MOE_BATCH=1` restores per-expert; trace reports
`gate_disp/down_disp/miss`.

**Results.** Qwen4 ids `[11751,13,561,6511,314,9338,369,11751]` and logits
17.591295/16.203796/16.121712 exact; 24-gen ids identical batched/unbatched.
48-gen A/B: **42.2/42.0 ms batched vs 42.4/42.6 ms unbatched** (~0.4 ms/token,
~1%); 24-gen 43.1 vs 43.4 ms. So 19 -> 7 GEMV launches/layer is real but
small (launches ~1-2 us each).

**Why small (expert DMA).** Cache-slot sweep, 16-gen (`INF_QWEN4_CACHE_SLOTS`):
90 = **44.9 ms**, 24 = 52.4, 8 = 71.0, 1 = 93.6. Delta for ~7 extra
misses/layer x 1.13 MB x 40 layers = ~316 MB -> **~6.5 GB/s** PCIe DMA.
Trace steady misses ~1.25/layer -> ~50 MB/token -> ~7.6 ms/token DMA at 90
slots; the other ~14 ms MoE is small-kernel GPU work + per-layer barriers/
submit. Expert-shape microbench (N=200, each includes ~54 us submit_wait):
gate/up 1024x2048 IQ2_S/IQ3_S/IQ3_XXS 0.070/0.071/0.067 ms; down 2048x512
0.058-0.059 ms; Q8_0 512x2048 0.065 ms (17.0 GB/s), Q8_0 2048x512 0.058 ms
(19.1 GB/s).

**Next levers.** (1) split cache into two <4 GiB buffers to break the u32
offset cap: 90 -> ~120-125 slots on 8 GiB (usage ~5.7 of 7.21 GiB) ->
~2-3 ms; (2) fused gate+up+SwiGLU (write X directly; drop O roundtrip/silu/
half rows); (3) overlap down-expert DMA on transfer queue with gate/up compute
(`submit_async`/`wait_fence`); (4) GDN fusions (fold decay write, delta+gnorm);
(5) opt-in DLD top-6 (lossy, ~25% MoE). Tests green: engine 45 + 10 ignored,
gguf 7, model 1, serve 6, tokenizer 2.

## 3. Results (same measurement window; GW2 sharing the GPU)'''
    s = rep(s, oldsec, sec, 'M6')
    return s

rw('docs/M6_RESULTS.md', m6)

def readme(s):
    s = rep(s, 'rounds 1–68 done + rounds 70-101 Muse-Glimmer', 'rounds 1–68 done + rounds 70-102 Muse-Glimmer', 'README')
    s = rep(s, '(rounds 70-101, CPU backend', '(rounds 70-102, CPU backend', 'README')
    s = rep(s, '- **Layer offload (rounds 95-101)**:', '- **Layer offload (rounds 95-102)**:', 'README')
    s = rep(s, '  expert GEMV is the next lever. M6 §2.105.\n\n- `inferdna2-model`',
            '''  expert GEMV is the next lever. M6 §2.105. Round 102: batched expert GEMV
  (`gemv_iq_batch`/`gemv_iq_extra_batch`; grid z = expert with per-expert
  W/X/O offsets, bit-identical): 8 routed gate/up -> 1 launch, 8 routed down
  -> 1 launch (19 -> 7 GEMV launches/layer; `INF_QWEN4_NO_MOE_BATCH=1`
  restores). Qwen4 ids `[11751,13,561,6511,314,9338,369,11751]` and logits
  17.591295/16.203796/16.121712 exact; 24-gen ids identical batch vs no-batch;
  48-gen **42.2/42.0 vs 42.4/42.6 ms** (~0.4 ms/token, ~1%). Small because
  expert DMA dominates: slot sweep 1/8/24/90 = 93.6/71.0/52.4/44.9 ms (16 gen)
  -> ~6.5 GB/s PCIe; steady ~1.25 misses/layer = ~7.6 ms/token at 90 slots;
  next: split cache >4 GiB u32 cap (~125 slots), fused gate+up+SwiGLU,
  transfer-queue down-copy overlap, GDN fusions, DLD. Bench adds expert
  shapes: gate/up 1024x2048 ~0.067-0.071 ms; down 2048x512 ~0.058 ms; Q8_0
  512x2048 0.065 ms. M6 §2.106.

- `inferdna2-model`''', 'README')
    s = rep(s, 'M6 sections 2.74-2.105', 'M6 sections 2.74-2.106', 'README')
    old = 'Round 101 (Q4_K 256-WG + Qwen4 GDN transpose + adaptive expert cache): Q4_K r4'
    assert old in s
    s = s.replace(old, '''Round 102 (batched expert GEMV for Qwen4 MoE + DMA findings): `gemv_iq_batch`
(grid z = expert; w0..w7 byte offsets, x_base/x_stride vec4, o_base/o_stride
float; 68 B push) and `gemv_iq_extra_batch` (64 B push, +extra table), both
transformed from the 1-expert kernels (bit-identical per row); Qwen4 prebuilds
4 batch sets and `moe()` runs 8 routed gate/up in one launch and 8 routed down
in one launch (19 -> 7 GEMV launches/layer; `INF_QWEN4_NO_MOE_BATCH=1`
fallback; trace gate_disp/down_disp/miss). ids/logits exact; 24-gen ids
identical batch/no-batch; 48-gen 42.2/42.0 vs 42.4/42.6 ms (~0.4 ms gain, ~1%).
Slot sweep 16-gen slots 90/24/8/1 = 44.9/52.4/71.0/93.6 ms -> expert DMA
~6.5 GB/s PCIe, steady ~1.25 misses/layer = ~7.6 ms/token at 90 slots; MoE
non-DMA ~14 ms is small-kernel GPU + per-layer sync (launches only ~1-2 us).
Bench adds expert shapes (gate/up 1024x2048 0.067-0.071 ms; down 2048x512
0.058 ms; Q8_0 512x2048 0.065 ms). Next: split cache buffers >4 GiB u32 cap,
fused gate+up+SwiGLU, transfer-queue down-copy overlap, GDN fusions, DLD.
Tests green: engine 45 + 10 ignored, gguf 7, model 1, serve 6, tokenizer 2.
M6 §2.106, `round102_handoff.md`.

Round 101 (Q4_K 256-WG + Qwen4 GDN transpose + adaptive expert cache): Q4_K r4''', 1)
    old = '- **Q4_K 256-WG + Qwen4 GDN transpose / cache (round 101)**: Q4_K r4'
    assert old in s
    s = s.replace(old, '''- **Qwen4 MoE batched expert GEMV + DMA findings (round 102)**: grid z =
  expert batch kernels for IQ/extra-IQ routed experts (bit-identical; 19 -> 7
  GEMV launches/layer) -> 48-gen 42.6 -> 42.2 ms (~1%); ids/logits exact.
  Slot sweep proves expert DMA (~6.5 GB/s PCIe, ~7.6 ms/token at 90 slots) is
  the MoE limiter; next split cache >4 GiB u32 cap (~125 slots), fused
  gate+up+SwiGLU, down-copy overlap. `docs/MUSE_LAYER_OFFLOAD.md` (round 102),
  M6 §2.106 / `tools/ref/round102_handoff.md`.

- **Q4_K 256-WG + Qwen4 GDN transpose / cache (round 101)**: Q4_K r4''', 1)
    s = rep(s, '`docs/MUSE_LAYER_OFFLOAD.md`, M6 §2.105 / `tools/ref/round101_handoff.md`.',
            '`docs/MUSE_LAYER_OFFLOAD.md`, M6 §2.106 / `tools/ref/round102_handoff.md`.', 'README')
    return s

rw('README.md', readme)

def stretch(s):
    s = rep(s, '# Stretch objective status (rounds 1-101)', '# Stretch objective status (rounds 1-102)', 'STRETCH')
    s = rep(s, 'M6_RESULTS 2.29-2.105', 'M6_RESULTS 2.29-2.106', 'STRETCH')
    s = rep(s, 'Docs: README rounds 1-68 + 70-101', 'Docs: README rounds 1-68 + 70-102', 'STRETCH')
    s = rep(s, '## 7. Muse-Glimmer-1.5-30B text decoder + vision + DFlash2 + tiled prompt GEMM + prompt-lookup speculation + Vulkan layer offload + GPU attention/KV + batched/ring/delta KV sync + SoA IQ3_XXS + Q4_K 256-WG (rounds 70-101; CPU backend + Vulkan layer offload + GPU attention/KV)',
            '## 7. Muse-Glimmer-1.5-30B text decoder + vision + DFlash2 + tiled prompt GEMM + prompt-lookup speculation + Vulkan layer offload + GPU attention/KV + batched/ring/delta KV sync + SoA IQ3_XXS + Q4_K 256-WG + Qwen4 MoE batch GEMV (rounds 70-102; CPU backend + Vulkan layer offload + GPU attention/KV)', 'STRETCH')
    s = rep(s, '| Layer offload (rounds 95-101) |', '| Layer offload (rounds 95-102) |', 'STRETCH')
    s = rep(s, 'batched expert GEMV next. Qwen4 DLD/MTP. |',
            '''batched expert GEMV next. Round 102: batched expert GEMV for Qwen4 MoE (`gemv_iq_batch`/`gemv_iq_extra_batch`, grid z = expert, bit-identical; 19 -> 7 GEMV launches/layer; 48-gen 42.6 -> 42.2 ms, ids/logits exact); slot sweep 90/24/8/1 = 44.9/52.4/71.0/93.6 ms (16 gen) -> expert DMA ~6.5 GB/s PCIe = ~7.6 ms/token at 90 slots; next split cache >4 GiB u32 cap (~125 slots), fused gate+up+SwiGLU, transfer-queue down-copy overlap, GDN fusions, DLD/MTP. Qwen4 DLD/MTP. |''', 'STRETCH')
    s = rep(s, '`round100_handoff.md`, `round101_handoff.md`, `round*_handoff.md`',
            '`round100_handoff.md`, `round101_handoff.md`, `round102_handoff.md`, `round*_handoff.md`', 'STRETCH')
    return s

rw('docs/STRETCH_STATUS.md', stretch)

def arch(s):
    s = s.rstrip() + '''

- **ADR-39 — Batched expert GEMV for Qwen4 MoE (grid z = expert) and the
  expert-DMA bottleneck (round 102).**
  - `gemv_iq_batch.comp` / `gemv_iq_extra_batch.comp` are direct transforms of
    `gemv_iq` / `gemv_iq_extra`: grid z = expert; `w0..w7` push byte offsets
    into the bound W buffer; `x_base/x_stride` in vec4 units; `o_base/
    o_stride` in float units; per-row math/lane mapping unchanged ->
    bit-identical. Push 68 B / 64 B; 3 / 4 bindings.
  - `dispatch_gemv_iq_batch` / `dispatch_gemv_extra_batch` (per-expert x/y
    rules, z = n_exp); Qwen4 prebuilds 4 batch sets and runs 8 routed gate/up
    in one launch + 8 routed down in one launch (19 -> 7 GEMV launches/layer;
    shared Q8_0 experts unchanged; fallback for >8/non-IQ;
    `INF_QWEN4_NO_MOE_BATCH=1` restores).
  - Qwen4 ids/logits exact; 24-gen ids identical batch vs no-batch; 48-gen
    A/B 42.2/42.0 vs 42.4/42.6 ms (~0.4 ms/token, ~1%) -> launches are only
    ~1-2 us.
  - Slot sweep (16 gen, `INF_QWEN4_CACHE_SLOTS`): 90/24/8/1 =
    44.9/52.4/71.0/93.6 ms -> expert DMA ~6.5 GB/s PCIe; steady ~1.25
    misses/layer = ~50 MB/token = ~7.6 ms/token at 90 slots. MoE non-DMA
    ~14 ms = small-kernel GPU work + per-layer barriers/submit.
  - Next: split cache into two <4 GiB buffers (u32 offset cap: 90 -> ~125
    slots on 8 GiB; usage ~5.7 of 7.21 GiB), fused gate+up+SwiGLU, transfer-
    queue down-copy overlap (`submit_async`/`wait_fence`), GDN fusions, opt-in
    DLD top-6. Tests: engine 45 + 10 ignored, gguf 7, model 1, serve 6,
    tokenizer 2.
'''
    return s

rw('docs/ARCHITECTURE.md', arch)

def ef(s):
    s = rep(s, '## 4b. Example: muse-glimmer (rounds 70-101, CPU backend + Vulkan layer offload + GPU attention/KV + ring/delta KV sync + SoA IQ3_XXS + Q4_K 256-WG)',
            '## 4b. Example: muse-glimmer (rounds 70-102, CPU backend + Vulkan layer offload + GPU attention/KV + ring/delta KV sync + SoA IQ3_XXS + Q4_K 256-WG + Qwen4 MoE batch GEMV)', 'ENGINE_FLOW')
    old = '  `docs/MUSE_LAYER_OFFLOAD.md`; M6 2.105 / `round101_handoff.md`.'
    assert old in s
    s = s.replace(old, old + '''
- Round 102 Qwen4 MoE batched expert GEMV: `gemv_iq_batch` /
  `gemv_iq_extra_batch` (grid z = expert, w0..w7 byte offsets, X in vec4
  units, O in float units; bit-identical); Qwen4 runs 8 routed gate/up and 8
  routed down in one launch each (19 -> 7 GEMV launches/layer; fallback
  `INF_QWEN4_NO_MOE_BATCH=1`). Ids/logits exact; 48-gen 42.2/42.0 vs 42.4/
  42.6 ms (~0.4 ms/token). Slot sweep 90/24/8/1 = 44.9/52.4/71.0/93.6 ms
  (16 gen) -> expert DMA ~6.5 GB/s PCIe = ~7.6 ms/token at 90 slots; next:
  split cache >4 GiB u32 cap, fused gate+up+SwiGLU, down-copy overlap.
  Details `docs/MUSE_LAYER_OFFLOAD.md`; M6 2.106 / `round102_handoff.md`.''', 1)
    return s

rw('docs/ENGINE_FLOW.md', ef)

def oracle(s):
    s = s.rstrip() + '''

## Round 102: Qwen4 MoE batched expert GEMV; ids/logits still exact
- `gemv_iq_batch` / `gemv_iq_extra_batch` (grid z = expert, per-expert W/X/O
  offsets; bit-identical) batch 8 routed gate/up and 8 routed down into one
  launch each (19 -> 7 GEMV launches/layer; `INF_QWEN4_NO_MOE_BATCH=1`
  restores).
- Qwen4-35B-A3B: ids `[11751,13,561,6511,314,9338,369,11751]`, logits
  17.591295 / 16.203796 / 16.121712 **exact**; 24-gen ids identical batch vs
  no-batch (`[...11751,13,271,760,6511,314,9338,369,11751,13]`); 48-gen A/B
  42.2/42.0 vs 42.4/42.6 ms (~0.4 ms/token).
- Slot sweep (`INF_QWEN4_CACHE_SLOTS`, 16 gen): 90=44.9, 24=52.4, 8=71.0,
  1=93.6 ms -> expert DMA ~6.5 GB/s PCIe (~7.6 ms/token at 90 slots); next:
  split cache >4 GiB u32 cap, fused gate+up+SwiGLU, transfer-queue overlap.
'''
    return s

rw('docs/QWEN4_ORACLE.md', oracle)

for path, txt in [
    ('docs/REQUIREMENTS.md', '''

**Round 102 (Qwen4 MoE batched expert GEMV + DMA findings; M6 2.106).** `gemv_iq_batch.comp` / `gemv_iq_extra_batch.comp` (grid z = expert; w0..w7 byte offsets, x_base/x_stride vec4 units, o_base/o_stride float units; 68/64 B push; same row math -> bit-identical) + `dispatch_gemv_iq_batch` / `dispatch_gemv_extra_batch`; Qwen4 prebuilds 4 batch sets and runs 8 routed gate/up in one launch and 8 routed down in one launch (19 -> 7 GEMV launches/layer; shared Q8_0 unchanged; fallback `INF_QWEN4_NO_MOE_BATCH=1`; trace adds gate_disp/down_disp/miss). Qwen4 ids `[11751,13,561,6511,314,9338,369,11751]` and logits 17.591295/16.203796/16.121712 exact; 24-gen ids identical batch/no-batch; 48-gen A/B 42.2/42.0 vs 42.4/42.6 ms (~0.4 ms/token, ~1%); 24-gen 43.1 vs 43.4. Why: slot sweep 16-gen 90/24/8/1 = 44.9/52.4/71.0/93.6 ms -> expert DMA ~6.5 GB/s PCIe; steady ~1.25 misses/layer = ~7.6 ms/token at 90 slots; MoE non-DMA ~14 ms = small-kernel GPU + per-layer sync (launches ~1-2 us). Bench adds gate/up 1024x2048 0.067-0.071 ms, down 2048x512 0.058 ms, Q8_0 512x2048 0.065 ms. Next: split cache >4 GiB u32 cap (~125 slots), fused gate+up+SwiGLU, transfer-queue down-copy overlap, GDN fusions, opt-in DLD. Tests: engine 45 + 10 ignored, gguf 7, model 1, serve 6, tokenizer 2. `tools/ref/round102_handoff.md`.
'''),
    ('docs/IMPLEMENTATION_PLAN.md', '''

**Round 102 (Qwen4 MoE batched expert GEMV; M6 2.106).** New `shaders/gemv_iq_batch.comp`, `shaders/gemv_iq_extra_batch.comp`; `FwdKernels.gemv_iq_batch`/`gemv_iq_extra_batch`; `lib.rs` `dispatch_gemv_iq_batch`/`dispatch_gemv_extra_batch`, `iq_ty_code` pub(crate); `qwen4_gpu.rs` 4 batch sets + `moe()` batched gate/up + down with `INF_QWEN4_NO_MOE_BATCH` fallback + trace miss/dips; `muse_gpu.rs` bench cases. Qwen4 exact; 48-gen 42.6 -> 42.2 ms; slot sweep shows expert DMA ~6.5 GB/s PCIe.
'''),
    ('docs/m6_validation.txt', '''

Round 102 (Qwen4 MoE batched expert GEMV + DMA findings; M6 2.106)
- New `gemv_iq_batch.comp` (transformed from gemv_iq: 256-thread WG, 8 waves,
  pair/non-pair/small paths; grid z=expert; push w0..w7 + in_dim/out_dim/ty/
  tab/x_base/x_stride/o_base/o_stride/n_exp = 17 u32 = 68 B; 3 bindings) and
  `gemv_iq_extra_batch.comp` (from gemv_iq_extra; 16 u32 = 64 B; 4 bindings
  incl. extra table). Per-row math/lane mapping unchanged -> bit-identical.
- `lib.rs` dispatch_gemv_iq_batch / dispatch_gemv_extra_batch (same per-expert
  x/y grid rules as single kernels; z = n_exp); `iq_ty_code` pub(crate).
- `qwen4_gpu.rs`: 4 batch sets at open: gate-iq/extra (W=cache, X=mhc_mix_dev,
  O=o_buf at 0, +extra_tab), down-iq/extra (W=cache, X=x_buf, O=o_buf,
  +extra_tab). moe(): 8 routed gate/up -> 1 batch (in=hidden, out=2*ff,
  x shared, o_stride=O_SLOT); 8 routed down -> 1 batch (in=ff, out=hidden,
  x_stride=X_SLOT/4, o_stride=O_SLOT); fallback per-expert (ids>8/non-IQ);
  shared Q8_0 unchanged; `INF_QWEN4_NO_MOE_BATCH=1` restores; trace adds
  gate_disp/down_disp/miss; calls counter = g_disp+d_disp+5.
- Correctness: Qwen4 ids [11751,13,561,6511,314,9338,369,11751], logits
  17.591295/16.203796/16.121712 exact. 24-gen ids identical batch vs nobatch:
  [11751,13,561,6511,314,9338,369,11751,13,561,6511,314,9338,369,11751,13,271,
  760,6511,314,9338,369,11751,13].
- A/B 48-gen (same window): batch 42.2 / 42.0 ms/step vs nobatch 42.4 / 42.6
  ms/step (~0.4 ms/token, ~1%); 24-gen 43.1 vs 43.4 ms; 8-gen 45.5 ms.
- Trace misses 8-gen: prompt per-token total misses across 40 layers 320, 202,
  271, 153, 141 (avg 8.0, 5.05, 6.78, 3.83, 3.53/layer); generated tokens 82,
  127, 68, 50, 44, 54, 43 (2.05, 3.18, 1.70, 1.25, 1.10, 1.35, 1.08/layer);
  steady ~1.25 misses/layer.
- Slot sweep 16-gen (`INF_QWEN4_CACHE_SLOTS`): 90 = 44.9 ms, 24 = 52.4, 8 =
  71.0, 1 = 93.6 ms -> ~49 ms for ~316 MB -> ~6.5 GB/s PCIe DMA; at 90 slots
  ~50 MB/token -> ~7.6 ms/token DMA; MoE non-DMA ~14 ms.
- Bench additions (N=200; includes ~54 us submit_wait): IQ2_S/IQ3_S/IQ3_XXS
  gate/up 1024x2048 0.070/0.071/0.067 ms; down 2048x512 0.058/0.058/0.059 ms;
  Q8_0 512x2048 0.065 ms / 17.0 GB/s; Q8_0 2048x512 0.058 ms / 19.1 GB/s.
- Tests: cargo test --release --workspace green: engine 45 passed + 10 ignored,
  gguf 7, model 1, serve 6, tokenizer 2.
- Next: split expert cache into two <4 GiB buffers (~125 slots on 8 GiB),
  fused gate+up+SwiGLU, transfer-queue down-copy overlap, GDN fusions, opt-in
  DLD top-6.
'''),
]:
    with open(path, 'a', encoding='utf-8', newline='') as f:
        f.write(txt)

p = r'S:\work\inf\crates\inferdna2-engine\src\capabilities.rs'
s = open(p, encoding='utf-8').read()
old = 'adaptive 90-slot cache; see docs/MUSE_LAYER_OFFLOAD.md" },'
new = 'adaptive 90-slot cache; round 102 batched expert GEMV grid z=expert (bit-identical; 19->7 launches/layer; 48-gen 42.6->42.2 ms) + DMA findings (slot sweep 90/24/8/1 = 44.9/52.4/71.0/93.6 ms; expert DMA ~6.5 GB/s PCIe ~7.6 ms/token at 90 slots); see docs/MUSE_LAYER_OFFLOAD.md" },'
assert old in s
s = s.replace(old, new, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)
print('r102 docs updated')
