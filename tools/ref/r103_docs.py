# Round 103 docs: Qwen4 GPU submit polling (~3.5 ms/token, 8%) + opt-in DLD (lossy)

def rw(p, fn):
    s = open(p, encoding='utf-8').read()
    out = fn(s)
    assert out != s, f'no change in {p}'
    open(p, 'w', encoding='utf-8', newline='').write(out)

def rep(s, old, new, path=''):
    assert old in s, f'{path}: anchor not found: {old[:90]!r}'
    return s.replace(old, new, 1)

def muse(s):
    s = rep(s, '# Muse-Glimmer-1.5-30B layer offload (rounds 95-102)',
            '# Muse-Glimmer-1.5-30B layer offload (rounds 95-103)', 'MUSE')
    s = rep(s, 'Q4_K 256-thread WG (round 101), Qwen4 MoE batched expert GEMV (round 102)**.',
            'Q4_K 256-thread WG (round 101), Qwen4 MoE batched expert GEMV (round 102), GPU submit polling + opt-in DLD (round 103)**.', 'MUSE')
    s = rep(s, 'Q5_K 2/4-row negative results. Round 102 batches Qwen4 MoE routed experts\n(grid z = expert, bit-identical) and records the expert-DMA findings. Details in\nthe round-96..102 sections below.',
            'Q5_K 2/4-row negative results. Round 102 batches Qwen4 MoE routed experts\n(grid z = expert, bit-identical) and records the expert-DMA findings. Round 103\nreplaces Qwen4 GPU fence waits with device-coherent marker polling (48-gen 42 ->\n~39 ms/step, exact) and adds opt-in lossy DLD (37 ms, diverges). Details in the\nround-96..103 sections below.', 'MUSE')
    add = '''## Round 103: GPU submit polling for Qwen4 (exact; 42 -> ~39 ms) + opt-in DLD

**What — PollSync.** `PollSync` in `lib.rs` replaces `vk.end_cmd + fence wait`
for a GPU engine's compute submits: after the queued commands it appends a
memory barrier (`SHADER_WRITE|TRANSFER_WRITE` -> `SHADER_WRITE|HOST_READ`,
stages compute|transfer -> compute) and a 1-thread `WRITE_VALUE` marker kernel
writing a monotonic seq into 16 B of `DEVICE_COHERENT|HOST_VISIBLE|
HOST_COHERENT` (cached) memory; submits once; polls the u32 from the CPU
(`submit_poll_wait`, m0: ~26 us vs ~54 us fence round-trip) and still waits the
fence for API safety. Falls back to the plain fence path if the extension/
allocation/kernel is unavailable or `INF_GPU_POLL=0`; a single marker timeout
disables polling for that object. `MuseGpu` was wired first and **reverted**:
Muse's per-submit GPU work is long enough (and the loaded desktop noise large)
that the measured short16 poll/fence was 232.4/251.9 vs 229.3/243.4 ms/step —
no gain, so Muse stays on fences.

**Qwen4.** All 11 compute submits in `Qwen4Gpu` (GDN/QSA mix, mHC/ffn router,
crowded GEMV batch, MoE, head, ...) use `self.poll.finish`. 48-gen A/B
(interleaved, same window): **poll 38.6 / 39.0 / 38.9 / 39.6 ms/step vs fence
(`INF_GPU_POLL=0`) 42.0 / 41.6 / 42.4 / 43.2 ms/step** -> **~3.1-3.5 ms/token
(~8%)**. Prompt processing **157.5 ms** vs ~169-174 ms. Qwen4 ids
`[11751,13,561,6511,314,9338,369,11751]` and logits 17.591295/16.203796/
16.121712 **exact**. Why: Qwen4 issues ~90-110 tiny submits/token (2-3 per
layer, plus head); the fixed WDDM fence wake latency is a large share of each
short MoE/GDN submit, and polling cuts it.

**Opt-in DLD (`INF_QWEN4_DLD=k`, 1..7; default off = exact top-8).**
`topk_softmax_dld` keeps the top-k of the 8 selected experts and renormalizes
their weights (both GPU and CPU MoE paths); `moe_reduce_mix` already takes
`n_used`, and the Qwen4 GPU reduce push now sends `ids.len()` instead of 8.
Route batch sizes follow `ids.len()`; shared experts/slots unchanged. Measured
48-gen: DLD6 **37.2 / 37.2 ms** vs off 41.2 / 42.5 ms (~4-5 ms, ~11%). But it
is **lossy**: greedy output diverges at token 5 (`...6511,314,9338,369,11751`
-> `...314,9564,369,19241`) and settles into a 7-token loop; DLD7 diverges at
token 7 (still prose). Not a default; experimental speed/quality knob only.

**DMA diagnostic.** `INF_QWEN4_MOE_NODMA=1` skips expert-cache copies (stale
cache -> wrong logits, timing only): 36.7 ms vs 42.6-43.3 ms at the round-102
fence baseline -> expert DMA ~6 ms/token; the rest of MoE is tiny-kernel GPU
work + submit/barrier latency (which polling attacks).

'''
    s = rep(s, '## What is not done / next steps', add + '## What is not done / next steps', 'MUSE')
    old = '6. **Qwen4 / other engines**: round 101: GDN state transposed (coalesced; GDN 25 -> ~13 ms, decode 57.1 -> 45.6 ms, prompt 225 -> 169 ms, ids/logits exact), adaptive cache 90 slots/8 GB; round 102: routed gate/up + down batched (grid z = expert; bit-identical; 19 -> 7 launches/layer; 42.6 -> 42.2 ms 48-gen; ids/logits exact). Slot sweep 1/8/24/90 = 93.6/71.0/52.4/44.9 ms shows expert DMA ~6.5 GB/s PCIe = ~7.6 ms/token at 90 slots; launches only ~0.4 ms -> next: split cache >4 GiB u32 cap (~125 slots), fused gate+up+SwiGLU, transfer-queue down-copy overlap, GDN fusions, DLD/MTP (M6 2.105-2.106); research reports'
    new = '6. **Qwen4 / other engines**: **round 103: GPU submit polling** (`PollSync`, device-coherent marker + `WRITE_VALUE`, `INF_GPU_POLL=0` fallback) in all Qwen4 submits -> 48-gen **38.6/39.0/38.9/39.6 vs 42.0/41.6/42.4/43.2 ms** (~3.5 ms, 8%), prompt 157.5 ms, ids/logits exact; opt-in lossy DLD (`INF_QWEN4_DLD=6` 37.2 ms, diverges at token 5, default off). Muse poll was neutral (232/252 vs 229/243) and reverted. Round 102: batched expert GEMV (grid z = expert; bit-identical; 19 -> 7 launches/layer; 42.6 -> 42.2 ms); slot sweep 90/24/8/1 = 44.9/52.4/71.0/93.6 ms (16 gen) -> expert DMA ~6.5 GB/s PCIe (~7.6 ms/token at 90 slots); launch count only ~0.4 ms. Remaining exact levers: split cache >4 GiB u32 cap (~125 slots), fused gate+up+SwiGLU, transfer-queue down-copy overlap, GDN fusions; DLD/MTP (M6 2.105-2.107); research reports'
    s = rep(s, old, new, 'MUSE')
    return s

rw('docs/MUSE_LAYER_OFFLOAD.md', muse)

def m6(s):
    old = 'Status: **round 102 done:'
    new = '''Status: **round 103 done: Qwen4 GPU submit polling (`PollSync`; device-coherent marker + `WRITE_VALUE`; 48-gen 42.0/41.6/42.4/43.2 fence -> 38.6/39.0/38.9/39.6 ms poll, ~3.5 ms/token, 8%; prompt 157.5 ms; ids/logits exact; `INF_GPU_POLL=0` fallback; Muse poll neutral and reverted) + opt-in lossy DLD (`INF_QWEN4_DLD=k`; 6 -> 37.2 ms but diverges at token 5 and loops; default off) + MoE NODMA diagnostic (~6 ms/token DMA) + Muse bench burst mode (`INF_MUSE_GPU_BENCH_BURST`; true kernel times: Q8_0 201 GB/s, IQ3 132, Q4_K 151, expert gate/up 0.013 ms, down 0.008 ms, Q8_0 shared 0.009-0.010 ms).** Status: **round 102 done:'''
    s = rep(s, old, new, 'M6')
    oldb = '- Round 102: batched expert GEMV for Qwen4 MoE (grid z = expert) + expert-DMA findings.'
    bullet = '''- Round 103: Qwen4 GPU submit polling (exact, 42 -> ~39 ms) + opt-in DLD (lossy, default off).
  - `PollSync` in `lib.rs`: appends barrier (`SHADER_WRITE|TRANSFER_WRITE` -> `SHADER_WRITE|HOST_READ`; compute|transfer -> compute) + 1-thread `WRITE_VALUE` marker kernel writing a monotonic seq into 16 B device-coherent host-visible memory; submit once; `submit_poll_wait` (26 us vs 54 us fence round-trip) then `wait_fence` for API safety; fallback fence when extension/alloc/kernel unavailable or `INF_GPU_POLL=0`; one timeout disables polling on that object.
  - `Qwen4Gpu.poll`: all 11 compute submits (gdn/qsa mix, mhc/ffn router, crowded GEMV, MoE, head, ...) use `poll.finish`; removes `end_cmd+submit_wait`.
  - Qwen4 48-gen interleaved A/B: poll 38.6/39.0/38.9/39.6 ms vs fence 42.0/41.6/42.4/43.2 ms (~3.1-3.5 ms/token, ~8%); prompt 157.5 ms (was ~169-174). ids/logits exact.
  - Muse poll wired then reverted: short16 poll/fence 232.4/251.9 vs 229.3/243.4 under desktop load (chrome/steam) -> no gain; Muse keeps fence waits.
  - Opt-in DLD: `INF_QWEN4_DLD=k` (1..7) -> `topk_softmax_dld` keeps top-k of 8 and renormalizes (GPU + CPU moe paths); GPU reduce push `n_used=ids.len()` (shader already generic); route batches follow ids.len(); shared slots unchanged. DLD6 48-gen 37.2/37.2 ms vs off 41.2/42.5 ms (~4-5 ms, ~11%) but diverges at token 5 (`...9338,369,11751` -> `...9564,369,19241`) and enters a 7-token loop; DLD7 diverges at token 7 (prose). Default off.
  - Diagnostics: `INF_QWEN4_MOE_NODMA=1` (stale cache, timing only): 36.7 ms vs 42.6-43.3 ms fence -> expert DMA ~6 ms/token. `muse_gemv_bench` burst mode (`INF_MUSE_GPU_BENCH_BURST=N`; N dispatches per submit): true kernel times Q8_0 12288x2048 0.133 ms/201 GB/s, IQ3_XXS ffn 0.385/132, Q4_K ffn 0.495/151, Q6_K 0.014-0.030/226-246 (small/burst-cached); expert gate/up 1024x2048 0.008-0.013 ms (53-95 GB/s), down 2048x512 0.008-0.009 ms (41-56), Q8_0 shared 0.009-0.010 ms (107-127).
  - Tests green: engine 45 passed + 10 ignored, gguf 7, model 1, serve 6, tokenizer 2. Muse ids unchanged (r98b_verify all run before revert; round-102 Muse code identical after revert).
- Round 102: batched expert GEMV for Qwen4 MoE (grid z = expert) + expert-DMA findings.'''
    s = rep(s, oldb, bullet, 'M6')
    oldsec = '\n## 3. Results (same measurement window; GW2 sharing the GPU)'
    sec = '''
### 2.107 Round 103: Qwen4 GPU submit polling (exact) + opt-in DLD

**Polling.** Qwen4 issues ~90-110 tiny compute submits/token (2-3 per layer +
head). `PollSync` (lib.rs) replaces `end_cmd + submit_wait` with: memory
barrier -> 1-thread `WRITE_VALUE` marker kernel writing a monotonic seq to a
16 B device-coherent host-visible u32 -> submit -> `submit_poll_wait`
(~26 us vs ~54 us fence round-trip) -> `wait_fence` for safety. Fallback fence
if unsupported/`INF_GPU_POLL=0`; one timeout disables polling. All 11 Qwen4
compute submits use it. 48-gen interleaved A/B: **poll 38.6/39.0/38.9/39.6 vs
fence 42.0/41.6/42.4/43.2 ms/step (~3.1-3.5 ms/token, ~8%)**; prompt 157.5 ms
vs ~169-174; ids/logits exact. Muse wired and reverted (short16 232.4/251.9
poll vs 229.3/243.4 fence under load -> no gain).

**Opt-in DLD.** `INF_QWEN4_DLD=k` (1..7; default off) keeps top-k of the 8
experts and renormalizes weights; reduce shader already takes `n_used` (GPU
push fixed to `ids.len()`); shared slots unchanged. DLD6 48-gen 37.2/37.2 ms
vs off 41.2/42.5 ms (~4-5 ms, ~11%), but greedy diverges at token 5 and loops
(7-token cycle); DLD7 diverges at token 7. Explicitly lossy, not default.

**Diagnostics.** `INF_QWEN4_MOE_NODMA=1` (stale cache, timing only): 36.7 vs
42.6-43.3 ms fence -> expert DMA ~6 ms/token. `muse_gemv_bench` burst mode
(`INF_MUSE_GPU_BENCH_BURST=N`): Q8_0 12288x2048 0.133 ms/201 GB/s; IQ3_XXS ffn
0.385/132; Q4_K ffn 0.495/151; expert gate/up 1024x2048 0.008-0.013 ms, down
2048x512 0.008-0.009, Q8_0 shared 0.009-0.010. Tests green: engine 45 + 10
ignored, gguf 7, model 1, serve 6, tokenizer 2.

## 3. Results (same measurement window; GW2 sharing the GPU)'''
    s = rep(s, oldsec, sec, 'M6')
    return s

rw('docs/M6_RESULTS.md', m6)

def readme(s):
    s = rep(s, 'rounds 1–68 done + rounds 70-102 Muse-Glimmer', 'rounds 1–68 done + rounds 70-103 Muse-Glimmer', 'README')
    s = rep(s, '(rounds 70-102, CPU backend', '(rounds 70-103, CPU backend', 'README')
    s = rep(s, '- **Layer offload (rounds 95-102)**:', '- **Layer offload (rounds 95-103)**:', 'README')
    s = rep(s, '  512x2048 0.065 ms. M6 §2.106.\n\n- `inferdna2-model`',
            '''  512x2048 0.065 ms. M6 §2.106. Round 103: `PollSync` (barrier +
  `WRITE_VALUE` marker in device-coherent memory -> `submit_poll_wait`) replaces
  fence waits for all Qwen4 compute submits: 48-gen **poll 38.6/39.0/38.9/39.6
  vs fence 42.0/41.6/42.4/43.2 ms/step** (~3.5 ms/token, ~8%), prompt 157.5 ms,
  ids/logits exact; `INF_GPU_POLL=0` fallback; Muse poll neutral, reverted.
  Opt-in lossy DLD `INF_QWEN4_DLD=6`: 37.2 ms but diverges at token 5 and loops
  (default off). `INF_QWEN4_MOE_NODMA` (timing only) shows ~6 ms/token DMA;
  bench burst mode (`INF_MUSE_GPU_BENCH_BURST`): Q8_0 201 GB/s, IQ3 132, Q4_K
  151; expert gate/up 0.008-0.013 ms, down 0.008-0.009. M6 §2.107.

- `inferdna2-model`''', 'README')
    s = rep(s, 'M6 sections 2.74-2.106', 'M6 sections 2.74-2.107', 'README')
    old = 'Round 102 (batched expert GEMV for Qwen4 MoE + DMA findings): `gemv_iq_batch`'
    assert old in s
    s = s.replace(old, '''Round 103 (Qwen4 GPU submit polling + opt-in DLD): `PollSync` in engine lib
(appends memory barrier + 1-thread `WRITE_VALUE` marker to 16 B device-coherent
host-visible u32; submit once; `submit_poll_wait` then fence; fallback
`INF_GPU_POLL=0`/unsupported; one timeout disables). All 11 Qwen4 compute
submits use it -> 48-gen poll 38.6/39.0/38.9/39.6 vs fence 42.0/41.6/42.4/43.2
ms (~3.5 ms/token, 8%); prompt 157.5 ms; ids/logits exact. Muse poll neutral
(232/252 vs 229/243) and reverted. `INF_QWEN4_DLD=k` (1..7) opt-in lossy:
top-k of 8 renormalized, GPU reduce push `n_used=ids.len()`; DLD6 37.2 ms but
diverges at token 5 / loops; default off. `INF_QWEN4_MOE_NODMA` (timing only)
-> ~6 ms/token DMA. `muse_gemv_bench` burst mode (`INF_MUSE_GPU_BENCH_BURST`):
true kernel times Q8_0 12288x2048 0.133 ms/201 GB/s, IQ3_XXS ffn 0.385/132,
Q4_K 0.495/151; expert gate/up 0.008-0.013 ms, down 0.008-0.009, Q8_0 shared
0.009-0.010. Tests green: engine 45 + 10 ignored, gguf 7, model 1, serve 6,
tokenizer 2. M6 §2.107, `round103_handoff.md`.

Round 102 (batched expert GEMV for Qwen4 MoE + DMA findings): `gemv_iq_batch`''', 1)
    old = '- **Qwen4 MoE batched expert GEMV + DMA findings (round 102)**: grid z ='
    s = s.replace(old, '''- **Qwen4 GPU submit polling + opt-in DLD (round 103)**: `PollSync` coherent
  marker polling replaces fence waits in all Qwen4 compute submits -> 48-gen
  42 -> ~39 ms/step (~8%, exact); prompt 157.5 ms. Muse poll neutral, reverted.
  `INF_QWEN4_DLD` opt-in lossy DLD (37.2 ms, diverges; default off); bench burst
  mode gives true kernel times. `docs/MUSE_LAYER_OFFLOAD.md` (round 103),
  M6 §2.107 / `tools/ref/round103_handoff.md`.

- **Qwen4 MoE batched expert GEMV + DMA findings (round 102)**: grid z =''', 1)
    s = rep(s, '`docs/MUSE_LAYER_OFFLOAD.md`, M6 §2.106 / `tools/ref/round102_handoff.md`.',
            '`docs/MUSE_LAYER_OFFLOAD.md`, M6 §2.107 / `tools/ref/round103_handoff.md`.', 'README')
    return s

rw('README.md', readme)

def stretch(s):
    s = rep(s, '# Stretch objective status (rounds 1-102)', '# Stretch objective status (rounds 1-103)', 'STRETCH')
    s = rep(s, 'M6_RESULTS 2.29-2.106', 'M6_RESULTS 2.29-2.107', 'STRETCH')
    s = rep(s, 'Docs: README rounds 1-68 + 70-102', 'Docs: README rounds 1-68 + 70-103', 'STRETCH')
    s = rep(s, '## 7. Muse-Glimmer-1.5-30B text decoder + vision + DFlash2 + tiled prompt GEMM + prompt-lookup speculation + Vulkan layer offload + GPU attention/KV + batched/ring/delta KV sync + SoA IQ3_XXS + Q4_K 256-WG + Qwen4 MoE batch GEMV (rounds 70-102; CPU backend + Vulkan layer offload + GPU attention/KV)',
            '## 7. Muse-Glimmer-1.5-30B text decoder + vision + DFlash2 + tiled prompt GEMM + prompt-lookup speculation + Vulkan layer offload + GPU attention/KV + batched/ring/delta KV sync + SoA IQ3_XXS + Q4_K 256-WG + Qwen4 MoE batch GEMV + GPU submit polling (rounds 70-103; CPU backend + Vulkan layer offload + GPU attention/KV)', 'STRETCH')
    s = rep(s, '| Layer offload (rounds 95-102) |', '| Layer offload (rounds 95-103) |', 'STRETCH')
    s = rep(s, 'GDN fusions, DLD/MTP. Qwen4 DLD/MTP. |',
            '''GDN fusions, DLD/MTP. Round 103: `PollSync` device-coherent marker polling replaces fence waits in all Qwen4 submits -> 48-gen 42.0/41.6/42.4/43.2 -> 38.6/39.0/38.9/39.6 ms (~3.5 ms/token, 8%; exact), prompt 157.5 ms; Muse poll neutral (232/252 vs 229/243) reverted. Opt-in lossy DLD `INF_QWEN4_DLD=6`: 37.2 ms but diverges at token 5 and loops (default off). `INF_QWEN4_MOE_NODMA` (timing only) -> ~6 ms/token DMA; bench burst mode gives true kernel times (Q8_0 201 GB/s, IQ3 132, Q4_K 151). Qwen4 DLD/MTP. |''', 'STRETCH')
    s = rep(s, '`round102_handoff.md`, `round*_handoff.md`', '`round102_handoff.md`, `round103_handoff.md`, `round*_handoff.md`', 'STRETCH')
    return s

rw('docs/STRETCH_STATUS.md', stretch)

def arch(s):
    return s.rstrip() + '''

- **ADR-40 — GPU submit polling (`PollSync`) and opt-in DLD (round 103).**
  - `PollSync` (engine lib): after queued compute work, append a memory barrier
    (`SHADER_WRITE|TRANSFER_WRITE` -> `SHADER_WRITE|HOST_READ`; compute|transfer
    -> compute) and a 1-thread `WRITE_VALUE` marker kernel writing a monotonic
    seq into 16 B of `DEVICE_COHERENT|HOST_VISIBLE|HOST_COHERENT` memory;
    submit; CPU polls the marker (`submit_poll_wait`, ~26 us vs ~54 us fence
    round-trip) then calls `wait_fence` for API safety. Fence fallback when
    unsupported / `INF_GPU_POLL=0`; one timeout disables polling for the object.
  - Qwen4: all 11 compute submits use it; 48-gen poll 38.6/39.0/38.9/39.6 vs
    fence 42.0/41.6/42.4/43.2 ms (~3.5 ms/token, 8%); prompt 157.5 ms; exact
    ids/logits. Muse wired then reverted: short16 poll/fence 232.4/251.9 vs
    229.3/243.4 ms under load (no gain; Muse's per-submit GPU work hides fence
    wake latency).
  - `INF_QWEN4_DLD=k` (1..7, default off): keep top-k of 8 experts, renormalize
    weights (GPU + CPU paths); reduce push `n_used=ids.len()`; shared slots
    unchanged. DLD6 48-gen 37.2/37.2 vs off 41.2/42.5 ms but greedy diverges at
    token 5 and loops; DLD7 diverges at token 7. Lossy experimental knob only.
  - Diagnostics: `INF_QWEN4_MOE_NODMA=1` (stale cache, timing only) 36.7 vs
    42.6-43.3 ms fence -> expert DMA ~6 ms/token. `muse_gemv_bench`
    `INF_MUSE_GPU_BENCH_BURST=N`: true kernel times Q8_0 12288x2048 0.133 ms/
    201 GB/s, IQ3_XXS ffn 0.385/132, Q4_K ffn 0.495/151; expert gate/up
    0.008-0.013 ms, down 0.008-0.009, Q8_0 shared 0.009-0.010.
  - Tests: engine 45 + 10 ignored, gguf 7, model 1, serve 6, tokenizer 2.
'''
rw('docs/ARCHITECTURE.md', arch)

def ef(s):
    s = rep(s, '## 4b. Example: muse-glimmer (rounds 70-102, CPU backend + Vulkan layer offload + GPU attention/KV + ring/delta KV sync + SoA IQ3_XXS + Q4_K 256-WG + Qwen4 MoE batch GEMV)',
            '## 4b. Example: muse-glimmer (rounds 70-103, CPU backend + Vulkan layer offload + GPU attention/KV + ring/delta KV sync + SoA IQ3_XXS + Q4_K 256-WG + Qwen4 MoE batch GEMV + GPU submit polling)', 'ENGINE_FLOW')
    old = '  Details `docs/MUSE_LAYER_OFFLOAD.md`; M6 2.106 / `round102_handoff.md`.'
    assert old in s
    s = s.replace(old, old + '''
- Round 103 Qwen4 GPU submit polling: `PollSync` (barrier + `WRITE_VALUE`
  marker in device-coherent memory -> `submit_poll_wait` -> fence) for all
  Qwen4 compute submits; 48-gen 42.0/41.6/42.4/43.2 -> **38.6/39.0/38.9/39.6
  ms/step** (~3.5 ms/token, 8%), prompt 157.5 ms, ids/logits exact;
  `INF_GPU_POLL=0` fallback; Muse poll neutral, reverted. Opt-in lossy DLD
  `INF_QWEN4_DLD=k` (6 -> 37.2 ms but diverges at token 5; default off).
  `INF_QWEN4_MOE_NODMA` timing-only -> ~6 ms/token DMA; bench burst mode adds
  true kernel times. Details `docs/MUSE_LAYER_OFFLOAD.md`; M6 2.107 /
  `round103_handoff.md`.''', 1)
    return s

rw('docs/ENGINE_FLOW.md', ef)

def oracle(s):
    return s.rstrip() + '''

## Round 103: Qwen4 submit polling (exact) + opt-in DLD
- `PollSync`: barrier + `WRITE_VALUE` marker in device-coherent memory ->
  `submit_poll_wait` -> `wait_fence`; all 11 Qwen4 compute submits use it
  (`INF_GPU_POLL=0` fallback). 48-gen poll **38.6/39.0/38.9/39.6 ms/step** vs
  fence 42.0/41.6/42.4/43.2 (~3.5 ms/token, 8%); prompt 157.5 ms; ids
  `[11751,13,561,6511,314,9338,369,11751]` and logits 17.591295 / 16.203796 /
  16.121712 **exact**.
- Muse poll neutral (232/252 vs 229/243) and reverted.
- `INF_QWEN4_DLD=k` (1..7, default off): lossy top-k of 8 renormalized; DLD6
  37.2/37.2 vs off 41.2/42.5 ms, but greedy diverges at token 5 and loops
  (7-token cycle); DLD7 at token 7. Not default.
- `INF_QWEN4_MOE_NODMA=1` (timing only): 36.7 vs 42.6-43.3 ms fence -> expert
  DMA ~6 ms/token.
'''
rw('docs/QWEN4_ORACLE.md', oracle)

for path, txt in [
    ('docs/REQUIREMENTS.md', '''

**Round 103 (Qwen4 GPU submit polling + opt-in DLD; M6 2.107).** `PollSync` (engine lib): barrier (`SHADER_WRITE|TRANSFER_WRITE` -> `SHADER_WRITE|HOST_READ`) + 1-thread `WRITE_VALUE` marker kernel writing monotonic seq into 16 B device-coherent host-visible memory; submit; `submit_poll_wait` (~26 us vs ~54 us fence) then `wait_fence` for API safety; fallback fence if unsupported/`INF_GPU_POLL=0`; one timeout disables. All 11 Qwen4 compute submits use it: 48-gen interleaved poll **38.6/39.0/38.9/39.6** vs fence 42.0/41.6/42.4/43.2 ms/step (~3.5 ms/token, ~8%); prompt 157.5 vs ~169-174 ms; ids `[11751,13,561,6511,314,9338,369,11751]` and logits 17.591295/16.203796/16.121712 exact. Muse poll neutral (short16 232.4/251.9 vs 229.3/243.4 under load) and reverted. `INF_QWEN4_DLD=k` (1..7, default off): top-k of 8 renormalized, GPU reduce push `n_used=ids.len()`; DLD6 37.2/37.2 vs off 41.2/42.5 ms (~4-5 ms) but greedy diverges at token 5 and loops; DLD7 diverges at token 7 -> lossy experimental only. `INF_QWEN4_MOE_NODMA=1` (timing only) 36.7 vs 42.6-43.3 ms fence -> expert DMA ~6 ms/token. `muse_gemv_bench` burst (`INF_MUSE_GPU_BENCH_BURST=N`): Q8_0 12288x2048 0.133 ms/201 GB/s, IQ3_XXS ffn 0.385/132, Q4_K ffn 0.495/151; expert gate/up 0.008-0.013 ms, down 0.008-0.009, Q8_0 shared 0.009-0.010. Tests: engine 45 + 10 ignored, gguf 7, model 1, serve 6, tokenizer 2. `tools/ref/round103_handoff.md`.
'''),
    ('docs/IMPLEMENTATION_PLAN.md', '''

**Round 103 (Qwen4 GPU submit polling + opt-in DLD; M6 2.107).** `lib.rs` `PollSync` (device-coherent marker + `WRITE_VALUE`, `submit_poll_wait`, fence fallback, `INF_GPU_POLL`); `qwen4_gpu.rs` `poll` field + 11 submits -> `poll.finish`, GPU reduce `n_used=ids.len()`; `qwen4_cpu.rs` `topk_softmax_dld` + `INF_QWEN4_DLD`; `muse_gpu.rs` bench burst mode (`INF_MUSE_GPU_BENCH_BURST`). Qwen4 48-gen 42 -> ~39 ms (exact); DLD6 37.2 ms lossy opt-in.
'''),
    ('docs/m6_validation.txt', '''

Round 103 (Qwen4 GPU submit polling + opt-in DLD; M6 2.107)
- `PollSync` in engine lib: after queued compute work, memory barrier
  (SHADER_WRITE|TRANSFER_WRITE -> SHADER_WRITE|HOST_READ; compute|transfer ->
  compute) + 1-thread `WRITE_VALUE` marker kernel (push seq) writing into 16 B
  DEVICE_COHERENT|HOST_VISIBLE|HOST_COHERENT (HOST_CACHED preferred) buffer;
  submit once; `submit_poll_wait` (~26 us vs ~54 us fence round-trip) then
  `wait_fence` for API safety. Fallback fence if extension/alloc/kernel
  unavailable or `INF_GPU_POLL=0`; one timeout disables polling on the object.
- Qwen4: `poll` field; all 11 compute submits use `poll.finish` (GDN/QSA mix,
  mHC/ffn router, crowded GEMV batch, MoE, head, ...); no `end_cmd+submit_wait`
  left.
- Qwen4 48-gen interleaved A/B: poll 38.6/39.0/38.9/39.6 ms vs fence
  (`INF_GPU_POLL=0`) 42.0/41.6/42.4/43.2 ms (~3.1-3.5 ms/token, ~8%). Prompt
  157.5 ms (was ~169-174). ids `[11751,13,561,6511,314,9338,369,11751]`,
  logits 17.591295/16.203796/16.121712 exact.
- Muse poll wired then reverted: short16 poll 232.4/251.9 vs fence 229.3/243.4
  under desktop load (chrome/steam) -> no gain; Muse stays on fences.
- Opt-in DLD: `INF_QWEN4_DLD=k` (1..7) -> `topk_softmax_dld` keeps top-k of 8,
  renormalizes weights (GPU + CPU moe paths); GPU reduce push `n_used=ids.len()`
  (shader already generic); route batches follow ids.len(); shared O slot 8
  unchanged. DLD6 48-gen 37.2/37.2 ms vs off 41.2/42.5 ms (~4-5 ms, ~11%), but
  greedy diverges at token 5 (`...6511,314,9338,369,11751` ->
  `...314,9564,369,19241`) and repeats a 7-token cycle; DLD7 diverges at token
  7 (still prose). Default off; lossy experimental knob only.
- Diagnostics: `INF_QWEN4_MOE_NODMA=1` skips cache copies (stale cache; timing
  only): 36.7 vs 42.6-43.3 ms fence -> expert DMA ~6 ms/token. `muse_gemv_bench`
  burst mode (`INF_MUSE_GPU_BENCH_BURST=N`; N dispatches per submit, warmup
  2 batches): Q8_0 12288x2048 0.133 ms/201.1 GB/s, Q8_0 4096x2048 0.047/188.9,
  IQ3_XXS ffn gate/up 0.385/132.2, down 0.403/126.3, IQ3_XXS wq 0.077/135.5,
  Q4_K ffn 0.495/150.9, Q5_K ffn 0.812/112.5, Q6_K 2048x4096 0.030/225.7,
  Q8_0 12288x2048 0.133/201.1; expert IQ2_S/IQ3_S/IQ3_XXS gate/up 1024x2048
  0.013/0.013/0.008 ms; down 2048x512 0.008/0.008/0.009 ms; Q8_0 512x2048
  0.009 ms/126.6, Q8_0 2048x512 0.010/107.4.
- Tests: cargo test --release --workspace green: engine 45 passed + 10 ignored,
  gguf 7, model 1, serve 6, tokenizer 2.
'''),
]:
    with open(path, 'a', encoding='utf-8', newline='') as f:
        f.write(txt)

p = r'S:\work\inf\crates\inferdna2-engine\src\capabilities.rs'
s = open(p, encoding='utf-8').read()
old = 'expert DMA ~6.5 GB/s PCIe ~7.6 ms/token at 90 slots); see docs/MUSE_LAYER_OFFLOAD.md" },'
new = 'expert DMA ~6.5 GB/s PCIe ~7.6 ms/token at 90 slots); round 103 PollSync coherent-marker submit polling (48-gen 42 -> 39 ms, exact) + opt-in lossy DLD (37 ms, diverges; default off); see docs/MUSE_LAYER_OFFLOAD.md" },'
assert old in s
s = s.replace(old, new, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)
print('r103 docs updated')
