# Round 101 docs: Q4_K 256-thread WG, Q5_K 2/4-row negative results, Qwen4 GDN transpose + adaptive expert cache

def rw(p, fn):
    s = open(p, encoding='utf-8').read()
    out = fn(s)
    assert out != s, f'no change in {p}'
    open(p, 'w', encoding='utf-8', newline='').write(out)

def rep(s, old, new, path=''):
    assert old in s, f'{path}: anchor not found: {old[:80]!r}'
    return s.replace(old, new, 1)

def muse(s):
    s = rep(s, '# Muse-Glimmer-1.5-30B layer offload (rounds 95-100)',
            '# Muse-Glimmer-1.5-30B layer offload (rounds 95-101)', 'MUSE')
    s = rep(s, 'research IQ3_XXS SoA + 256-thread-WG kernels (round 100)**.',
            'research IQ3_XXS SoA + 256-thread-WG kernels (round 100), Q4_K 256-thread WG (round 101)**.', 'MUSE')
    s = rep(s, '(bit-identical; now at the 126 GB/s copy ceiling of this 6600M). Details in the\nround-96..100 sections below.',
            '(bit-identical; now at the 126 GB/s copy ceiling of this 6600M); round 101 moves\nQ4_K r4 to 256-thread WGs (110.3 -> 121.1 GB/s, bit-identical) and records the\nQ5_K 2/4-row negative results. Details in the round-96..101 sections below.', 'MUSE')
    add = '''## Round 101: Q4_K 256-thread WG (applied) + Q5_K 2/4-row (negative, reverted) + bench additions

**Q4_K 256-thread WG (applied).** `gemv_q4_k_r4.comp` moved from one wave32
per 4 rows to a 256-thread WG = 8 waves x 4 rows = 32 rows/WG; `dispatch_gemv`
grid is `ceil(out_dim/32)` (2D if >2048). Lane mapping, per-row expression
order and reduction are unchanged -> bit-identical. Bench same window
(`muse_gemv_bench`, N=200): Q4_K ffn gate/up 19968x6656 0.678 -> **0.619
ms/gemv**, 110.3 -> **121.1 GB/s** (+9.8%, near the 125.8 GB/s copy ceiling);
Q4_K wk 256x6656 0.127 -> 0.094 ms. Muse itself only uses Q4_K for wk/wv (tiny,
~60 MB total), so the end-to-end Muse change is noise: `r98b_verify all` gives
short16 **221.3 ms/step** (CPU 410.3 -> **1.85x**), 24-gen **221.0**, p2 16-gen
**226.9**, lookup 14/14 2934.3 ms, DFlash k14 14/14 2034.5 ms; all ids exact.
Qwen4 uses Q4_K for dense/GDN projections and some experts; Qwen4 logits/ids
re-verified exact (M6 2.105).

**Q5_K 2/4-row negative (reverted; 1-row stays).** `r99_research_llm_asm.md`
reaches 204 GB/s on a desktop 6600 with 4 rows/wave + factored terminal; on
this 6600M (126 GB/s ceiling) merely sharing x across rows regresses:
- 4 rows/wave + 256-WG: ffn gate/up 0.887 -> 1.280 ms (71.4 GB/s); head
  8.45 -> 12.58 ms (73.5 GB/s)
- 4 rows/wave local-32: 1.315 ms (69.5); head 14.60 ms (63.3)
- 2 rows/wave + 256-WG: 1.003 ms (91.1); head 9.02 ms (102.5)
- 1 row/wave (kept): 0.883-0.891 ms (102.5-103.5); head 8.35-8.44 ms
  (109.5-111.1).
The extra per-row state (d/dmin/scales/qh/qs, scales unpack) raises VGPR/spill
pressure and loop overhead; the 1-row x re-read is L1-hidden here. Q5_K head
remains the largest single GPU kernel (8.4 ms, 110 GB/s); retry 4-row only with
a factored terminal + repacked layout, or on the RX 6600 XT where the bandwidth
ceiling is ~2x.

**Bench additions** (`muse_gemv_bench`, N=150): Q8_0 12288x2048 0.202 ms /
**132.5 GB/s** (large in_dim at the copy ceiling), Q8_0 4096x2048 0.117 / 76.1,
BF16 2048x2048 0.272 / 30.9, Q6_K 2048x4096 0.106 / 64.7, Q6_K 2048x2048
0.114 / 30.2, IQ4_XS 12288x2048 0.194 / 68.9, IQ4_XS 2048x4096 0.116 / 38.5.
Q8_0 (large) is fine; Q6_K/IQ4_XS/BF16 small-matrix kernels are latency /
loop-bound (candidate x-sharing rows), relevant to Qwen4 GDN/dense projections.

**Qwen4 side (M6 2.105).** GDN state transposed to `[layer][hv][i][j]` in
`q35_delta`/`q35_delta_ck`/`q35_delta_restore` (coalesced across thread j,
same per-thread math order, bit-identical) -> GDN 25 -> ~13 ms/step, Qwen4
decode 57.1 -> 45.6 ms, prompt 225 -> 169 ms; adaptive expert cache from
`VK_EXT_memory_budget` capped at the 4 GiB u32 offset limit (90 slots on 8 GB)
is neutral vs 64 in 48-gen decode (42.5 vs 42.6 ms); MoE (~20 ms) is launch
overhead of ~570 small GEMVs/token, not expert DMA -> next: batched expert
GEMV.

'''
    s = rep(s, '## What is not done / next steps', add + '## What is not done / next steps', 'MUSE')
    old4 = s[s.index('4. **GPU kernel layout**'):s.index('5. **CPU layers**')]
    new4 = '''4. **GPU kernel layout**: IQ3_XXS SoA + 256-WG (round 100) and Q4_K 256-WG
   (round 101) are at/near the 125.8 GB/s copy ceiling of this 6600M; Q5_K
   2/4-row and 256-WG regressed (VGPR/spill; reverted). Remaining here: Q5_K
   head (8.4 ms @110 GB/s; 4-row + factored terminal/repack or on the XT),
   Q6_K/IQ4_XS/BF16 small matrices (31-69 GB/s; x-sharing rows), wq 64-72 GB/s
   (small matrix overhead). After the RX 6600 XT swap rerun
   `INF_MUSE_GPU_BENCH_SOA=1` and the extended bench; test 4 rows/wave +
   fused gate+up+SwiGLU where the current card is already saturated.
'''
    s = s.replace(old4, new4, 1)
    s = rep(s, '6. **Qwen4 / other engines**: Qwen4 re-verified after the generic IQ 256-WG change (ids/logits exact; 57.1 ms/step vs 60.0); research reports',
            '6. **Qwen4 / other engines**: round 101: GDN state transposed (coalesced; GDN 25 -> ~13 ms, decode 57.1 -> 45.6 ms, prompt 225 -> 169 ms, ids/logits exact), adaptive expert cache (90 slots/8 GB, neutral vs 64), MoE ~20 ms = ~570 small GEMV launches/token -> batched expert GEMV next (M6 2.105); research reports', 'MUSE')
    return s

rw('docs/MUSE_LAYER_OFFLOAD.md', muse)

def m6(s):
    old = 'Status: **round 100 done: research-derived IQ3_XXS SoA repack + 256-thread WG kernels (`llm.asm`).**'
    assert old in s
    new = '''Status: **round 101 done: Q4_K 256-thread WG + Qwen4 GDN coalesced state + adaptive expert cache.** Q4_K r4 now runs 8 waves x 4 rows (32 rows/WG, bit-identical): bench 0.678 -> 0.619 ms/gemv, 110.3 -> 121.1 GB/s (+9.8%). Q5_K 2/4-row attempts regressed (ffn 0.887 -> 1.003/1.280 ms; head 8.45 -> 9.02/12.58 ms; reverted, 1-row stays). Bench additions: Q8_0 12288x2048 132.5 GB/s; Q6_K 2048x4096 64.7, IQ4_XS 12288x2048 68.9, BF16 2048x2048 30.9. Qwen4: GDN state transposed to coalesced `[layer][hv][i][j]` in q35_delta/q35_delta_ck/q35_delta_restore (same per-thread order, bit-identical) -> GDN 25 -> ~13 ms, decode **57.1 -> 45.6 ms** (8 gen; 48-gen 42.5 ms), prompt **225 -> 169 ms**; adaptive expert cache from VK_EXT_memory_budget capped by the 4 GiB u32 offset limit = 90 slots on 8 GB (neutral vs 64: 42.5 vs 42.6 ms over 48 gen); MoE ~20 ms is ~570 small GEMV launches/token (not DMA) -> batched expert GEMV is the next lever. Ids/logits exact (`[11751,13,561,6511,314,9338,369,11751]`, 17.591295/16.203796/16.121712). Muse r98b_verify: short16 221.3 (CPU 410.3, 1.85x), 24-gen 221.0, p2 226.9, lookup 14/14 2934 ms, DFlash 14/14 2034 ms, ids exact. Tests green: engine 45 + 10 ignored, gguf 7, model 1, serve 6, tokenizer 2. **round 100 done: research-derived IQ3_XXS SoA repack + 256-thread WG kernels (`llm.asm`).**'''
    s = s.replace(old, new, 1)
    oldb = '- Round 100: research-derived IQ3_XXS SoA repack + 256-thread WG kernels (`llm.asm`); GPU IQ3_XXS read reaches the 126 GB/s copy ceiling.'
    assert oldb in s
    bullet = '''- Round 101: Q4_K 256-thread WG + Q5_K 2/4-row negative + Qwen4 GDN coalesced state / adaptive expert cache.
  - `gemv_q4_k_r4.comp` 256-thread WG (8 waves x 4 rows = 32 rows/WG; grid ceil(out/32)); bit-identical. Bench N=200: Q4_K ffn gate/up 0.678 -> 0.619 ms, 110.3 -> 121.1 GB/s (+9.8%); wk 256x6656 0.127 -> 0.094 ms.
  - Q5_K 2/4-row negative (reverted): 4-row 256WG ffn 1.280 ms/71.4 GB/s, head 12.58 ms/73.5; 4-row local32 1.315/69.5, 14.60/63.3; 2-row 256WG 1.003/91.1, head 9.02/102.5; 1-row stays 0.883-0.891/102.5-103.5, head 8.35-8.44/109.5-111.1 (VGPR/spill; x re-read L1-hidden here).
  - `muse_gemv_bench` cases added: Q8_0 12288x2048 0.202 ms/132.5 GB/s; Q8_0 4096x2048 0.117/76.1; BF16 2048x2048 0.272/30.9; Q6_K 2048x4096 0.106/64.7; Q6_K 2048x2048 0.114/30.2; IQ4_XS 12288x2048 0.194/68.9; IQ4_XS 2048x4096 0.116/38.5.
  - Qwen4 GDN state transposed `[layer][hv][i][j]` in q35_delta/q35_delta_ck/q35_delta_restore (thread j reads/writes consecutive j at fixed i; same per-thread arithmetic order -> bit-identical); qwen4exp GPU-vs-CPU test reads state transposed when comparing.
  - Qwen4 timings: gdn 25.0 -> ~13.0 ms; decode 57.1 -> **45.6 ms** (8 gen; prompt 225 -> 169 ms); 48-gen 42.5 ms. Ids/logits exact.
  - Qwen4 adaptive expert cache: slots from VK_EXT_memory_budget (free - 512 MiB reserve), capped so cache data < 4 GiB (MatRef.off/kernel w_byte_off are u32) -> 90 slots on 8 GiB; env INF_QWEN4_CACHE_SLOTS override; table-only upload via new `upload_bytes_at`; alloc fallback halves slots. 90 vs 64 slots in 48-gen: 42.5 vs 42.6 ms (neutral) -> MoE ~20 ms is launch overhead of ~570 small GEMVs/token, not expert DMA.
  - Muse r98b_verify all: short16 221.3 ms/step (CPU 410.3 -> 1.85x), 24-gen 221.0, p2 226.9, lookup 14/14 2934.3 ms, DFlash k14 14/14 2034.5 ms; ids exact.
  - Tests: cargo test --release --workspace green: engine 45 passed + 10 ignored, gguf 7, model 1, serve 6, tokenizer 2.
  - Next: batched expert GEMV (grid z / per-expert weight offsets; 19 -> ~5 launches/layer) for Qwen4 MoE; Q5_K head factored/4-row on XT; Q6_K/IQ4_XS/BF16 small-matrix kernels; GPU batched prefill/verify.
- Round 100: research-derived IQ3_XXS SoA repack + 256-thread WG kernels (`llm.asm`); GPU IQ3_XXS read reaches the 126 GB/s copy ceiling.'''
    s = s.replace(oldb, bullet, 1)
    oldsec = '\n## 3. Results (same measurement window; GW2 sharing the GPU)'
    sec = '''
### 2.105 Round 101: Q4_K 256-thread WG, Q5_K 2/4-row negative, Qwen4 GDN state transpose + adaptive expert cache

**Q4_K 256-thread WG (applied).** `gemv_q4_k_r4.comp`: 256-thread WG = 8
wave32 waves x 4 rows = 32 rows/WG; `dispatch_gemv` grid `ceil(out_dim/32)`;
per-row math/lane order unchanged (bit-identical). Bench N=200: Q4_K ffn
gate/up 19968x6656 0.678 -> **0.619 ms/gemv**, 110.3 -> **121.1 GB/s**
(+9.8%); Q4_K wk 256x6656 0.127 -> 0.094 ms. Muse end-to-end is noise (Q4_K is
only wk/wv there); `r98b_verify all`: short16 221.3 ms/step (CPU 410.3, 1.85x),
24-gen 221.0, p2 226.9, lookup 14/14 2934.3 ms, DFlash k14 14/14 2034.5 ms;
all ids exact.

**Q5_K 2/4-row negative (reverted).** On this 6600M (126 GB/s copy ceiling)
sharing x across Q5_K rows regresses: 4-row/256-WG ffn 0.887 -> 1.280 ms
(71.4 GB/s), head 8.45 -> 12.58 ms; 4-row/local-32 1.315 ms, head 14.60 ms;
2-row/256-WG 1.003 ms (91.1), head 9.02 ms. 1-row stays: 0.883-0.891 ms
(102.5-103.5 GB/s), head 8.35-8.44 ms (109.5-111.1). Per-row Q5_K state raises
VGPR/spill pressure; the 1-row x re-read is L1-hidden. Retry only with a
factored terminal + repacked layout or on the RX 6600 XT.

**Bench additions.** Q8_0 12288x2048 0.202 ms / **132.5 GB/s**; Q8_0 4096x2048
0.117 / 76.1; BF16 2048x2048 0.272 / 30.9; Q6_K 2048x4096 0.106 / 64.7; Q6_K
2048x2048 0.114 / 30.2; IQ4_XS 12288x2048 0.194 / 68.9; IQ4_XS 2048x4096
0.116 / 38.5.

**Qwen4 GDN state transpose (applied).** Profiling (INF_QWEN4_PROF=1) after
round 100's generic IQ 256-WG: step 45-90 ms, GDN ~25 ms, MoE ~20-33 ms,
QSA proj ~2.8, head ~2.2, ffn_mix ~2.0. `q35_delta` had thread j (= state row)
looping over i with `state[j*hd+i]`, i.e. a 512 B stride across lanes at each
i (severely uncoalesced). Layout transposed to `[layer][hv][i][j]` in
`q35_delta`, `q35_delta_ck` (checkpoint stays `[hv][i/4][j][4]`) and
`q35_delta_restore`; thread j still loops i in the same order with the same
expression -> bit-identical outputs. Result: GDN **25.0 -> ~13.0 ms**; Qwen4
decode **57.1 -> 45.6 ms** (8 gen; prompt 225 -> 169 ms), 48-gen 42.5 ms/step;
ids `[11751,13,561,6511,314,9338,369,11751]` and logits 17.591295 / 16.203796
/ 16.121712 exact. `qwen4exp` GPU-vs-CPU GDN test updated to compare the
transposed GPU state (`cpu[hv][j][i] == gpu[hv][i][j]`).

**Adaptive expert cache (applied; neutral on 8 GB).** Qwen4's 64 slots x 30
layers cache was 2887 MiB. Round 101 sizes slots from
`VK_EXT_memory_budget` at open (free minus 512 MiB reserve), capped so cache
data stays below 4 GiB (MatRef.off / kernel w_byte_off are u32; the 109-slot
auto choice wrapped offsets and produced NaN before the cap, and a 4.8 GiB
full-buffer staging upload failed). On 8 GiB it chooses **90 slots** (4060
MiB); `INF_QWEN4_CACHE_SLOTS` overrides; only the IQ table tail is uploaded
(new `upload_bytes_at`), alloc failure halves slots; ready 7.5 s. 90 vs 64
slots over 48 gen: **42.5 vs 42.6 ms** -> expert DMA is not the MoE bottleneck.
MoE (~20 ms/token) is ~570 tiny GEMV launches (30 layers x 19: 8 gate+up, 8
down, 3 shared) at ~35 us each. Next: batched expert GEMV (grid z=8 with
per-expert weight offsets and shared x / per-expert x slots), 19 -> ~5 launches
per layer.

**Tests.** cargo test --release --workspace green: engine **45 passed + 10
ignored**, gguf 7, model 1, serve 6, tokenizer 2. qwen35 ck/restore kernels were
updated consistently with the transposed state but no Qwen35 model is present
locally for a live verify (Qwen4 exercises q35_delta only).

## 3. Results (same measurement window; GW2 sharing the GPU)'''
    s = rep(s, oldsec, sec, 'M6')
    return s

rw('docs/M6_RESULTS.md', m6)

def readme(s):
    s = rep(s, 'rounds 1–68 done + rounds 70-100 Muse-Glimmer', 'rounds 1–68 done + rounds 70-101 Muse-Glimmer', 'README')
    s = rep(s, '**Muse-Glimmer-1.5-30B text decoder + vision + DFlash2 speculation + tiled prompt GEMM (rounds 70-100, CPU backend + Vulkan layer offload + GPU attention/KV + ring/delta KV + SoA IQ3_XXS).**',
            '**Muse-Glimmer-1.5-30B text decoder + vision + DFlash2 speculation + tiled prompt GEMM (rounds 70-101, CPU backend + Vulkan layer offload + GPU attention/KV + ring/delta KV + SoA IQ3_XXS + Q4_K 256-WG).**', 'README')
    s = rep(s, '- **Layer offload (rounds 95-100)**:', '- **Layer offload (rounds 95-101)**:', 'README')
    s = rep(s, '  `INF_MUSE_GPU_BENCH_SOA=1`. M6 §2.104.\n\n- `inferdna2-model`',
            '''  `INF_MUSE_GPU_BENCH_SOA=1`. M6 §2.104. Round 101: Q4_K r4 moved to 256-thread
  WGs (8 waves x 4 rows = 32 rows/WG, bit-identical) -> bench 0.678 -> 0.619
  ms, 110.3 -> **121.1 GB/s** (+9.8%); Q5_K 2/4-row regressed (ffn 1.003/1.280
  ms, head 9.02/12.58 ms; reverted, 1-row stays best at 110 GB/s here). Bench
  additions: Q8_0 12288x2048 132.5 GB/s, Q6_K 2048x4096 64.7, IQ4_XS
  12288x2048 68.9, BF16 2048x2048 30.9. Muse `r98b_verify all`: short16 **221.3
  ms/step** (CPU 410.3, 1.85x), 24-gen 221.0, p2 226.9; lookup 14/14 2934 ms,
  DFlash 14/14 2034 ms, ids exact. **Qwen4** (M6 §2.105): GDN state transposed
  to coalesced `[layer][hv][i][j]` (q35_delta/ck/restore; bit-identical) -> GDN
  25 -> ~13 ms, decode **57.1 -> 45.6 ms**, prompt **225 -> 169 ms**, 48-gen
  42.5 ms; ids/logits exact. Adaptive expert cache from `VK_EXT_memory_budget`
  capped at 4 GiB u32 offsets = 90 slots on 8 GiB (neutral vs 64: 42.5 vs
  42.6 ms over 48 gen) -> MoE ~20 ms is ~570 small GEMV launches/token; batched
  expert GEMV is the next lever. M6 §2.105.

- `inferdna2-model`''', 'README')
    s = rep(s, 'M6 sections 2.74-2.104', 'M6 sections 2.74-2.105', 'README')
    old = 'Round 100 (research-derived IQ3_XXS SoA + 256-thread WG, `llm.asm`): Muse'
    assert old in s
    s = s.replace(old, '''Round 101 (Q4_K 256-WG + Qwen4 GDN transpose + adaptive expert cache): Q4_K r4
256-thread WG (8 waves x 4 rows, 32 rows/WG, bit-identical): bench 0.678 ->
0.619 ms, 110.3 -> 121.1 GB/s (+9.8%); wk 0.127 -> 0.094 ms. Q5_K 2/4-row
negative (ffn 0.887 -> 1.003/1.280 ms, head 8.45 -> 9.02/12.58 ms; reverted,
1-row stays 102.5-103.5 ffn / 109.5-111.1 head GB/s). Bench additions: Q8_0
12288x2048 132.5 GB/s; Q6_K 2048x4096 64.7; IQ4_XS 12288x2048 68.9; BF16
2048x2048 30.9. Muse r98b_verify all: short16 221.3 ms/step (CPU 410.3 ->
1.85x), 24-gen 221.0, p2 226.9, lookup 14/14 2934.3 ms, DFlash k14 14/14
2034.5 ms; ids exact. Qwen4: GDN state transposed `[layer][hv][i][j]` in
q35_delta/q35_delta_ck/q35_delta_restore (coalesced; same per-thread math ->
bit-identical): GDN 25.0 -> ~13.0 ms, decode 57.1 -> 45.6 ms (8 gen; prompt 225
-> 169 ms), 48-gen 42.5 ms; ids/logits exact. Adaptive expert cache: slots from
VK_EXT_memory_budget minus 512 MiB reserve, capped <4 GiB (u32 MatRef.off) =
90 slots on 8 GiB; INF_QWEN4_CACHE_SLOTS override; table-only upload via
`upload_bytes_at`; 90 vs 64 slots 42.5 vs 42.6 ms over 48 gen (neutral) -> MoE
~20 ms is ~570 small GEMV launches/token, not DMA; batched expert GEMV next.
Tests: engine 45 + 10 ignored, gguf 7, model 1, serve 6, tokenizer 2. M6
§2.105, `round101_handoff.md`.

Round 100 (research-derived IQ3_XXS SoA + 256-thread WG, `llm.asm`): Muse''', 1)
    old = '- **Muse SoA IQ3_XXS + 256-thread WG (round 100)**: research-derived'
    assert old in s
    s = s.replace(old, '''- **Q4_K 256-WG + Qwen4 GDN transpose / cache (round 101)**: Q4_K r4
  256-thread WG (bit-identical; 110.3 -> 121.1 GB/s); Q5_K 2/4-row negative
  (reverted); Qwen4 GDN state transposed coalesced (25 -> ~13 ms) -> decode
  57.1 -> 45.6 ms, prompt 225 -> 169 ms, ids/logits exact; adaptive cache 90
  slots/8 GB neutral vs 64; MoE ~20 ms = ~570 GEMV launches -> batched expert
  GEMV next. `docs/MUSE_LAYER_OFFLOAD.md`, M6 §2.105 /
  `tools/ref/round101_handoff.md`.

- **Muse SoA IQ3_XXS + 256-thread WG (round 100)**: research-derived''', 1)
    s = rep(s, '`docs/MUSE_LAYER_OFFLOAD.md`, M6 §2.104 / `tools/ref/round100_handoff.md`.',
            '`docs/MUSE_LAYER_OFFLOAD.md`, M6 §2.105 / `tools/ref/round101_handoff.md`.', 'README')
    return s

rw('README.md', readme)

def stretch(s):
    s = rep(s, '# Stretch objective status (rounds 1-100)', '# Stretch objective status (rounds 1-101)', 'STRETCH')
    s = rep(s, 'M6_RESULTS 2.29-2.104', 'M6_RESULTS 2.29-2.105', 'STRETCH')
    s = rep(s, 'Docs: README rounds 1-68 + 70-100, M6_RESULTS 2.29-2.104 (+3 tables)',
            'Docs: README rounds 1-68 + 70-101, M6_RESULTS 2.29-2.105 (+3 tables)', 'STRETCH')
    s = rep(s, '## 7. Muse-Glimmer-1.5-30B text decoder + vision + DFlash2 + tiled prompt GEMM + prompt-lookup speculation + Vulkan layer offload + GPU attention/KV + batched/ring/delta KV sync + SoA IQ3_XXS (rounds 70-100; CPU backend + Vulkan layer offload + GPU attention/KV)',
            '## 7. Muse-Glimmer-1.5-30B text decoder + vision + DFlash2 + tiled prompt GEMM + prompt-lookup speculation + Vulkan layer offload + GPU attention/KV + batched/ring/delta KV sync + SoA IQ3_XXS + Q4_K 256-WG (rounds 70-101; CPU backend + Vulkan layer offload + GPU attention/KV)', 'STRETCH')
    s = rep(s, '| Layer offload (rounds 95-100) |', '| Layer offload (rounds 95-101) |', 'STRETCH')
    s = rep(s, 'M6 2.102/2.103/2.104. |', '''M6 2.102/2.103/2.104/2.105. Round 101: Q4_K r4 256-thread WG (bit-identical; 0.678 -> 0.619 ms, 110.3 -> 121.1 GB/s); Q5_K 2/4-row regressed (reverted, 1-row 110 GB/s best); bench Q8_0 large 132.5 GB/s, Q6_K/IQ4_XS/BF16 small-matrix 31-69 GB/s; Muse short16 221.3 ms/step (CPU 410.3, 1.85x), 24-gen 221.0, p2 226.9, lookup 14/14 2934 ms, DFlash 14/14 2034 ms, ids exact. Qwen4: GDN state transposed coalesced (q35_delta/ck/restore; bit-identical) -> GDN 25 -> ~13 ms, decode 57.1 -> 45.6 ms (48-gen 42.5 ms), prompt 225 -> 169 ms, ids/logits exact; adaptive expert cache 90 slots/8 GB (<4 GiB u32 cap) neutral vs 64 -> MoE ~20 ms is ~570 GEMV launches; batched expert GEMV next. |''', 'STRETCH')
    s = rep(s, '`docs/MUSE_LAYER_OFFLOAD.md`, research reports `r99_research_llm_asm.md` / `r99_research_aidevgen.md` / `r99_research_ds4.md` / `r99_research_prior_art.md`, per-round handoffs `tools/ref/round98_handoff.md`, `round99_handoff.md`, `round100_handoff.md`, `round*_handoff.md`',
            '`docs/MUSE_LAYER_OFFLOAD.md`, research reports `r99_research_llm_asm.md` / `r99_research_aidevgen.md` / `r99_research_ds4.md` / `r99_research_prior_art.md`, per-round handoffs `tools/ref/round98_handoff.md`, `round99_handoff.md`, `round100_handoff.md`, `round101_handoff.md`, `round*_handoff.md`', 'STRETCH')
    return s

rw('docs/STRETCH_STATUS.md', stretch)

def arch(s):
    s = s.rstrip() + '''

- **ADR-38 — Q4_K 256-thread WG; Q5_K row-batching negative; Qwen4 GDN
  coalesced state and adaptive expert cache (round 101).**
  - `gemv_q4_k_r4.comp`: 256-thread WG = 8 waves x 4 rows = 32 rows/WG, grid
    `ceil(out_dim/32)`; bit-identical. Bench: Q4_K ffn gate/up 0.678 -> 0.619
    ms/gemv, 110.3 -> 121.1 GB/s (+9.8%); wk 0.127 -> 0.094 ms.
  - Q5_K 2/4-row experiments regressed on the 6600M (4-row/256-WG ffn 1.280 ms,
    head 12.58 ms; 2-row 1.003/9.02 ms vs 1-row 0.883/8.35 ms) - VGPR/spill
    pressure; reverted. 1-row stays; retry with factored terminal/repack or on
    the XT. Bench additions: Q8_0 12288x2048 132.5 GB/s (copy ceiling); Q6_K
    2048x4096 64.7; IQ4_XS 12288x2048 68.9; BF16 2048x2048 30.9.
  - Qwen4 `q35_delta` state transposed to `[layer][hv][i][j]` so thread j's
    i-loop accesses consecutive j across lanes (coalesced); `q35_delta_ck`
    keeps checkpoint `[hv][i/4][j][4]`; `q35_delta_restore` writes transposed;
    per-thread arithmetic order unchanged -> bit-identical. GDN 25.0 -> ~13.0
    ms; Qwen4 decode 57.1 -> 45.6 ms (48-gen 42.5 ms), prompt 225 -> 169 ms;
    ids/logits exact; qwen4exp test compares transposed state.
  - Qwen4 expert cache slots now from `VK_EXT_memory_budget` (free - 512 MiB
    reserve), capped so cache data < 4 GiB (MatRef.off / kernel w_byte_off are
    u32; 109-slot auto choice wrapped offsets -> NaN; 4.8 GiB full staging
    upload also failed): 90 slots on 8 GiB, env `INF_QWEN4_CACHE_SLOTS`,
    table-only upload via `upload_bytes_at`, alloc fallback halves slots.
    90 vs 64 slots over 48 gen: 42.5 vs 42.6 ms -> MoE (~20 ms) is ~570 small
    GEMV launches/token (~35 us each), not expert DMA. Next: batched expert
    GEMV (grid z / per-expert weight offsets, shared x or per-expert x slots).
  - Tests: engine 45 + 10 ignored, gguf 7, model 1, serve 6, tokenizer 2.
    qwen35 ck/restore updated consistently but not live-run (no Qwen35 model
    locally); Qwen4 exercises q35_delta.
'''
    return s

rw('docs/ARCHITECTURE.md', arch)

def ef(s):
    s = rep(s, '## 4b. Example: muse-glimmer (rounds 70-100, CPU backend + Vulkan layer offload + GPU attention/KV + ring/delta KV sync + SoA IQ3_XXS)',
            '## 4b. Example: muse-glimmer (rounds 70-101, CPU backend + Vulkan layer offload + GPU attention/KV + ring/delta KV sync + SoA IQ3_XXS + Q4_K 256-WG)', 'ENGINE_FLOW')
    old = '  `docs/MUSE_LAYER_OFFLOAD.md`; M6 2.104 / `round100_handoff.md`.'
    assert old in s
    s = s.replace(old, old + '''
- Round 101: Q4_K r4 256-thread WG (8 waves x 4 rows = 32 rows/WG,
  bit-identical; 0.678 -> 0.619 ms, 110.3 -> 121.1 GB/s); Q5_K 2/4-row
  regressed (reverted; 1-row 110 GB/s best here); bench Q8_0 large 132.5 GB/s,
  Q6_K/IQ4_XS/BF16 small-matrix 31-69 GB/s. Muse short16 221.3 ms/step (CPU
  410.3, 1.85x), 24-gen 221.0, p2 226.9; lookup/DFlash 14/14; ids exact. Qwen4:
  GDN state transposed coalesced (q35_delta/ck/restore) -> GDN 25 -> ~13 ms,
  decode 57.1 -> 45.6 ms, prompt 225 -> 169 ms, ids/logits exact; adaptive
  expert cache 90 slots/8 GB (<4 GiB u32 cap) neutral vs 64 -> MoE ~20 ms is
  ~570 GEMV launches/token; batched expert GEMV next. Details
  `docs/MUSE_LAYER_OFFLOAD.md`; M6 2.105 / `round101_handoff.md`.''', 1)
    return s

rw('docs/ENGINE_FLOW.md', ef)

def oracle(s):
    s = s.rstrip() + '''

## Round 101: Qwen4 GDN coalesced state + adaptive cache; ids/logits still exact
- `q35_delta`/`q35_delta_ck`/`q35_delta_restore`: GDN delta state transposed to
  `[layer][hv][i][j]` (coalesced thread j across i; same per-thread arithmetic
  order -> bit-identical). GDN 25.0 -> ~13.0 ms; decode 57.1 -> 45.6 ms (8 gen;
  48-gen 42.5 ms), prompt 225 -> 169 ms.
- Expert cache slots sized from `VK_EXT_memory_budget` minus reserve, capped
  <4 GiB by u32 MatRef.off: 90 slots on 8 GiB (`INF_QWEN4_CACHE_SLOTS`
  override); 90 vs 64 slots neutral over 48 gen (42.5 vs 42.6 ms); MoE ~20 ms
  is ~570 small GEMV launches -> batched expert GEMV next.
- Qwen4-35B-A3B re-verified: ids `[11751,13,561,6511,314,9338,369,11751]`,
  logits 17.591295 / 16.203796 / 16.121712 **exact**; prompt 169.7 ms,
  321.2 ms for 8 gen = 45.9 ms/step.
'''
    return s

rw('docs/QWEN4_ORACLE.md', oracle)

for path, txt in [
    ('docs/REQUIREMENTS.md', '''

**Round 101 (Q4_K 256-WG + Qwen4 GDN transpose + adaptive cache; M6 2.105).** Q4_K r4 256-thread WG (8 waves x 4 rows = 32 rows/WG, bit-identical): bench 0.678 -> 0.619 ms/gemv, 110.3 -> 121.1 GB/s (+9.8%); wk 0.127 -> 0.094 ms. Q5_K 2/4-row negative (ffn 0.887 -> 1.003/1.280 ms, head 8.45 -> 9.02/12.58 ms; reverted; 1-row 102.5-103.5 ffn / 109.5-111.1 head GB/s). Bench additions: Q8_0 12288x2048 132.5 GB/s; Q6_K 2048x4096 64.7; IQ4_XS 12288x2048 68.9; BF16 2048x2048 30.9. Muse r98b_verify all: short16 221.3 ms/step (CPU 410.3 -> 1.85x), 24-gen 221.0, p2 226.9, lookup 14/14 2934.3 ms, DFlash k14 14/14 2034.5 ms; ids exact. Qwen4: GDN state transposed coalesced `[layer][hv][i][j]` in q35_delta/q35_delta_ck/q35_delta_restore (bit-identical; qwen4exp test compares transposed) -> GDN 25.0 -> ~13.0 ms, decode 57.1 -> 45.6 ms (8 gen; 48-gen 42.5 ms), prompt 225 -> 169 ms; ids/logits exact. Adaptive expert cache: slots from VK_EXT_memory_budget (free - 512 MiB), cap <4 GiB u32 offset -> 90 slots/8 GiB, INF_QWEN4_CACHE_SLOTS override, upload_bytes_at table-only; 90 vs 64 neutral over 48 gen (42.5 vs 42.6 ms) -> MoE ~20 ms = ~570 small GEMV launches/token -> batched expert GEMV next. Tests: engine 45 + 10 ignored, gguf 7, model 1, serve 6, tokenizer 2. `tools/ref/round101_handoff.md`.
'''),
    ('docs/IMPLEMENTATION_PLAN.md', '''

**Round 101 (Q4_K 256-WG + Qwen4 GDN transpose + adaptive cache; M6 2.105).** `shaders/gemv_q4_k_r4.comp` 256-WG + `dispatch_gemv` grid; `shaders/q35_delta.comp`/`q35_delta_ck.comp`/`q35_delta_restore.comp` transposed state; `qwen4exp.rs` GDN state compare test; `qwen4_gpu.rs` adaptive `cache_slots` (VK_EXT_memory_budget, 4 GiB u32 cap, INF_QWEN4_CACHE_SLOTS, alloc fallback, table-only upload); `lib.rs` `upload_bytes_at`; `muse_gpu.rs` bench cases. Bench Q4_K 110.3 -> 121.1 GB/s; Qwen4 57.1 -> 45.6 ms, prompt 225 -> 169 ms, ids/logits exact; Muse short 221.3 ms, 1.85x CPU, ids exact.
'''),
    ('docs/m6_validation.txt', '''

Round 101 (Q4_K 256-thread WG + Q5_K 2/4-row negative + Qwen4 GDN transpose + adaptive cache; M6 2.105)
- Q4_K r4 256-thread WG (8 waves x 4 rows = 32 rows/WG; grid ceil(out/32));
  bit-identical. Bench N=200 same window: Q4_K ffn gate/up 0.678 -> 0.619
  ms/gemv, 110.3 -> 121.1 GB/s (+9.8%); Q4_K wk 256x6656 0.127 -> 0.094 ms.
- Q5_K 2/4-row experiments (reverted): 4-row/256WG ffn 1.280 ms/71.4 GB/s,
  head 12.58 ms/73.5; 4-row/local32 1.315/69.5, head 14.60/63.3; 2-row/256WG
  1.003/91.1, head 9.02/102.5; 1-row 0.883-0.891/102.5-103.5, head 8.35-8.44/
  109.5-111.1 (VGPR/spill; x re-read L1-hidden on this card).
- Bench additions (N=150): Q8_0 12288x2048 0.202 ms/132.5 GB/s; Q8_0 4096x2048
  0.117/76.1; BF16 2048x2048 0.272/30.9; Q6_K 2048x4096 0.106/64.7; Q6_K
  2048x2048 0.114/30.2; IQ4_XS 12288x2048 0.194/68.9; IQ4_XS 2048x4096
  0.116/38.5.
- Muse r98b_verify all after Q4_K change: short16 221.3 ms/step (CPU 410.3 ->
  1.85x), 24-gen 221.0, p2 226.9; ids exact; lookup 14/14 2934.3 ms; DFlash
  k14 14/14 2034.5 ms.
- Qwen4 GDN state transposed [layer][hv][i][j] (q35_delta/q35_delta_ck/
  q35_delta_restore; checkpoint stays [hv][i/4][j][4]; same per-thread order):
  INF_QWEN4_PROF gdn 25.0 -> ~13.0 ms; non-prof 8-gen decode 57.1 -> 45.6 ms
  (prompt 224.9 -> 169.7 ms); 48-gen 42.5 ms/step; ids
  [11751,13,561,6511,314,9338,369,11751], logits 17.591295/16.203796/16.121712
  exact. qwen4exp GPU-vs-CPU GDN test updated to compare transposed state
  (cpu[hv][j][i] == gpu[hv][i][j]) and passes.
- Adaptive Qwen4 expert cache: slots from VK_EXT_memory_budget (free - 512 MiB
  reserve), capped so cache data < 4 GiB (u32 MatRef.off: 109-slot auto wrapped
  offsets -> NaN; 4.8 GiB full staging upload failed), table-only upload via
  `upload_bytes_at`, INF_QWEN4_CACHE_SLOTS override, alloc fallback halves
  slots. 8 GiB auto = 90 slots (4060 MiB, ready 7.5 s). 90 vs 64 slots over
  48 gen: 42.5 vs 42.6 ms -> expert DMA not the bottleneck; MoE ~20 ms/token =
  ~570 small GEMV launches (30 layers x 19; ~35 us each) -> batched expert
  GEMV next (grid z=8 + per-expert weight offsets).
- Tests: cargo test --release --workspace green: engine 45 passed + 10 ignored,
  gguf 7, model 1, serve 6, tokenizer 2. qwen35 ck/restore updated consistently
  but not live-run (no Qwen35 model locally); Qwen4 exercises q35_delta.
'''),
]:
    with open(path, 'a', encoding='utf-8', newline='') as f:
        f.write(txt)

p = r'S:\work\inf\crates\inferdna2-engine\src\capabilities.rs'
s = open(p, encoding='utf-8').read()
old = 'short 225.7 ms/step, 1.82x CPU); see docs/MUSE_LAYER_OFFLOAD.md" },'
new = 'short 225.7 ms/step, 1.82x CPU); round 101 Q4_K r4 256-WG (bit-identical; 110.3->121.1 GB/s), Q5_K 2/4-row regressed (reverted), Qwen4 GDN state transposed coalesced (25->13 ms; decode 57.1->45.6 ms) + adaptive 90-slot cache; see docs/MUSE_LAYER_OFFLOAD.md" },'
assert old in s
s = s.replace(old, new, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)
print('r101 docs updated')
