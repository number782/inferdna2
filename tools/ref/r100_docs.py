# Round 100 docs: research-derived IQ3_XXS SoA repack + 256-thread WG kernels

def rw(p, fn):
    s = open(p, encoding='utf-8').read()
    out = fn(s)
    assert out != s, f'no change in {p}'
    open(p, 'w', encoding='utf-8', newline='').write(out)

def rep(s, old, new, path=''):
    assert old in s, f'{path}: anchor not found: {old[:70]!r}'
    return s.replace(old, new, 1)

def muse(s):
    s = rep(s, '# Muse-Glimmer-1.5-30B layer offload (rounds 95-99)',
            '# Muse-Glimmer-1.5-30B layer offload (rounds 95-100)', 'MUSE')
    s = rep(s, 'host path & metric tuning (round 98), ring wrap + delta KV sync (round 99)**.',
            'host path & metric tuning (round 98), ring wrap + delta KV sync (round 99), research IQ3_XXS SoA + 256-thread-WG kernels (round 100)**.', 'MUSE')
    s = rep(s, 'and uploads only the accepted draft rows when speculating at long ctx. Details\nin the round-96..99 sections below.',
            'and uploads only the accepted draft rows when speculating at long ctx. Round 100\napplies the `llm.asm`-informed IQ3_XXS SoA repack + 256-thread workgroup layout\n(bit-identical; now at the 126 GB/s copy ceiling of this 6600M). Details in the\nround-96..100 sections below.', 'MUSE')
    add = '''## Round 100: research-derived IQ3_XXS SoA + 256-thread WG kernels (`llm.asm`)

**What the research said.** `r99_research_llm_asm.md` (desktop RX 6600 at
197-218 GB/s): zero-size IQ3_XXS SoA repack (same 98 B per 256-value block,
q3/aux dword-aligned), rows/wave inside 256-thread workgroups with the LDS
tables loaded once per WG, plus Q5_K/Q4_K factored terminals. Round 98's
IQ3_XXS kernel was at 105-112 GB/s on this 6600M.

**Implemented.**
- `repack_iq3xxs_soa` in `muse_gpu.rs`: at Muse layer load each IQ3_XXS row is
  repacked in place to `[d: 2*nb][qs: 64*nb][gas: 32*nb]` (same bytes; even
  `nb` for every Muse shape - 26/78/16 blocks - keeps qs/gas/aux 4-aligned).
  `wk`/`wv` are Q4_K and stay raw; only IQ3_XXS matrices (wq/wgate/wo/ffn_*)
  are repacked. Odd-`nb` shapes return an error rather than mis-read.
- `shaders/gemv_iq3_soa.comp`: 256-thread WG = 8 wave32 subgroups, 2 rows per
  wave sharing the 8-vec4 x slice (16 rows/WG), LDS tables loaded once/WG;
  per 32-weight group 8 q3 index bytes = two u32 loads and aux = one u32 load
  instead of 12 byte-word loads. Each 32-weight group accumulates a local pair
  `p0/p1` (same expression order as `gemv_iq`'s pair helper), then adds to the
  row totals; **bit-identical** to the generic kernel. New ignored test
  `muse_iq3_soa_matches_generic`: 0 diff on in_dim 6656/19968/4096/1024.
- `shaders/gemv_iq.comp`: the generic IQ kernel moved to 256-thread WGs too
  (8 waves; 16 rows/WG pair path, 8 rows/WG single-row path/small in_dim),
  tables loaded once/WG; grid rules updated in `dispatch_gemv` (Qwen4,
  qwen35moe etc. use it; Qwen4 re-verified exact below).
- `muse_gemv_bench`: `INF_MUSE_GPU_BENCH_SOA=1` repacks the IQ3_XXS bench rows
  and times `gemv_iq3_soa` (rerun after the RX 6600 XT swap).

**Results (same quiet window, current 6600M, default 31+GPU head).**
- Microbench (`muse_gemv_bench`, N=200; generic vs SoA in the same window):
  - IQ3_XXS gate/up 19968x6656: 0.467 -> **0.407 ms/gemv**, 109.0 -> **124.9 GB/s** (+14.6%)
  - IQ3_XXS down 6656x19968: 0.509 -> **0.404 ms/gemv**, 100.0 -> **126.0 GB/s** (+26.0%)
  - IQ3_XXS wq 4096x6656: 0.161 -> **0.146 ms/gemv**, 64.7 -> 71.6 GB/s (+10.6%)
  - Q4_K gate/up 0.680 ms / 109.9 GB/s; Q5_K gate/up 0.891 ms / 102.5 GB/s;
    Q5_K head 8.446 ms / 109.5 GB/s (unchanged kernels).
  - `m0` device-local copy reference: **125.77 GB/s** (read+write) -> the
    IQ3_XXS read path now sits at the copy ceiling on this card (the earlier
    105-112 floor was load/shift pressure, not purely DRAM).
- End-to-end (`r98b_verify.py all` window; previous round-98/99 values in parens):
  - short16 **225.7 ms/step** (238.5-241.4), ids exact; CPU-only 410.6 -> **1.82x**
  - 24-gen **222.8 ms/step** (236.9-241.0), ids exact
  - p2 16-gen **231.2 ms/step** (238.8-240.6), ids exact
  - p2 prompt-lookup 14/14 2957 ms; DFlash k14 14/14 2050 ms (prior best 2009)
  - stage profile short: qkv 30-34, attn 16-19, **ffn 155-180** (was 170-193),
    head 11 -> the gain is almost entirely GPU FFN (-13 ms of the ~240 ms step).
  - 220-token p2 x4: prompt 12.04 s; steps 224.8 / 231.4 / 236.6 ms
    (231.3 avg vs ~412 CPU), vs 227-250 before.
- Qwen4 (generic IQ 256-WG change): ids `[11751,13,561,6511,314,9338,369,11751]`
  and logits 17.591295 / 16.203796 / 16.121712 **exact**; prompt 227.7 ms,
  decode **57.1 ms/step** (399.8 ms for 8 gen; prior 60.0).
- Workspace tests green: engine **45 passed + 10 ignored** (new
  `muse_iq3_soa_matches_generic`), gguf 7, model 1, serve 6, tokenizer 2.

**Still on the table from the research reports.** Q5_K head (109.5 GB/s,
8.45 ms; 4-row/wave + factored terminal, target ~126 here / ~200 on the XT),
Q4_K (109.9 GB/s; 256-WG/factored), split-head `muse_attn`, fused
gate+up+SwiGLU, GPU batched prefill/verify (biggest remaining item: CPU prefill
is 15.8-18 tok/s), CPU spin-barrier pool, Qwen4 DLD/FR-Spec/MTP (aidevgen/ds4).
On the RX 6600 XT, SoA already removed load/shift pressure; rerun
`INF_MUSE_GPU_BENCH_SOA=1` and try 4 rows/wave (2 rows/wave saturates the 6600M).
Expected XT ffn: (0.404*2 + 0.407)*31 = 37.7 ms at 126 GB/s -> ~21-24 ms at
200-220 GB/s.

'''
    s = rep(s, '## What is not done / next steps', add + '## What is not done / next steps', 'MUSE')
    # fix duplicate sentence + update item 3
    s = rep(s, '3. **KV sync after long-context spec / snapshots**: round 99 delta sync uploads only accepted draft rows after verify (post-verify steps 272-290 ms vs 328 first step at 2160 tokens); a full sync is ~53 ms at 2160 tokens (~20-24 ms\n   at 1k, ~53 ms at 2160) and snapshot/restore still pays it once; device-side\n   copy/rollback (or GPU verify) would remove it. A device-side copy/rollback (or GPU verify) would remove it.',
            '3. **KV sync after long-context spec / snapshots**: round 99 delta sync uploads only accepted draft rows after verify (post-verify steps 272-290 ms vs 328 first step at 2160 tokens); a full sync is ~20-24 ms at 1k and ~53 ms at 2160 tokens, and snapshot/restore still pays it once; device-side copy/rollback (or GPU verify) would remove it.', 'MUSE')
    old4 = s[s.index('4. **GPU kernel layout**'):s.index('5. **CPU layers**')]
    new4 = '''4. **GPU kernel layout**: round 100 applied the llm.asm IQ3_XXS SoA repack +
   256-thread WG: gate/up 109.0 -> 124.9 GB/s, down 100.0 -> 126.0 GB/s, at the
   125.8 GB/s device-local copy ceiling of this 6600M (the old 105-112 floor was
   load/shift pressure, not only DRAM). Remaining headroom here: Q5_K head
   8.45 ms @109.5 GB/s (4-row/wave + factored terminal; target ~126 current /
   ~200 XT), Q4_K 109.9 GB/s (256-WG/factored), wq 64-72 GB/s (small matrix
   overhead). After the RX 6600 XT swap rerun `INF_MUSE_GPU_BENCH_SOA=1` and
   test 4 rows/wave + fused gate+up+SwiGLU (2 rows/wave + SoA already saturates
   the 6600M); `VK_KHR_shader_integer_dot_product` is enabled (`llm.asm` does
   not use it either).
'''
    s = s.replace(old4, new4, 1)
    s = rep(s, '6. **Qwen4 / other engines**: unchanged this round; research reports',
            '6. **Qwen4 / other engines**: Qwen4 re-verified after the generic IQ 256-WG change (ids/logits exact; 57.1 ms/step vs 60.0); research reports', 'MUSE')
    return s

rw('docs/MUSE_LAYER_OFFLOAD.md', muse)

def m6(s):
    old_status = 'Status: **round 99 done: SWA ring wrap live-verified at ~2160 tokens + incremental KV sync for long-context speculation.**'
    assert old_status in s
    new_status = '''Status: **round 100 done: research-derived IQ3_XXS SoA repack + 256-thread WG kernels (`llm.asm`).** Muse GPU IQ3_XXS weights are repacked in place at layer load to `[d: 2*nb][qs: 64*nb][gas: 32*nb]` (same 98 B/256-block, even nb=26/78/16 -> qs/gas/aux 4-aligned) and read by `gemv_iq3_soa.comp`: 256-thread WG = 8 waves, 2 rows/wave sharing x (16 rows/WG), tables once/WG, per 32-weight group 2 u32 q3 loads + 1 u32 aux load instead of 12 byte-word loads, per-group local pair sum -> **bit-identical** (ignored test `muse_iq3_soa_matches_generic`: 0 diff on 6656/19968/4096/1024). Generic `gemv_iq.comp` also moved to 256-thread WG (grid updated in `dispatch_gemv`). `muse_gemv_bench` gains `INF_MUSE_GPU_BENCH_SOA=1`. Same-window bench (N=200): gate/up 0.467 -> 0.407 ms, 109.0 -> 124.9 GB/s (+14.6%); down 0.509 -> 0.404 ms, 100.0 -> 126.0 GB/s (+26.0%); wq 0.161 -> 0.146 ms (64.7 -> 71.6 GB/s); m0 copy ceiling 125.77 GB/s -> IQ3_XXS read now at the copy ceiling. End-to-end default 31+GPU head: short16 **225.7 ms/step** (was 238.5-241.4), 24-gen **222.8**, p2 **231.2**; ids exact; CPU 410.6 -> 1.82x short; 220 tokens 224.8/231.4/236.6 (prompt 12.04 s); lookup 14/14 2957 ms, DFlash 14/14 2050 ms; ffn stage 155-180 (was 170-193). Qwen4 re-verified exact (ids [11751,13,561,6511,314,9338,369,11751], logits 17.591295/16.203796/16.121712; 57.1 ms/step vs 60.0). Tests: engine **45 passed + 10 ignored**, gguf 7, model 1, serve 6, tokenizer 2. **round 99 done: SWA ring wrap live-verified at ~2160 tokens + incremental KV sync for long-context speculation.**'''
    s = s.replace(old_status, new_status, 1)
    old = '- Round 99: SWA ring wrap live-verified at ~2160 tokens + incremental KV sync for long-context speculation.'
    assert old in s
    bullet = '''- Round 100: research-derived IQ3_XXS SoA repack + 256-thread WG kernels (`llm.asm`); GPU IQ3_XXS read reaches the 126 GB/s copy ceiling.
  - `repack_iq3xxs_soa` (Muse `load_layer`): each IQ3_XXS row -> `[d: 2*nb][qs: 64*nb][gas: 32*nb]` in place (same bytes; nb 26/78/16 even -> 4-aligned; wk/wv Q4_K untouched; odd nb errors).
  - `gemv_iq3_soa.comp`: 256-thread WG (8 waves), 2 rows/wave sharing 8 vec4 x (16 rows/WG), LDS tables once/WG; 8 q3 index bytes = 2 u32 loads, aux = 1 u32 load (12 byte-word loads before); local `p0/p1` per 32-weight group matches generic sum grouping -> bit-identical; new ignored test `muse_iq3_soa_matches_generic` (0 diff in_dim 6656/19968/4096/1024).
  - `gemv_iq.comp` generic IQ kernel also 256-thread WG: 8 waves; pair path 16 rows/WG, single-row 8 rows/WG; `dispatch_gemv` grids updated (unit `total = out_dim.div_ceil(16)` for small/pair, `div_ceil(8)` for single-row).
  - `muse_gemv_bench` `INF_MUSE_GPU_BENCH_SOA=1` (repack + SoA kernel).
  - Same-window bench N=200 generic -> SoA: gate/up 0.467 -> 0.407 ms (109.0 -> 124.9 GB/s, +14.6%); down 0.509 -> 0.404 ms (100.0 -> 126.0, +26.0%); wq 0.161 -> 0.146 ms (64.7 -> 71.6). Q4_K 0.680/109.9, Q5_K gate/up 0.891/102.5, Q5_K head 8.446/109.5 unchanged. m0 copy 125.77 GB/s -> IQ3_XXS at ceiling (old 105-112 was load/shift bound).
  - End-to-end default 31+GPU head (`r98b_verify all`): short16 225.7 ms/step (CPU 410.6 -> 1.82x, ids exact); 24-gen 222.8 exact; p2 231.2 exact; p2 lookup 14/14 2957 ms; DFlash k14 14/14 2050 ms; 220 tokens prompt 12.04 s, steps 224.8/231.4/236.6 (231.3 avg); short prof qkv 30-34, attn 16-19, ffn 155-180 (was 170-193), head 11.
  - Qwen4 after generic IQ 256-WG: ids [11751,13,561,6511,314,9338,369,11751], logits 17.591295/16.203796/16.121712 exact; prompt 227.7 ms, decode 57.1 ms/step (399.8 ms/8 gen; prior 60.0).
  - Tests: cargo test --release --workspace green: engine 45 passed + 10 ignored, gguf 7, model 1, serve 6, tokenizer 2.
  - Not yet from research: Q5_K head 4-row/factored (8.45 ms, 109.5 GB/s), Q4_K 256-WG/factored (109.9), split-head muse_attn, fused gate+up+SwiGLU, GPU batched prefill/verify (CPU prefill 15.8-18 tok/s), CPU spin pool, Qwen4 DLD/FR-Spec/MTP.
- Round 99: SWA ring wrap live-verified at ~2160 tokens + incremental KV sync for long-context speculation.'''
    s = s.replace(old, bullet, 1)
    old = '\n## 3. Results (same measurement window; GW2 sharing the GPU)'
    sec = '''
### 2.104 Round 100: research-derived IQ3_XXS SoA repack + 256-thread WG kernels (`llm.asm`)

**What.** Round 98's IQ3_XXS kernel ran at 105-112 GB/s on this 6600M while
`r99_research_llm_asm.md` reported 197-218 GB/s on a desktop RX 6600 with a
zero-size SoA repack + 256-thread WGs. Applied to Muse GPU layers:
- `repack_iq3xxs_soa` (`muse_gpu.rs`): in-place row repack to
  `[d: 2*nb][qs: 64*nb][gas: 32*nb]` (same 98 B per 256-block; Muse nb 26/78/16
  even keeps qs/gas/aux 4-aligned; Q4_K wk/wv untouched; odd nb errors).
- `gemv_iq3_soa.comp`: 256-thread WG = 8 wave32 subgroups, 2 rows/wave sharing
  the x slice (16 rows/WG), LDS tables once/WG; per 32-weight group the 8 q3
  index bytes are two u32 loads and aux one u32 load (was 12 byte-word loads).
  Local `p0/p1` per 32-weight group then row add -> bit-identical to generic.
- New ignored test `muse_iq3_soa_matches_generic` (0 diff on in_dim
  6656/19968/4096/1024); `muse_gemv_bench` `INF_MUSE_GPU_BENCH_SOA=1`.
- Generic `gemv_iq.comp` also moved to 256-thread WGs (8 waves; 16 rows/WG pair,
  8 rows/WG single) with tables once/WG; `dispatch_gemv` grid rules updated;
  Qwen4/qwen35moe share it and Qwen4 was re-verified below.

**Bench (N=200, same window).** generic -> SoA: IQ3_XXS gate/up 0.467 ->
**0.407 ms/gemv**, 109.0 -> **124.9 GB/s** (+14.6%); down 0.509 -> **0.404 ms**,
100.0 -> **126.0 GB/s** (+26.0%); wq 0.161 -> 0.146 ms (64.7 -> 71.6 GB/s).
Unchanged: Q4_K 0.680 ms/109.9, Q5_K gate/up 0.891/102.5, Q5_K head
8.446 ms/109.5. `m0` device-local copy = 125.77 GB/s -> IQ3_XXS read sits at
the copy ceiling of this card (the old ~105-112 floor was load/shift bound).

**End-to-end (default 31+GPU head).** short16 **225.7 ms/step** (was
238.5-241.4; CPU-only 410.6 -> 1.82x), 24-gen **222.8** (was 236.9-241.0), p2
**231.2** (was 238.8-240.6), all ids exact. 220 tokens: prompt 12.04 s, steps
224.8/231.4/236.6 (231.3 avg). p2 lookup 14/14 2957 ms; DFlash k14 14/14
2050 ms. Stage profile short: qkv 30-34, attn 16-19, **ffn 155-180** (was
170-193), head 11. Qwen4: ids `[11751,13,561,6511,314,9338,369,11751]` and
logits 17.591295/16.203796/16.121712 exact; prompt 227.7 ms, decode
**57.1 ms/step** (was 60.0). Tests green: engine **45 passed + 10 ignored**,
gguf 7, model 1, serve 6, tokenizer 2. Still queued: Q5_K head 4-row/factored,
Q4_K 256-WG/factored, split-head `muse_attn`, fused gate+up+SwiGLU, GPU batched
prefill/verify, CPU spin pool, Qwen4 DLD/FR-Spec/MTP.

## 3. Results (same measurement window; GW2 sharing the GPU)'''
    s = rep(s, old, sec, 'M6')
    return s

rw('docs/M6_RESULTS.md', m6)

def readme(s):
    s = rep(s, 'rounds 1–68 done + rounds 70-99 Muse-Glimmer', 'rounds 1–68 done + rounds 70-100 Muse-Glimmer', 'README')
    s = rep(s, '**Muse-Glimmer-1.5-30B text decoder + vision + DFlash2 speculation + tiled prompt GEMM (rounds 70-99, CPU backend + Vulkan layer offload + GPU attention/KV + ring/delta KV).**',
            '**Muse-Glimmer-1.5-30B text decoder + vision + DFlash2 speculation + tiled prompt GEMM (rounds 70-100, CPU backend + Vulkan layer offload + GPU attention/KV + ring/delta KV + SoA IQ3_XXS).**', 'README')
    s = rep(s, '- **Layer offload (rounds 95-99)**:', '- **Layer offload (rounds 95-100)**:', 'README')
    s = rep(s, '  `r99_research_ds4.md`. M6 §2.103.\n\n- `inferdna2-model`',
            '''  `r99_research_ds4.md`. M6 §2.103. Round 100 applies the `llm.asm` IQ3_XXS
  SoA repack + 256-thread-WG layout: IQ3_XXS weights are repacked in place
  (`[d][qs][gas]`, same bytes, even nb 26/78/16) at layer load; per 32-weight
  group 2 u32 q3 loads + 1 u32 aux load replace 12 byte-word loads; 8 waves/WG
  load LDS tables once; bit-identical (ignored test `muse_iq3_soa_matches_generic`).
  Bench (N=200, generic -> SoA): gate/up 0.467 -> **0.407 ms** (109.0 ->
  **124.9 GB/s**), down 0.509 -> **0.404 ms** (100.0 -> **126.0 GB/s**), wq
  0.161 -> 0.146 ms; `m0` copy ceiling 125.77 GB/s -> IQ3_XXS read now at the
  ceiling (was load/shift bound, not only DRAM). Generic `gemv_iq` also moved
  to 256-thread WG (grid updated; Qwen4 re-verified ids/logits exact, 57.1
  ms/step vs 60.0). End-to-end default: short16 **225.7 ms/step** (was 238.5-
  241.4; CPU 410.6 -> 1.82x), 24-gen **222.8**, p2 **231.2**, ids exact; 220
  tokens 224.8/231.4/236.6 (prompt 12.04 s); lookup 14/14 2957 ms; DFlash k14
  14/14 2050 ms; short ffn stage 155-180 (was 170-193). Still researched but
  not yet applied: Q5_K head 4-row/factored (8.45 ms, 109.5 GB/s), Q4_K
  256-WG/factored (109.9), split-head `muse_attn`, fused gate+up+SwiGLU, GPU
  batched prefill/verify (CPU prefill 15.8-18 tok/s), CPU spin pool, Qwen4
  DLD/FR-Spec/MTP. Swap: SoA removes load/shift pressure; on the XT rerun
  `INF_MUSE_GPU_BENCH_SOA=1` and test 4 rows/wave. `muse_gemv_bench`
  `INF_MUSE_GPU_BENCH_SOA=1`. M6 §2.104.

- `inferdna2-model`''', 'README')
    s = rep(s, 'M6 sections 2.74-2.103', 'M6 sections 2.74-2.104', 'README')
    old = 'Round 99 (Muse ring wrap + delta KV sync): ~2160-token p2 x40 prompt at ctx'
    assert old in s
    s = s.replace(old, '''Round 100 (research-derived IQ3_XXS SoA + 256-thread WG, `llm.asm`): Muse
IQ3_XXS rows repacked in place to `[d][qs][gas]` (same bytes), `gemv_iq3_soa`
256-thread WG (8 waves, 2 rows/wave sharing x, tables once/WG, 2 u32 q3 + 1 u32
aux loads per 32 weights; bit-identical, ignored test `muse_iq3_soa_matches_generic`);
generic `gemv_iq` also 256-WG (grid updated). Bench N=200 generic -> SoA:
gate/up 0.467 -> 0.407 ms (109.0 -> 124.9 GB/s), down 0.509 -> 0.404 ms (100.0
-> 126.0 GB/s), wq 0.161 -> 0.146; m0 copy 125.77 GB/s -> IQ3_XXS read at
ceiling. Default 31+GPU head: short16 225.7 ms/step (CPU 410.6, 1.82x; ids
exact), 24-gen 222.8, p2 231.2; 220 tokens prompt 12.04 s, steps
224.8/231.4/236.6; lookup 14/14 2957 ms; DFlash k14 14/14 2050 ms; ffn 155-180
(was 170-193). Qwen4 re-verified exact after generic IQ 256-WG: ids/logits
unchanged, 57.1 ms/step vs 60.0. Tests: engine 45 + 10 ignored, gguf 7, model 1,
serve 6, tokenizer 2. Swap: rerun `INF_MUSE_GPU_BENCH_SOA=1`, test 4 rows/wave.
M6 §2.104, `round100_handoff.md`.

Round 99 (Muse ring wrap + delta KV sync): ~2160-token p2 x40 prompt at ctx''', 1)
    old = '- **Muse ring wrap + delta KV sync (round 99)**: ~2160-token p2 x40 at ctx'
    assert old in s
    s = s.replace(old, '''- **Muse SoA IQ3_XXS + 256-thread WG (round 100)**: research-derived
  (`llm.asm`) zero-size IQ3_XXS SoA repack + 256-thread WG; generic IQ kernel
  also 256-WG. Bit-identical ignored test `muse_iq3_soa_matches_generic`; bench
  gate/up 109.0 -> 124.9 GB/s, down 100.0 -> 126.0 GB/s (=125.77 copy ceiling);
  short16 225.7 ms/step (CPU 410.6, 1.82x; ids exact), 24-gen 222.8, p2 231.2;
  Qwen4 exact 57.1 ms/step. `docs/MUSE_LAYER_OFFLOAD.md`, M6 §2.104 /
  `tools/ref/round100_handoff.md`.

- **Muse ring wrap + delta KV sync (round 99)**: ~2160-token p2 x40 at ctx''', 1)
    s = rep(s, '`docs/MUSE_LAYER_OFFLOAD.md`, M6 §2.103 / `tools/ref/round99_handoff.md`.',
            '`docs/MUSE_LAYER_OFFLOAD.md`, M6 §2.104 / `tools/ref/round100_handoff.md`.', 'README')
    return s

rw('README.md', readme)

def stretch(s):
    s = rep(s, '# Stretch objective status (rounds 1-99)', '# Stretch objective status (rounds 1-100)', 'STRETCH')
    s = rep(s, 'M6_RESULTS 2.29-2.103', 'M6_RESULTS 2.29-2.104', 'STRETCH')
    s = rep(s, '## 7. Muse-Glimmer-1.5-30B text decoder + vision + DFlash2 + tiled prompt GEMM + prompt-lookup speculation + Vulkan layer offload + GPU attention/KV + batched/ring/delta KV sync (rounds 70-99; CPU backend + Vulkan layer offload + GPU attention/KV)',
            '## 7. Muse-Glimmer-1.5-30B text decoder + vision + DFlash2 + tiled prompt GEMM + prompt-lookup speculation + Vulkan layer offload + GPU attention/KV + batched/ring/delta KV sync + SoA IQ3_XXS (rounds 70-100; CPU backend + Vulkan layer offload + GPU attention/KV)', 'STRETCH')
    s = rep(s, '| Layer offload (rounds 95-99) |', '| Layer offload (rounds 95-100) |', 'STRETCH')
    s = rep(s, 'M6 2.102/2.103. |', '''M6 2.102/2.103/2.104. Round 100: research-derived IQ3_XXS SoA repack + 256-thread WG (`llm.asm`): bit-identical ignored test `muse_iq3_soa_matches_generic`; generic `gemv_iq` also 256-WG (Qwen4 ids/logits exact, 57.1 ms/step vs 60.0); bench N=200 gate/up 0.467 -> 0.407 ms (109.0 -> 124.9 GB/s), down 0.509 -> 0.404 ms (100.0 -> 126.0 GB/s) at 125.77 GB/s copy ceiling; default short16 225.7 ms/step (CPU 410.6, 1.82x; ids exact), 24-gen 222.8, p2 231.2; 220 tokens 224.8/231.4/236.6 (prompt 12.04 s); lookup 14/14 2957 ms; DFlash 14/14 2050 ms; ffn 155-180 (was 170-193). Still queued: Q5_K head 4-row/factored, Q4_K 256-WG, split-head muse_attn, GPU batched prefill/verify, CPU spin pool, Qwen4 DLD/MTP. |''', 'STRETCH')
    s = rep(s, '`cargo test --release --workspace` (round 95): **engine 43 + 7 ignored**',
            '`cargo test --release --workspace` (round 100): **engine 45 + 10 ignored**', 'STRETCH')
    s = rep(s, 'Docs: README rounds 1-68 + 70-81, M6_RESULTS 2.29-2.103 (+3 tables)',
            'Docs: README rounds 1-68 + 70-100, M6_RESULTS 2.29-2.104 (+3 tables)', 'STRETCH')
    s = rep(s, '`docs/MUSE_LAYER_OFFLOAD.md`, research reports `r99_research_llm_asm.md` / `r99_research_aidevgen.md` / `r99_research_ds4.md` / `r99_research_prior_art.md`, per-round handoffs `tools/ref/round98_handoff.md`, `round99_handoff.md`, `round*_handoff.md`',
            '`docs/MUSE_LAYER_OFFLOAD.md`, research reports `r99_research_llm_asm.md` / `r99_research_aidevgen.md` / `r99_research_ds4.md` / `r99_research_prior_art.md`, per-round handoffs `tools/ref/round98_handoff.md`, `round99_handoff.md`, `round100_handoff.md`, `round*_handoff.md`', 'STRETCH')
    return s

rw('docs/STRETCH_STATUS.md', stretch)

def arch(s):
    s = s.rstrip() + '''

- **ADR-37 — Research-derived IQ3_XXS SoA repack + 256-thread WG kernels
  (round 100).** Follow-up to ADR-36 and `r99_research_llm_asm.md`.
  - Round 98's IQ3_XXS kernel read 105-112 GB/s on this 6600M; `m0` shows the
    device-local copy ceiling is 125.77 GB/s, so the gap was kernel load/shift
    pressure. Applied the llm.asm layout:
    - `repack_iq3xxs_soa` at Muse layer load: row -> `[d: 2*nb][qs: 64*nb]
      [gas: 32*nb]` in place (same 98 B per 256-block; even nb 26/78/16 keeps
      qs/gas/aux 4-aligned). Q4_K wk/wv untouched; odd nb errors.
    - `gemv_iq3_soa.comp`: 256-thread WG = 8 wave32 subgroups, 2 rows/wave
      sharing the 8-vec4 x slice (16 rows/WG), LDS tables once/WG, 8 q3 index
      bytes = 2 u32 loads + aux 1 u32 load (was 12 byte-word loads), local
      `p0/p1` per 32-weight group then row add -> bit-identical.
    - Generic `gemv_iq.comp` also 256-thread WG (8 waves; 16 rows/WG pair,
      8 rows/WG single) with tables once/WG; `dispatch_gemv` grids updated.
    - New ignored test `muse_iq3_soa_matches_generic` (0 diff in_dim
      6656/19968/4096/1024); `muse_gemv_bench` `INF_MUSE_GPU_BENCH_SOA=1`.
  - Bench N=200 same window: gate/up 0.467 -> 0.407 ms (109.0 -> 124.9 GB/s),
    down 0.509 -> 0.404 ms (100.0 -> 126.0 GB/s), wq 0.161 -> 0.146 ms
    (64.7 -> 71.6). IQ3_XXS read now at the 125.77 GB/s copy ceiling.
  - End-to-end default: short16 225.7 ms/step (was 238.5-241.4; CPU 410.6 ->
    1.82x; ids exact), 24-gen 222.8, p2 231.2, 220 tokens 224.8/231.4/236.6
    (prompt 12.04 s), lookup 14/14 2957 ms, DFlash 14/14 2050 ms; short ffn
    stage 155-180 (was 170-193). Qwen4 re-verified after generic IQ 256-WG:
    ids/logits exact, 57.1 ms/step (was 60.0). Tests: engine 45 + 10 ignored.
  - Remaining research items: Q5_K head 4-row/factored (8.45 ms @109.5), Q4_K
    256-WG/factored (109.9), split-head `muse_attn`, fused gate+up+SwiGLU, GPU
    batched prefill/verify, CPU spin pool, Qwen4 DLD/FR-Spec/MTP. On the RX 6600
    XT rerun `INF_MUSE_GPU_BENCH_SOA=1`, test 4 rows/wave + fused gate+up.
'''
    return s

rw('docs/ARCHITECTURE.md', arch)

def ef(s):
    s = rep(s, '## 4b. Example: muse-glimmer (rounds 70-99, CPU backend + Vulkan layer offload + GPU attention/KV + ring/delta KV sync)',
            '## 4b. Example: muse-glimmer (rounds 70-100, CPU backend + Vulkan layer offload + GPU attention/KV + ring/delta KV sync + SoA IQ3_XXS)', 'ENGINE_FLOW')
    old = '  `docs/MUSE_LAYER_OFFLOAD.md`; M6 2.103 / `round99_handoff.md`.'
    assert old in s
    s = s.replace(old, old + '''
- Round 100 Muse research-derived IQ3_XXS SoA + 256-thread WG (`llm.asm`):
  `repack_iq3xxs_soa` repacks IQ3_XXS rows in place to `[d][qs][gas]` (same
  98 B/block, even nb 26/78/16); `gemv_iq3_soa` 256-thread WG (8 waves,
  2 rows/wave sharing x, tables once/WG, 2 u32 q3 + 1 u32 aux loads per 32
  weights, local p0/p1 -> bit-identical, ignored test). Generic `gemv_iq` also
  256-WG (grid updated; Qwen4 exact). Bench N=200: gate/up 0.467 -> 0.407 ms
  (109.0 -> 124.9 GB/s), down 0.509 -> 0.404 ms (100.0 -> 126.0 GB/s), wq
  0.161 -> 0.146; m0 copy 125.77 GB/s -> IQ3_XXS read at ceiling. Default
  31+GPU head: short16 225.7 ms/step (CPU 410.6 -> 1.82x; ids exact), 24-gen
  222.8, p2 231.2; 220 tokens prompt 12.04 s, steps 224.8/231.4/236.6; lookup
  14/14 2957 ms; DFlash 14/14 2050 ms; short ffn 155-180 (was 170-193). Qwen4
  re-verified exact (57.1 ms/step vs 60.0). Tests: engine 45 + 10 ignored.
  Details `docs/MUSE_LAYER_OFFLOAD.md`; M6 2.104 / `round100_handoff.md`.''', 1)
    return s

rw('docs/ENGINE_FLOW.md', ef)

def oracle(s):
    s = s.rstrip() + '''

## Round 100: generic IQ kernel 256-thread WG; Qwen4 re-verified
- Round 100's Muse SoA repack is `muse_gpu.rs`-only, but the generic
  `gemv_iq.comp` (shared by Qwen4 experts/dense IQ matrices and qwen35moe) was
  moved to 256-thread WGs with grid rules updated in `dispatch_gemv`.
- Qwen4-35B-A3B re-verified on the new binary: ids
  `[11751,13,561,6511,314,9338,369,11751]`, logits 17.591295 / 16.203796 /
  16.121712 **exact**; prompt 227.7 ms, decode 399.8 ms for 8 gen = 57.1
  ms/step (prior 60.0).
'''
    return s

rw('docs/QWEN4_ORACLE.md', oracle)

for path, txt in [
    ('docs/REQUIREMENTS.md', '''

**Round 100 (research-derived IQ3_XXS SoA + 256-thread WG; M6 2.104).** `llm.asm`-informed zero-size SoA repack at Muse layer load (`[d: 2*nb][qs: 64*nb][gas: 32*nb]`, same 98 B/block, even nb 26/78/16 4-aligned) + `gemv_iq3_soa.comp` 256-thread WG (8 waves, 2 rows/wave sharing x, 16 rows/WG, LDS tables once/WG, 2 u32 q3 + 1 u32 aux loads per 32 weights, local p0/p1 -> bit-identical; ignored test `muse_iq3_soa_matches_generic`, 0 diff on 6656/19968/4096/1024); generic `gemv_iq.comp` also 256-WG (`dispatch_gemv` grids updated; Qwen4 re-verified exact). Bench N=200 same window: gate/up 0.467 -> 0.407 ms (109.0 -> 124.9 GB/s), down 0.509 -> 0.404 ms (100.0 -> 126.0 GB/s), wq 0.161 -> 0.146 ms; m0 copy ceiling 125.77 GB/s -> IQ3_XXS read at ceiling. Default 31+GPU head: short16 225.7 ms/step (CPU 410.6 -> 1.82x, ids exact), 24-gen 222.8, p2 231.2; 220 tokens prompt 12.04 s, steps 224.8/231.4/236.6; lookup 14/14 2957 ms; DFlash k14 14/14 2050 ms; short ffn 155-180 (was 170-193). Qwen4: ids/logits exact, 57.1 ms/step vs 60.0. Tests: engine 45 passed + 10 ignored, gguf 7, model 1, serve 6, tokenizer 2. Remaining from research: Q5_K head 4-row/factored, Q4_K 256-WG/factored, split-head `muse_attn`, fused gate+up+SwiGLU, GPU prefill/verify, CPU spin pool, Qwen4 DLD/FR-Spec/MTP. `tools/ref/round100_handoff.md`.
'''),
    ('docs/IMPLEMENTATION_PLAN.md', '''

**Round 100 (research-derived IQ3_XXS SoA + 256-thread WG; M6 2.104).** `shaders/gemv_iq3_soa.comp` (new), `shaders/gemv_iq.comp` 256-WG, `muse_gpu.rs` `repack_iq3xxs_soa`/`dispatch_muse_gemv`/SoA load path + `INF_MUSE_GPU_BENCH_SOA` + `muse_iq3_soa_matches_generic`, `lib.rs` `dispatch_gemv` grids + `gemv_iq3_soa` kernel, docs/round100_handoff. Bench generic -> SoA: gate/up 109.0 -> 124.9 GB/s, down 100.0 -> 126.0 GB/s (=copy ceiling 125.77); short16 225.7 ms/step (1.82x CPU, ids exact), 24-gen 222.8, p2 231.2; Qwen4 exact 57.1 ms/step.
'''),
    ('docs/m6_validation.txt', '''

Round 100 (research-derived IQ3_XXS SoA + 256-thread WG; M6 2.104)
- Muse IQ3_XXS rows repacked in place at load: [d: 2*nb][qs: 64*nb][gas: 32*nb]
  (same 98 B/block; even nb 26/78/16 -> qs/gas/aux dword-aligned; Q4_K wk/wv
  untouched); `gemv_iq3_soa.comp`: 256-thread WG (8 waves), 2 rows/wave sharing
  8 vec4 x (16 rows/WG), LDS tables once/WG, 8 q3 index bytes = 2 u32 loads,
  aux = 1 u32 load, local p0/p1 per 32-weight group -> bit-identical; new
  ignored test `muse_iq3_soa_matches_generic`: exact=true max_diff=0 on in_dim
  6656 (rows 128), 19968 (128), 4096 (64), 1024 (128).
- Generic `gemv_iq.comp` also 256-thread WG (8 waves; pair 16 rows/WG, single
  8 rows/WG); `dispatch_gemv` grids: pair total=out_dim.div_ceil(16),
  single total=out_dim.div_ceil(8), gx<=2048, gy=ceil(total/gx).
- Bench `muse_gemv_bench`, INF_MUSE_GPU_BENCH_N=200, same window generic ->
  SOA=1: IQ3_XXS gate/up 19968x6656 0.467 -> 0.407 ms/gemv, 109.0 -> 124.9
  GB/s (+14.6%); down 6656x19968 0.509 -> 0.404 ms, 100.0 -> 126.0 GB/s
  (+26.0%); wq 4096x6656 0.161 -> 0.146 ms, 64.7 -> 71.6 GB/s. Unchanged: Q4_K
  gate/up 0.680 ms/109.9; Q5_K gate/up 0.891/102.5; Q5_K head 202048x6656
  8.446 ms/109.5. m0 device-local copy 128 MiB: 2.134 ms -> 125.77 GB/s
  read+write; IQ3_XXS read now at the copy ceiling on this 6600M.
- End-to-end (`r98b_verify.py all`, default 31+GPU head): short16 3385.2 ms
  decode -> 225.7 ms/step (CPU 6159.2 -> 410.6, ratio 1.82x), ids
  [13796,26,589,7963,323,26049,373,30827,26,589,7963,323,31154,373,19305,26]
  exact; 24-gen 5124.9 ms -> 222.8 ms/step, ids exact; p2 16-gen 3467.7 ms ->
  231.2 ms/step, ids exact; p2 lookup 14/14 2957.1 ms; DFlash k14 14/14
  2050.3 ms. Short stage profile (7-gen): qkv 30-34, attn 16-19, ffn 155-180
  (was 170-193), head 11; 220-token p2 x4: prompt 12.04 s, steps
  224.8/231.4/236.6 (avg 231.3) vs ~412 CPU.
- Qwen4-35B-A3B after generic IQ 256-WG: ids
  [11751,13,561,6511,314,9338,369,11751], logits 17.591295/16.203796/16.121712
  exact; prompt 227.7 ms, 399.8 ms/8 gen = 57.1 ms/step (prior 60.0).
- Tests: cargo test --release --workspace green: engine 45 passed + 10 ignored
  (new muse_iq3_soa_matches_generic), gguf 7, model 1, serve 6, tokenizer 2.
- Not yet applied from research: Q5_K head 4-row/factored (8.45 ms, 109.5
  GB/s), Q4_K 256-WG/factored (109.9), split-head muse_attn, fused
  gate+up+SwiGLU, GPU batched prefill/verify (CPU prefill 15.8-18 tok/s), CPU
  spin pool, Qwen4 DLD/FR-Spec/MTP. Swap: rerun INF_MUSE_GPU_BENCH_SOA=1 and
  test 4 rows/wave + fused gate+up on the RX 6600 XT.
'''),
]:
    with open(path, 'a', encoding='utf-8', newline='') as f:
        f.write(txt)

# capabilities card: append SoA/256WG note
p = r'S:\work\inf\crates\inferdna2-engine\src\capabilities.rs'
s = open(p, encoding='utf-8').read()
old = 'swap-ready for RX 6600 XT (auto device pick, dynamic VRAM fit, no 6600M constants); see docs/MUSE_LAYER_OFFLOAD.md" },'
new = 'swap-ready for RX 6600 XT (auto device pick, dynamic VRAM fit, no 6600M constants); round 100 research-derived IQ3_XXS SoA repack + 256-thread WG (bit-identical; gate/up 109->124.9, down 100->126.0 GB/s at the 125.8 GB/s copy ceiling; short 225.7 ms/step, 1.82x CPU); see docs/MUSE_LAYER_OFFLOAD.md" },'
assert old in s
s = s.replace(old, new, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)
print('r100 docs updated')
