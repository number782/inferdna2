# Round 100 docs continuation (STRETCH onward; MUSE/M6/README already written)
def rw(p, fn):
    s = open(p, encoding='utf-8').read()
    out = fn(s)
    assert out != s, f'no change in {p}'
    open(p, 'w', encoding='utf-8', newline='').write(out)

def rep(s, old, new, path=''):
    assert old in s, f'{path}: anchor not found: {old[:70]!r}'
    return s.replace(old, new, 1)

def stretch(s):
    s = rep(s, '# Stretch objective status (rounds 1-99)', '# Stretch objective status (rounds 1-100)', 'STRETCH')
    s = rep(s, 'M6_RESULTS 2.29-2.103', 'M6_RESULTS 2.29-2.104', 'STRETCH')
    s = rep(s, 'Docs: README rounds 1-68 + 70-81, M6_RESULTS 2.29-2.104 (+3 tables)',
            'Docs: README rounds 1-68 + 70-100, M6_RESULTS 2.29-2.104 (+3 tables)', 'STRETCH')
    s = rep(s, '## 7. Muse-Glimmer-1.5-30B text decoder + vision + DFlash2 + tiled prompt GEMM + prompt-lookup speculation + Vulkan layer offload + GPU attention/KV + batched/ring/delta KV sync (rounds 70-99; CPU backend + Vulkan layer offload + GPU attention/KV)',
            '## 7. Muse-Glimmer-1.5-30B text decoder + vision + DFlash2 + tiled prompt GEMM + prompt-lookup speculation + Vulkan layer offload + GPU attention/KV + batched/ring/delta KV sync + SoA IQ3_XXS (rounds 70-100; CPU backend + Vulkan layer offload + GPU attention/KV)', 'STRETCH')
    s = rep(s, '| Layer offload (rounds 95-99) |', '| Layer offload (rounds 95-100) |', 'STRETCH')
    s = rep(s, 'M6 2.102/2.103. |', '''M6 2.102/2.103/2.104. Round 100: research-derived IQ3_XXS SoA repack + 256-thread WG (`llm.asm`): bit-identical ignored test `muse_iq3_soa_matches_generic`; generic `gemv_iq` also 256-WG (Qwen4 ids/logits exact, 57.1 ms/step vs 60.0); bench N=200 gate/up 0.467 -> 0.407 ms (109.0 -> 124.9 GB/s), down 0.509 -> 0.404 ms (100.0 -> 126.0 GB/s) at 125.77 GB/s copy ceiling; default short16 225.7 ms/step (CPU 410.6, 1.82x; ids exact), 24-gen 222.8, p2 231.2; 220 tokens 224.8/231.4/236.6 (prompt 12.04 s); lookup 14/14 2957 ms; DFlash 14/14 2050 ms; ffn 155-180 (was 170-193). Still queued: Q5_K head 4-row/factored, Q4_K 256-WG, split-head muse_attn, GPU batched prefill/verify, CPU spin pool, Qwen4 DLD/MTP. |''', 'STRETCH')
    s = rep(s, '`cargo test --release --workspace` (round 95): **engine 43 + 7 ignored**',
            '`cargo test --release --workspace` (round 100): **engine 45 + 10 ignored**', 'STRETCH')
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

p = r'S:\work\inf\crates\inferdna2-engine\src\capabilities.rs'
s = open(p, encoding='utf-8').read()
old = 'swap-ready for RX 6600 XT (auto device pick, dynamic VRAM fit, no 6600M constants); see docs/MUSE_LAYER_OFFLOAD.md" },'
new = 'swap-ready for RX 6600 XT (auto device pick, dynamic VRAM fit, no 6600M constants); round 100 research-derived IQ3_XXS SoA repack + 256-thread WG (bit-identical; gate/up 109->124.9, down 100->126.0 GB/s at the 125.8 GB/s copy ceiling; short 225.7 ms/step, 1.82x CPU); see docs/MUSE_LAYER_OFFLOAD.md" },'
assert old in s
s = s.replace(old, new, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)
print('r100 docs continued OK')
