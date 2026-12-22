import io

def rw(p, fn):
    s = open(p, encoding='utf-8').read()
    s2 = fn(s)
    open(p, 'w', encoding='utf-8', newline='').write(s2)

# ---------------- M6_RESULTS ----------------
def m6(s):
    old = 'Status: **round 94 done:'
    assert old in s
    s = s.replace(old,
        'Status: **round 95 done: Muse-Glimmer-1.5-30B layer offload — first `ngl` '
        'decoder layers\' projections/FFN (and optional 924 MiB Q5_K head) run on Vulkan, '
        'remaining layers on AVX2 (`docs/MUSE_LAYER_OFFLOAD.md`). `--ngl N` (default 31 '
        'with automatic fallback; 0 = CPU-only); host keeps attention/qk-norm/RoPE/KV/'
        'snapshots; prompt prefill and spec verify stay CPU. IQ3_XXS GPU GEMV tables moved '
        'to LDS (~50-59 -> ~107 GB/s). Decode on Muse: 450-460 -> 247-259 ms/step (run, '
        'VRAM free), bench 278-281 ms/tok vs 535-547 CPU; when desktop apps hold ~2.3 GiB '
        'VRAM the auto split falls back to 27 layers + CPU head (326-334 ms/tok); prompt '
        'unchanged; llama b13171 Vulkan `-ngl 31 -c 2048` is 200-216 ms/step. Greedy ids '
        'exact (short, 24-gen, p2 DFlash1); prompt-lookup 15/15; DFlash p2 14/14 but '
        'verify-CPU slower than CPU-only (2375 vs 2032 ms); Qwen4 oracle re-verified; '
        'workspace green. **round 94 done:', 1)
    old = '- Round 94: MTP/prompt-batching feasibility assessment; PLE-BF16/r4 probes rejected.'
    assert old in s
    s = s.replace(old,
        '''- Round 95: Muse-Glimmer layer offload (Vulkan projections/FFN/head + AVX2 rest).
  - `muse_gpu.rs`: first `ngl` decoder layers offloaded to Vulkan — per-layer packed
    VRAM buffer (185.8 MB: wq/wgate/wo IQ3_XXS, wk/wv Q4_K, ffn_gate/up/down IQ3_XXS,
    IQ tables appended), 3 submits/layer (qkv -> host attention -> wo -> host FFN norm
    -> gate/up + silu_mul + down), persistent I/O mappings; optional 924.6 MB Q5_K head
    (202048x6656, ~8.3 ms GPU vs ~28-30 ms CPU).
  - `muse_cpu.rs`: `new_with_ngl`, `--ngl` (default 31 auto, 0 = CPU-only), auto
    fallback (same split with CPU head -> ngl-4, ngl-8 ... down to 8, retry first attempt
    once after 350 ms); host attention/qk-norm/RoPE/f32 KV/snapshots; CPU batched
    prefill and CPU spec verify unchanged; `INF_MUSE_GPU_HEAD=0` keeps head on CPU.
  - `gemv_iq.comp`: IQ3_XXS ksigns+grid tables in LDS per workgroup; ~107 GB/s
    effective on Muse FFN matrices (was ~50-59); Qwen4 GPU oracle re-verified.
  - Measurements: CPU-only run 450-460 ms/step, bench 490-547 ms/tok; hybrid --ngl 31
    + GPU head 251-257 ms/step (run) / 278-281 ms/tok (bench) with VRAM free; --ngl 36
    + CPU head 247 ms/step; 24-gen --ngl 32 277 ms vs CPU 433 ms (1.57x); VRAM busy
    (~2.3 GiB Chrome/Steam) -> auto 27 layers + CPU head, bench 326-334 ms/tok (1.64x
    vs CPU bench same window). llama -ngl 31 = 200-216 ms/step (still ~1.25-1.35x
    faster decode); prompt comparable/faster.
  - Correctness: short ids exact for ngl 0/4/8/16/24/28/31/32/36 and CPU/GPU head;
    24-gen greedy ids 24/24; p2 DFlash ids exact; prompt-lookup 15/15; serve req
    3271/1994 ms; tests green. Details `docs/MUSE_LAYER_OFFLOAD.md`,
    `tools/ref/round95_handoff.md`.
''', 1)
    old = '\n## 3. Results (same measurement window; GW2 sharing the GPU)'
    assert old in s
    sec = '''
### 2.99 Round 95: Muse-Glimmer layer offload (Vulkan projections/FFN/head + AVX2 remaining layers)

**What.** `docs/MUSE_LAYER_OFFLOAD.md` + `crates/inferdna2-engine/src/muse_gpu.rs`:
the first `ngl` Muse decoder layers' projections and FFN (and optionally the
924 MiB Q5_K LM head) execute on Vulkan, the remaining layers on the AVX2 CPU
backend. Attention, qk-norm, RoPE, the f32 KV cache and snapshots stay on the
host, so prefix reuse, vision and prompt-lookup/DFlash2 keep their existing
state format. `--ngl N` selects the split (`0` = CPU-only); the default is 31
with automatic fallback to the same split with the head on CPU and then to
smaller splits; `INF_MUSE_GPU_HEAD=0` keeps the head on CPU (lets 36 layers fit
when VRAM is free). A layer is one 185.8 MB packed VRAM allocation (8 matrices
+ IQ tables); the head is 924.6 MB. Per layer, decode does three submits:
q/k/v/gate GEMVs -> host qk-norm/RoPE/KV/attention/gate -> `wo` -> host FFN
norm -> gate/up + `silu_mul` + down. Prompt prefill (`forward_chunk_opts`) and
speculative verify stay CPU.

**Kernel.** `gemv_iq.comp` now caches the IQ3_XXS ksigns (128 B) + grid (1 KiB)
tables in shared memory per workgroup; IQ3_XXS GEMV rose from ~50-59 GB/s to
~107 GB/s effective on Muse FFN matrices (also used by Qwen4).

**Results (RX 6600M, same window).** CPU-only: run 450-460 ms/step; bench
490-547 ms/tok. Hybrid: `--ngl 31` + GPU head 251-257 ms/step (run) and
278-281 ms/tok (bench) when ~7.3 GiB VRAM is free; `--ngl 36` + CPU head
247 ms/step; 24-gen `--ngl 32` 277 ms/step vs CPU 433 (1.57x). When Chrome/Steam
hold ~2.3 GiB (only ~5.3 GiB allocatable) the auto split selects 27 layers +
CPU head: bench 326-334 ms/tok (1.64x over CPU-only bench in the same window).
llama.cpp b13171 Vulkan `-ngl 31 -c 2048` remains 200-216 ms/step (4.6-5.0 t/s);
prompt 197-202 ms/tok; our prompt prefill is unchanged by offload (1.39-1.45 s
for 14 tokens). GPU stage profile at `--ngl 31`: qkv ~13 ms, attn/wo ~8 ms,
FFN ~55 ms, head ~10 ms; 21 CPU layers ~214 ms.

**Correctness.** Short greedy ids `[13796,26,589,7963,323,26049,373,30827]`
identical across `--ngl 0/4/8/16/24/28/31/32/36` and CPU/GPU head; a 24-token
greedy run matched CPU-only 24/24 ids; p2 DFlash ids exact; prompt-lookup
15/15 accepted (16-gen 2555 ms); DFlash k14 p2 14/14 accepted but 2375 ms vs
2032 ms CPU-only because verify and taps are CPU. serve `/v1/completions` req1
3271 ms / req2 1994 ms, correct text. Qwen4 GPU oracle re-run after the shared
IQ3_XXS shader change: ids `[11751,13,561,6511,314,9338,369,11751]`; cold run
prompt 397 ms / 52.9 ms per step (in range). Workspace tests green (engine 43 +
7 ignored, gguf 7, model 1, serve 6, tokenizer 2).

**Still open.** GPU prompt pass (batched GEMM + GPU attention/KV), GPU verify
for DFlash/spec, faster IQ3_XXS (2 rows/wave, 16-thread block), fused qkv/FFN
launches, auto-fit from the Vulkan heap budget. Full detail/usage/limits in
[docs/MUSE_LAYER_OFFLOAD.md](MUSE_LAYER_OFFLOAD.md).

## 3. Results (same measurement window; GW2 sharing the GPU)'''
    return s.replace(old, sec, 1)

rw('docs/M6_RESULTS.md', m6)

# ---------------- README ----------------
def readme(s):
    s = s.replace('rounds 1–68 done + rounds 70-94 Muse-Glimmer text decoder',
                  'rounds 1–68 done + rounds 70-95 Muse-Glimmer text decoder', 1)
    s = s.replace('rounds 70-94 Muse-Glimmer text decoder + tiled prompt GEMM (llama parity)',
                  'rounds 70-95 Muse-Glimmer text decoder + tiled prompt GEMM (llama parity) + Vulkan layer offload', 1)
    s = s.replace('**Muse-Glimmer-1.5-30B text decoder + vision + DFlash2 speculation + tiled prompt GEMM (rounds 70-94, CPU backend).**',
                  '**Muse-Glimmer-1.5-30B text decoder + vision + DFlash2 speculation + tiled prompt GEMM (rounds 70-95, CPU backend + Vulkan layer offload).**', 1)
    old = 'Q5_K output, IQ3_XXS/Q4_K body, IQ3_S embedding):\n\n- `inferdna2-model`'
    assert old in s
    s = s.replace(old, 'Q5_K output, IQ3_XXS/Q4_K body, IQ3_S embedding):\n\n'
        '- **Layer offload (round 95)**: `muse_gpu.rs` keeps the first `ngl` decoder '
        'layers\' projections + FFN (and optionally the 924 MiB Q5_K head) in VRAM; the '
        'host keeps attention/qk-norm/RoPE/KV/snapshots, and prompt prefill + spec verify '
        'stay CPU. `--ngl N` (default 31 with automatic fallback; `0` = CPU-only; '
        '`INF_MUSE_GPU_HEAD=0` keeps the head on CPU and fits 36 layers when VRAM is '
        'free). One 185.8 MB packed VRAM buffer per layer; IQ3_XXS GPU GEMV tables in '
        'LDS (~107 GB/s). Muse decode: 450-460 -> **247-259 ms/step** (run, VRAM free), '
        'bench **278-281 ms/tok** vs 535-547 CPU; when desktop apps hold ~2.3 GiB the '
        'auto split falls back to 27 layers + CPU head (326-334 ms/tok, still 1.64x CPU '
        'in the same window); prompt unchanged. llama b13171 Vulkan `-ngl 31` is '
        '200-216 ms/step. Greedy ids exact (short, 24-gen, p2 DFlash), prompt-lookup '
        '15/15; DFlash p2 14/14 but verify-CPU slower than CPU-only. Details: '
        '`docs/MUSE_LAYER_OFFLOAD.md`, M6 §2.99.\n\n- `inferdna2-model`', 1)
    s = s.replace('M6 sections 2.74-2.98', 'M6 sections 2.74-2.99', 1)
    s = s.replace('Vulkan Muse path. See M6 sections', 'Vulkan Muse prefill/attention/verify path (layer offload landed round 95). See M6 sections', 1)
    old = 'M6 §2.98 / `tools/ref/round94_handoff.md`.'
    assert old in s
    s = s.replace(old, old + '''

- **Muse-Glimmer layer offload (round 95)**: `--ngl` (default 31 with automatic
  fallback; `0` = CPU-only) runs the first `ngl` decoder layers' projections/FFN
  and the optional Q5_K head on Vulkan; the rest stay on AVX2. `muse_gpu.rs`
  packs each layer into one 185.8 MB VRAM buffer; IQ3_XXS GPU GEMV tables moved
  to LDS (~107 GB/s). Decode 450-460 -> **247-259 ms/step** (run, VRAM free) and
  bench 278-281 ms/tok vs 535-547 CPU; under ~2.3 GiB desktop VRAM the auto split
  falls back to 27 layers + CPU head (326-334 ms/tok); prompt unchanged; llama
  b13171 `-ngl 31` is 200-216 ms/step. Greedy ids exact (short, 24-gen, p2
  DFlash); prompt-lookup 15/15; DFlash p2 14/14 but verify-CPU slower than
  CPU-only; Qwen4 oracle re-verified after the shared IQ3_XXS shader change.
  `docs/MUSE_LAYER_OFFLOAD.md`, M6 §2.99 / `tools/ref/round95_handoff.md`.''', 1)
    old = '`tools/ref/round94_handoff.md`.'
    assert old in s
    s = s.replace(old, old + '''

Round 95 (Muse-Glimmer layer offload): `--ngl` default 31 auto; first 31/52
layers + Q5_K head on Vulkan; decode 450-460 -> 247-259 ms/step, bench
278-281 vs 535-547 ms/tok; fallback 27 layers + CPU head under VRAM pressure
(326-334 ms/tok); llama -ngl 31 200-216 ms/step; ids exact; M6 §2.99,
`docs/MUSE_LAYER_OFFLOAD.md`, `tools/ref/round95_handoff.md`.''', 1)
    return s

rw('README.md', readme)

# ---------------- STRETCH_STATUS ----------------
def stretch(s):
    s = s.replace('# Stretch objective status (rounds 1-94)', '# Stretch objective status (rounds 1-95)', 1)
    s = s.replace('M6_RESULTS 2.29-2.98', 'M6_RESULTS 2.29-2.99', 1)
    s = s.replace('## 7. Muse-Glimmer-1.5-30B text decoder + vision + DFlash2 + tiled prompt GEMM + prompt-lookup speculation (rounds 70-81; CPU backend)',
                  '## 7. Muse-Glimmer-1.5-30B text decoder + vision + DFlash2 + tiled prompt GEMM + prompt-lookup speculation + Vulkan layer offload (rounds 70-95; CPU backend + Vulkan layer offload)', 1)
    old = '| Speculation (round 73; head round 74; DFlash2 round 77) |'
    assert old in s
    s = s.replace(old, '| Layer offload (round 95) | **Done (Vulkan)** | `muse_gpu.rs` + `--ngl` (default 31 auto, 0 = CPU-only; 32 with GPU head / 36 with `INF_MUSE_GPU_HEAD=0` when VRAM free; auto fallback 27+CPU head under desktop VRAM pressure): first `ngl` layers\' projections/FFN (IQ3_XXS/Q4_K) + optional 924 MiB Q5_K head on Vulkan; host attention/qk-norm/RoPE/KV/snapshots; prefill/spec verify CPU. Decode 450-460 -> 247-259 ms/step (run), bench 278-281 vs 535-547 ms/tok; llama b13171 `-ngl 31` 200-216 ms/step; ids exact (short/24-gen/p2 DFlash); prompt-lookup 15/15; DFlash p2 14/14 but verify-CPU 2375 vs 2032 ms CPU-only. `docs/MUSE_LAYER_OFFLOAD.md`, M6 2.99. |\n' + old, 1)
    s = s.replace('- `cargo build --release` clean; `cargo test --workspace`: **engine 28**\n  (+2 capabilities resolver/flow tests; qwen4exp 17 = 6 GPU + 11 CPU; +4 Muse\n  unit tests), **gguf 7**\n  (3 IQ golden), model 1, serve 4, tokenizer 1.',
                  '- `cargo build --release` clean; `cargo test --release --workspace` (round 95): **engine 43 + 7 ignored** (incl. capabilities resolver/flow, Muse, Qwen4 CPU/GPU oracles ignored), **gguf 7**, model 1, serve 6, tokenizer 2; Muse hybrid verified manually (ids/24-gen/p2/spec/serve) and Qwen4 GPU oracle re-run (`tools/ref/r96_workspace.txt`, `r96_qwen4_oracle.txt`).', 1)
    s = s.replace('ENGINE_FLOW.md, m6_validation.txt, ARCHITECTURE, REQUIREMENTS, IMPLEMENTATION_PLAN, `docs/QWEN4_BRINGUP_PLAN.md`, per-round handoffs',
                  'ENGINE_FLOW.md, m6_validation.txt, ARCHITECTURE, REQUIREMENTS, IMPLEMENTATION_PLAN, `docs/QWEN4_BRINGUP_PLAN.md`, `docs/MUSE_LAYER_OFFLOAD.md`, per-round handoffs', 1)
    return s

rw('docs/STRETCH_STATUS.md', stretch)

# ---------------- ARCHITECTURE ----------------
def arch(s):
    s = s.rstrip() + '''

- **ADR-32 — Muse-Glimmer layer offload: Vulkan projections/FFN/head + AVX2
  remaining layers (round 95).** For a dense 30B model (~10.4 GiB) there is no
  expert sparsity: the useful tier is a layer offload. `muse_gpu.rs` keeps the
  first `ngl` decoder layers' projections and FFN in VRAM (one 185.8 MB packed
  buffer per layer) plus an optional 924.6 MB Q5_K head; the host keeps
  attention, qk-norm, RoPE, f32 KV cache and snapshots (so prefix reuse,
  vision and DFlash2/prompt-lookup state are unchanged), and CPU prompt
  prefill / spec verify stay on AVX2. Per offloaded layer decode does three
  submits (q/k/v/gate -> host attention -> wo -> host FFN norm -> gate/up +
  `silu_mul` + down). `--ngl N` selects the split (default 31 with automatic
  fallback to a CPU head and smaller splits; 0 = CPU-only); the Q5_K head is
  also offloaded by default (`INF_MUSE_GPU_HEAD=0` keeps it on CPU and lets 36
  layers fit when VRAM is free). `gemv_iq.comp` caches the IQ3_XXS ksigns/grid
  tables in LDS (~50-59 -> ~107 GB/s), which also benefits Qwen4. Results on
  the RX 6600M: Muse decode 450-460 -> 247-259 ms/step (run, VRAM free);
  bench 278-281 ms/tok vs 490-547 CPU; under ~2.3 GiB desktop VRAM the auto
  split falls back to 27 layers + CPU head (326-334 ms/tok); ids exact (short,
  24-gen, p2 DFlash); llama b13171 Vulkan `-ngl 31` remains 200-216 ms/step.
  Deferred: GPU prompt pass, GPU attention/KV, GPU spec verify, faster IQ3_XXS
  layout. Details: `docs/MUSE_LAYER_OFFLOAD.md`, M6 §2.99.
'''
    return s

rw('docs/ARCHITECTURE.md', arch)

# ---------------- ENGINE_FLOW ----------------
def ef(s):
    s = s.replace('## 4b. Example: muse-glimmer (rounds 70-94, CPU backend)', '## 4b. Example: muse-glimmer (rounds 70-95, CPU backend + Vulkan layer offload)', 1)
    old = '  `docs/QWEN4_MTP_PREFILL_ASSESSMENT.md`; M6 2.98 / `round94_handoff.md`.'
    assert old in s
    s = s.replace(old, old + '''
- Round 95 Muse-Glimmer layer offload: `--ngl` (default 31 auto, 0 = CPU-only)
  puts the first `ngl` layers' projections/FFN + optional Q5_K head on Vulkan
  (`muse_gpu.rs`), while host attention/qk-norm/RoPE/KV/snapshots and CPU
  prefill/spec verify stay unchanged; IQ3_XXS GPU GEMV tables moved to LDS.
  Muse decode 450-460 -> 247-259 ms/step (run, VRAM free; bench 278-281 vs
  535-547 ms/tok), auto fallback 27 layers + CPU head under desktop VRAM
  pressure; llama -ngl 31 still 200-216 ms/step; ids exact. Details:
  `docs/MUSE_LAYER_OFFLOAD.md`; M6 2.99 / `round95_handoff.md`.''', 1)
    return s

rw('docs/ENGINE_FLOW.md', ef)

# ---------------- QWEN4_ORACLE ----------------
def oracle(s):
    s = s.rstrip() + '''

## Round 95: shared `gemv_iq` LDS-table change re-verified on Qwen4 (no Qwen4 code change)
- `shaders/gemv_iq.comp` now caches the IQ3_XXS ksigns/grid tables in shared
  memory (Muse offload round; also used by Qwen4 IQ paths). Re-ran the Qwen4
  GPU oracle: ids `[11751,13,561,6511,314,9338,369,11751]` (expected want
  `524` accepted), logits unchanged; cold `run` prompt 396.9 ms / 52.9 ms per
  step (round-94 cold range 380-457 ms / 50.5-55.0). Workspace tests green.
  Details: `docs/MUSE_LAYER_OFFLOAD.md`, M6 §2.99.
'''
    return s

rw('docs/QWEN4_ORACLE.md', oracle)

# ---------------- REQUIREMENTS / PLAN / validation ----------------
for path, txt in [
    ('docs/REQUIREMENTS.md', '''

**Round 95 (Muse-Glimmer layer offload; M6 2.99).** Added `muse_gpu.rs`: first `ngl` decoder layers' projections/FFN (IQ3_XXS/Q4_K) + optional 924 MiB Q5_K head on Vulkan; host attention/qk-norm/RoPE/f32 KV/snapshots; CPU batched prefill and spec verify unchanged. `--ngl` (default 31 auto, 0 = CPU-only; `INF_MUSE_GPU_HEAD=0` -> 36 layers when VRAM free); packed 185.8 MB/layer VRAM buffers; auto fallback (CPU head -> smaller splits); IQ3_XXS GPU tables in LDS (~50-59 -> ~107 GB/s). Muse decode 450-460 -> 247-259 ms/step (run, VRAM free); bench 278-281 vs 535-547 ms/tok; VRAM-busy (27 layers + CPU head) 326-334 ms/tok; llama b13171 -ngl 31 200-216 ms/step; prompt unchanged; greedy ids exact (short, 24-gen, p2 DFlash); prompt-lookup 15/15; DFlash p2 14/14 but verify CPU 2375 vs 2032 ms CPU-only; serve 3271/1994 ms; Qwen4 oracle re-verified; workspace green. `docs/MUSE_LAYER_OFFLOAD.md`, `tools/ref/round95_handoff.md`.
'''),
    ('docs/IMPLEMENTATION_PLAN.md', '''

**Round 95 (Muse-Glimmer layer offload; M6 2.99).** `muse_gpu.rs` + `muse_cpu.rs`/`session.rs`/`main.rs`/`capabilities.rs` + `gemv_iq.comp` LDS tables: `--ngl` (default 31 auto) Vulkan projection/FFN/head offload for the first n Muse layers, host attention/KV/snapshots, CPU prefill/spec verify, auto fallback; decode 450-460 -> 247-259 ms/step (VRAM free) / 326-334 ms/tok bench under VRAM pressure, 278-281 ms/tok when free; llama -ngl 31 200-216 ms/step; ids exact; Qwen4 oracle re-verified; docs/MUSE_LAYER_OFFLOAD.md + round95_handoff.md.
'''),
    ('docs/m6_validation.txt', '''

Round 95 (Muse-Glimmer layer offload; M6 2.99)
- New muse_gpu.rs: first `ngl` layers' projections/FFN (wq/wgate/wo+ffn gate/up/down
  IQ3_XXS, wk/wv Q4_K) + optional Q5_K head on Vulkan; host attention/qk-norm/RoPE/f32
  KV/snapshots; CPU batched prefill + spec verify unchanged. One 185.8 MB packed VRAM
  buffer per layer; 3 submits/layer; persistent I/O mappings.
- CLI `--ngl N` (default auto 31; 0 = CPU-only; INF_MUSE_NGL / INF_MUSE_GPU_HEAD=0);
  auto fallback: requested split -> same with CPU head -> ngl-4/ngl-8 ... -> CPU-only;
  first attempt retried once after 350 ms. `serve` accepts --ngl.
- gemv_iq.comp: IQ3_XXS ksigns+grid in LDS; ~50-59 -> ~107 GB/s effective on Muse
  feed-forward matrices; Qwen4 GPU oracle re-run: ids [11751,13,561,6511,314,9338,369,
  11751], cold run prompt 396.9 ms / 52.9 ms per step.
- Measurements (same window): CPU run 450-460 ms/step; CPU bench 490-547 ms/tok.
  Hybrid --ngl 31 + GPU head (VRAM free): 251-257 ms/step run, 278-281 ms/tok bench.
  --ngl 36 + CPU head: 247 ms/step. 24-gen --ngl 32: 277 ms/step vs CPU 433 (1.57x).
  VRAM busy (Chrome/Steam ~2.3 GiB): auto 27 layers + CPU head, bench 326-334 ms/tok
  (1.64x vs CPU bench). llama b13171 Vulkan -ngl 31 -c 2048: prompt 197-202 ms/tok,
  decode 200-216 ms/step; -ngl 0 387-406 ms/step; -ngl 32+ regress. Prompt prefill
  unchanged by offload (1.39-1.45 s for 14 tokens).
- Correctness: short ids exact across ngl 0/4/8/16/24/28/31/32/36 and CPU/GPU head;
  24-gen greedy run 24/24 ids; p2 DFlash ids exact; prompt-lookup 15/15 accepted
  (16-gen 2555 ms); DFlash k14 p2 14/14, 16-gen 2375 ms vs CPU-only 2032 ms (verify
  CPU); serve req1 3271 ms / req2 1994 ms; text correct.
- Tests: cargo test --release --workspace green (engine 43 + 7 ignored, gguf 7, model 1,
  serve 6, tokenizer 2); Qwen4 GPU oracle passed; no leftover processes.
- Docs: docs/MUSE_LAYER_OFFLOAD.md, M6 2.99, README/STRETCH/ARCHITECTURE ADR-32/
  ENGINE_FLOW/ORACLE/REQUIREMENTS/IMPLEMENTATION_PLAN/capabilities, round95_handoff.md.
'''),
]:
    with open(path, 'a', encoding='utf-8', newline='') as f:
        f.write(txt)

print('r95 docs updated')
