def read(p):
    return open(p, encoding='utf-8').read()


def write(p, s):
    open(p, 'w', encoding='utf-8', newline='').write(s)


def rw(p, pairs):
    s = read(p)
    for old, new in pairs:
        assert old in s, f'{p}: anchor not found: {old[:120]!r}'
        s = s.replace(old, new, 1)
    write(p, s)


def rline(p, needle, new_line):
    s = read(p)
    lines = s.splitlines(True)
    hit = [i for i, l in enumerate(lines) if needle in l]
    assert hit, f'{p}: line not found: {needle!r}'
    nl = '\n' if lines[hit[0]].endswith('\n') else ''
    lines[hit[0]] = new_line + nl
    write(p, ''.join(lines))


# ---------------------------------------------------------------- qwen4
rw('docs/MODELS/qwen4.md', [
    ('- **QSA GPU limit**:',
     '''- **Round-133 QSA fast path + 4096/snapshot/cache-slot closeout:** inside the batched prefill path, add a device-local per-row QSA input block (`qsa_in`: five `O_SLOT` slots for idx_q/idx_k/qg/kraw/vraw) with cached per-row descriptor sets: prep reads row `r`'s block; attention outputs write row `r` directly into `batch_x` (packed `[rows,4096]` for batched `wo`); per-row BF16 GEMVs; batched `wq`→`batch_o`→`qsa_in` slot 2 one copy burst; per-row combine reads `batch_o` row; old loop fallback. Log: `[qwen4-batch] QSA fast path: device-local qsa_in rows, batched wq/wo, per-row BF16 + attention output sets`. **Clean sequential A/B (2058 ctx8192, greedy, identical `The capital`):** base 45,176.8/45,039.9 ms → new **41,632.5/41,535.0 ms (−7.8 %)**; **4096 ctx8192 default-on: 86,900.8 ms** vs r132 96,945.8 ms (**−10.3 %**; r130 96,628.3), text `is Paris`; 32 ids base/new both `[11751,13]`; snapshot/default serve PASS (long1 cached 16/new 46, long2 cached 62/62 0 ms same content, follow-up cached 67/new 21 token path). **Closed/blocked:** cache slots >90 blocked by hard `CACHE_MAX_U32_BYTES = 4 GiB−1 MiB` (4060 MiB/90 slots ×40 layers; inflating clamps to 90; needs u64/segmented offsets across MatRef/WBuf/kernels); grouped/async MoE not implemented (~660k MoE dispatches at 2058; needs multi-row router/union cache plan/grouped gather+GEMM; per-row overhead evidence r131); multi-row mHC-down kernel not implemented (needs batched mHC read/combine + dedicated `[8192→260]` down; r131 batched mHC recovered only ~0.44 s); Qwen4 MTP/DFlash2 not wired — 41st layer `blk.40` (464 MiB: QSA+MoE+nextn) + batched verify + no local oracle (llama.cpp MTP gave wrong tokens on this conversion) = research backlog (`qwen4_batch_mtp_assessment.md`). Report [qwen4_batch_r133.md](../../tools/ref/qwen4_batch_r133.md), verification [round133_verify.md](../../tools/ref/round133_verify.md).
- **QSA GPU limit**:'''),
])

# ---------------------------------------------------------------- qwen3
rw('docs/MODELS/qwen3.md', [
    ('- **Round-132 default validation (6144 default; Q4_K_M added):**',
     '''- **Round-133 long-run closeout (33 runs, clean quiet window; 6144 default confirmed):**
  IQ3_XXS 128-gen: 5632/65 slots 32.2 ms/step, 18.90 misses/tok, 5245.5 MB →
  6144/69 **31.3 ms/step, 15.46 misses/tok (−18.2 %), 4332.1 MB (−17.4 %)**,
  128/128 ids identical to r130 baseline; at 68 slots 32.0 ms/16.31 misses.
  64-gen 26.52→21.98 misses, 3962.7→3315.8 MB, 33.7→32.6 ms; 24-gen
  40.87→37.43/36.00, 2671.5→2333.2 MB. Q4_K_M 128-gen: 5632/40 slots 43.3 ms,
  43.24 misses/tok, 18779.7 MB → 6144/42 **41.1 ms (−5.1 %), 37.72 (−12.8 %),
  16660.5 MB (−11.3 %), 128/128 ids identical**; 64-gen 48.08→41.89 misses,
  11949→10790 MB, 45.3→42.3 ms (ids flip at 61–63 at 41 slots); 24-gen
  50.04→46.70, 6753.6→6452.2 MB, 46.0→44.3 ms, ids identical. Clean Q4 decode
  is 42–46 ms/step (r132's 142–813 ms was IO/co-tenant confounded); Q4 wall is
  arena preload (8.7–10.3 s warm, 56.6 s cold). **Near-tie verdict:** 24-gen
  11/11 identical; 64-gen Q4 41-slot flips at 61–63 for 5/5 runs (`due to
  Rayleigh scattering` → `due to the scattering of`); 128-gen IQ3 p2 at
  67/68 slots flips at 124/36 — layout-deterministic and coherent, not
  corruption. If long greedy output must match old 5632: `--expert-cache-mib
  5632` (65/40 slots matched every prompt/length). `INF_MOE_CACHE_FIT`: stays
  opt-in (6144 reaches same slots with fewer failed allocs; fit only adds
  1–3 attempts). Report [qwen3_cache_r133.md](../../tools/ref/qwen3_cache_r133.md).
- **Round-132 default validation (6144 default; Q4_K_M added):**'''),
])

# ---------------------------------------------------------------- qwen35
rw('docs/MODELS/qwen35.md', [
    ('**Prompt-lookup and draft models.**',
     '''**Round-133 MTP findings/fix.** `qwen35moe` batched MTP verify was implemented and is
greedy-exact on 3 prompts (32/32/32 ids/text == `--spec off`, 19 steps, 10 rollbacks), and
batched target verify alone is 15–27 % faster per block than sequential per-draft
`forward_token`; but MTP catch-up (`m × mtp_forward` 5–9 ms) + high k from bench momentum
(P2 28.9 % / P3 62.2 % acceptance; P1 16.9 tok/s flat vs actual sequential 16.9) made it
**net flat/worse vs sequential** → **reverted, not landed** (full patch
`tools/ref/scan_work/r133_q35mtp/qwen35moe_batched_verify.patch`; baseline `--spec off`
P1 1941.8 ms/15.96 tok/s, P2 2249.6/13.78, P3 1114.3/27.82; batched k4 P1 1893.2/16.9,
P2 3938.6/8.12, P3 2506.3/12.77). **Latent rollback-position bug fixed in HEAD:** `set_pos`
replayed accepted drafts while `self.pos` was still at `base + m` instead of `base`; now
`self.pos = vs.base` before replay. Greedy parity after fix: `--spec off` vs `--spec mtp
--spec-k 4` (ctx16384, 32 gen) ids identical on P1 `[11751,13,198,760,6511,314,9338,369,
…]` ×4, P2 `[1017,11815,264,3777,855,6725,8105,13,…]`, P3 `[271,71093,12305,198,727,884,
2784,11,…]` (32/32 each); MTP runs on this card sometimes need `INF_Q35MOE_CACHE_MB=3072`
(74 slots) to load under co-tenant VRAM. Report
[qwen35_mtp_r133.md](../../tools/ref/qwen35_mtp_r133.md).

**Prompt-lookup and draft models.**'''),
])

# ---------------------------------------------------------------- femto
rw('docs/MODELS/femto.md', [
    ('- **Arcan / Maya confirm semantics, not formats:**',
     '''- **Round-133 upload overlap + default GPU + serve replay fix:** (1) **GPU is now the default** for `run`/`chat`/serve (`FemtoCpu::open_default_gpu`; log `inkling2_loop GPU forward ...`); `--femto-cpu` or `INF_FEMTO_GPU=0` selects the CPU reference; `--femto-gpu` still forces GPU; Vulkan/alloc failure falls back to CPU. (2) **Upload overlap** (`upload_regions`): two persistent mapped `HOST_CACHED` staging buffers, chunked ~4 MiB (split >3 MiB), transfer-queue async chunk k while host copies k+1 + parallel host memcpy (default 4 threads; `INF_FEMTO_GPU_UPLOAD_THREADS`, `_CHUNK_KB`, `_SPLIT_MIN_KB`, `_PIPE=0`, `_TRACE=1`); next-visit prefetch is impossible (router ids depend on previous phase2 output), so host-copy ∥ PCIe is the real overlap. Clean sequential A/B (Hello16 ctx64, exact ids): base 2,171.7/2,167.1 ms → **1,814.0/1,815.3 ms = 120.9/121.0 ms/tok vs 144.8/144.5 (−16.3 %)**; prompt1 1036.1 ms/8 (148.0 ms/tok) exact 8/8; default ctx4096 Hello4 423.5 ms (141.2 ms/tok) exact. (3) **Serve replay fix:** `session.rs` forces `reuse=0` (full prefill, `cached_tokens=0`) for `inkling2*` when `supports_state_snapshot()==false`, because `set_pos` cannot rewind looped per-slot state; previously cached 33 reused stale state and changed greedy output (`The user asks "And France` → `The user asks: "What`). With fix: cached 0 every request, repeated identical prompts byte-identical. (4) Trace: warm token-stage emb 0.24, layers 137.5 (sub1 54.5 incl merged phase2+phase1, upload 72.7), out+head 5.24, read 0.99 ms/fwd; cold 758 ms/fwd (upload 678 = S: disk ~200 MB/s); upload ~135 MB/tok, host copy ~45 ms ∥ PCIe ~50 ms. (5) 7/7 ignored GPU tests pass **serialized** (`--test-threads=1`; parallel tests each open a 3 GiB pool → `vkAllocateMemory` OOM); alloc fallback live 1849→924. Pool 4096 not default (<1 GiB at ctx4096; c3072 already 0 evictions for Hello16). Reports [femto_gpu_r133.md](../../tools/ref/femto_gpu_r133.md), [round133_verify.md](../../tools/ref/round133_verify.md).
- **Arcan / Maya confirm semantics, not formats:**'''),
])
rline('docs/MODELS/femto.md', '- **GPU engine is opt-in and has no snapshots/batched visits yet:**',
      '- **GPU engine is default for CLI/serve (r133) and has no snapshots/batched visits yet:** `--femto-cpu`/`INF_FEMTO_GPU=0` selects the CPU reference. GPU ~121 ms/tok Hello16 (r133; upload overlap, 120.9/121.0 vs 144.8 r132), prompt1 148.0, ctx4096 Hello4 141.2; per-visit trace sub1 54.5 + upload 72.7 + head/read 6.2 ms/fwd warm (cold 758 ms/fwd disk-bound upload). Remaining: upload is still ~72 ms/tok warm (135 MB/tok; overlap only host-copy ∥ PCIe), out+head/read ~6 ms, embed 0.24; pool 4096 for >1850 distinct slices (64-gen) via `INF_FEMTO_GPU_EXPERT_MB=4096`; GPU-side router→gather/batched visits blocked by sequential phase dependency; GPU snapshots unsupported → replay (`cached_tokens=0`); raw Inkling tokens in serve (no parser); cold-start 758 ms/fwd still beats CPU.')

# ---------------------------------------------------------------- muse
rw('docs/MODELS/muse.md', [
    ('- **Where the time goes:**',
     '''- **Round-133 packed Q4_K DFlash draft (automatic, default on):** `muse_dflash.rs` + `muse_cpu.rs` keep Q4_K draft weights packed (raw GGUF rows, ~1.44 GiB) + RG8 tiled dequant (`dflash_q4k_gemm` + AVX2 dot); small BF16 conv projections/hidden gate dequantized at load; two large BF16 selector tables stay raw (only top-k candidate rows converted). Replaces r131's f32-dequantized draft (~10 GiB `sgemm`): RAM **~2.5 GiB vs ~11 GiB**. Same-window A/B p2 DFlash k14 n16 (base r132 vs new): draft 778.6→**604.7 ms (−22 %)**, ffn 586→385 ms (−31 %), 16-gen 2168→**1990 ms (−8.2 %)** (root sequential check: base 2177.4 → new 1789.2/1765.8 ms; ids identical `[589,7202,27756,92637,67072,1278,290,37463,10877,2467,290,9943,9240,29756,11324,290]`, 14/14). **GEMM variants negative/reverted:** aligned/n32/m8 bit-exact (`neq=0`) but aligned slower everywhere, n32 FFN-only 546/505 vs 460/459 ms (+10–18 % slower), e2e gen 2260 vs 2292; LDS/SoA parity-clean but noise-level (r132) → r131 kernel kept. **Draft-on-GPU not attempted:** 1.75 GB packed draft doesn't fit free ~1.2 GB VRAM (would need `--ngl` head tradeoff or streaming); chunk attention on GPU only ~30 ms; CPU 21 layers ~560 ms ≈ GPU 31 layers ~648 ms. Verify stays opt-in (short-DFlash near-tie flip; see below). Report [muse_gpu_r133.md](../../tools/ref/muse_gpu_r133.md).
- **Where the time goes:**'''),
])
rline('docs/MODELS/muse.md', '3. **DFlash verify and prompt prefill are CPU by default:**',
      '3. **DFlash verify and prompt prefill are CPU by default:** round-131/132 opt-in GPU paths (`INF_MUSE_GPU_VERIFY=1`: p2 verify 1916→1351 ms, 16-gen 2729→2163 ms; `INF_MUSE_GPU_PREFILL=1`: prompt chunks m≤16 default via `INF_MUSE_GPU_PREFILL_MAX`; short prompt −17.4 %; p2 55-tok stays CPU) with identical ids on p2 DFlash n16 + prompt-lookup and 14/14 accepted; **round-133 packed Q4_K DFlash draft** (2.5 GiB RAM, draft −22 %, 16-gen −8.2 %, 14/14 exact) is automatic; GEMM variants (aligned/n32/m8/LDS) parity-clean but slower or noise → reverted to r131 kernel; verify stays opt-in due short-DFlash near-tie (CPU `11698` margin 0.0018 vs GPU `26049` 0.0765; GPU == base greedy); draft-on-GPU blocked by VRAM (1.75 GB > free ~1.2 GB); chunk attention only ~30 ms; fixed k, snapshots CPU-only; GPU IQ3_XXS GEMM ~0.8 TFLOPS next lever if revisited.')

# ---------------------------------------------------------------- ARCH
rw('docs/ARCHITECTURE.md', [
    ('- **CLI (`inferdna2-cli`, implemented):**',
     '''- **Round-133 engine/serving additions:** Qwen4 batch **QSA fast path**
  (device-local `qsa_in` rows, batched wq/wo, per-row BF16 GEMVs + attention
  output sets; 2058 45.0→41.5 s −7.8 %, 4096 96.9→86.9 s −10.3 %, snapshots
  PASS); femto **GPU default for CLI/serve** + **upload-overlap** double
  buffer (`HOST_CACHED` staging, async transfer ∥ host memcpy; Hello16
  144.8→120.9 ms/tok −16.3 %) + full replay for non-rewindable state
  (`cached_tokens=0`); Muse **packed Q4_K DFlash draft** (2.5 GiB RAM, draft
  −22 %, 16-gen −8.2 %); Qwen35-MoE **MTP rollback-position fix** (`self.pos =
  vs.base` before replay; batched verify reverted negative); serving **n>1
  streaming** (per-choice chunks + final usage), **tool_choice enforcement**
  (`required`/named, 3 attempts, Qwen3/Qwen4), **echo** (completions text;
  echo+logprobs 400), Qwen4 tool-call token history, JSON Schema
  **pattern/format/multipleOf/uniqueItems/oneOf/anyOf/allOf/not** +
  **32-byte leading-whitespace guard**, and streaming-logprobs/tool-stream
  paths unchanged.
- **CLI (`inferdna2-cli`, implemented):**'''),
])
print('models/arch round133 updated')
