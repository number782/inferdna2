# Round 99 docs: ring-wrap live validation at ~2160 tokens + incremental (delta) KV sync for spec

def rw(p, fn):
    s = open(p, encoding='utf-8').read()
    out = fn(s)
    open(p, 'w', encoding='utf-8', newline='').write(out)

def muse(s):
    s = s.replace('# Muse-Glimmer-1.5-30B layer offload (rounds 95-98)', '# Muse-Glimmer-1.5-30B layer offload (rounds 95-99)', 1)
    s = s.replace('host path & metric tuning (round 98)**.', 'host path & metric tuning (round 98), ring wrap + delta KV sync (round 99)**.', 1)
    s = s.replace('decode per-step metric. Details in the round-96..98 sections below.', 'decode per-step metric; round 99 live-validates the SWA ring at >2048 tokens\nand uploads only the accepted draft rows when speculating at long ctx. Details\nin the round-96..99 sections below.', 1)
    add = '''## Round 99: SWA ring wrap live-verified (>2048 tokens) + incremental KV sync for long-context speculation

**Ring wrap.** All earlier long runs stayed below `cache_len` (ctx 2048,
~970-token prompts), so the wrapping path of `muse_attn`/`muse_qkprep`/
`upload_kv_all` was reviewed but never exercised. Round 99 ran a ~2160-token
prompt (p2 x40, `--ctx 4096`) through hybrid default and CPU-only:
- Hybrid: prompt **136.4 s** (15.8 tok/s); steps 2161/2162/2163 = **332.8 /
  277.7 / 283.1 ms** (first includes full ring KV sync ~53 ms), qkv 60.3-61.6,
  attn 34.2-35.0 (21 CPU layers host attention + wo), ffn 170-178, head
  11.5-12.7; ids `[200007,200022,140680,328]`.
- CPU-only: prompt **155.1 s** (13.9 tok/s); steps **464.2 / 457.5 / 461.9**
  (avg 461.6); same ids. Hybrid = **1.62x** steady (280 vs 460) and 1.14x
  faster prompt at 2160 tokens.
- Ring geometry exercised: for pos 2161 (SWA `cache_len` 2048) `start =
  2161+1-2048 = 114`, `s0 = 114`; `upload_kv_all` staged tokens 114..2160 as
  two destination ranges `[114, 2048)` + `[0, 113)` (2047 = cache_len-1 rows);
  `muse_qkprep` wrote slot `2161 % 2048 = 113`; `muse_attn` scanned
  `114..=2161` ring slots. Hybrid/CPU ids match, so ring write/read/sync are
  consistent across the wrap.
- Cost of 2k+ context (hybrid steady 280 vs 256 at 973): ~+12 ms GPU attention
  inside qkv (60.6 vs 48.5), ~+15 ms CPU-layer host attention (34.5 vs 19.8;
  the 21 CPU layers scan 2048 tokens/head with parallel heads). At ctx 4k the
  full layers double again; GPU attention head-splitting (M6 round 98 open
  item) stays the long-context lever after the CPU-layer dispatch work.

**Incremental KV sync (`upload_kv_all(from, pos)`).** Round 98's batched sync
always uploaded the whole active prefix (`[0, pos)` or ring window). After a
speculative verify batch, the VRAM caches are still valid up to `gpu_kv_pos`
and only the accepted draft rows `[gpu_kv_pos, new_pos)` are missing. Round 99:
- `upload_kv_all(kc, vc, from, pos)`: SWA effective start is
  `max(from, pos+1-cache_len)`; tokens are staged in token order and copy runs
  are formed by splitting at ring wraps (up to 2 ranges); full layers copy
  `[from, pos)`; no-op when `from >= pos`.
- `sync_gpu_kv(pos)` passes `from = gpu_kv_pos` when it is a valid position
  `<= pos` (speculative verify), else `0` (prefill from scratch, threshold
  crossing, snapshot restore; `gpu_kv_pos == usize::MAX` marks stale).
- Ring prompt-lookup test (`--ctx 4096`, ~2160-token p2 x40 prompt,
  `--spec prompt --spec-k 4 --max-new 12`): prompt 135.9 s; decode 4512.9 ms
  (376.1 ms/token); drafted 5 / accepted 1 (20%); ids
  `[200007,200022,140680,328,76976,200023,954,7202,27756,92637,67072,1278]`
  (first 4 = plain ring run, greedy spec exact). First `decode_token` after
  prefill (full 2161-token sync) pos=2161 total **327.9 ms**; every later
  decode step (delta sync of 0-1 accepted rows) **271.8-289.5 ms** - no
  full-prefix re-upload. Note verify itself is still CPU: at 20% acceptance
  long-context prompt-lookup is slower than plain decode (376 vs ~280
  ms/token); spec at long ctx only pays when acceptance is high.

**Swap readiness (no code changes for the RX 6600 XT).** Device selection
already scores "6600"/AMD discrete (`Vulkan::new`), so a 6600 XT is picked
automatically; VRAM fit reads `VK_EXT_memory_budget` at open (same 8 GiB, so
default 31 + GPU head / `--ngl 40` 38 + CPU head at ctx 2048 remain); no code
constants depend on the 6600M. Expected automatic uplift on the XT: GPU read
ceiling 105-112 GB/s -> ~200-218 GB/s (desktop 6600 per `llm.asm`), so the
~70 ms GPU portion of a 239 ms short step halves to ~35-45 ms (~205-215 ms/step
short; long ~240 ms), CPU 21 layers (~165 ms) then become the bottleneck
(CPU-only 409 ms vs llama CPU-only 380 ms same window). Kernel layout work
(IQ3_XXS SoA/4-row/256-WG, Q5_K head 4-row, fused gate+up+SwiGLU) stays queued
for when the measured ceiling moves; a startup bandwidth probe can select
between layouts if the two cards differ in instruction/bandwidth balance.

'''
    anchor = '## What is not done / next steps'
    s = s.replace(anchor, add + anchor, 1)
    s = s.replace('2. **GPU attention at long context**: `muse_attn` runs one wave per query head', '2. **GPU attention at long context**: measured +12 ms at 2160 tokens (hybrid steady 280 vs 256 at 973); `muse_attn` runs one wave per query head', 1)
    s = s.replace('3. **KV sync after long-context spec / snapshots**: batched upload is ~20-24 ms', '3. **KV sync after long-context spec / snapshots**: round 99 delta sync uploads only accepted draft rows after verify (post-verify steps 272-290 ms vs 328 first step at 2160 tokens); a full sync is ~53 ms at 2160 tokens (~20-24 ms', 1)
    s = s.replace('at 1k tokens (~60 MB staged over PCIe); verify/snapshot/restore pays it once\n   per batch.', 'at 1k, ~53 ms at 2160) and snapshot/restore still pays it once; device-side\n   copy/rollback (or GPU verify) would remove it.', 1)
    s = s.replace('the ideas worth testing on Qwen4) and `r99_research_prior_art.md`', 'the ideas worth testing on Qwen4), `r99_research_ds4.md` (DwarfStar: no Vulkan/Windows/IQ3_XXS, 23+ GiB models; MTP predictor cache-only prefill, 2/3-row chained verify, in-kernel GDN/KV snapshots, 98,304-token draft-head subset, DSpark acceptance scheduler, QSA radix top-k, ABBA/CI measurement method) and `r99_research_prior_art.md`', 1)
    return s

rw('docs/MUSE_LAYER_OFFLOAD.md', muse)

def m6(s):
    s = s.replace('Status: **round 98 done:', 'Status: **round 99 done: SWA ring wrap live-verified at ~2160 tokens + incremental KV sync for long-context speculation.** p2 x40 prompt (2160 tokens, ctx 4096): hybrid prompt 136.4 s (15.8 tok/s), steps 332.8/277.7/283.1 ms (first includes full ring sync ~53 ms; ring slots 114..2161 wrap exercised), ids [200007,200022,140680,328]; CPU-only prompt 155.1 s, steps 464.2/457.5/461.9 ms, same ids -> hybrid 1.62x steady, 1.14x prompt. `upload_kv_all(from,pos)`: SWA starts at max(from, pos+1-cache_len), staging in token order, runs split at ring wrap; full layers [from,pos); `sync_gpu_kv` passes gpu_kv_pos when valid <=pos (spec verify), else 0 (prefill/restore). Ring prompt-lookup (--spec prompt --spec-k 4, max-new 12): prompt 135.9 s; 4512.9 ms decode (376.1/token), 5 drafted/1 accepted; ids greedy exact; first decode step 327.9 ms (full 2161-token sync), later delta steps 271.8-289.5 ms. 2k+ context overhead vs 973: +12 ms GPU attention (qkv 60.6 vs 48.5), +15 ms CPU-layer host attention (34.5 vs 19.8). Swap readiness: device scoring already picks RX 6600 XT, VRAM fit dynamic, no 6600M constants; XT expected ~2x GPU read ceiling (105-112 -> ~200-218 GB/s) automatically. ds4 research report added (`r99_research_ds4.md`). Tests green: engine 45 + 9 ignored, gguf 7, model 1, serve 6, tokenizer 2. **round 98 done: batched KV sync + parallel host attention/SiLU + fixed per-step metric + GPU ceiling probe.**', 1)
    old = '- Round 98: batched Muse KV sync, parallel host attention/SiLU, metric fix, GPU bandwidth probe.'
    assert old in s
    s = s.replace(old, '''- Round 99: SWA ring wrap live-verified at ~2160 tokens + incremental KV sync for long-context speculation.
  - Hybrid p2 x40 prompt (2160 tokens, ctx 4096, default 31+GPU head): prompt 136.4 s (15.8 tok/s), steps pos 2161/2162/2163 = 332.8/277.7/283.1 ms (first includes full ring KV sync ~53 ms), qkv 60.3-61.6, attn 34.2-35.0, ffn 170-178, head 11.5-12.7; ids [200007,200022,140680,328]. CPU-only: prompt 155.1 s (13.9 tok/s), steps 464.2/457.5/461.9 (avg 461.6), same ids -> hybrid 1.62x steady, 1.14x prompt.
  - Ring geometry: pos 2161, cache_len 2048 -> start=114, s0=114; upload_kv_all staged tokens 114..2160 as ranges [114,2048)+[0,113) (2047 rows); qkprep wrote slot 2161%2048=113; muse_attn scanned 114..=2161 ring slots. Ring write/read/sync consistent across wrap.
  - 2k+ cost vs 973: qkv 60.6 vs 48.5 (+12 ms GPU attention), attn 34.5 vs 19.8 (+15 ms CPU-layer host attention).
  - `upload_kv_all(kc, vc, from, pos)`: SWA effective start = max(from, pos+1-cache_len); tokens staged in token order; runs split at ring wraps (<=2); full layers [from,pos); no-op when from>=pos. `sync_gpu_kv` passes from=gpu_kv_pos when valid <=pos (spec verify: only accepted draft rows), else 0 (prefill from scratch / threshold crossing / restore; gpu_kv_pos==MAX stale).
  - Ring prompt-lookup (ctx 4096, 2160-token prompt, --spec prompt --spec-k 4 --max-new 12): prompt 135.9 s; decode 4512.9 ms (376.1 ms/token), drafted 5 / accepted 1 (20%); ids [200007,200022,140680,328,76976,200023,954,7202,27756,92637,67072,1278] (first 4 = plain ring, greedy exact). First decode step pos=2161 327.9 ms (full 2161-token sync), subsequent decode steps 271.8-289.5 ms (delta sync); at 20% acceptance long-ctx prompt-lookup is slower than plain decode (376 vs ~280 ms/token) - verify still CPU.
  - Swap readiness: `Vulkan::new` scores name "6600"/AMD discrete -> RX 6600 XT auto-selected; VRAM fit reads VK_EXT_memory_budget at open; no 6600M constants. Expected XT uplift: GPU read ceiling 105-112 -> ~200-218 GB/s (desktop 6600 llm.asm), ~70 ms GPU portion of 239 ms short step -> ~35-45 ms (~205-215 ms/step), CPU layers (~165 ms) then bottleneck.
  - Research report `r99_research_ds4.md` added (DwarfStar: no Vulkan/Windows/IQ3_XXS, 23+ GiB models; MTP predictor cache-only prefill, 2/3-row chained verify, in-kernel GDN/KV snapshots, 98,304-token draft-head subset, DSpark scheduler, QSA radix top-k, ABBA/CI methodology).
  - Parity/tests: ring ids hybrid=CPU; short/24-gen/p2/lookup 14/14/DFlash 14/14 exact (r98b_verify all, slightly different window: 241.4/236.9/240.6, lookup 3085 ms, DFlash 2165 ms). Workspace green: engine 45 + 9 ignored, gguf 7, model 1, serve 6, tokenizer 2. Qwen4 untouched (Muse-only change; prior round re-verified).
- Round 98: batched Muse KV sync, parallel host attention/SiLU, metric fix, GPU bandwidth probe.''', 1)
    old = '\n## 3. Results (same measurement window; GW2 sharing the GPU)'
    assert old in s
    sec = '''
### 2.103 Round 99: SWA ring wrap live-verified (>2048 tokens) + incremental KV sync for long-context speculation

**What.** Follow-up to round 98 ([docs/MUSE_LAYER_OFFLOAD.md](MUSE_LAYER_OFFLOAD.md)).
- Ring-wrap test: p2 x40 prompt (~2160 tokens, `--ctx 4096`) on hybrid default
  and CPU-only; exercises SWA `cache_len` 2048 wrap (`start = pos+1-2048`,
  `pos % 2048` slot, 2-range ring upload, `muse_attn` ring scan).
- `upload_kv_all(kc, vc, from, pos)`: SWA effective start
  `max(from, pos+1-cache_len)`, tokens staged in token order, copy runs split at
  ring wraps (<=2 ranges); full layers copy `[from, pos)`; no-op when
  `from >= pos`. `sync_gpu_kv` passes `gpu_kv_pos` when valid `<= pos`
  (speculative verify: only accepted draft rows missing), else `0` (prefill
  from scratch, threshold crossing, snapshot restore).

**Results.** Hybrid 2160-token prompt: **136.4 s** prefill (15.8 tok/s); steps
**332.8 / 277.7 / 283.1 ms** (first includes full ring sync ~53 ms), qkv
60.3-61.6, attn 34.2-35.0, ffn 170-178, head 11.5-12.7; ids
`[200007,200022,140680,328]`. CPU-only: 155.1 s prefill (13.9 tok/s); steps
**464.2 / 457.5 / 461.9 ms**; same ids -> hybrid **1.62x** steady, 1.14x
prompt. Ring wrap consistent: pos 2161, `start=114`, `s0=114`, staged 114..2160
as `[114,2048)+[0,113)`, qkprep slot 113, attn 114..=2161. 2k+ overhead vs 973:
+12 ms GPU attention (qkv 60.6 vs 48.5), +15 ms CPU-layer host attention
(34.5 vs 19.8). Ring prompt-lookup (--spec prompt --spec-k 4, max-new 12):
prompt 135.9 s; 4512.9 ms decode (376.1 ms/token), 5 drafted/1 accepted, ids
greedy exact; first decode step 327.9 ms (full 2161-token sync), later delta
steps 271.8-289.5 ms. At 20% acceptance long-ctx prompt-lookup is slower than
plain decode (verify still CPU).

**Swap readiness.** `Vulkan::new` already scores "6600"/AMD discrete (so a
6600 XT is picked automatically), VRAM fit reads `VK_EXT_memory_budget` at
open, and no code constant depends on the 6600M. Expected automatic uplift on
the XT: GPU read ceiling 105-112 -> ~200-218 GB/s (desktop 6600 per llm.asm),
so ~70 ms GPU portion -> ~35-45 ms (~205-215 ms/step short); CPU 21 layers
(~165 ms; CPU-only 409 vs llama CPU 380) become the bottleneck. Kernel layout
work stays queued until the measured ceiling moves.

**Verification.** Ring ids hybrid=CPU; short/24-gen/p2/prompt-lookup 14/14/
DFlash 14/14 exact (r98b_verify all: 241.4/236.9/240.6 ms/step, lookup 3085 ms,
DFlash 2165 ms). Workspace green: engine **45 passed + 9 ignored**, gguf 7,
model 1, serve 6, tokenizer 2. Qwen4 untouched (Muse-only change; round-98
re-verification stands). Research report `r99_research_ds4.md` added.

## 3. Results (same measurement window; GW2 sharing the GPU)'''
    return s.replace(old, sec, 1)

rw('docs/M6_RESULTS.md', m6)

def readme(s):
    s = s.replace('rounds 1–68 done + rounds 70-98 Muse-Glimmer', 'rounds 1–68 done + rounds 70-99 Muse-Glimmer', 1)
    s = s.replace('**Muse-Glimmer-1.5-30B text decoder + vision + DFlash2 speculation + tiled prompt GEMM (rounds 70-98, CPU backend + Vulkan layer offload + GPU attention/KV).**',
                  '**Muse-Glimmer-1.5-30B text decoder + vision + DFlash2 speculation + tiled prompt GEMM (rounds 70-99, CPU backend + Vulkan layer offload + GPU attention/KV + ring/delta KV).**', 1)
    s = s.replace('- **Layer offload (rounds 95-98)**:', '- **Layer offload (rounds 95-99)**:', 1)
    old = '  details `docs/MUSE_LAYER_OFFLOAD.md`, M6 §2.102.\n\n- `inferdna2-model`'
    assert old in s
    s = s.replace(old, '''  details `docs/MUSE_LAYER_OFFLOAD.md`, M6 §2.102. Round 99 live-validates the
  SWA ring at ~2160 tokens (ctx 4096): hybrid prompt 136.4 s / steps 333, 278,
  283 ms vs CPU-only 155.1 s / 464, 458, 462 ms = 1.62x steady, ids
  `[200007,200022,140680,328]`; incremental `upload_kv_all(from, pos)` uploads
  only accepted draft rows after speculative verify (ring prompt-lookup first
  decode step 328 ms full sync, later 272-290 ms delta; 5 drafted/1 accepted;
  greedy ids exact). Ring probe: +12 ms GPU attention + 15 ms CPU-layer host
  attention at 2k+ vs 973. Swap-ready: `Vulkan::new` scores RX 6600/XT, VRAM
  fit is dynamic, no 6600M constants -> XT's ~2x GPU read bandwidth converts
  automatically (CPU 21 layers then bottleneck). Research:
  `r99_research_ds4.md`. M6 §2.103.

- `inferdna2-model`''', 1)
    s = s.replace('M6 sections 2.74-2.102', 'M6 sections 2.74-2.103', 1)
    old = 'Round 98 (Muse batched KV sync + parallel host path + metric fix): `upload_kv_all`'
    assert old in s
    s = s.replace(old, '''Round 99 (Muse ring wrap + delta KV sync): ~2160-token p2 x40 prompt at ctx
4096 (SWA ring wrap): hybrid prompt 136.4 s, steps 332.8/277.7/283.1 ms vs
CPU-only prompt 155.1 s, steps 464.2/457.5/461.9 = 1.62x steady, ids
`[200007,200022,140680,328]`; ring prompt-lookup (k4, 12 gen) first decode step
327.9 ms (full 2161-token sync) then 271.8-289.5 ms (delta sync of accepted
draft rows); 5 drafted/1 accepted, greedy exact; 2k+ costs +12 ms GPU attention
(qkv 60.6 vs 48.5) and +15 ms CPU-layer host attention (34.5 vs 19.8). Swap
readiness: device scoring picks RX 6600 XT, VRAM fit dynamic; XT ~2x GPU read
ceiling expected automatically. Preview: `--ngl 40`=38+CPU head at ctx 2048
gives 226.1/219.3/220.9 ms/step (short/p2/24-gen; ~8% faster than default;
short/p2 exact, 24-gen token 18 flips). ds4 research report.
M6 §2.103, `round99_handoff.md`.

Round 98 (Muse batched KV sync + parallel host path + metric fix): `upload_kv_all`''', 1)
    old = '- **Muse batched KV sync + parallel host path (round 98)**: `upload_kv_all`'
    assert old in s
    s = s.replace(old, '''- **Muse ring wrap + delta KV sync (round 99)**: ~2160-token p2 x40 at ctx
  4096 (ring wrap live): hybrid 136.4 s prompt / 278-333 ms steps vs CPU-only
  155.1 s / 458-464 ms (1.62x), ids exact; `upload_kv_all(from, pos)` delta sync
  after spec verify (ring lookup first decode 328 ms full sync, later 272-290 ms
  delta; greedy ids exact). 2k+ costs +12 ms GPU attention, +15 ms CPU-layer
  host attention. Swap readiness verified (6600 XT auto-selected, dynamic VRAM
  fit, no 6600M constants); XT expected ~2x GPU read automatically.
  `docs/MUSE_LAYER_OFFLOAD.md`, M6 §2.103 / `tools/ref/round99_handoff.md`.

- **Muse batched KV sync + parallel host path (round 98)**: `upload_kv_all`''', 1)
    s = s.replace('`r99_research_llm_asm.md`, `r99_research_aidevgen.md`,\n  `r99_research_prior_art.md`. M6', '`r99_research_llm_asm.md`, `r99_research_aidevgen.md`,\n  `r99_research_ds4.md`, `r99_research_prior_art.md`. M6', 1)
    return s

rw('README.md', readme)

def stretch(s):
    s = s.replace('# Stretch objective status (rounds 1-98)', '# Stretch objective status (rounds 1-99)', 1)
    s = s.replace('M6_RESULTS 2.29-2.102', 'M6_RESULTS 2.29-2.103', 1)
    s = s.replace('## 7. Muse-Glimmer-1.5-30B text decoder + vision + DFlash2 + tiled prompt GEMM + prompt-lookup speculation + Vulkan layer offload + GPU attention/KV + batched KV sync/parallel host path (rounds 70-98; CPU backend + Vulkan layer offload + GPU attention/KV)',
                  '## 7. Muse-Glimmer-1.5-30B text decoder + vision + DFlash2 + tiled prompt GEMM + prompt-lookup speculation + Vulkan layer offload + GPU attention/KV + batched/ring/delta KV sync (rounds 70-99; CPU backend + Vulkan layer offload + GPU attention/KV)', 1)
    old = '| Layer offload (rounds 95-98) |'
    li = s.index(old); le = s.index('\n', li)
    row = '''| Layer offload (rounds 95-99) | **Done; GPU attention/KV + ring/delta KV** | `muse_gpu.rs` + `--ngl` (default 31 + GPU head; head-first fit for <=32; `--ngl 40` 38 + CPU head at ctx 2048 / ~36 at 4096; `0` = CPU-only): first `ngl` layers' projections/FFN (IQ3_XXS/Q4_K) + optional 924 MiB Q5_K head on Vulkan; round 97 `muse_qkprep`/`muse_attn` run qk-norm/RoPE/KV write + causal GQA/SWA online-softmax attention + sigmoid gate + `wo` in one submit, per-layer VRAM KV (SWA ring/full), host KV canonical, dual path (host attention < 64 tokens, GPU >= 64). Round 98: batched `upload_kv_all` (one staging + one transfer submit; sync 1k ~20-24 ms vs ~130, first step 280 vs 256 steady; 220 ~12-19 vs ~50), `attention_par` (bit-identical head split; 1k attn 31-35 -> 19-20 ms; `INF_MUSE_ATTN_PAR=0`), parallel CPU-layer SiLU; `decode_steps` metric (N-1 non-spec; round-97 restated short16 272-280, 24-gen 265, DFlash 2563, long 316.4 vs CPU 437.9). Round 99: ring wrap live-verified at ~2160 tokens (ctx 4096): hybrid prompt 136.4 s, steps 333/278/283 ms vs CPU-only 155.1 s, 464/458/462 ms = 1.62x steady, ids `[200007,200022,140680,328]`; delta `upload_kv_all(from,pos)` (SWA max(from, pos+1-cl), runs split at wrap) uploads only accepted draft rows after spec verify (ring lookup first decode 328 ms full sync, later 272-290 ms; 5 drafted/1 accepted, greedy exact); 2k+ costs +12 ms GPU attention, +15 ms CPU-layer host attention. Quiet window: short16 238.5 vs CPU 409.1 (1.71x); 24-gen 241.0; p2 238.8; bench 239-242 vs CPU 411.5 (1.72x); 220 tokens 227-250 vs CPU 412-414 (1.72x); 970 tokens prompt 55.02 vs 55.33 s, steps 256-280 vs CPU 423-428 (1.60x); DFlash 14/14 2009 ms ≈ CPU-only 2017; lookup 14/14 2929 ms; `--ngl 40`=38+CPU head at ctx 2048: 226.1/219.3/220.9 (short/p2 exact, 24-gen token 18 flips). GPU probe ~105-112 GB/s ceiling this 6600M (desktop 6600 llm.asm 197-218); swap-ready: 6600 XT auto-selected, dynamic VRAM fit, no 6600M constants -> ~2x GPU read expected automatically. `docs/MUSE_LAYER_OFFLOAD.md`, M6 2.102/2.103. |'''
    s = s[:li] + row + s[le:]
    s = s.replace('`docs/MUSE_LAYER_OFFLOAD.md`, research reports `r99_research_llm_asm.md` / `r99_research_aidevgen.md` / `r99_research_prior_art.md`, per-round handoffs `tools/ref/round98_handoff.md`, `round*_handoff.md`',
                  '`docs/MUSE_LAYER_OFFLOAD.md`, research reports `r99_research_llm_asm.md` / `r99_research_aidevgen.md` / `r99_research_ds4.md` / `r99_research_prior_art.md`, per-round handoffs `tools/ref/round98_handoff.md`, `round99_handoff.md`, `round*_handoff.md`', 1)
    return s

rw('docs/STRETCH_STATUS.md', stretch)

def arch(s):
    s = s.rstrip() + '''

- **ADR-36 — SWA ring wrap validation and incremental KV sync for long-context
  speculation (round 99).** Follow-up to ADR-35.
  - Ring-wrap run: p2 x40 (~2160-token prompt, `--ctx 4096`) exercises SWA
    `cache_len` 2048 wrap end to end: `upload_kv_all` stages tokens 114..2160
    (pos 2161, `start = pos+1-cache_len`), copies ranges `[114, 2048)` +
    `[0, 113)` into the ring; `muse_qkprep` writes slot `pos % cache_len = 113`;
    `muse_attn` scans `114..=2161` slots. Hybrid prompt 136.4 s, steps
    332.8/277.7/283.1 ms (first includes full sync ~53 ms), ids
    `[200007,200022,140680,328]`; CPU-only prompt 155.1 s, steps
    464.2/457.5/461.9 ms, same ids -> hybrid 1.62x steady, 1.14x prompt.
    Context 2k+ vs 973 costs +12 ms GPU attention (qkv 60.6 vs 48.5) and
    +15 ms CPU-layer host attention (34.5 vs 19.8).
  - `upload_kv_all(kc, vc, from, pos)`: SWA effective start is
    `max(from, pos+1-cache_len)`; tokens staged in token order; copy runs split
    at ring wraps (<=2); full layers `[from, pos)`; no-op when `from >= pos`.
    `sync_gpu_kv` passes `gpu_kv_pos` when it is a valid position `<= pos`
    (speculative verify: only accepted draft rows are missing), else `0`
    (prefill from scratch, threshold crossing, snapshot restore; `MAX` stale).
  - Ring prompt-lookup (`--spec prompt --spec-k 4 --max-new 12`, ~2160 tokens):
    first decode step 327.9 ms (full 2161-token sync), later decode steps
    271.8-289.5 ms (delta sync); 5 drafted / 1 accepted (20%), greedy ids
    exact; at low acceptance long-ctx prompt-lookup is slower than plain decode
    (376 vs ~280 ms/token) because verify stays CPU.
  - Swap readiness: `Vulkan::new` scores "6600"/AMD discrete (picks RX 6600
    XT), VRAM fit reads `VK_EXT_memory_budget` at open, no 6600M-specific
    constants. Expected automatic uplift on the XT: GPU read ceiling 105-112 ->
    ~200-218 GB/s (`llm.asm` desktop 6600), converting the ~70 ms GPU portion
    of a 239 ms short step to ~35-45 ms; CPU 21 layers (~165 ms) then bind.
    Kernel layout work (IQ3_XXS SoA/4-row/256-WG, Q5_K head 4-row, fused
    gate+up+SwiGLU) stays queued until the measured ceiling moves; a startup
    bandwidth probe can choose layouts if needed. `r99_research_ds4.md` report
    added (no Vulkan/Windows/IQ3_XXS; MTP predictor cache-only prefill,
    chained verify, in-kernel state snapshots, draft-head subset, DSpark
    scheduler, ABBA/CI methodology are the transferable ideas).
'''
    return s

rw('docs/ARCHITECTURE.md', arch)

def ef(s):
    s = s.replace('## 4b. Example: muse-glimmer (rounds 70-98, CPU backend + Vulkan layer offload + GPU attention/KV + batched KV sync)',
                  '## 4b. Example: muse-glimmer (rounds 70-99, CPU backend + Vulkan layer offload + GPU attention/KV + ring/delta KV sync)', 1)
    old = '  `docs/MUSE_LAYER_OFFLOAD.md`; M6 2.102 / `round98_handoff.md`.'
    assert old in s
    s = s.replace(old, old + '''
- Round 99 Muse SWA ring wrap + incremental KV sync: ~2160-token p2 x40 prompt
  at ctx 4096 (ring `cache_len` 2048 wrap): hybrid prompt 136.4 s, steps
  332.8/277.7/283.1 ms (first includes full ring sync ~53 ms) vs CPU-only
  155.1 s / 464.2/457.5/461.9 ms = 1.62x steady, ids
  `[200007,200022,140680,328]` match; ring slots 114..2161 exercised
  (upload 2 ranges [114,2048)+[0,113), qkprep slot 113, attn 114..=2161).
  `upload_kv_all(from, pos)`: SWA start `max(from, pos+1-cache_len)`, runs split
  at wrap, full `[from, pos)`, no-op if `from >= pos`; `sync_gpu_kv` uses
  `gpu_kv_pos` when valid `<= pos` (spec verify: only accepted draft rows),
  else 0. Ring prompt-lookup (k4, 12 gen): first decode step 327.9 ms (full
  sync), later 271.8-289.5 ms (delta), 5 drafted/1 accepted, greedy ids exact;
  low acceptance makes long-ctx prompt-lookup slower than plain decode (376 vs
  ~280 ms/token, verify still CPU). 2k+ costs +12 ms GPU attention (qkv 60.6 vs
  48.5) and +15 ms CPU-layer host attention (34.5 vs 19.8). Swap-ready: RX 6600
  XT auto-selected, dynamic VRAM fit, no 6600M constants; XT's ~2x GPU read
  ceiling should convert automatically (CPU layers then bottleneck). Details
  `docs/MUSE_LAYER_OFFLOAD.md`; M6 2.103 / `round99_handoff.md`.''', 1)
    return s

rw('docs/ENGINE_FLOW.md', ef)

def oracle(s):
    s = s.rstrip() + '''

## Round 99: Muse-only ring wrap + delta KV sync; Qwen4 unchanged
- Round 99 changes `muse_cpu.rs`/`muse_gpu.rs` only (`upload_kv_all(from, pos)`
  and `sync_gpu_kv` delta) plus docs/research; no shader or shared-kernel
  changes. Qwen4 was re-verified in round 98 on the same binary/profile (ids
  `[11751,13,561,6511,314,9338,369,11751]`, logits 17.591295/16.203796/
  16.121712) and is unaffected. Ignored oracle tests still hardcode the old
  model path.
'''
    return s

rw('docs/QWEN4_ORACLE.md', oracle)

for path, txt in [
    ('docs/REQUIREMENTS.md', '''

**Round 99 (Muse SWA ring wrap + incremental KV sync; M6 2.103).** ~2160-token p2 x40 prompt at ctx 4096 (ring `cache_len` 2048 wrap): hybrid prompt 136.4 s (15.8 tok/s), steps 332.8/277.7/283.1 ms (first includes full sync ~53 ms) vs CPU-only prompt 155.1 s, steps 464.2/457.5/461.9 = 1.62x steady, ids `[200007,200022,140680,328]` match; ring slots 114..2161 exercised. `upload_kv_all(kc, vc, from, pos)`: SWA start `max(from, pos+1-cache_len)`, staging token order, runs split at ring wrap (<=2), full `[from,pos)`, no-op when `from>=pos`; `sync_gpu_kv` passes `gpu_kv_pos` when valid `<= pos` (spec verify only accepted rows), else 0. Ring prompt-lookup (k4, 12 gen): prompt 135.9 s, decode 4512.9 ms (376.1/token), 5 drafted/1 accepted, greedy ids exact; first decode step 327.9 ms (full 2161-token sync), later 271.8-289.5 ms (delta). 2k+ costs +12 ms GPU attention (qkv 60.6 vs 48.5), +15 ms CPU-layer host attention (34.5 vs 19.8). Swap-ready: RX 6600 XT auto-selected, dynamic VRAM fit, no 6600M constants; XT ~2x GPU read expected automatically. `r99_research_ds4.md` added. Tests green (engine 45 + 9 ignored). `tools/ref/round99_handoff.md`.
'''),
    ('docs/IMPLEMENTATION_PLAN.md', '''

**Round 99 (Muse SWA ring wrap + incremental KV sync; M6 2.103).** `muse_gpu.rs` `upload_kv_all(from, pos)` (SWA effective start, wrap-run split, full prefix, no-op), `muse_cpu.rs` `sync_gpu_kv` delta from `gpu_kv_pos` when valid; docs/MUSE_LAYER_OFFLOAD.md round-99 section; research/round99_handoff.md. Ring 2160-token test: hybrid prompt 136.4 s, steps 333/278/283 vs CPU 155.1 s, 464/458/462 (1.62x), ids match; ring lookup delta sync works (first step 328 ms full, later 272-290 ms).
'''),
    ('docs/m6_validation.txt', '''

Round 99 (Muse SWA ring wrap + incremental KV sync; M6 2.103)
- Ring test: p2 x40 (~2160 tokens, --ctx 4096) at long ctx 4096:
  hybrid default 31+GPU head: prompt 136403.5 ms (15.8 tok/s); steps pos=2161
  332.8ms (qkv 61.6, attn 35.0, ffn 177.9, head 12.6), pos=2162 277.7
  (60.3/34.2/170.3/12.7), pos=2163 283.1 (60.5/34.2/176.8/11.5); ids
  [200007,200022,140680,328].
  CPU-only: prompt 155123.3 ms (13.9 tok/s); steps 464.2 (qkv 54.7, attn 79.1,
  ffn 301.7, head 28.5), 457.5 (53.2/78.7/296.4/29.0), 461.9
  (54.8/78.2/300.4/28.3); ids same. Hybrid/CPU = 1.62x steady, 1.14x prompt.
- Ring geometry: pos 2161, cache_len 2048 -> start=114, s0=114; upload staged
  tokens 114..2160 as ranges [114,2048)+[0,113) (2047 rows); qkprep slot 113;
  muse_attn scanned 114..=2161.
- upload_kv_all(kc,vc,from,pos): SWA start=max(from,pos+1-cache_len), token-order
  staging, runs split at wrap (<=2), full [from,pos), no-op when from>=pos.
  sync_gpu_kv: from=gpu_kv_pos if valid ( != MAX && <=pos) else 0.
- Ring prompt-lookup (ctx 4096, 2160-token prompt, --spec prompt --spec-k 4,
  --max-new 12): prompt 135873.7 ms; decode 4512.9 ms (376.1 ms/token);
  drafted 5 / accepted 1 (20%); ids [200007,200022,140680,328,76976,200023,954,
  7202,27756,92637,67072,1278]. Decode steps pos=2161..2169,2171: 327.9 first
  (full 2161-token sync), then 271.8-289.5 (delta sync of accepted rows). At
  20% acceptance long-ctx spec slower than plain decode (376 vs ~280/token);
  verify still CPU.
- 2k+ overhead vs 973: qkv 60.6 vs 48.5 (+12 ms GPU attention); attn 34.5 vs
  19.8 (+15 ms CPU-layer host attention).
- Parity re-check with new binary (r98b_verify all, slightly different window):
  short16 241.4, CPU 412.1; 24-gen 236.9; p2 240.6; lookup 14/14 3085.3 ms;
  DFlash 14/14 2165.1 ms; all ids exact.
- Swap readiness: Vulkan::new scores name "6600"/AMD discrete -> RX 6600 XT
  auto-selected; VRAM fit from VK_EXT_memory_budget at open; no 6600M constants;
  expected XT uplift ~2x GPU read ceiling (105-112 -> ~200-218 GB/s) automatic;
  CPU 21 layers (~165 ms) then bottleneck. `--ngl 40` at ctx 2048 = 38+CPU head:
  short 226.1 / p2 219.3 / 24-gen 220.9 ms/step vs default 245.6/238.8/241.0;
  short/p2 exact, 24-gen token 18 flips.
- Tests: cargo test --release --workspace green: engine 45 + 9 ignored, gguf 7,
  model 1, serve 6, tokenizer 2. Qwen4 untouched (Muse-only change).
- Docs: docs/MUSE_LAYER_OFFLOAD.md rounds 95-99, M6 2.103, README/STRETCH/
  ARCHITECTURE ADR-36/ENGINE_FLOW/QWEN4_ORACLE/REQUIREMENTS/IMPLEMENTATION_PLAN/
  capabilities, round99_handoff.md, research r99_research_ds4.md.
'''),
]:
    with open(path, 'a', encoding='utf-8', newline='') as f:
        f.write(txt)

# capabilities card: append ring/delta note before closing docs reference
p = r'S:\work\inf\crates\inferdna2-engine\src\capabilities.rs'
s = open(p, encoding='utf-8').read()
old = '; see docs/MUSE_LAYER_OFFLOAD.md" },'
new = '; ring wrap live-verified at ~2160 tokens (ctx 4096; hybrid 278-333 vs CPU 458-464 ms/step, prompt 136.4 vs 155.1 s); delta KV sync uploads only accepted draft rows after spec verify; swap-ready for RX 6600 XT (auto device pick, dynamic VRAM fit, no 6600M constants); see docs/MUSE_LAYER_OFFLOAD.md" },'
if old in s:
    s = s.replace(old, new, 1)
    open(p, 'w', encoding='utf-8', newline='').write(s)
    print('cap updated')
else:
    print('cap anchor not found')

print('r99 docs updated')
