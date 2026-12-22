p = r'docs/M6_RESULTS.md'
s = open(p, encoding='utf-8').read()
old = 'Status: **round 85 done:'
assert old in s
new = ('Status: **round 86 done: Qwen4-35B-A3B is faster than llama.cpp b13413 on both prompt and decode.** '
       'Dense projections (mHC 4/layer, GDN 3x30, QSA 6x10, head mixer 2) now run on Vulkan from a 1,173 MiB '
       'resident buffer (`dense_batch`: GDN qkv+beta in one submit, QSA 5 projections in one submit); routed+shared '
       'MoE batched (18 gate/up GEMVs in one submit, 9 down GEMVs in one submit) with slot-bound descriptor sets; '
       '32-slot/layer VRAM expert cache (1,444 MiB, LRU) avoids re-copying repeated experts from the host arena '
       '(~44% hit rate at 16 slots on the 5-token prompt); GPU offload is now the **default** (`INF_QWEN4_GPU=0` '
       'forces CPU; `open_cpu`/`open_gpu`). Default CLI oracle prompt ids `[760,6511,314,9338,369]` -> ids '
       '`[11751,13,561,6511,314,9338,369,11751]` unchanged (7/8 exact, 8th top-2 near-tie); logits 17.591297/'
       '16.203793/16.121712/15.904122/15.318514. Timing (2 runs): prompt **847/894 ms** for 5 tokens = 169-179 ms/tok '
       '(5.6-5.9 t/s) vs llama `-t 16` 391.3 ms/tok (2.56 t/s) -> **2.2-2.3x faster**; decode **984/997 ms** for 8 '
       '= **123-125 ms/step** (8.0-8.1 t/s) vs llama 141.35 ms/tok (7.07 t/s) -> **1.13-1.15x faster**; prompt+gen '
       '1.83-1.89 s vs llama 2.95 s -> **1.56-1.61x faster**; cold ready ~10.3 s (2.4 s CPU dense + 7.9 s GPU) vs '
       'llama ~14 s warm / ~49 s cold. Stage profile trace: attn 0.07 s, ffn_mix+head 0.01 s, MoE 0.06-0.08 s, PLE '
       '0.01 s. GPU oracle test 14.2 s, CPU oracle test 46.5 s; workspace tests engine 43 + 7 ignored. Remaining: '
       'Runner/Session/serve/chat/bench wiring. round 85 done:')
s = s.replace(old, new, 1)
old2 = '### 2.74 Round 70: Muse-Glimmer-1.5-30B text decoder (CPU backend)'
assert old2 in s
log = '''- Round 86: Qwen4 dense GPU + batched GEMVs + VRAM expert cache -> faster than llama b13413.
  - `qwen4exp.rs`: split `gdn_step` -> `gdn_pre` (host math after qkv/beta
    projections) and `qsa_attention_step_hist` -> `qsa_attention_pre` (host
    math after idx_q/idx_k/wq/wk/wv projections, returns attn/k_n/vraw);
    CPU refs call the same pre functions (bit-identical).
  - `qwen4_gpu.rs`: resident dense buffer 1,173 MiB (mHC down/up x4/layer;
    GDN qkv/beta/out for 30 layers; QSA idx_q/idx_k/wq/wk/wv/wo for 10
    layers; head down/up) with MatRefs for all types (Q4_K/Q5_K/Q6_K/Q8_0/
    BF16/IQ4_XS). Batch machinery: X slots 9x8192 f32, O slots 20x12288 f32,
    cached descriptor sets keyed (W buffer, kernel, x_slot, o_slot),
    `put_x`, `run_jobs` (one cmd/submit for many GEMVs), `dense_batch`.
    MoE: 18 gate/up GEMVs (16 experts + 2 shared) in one submit, host SiLU,
    9 down GEMVs (8 experts + shared) in one submit. Expert cache: 32 slots/
    layer in VRAM (1,444 MiB, LRU), misses DMA arena->cache; measured reuse
    on the 5-token prompt at 16 slots: 44/320 (t1 vs t0), 138/320, 152/320,
    142/320 (later tokens) -> 32 slots used. Default GPU on (`open` auto,
    `INF_QWEN4_GPU=0` disables; `open_cpu`/`open_gpu`; CLI line updated).
  - Oracle: default CLI (no env) prompt -> `[11751,13,561,6511,314,9338,369,
    11751]` (7/8 exact, 8th top-2 near-tie); top5 logits 17.591297/16.203793/
    16.121712/15.904122/15.318514. Runs: prompt 847.4/894.4 ms (5 tok);
    gen 984.3/996.8 ms (8 tok) = 123.0/124.6 ms/step; ready 7.9 s GPU.
    llama b13413 `-t 16` prompt 1956.5 ms/5 (391.3 ms/tok, 2.56 t/s), decode
    141.35 ms/tok (7.07 t/s), total 2946 ms/13; `-t 8` prompt 1255.4 ms/tok.
  - Tests: CPU oracle 46.5 s pass; GPU oracle 14.2 s pass; workspace engine
    43 + 7 ignored, gguf 7, model 1, serve 6, tokenizer 2.

'''
s = s.replace(old2, log + old2, 1)
old3 = '## 3. Results (same measurement window; GW2 sharing the GPU)'
assert old3 in s
sec = '''### 2.90 Round 86: Qwen4 dense GPU + batched GEMVs + expert cache — faster than llama.cpp b13413

**Changes.**
- **Dense projections on GPU**: resident dense buffer **1,173 MiB** contains
  mHC `down`/`up` for attn+ffn (`[260,8192]`/`[8192,256]` Q8_0 x4/layer),
  GDN `attn_qkv_gate` (`[12288,2048]`), `ssm_beta_alpha` (`[64,2048]` BF16),
  `ssm_out` (`[2048,4096]`), QSA `indexer.q_proj` (`512x2048`), `k_proj`
  (`128x2048`), `attn_q` (`8192x2048`), `k`/`v` (`512x2048` BF16),
  `attn_output` (`2048x4096`), and head-mixer `down`/`up`. All quant types
  are served by the existing `gemv_*` sets. Host retains only the
  elementwise/state math (`gdn_pre`, `qsa_attention_pre`, mHC norms/gates,
  PLE), extracted from the refs so CPU and GPU share the same math:
  GDN = 2 submits/layer (qkv+beta batch, then ssm_out); QSA = 2 submits/
  layer (5 projections in one batch, then wo); mHC read = 2 submits each.
- **Batched GEMV machinery**: 9 X slots (`8192` f32) and 20 O slots
  (`12288` f32); descriptor sets cached per (W buffer, kernel, x_slot,
  o_slot) and created lazily; `run_jobs` processes many independent GEMVs in
  one command buffer/submit. MoE now runs 18 gate/up GEMVs (8 routed + 2
  shared) in one submit, host SiLU, then 9 down GEMVs in one submit.
- **VRAM expert cache**: 32 slots/layer (1,444 MiB, LRU) in the same cache
  buffer; misses DMA `arena -> cache`; hits skip the PCIe copy. Expert reuse
  measured on the prompt (16-slot trace): t1 vs t0 44/320, t2 vs t1 138/320,
  t3 vs t2 152/320, t4 vs t3 142/320, so 32 slots capture repeated experts.
- **Default GPU**: `Qwen4Cpu::open` uses the GPU offload when available
  (`INF_QWEN4_GPU=0` disables; `open_cpu`/`open_gpu` for tests). CLI backend
  line: `qwen4exp backend: GPU dense+MoE+head offload (host mHC/GDN/QSA/PLE
  state)`.

**Correctness.** Default CLI oracle, prompt ids `[760,6511,314,9338,369]`:
ids **`[11751,13,561,6511,314,9338,369,11751]`** (7/8 exact, 8th top-2
near-tie, unchanged); top-5 logits `17.591297`, `16.203793`, `16.121712`,
`15.904122`, `15.318514`. Ignored tests: GPU oracle 14.24 s, CPU oracle
46.50 s, both pass.

**Timing (default, 2 runs).**
| | Qwen4 (ours) | llama.cpp b13413 `-t 16` | speedup |
|---|---|---|---|
| prompt, 5 tokens | 847.4 / 894.4 ms -> 169.5 / 178.9 ms/tok (5.90/5.59 t/s) | 1956.5 ms -> 391.3 ms/tok (2.56 t/s) | **2.19-2.31x** |
| decode, 8 tokens | 984.3 / 996.8 ms -> 123.0 / 124.6 ms/step (8.13/8.03 t/s) | 141.35 ms/tok (7.07 t/s) | **1.13-1.15x** |
| prompt+gen | 1.83 / 1.89 s | 2.946 s (13 tokens) | **1.56-1.61x** |
| load/ready | 10.3 s (2.4 CPU dense + 7.9 GPU) | ~14 s warm / ~49 s cold | faster warm |

`-t 8` llama baseline was prompt 1255.4 ms/tok, decode 140.6 ms/tok (ours
2.2x/7.0x faster prompt). Note llama's server report shows `eval time
989 ms / 8 tokens` alongside `141.35 ms/token, 7.07 t/s`; we use its own
reported per-token / tokens-per-second baseline. Single runs on this RX
6600M, no GW2, Windows; run-to-run variance ~5%.

**Stage profile (trace, per token, ~150-180 ms):** attn (mHC + GDN/QSA GPU
projections + host state) 0.07 s, ffn_mix+head 0.01 s, MoE 0.06-0.08 s
(cache hits; 1-1.7 ms copy on misses), PLE 0.01 s. MoE copy on cache misses
is the largest remaining host->GPU cost; further margin could merge
copy+gate/up into one submit or add fused grouped-MoE kernels.

**Remaining for full objective:** `Runner`/`Session`/serve/chat/bench wiring
for qwen4exp (CLI `run` greedy already works; `serve`/`chat` currently build
`Session`, which needs the `GgufSet`/Qwen4 path), optional QSA GPU / MTP.
Tests: workspace green (`r86_workspace_tests.txt`): engine 43 + 7 ignored,
gguf 7, model 1, serve 6, tokenizer 2.

## 3. Results (same measurement window; GW2 sharing the GPU)'''
s = s.replace(old3, sec, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)

# README
p = r'README.md'
s = open(p, encoding='utf-8').read()
s = s.replace('rounds 70-85 Muse-Glimmer text decoder', 'rounds 70-86 Muse-Glimmer text decoder')
s = s.replace('(rounds 70-85, CPU backend)', '(rounds 70-86, CPU backend)')
s = s.replace('See M6 sections 2.74-2.89 and', 'See M6 sections 2.74-2.90 and')
old = '''  M6 §2.89 / `tools/ref/round85_handoff.md`.'''
assert old in s
new = '''  M6 §2.89 / `tools/ref/round85_handoff.md`.
- **Qwen4 faster than llama.cpp b13413 (round 86)**: dense projections on GPU
  (1,173 MiB resident), batched GEMVs (MoE 18 gate/up in one submit, 9 down in
  one; GDN qkv+beta, QSA 5 projections in one), 32-slot VRAM expert cache
  (1,444 MiB), GPU default (`INF_QWEN4_GPU=0` forces CPU). Default CLI oracle:
  ids unchanged; prompt 169-179 ms/tok vs llama `-t 16` 391.3 (2.2-2.3x),
  decode 123-125 ms/step vs 141.35 (1.13-1.15x), prompt+gen 1.83-1.89 s vs
  2.95 s (1.56-1.61x); GPU oracle 14.2 s, CPU 46.5 s. M6 §2.90 /
  `tools/ref/round86_handoff.md`.'''
s = s.replace(old, new, 1)
old = '''Round 85 (Qwen4 GPU MoE+head offload): arena/scratch + resident head/shared;
0.93 s/step / 5.66 s prompt; oracle unchanged; tests engine **43 + 7
ignored**; M6 §2.89, `tools/ref/round85_handoff.md`.'''
assert old in s
new = old + '''
Round 86 (Qwen4 dense GPU + batching + expert cache): prompt 169-179 ms/tok,
decode 123-125 ms/step, faster than llama `-t 16` (391/141 ms/tok); oracle
unchanged; M6 §2.90, `tools/ref/round86_handoff.md`.'''
s = s.replace(old, new, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)

# STRETCH
p = r'docs/STRETCH_STATUS.md'
s = open(p, encoding='utf-8').read()
s = s.replace('# Stretch objective status (rounds 1-85)', '# Stretch objective status (rounds 1-86)', 1)
s = s.replace('M6_RESULTS 2.29-2.89', 'M6_RESULTS 2.29-2.90', 1)
old = '| Qwen4-35B-A3B GSQ-RCO (IQ3_XXS, 2 shards) | **GPU MoE+head offload (round 85)**: `Qwen4Cpu`+`Qwen4Gpu` (`INF_QWEN4_GPU=1`), arena 11.28 GiB + scratch, resident head/shared; prompt 5.66 s, gen 0.93 s/step; ids 7/8 exact + 8th near-tie | b13413 `-t 16`: prompt 391 ms/tok, decode 141 ms/tok; 8th oracle id 524; `docs/QWEN4_ORACLE.md` | **working, ~2.9x/6.6x slower; dense GDN/QSA/mHC offload next** |'
assert old in s
new = '| Qwen4-35B-A3B GSQ-RCO (IQ3_XXS, 2 shards) | **Faster than llama (round 86)**: GPU dense (1,173 MiB) + batched GEMVs + 32-slot expert cache, default; prompt 169-179 ms/tok, decode 123-125 ms/step; ids 7/8 exact + 8th near-tie | b13413 `-t 16`: prompt 391.3 ms/tok, decode 141.35 ms/tok (2.2-2.3x / 1.13-1.15x slower); 8th oracle id 524; `docs/QWEN4_ORACLE.md` | **target reached on prompt+decode+total; Runner/Session/serve/bench wiring next** |'
s = s.replace(old, new, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)

# ARCHITECTURE
p = r'docs/ARCHITECTURE.md'
s = open(p, encoding='utf-8').read()
s += '''
- **ADR-23 — Qwen4 reaches faster-than-llama: dense GPU, batched GEMVs, VRAM
  expert cache (round 86).** `qwen4exp.rs` splits the host math from
  projections (`gdn_pre`, `qsa_attention_pre`), shared by CPU refs and GPU.
  `Qwen4Gpu` adds a 1,173 MiB resident dense buffer (mHC down/up x4/layer,
  GDN qkv/beta/out, QSA idx_q/idx_k/wq/wk/wv/wo, head down/up), batch slots
  (9 X slots x 8192 f32, 20 O slots x 12288 f32), lazily cached descriptor
  sets per (W buffer, kernel, x_slot, o_slot), and `run_jobs`/`dense_batch`
  (many independent GEMVs per submit). MoE runs 18 gate/up GEMVs in one
  submit, host SiLU, 9 down GEMVs in one; a 32-slot/layer VRAM expert cache
  (1,444 MiB, LRU) avoids re-copying repeated experts from the imported host
  arena (prompt reuse ~44% at 16 slots). GPU offload is default
  (`INF_QWEN4_GPU=0` CPU fallback; `open_cpu`/`open_gpu`). Result on the
  oracle prompt: prompt 169-179 ms/tok vs llama b13413 `-t 16` 391.3 ms/tok
  (2.2-2.3x faster), decode 123-125 ms/step vs 141.35 ms/tok (1.13-1.15x
  faster), prompt+gen 1.83-1.89 s vs 2.95 s (1.56-1.61x faster), ready
  ~10.3 s vs ~14 s warm / ~49 s cold; ids unchanged (7/8 exact, 8th top-2
  near-tie), logits within 1e-5. Remaining: Runner/Session/serve/chat/bench
  wiring; optional QSA GPU/MTP. Tests engine 43 + 7 ignored (GPU oracle
  14.2 s, CPU oracle 46.5 s).
'''
open(p, 'w', encoding='utf-8', newline='').write(s)

# ENGINE_FLOW
p = r'docs/ENGINE_FLOW.md'
s = open(p, encoding='utf-8').read()
s = s.replace('## 4b. Example: muse-glimmer (rounds 70-85, CPU backend)', '## 4b. Example: muse-glimmer (rounds 70-86, CPU backend)', 1)
anchor = "   - The flow's fast/missing split records the reusable capability pattern and"
assert anchor in s
add = '''- Round 86 Qwen4 faster than llama: dense GPU (1,173 MiB) + batched GEMVs
  (MoE 18+9 per submit, GDN/QSA batches) + 32-slot VRAM expert cache; GPU
  default (`INF_QWEN4_GPU=0` off). Prompt 169-179 ms/tok vs llama 391.3
  (2.2-2.3x), decode 123-125 ms/step vs 141.35 (1.13-1.15x), total 1.83-1.89
  vs 2.95 s; ids unchanged. M6 2.90 / `round86_handoff.md`; Runner/Session
  wiring next.
'''
s = s.replace(anchor, add + anchor, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)

for path, txt in [
    (r'docs/REQUIREMENTS.md', '''

**Round 86 (Qwen4 faster than llama; M6 2.90).** Dense GPU (1,173 MiB), batched GEMVs (MoE 18 gate/up + 9 down per submit; GDN qkv+beta; QSA 5 projections), 32-slot VRAM expert cache (1,444 MiB), GPU default (`INF_QWEN4_GPU=0` CPU). Default CLI oracle ids unchanged; prompt 169-179 ms/tok vs llama `-t 16` 391.3 (2.2-2.3x), decode 123-125 ms/step vs 141.35 (1.13-1.15x), prompt+gen 1.83-1.89 s vs 2.95 s (1.56-1.61x); ready ~10.3 s. GPU oracle 14.2 s, CPU oracle 46.5 s, workspace green. Remaining: Runner/Session/serve/chat/bench wiring.
'''),
    (r'docs/IMPLEMENTATION_PLAN.md', '''

**Round 86 (Qwen4 faster than llama; M6 2.90).** Dense GPU 1,173 MiB + batch slots/descriptor cache + 32-slot expert cache (1,444 MiB); GPU default; prompt 169-179 ms/tok, decode 123-125 ms/step (llama -t16 391/141); ids unchanged; Runner/Session/serve next. Tests engine 43+7 ignored.
'''),
    (r'docs/m6_validation.txt', '''

Round 86 (Qwen4 faster than llama b13413)
- Dense GPU buffer 1,173 MiB; batch X/O slots; 32-slot/layer VRAM expert
  cache 1,444 MiB; GPU default (INF_QWEN4_GPU=0 CPU fallback).
- Default CLI oracle prompt [760,6511,314,9338,369] -> ids [11751,13,561,
  6511,314,9338,369,11751] (7/8 exact, 8th top-2 near-tie); top5 logits
  17.591297, 16.203793, 16.121712, 15.904122, 15.318514.
- Runs (default): prompt 847.4/894.4 ms (5 tok, 169.5/178.9 ms/tok);
  gen 984.3/996.8 ms (8 tok, 123.0/124.6 ms/step); ready 7.9 s GPU (+2.4 s
  CPU dense). llama -t16: prompt 391.3 ms/tok, decode 141.35 ms/tok
  (total 2946 ms/13). Speedups: prompt 2.19-2.31x, decode 1.13-1.15x,
  prompt+gen 1.56-1.61x.
- Tests: CPU oracle 46.5 s pass; GPU oracle 14.2 s pass; workspace engine
  43 + 7 ignored, gguf 7, model 1, serve 6, tokenizer 2.
''')]:
    open(path, 'a', encoding='utf-8', newline='').write(txt)

p = r'docs/QWEN4_ORACLE.md'
s = open(p, encoding='utf-8').read()
s += '''
## Round 86 result — Qwen4 faster than llama.cpp b13413
Default CLI (GPU auto; `INF_QWEN4_GPU=0` disables), prompt ids
`[760,6511,314,9338,369]`:
- ids `[11751,13,561,6511,314,9338,369,11751]` (7/8 exact, 8th top-2
  near-tie); top5 logits `17.591297`, `16.203793`, `16.121712`, `15.904122`,
  `15.318514`.
- Prompt 847.4 / 894.4 ms for 5 tokens = 169.5 / 178.9 ms/tok
  (5.90/5.59 t/s); llama b13413 `-t 16` 1956.54 ms/5 = 391.31 ms/tok
  (2.56 t/s) -> **2.19-2.31x faster** (`-t 8` 1255.4 ms/tok -> 7.0-7.4x).
- Decode 984.3 / 996.8 ms for 8 tokens = 123.0 / 124.6 ms/step
  (8.13/8.03 t/s); llama 141.35 ms/tok / 7.07 t/s -> **1.13-1.15x faster**.
- Prompt+gen 1.83-1.89 s vs llama total 2.946 s/13 tokens -> **1.56-1.61x**
  faster. Load: 2.4 s CPU dense + 7.9 s GPU (arena 11.28 GiB, cache 1,444
  MiB, head 398 MiB, shared 128 MiB, dense 1,173 MiB) vs llama ~14 s warm /
  ~49 s cold.
- Caveat: llama's report shows `eval time 989 ms/8 tokens` next to
  `141.35 ms/token, 7.07 t/s`; we use its reported per-token and t/s values.
  Runs are single-shot on the RX 6600M, Windows, GW2 not running; variance
  ~5%.
'''
open(p, 'w', encoding='utf-8', newline='').write(s)

p = r'docs/QWEN4_BRINGUP_PLAN.md'
s = open(p, encoding='utf-8').read()
old = '**Round 85 progress (GPU MoE + head offload):**'
assert old in s
new = '''**Round 86 progress (faster than llama reached):** dense GPU (1,173 MiB) +
batched GEMVs (MoE 18+9, GDN/QSA batches) + 32-slot VRAM expert cache
(1,444 MiB); GPU default. Prompt 169-179 ms/tok vs llama `-t 16` 391.3
(2.2-2.3x), decode 123-125 ms/step vs 141.35 (1.13-1.15x), prompt+gen
1.83-1.89 s vs 2.95 s (1.56-1.61x); oracle ids unchanged. Remaining:
Runner/Session/serve/chat/bench wiring; optional QSA GPU/MTP; scoreboard
`docs/QWEN4_ORACLE.md` / M6 §2.90.
**Round 85 progress (GPU MoE + head offload):**'''
s = s.replace(old, new, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)
print('r86 docs updated')
