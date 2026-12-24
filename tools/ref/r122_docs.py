def rw(p, pairs):
    s = open(p, encoding='utf-8').read()
    for old, new in pairs:
        assert old in s, f'{p}: anchor not found: {old[:90]!r}'
        s = s.replace(old, new, 1)
    open(p, 'w', encoding='utf-8', newline='').write(s)


# ------------------------------------------------------------------ qwen4.md
rw('docs/MODELS/qwen4.md', [
    ('`INF_QWEN4_QSA_KV=f16` (or `INF_QWEN4_QSA_F16=1`) selects f16 history; `INF_QWEN4_QSA_GQA=1|auto` opts into GQA attention.',
     '`INF_QWEN4_QSA_KV=f16` (or `INF_QWEN4_QSA_F16=1`) selects f16 history; `INF_QWEN4_QSA_GQA=1|auto` opts into GQA attention. `INF_QWEN4_QSA_SPLIT=0` disables the round-122 split-K attention (default on, q8 only, `n_sel >= 64`, not with GQA); `INF_QWEN4_QSA_SPLITS=2..8` (default 4) picks the split count.'),
    ('`cargo test --release --workspace` (round 121: engine 60 passed + 13 ignored, gguf 10, model 3, serve 11, tokenizer 4).',
     '`cargo test --release --workspace` (round 122: engine 60 passed + 13 ignored, gguf 10, model 3, serve 11, tokenizer 4).'),
    ('| 2058-token prompt, ctx 4096 | prefill **57.2 s** (r117 headless; 60.5 s before), decode **35.5 ms/step** | 62.6 s, 37.4 ms/step | 127.3 s, 96.5 ms/step |',
     '| 2058-token prompt, ctx 4096 | prefill **52.6 s** (r122 split QSA; 56.9 s split-off, 60.5 s pre-r117), decode **32.7 ms/step** (36.7 split-off) | 62.6 s, 37.4 ms/step | 127.3 s, 96.5 ms/step |'),
    ('- Long context: GPU decode **2.7×** host (35.5 vs 96.5 ms/step), prefill **2.1×** (57.2 vs 127.3 s; round 117). GQA-shared is slower (2 WGs on 2 CUs, 2 barriers/cell; 16-WG K/V traffic is L1/L2/Infinity-cache-served), so default stays 16-WG.',
     '- Long context: GPU decode **3.0×** host (32.7 vs 96.5 ms/step), prefill **2.4×** (52.6 vs 127.3 s; round 122). GQA-shared is slower (2 WGs on 2 CUs, 2 barriers/cell; 16-WG K/V traffic is L1/L2/Infinity-cache-served), so default stays 16-WG; split-K replaced it for the default q8 path.'),
    ('- Earlier llama.cpp b13413 baselines on this box (r88/r90 windows): CPU-only `-ngl 0` ~66–70 ms/token prompt, ~103–108 ms/token decode; `-ngl 99` ~140 ms/token decode (experts spill); full tables in [QWEN4_ORACLE.md](../HISTORY/QWEN4_ORACLE.md).',
     '- **Split-K QSA attention (round 122):** `qsa_attend_split.comp` splits the selected cells across `N` WGs per query head (default 4 → 16×4 = 64 WGs) and writes partial `(bmax, sum, V[256])` records; `qsa_attend_merge.comp` combines them and applies the output gate (`qsa_attend`/f16/GQA remain fallbacks). `qsa_gpu_bench` (per layer incl. prep+select+attend+readback): pos 1000 **1226.8 → 505.4 µs**, pos 2040 **2402.8 → 889.5 µs** with split=4 (split=2 762.6/1373.4; split=8 537.2/880.9); maxdiff vs 16-WG **1.6–3.0e-7** (validated dense 50/200/1000/2040). Production A/B (same window): 2058-token prefill **56.94 → 52.56 s** (−4.38 s, −7.7 %), decode at 2058 **36.7 → 32.7 ms/step** (−10.9 %); 512-token prompt 13.46 → 13.16 s (−2.3 %, only cells ≥64 split); outputs identical (8-gen `" Paris. The capital of France is Paris"`, 2058 2-gen `" The capital"`).\n- Earlier llama.cpp b13413 baselines on this box (r88/r90 windows): CPU-only `-ngl 0` ~66–70 ms/token prompt, ~103–108 ms/token decode; `-ngl 99` ~140 ms/token decode (experts spill); full tables in [QWEN4_ORACLE.md](../HISTORY/QWEN4_ORACLE.md).'),
    ('- **No prompt batching**: prefill is still token-by-token; round 117 removed the per-token head/readback for non-final prompt tokens (2058 tokens = **57.2 s** GPU, 127.3 s host; 512 tokens 13.54 s). Remaining: batch B=8..32 on the existing 16-token GEMMs (only BF16 GEMM missing) + grouped token-expert loads (2058-token estimate ~12–20 s), row-oriented QSA attention (8 query heads/KV head, 16 cells × 16 residues, split-K; attacks decode 35.5 ms and verify rows), and tiled/radix `qsa_select` for ≥4k (PolyStrata RDNA1 +27.4 % at 157k). 5-token ~284 ms and 48-gen ~32.5–33.2 ms/step are steady-state.',
     '- **No prompt batching**: prefill is still token-by-token; round 117 removed the per-token head/readback for non-final prompt tokens and round 122 added split-K QSA attention (2058 tokens = **52.6 s** GPU, 127.3 s host; 512 tokens 13.16 s). Remaining: batch B=8..32 on the existing 16-token GEMMs (only BF16 GEMM missing) + grouped token-expert loads (2058-token estimate ~12–20 s), further QSA attention work (8 query heads/KV head row-oriented geometry, 16 cells × 16 residues; attacks decode 32.7 ms at 2k and verify rows), and tiled/radix `qsa_select` for ≥4k (PolyStrata RDNA1 +27.4 % at 157k). 5-token ~284 ms and 48-gen ~32.5–33.2 ms/step are steady-state.'),
    ('- **QSA/sparse.** `qsa_gpu_bench` — q8 dense 8 tokens 9.68e-4 vs CPU, sparse 2100-cell 6.41e-7 over the same q8-rounded history, selected cell sets equal (one near-tie pool rank swap);',
     '- **QSA/sparse.** `qsa_gpu_bench` — q8 dense 8 tokens 9.68e-4 vs CPU, sparse 2100-cell 6.41e-7 over the same q8-rounded history, selected cell sets equal (one near-tie pool rank swap); split-K vs 16-WG maxdiff ≤3e-7 at dense 2040 cells (and the same sparse history);'),
    ('`qsa_prep.comp`, `qsa_prep_f16.comp`, `qsa_select.comp`, `qsa_attend.comp`, `qsa_attend_f16.comp`, `qsa_attend_gqa.comp`;',
     '`qsa_prep.comp`, `qsa_prep_f16.comp`, `qsa_select.comp`, `qsa_attend.comp`, `qsa_attend_f16.comp`, `qsa_attend_gqa.comp`, `qsa_attend_split.comp`, `qsa_attend_merge.comp`;'),
    ('[121](../../tools/ref/round121_handoff.md); [PRIOR_ART.md](../PRIOR_ART.md) §6',
     '[121](../../tools/ref/round121_handoff.md), [122](../../tools/ref/round122_handoff.md); [PRIOR_ART.md](../PRIOR_ART.md) §6'),
])

# ------------------------------------------------------------------ STATUS.md
rw('docs/STATUS.md', [
    ('| Qwen4 | GPU QSA attention (prep/RoPE/pool/select/attend), GDN/mHC/PLE/head on GPU, prompt-prefix snapshots, q8/f16 QSA K/V, host fallbacks (`INF_QWEN4_HOST_QSA=1`, `INF_QWEN4_HOST_MOE=1`). Prompt non-final tokens skip the head/readback (headless prefill, round 117); decode keeps one host wait per token. |',
     '| Qwen4 | GPU QSA attention (prep/RoPE/pool/select/attend; split-K q8 attention round 122), GDN/mHC/PLE/head on GPU, prompt-prefix snapshots, q8/f16 QSA K/V, host fallbacks (`INF_QWEN4_HOST_QSA=1`, `INF_QWEN4_HOST_MOE=1`). Prompt non-final tokens skip the head/readback (headless prefill, round 117); decode keeps one host wait per token. |'),
    ('- **Qwen4:** 48-gen `run` (prompt "The capital of France is"): q8 K/V\n  32.5–33.2 ms/step, prompt 284–289 ms; f16 K/V 32.8–32.9 ms; host-QSA\n  reference 34.2–34.5 ms. 2058-token prompt (ctx 4096): GPU q8 prefill **57.2 s**\n  (round-117 headless non-final tokens; 60.5 s before) / 35.5 ms/step; 512-token\n  prompt 13.54 s (14.79 s before); f16 62.6 s / 37.4 ms; host f32 QSA 127.3 s /\n  96.5 ms. Cold serve request (17-token chat + 8 gen) ≈ 1.0 s; repeat identical\n  prompt (snapshot reuse) ≈ 0.3 s.',
     '- **Qwen4:** 48-gen `run` (prompt "The capital of France is"): q8 K/V\n  32.5–33.2 ms/step, prompt 284–289 ms; f16 K/V 32.8–32.9 ms; host-QSA\n  reference 34.2–34.5 ms. 2058-token prompt (ctx 4096): GPU q8 prefill **52.6 s**\n  (r122 split-K QSA; 56.9 s split-off, 60.5 s pre-r117) / decode **32.7 ms/step**\n  (36.7 split-off); 512-token prompt 13.16 s (13.46 split-off); f16 62.6 s /\n  37.4 ms (no split for f16); host f32 QSA 127.3 s / 96.5 ms. Cold serve request\n  (17-token chat + 8 gen) ≈ 1.0 s; repeat identical prompt (snapshot reuse) ≈\n  0.3 s.'),
    ('2. **Qwen4 long-context quality/perf:** decide f16 default for >1k contexts or\n   hot f32/f16 ring; sparse-path near-tie validation; **batched Qwen4 prefill**\n   (B=8..32 on existing 16-token GEMMs + grouped expert loads; headless prefill\n   landed round 117: 57.2 s), row-oriented QSA attention; then MTP/DFlash2\n   batched verify (MTP first unless ≥0.3 GiB VRAM free; DFlash2 needs ~272+\n   242.5 MiB resident).',
     '2. **Qwen4 long-context quality/perf:** decide f16 default for >1k contexts or\n   hot f32/f16 ring; sparse-path near-tie validation; **batched Qwen4 prefill**\n   (B=8..32 on existing 16-token GEMMs + grouped expert loads; headless prefill\n   r117 + split-K QSA r122: 52.6 s), further QSA row-oriented geometry and\n   tiled/radix `qsa_select` for ≥4k; then MTP/DFlash2 batched verify (MTP first\n   unless ≥0.3 GiB VRAM free; DFlash2 needs ~272+242.5 MiB resident).'),
])

p = 'docs/STATUS.md'
s = open(p, encoding='utf-8').read()
old = '''  tokenizer 4.

Full round index:'''
new = '''  tokenizer 4.
- **122:** **split-K QSA attention** (q8 default): `qsa_attend_split.comp`
  splits selected cells across 4 WGs/head (64 WGs) with partial
  `(bmax, sum, V[256])` records; `qsa_attend_merge.comp` combines + gates.
  Enabled when q8, not GQA, `n_sel >= 64`; `INF_QWEN4_QSA_SPLIT=0` disables,
  `INF_QWEN4_QSA_SPLITS=2..8` picks splits. `qsa_gpu_bench`: pos 1000
  1226.8→505.4 µs, pos 2040 2402.8→889.5 µs per layer; maxdiff vs 16-WG
  1.6–3.0e-7. Production A/B (same window): 2058 prefill **56.94→52.56 s**
  (−4.38 s, −7.7 %), decode at 2058 **36.7→32.7 ms/step** (−10.9 %); 512
  prompt 13.46→13.16 s; outputs identical (8-gen + 2058 2-gen). f16/GQA
  paths unchanged. Tests unchanged/green: engine 60+13 ignored, gguf 10,
  model 3, serve 11, tokenizer 4 (ignored `qsa_gpu_bench` now also validates
  split vs 16-WG and times split=2/4/8). Docs: qwen4/STATUS/OPERATIONS/PLAN
  P2+P7/PRIOR_ART §6/ROUNDS/handoff.

Full round index:'''
assert old in s
s = s.replace(old, new, 1)
s = s.replace('## Recent milestones (rounds 108–121)', '## Recent milestones (rounds 108–122)', 1)
s = s.replace('''rounds: `tools/ref/round108_handoff.md` … `round121_handoff.md`; details for
114–121: `tools/ref/round114_handoff.md` … `round121_handoff.md`; research:''',
'''rounds: `tools/ref/round108_handoff.md` … `round122_handoff.md`; details for
114–122: `tools/ref/round114_handoff.md` … `round122_handoff.md`; research:''', 1)
open(p, 'w', encoding='utf-8', newline='').write(s)

# ------------------------------------------------------------------ OPERATIONS.md
rw('docs/OPERATIONS.md', [
    ('- `INF_QWEN4_QSA_KV=f16` (or `INF_QWEN4_QSA_F16=1`) — near-lossless f16 QSA\n  K/V history (340 MiB @16k, 83 cache slots; 680/75 @32k) instead of q8 (200\n  MiB, 87 slots / 400/82). `INF_QWEN4_QSA_GQA=1|auto` — opt-in GQA-shared\n  long-context attention (validated, slower on RX 6600M; default 16-WG).',
     '- `INF_QWEN4_QSA_KV=f16` (or `INF_QWEN4_QSA_F16=1`) — near-lossless f16 QSA\n  K/V history (340 MiB @16k, 83 cache slots; 680/75 @32k) instead of q8 (200\n  MiB, 87 slots / 400/82). `INF_QWEN4_QSA_GQA=1|auto` — opt-in GQA-shared\n  long-context attention (validated, slower on RX 6600M; default 16-WG).\n  `INF_QWEN4_QSA_SPLIT=0` disables split-K q8 QSA attention (round 122; default\n  on, used when `n_sel >= 64` && not GQA/f16); `INF_QWEN4_QSA_SPLITS=2..8`\n  (default 4) selects the split count.'),
])

# ------------------------------------------------------------------ README.md / PLAN / PRIOR_ART
rw('README.md', [
    ('**Status: M0–M5 functionally complete; optimization rounds 1–121 done; docs restructured (goal 6).**',
     '**Status: M0–M5 functionally complete; optimization rounds 1–122 done; docs restructured (goal 6).**'),
])
rw('docs/PRIOR_ART.md', [
    ('   *Next:* batched Qwen4 prefill B=8..32 on the existing 16-token GEMMs (only\n   BF16 GEMM is missing) + grouped token-expert loads (2058-token estimate\n   ~12–20 s); row-oriented QSA attention (8 query heads/KV head, 16 cells ×\n   16 channel residues, ~8 KiB LDS, split-K partials + merge) to attack\n   decode-at-2k (35.5 ms) and verify rows; tiled/radix `qsa_select` for ≥4k.',
     '   *Done round 122 (own kernel, not from prior code):* split-K QSA attention\n   (4 splits/head, 64 WGs, partials + merge, q8, `n_sel>=64`) — per-layer\n   bench 2.40→0.89 ms at 2040 cells; 2058 prefill 56.9→52.6 s, decode\n   36.7→32.7 ms; outputs identical. *Next:* batched Qwen4 prefill B=8..32 on\n   the existing 16-token GEMMs (only BF16 GEMM is missing) + grouped\n   token-expert loads (2058-token estimate ~12–20 s); row-oriented 8-head QSA\n   geometry (16 cells × 16 residues, ~8 KiB LDS) for the remaining attention\n   + verify rows; tiled/radix `qsa_select` for ≥4k.'),
])
rw('docs/IMPLEMENTATION_PLAN.md', [
    ('recent rounds (108–121) are summarised in [STATUS.md](STATUS.md#recent-milestones-rounds-108121).',
     'recent rounds (108–122) are summarised in [STATUS.md](STATUS.md#recent-milestones-rounds-108122).'),
    ('- **Attention speed:** GQA-shared 2-WG kernel is slower on RX 6600M (2 CUs,\n  barriers; 16-WG q8 K/V is cache-served). Explore 4-WG / more heads per KV\n  or a wave64 variant only if a clear win appears; keep 16-WG default\n  otherwise.',
     '- **Attention speed:** **split-K q8 attention done round 122**\n  (`qsa_attend_split`/`qsa_attend_merge`: 4 splits/head, 64 WGs, partials +\n  merge; per-layer bench 2.40→0.89 ms at 2040 cells; 2058 prefill 56.9→52.6 s,\n  decode 36.7→32.7 ms; maxdiff ≤3e-7). Remaining: row-oriented 8-heads/KV\n  geometry (16 cells × 16 residues) for more K/V reuse; f16 path still 16-WG.\n  GQA-shared 2-WG remains slower (opt-in only).'),
    ('1. **Qwen4 prefill/attention** (P2): headless prefill **done round 117**\n   (57.2 s for 2058 tokens; 13.54 s for 512). Next: batched prefill B=8..32 on\n   existing 16-token GEMMs (only BF16 GEMM missing) + grouped expert loads\n   (estimate ~12–20 s); row-oriented QSA attention (Citron non-matrix geometry,\n   8 query heads/KV head, 8 KiB LDS, split-K; attack decode 35.5 ms + verify\n   rows); tiled FP32 scorer + radix top-k `qsa_select` for ≥4k (PolyStrata\n   +27.4 % on RDNA1 at 157k; gfx103x tiling +15 % at 128K on RX 6900 XT).',
     '1. **Qwen4 prefill/attention** (P2): headless prefill **done round 117**\n   (57.2 s for 2058 tokens; 13.54 s for 512); split-K q8 QSA attention **done\n   round 122** (2058 prefill 52.6 s, decode 32.7 ms; bench 2.40→0.89 ms/layer\n   at 2040 cells). Next: batched prefill B=8..32 on existing 16-token GEMMs\n   (only BF16 GEMM missing) + grouped expert loads (estimate ~12–20 s);\n   row-oriented 8-heads/KV QSA geometry for further attention/verify gains;\n   tiled FP32 scorer + radix top-k `qsa_select` for ≥4k (PolyStrata +27.4 % on\n   RDNA1 at 157k; gfx103x tiling +15 % at 128K on RX 6900 XT).'),
])

# ------------------------------------------------------------------ tools README
rw('tools/ref/README.md', [
    ('| 113–121 | `round113_handoff.md` … `round121_handoff.md` | docs restructure (goal 6); flow registry (Qwen4/Qwen35-MoE/femto), Qwen4 real chat template, template tests, long-prefix reuse validation, cross-model smoke, engine-list prior-art scan, verified deep reads, Qwen4 headless prefill, multi-track prefix cache, `/slots`+`/metrics` diagnostics, persisted snapshots, logprobs |',
     '| 113–122 | `round113_handoff.md` … `round122_handoff.md` | docs restructure (goal 6); flow registry (Qwen4/Qwen35-MoE/femto), Qwen4 real chat template, template tests, long-prefix reuse validation, cross-model smoke, engine-list prior-art scan, verified deep reads, Qwen4 headless prefill, multi-track prefix cache, `/slots`+`/metrics` diagnostics, persisted snapshots, logprobs, split-K QSA attention |'),
])

# ------------------------------------------------------------------ ROUNDS
p = 'docs/HISTORY/ROUNDS.md'
s = open(p, encoding='utf-8').read()
if '## Round 122' not in s:
    s = s.rstrip() + '''

## Round 122 — split-K QSA attention (q8 default)

- **Code:** new shaders `qsa_attend_split.comp` (one WG per query head × split;
  partial `(bmax, sum, V[256])` records, q8 history) and `qsa_attend_merge.comp`
  (combine partials + output gate). Registered in `inferdna2-kernels`; Qwen4Gpu
  allocates a 16×8×258-float scratch buffer + descriptor sets in `prepare_qsa`;
  `record_qsa_attn` uses the split path when q8 && not GQA && `n_sel >= 64`
  (env `INF_QWEN4_QSA_SPLIT=0` disables; `INF_QWEN4_QSA_SPLITS=2..8`, default 4).
  f16 and GQA paths unchanged. `qsa_gpu_bench` extended to validate split vs
  16-WG at dense 50/200/1000/2040 and time split=2/4/8.
- **Bench (per QSA layer incl. prep+select+attend+readback):** pos 1000
  1226.8→505.4 µs (split=4), pos 2040 2402.8→889.5 µs (split=2 762.6/1373.4,
  split=8 537.2/880.9); maxdiff vs 16-WG 1.6–3.0e-7; bench passes.
- **Production A/B (same window):** 2058-token prefill **56.94→52.56 s**
  (−4.38 s, −7.7 %); decode at 2058 **36.7→32.7 ms/step** (−10.9 %); 512-token
  prefill 13.46→13.16 s (−2.3 %); outputs identical (512 8-gen `" Paris. The
  capital of France is Paris"`, 2058 2-gen `" The capital"`). Default on;
  threshold 64; q8 only (f16 path unaffected).
- **Docs:** qwen4 (perf table/split bullet/env/limits/source map), STATUS
  milestone/row/perf/next steps, OPERATIONS env, PLAN P2/P7, PRIOR_ART §6,
  README rounds 1–122, tools/ref README, handoff `round122_handoff.md`.
  Tests: engine 60+13 ignored, gguf 10, model 3, serve 11, tokenizer 4; links 0.
'''
    s = s.replace('# Round index — rounds 1–112 + follow-ups 113–121',
                  '# Round index — rounds 1–112 + follow-ups 113–122', 1)
    open(p, 'w', encoding='utf-8', newline='').write(s)
print('round 122 docs updated')
