def rw(p, pairs):
    s = open(p, encoding='utf-8').read()
    for old, new in pairs:
        assert old in s, f'{p}: anchor not found: {old[:100]!r}'
        s = s.replace(old, new, 1)
    open(p, 'w', encoding='utf-8', newline='').write(s)


rw('docs/IMPLEMENTATION_PLAN.md', [
    ('recent rounds (108–123) are summarised in [STATUS.md](STATUS.md#recent-milestones-rounds-108123).',
     'recent rounds (108–124) are summarised in [STATUS.md](STATUS.md#recent-milestones-rounds-108124).'),
    ('  decode 36.7→32.7 ms; maxdiff ≤3e-7). Remaining: row-oriented 8-heads/KV\n  geometry (16 cells × 16 residues) for more K/V reuse; f16 path still 16-WG.\n  GQA-shared 2-WG remains slower (opt-in only).',
     '  decode 36.7→32.7 ms; maxdiff ≤3e-7). **Tiled scorer + radix top-k\n  `qsa_select` done round 124** (`qsa_select_score` one thread/pool over a WG\n  grid + `qsa_select_topk` 4-pass 8-bit MSD radix; default for sparse\n  `n_pool >= 512`; bench old→new 0.64→0.33 ms/layer at 1024 pools, 1.58→0.62 at\n  2048, 4.89→0.79 at 4096, 15.28→3.32 at 8192; host-visible bench pool, sets\n  CPU-validated; production 4k A/B blocked by `vkAllocateMemory` at test\n  time). Remaining: row-oriented 8-heads/KV geometry (16 cells × 16 residues)\n  for more K/V reuse; f16 path still 16-WG. GQA-shared 2-WG remains slower\n  (opt-in only).'),
    ('  14.79→13.54 s, ids identical). Round 122: **split-K q8 QSA attention done**\n  (2058 prefill 56.94→52.56 s, decode 36.7→32.7 ms; bench 2.40→0.89 ms/layer\n  at 2040 cells). Next: batch B=8..32 on existing 16-token GEMMs (only BF16\n  GEMM missing) + grouped token-expert loads (estimate ~12–20 s); row-oriented\n  8-heads/KV QSA geometry (16 cells × 16 residues, ~8 KiB LDS) for the\n  remaining attention/verify work; tiled FP32 + radix top-k `qsa_select` for\n  ≥4k (PolyStrata: +27.4 % prompt on RDNA1 8 GB at 157k). Speculation: DFlash2-for-Qwen4 is real (RadixArk 0.8 GB) but needs',
     '  14.79→13.54 s, ids identical). Round 122: **split-K q8 QSA attention done**\n  (2058 prefill 56.94→52.56 s, decode 36.7→32.7 ms; bench 2.40→0.89 ms/layer\n  at 2040 cells). Round 124: **tiled scorer + radix top-k `qsa_select` done**\n  for sparse `n_pool >= 512` (bench 4.89→0.79 ms/layer at 4096 pools; 2058\n  prompt last ~7 sparse tokens; 4k e2e pending GPU availability). Next: batch\n  B=8..32 on existing 16-token GEMMs (only BF16 GEMM missing) + grouped\n  token-expert loads (estimate ~12–20 s); row-oriented 8-heads/KV QSA geometry\n  (16 cells × 16 residues, ~8 KiB LDS) for the remaining attention/verify\n  work. Speculation: DFlash2-for-Qwen4 is real (RadixArk 0.8 GB) but needs'),
    ('   at 2040 cells). Next: batched prefill B=8..32 on existing 16-token GEMMs\n   (only BF16 GEMM missing) + grouped expert loads (estimate ~12–20 s);\n   row-oriented 8-heads/KV QSA geometry for further attention/verify gains;\n   tiled FP32 scorer + radix top-k `qsa_select` for ≥4k (PolyStrata +27.4 % on\n   RDNA1 at 157k; gfx103x tiling +15 % at 128K on RX 6900 XT).',
     '   at 2040 cells); tiled scorer + radix top-k `qsa_select` **done round 124**\n   for sparse `n_pool >= 512` (bench 0.64→0.33 ms/layer at 1024 pools,\n   4.89→0.79 at 4096, 15.28→3.32 at 8192; host-visible bench pool; 4k e2e\n   pending GPU availability). Next: batched prefill B=8..32 on existing\n   16-token GEMMs (only BF16 GEMM missing) + grouped expert loads (estimate\n   ~12–20 s); row-oriented 8-heads/KV QSA geometry for further\n   attention/verify gains.'),
])

rw('docs/PRIOR_ART.md', [
    ('(RDNA2 Qwen4 hardware run pending). Our `qsa_select` is O(n_pool²) at\n   4k–32k; replace with tiled FP32 scorer + radix top-k (2–3 d). Strix "QSA',
     '(RDNA2 Qwen4 hardware run pending). Our old `qsa_select` was O(n_pool²) at\n   4k–32k; **round 124 replaced it** with our own tiled scorer\n   (`qsa_select_score`, one thread/pool over a WG grid) + 4-pass 8-bit radix\n   top-k (`qsa_select_topk`, top 512 pools, ties by index): CPU-validated sets\n   at 513/525/1024/2048/4096/8192 pools; per-call bench 0.64→0.33 ms/layer at\n   1024 pools, 1.58→0.62 at 2048, 4.89→0.79 at 4096, 15.28→3.32 at 8192\n   (host-visible bench pool; production pool device-local); default for sparse\n   `n_pool >= 512`; end-to-end 4k+ A/B pending a healthy GPU (Qwen4 alloc\n   failed at test time). Strix "QSA'),
    ('   live). *Next:* batched Qwen4 prefill B=8..32 on\n   the existing 16-token GEMMs (only BF16 GEMM is missing) + grouped\n   token-expert loads (2058-token estimate ~12–20 s); row-oriented 8-head QSA\n   geometry (16 cells × 16 residues, ~8 KiB LDS) for the remaining attention\n   + verify rows; tiled/radix `qsa_select` for ≥4k; tools/JSON-schema.',
     '   live). *Also round 124:* tiled-scoring + 4-pass radix top-k\n   `qsa_select` (sparse `n_pool >= 512`; bench 0.64→0.33 ms/layer at 1024,\n   4.89→0.79 at 4096, 15.28→3.32 at 8192; sets CPU-validated; 4k e2e pending\n   GPU). *Next:* batched Qwen4 prefill B=8..32 on\n   the existing 16-token GEMMs (only BF16 GEMM is missing) + grouped\n   token-expert loads (2058-token estimate ~12–20 s); row-oriented 8-head QSA\n   geometry (16 cells × 16 residues, ~8 KiB LDS) for the remaining attention\n   + verify rows; tools/JSON-schema.'),
])

rw('tools/ref/README.md', [
    ('| 113–123 | `round113_handoff.md` … `round123_handoff.md` | docs restructure (goal 6); flow registry (Qwen4/Qwen35-MoE/femto), Qwen4 real chat template, template tests, long-prefix reuse validation, cross-model smoke, engine-list prior-art scan, verified deep reads, Qwen4 headless prefill, multi-track prefix cache, `/slots`+`/metrics` diagnostics, persisted snapshots, logprobs, split-K QSA attention, JSON-object constrained decoding |',
     '| 113–124 | `round113_handoff.md` … `round124_handoff.md` | docs restructure (goal 6); flow registry (Qwen4/Qwen35-MoE/femto), Qwen4 real chat template, template tests, long-prefix reuse validation, cross-model smoke, engine-list prior-art scan, verified deep reads, Qwen4 headless prefill, multi-track prefix cache, `/slots`+`/metrics` diagnostics, persisted snapshots, logprobs, split-K QSA attention, JSON-object constrained decoding, tiled scorer + radix top-k `qsa_select` |'),
])

p = 'docs/HISTORY/ROUNDS.md'
s = open(p, encoding='utf-8').read()
if '## Round 124' not in s:
    s = s.rstrip() + '''

## Round 124 — tiled scorer + radix top-k `qsa_select`

- **Problem:** old `qsa_select` ranked pools with an O(n_pool²) shared-memory
  loop in one WG and scored all pools in that same WG; at 4k–32k contexts
  selection dominates sparse prompt/decode.
- **New shaders:** `qsa_select_score.comp` (grid over pools, one thread/pool,
  reuses the pool row across 4 indexer heads, writes order-preserving u32 f32
  keys) and `qsa_select_topk.comp` (4-pass 8-bit MSD radix select of top 512
  pools over keys; ties by lower pool index; emits cells then tail sentinels).
  Kernels registered as `qsa_select_score`/`qsa_select_topk`; `Qwen4Gpu`
  allocates an 8192-u32 keys buffer + score/topk descriptor sets; sparse
  selection uses them when `n_pool >= 512` (`INF_QWEN4_QSA_RADIX=0` disables);
  dense fill + fallback stay `qsa_select`. Selected pool order is now ascending
  index (same set; attention order-insensitive; tiny f32 sum-order difference
  expected).
- **Ignored bench `qsa_select_bench`:** compares both kernels against CPU
  ranking on random scores at `n_pool` 513/525/1024/2048/4096/8192 and the
  all-equal tie case (pools 0..511); all sets equal. Per-call µs old→new:
  350.7→232.6 / 418.8→232.4 / 643.1→333.4 / 1582.6→623.1 / 4894.1→787.0 /
  15281.7→3323.1 (bench pool/keys host-visible — conservative; production
  pool device-local). 1.5–1.9× at 2k–4k pools, 2.5× at 8k ctx, 6.2× at 16k
  ctx, 4.6× at 32k pools.
- **Validation caveat:** Qwen4 `vkAllocateMemory` failed for the whole round
  on the dev box (host CPU fallback 0.7 tok/s) for both `serve` (JSON retest)
  and `run` (2058 prompt); production end-to-end A/B at 4k+ was therefore not
  run. Kernel output is CPU-validated and `qsa_gpu_bench` remains green; the
  2058 prompt is unaffected except the last ~7 sparse tokens. Retry when VRAM
  is free.
- **Tests:** engine 60 passed + **14 ignored** (new `qsa_select_bench`), gguf
  10, model 3, serve 15, tokenizer 4. Docs: qwen4/STATUS/OPERATIONS/PLAN
  P2/P7/PRIOR_ART §6/README/ROUNDS/handoff; links 0.
'''
    s = s.replace('# Round index — rounds 1–112 + follow-ups 113–123',
                  '# Round index — rounds 1–112 + follow-ups 113–124', 1)
    open(p, 'w', encoding='utf-8', newline='').write(s)
print('round 124 docs part 2 updated')
