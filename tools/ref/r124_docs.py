def rw(p, pairs):
    s = open(p, encoding='utf-8').read()
    for old, new in pairs:
        assert old in s, f'{p}: anchor not found: {old[:100]!r}'
        s = s.replace(old, new, 1)
    open(p, 'w', encoding='utf-8', newline='').write(s)


# ------------------------------------------------------------------ qwen4.md
rw('docs/MODELS/qwen4.md', [
    ('`INF_QWEN4_QSA_SPLIT=0` disables the round-122 split-K attention (default on, q8 only, `n_sel >= 64`, not with GQA); `INF_QWEN4_QSA_SPLITS=2..8` (default 4) picks the split count.',
     '`INF_QWEN4_QSA_SPLIT=0` disables the round-122 split-K attention (default on, q8 only, `n_sel >= 64`, not with GQA); `INF_QWEN4_QSA_SPLITS=2..8` (default 4) picks the split count. `INF_QWEN4_QSA_RADIX=0` disables the round-124 tiled-scoring + radix top-k `qsa_select` (default on for sparse selection with `n_pool >= 512`, i.e. contexts above 2048 cells).'),
    ('- **Tests.** `cargo test --release --workspace` (round 123: engine 60 passed + 13 ignored, gguf 10, model 3, serve 15, tokenizer 4). Qwen4 ignored: `qwen4_cpu_oracle_matches_llama`, `qwen4_gpu_oracle_matches_llama`, `qwen4_select_copy_bench`, `qsa_gpu_bench`, `qwen4_moe_kernels_bench`.',
     '- **Tests.** `cargo test --release --workspace` (round 124: engine 60 passed + 14 ignored, gguf 10, model 3, serve 15, tokenizer 4). Qwen4 ignored: `qwen4_cpu_oracle_matches_llama`, `qwen4_gpu_oracle_matches_llama`, `qwen4_select_copy_bench`, `qsa_gpu_bench`, `qsa_select_bench`, `qwen4_moe_kernels_bench`.'),
    ('- **QSA/sparse.** `qsa_gpu_bench` — q8 dense 8 tokens 9.68e-4 vs CPU, sparse 2100-cell 6.41e-7 over the same q8-rounded history, selected cell sets equal (one near-tie pool rank swap); split-K vs 16-WG maxdiff ≤3e-7 at dense 2040 cells (and the same sparse history); f16 dense 1.20e-4 / sparse 2.38e-7; f32 (r107) 6e-8 / 2.8e-7. `qwen4_select_copy_bench` matches GPU `moe_select` cache state to CPU LRU over 20 near-tie steps.',
     '- **QSA/sparse.** `qsa_gpu_bench` — q8 dense 8 tokens 9.68e-4 vs CPU, sparse 2100-cell 6.41e-7 over the same q8-rounded history, selected cell sets equal (one near-tie pool rank swap); split-K vs 16-WG maxdiff ≤3e-7 at dense 2040 cells (and the same sparse history); f16 dense 1.20e-4 / sparse 2.38e-7; f32 (r107) 6e-8 / 2.8e-7. `qwen4_select_copy_bench` matches GPU `moe_select` cache state to CPU LRU over 20 near-tie steps. **Round 124 `qsa_select_bench`** (ignored): tiled scorer `qsa_select_score` (one thread per pool, grid over pools, ordered f32 keys) + `qsa_select_topk` (4-pass 8-bit MSD radix select of top 512 pools, ties by lower index); validated against CPU ranking + old kernel at `n_pool` 513/525/1024/2048/4096/8192 (sets equal) and all-equal-scores tie case (pools 0..511). Per-call µs old → new: **513: 350.7→232.6; 525: 418.8→232.4; 1024: 643.1→333.4; 2048: 1582.6→623.1; 4096: 4894.1→787.0; 8192: 15281.7→3323.1** (bench pool/keys are host-visible, so absolute select times are conservative; production pool is device-local; new selected pools are emitted in ascending index order — same set, attention is order-insensitive, tiny f32 sum-order changes expected). Production end-to-end A/B at 4k+ was **not** run this round: Qwen4 `vkAllocateMemory` failed at test time (host CPU fallback 0.7 tok/s) for both `serve` and `run`; the 2058 path itself is unaffected except the last ~7 sparse tokens.'),
    ('Remaining: batch B=8..32 on the existing 16-token GEMMs (only BF16 GEMM missing) + grouped token-expert loads (2058-token estimate ~12–20 s), further QSA attention work (8 query heads/KV head row-oriented geometry, 16 cells × 16 residues; attacks decode 32.7 ms at 2k and verify rows), and tiled/radix `qsa_select` for ≥4k (PolyStrata RDNA1 +27.4 % at 157k).',
     'Remaining: batch B=8..32 on the existing 16-token GEMMs (only BF16 GEMM missing) + grouped token-expert loads (2058-token estimate ~12–20 s), further QSA attention work (8 query heads/KV head row-oriented geometry, 16 cells × 16 residues; attacks decode 32.7 ms at 2k and verify rows); tiled scorer + radix top-k `qsa_select` for ≥4k **landed round 124** (bench 6.2× at 4096 pools; end-to-end 4k A/B pending a healthy GPU).'),
    ('- **QSA GPU limit**: `QSA_MAX_CTX = 32768`; above (or alloc failure) → host attention, ~2.7× slower decode at 2k. Native 1M context not exercised.',
     '- **QSA GPU limit**: `QSA_MAX_CTX = 32768`; above (or alloc failure) → host attention, ~2.7× slower decode at 2k. Native 1M context not exercised. Sparse selection is now O(n_pool) radix instead of O(n_pool²) rank: bench select 0.33 ms/layer at 1024 pools, 0.62 at 2048, 0.79 at 4096, 3.32 at 8192 (bench host-visible pool; production device-local) — still a material long-context cost at 32k, and attention itself remains row-oriented work.'),
    ('`qsa_prep.comp`, `qsa_prep_f16.comp`, `qsa_select.comp`, `qsa_attend.comp`, `qsa_attend_f16.comp`, `qsa_attend_gqa.comp`, `qsa_attend_split.comp`, `qsa_attend_merge.comp`;',
     '`qsa_prep.comp`, `qsa_prep_f16.comp`, `qsa_select.comp`, `qsa_select_score.comp`, `qsa_select_topk.comp`, `qsa_attend.comp`, `qsa_attend_f16.comp`, `qsa_attend_gqa.comp`, `qsa_attend_split.comp`, `qsa_attend_merge.comp`;'),
    ('[122](../../tools/ref/round122_handoff.md), [123](../../tools/ref/round123_handoff.md); [PRIOR_ART.md](../PRIOR_ART.md) §6',
     '[122](../../tools/ref/round122_handoff.md), [123](../../tools/ref/round123_handoff.md), [124](../../tools/ref/round124_handoff.md); [PRIOR_ART.md](../PRIOR_ART.md) §6'),
])

# ------------------------------------------------------------------ OPERATIONS.md
rw('docs/OPERATIONS.md', [
    ('`INF_QWEN4_QSA_SPLIT=0` disables split-K q8 QSA attention (round 122; default\n  on, used when `n_sel >= 64` && not GQA/f16); `INF_QWEN4_QSA_SPLITS=2..8`\n  (default 4) selects the split count.',
     '`INF_QWEN4_QSA_SPLIT=0` disables split-K q8 QSA attention (round 122; default\n  on, used when `n_sel >= 64` && not GQA/f16); `INF_QWEN4_QSA_SPLITS=2..8`\n  (default 4) selects the split count. `INF_QWEN4_QSA_RADIX=0` disables the\n  round-124 tiled scorer + radix top-k sparse selection (default on for\n  `n_pool >= 512`, i.e. contexts above 2048 cells; bench 0.64→0.33 ms/layer at\n  1024 pools and 4.89→0.79 ms at 4096 pools, host-visible bench pool).'),
])

# ------------------------------------------------------------------ README.md
rw('README.md', [
    ('**Status: M0–M5 functionally complete; optimization rounds 1–123 done; docs restructured (goal 6).**',
     '**Status: M0–M5 functionally complete; optimization rounds 1–124 done; docs restructured (goal 6).**'),
])

# ------------------------------------------------------------------ STATUS.md
rw('docs/STATUS.md', [
    ('| Qwen4 | GPU QSA attention (prep/RoPE/pool/select/attend; split-K q8 attention round 122), GDN/mHC/PLE/head on GPU, prompt-prefix snapshots, q8/f16 QSA K/V, host fallbacks (`INF_QWEN4_HOST_QSA=1`, `INF_QWEN4_HOST_MOE=1`). Prompt non-final tokens skip the head/readback (headless prefill, round 117); decode keeps one host wait per token. |',
     '| Qwen4 | GPU QSA attention (prep/RoPE/pool/select/attend; split-K q8 attention round 122; tiled scorer + radix top-k select round 124), GDN/mHC/PLE/head on GPU, prompt-prefix snapshots, q8/f16 QSA K/V, host fallbacks (`INF_QWEN4_HOST_QSA=1`, `INF_QWEN4_HOST_MOE=1`). Prompt non-final tokens skip the head/readback (headless prefill, round 117); decode keeps one host wait per token. |'),
])

p = 'docs/STATUS.md'
s = open(p, encoding='utf-8').read()
old = '''  OPERATIONS/README/ARCHITECTURE/qwen4/STATUS/PLAN/PRIOR_ART/ROUNDS/handoff.

Full round index:'''
new = '''  OPERATIONS/README/ARCHITECTURE/qwen4/STATUS/PLAN/PRIOR_ART/ROUNDS/handoff.
- **124:** **tiled scorer + radix top-k `qsa_select`** (new
  `qsa_select_score.comp`: one thread per pool over a grid of WGs, ordered f32
  keys; `qsa_select_topk.comp`: 4-pass 8-bit MSD radix select of top 512 pools,
  ties by lower index, ascending-index output). Default on for sparse
  selection with `n_pool >= 512` (`INF_QWEN4_QSA_RADIX=0` disables); dense
  path stays `qsa_select`. New ignored `qsa_select_bench`: CPU-validated sets
  at 513/525/1024/2048/4096/8192 pools + all-equal tie case (pools 0..511);
  per-call µs old→new: 350.7→232.6 / 418.8→232.4 / 643.1→333.4 / 1582.6→623.1
  / 4894.1→787.0 / 15281.7→3323.1 (host-visible bench pool, conservative;
  production device-local). **Production e2e A/B at 4k+ not run:** Qwen4
  `vkAllocateMemory` failed at test time (CPU fallback 0.7 tok/s) for both
  serve and run; 2058 path unaffected except last ~7 sparse tokens. Tests:
  engine 60 passed + **14 ignored**, gguf 10, model 3, serve 15, tokenizer 4.
  Docs: qwen4/STATUS/OPERATIONS/PLAN/P7/PRIOR_ART §6/README/ROUNDS/handoff.

Full round index:'''
assert old in s
s = s.replace(old, new, 1)
s = s.replace('## Recent milestones (rounds 108–123)', '## Recent milestones (rounds 108–124)', 1)
s = s.replace('''rounds: `tools/ref/round108_handoff.md` … `round123_handoff.md`; details for
114–123: `tools/ref/round114_handoff.md` … `round123_handoff.md`; research:''',
'''rounds: `tools/ref/round108_handoff.md` … `round124_handoff.md`; details for
114–124: `tools/ref/round114_handoff.md` … `round124_handoff.md`; research:''', 1)
open(p, 'w', encoding='utf-8', newline='').write(s)
print('round 124 docs part 1 updated')
