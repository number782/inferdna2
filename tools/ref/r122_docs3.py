def rw(p, pairs):
    s = open(p, encoding='utf-8').read()
    for old, new in pairs:
        assert old in s, f'{p}: anchor not found: {old[:90]!r}'
        s = s.replace(old, new, 1)
    open(p, 'w', encoding='utf-8', newline='').write(s)


rw('README.md', [
    ('prompt ~284 ms; 2058-tok: 35.5 ms/step, prefill 60.5 s (host QSA: 96.5 ms / 127.3 s) |',
     'prompt ~284 ms; 2058-tok: 32.7 ms/step, prefill 52.6 s (r122 split-K QSA; 60.5 s pre-r117; host QSA: 96.5 ms / 127.3 s) |'),
])

rw('docs/STATUS.md', [
    ('Qwen4 prefill: headless done (57.2 s), next batched prefill + row-oriented QSA',
     'Qwen4 prefill: headless + split-K QSA done (52.6 s), next batched prefill + row-oriented QSA'),
])

rw('docs/OPERATIONS.md', [
    ('Round-117 headless Qwen4\nprefill (non-final tokens skip head/readback): 2058 prompt tokens 57.2 s (62.36 s\nbefore; decode 35.5 ms/step), 512 tokens 13.54 s (14.79 s), 8-gen output identical;\nserve snapshot reuse revalidated (repeat 28/28 294 ms, turn-2 35/53 893 ms).',
     'Round-117 headless Qwen4\nprefill (non-final tokens skip head/readback): 2058 prompt tokens 57.2 s (62.36 s\nbefore; decode 35.5 ms/step), 512 tokens 13.54 s (14.79 s), 8-gen output identical;\nserve snapshot reuse revalidated (repeat 28/28 294 ms, turn-2 35/53 893 ms).\nRound-122 split-K q8 QSA attention (default on for n_sel>=64): 2058 prompt\n56.94→52.56 s (decode 36.7→32.7 ms/step), 512 prompt 13.46→13.16 s, outputs\nidentical.'),
])

rw('docs/IMPLEMENTATION_PLAN.md', [
    ('  stays opt-in diagnostic. Round 117: **headless prefill done** (non-final\n  prompt tokens skip head/readback; 2058 tokens 62.36→57.20 s, 512 tokens\n  14.79→13.54 s, ids identical). Next: batch B=8..32 on existing 16-token GEMMs\n  (only BF16 GEMM missing) + grouped token-expert loads (estimate ~12–20 s);\n  row-oriented QSA attention (8 query heads/KV head, 16 cells × 16 residues,\n  ~8 KiB LDS, split-K) to attack decode 35.5 ms and verify; tiled FP32 +\n  radix top-k `qsa_select` for ≥4k (PolyStrata: +27.4 % prompt on RDNA1 8 GB at\n  157k).',
     '  stays opt-in diagnostic. Round 117: **headless prefill done** (non-final\n  prompt tokens skip head/readback; 2058 tokens 62.36→57.20 s, 512 tokens\n  14.79→13.54 s, ids identical). Round 122: **split-K q8 QSA attention done**\n  (2058 prefill 56.94→52.56 s, decode 36.7→32.7 ms; bench 2.40→0.89 ms/layer\n  at 2040 cells). Next: batch B=8..32 on existing 16-token GEMMs (only BF16\n  GEMM missing) + grouped token-expert loads (estimate ~12–20 s); row-oriented\n  8-heads/KV QSA geometry (16 cells × 16 residues, ~8 KiB LDS) for the\n  remaining attention/verify work; tiled FP32 + radix top-k `qsa_select` for\n  ≥4k (PolyStrata: +27.4 % prompt on RDNA1 8 GB at 157k).'),
])
print('round 122 docs cleanup done')
