def rep(p, old, new):
    s = open(p, encoding='utf-8').read()
    assert old in s, (p, old[:80])
    s = s.replace(old, new, 1)
    open(p, 'w', encoding='utf-8', newline='').write(s)


rep('docs/MODELS/qwen4.md',
    '`INF_QWEN4_QSA_ROWS_SPLITS=2..32` overrides auto splits 8/<1500 cells, 12/≥1500).',
    '`INF_QWEN4_QSA_ROWS_SPLITS=2..32` overrides auto splits 8/<1500 cells, 12/≥1500). 2058-prompt same-window A/B (rows off→on, radix on): prefill **52,134.3 → 50,905.1 ms** (−1.23 s, −2.4 %), decode **30.1 → 29.4 ms**, both `" The capital"` (single pair; default stays off pending a 4096 A/B).')

rep('docs/STATUS.md',
    '`INF_QWEN4_QSA_ROWS_SPLITS`), e2e A/B not run. Batched-prefill + MTP/DFlash2',
    '`INF_QWEN4_QSA_ROWS_SPLITS`); 2058-prompt same-window e2e off→on:\n    **52,134→50,905 ms prefill (−2.4 %), 30.1→29.4 ms decode**, output\n    `" The capital"` identical (single pair; default still off pending 4096\n    A/B). Batched-prefill + MTP/DFlash2')

rep('docs/OPERATIONS.md',
    'row-oriented 8-heads/KV attention (default off; q8, `n_sel>=256`;\n  `INF_QWEN4_QSA_ROWS_SPLITS=2..32` overrides auto 8/12). Note: `qsa_gpu_bench`',
    'row-oriented 8-heads/KV attention (default off; q8, `n_sel>=256`;\n  `INF_QWEN4_QSA_ROWS_SPLITS=2..32` overrides auto 8/12; 2058-prompt same-window\n  A/B off→on: prefill 52,134→50,905 ms, decode 30.1→29.4 ms, output identical).\n  Note: `qsa_gpu_bench`')

rep('docs/HISTORY/ROUNDS.md',
    '2040. No full-model e2e A/B yet (integration compile/review + kernel bench\n  only). `qwen4_batch_mtp_assessment.md`: prefill still GEMV/token; all dense',
    '2040. 2058-prompt same-window e2e A/B (rows off→on, radix on): prefill\n  **52,134.3→50,905.1 ms** (−1.23 s, −2.4 %), decode **30.1→29.4 ms**, both\n  `" The capital"` (single pair; default stays off pending 4096 A/B).\n  `qwen4_batch_mtp_assessment.md`: prefill still GEMV/token; all dense')

p = 'tools/ref/round126_handoff.md'
s = open(p, encoding='utf-8').read()
old = '- **Not enabled by default; no full-model e2e A/B yet** (integration\n  compile/review + kernel bench only). Worth an\n  `INF_QWEN4_QSA_ROWS=1` A/B on 2058/4096 (expected ~1–2 % at long ctx), then\n  decide default. Note `qsa_gpu_bench` module now contains 3 ignored tests'
new = '- 2058-prompt same-window e2e A/B (radix on; rows off → on): prefill\n  **52,134.3 → 50,905.1 ms** (−1.23 s, −2.4 %), decode **30.1 → 29.4 ms**\n  (−2.3 %), both `" The capital"` (full GPU QSA; single pair, run-order noise\n  possible). **Not enabled by default** — keep `INF_QWEN4_QSA_ROWS=1` opt-in\n  pending a 4096/8k A/B. Note `qsa_gpu_bench` module now contains 3 ignored tests'
assert old in s
s = s.replace(old, new, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)
print('rows e2e docs updated')
