import sys


def rep(p, old, new, count=1):
    s = open(p, encoding='utf-8').read()
    assert old in s, f'{p}: anchor not found: {old[:130]!r}'
    s = s.replace(old, new, count)
    open(p, 'w', encoding='utf-8', newline='').write(s)


# ---------------- qwen4.md
rep('docs/MODELS/qwen4.md',
    '16000 = **451.8 s** / 34.5 ms; 32000 = __T32_SHORT__.',
    '16000 = **451.8 s** / 34.5 ms / `" The capital"`; 32000 = **1,026.5 s** (31.9 tok/s) / **41.2 ms** / `" is Paris"`.')
rep('docs/MODELS/qwen4.md',
    '| 32000-token prompt, ctx 32768 | __T32_TABLE__ | — (not measured) | — (not measured) |',
    '| 32000-token prompt, ctx 32768 | prefill **1,026.5 s** (r128, rows on; 31.9 tok/s), decode **41.2 ms/step** | — (not measured) | — (not measured) |')
rep('docs/MODELS/qwen4.md',
    '16000 = **451.8 s** / 34.5 ms; 32000 = __T32_SHORT__).',
    '16000 = **451.8 s** / 34.5 ms (`" The capital"`); 32000 = **1,026.5 s** / 41.2 ms (`" is Paris"`)).')
rep('docs/MODELS/qwen4.md',
    '16000 (ctx 16384, 200 MiB state) **451.8 s** / 34.5 ms; 32000 (ctx 32768, 400 MiB state) __T32_SHORT__; all outputs `" The capital"`.',
    '16000 (ctx 16384, 200 MiB state) **451.8 s** / 34.5 ms / `" The capital"`; 32000 (ctx 32768, 400 MiB state) **1,026.5 s** / 41.2 ms / `" is Paris"`.')

# ---------------- README
rep('README.md',
    '32000-tok ctx32768: __T32_README__',
    '32000-tok ctx32768: 41.2 ms/step, prefill 1026.5 s')

# ---------------- OPERATIONS
rep('docs/OPERATIONS.md',
    '32000-token (ctx 32768): __T32_OP__;\nall output `" The capital"` (round-126 299.2 s 8k run was under external load).',
    '32000-token (ctx 32768): 1026.5 s (31.9 tok/s), decode 41.2 ms/step,\noutput `" is Paris"`; 8k/16k output `" The capital"` (round-126 299.2 s 8k\nrun was under external load).')

# ---------------- STATUS
rep('docs/STATUS.md',
    '32000-token (ctx 32768): __T32_SHORT__;\n  all outputs `" The capital"`.',
    '32000-token (ctx 32768): **1,026.5 s**\n  (31.9 tok/s), decode **41.2 ms/step**, output `" is Paris"`; 8k/16k output\n  `" The capital"`.')
rep('docs/STATUS.md',
    '16000 = **451.8 s** / 34.5 ms (`ctx=16384, 200 MiB`), 32000 (ctx 32768,\n    400 MiB) = __T32_SHORT__. Tests unchanged 118 passed / 19 ignored.',
    '16000 = **451.8 s** / 34.5 ms (`ctx=16384, 200 MiB`), 32000 (ctx 32768,\n    400 MiB) = **1,026.5 s** / 41.2 ms (`" is Paris"`; 16k `" The capital"`).\n    Tests unchanged 118 passed / 19 ignored.')
rep('docs/STATUS.md',
    '213.3 s / 32.2 ms, 16k **451.8 s** / 34.5 ms, 32k __T32_SHORT__ (rows+radix\n   on; 8k/16k outputs identical); 4096 104.8 s / 30.2 ms.',
    '213.3 s / 32.2 ms, 16k **451.8 s** / 34.5 ms, 32k **1,026.5 s** / 41.2 ms\n   (rows+radix on; 8k/16k `" The capital"`, 32k `" is Paris"`); 4096 104.8 s /\n   30.2 ms.')

# ---------------- PRIOR_ART
rep('docs/PRIOR_ART.md',
    '16000 451.8 s/34.5 ms, 32000\n   __T32_SHORT__;',
    '16000 451.8 s/34.5 ms (`" The\n   capital"`), 32000 1026.5 s/41.2 ms (`" is Paris"`);')

# ---------------- ROUNDS
rep('docs/HISTORY/ROUNDS.md',
    '- 32000 tokens, ctx 32768 (`ctx=32768, 400 MiB state`): **__T32_ROUNDS__**;\n    output `" The capital"`.',
    '- 32000 tokens, ctx 32768 (`ctx=32768, 400 MiB state`, full GPU): prefill\n    **1,026,489.2 ms = 1026.5 s** (31.9 tok/s), decode **41.2 ms/step**, wall\n    1038.2 s; output `" is Paris"` (8k/16k output `" The capital"`; the longer\n    repeated-fixture context changes the 2-token greedy result).')

# ---------------- handoff
p = 'tools/ref/round128_handoff.md'
s = open(p, encoding='utf-8').read()
s = s.replace('| 32000 | 32768 | `400 MiB K/V+pool state` | **__T32_PREFILL__** | **__T32_DECODE__** | `" The capital"` |',
              '| 32000 | 32768 | `400 MiB K/V+pool state` | **1,026,489.2 ms** (1026.5 s; 31.9 tok/s) | **41.2 ms/step** | `" is Paris"` |')
s = s.replace('- Wall times: 16k run `wall=464.2 s`; 32k `wall=__T32_WALL__ s`.',
              '- Wall times: 16k run `wall=464.2 s`; 32k `wall=1038.2 s`. The 32k greedy\n  output is `" is Paris"` (8k/16k gave `" The capital"`); output differs because\n  the repeated 8-id fixture at 32700 tokens changes the context, not a fallback\n  (stderr shows `ctx=32768, 400 MiB K/V+pool state`, full GPU QSA).')
open(p, 'w', encoding='utf-8', newline='').write(s)

print('T32 placeholders filled')
