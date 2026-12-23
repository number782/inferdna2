def rw(p, pairs):
    s = open(p, encoding='utf-8').read()
    for old, new in pairs:
        assert old in s, f'{p}: anchor not found: {old[:80]!r}'
        s = s.replace(old, new, 1)
    open(p, 'w', encoding='utf-8', newline='').write(s)


rw('tools/ref/round115_handoff.md', [
    ('- Run: `python tools/ref/smoke_models.py --gen` → **all PASS (32 checks),\n  0 failures** on this box. `--heavy` not re-run this round (ids captured in\n  round 112/114 runs; same binary baseline).',
     '- Run: `python tools/ref/smoke_models.py --gen` → **all PASS (32 checks),\n  0 failures**; `--heavy` also run → **all PASS** (raw8 `qwen30b`, `muse`,\n  `femto` exact ids, including femto prompt1 8/8).'),
])

rw('docs/STATUS.md', [
    ('New `tools/ref/smoke_models.py` cross-model smoke (tokenizer ids/chat counts, `flow` wiring, optional raw8 ids); `--gen` = 32/32 PASS.',
     'New `tools/ref/smoke_models.py` cross-model smoke (tokenizer ids/chat counts, `flow` wiring, raw8 ids); `--gen` 32/32 PASS and `--heavy` PASS (Qwen3-30B, Muse, femto raw8 exact).'),
])

rw('docs/OPERATIONS.md', [
    ('python tools/ref/smoke_models.py --gen        # cross-model tokenizer/flow/raw8 smoke',
     'python tools/ref/smoke_models.py --gen        # cross-model tokenizer/flow/raw8 smoke\npython tools/ref/smoke_models.py --heavy      # + Qwen3-30B, Muse, femto raw8 (slow)'),
])

p = 'docs/HISTORY/ROUNDS.md'
s = open(p, encoding='utf-8').read()
old = 'Qwen3-0.6B/Qwen35-4B/Qwen4; `--heavy` adds Qwen3-30B/Muse/femto. `--gen`\n  run: 32/32 PASS.'
new = 'Qwen3-0.6B/Qwen35-4B/Qwen4; `--heavy` adds Qwen3-30B/Muse/femto. `--gen`\n  run: 32/32 PASS; `--heavy` also PASS (raw8 Qwen3-30B/Muse/femto exact).'
assert old in s
s = s.replace(old, new, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)
print('heavy smoke results recorded')
