def rw(p, pairs):
    s = open(p, encoding='utf-8').read()
    for old, new in pairs:
        assert old in s, f'{p}: anchor not found: {old[:80]!r}'
        s = s.replace(old, new, 1)
    open(p, 'w', encoding='utf-8', newline='').write(s)


rw('docs/STATUS.md', [
    ('(tokenizer ids/chat counts, `flow` wiring, optional raw8 ids);\n  `--gen` = 32/32 PASS. Tests unchanged and green.',
     '(tokenizer ids/chat counts, `flow` wiring, raw8 ids);\n  `--gen` 32/32 PASS and `--heavy` PASS (Qwen3-30B, Muse, femto raw8 exact).\n  Tests unchanged and green.'),
])

rw('docs/OPERATIONS.md', [
    ('python tools/ref/smoke_models.py --gen        # cross-model tokenizer/flow/raw8 smoke\n',
     'python tools/ref/smoke_models.py --gen        # cross-model tokenizer/flow/raw8 smoke\npython tools/ref/smoke_models.py --heavy      # + Qwen3-30B, Muse, femto raw8 (slow)\n'),
])

rw('docs/HISTORY/ROUNDS.md', [
    ('Qwen3-0.6B/Qwen35-4B/Qwen4; `--heavy` adds Qwen3-30B/Muse/femto. `--gen`\n  run: 32/32 PASS.',
     'Qwen3-0.6B/Qwen35-4B/Qwen4; `--heavy` adds Qwen3-30B/Muse/femto. `--gen`\n  run: 32/32 PASS; `--heavy` also PASS (raw8 Qwen3-30B/Muse/femto exact).'),
])
print('heavy smoke results recorded (STATUS/OPERATIONS/ROUNDS)')
