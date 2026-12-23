# Round 113 / goal 6 follow-up docs edits (UTF-8 safe).
def rw(p, old, new):
    s = open(p, encoding='utf-8').read()
    assert old in s, f'{p}: anchor not found: {old[:70]!r}'
    open(p, 'w', encoding='utf-8', newline='').write(s.replace(old, new, 1))

rw('tools/ref/README.md',
   'The detailed engineering record for each round. Rounds 80–112 use\n`roundNN_handoff.md`; earlier rounds often have `roundNN_m6.md` (M6 notes) or\n`roundNN_*_m6.md`.',
   'The detailed engineering record for each round. Rounds 24–68 and 70–112 have\n`roundNN_handoff.md` (88 files); round 69 only has `round69_wip_handoff.md`.\nRounds 1–23 are covered by `docs/HISTORY/M6_ROUNDS.md` + `M6_VALIDATION.txt`\n(no handoff files); many rounds 24–66 also have `roundNN_m6.md` notes.')

p = 'docs/HISTORY/ROUNDS.md'
s = open(p, encoding='utf-8').read()
if 'Round 113 (goal 6)' not in s:
    s = s.rstrip() + '''

## Round 113 (goal 6) — documentation restructure

Not an engineering round: the docs were compacted/reorganised after 112
rounds of append-only logs. Active docs are now README (landing page),
[INDEX](../INDEX.md), [STATUS](../STATUS.md), [OPERATIONS](../OPERATIONS.md),
five [MODELS/](../MODELS/) pages, [ARCHITECTURE](../ARCHITECTURE.md),
[DECISIONS](../DECISIONS.md), [ENGINE_FLOW](../ENGINE_FLOW.md),
[REQUIREMENTS](../REQUIREMENTS.md), [IMPLEMENTATION_PLAN](../IMPLEMENTATION_PLAN.md)
and [PRIOR_ART](../PRIOR_ART.md); the former long-form docs (M6/Muse/Qwen4
logs, old README/requirements/plan/flow, ADR log, milestones, README round
summaries) are archived under [HISTORY/](README.md) and indexed here and in
[ROUNDS.md](ROUNDS.md). No code behaviour changed (one stale log line fixed:
Qwen4 startup no longer says "no prompt-prefix reuse yet").
'''
    open(p, 'w', encoding='utf-8', newline='').write(s)

p = 'docs/STATUS.md'
s = open(p, encoding='utf-8').read()
if 'rounds 108–113' not in s:
    s = s.replace('## Recent milestones (rounds 108–112)', '## Recent milestones (rounds 108–113)')
    old = '- **112:** femto-mini-1.0_26B (`inkling2_loop`) phase 1 CPU reference:\n  PTQ1_0, Inkling2/Prism config, tokenizer, Hadamard folding, full f32\n  forward; validated vs locally patched llama.cpp oracle (prompt1 8/8, Hello\n  16/16 ids exact; logits r=0.99997).'
    new = old + '\n- **113 (goal 6):** docs restructured: README 1433→~130 lines, active docs vs\n  `docs/HISTORY/` archive, canonical STATUS/INDEX/OPERATIONS, per-model pages,\n  compact ADR table, round index; all active/archive links checked.'
    assert old in s
    s = s.replace(old, new, 1)
    open(p, 'w', encoding='utf-8', newline='').write(s)

p = 'README.md'
s = open(p, encoding='utf-8').read()
if 'docs restructured (goal 6)' not in s:
    s = s.replace('**Status: M0–M5 functionally complete; optimization rounds 1–112 done.**',
                  '**Status: M0–M5 functionally complete; optimization rounds 1–112 done; docs restructured (goal 6).**', 1)
    open(p, 'w', encoding='utf-8', newline='').write(s)
print('round 113 notes added')
