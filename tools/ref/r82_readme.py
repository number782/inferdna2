p=r'README.md'
s=open(p,encoding='utf-8').read()
s=s.replace('rounds 70-81 Muse-Glimmer text decoder','rounds 70-82 Muse-Glimmer text decoder')
s=s.replace('(rounds 70-81, CPU backend)','(rounds 70-82, CPU backend)')
s=s.replace('See M6 sections 2.74-2.85 and','See M6 sections 2.74-2.86 and')
old='''Round 81 details M6 §2.85, `tools/ref/round81_handoff.md`,
`tools/ref/r81_reddit_scout.md`, `docs/QWEN4_BRINGUP_PLAN.md`.'''
new='''Round 81 details M6 §2.85, `tools/ref/round81_handoff.md`,
`tools/ref/r81_reddit_scout.md`, `docs/QWEN4_BRINGUP_PLAN.md`.
Round 82 (Qwen4 prep): config rope/kpool + head-mixer ref + extra-IQ dispatch
helpers + llama oracle (`docs/QWEN4_ORACLE.md`); tests engine **43** + 5
ignored, model 1; M6 §2.86, `tools/ref/round82_handoff.md`.'''
assert old in s
s=s.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='').write(s)
print('readme updated')
