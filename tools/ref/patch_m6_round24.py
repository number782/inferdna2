p=r'docs\M6_RESULTS.md'
t=open(p,encoding='utf-8').read()
add=open(r'tools\ref\round24_m6.md',encoding='utf-8').read()
marker='### 2.28 New defaults/flags'
assert marker in t
t=t.replace(marker,'### 2.29 New defaults/flags',1)
# insert round 24 before the renumbered flags section, after round 23 text
idx=t.index('### 2.29 New defaults/flags')
t=t[:idx]+add+t[idx:]
# flags additions
old='''- Rebuilt `inf` help / README accordingly.'''
new='''- Round 24 speculative decoding flags (default **off**; greedy-only):
  `--spec off|prompt|draft|auto`, `--draft <model.gguf>` (alias
  `--draft-model`; dense draft sharing the target tokenizer), `--spec-k <n>`
  (alias `--spec-draft-k`; 1..8, default 4), `--spec-ngram <n>` (default 3).
  `INF_SPEC_DEBUG=1` prints per-step spec diagnostics. Spec code is correct but
  slower than baseline with the current small-m verifier (see 2.28), so default
  stays off.
- Rebuilt `inf` help / README accordingly.'''
assert old in t
t=t.replace(old,new,1)
# status line
t=t.replace('Status: **round 23 done — IQ3_XXS prefill/profile pass + ERNIE-4.5-MoE (IQ4_XS/IQ4_NL/SPM); see §2.27/§2.28/§5**', 'Status: **round 24 done — speculative decoding v1 (prompt-lookup + dense draft; greedy-exact, measured slower) + Stage-0 spikes (CPU Q4_K GEMV, bench matrix/hygiene); see §2.28/§2.29/§5**',1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('M6 updated', len(t))
