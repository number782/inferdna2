p=r'docs\M6_RESULTS.md'
t=open(p,encoding='utf-8').read()
assert '### 2.41 New defaults/flags' in t
t=t.replace('### 2.41 New defaults/flags','### 2.42 New defaults/flags',1)
add=open(r'tools\ref\round37_m6.md',encoding='utf-8').read().lstrip('\ufeff').rstrip('\n')+'\n\n'
idx=t.index('### 2.42 New defaults/flags')
t=t[:idx]+add+t[idx:]
old='''- Round 36: qwen35moe cache default 4096 MiB (87 slots/layer, allocation
  halving fallback); p2 gen 426.2 ms / 18.8 tok/s (vs 463.9 ms at 3072),
  16-gen 1324.9 ms / 12.1 tok/s. Generic chat-template rewrite for
  `ident.startswith/endswith`: qwen35moe renders its real 192-token template
  (was 13-token ChatML fallback); chat `hi` → "Hi. What do you need?"
  (prompt 12.1 s cold, gen 404 ms / 17.3 tok/s).'''
new='''- Round 36: qwen35moe cache default 4096 MiB (87 slots/layer, allocation
  halving fallback); p2 gen 426.2 ms / 18.8 tok/s (vs 463.9 ms at 3072),
  16-gen 1324.9 ms / 12.1 tok/s. Generic chat-template rewrite for
  `ident.startswith/endswith`: qwen35moe renders its real 192-token template
  (was 13-token ChatML fallback); chat `hi` → "Hi. What do you need?"
  (prompt 12.1 s cold, gen 404 ms / 17.3 tok/s).
- Round 37: speculative rejection sampling for `--spec draft` with non-greedy
  sampling (`build_dist`/`prob_of`/`residual_dist`/`sample_dist`/`next_uniform`
  in sampling.rs; accept min(1,q/p), residual replacement, bonus from target)
  + adaptive draft length (`spec_k_cur`: +1 on full acceptance, `max(1,r)` on
  rejection, cap 8; debug `k_next`). Greedy draft output exact vs baseline on
  0.6B and 30B+0.6B; prompt non-greedy falls back to baseline exactly; 30B+0.6B
  non-greedy run exercises residual path (" Paris. The capital of the United
  Kingdom"); unit tests 5 pass. Spec still opt-in/slower.'''
assert old in t
t=t.replace(old,new,1)
old='''- Round 24 speculative decoding flags (default **off**; greedy-only):
  `--spec off|prompt|draft|auto`, `--draft <model.gguf>` (alias
  `--draft-model`; dense draft sharing the target tokenizer), `--spec-k <n>`
  (alias `--spec-draft-k`; 1..8, default 4), `--spec-ngram <n>` (default 3).
  `INF_SPEC_DEBUG=1` prints per-step spec diagnostics. Spec code is correct but
  slower than baseline with the current small-m verifier (see 2.28), so default
  stays off.'''
new='''- Round 24/37 speculative decoding flags (default **off**):
  `--spec off|prompt|draft|auto`, `--draft <model.gguf>` (alias
  `--draft-model`; dense draft sharing the target tokenizer), `--spec-k <n>`
  (alias `--spec-draft-k`; initial draft length 1..8, default 4; adaptive
  thereafter: +1 up to 8 on full acceptance, `max(1, accepted)` on rejection),
  `--spec-ngram <n>` (default 3). `--spec prompt` is greedy-only; `--spec draft`
  supports any sampling: greedy uses argmax-exact verification, non-greedy uses
  rejection sampling (`sampling.rs` `build_dist`/`residual_dist`;
  accept min(1,q/p), residual replacement, target bonus). `INF_SPEC_DEBUG=1`
  prints r/next/k_next per step. Spec remains slower than baseline with the
  current small-m verifier (see 2.28), so default stays off.'''
assert old in t
t=t.replace(old,new,1)
import re
m=re.search(r'Status: \*\*round 36 done[^\n]*', t)
assert m
t=t[:m.start()]+'Status: **round 37 done — speculative rejection sampling for non-greedy `--spec draft` + adaptive draft length (`spec_k_cur`; greedy exact on 0.6B and 30B+0.6B; 30B+0.6B non-greedy residual path exercised; prompt non-greedy falls back to baseline exactly); round 36 qwen35moe 4096 MiB cache default + real chat template; round 35 hybrid state-snapshot prompt reuse; round 34 qwen35moe one-submit pipeline + table-only cache init; round 33 qwen35moe LRU expert cache; round 32 qwen35moe Vulkan engine; round 31 qwen35 Vulkan hybrid engine; round 30 qwen35 CPU backend; round 29 rename to `inferdna2`; round 28 CPU reference + Q6_K dequant fix; round 27 IQ4_XS scales_l fix; round 25 CPU-share Q4_K/Q6_K. See §2.29/§2.31/§2.32/§2.33/§2.34/§2.35/§2.36/§2.37/§2.38/§2.39/§2.40/§2.41/§2.42/§5**'+t[m.end():]
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('M6 round37 inserted')
