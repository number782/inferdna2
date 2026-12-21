import re
p='README.md'; t=open(p,encoding='utf-8').read()
new='''Speculative decoding (rounds 24/37; **default off**):
`--spec off|prompt|draft|auto`, `--draft <model.gguf>` (dense draft model sharing
the target tokenizer, e.g. `models\\Qwen3-0.6B-IQ3_XXS.gguf` for Qwen3-30B),
`--spec-k <n>` (initial draft tokens/step, 1..8, default 4; adaptive: +1 up to 8
on full acceptance, `max(1, accepted)` on rejection — `INF_SPEC_DEBUG=1` prints
`k_next`), `--spec-ngram <n>` (prompt lookup order, default 3). `prompt` uses
n-gram prompt lookup (greedy-only; non-greedy falls back to baseline exactly);
`draft` verifies a draft block in one target pass and works with **any**
sampling: greedy is argmax-exact vs `--spec off`, non-greedy uses rejection
sampling (draft filtered distribution p, target q, accept `min(1,q/p)`, residual
replacement `max(0,q-p)` on rejection, target bonus when all accepted;
`build_dist`/`residual_dist` in sampling.rs). Draft KV is kept in lockstep with
the target and rollback is exact. **Measured slower than baseline on this
engine** (small-m verification is inefficient; see `docs/M6_RESULTS.md` §2.28
for numbers and spike results), so it is kept opt-in for experimentation and
future MTP/DFlash-style drafters. Example:'''
t2,n=re.subn(r'Speculative decoding \(round 24;.*?Example:', lambda m: new, t, count=1, flags=re.S)
assert n==1
open(p,'w',encoding='utf-8',newline='\n').write(t2)
print('spec paragraph replaced')
