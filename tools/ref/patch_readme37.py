p='README.md'; t=open(p,encoding='utf-8').read()
t=t.replace('rounds 1–36 done (','rounds 1–37 done (',1)
old='M0 hardware spike, M1 GGUF/tokenizer/dense bring-up'
new='Round 37 added speculative rejection sampling for non-greedy `--spec draft` (draft distribution p, target q, accept min(1,q/p), residual replacement max(0,q-p), target bonus; `build_dist/residual_dist/sample_dist/next_uniform` in sampling.rs) and adaptive draft length (`--spec-k` initial; grows to 8 on full acceptance, shrinks to max(1,accepted) on rejection; `INF_SPEC_DEBUG` prints `k_next`). Greedy draft output stays exact vs baseline on 0.6B and 30B+0.6B; `--spec prompt` non-greedy falls back to baseline exactly; 30B+0.6B non-greedy exercised the residual path. M0 hardware spike, M1 GGUF/tokenizer/dense bring-up'
assert old in t
t=t.replace(old,new,1)
old='''Speculative decoding (round 24; **default off**, greedy generation only):
`--spec off|prompt|draft|auto`, `--draft <model.gguf>` (dense draft model sharing
the target tokenizer, e.g. `models\\Qwen3-0.6B-IQ3_XXS.gguf` for Qwen3-30B),
`--spec-k <n>` (draft tokens/step, 1..8, default 4), `--spec-ngram <n>` (prompt
lookup order, default 3). `prompt` uses n-gram prompt lookup; `draft` verifies a
dense draft block in one target pass; `auto` picks draft if `--draft` is given,
else prompt. Draft KV is kept in lockstep with the target and greedy output is
exact vs `--spec off`; non-greedy sampling ignores spec. **Measured slower than
baseline on this engine** (small-m verification is inefficient; see
`docs/M6_RESULTS.md` Â§2.28 for numbers and spike results), so it is kept opt-in
for experimentation and future MTP/DFlash-style drafters. Example:'''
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
engine** (small-m verification is inefficient; see `docs/M6_RESULTS.md` Â§2.28
for numbers and spike results), so it is kept opt-in for experimentation and
future MTP/DFlash-style drafters. Example:'''
if old not in t:
    import re
    m=re.search(r'Speculative decoding \(round 24;.*?Example:', t, re.S)
    print('spec paragraph regex matched:', bool(m))
else:
    t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('readme updated')
