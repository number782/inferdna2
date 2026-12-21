p='README.md'
t=open(p,encoding='utf-8').read()
old='rounds 1–23 done (rounds 1–21 closed the Q4_K/Q6_K kernel pass; round 22 added the IQ3_XXS family; round 23 added the IQ prefill/profile pass and ERNIE-4.5-MoE + IQ4_XS/IQ4_NL/SPM).**'
new='rounds 1–24 done (rounds 1–21 closed the Q4_K/Q6_K kernel pass; round 22 added the IQ3_XXS family; round 23 added the IQ prefill/profile pass and ERNIE-4.5-MoE + IQ4_XS/IQ4_NL/SPM; round 24 added opt-in speculative decoding v1 and Stage-0 spikes - see `docs/M6_RESULTS.md` §2.28/§3.5).**'
assert old in t
t=t.replace(old,new,1)
old2='''calibrated `<model>.profile.json` (if present) is auto-loaded and its hot experts are
preloaded into slots once at load; `--profile ""` disables it.'''
new2='''calibrated `<model>.profile.json` (if present) is auto-loaded and its hot experts are
preloaded into slots once at load; `--profile ""` disables it.

Speculative decoding (round 24; **default off**, greedy generation only):
`--spec off|prompt|draft|auto`, `--draft <model.gguf>` (dense draft model sharing
the target tokenizer, e.g. `models\\Qwen3-0.6B-IQ3_XXS.gguf` for Qwen3-30B),
`--spec-k <n>` (draft tokens/step, 1..8, default 4), `--spec-ngram <n>` (prompt
lookup order, default 3). `prompt` uses n-gram prompt lookup; `draft` verifies a
dense draft block in one target pass; `auto` picks draft if `--draft` is given,
else prompt. Draft KV is kept in lockstep with the target and greedy output is
exact vs `--spec off`; non-greedy sampling ignores spec. **Measured slower than
baseline on this engine** (small-m verification is inefficient; see
`docs/M6_RESULTS.md` §2.28 for numbers and spike results), so it is kept opt-in
for experimentation and future MTP/DFlash-style drafters. Example:
`inf run models\\Qwen3-30B-A3B-IQ3_XXS.gguf --prompt "The capital of France is" --raw --max-new 32 --kv f16 --ctx 4096 --spec draft --draft models\\Qwen3-0.6B-IQ3_XXS.gguf --spec-k 4 --token-ids`.'''
assert old2 in t
t=t.replace(old2,new2,1)
# deferred list: remove "speculative n-gram." and add decode-shaped verifier note
old3='''adaptation, server keep-alive/cancellation, speculative n-gram.'''
new3='''adaptation, server keep-alive/cancellation, a decode-shaped/fused small-m verifier
(round-24 speculative v1 is greedy-exact but slower than baseline with the
batched-prefill verifier; MTP/DFlash drafters would need it), CPU-share of missed
experts with a persistent multi-thread pool (round-24 Q4_K spike: 0.36-0.44x
upload time at 4-8 amortized threads; not wired yet).'''
assert old3 in t
t=t.replace(old3,new3,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('README updated')
