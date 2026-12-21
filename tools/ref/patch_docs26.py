p=r'docs\ARCHITECTURE.md'
t=open(p,encoding='utf-8').read()
old='''**Round 23:** also `tokenizer.ggml.model=llama` SentencePiece'''
new='''**Round 26:** `tokenizer.ggml.pre=qwen35|qwen4` uses the Qwen35 pre-tokenizer
(explicit-case contractions, Unicode marks in words, digit-by-digit numbers;
ids match llama-tokenize on Qwen3.5-4B, qwen35moe and Qwen4 shard 1). Qwen4
split shards and qwen35/qwen35moe tensor layouts are inspected by `inf gguf`;
no qwen35/qwen4exp engine support yet (Gated DeltaNet/conv/state, full
attention head_dim 256 + partial RoPE, IQ2_S MoE, MTP; see M6_RESULTS 2.30).
**Round 23:** also `tokenizer.ggml.model=llama` SentencePiece'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
p='README.md'
t=open(p,encoding='utf-8').read()
old='rounds 1–25 done (rounds 1–21 closed the Q4_K/Q6_K kernel pass; round 22 added the IQ3_XXS family; round 23 added the IQ prefill/profile pass and ERNIE-4.5-MoE + IQ4_XS/IQ4_NL/SPM; round 24 added opt-in speculative decoding v1 and Stage-0 spikes; round 25 added opt-in CPU-share of missed MoE experts for Q4_K/Q6_K layers: +1.46x on Qwen3-30B Q4_K_M decode - see `docs/M6_RESULTS.md` §2.29).**'
new='rounds 1–26 done (rounds 1–21 closed the Q4_K/Q6_K kernel pass; round 22 added the IQ3_XXS family; round 23 added the IQ prefill/profile pass and ERNIE-4.5-MoE + IQ4_XS/IQ4_NL/SPM; round 24 added opt-in speculative decoding v1 and Stage-0 spikes; round 25 added opt-in CPU-share of missed MoE experts for Q4_K/Q6_K layers: +1.46x on Qwen3-30B Q4_K_M decode; round 26 added qwen35/qwen4 tokenizer support, IQ CPU-kernel validation/diagnosis and qwen35moe/qwen4exp architecture scoping - see `docs/M6_RESULTS.md` §2.29/§2.30).**'
assert old in t
t=t.replace(old,new,1)
old2='''still open: `qwen35moe` (hybrid SSM/attention, 256 experts, MTP),'''
new2='''still open: `qwen35`/`qwen35moe` (Gated DeltaNet + full attention, 256 experts, MTP; tokenizer and tensor scoping done in round 26), `qwen4exp` (hyper-connections/indexer/PLE + split shards, ~35 GiB),'''
# actual README wording may differ; try generic replace of qwen35moe phrase
if old2 not in t:
    idx=t.find('qwen35moe')
    print('README qwen35moe context:', t[max(0,idx-120):idx+180].replace('\n',' '))
else:
    t=t.replace(old2,new2,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('README updated')
