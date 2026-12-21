p=r'README.md'
t=open(p,encoding='utf-8').read()
t=t.replace('rounds 1\u201322 done (rounds 1\u201321 closed the Q4_K/Q6_K kernel pass; round 22 added the IQ3_XXS family).**',
            'rounds 1\u201323 done (rounds 1\u201321 closed the Q4_K/Q6_K kernel pass; round 22 added the IQ3_XXS family; round 23 added the IQ prefill/profile pass and ERNIE-4.5-MoE + IQ4_XS/IQ4_NL/SPM).**')
anchor='64-gen 30\u201332 t/s).'
assert anchor in t
t=t.replace(anchor, anchor+' **23** IQ prefill/profile pass (`gemm_iq*_n64` 16\u00d764 word loads + `gemm_q5k_n64`/`gemm_q8_0_n64`, sequential grouped IQ path fix) + calibrated IQ3_XXS profile (p16 3423\u21922106 ms, p8 1367 ms, p2 785 ms; 64-gen 26.7\u201328.0 t/s in a ~1.3\u00d7 slower GPU window) and **ERNIE-4.5-MoE** support (`ernie4_5-moe`, IQ4_XS/IQ4_NL, NORM RoPE, dense layer 0 + 64-expert top-6 MoE + shared expert, router bias, tied output, SentencePiece tokenizer, chat template): deterministic greedy prompts match llama.cpp token-for-token; chat prompt 895 ms prefill (42.4 t/s) + 18.7 t/s decode vs llama 7.21/7.67.',1)
# replace stale IQ3_XXS tail with round-23 numbers + ERNIE paragraph
i=t.index('Cache auto-fit')
e=t.index('q8 KV legitimately flips noisy IQ tokens in both engines.', i)+len('q8 KV legitimately flips noisy IQ tokens in both engines.')
new='''Cache auto-fit 46 slots/layer (2208 \u00d7 1.79 MiB = 3959 MiB). Round-23 IQ
update: 16\u00d764 word-load IQ GEMMs + Q5_K/Q8_0 n64 + calibrated profile
`models\\Qwen3-30B-A3B-IQ3_XXS.gguf.profile.json` (8 prompts, 47,232 selections,
5 s, auto-loaded) cut p2/p8/p16 prefill to **785 / 1367 / 2106 ms (70.1 / 158.7 /
205.6 t/s)** (hits 73.7 / 58.4 / 50.3 %), greedy ids unchanged; 64-gen decode
**26.7 t/s (37.5 ms) p2 / 28.0 t/s (35.7 ms) p8** (hits 80.7 / 64.1 %). In the
same GPU window (~1.3\u00d7 slower than round 21: Q4_K_M p2 64-gen 16.9 vs 22.3
t/s) llama 30B IQ p2 64-gen took 4532 ms prompt + 8307 ms gen (7.58 t/s) \u2192
ours **5.65\u00d7 prefill / 3.52\u00d7 decode**; prefill is now at/above Q4_K_M in
the same window (p2 802 vs 952 ms, p8 1382 vs 1364 ms). 0.6B IQ3_XXS 19.7 ms
prompt (253.3 t/s) / 32 gen 187.6 ms (170.6 t/s) vs llama 116.2 / 219.8 ms.
Parity holds with `--kv f16`; q8 KV legitimately flips noisy IQ tokens in both
engines.

**ERNIE-4.5-MoE (round 23; `S:\\qwen4\\ERNIE-4.5-21B-A3B-Thinking-UD-IQ3_XXS.gguf`,
8.89 GB, `--kv f16` parity).** 28 layers (layer 0 dense IQ4_XS FFN; layers 1\u201327:
64 experts top-6, F32 router + per-layer `exp_probs_b` selection bias, weights =
normalized unbiased probs; always-on shared expert n_ff=3072; tied Q6_K output),
hidden 2560, 20/4 GQA, no q/k norm, **NORM RoPE** (interleaved pairs, theta
500000); per-layer attn/expert types mix IQ2_S/Q4_K/IQ3_S/IQ3_XXS/IQ4_XS and
Q5_K/IQ4_NL/Q4_K/Q8_0/Q6_K (shared expert). New IQ4_XS (136 B/256) and IQ4_NL
(18 B/32) kernels plus SentencePiece tokenizer (`tokenizer.ggml.model=llama`,
scores, byte/user-defined tokens, chat template). Tokenizer ids exact vs
llama-tokenize; deterministic greedy prompts exact token-for-token (e.g.
`"The first president of the United States was"` \u2192 ` George Washington, who
served from 1` `[11024,10317,93938,1289,9887,549,93919,4]`; `"1, 2, 3, 4, 5, 6,"`
\u2192 ` 7 , 8 , 9`; `"def add(a, b): ... #"` \u2192 ` Output: 5\\n\\nThe code`;
token and grouped prefill agree). Open-ended bilingual continuations can pick a
different coherent branch vs llama (near-tie FP sensitivity; llama partly CPU).
Chat prompt (38 tokens, 128-gen, `--ctx 4096 --expert-cache-mib 6144` + profile,
hit 79.8 %): **895 ms prefill (42.4 t/s)**, **6844 ms gen (18.7 t/s, 53.5 ms)**
vs llama 5272 ms (7.21 t/s) / 8209 ms (7.67 t/s, 130.3 ms) = **5.9\u00d7 / 2.44\u00d7**
(default 16K ctx: 5.2\u00d7 / 2.07\u00d7). Decode is expert-miss-bandwidth-bound
(30\u219241 slots/layer raises hit 71.6\u219279.8 %).'''
t=t[:i]+new+t[e:]
# deferred/remaining lines: update
old='''prefetch), attention/FFN tails (GQA-8, qkv/o fusion, 8 tokens/thread), **IQ3_XXS +
`qwen35moe`/`ernie4_5-moe`/split-GGUF support** (deferred: local IQ3_XXS models are
other architectures with 8–10 quant types; block 98 B/256 confirmed; needs iq3xxs
grid/sign tables + IQ2_S/IQ4_XS/IQ4_NL/Q3_K kernels), q4 KIVI/seal quality — see'''
new2='''prefetch), attention/FFN tails (GQA-8, qkv/o fusion, 8 tokens/thread), **`qwen35moe`
(hybrid SSM/attn, 256 experts, MTP), Qwen4 split shards and Muse-Glimmer support**
(deferred; ERNIE-4.5-MoE + IQ4_XS/IQ4_NL are done in round 23), other IQ recipes
(IQ2_XXS/IQ1_S/Q3_K/IQ3_M), q4 KIVI/seal quality — see'''
assert old in t
t=t.replace(old,new2,1)
# M6 link line
t=t.replace('optimization pass rounds 1–21 + round 22 IQ3_XXS support: Gufo',
            'optimization pass rounds 1–23 (IQ3_XXS prefill/profile + ERNIE-4.5-MoE): Gufo')
# add ERNIE feature bullet after chat template bullet
cb='''  (Qwen3 ChatML, `enable_thinking` toggle; built-in fallback if the GGUF has none).'''
if cb in t:
    t=t.replace(cb, cb+'''
  ERNIE-4.5 templates (`startswith`/`endswith` tool guards mapped to minijinja
  functions) render too; SentencePiece tokenizers (`tokenizer.ggml.model=llama`,
  scores, byte/user-defined tokens) are supported alongside GPT-2 BPE.''',1)
else:
    print('WARN chat template bullet not found')
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('README patched', len(t))
