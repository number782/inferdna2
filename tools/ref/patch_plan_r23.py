p=r'docs/IMPLEMENTATION_PLAN.md'
t=open(p,encoding='utf-8').read()
t=t.replace('## M6 \u2014 Optimizations and stretch (ongoing) \u2014 **rounds 1\u201321 optimization pass + round 22 IQ3_XXS family (done)**',
            '## M6 \u2014 Optimizations and stretch (ongoing) \u2014 **rounds 1\u201321 optimization pass + round 22 IQ3_XXS family + round 23 IQ prefill/profile + ERNIE-4.5-MoE (done)**')
anchor='Priority-ordered candidates, each gated by telemetry/measurement:'
assert anchor in t
r23='''**Round 23 (done; IQ prefill/profile pass + ERNIE-4.5-MoE: [M6_RESULTS.md](M6_RESULTS.md) \u00a72.27,
[m6_validation.txt](m6_validation.txt) \u00a731):**
- IQ prefill: 16\u00d764 word-load IQ GEMMs (`gemm_iq_n64` + specialized
  IQ3_XXS/IQ3_S/IQ2_S), `gemm_q5k_n64`, `gemm_q8_0_n64`, `gemm_iq4xs_n64`,
  `gemm_iq4nl_n64`; n64 default for IQ; sequential grouped IQ path fixed;
  calibrated IQ3_XXS profile (8 prompts, 47,232 selections, 5 s).
- 30B IQ3_XXS p2/p8/p16 prefill **785/1367/2106 ms (70.1/158.7/205.6 t/s)**
  (was 1248/2236/3423; ids unchanged), 64-gen p2/p8 26.7/28.0 t/s (37.5/35.7
  ms); same-window llama p2 64-gen 4532 + 8307 ms (7.58 t/s) \u2192 5.65\u00d7/3.52\u00d7;
  prefill now at/above Q4_K_M in the same window.
- ERNIE-4.5-MoE (`ernie4_5-moe`, 8.89 GB, IQ3_XXS): IQ4_XS (136 B/256) + IQ4_NL
  (18 B/32) kernels/tables, NORM RoPE, dense layer 0 IQ4_XS, 27 MoE layers
  (64 experts top-6, router `exp_probs_b` bias, shared expert n_ff=3072, tied
  Q6_K output), SentencePiece tokenizer + ERNIE chat template. Deterministic
  greedy prompts match llama token-for-token (token + grouped paths); chat
  prompt 38 tokens 128-gen 895 ms prefill (42.4 t/s) + 6844 ms (18.7 t/s, 53.5
  ms) vs llama 7.21/7.67 t/s (**5.9\u00d7/2.44\u00d7**, ctx 4096 + profile).
- Fixed IQ4_NL row stride in gemv_iq (`(in_dim>>5)*18`); layer-1 CPU reference
  confirms IQ3_S gate/up + IQ4_XS down. Next: `qwen35moe`/Qwen4 split/Muse,
  other IQ recipes, decode expert-miss prefetch/capacity.

'''
t=t.replace(anchor, r23+anchor, 1)
t=t.replace('Rounds 1\u201322 are done (grouped MoE prefill + hot preload;','Rounds 1\u201323 are done (grouped MoE prefill + hot preload;')
t=t.replace('Q4_K grouped FFN tile; expert-cache default 5632 MiB; cold length matrix; see M6_RESULTS). Baseline',
            'Q4_K grouped FFN tile; expert-cache default 5632 MiB; cold length matrix; round 22 IQ3_XXS family; round 23 IQ prefill/profile + ERNIE-4.5-MoE/IQ4_XS/IQ4_NL/SPM; see M6_RESULTS). Baseline')
t=t.replace('10. Add precision formats and extra quant types (IQ4_XS, Q5_K_XL, etc.) for the',
            '10. Add precision formats and extra quant types (IQ2_XXS, IQ1_S, Q3_K, IQ3_M, Q5_K_XL, etc.) for the')
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('plan patched')
