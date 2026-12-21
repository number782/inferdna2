p=r'docs/m6_validation.txt'
t=open(p,encoding='utf-8').read()
t=t.replace('''    (Q5_K/Q8_0), exp_probs_b router bias; expert types IQ3_S/IQ3_XXS + IQ4_XS
    (23, not implemented); MTP?''','''    (Q5_K/Q8_0), exp_probs_b router bias; expert types IQ3_S/IQ3_XXS + IQ4_XS
    (23; now implemented and validated in round 23, see section 31).''')
sec='''

31. Round 23: IQ prefill/profile pass + ERNIE-4.5-MoE (IQ4_XS / IQ4_NL / SPM)
-------------------------------------------------------------------------------
IQ prefill:
  shaders/gemm_iq_n64 + generated gemm_iq3x_n64 / gemm_iq3s_n64 / gemm_iq2s_n64;
  gemm_q5k_n64, gemm_q8_0_n64 (16x64, word loads; n64 on by default); IQ4_XS/
  IQ4_NL n64 variants. Sequential grouped IQ path fixed (random-read ty + slot
  table). p16 prefill 3423 -> 2673 -> 2426 ms; with profile 2106 ms (205.6 t/s).
  Profile: 8 prompts, 47232 selections, 5 s; p2 785 ms (70.1 t/s, hit 73.7%),
  p8 1367 ms (158.7, 58.4%), p16 2106 ms (205.6, 50.3%); 64-gen p2 802 ms prompt
  + 2398 ms gen (26.7 t/s, 37.5 ms, hit 80.7%), p8 1382 + 2286 ms (28.0 t/s,
  35.7 ms, hit 64.1%). Same-window llama 30B IQ p2 64-gen: 4532 ms prompt
  (12.14 t/s), 8307 ms gen (7.58 t/s, 131.85 ms) -> 5.65x / 3.52x. Current GPU
  window ~1.3x slower than round 21 (Q4_K_M p2 64-gen 16.9 vs 22.3 t/s).
  0.6B IQ3_XXS current window: prompt 19.7 ms (253.3 t/s), 32 gen 187.6 ms
  (170.6 t/s); llama 116.2 ms (43.03) / 219.8 ms (141.0 t/s).
  One transient p8 allocation failure after budget fallback (11 KiB alloc);
  immediate retry succeeded.

ERNIE-4.5-MoE (S:\\qwen4\\ERNIE-4.5-21B-A3B-Thinking-UD-IQ3_XXS.gguf, 8.89 GB):
  arch: 28 layers (layer 0 dense IQ4_XS FFN; layers 1-27 MoE 64 experts top-6 +
  shexp n_ff=3072), hidden 2560, 20/4 GQA, no qk norm, NORM RoPE theta 500000,
  RMS eps 1e-5; router F32 + exp_probs_b: probs=softmax(logits), selection=
  probs+bias, top-6, weights=probs[sel]/sum; tied output Q6_K; per-layer types:
  q/k IQ2_S, v Q4_K, o IQ3_S; gate/up 16xIQ3_S + 11xIQ3_XXS, down 10xIQ4_XS +
  8xIQ3_XXS + 9xIQ3_S; shexp gate/up 5xQ5_K + 17xIQ4_NL + 5xQ4_K, down 9xQ8_0 +
  10xQ5_K + 8xQ6_K.
  formats: IQ4_XS 136 B/256 (d f16, scales_h u16, scales_l[4], qs[128];
  ls=((scales_l[ib/2]>>4*(ib%2))&0xf)|(((scales_h>>2*ib)&3)<<4), dl=d*(ls-32),
  low/high nibble -> kvalues[0..15]/[16..31]); IQ4_NL 18 B/32 (d f16 + qs[16]);
  KVALUES_IQ4NL; table region 2852 words. gemv_iq ty 4/5, gemm_iq4xs_n64 /
  gemm_iq4nl_n64, moe_down_accum_iq ty 4, moe_gate_up_silu_iq ty 3; rope_norm
  (interleaved pairs); rmsnorm 16 regs (n<=4096); MoeEngine dense layer 0,
  shared expert (decode GEMV + grouped GEMM), router bias, tied output,
  decode_token_ernie + prefill_grouped_chunk_ernie.
  bug fixed: gemv_iq IQ4_NL row_bytes was nblocks*blocksz (8x too small) ->
  (in_dim>>5)*18; layer-2 shexp NaN before fix. CPU reference layer1 IQ3_S
  gate/up max diff 2.3e-5; IQ4_XS down magnitudes match.
  tokenizer: tokenizer.ggml.model=llama (SPM): scores, highest-score bigram
  merge (tie smaller left), specials split, byte tokens <0xXX>, user-defined
  (digits), add_bos_token, add_space_prefix, prepend U+2581 per raw fragment;
  chat template startswith/endswith -> minijinja functions.
  parity (llama b13413 -ngl 99 -no-cnv --temp 0 -lm none, --kv f16):
    tokens "The capital of France is" [1,526,9689,315,10298,357] = llama;
    38-token chat prompt ids incl <|im_start|>/<|im_end|>/<think> = llama;
    "The first president of the United States was" -> ids [11024,10317,93938,
      1289,9887,549,93919,4] = llama (" George Washington, who served from 1");
    "1, 2, 3, 4, 5, 6," -> [93919,10,1089,93919,11,1089,93919,12] = llama
      (" 7 , 8 , 9"); token + forced grouped path agree;
    "def add(a, b): return a + b; print(add(2, 3)) #" -> [16617,93963,93919,
      8,23,23,700,1623] = llama (" Output: 5\\n\\nThe code"); both paths agree.
    open-ended branches: raw "The capital of France is" first 5 tokens exact
      " Paris.\\n为难\\n", then ours English vs llama Chinese continuation;
      chat prompt ours "The user asked, ..." (grouped) vs llama "用户问的是...";
      token path chose Chinese "用户问的是...哪里？" vs llama "...什么？" -
      coherent near-tie branch differences (FP summation/backend; llama partly
      CPU); no deterministic mismatch.
    default --kv q8 8-gen chat ids same as f16 first 8; parity claimed for f16.
  speed (38-token chat prompt, 128-gen, f16, profile, ctx 4096, expert cache
  6144): prompt 895 ms (42.4 t/s), gen 6844 ms (18.7 t/s, 53.5 ms), hit 79.8%;
  default ctx 16K: 1007 ms (37.7 t/s) / 8111 ms (15.8 t/s, 63.4 ms), hit 71.6%.
  llama: prompt 5272 ms (7.21 t/s), gen 8209 ms/63 (7.67 t/s, 130.3 ms)
  -> 5.9x prefill / 2.44x decode (5.2x / 2.07x default ctx). Calibrate: 8
  prompts, 21222 selections, 9 s.

build clean; cargo test --workspace passes (incl. SPM unit test); Qwen
regressions: 0.6B IQ3_XXS 32-gen ids [304,279,1852,438,...]; 30B Q4_K_M p2 ids
[576,3974,13876,38835,34208,916,279,15678]; 30B IQ3_XXS p2 ids same; test_q5k
ids [12095,13,576,6722,315,9625,374,1083]; doc links resolve.
'''
if '31. Round 23' not in t:
    t=t.rstrip('\n')+sec+'\n'
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('validation appended', len(t))
