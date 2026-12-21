p=r'docs\M6_RESULTS.md'
t=open(p,encoding='utf-8').read()
old='''(`whole word >> 4*(sub&1)`) reproduces baseline ids exactly. CPU IQ4_XS now
  mirrors the GPU decode formula with a comment. **Open question / potential
  GPU bug:** `moe_down_accum_iq` IQ4_XS vs the ggml reference (and
  `gemm_iq4xs_n64`) disagree on `scales_l` indexing; ERNIE decode baseline was
  not re-checked against llama with identical tokenization in this round
  (a raw llama-completion run differed because of BOS/prompt handling). Fix or
  confirm the GPU formula with a controlled token-identical llama comparison
  before enabling IQ CPU-share or changing ERNIE decode.'''
new='''(`whole word >> 4*(sub&1)`) reproduces baseline ids exactly. CPU IQ4_XS now
  mirrors the GPU decode formula with a comment. **Open question / potential
  GPU bug:** `moe_down_accum_iq` IQ4_XS vs the ggml reference (and
  `gemm_iq4xs_n64`) disagree on `scales_l` indexing; ERNIE decode baseline was
  not re-checked against llama with identical tokenization in this round
  (a raw llama-completion run differed because of BOS/prompt handling).
  **Resolved in round 27 (below): both GPU kernels were wrong; `gemm_iq4xs_n64`
  shared the same bug. Fixed to the per-byte form; ERNIE p2 raw 16-gen now
  matches llama exactly.**'''
assert old in t
t=t.replace(old,new,1)
assert '### 2.31 New defaults/flags' in t
t=t.replace('### 2.31 New defaults/flags','### 2.32 New defaults/flags',1)
round27='''### 2.31 Round 27: IQ4_XS `scales_l` bug fix (ERNIE parity restored)

**Bug.** IQ4_XS blocks are 136 B: `d(f16) scales_h(u16) scales_l[4] qs[128]`.
`scales_l[ib/2]` holds two 4-bit scales: low nibble for even subblock `ib`,
high nibble for odd. The ggml reference (`dequantize_row_iq4_xs`),
`gemv_iq.comp` (`w8(boff+4+(sub>>1))`) and the round-26 CPU port do this
correctly. Two GPU kernels instead read `scales_l` as one little-endian word
and shifted it by `4*(ib&1)`, which uses only the low byte's two nibbles for
all 8 subblocks:
- `shaders/moe_down_accum_iq.comp` (token-by-token decode down projection);
- `shaders/gemm_iq4xs_n64.comp` (grouped/prefill IQ4_XS down projection,
  used by ERNIE prefill).
Both were fixed to per-byte `w8(boff + 4 + (ib>>1))`; the CPU `iq4xs_dot`
kernel was returned to the same per-byte formula.

**Validation (ERNIE-4.5-21B-A3B-Thinking-UD-IQ3_XXS, ctx4096 f16,
cache4000, greedy; ERNIE has IQ4_XS down on 10 of 27 MoE layers).**
- p2 raw prompt (`tools/ref/bench_p2.txt`, 55 tokens): before the fix inf
  produced `"We are given a string \\`"` (`[23,23,2107,524,...]`); llama.cpp
  b13413 produces `"I need to analyze this text. The user provided a long
  string of"`. After fixing **both** kernels, inf 16-gen text is exactly
  `"I need to analyze this text. The user provided a long string of"` with ids
  `[23,23,93958,1338,318,23962,501,2286,93937,526,2147,3618,274,1326,1530,315]`
  — exact 16-token match with llama. (Fixing only the decode kernel changed
  the path but still mismatched because prefill `gemm_iq4xs_n64` still used the
  old formula: `[23,93919,23,3050,...]`; both must agree.)
- Numeric prompt `"1, 2, 3, 4, 5, 6,"`: inf text `" 7 , 8 , 9"` ids
  `[93919,10,1089,93919,11,1089,93919,12]` — matches llama `-ngl 99`.
- Code prompt `"def add(a, b): return a + b; print(add(2, 3)) #"`: inf 8-gen
  ids `[16617,93963,93919,8,23,23,700,1623]`, text `" Output: 5"` / `"The code"`
  — matches llama `-ngl 99`.
- Token path vs grouped path on p2 8-gen now agree:
  `[23,23,93958,1338,318,23962,501,2286]`.
- Branch-sensitivity correction: round 23's claim that
  `"The first president of the United States was"` matched llama
  (` George Washington, who served from 1`) was obtained with the buggy
  IQ4_XS formula. After the fix inf produces a different coherent branch
  `" George Washington, and he served from 1789"`; llama itself gives
  `" George Washington, who served from 1"` with `-ngl 99` but
  `" George Washington.\\n的真命题。"` with `-ngl 0`, so this prompt is
  backend/near-tie sensitive. Round-23 parity is superseded: exact matches
  confirmed on p2 (16 tokens), numeric and code prompts; first-president is not
  claimed.
- ERNIE p2 16-gen after fix (ctx4096 f16 cache4000): 1070.6 ms (14.9 t/s,
  66.9 ms/tok), uploaded 10914.7 MB, hit 13.4%.
- CPU-share IQ subsets all reproduce the fixed baseline 8-gen ids
  (`iq3_xxs` 931.5 ms; `iq3_s,iq3_xxs` 1499.1 ms; `iq3_s,iq4_xs` 1508.3 ms;
  all three 2036.3 ms) — but scalar IQ is ~12 ms/expert so ERNIE CPU-share
  remains disabled (see 2.30); `supported()` is still Q4_K/Q6_K only.

**Next:** qwen35 dense hybrid engine bring-up (Gated DeltaNet conv/state/
recurrence + full attention head_dim 256/partial RoPE + dense FFN + MTP) ->
qwen35moe (IQ2_S MoE, shared expert); qwen4exp/split-GGUF later; AVX2 IQ
kernels if ERNIE CPU-share becomes worthwhile.

'''
t=t.replace('### 2.32 New defaults/flags', round27+'### 2.32 New defaults/flags',1)
import re
m=re.search(r'Status: \*\*round 26 done[^\n]*', t)
assert m, 'status line not found'
t=t[:m.start()]+'Status: **round 27 done — IQ4_XS `scales_l` bug fixed in both GPU kernels (decode down + grouped prefill); ERNIE p2 16-gen now matches llama exactly, numeric/code prompts match; CPU IQ subsets reproduce fixed baseline; ERNIE CPU-share still off. See §2.30/§2.31/§2.32/§5**'+t[m.end():]
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('round27 inserted')
