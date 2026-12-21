p=r'docs/M6_RESULTS.md'
t=open(p,encoding='utf-8').read()
# 1) intro paragraph
i=t.index('64-gen 30')
j=t.index(').', i)+2
intro = """

**Round 23 (IQ prefill/profile pass + ERNIE-4.5-MoE):** 16\u00d764 word-load IQ GEMMs
(`gemm_iq*_n64`) plus Q5_K/Q8_0 n64 and a calibrated IQ3_XXS profile cut 30B p16
prefill 3423 \u2192 2106 ms (205.6 t/s), p8 2236 \u2192 1367 ms, p2 1245 \u2192 785 ms
(greedy ids unchanged); ERNIE-4.5-21B-A3B-Thinking (IQ3_XXS, 8.89 GB) is
supported with IQ4_XS/IQ4_NL and SentencePiece, matching llama.cpp token ids and
deterministic greedy prompts; 38-token chat prompt prefill 895 ms (42.4 t/s) and
128-gen decode 18.7 t/s (53.5 ms) vs llama 7.21 / 7.67 t/s.
"""
t=t[:j]+intro+t[j:]
# 2) new section before flags
flags_anchor='### 2.27 New defaults/flags'
sec=open(r'tools/ref/m6_sec227.md',encoding='utf-8').read()
assert flags_anchor in t
t=t.replace(flags_anchor, sec+'\n### 2.28 New defaults/flags',1)
# flags extras
f_old='''- Env toggles: `INF_MOE_OVERLAP=0` (sequential prefill), `INF_MOE_DECODE_OV=0`
  (sequential decode), `INF_MOE_PREFILL=token|group`, `INF_MOE_PROF` /
  `INF_MOE_PROF_ATTN` / `INF_MOE_PROF_DECODE` (stage profilers; force sequential
  paths).
- Rebuilt `inf` help / README accordingly.'''
f_new='''- Env toggles: `INF_MOE_OVERLAP=0` (sequential prefill), `INF_MOE_DECODE_OV=0`
  (sequential decode), `INF_MOE_PREFILL=token|group`, `INF_MOE_PROF` /
  `INF_MOE_PROF_ATTN` / `INF_MOE_PROF_DECODE` (stage profilers; force sequential
  paths); `INF_GEMM64=0` disables the n64 Q4_K/Q5_K/Q6_K/Q8_0 GEMMs,
  `INF_IQ_GEMM64=0` disables n64 IQ GEMMs (fall back to 16\u00d732 `gemm_iq`).
- `--profile <file>` (round 23; also auto-loaded from
  `<model>.profile.json`); `inf calibrate <model> [--max-new N] [--kv f16|q8]
  [--out file]` writes a routing profile (round 11, now used for IQ models too).
- Rebuilt `inf` help / README accordingly.'''
assert f_old in t
t=t.replace(f_old,f_new,1)
# 3) 3.1 round 23 paragraph before fair-baseline blockquote
bq='> **Fair-baseline caveat (round 10):**'
i=t.index(bq)
r31=open(r'tools/ref/m6_r31.md',encoding='utf-8').read()
t=t[:i]+r31+'\n'+t[i:]
# 4) 3.4 checks before ## 4
a4='## 4. Analysis / remaining bottlenecks'
r34=open(r'tools/ref/m6_r34.md',encoding='utf-8').read()
t=t.replace(a4, r34+'\n'+a4,1)
# 5) 4 analysis before ## 5
a5='## 5. Next (optimization pass, in order)'
r4=open(r'tools/ref/m6_r4.md',encoding='utf-8').read()
t=t.replace(a5, r4+'\n'+a5,1)
# 6) section 5 remaining list items 1 & 2
old1='''1. **IQ3_XXS-family performance**: word-load + 16\u00d764 tiles for `gemm_iq`,
   `gemm_q5k`, `gemm_q8_0` and the MoE `gemm_iq` grouped path (currently byte
   loads; 30B IQ prefill 1.5\u00d7 slower than Q4_K_M); optimize `gemv_iq`/`gemv_q5k`
   (scale words, 2/4-row); calibrate a `.profile.json` for IQ files so cold
   prefill hits improve; other IQ recipe types (`IQ2_XXS`, `IQ4_XS`, `IQ4_NL`,
   `Q3_K`, `IQ3_M`) if needed.
2. **Architecture support for the local `S:\\qwen4` IQ3_XXS models**: those are
   `qwen35moe` (hybrid/gated attention etc.) and `ernie4_5-moe`, not
   `qwen3moe`; requires new architecture loaders/forward paths, not just quant
   kernels. Also split-GGUF reading (multi-shard) if needed.'''
new1='''1. **IQ-family performance / remaining formats**: round 23 added the n64
   word-load IQ GEMMs, Q5_K/Q8_0 n64 and a calibrated IQ3_XXS profile (30B IQ
   prefill now at/above Q4_K_M in the same window). Still open: `gemv_iq`/
   `gemv_q5k` 2/4-row decode (expert misses remain the decode floor),
   `IQ2_XXS`/`IQ1_S`/`Q3_K`/`IQ3_M` if needed, and profile calibration for new
   models.
2. **Architecture support for the remaining local `S:\\qwen4` models**:
   `qwen35moe` (Cyber-Tiel: 41 layers, 30 SSM + 11 attention, 256 experts,
   shared expert + MTP), `qwen4` split shards and Muse-Glimmer are still not
   implemented (`ernie4_5-moe` is done in round 23). Requires new architecture
   loaders/forward paths; split-GGUF (multi-shard) reading also still needed.'''
assert old1 in t, 'sec5 old1 missing'
t=t.replace(old1,new1,1)
# 7) files changed append
marker='Test artifacts: `models\\Qwen3-0.6B-IQ3_XXS.gguf`'
e=len(t.rstrip('\n'))
files=open(r'tools/ref/m6_r6.md',encoding='utf-8').read()
t=t[:e]+'\n\n'+files+t[e:]
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('M6 patched, len',len(t))
