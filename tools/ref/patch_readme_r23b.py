p=r'README.md'
t=open(p,encoding='utf-8').read()
i=t.index('Known gaps / next round (see M6_RESULTS')
j=t.index('speculative n-gram.', i)+len('speculative n-gram.')
new='''**Round-23 update / known gaps:** IQ prefill now uses 16\u00d764 word-load GEMMs
(`gemm_iq_n64` + specialized IQ3_XXS/IQ3_S/IQ2_S, `gemm_q5k_n64`, `gemm_q8_0_n64`,
`gemm_iq4xs_n64`, `gemm_iq4nl_n64`) and a calibrated IQ3_XXS profile; IQ4_XS and
IQ4_NL formats plus ERNIE-4.5-MoE (`ernie4_5-moe`) and SentencePiece are
implemented. Still open: `qwen35moe` (hybrid SSM/attention, 256 experts, MTP),
Qwen4 split shards and Muse-Glimmer; other IQ recipes (IQ2_XXS/IQ1_S/Q3_K/IQ3_M);
decode expert-miss bandwidth (eviction/prefetch, 2/4-row `gemv_iq`), `inf bench`
synthetic length/depth matrix + medians, decode double-buffer sync, residual
missed-expert DMA/prefetch, further FFN variants (8 tokens/thread, int8-dot4), q4
KIVI/per-channel + seal3/seal2, long-position 128K/YaRN parity, calibration online
adaptation, server keep-alive/cancellation, speculative n-gram.'''
t=t[:i]+new+t[j:]
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('readme gaps updated')
