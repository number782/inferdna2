p='README.md'
t=open(p,encoding='utf-8').read()
t=t.replace('rounds 1–27 done (','rounds 1–28 done (',1)
old='round 27 fixed the IQ4_XS `scales_l` indexing bug in both GPU kernels (`gemm_iq4xs_n64`, `moe_down_accum_iq`) - ERNIE p2 16-gen now matches llama exactly - see `docs/M6_RESULTS.md` §2.29/§2.30/§2.31).**'
new='round 27 fixed the IQ4_XS `scales_l` indexing bug in both GPU kernels (`gemm_iq4xs_n64`, `moe_down_accum_iq`) - ERNIE p2 16-gen now matches llama exactly; round 28 added a qwen35 hybrid CPU reference (`qwen35_ref`) validated against llama (exact 8-gen match on Qwen3.5-4B) and fixed an `inf-gguf` Q6_K dequant second-half scales bug - see `docs/M6_RESULTS.md` §2.29/§2.30/§2.31/§2.32).**'
assert old in t
t=t.replace(old,new,1)
old='''every 4th layer, 256 experts, MTP; round 26 added `qwen35`/`qwen4` pre-tokenizer
support matching llama-tokenize and scoped the tensor layouts — the hybrid
engine, IQ2_S MoE and MTP head are pending), `qwen4exp` + split shards (hyper-
connections, attention indexer, PLE, IQ1_M/IQ2_XXS/etc; scoped only) and
Muse-Glimmer; other IQ recipes (Q3_K/IQ3_M);'''
new='''every 4th layer, 256 experts, MTP; round 26 added `qwen35`/`qwen4` pre-tokenizer
support matching llama-tokenize, round 28 added a validated CPU reference for
the hybrid math (`qwen35_ref`, exact 8-gen match vs llama on Qwen3.5-4B) — the
Vulkan hybrid engine, IQ2_S MoE and MTP head are still pending), `qwen4exp` +
split shards (hyper-connections, attention indexer, PLE, IQ1_M/IQ2_XXS/etc;
scoped only) and Muse-Glimmer; other IQ recipes (Q3_K/IQ3_M);'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
p=r'docs\ARCHITECTURE.md'
t=open(p,encoding='utf-8').read()
old='**Round 27:** IQ4_XS `scales_l` is 4 bytes'
new='''**Round 28:** a CPU reference for `qwen35` (`crates/inf-cli/src/bin/
qwen35_ref.rs`) validates the hybrid math against llama.cpp (exact 8-gen match
on Qwen3.5-4B) before the Vulkan port; found/fixed `inf-gguf` `dequant_q6_k`
(second 128-half must use `scales[8..16]`). qwen35 hybrid GPU engine is still
pending (full attention with head_dim 256 + partial RoPE + sigmoid gate, Gated
DeltaNet, MTP); qwen35moe adds IQ2_S MoE.
**Round 27:** IQ4_XS `scales_l` is 4 bytes'''
assert old in t
t=t.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('readme/arch updated')
