import io
def rd(p): return open(p,encoding='utf-8').read()
def wr(p,t): open(p,'w',encoding='utf-8',newline='\n').write(t)

# ---- ARCHITECTURE ----
p='docs/ARCHITECTURE.md'; t=rd(p)
t=t.replace('''inf-tokenizer/ BPE from GGUF metadata, special tokens, chat template (minijinja)
inf-model/    qwen3_moe config, tensor-role mapping, quant descriptors, dims''','''inf-tokenizer/ BPE + SentencePiece (SPM) from GGUF metadata, special tokens, chat template (minijinja)
inf-model/    qwen3_moe/ernie4_5-moe config, tensor-role mapping, quant descriptors, dims''')
old='''- **Tokenizer:** byte-level BPE implemented from GGUF vocab/merges according to
  `tokenizer.ggml.model` / `pre` (Qwen3/GPT-2-style regex pre-tokenization), special
  tokens (`<|im_start|>`, `<|im_end|>`, `<|endoftext|>`), exact parity tests against
  llama.cpp. No Python, no external tokenizer lib required (may use `regex` crate).'''
new='''- **Tokenizer:** byte-level BPE implemented from GGUF vocab/merges according to
  `tokenizer.ggml.model` / `pre` (Qwen3/GPT-2-style regex pre-tokenization), special
  tokens (`<|im_start|>`, `<|im_end|>`, `<|endoftext|>`), exact parity tests against
  llama.cpp. No Python, no external tokenizer lib required (may use `regex` crate).
  **Round 23:** also `tokenizer.ggml.model=llama` SentencePiece
  (`inf-tokenizer/src/spm.rs`): scores, highest-score bigram merge (ties smaller
  left), specials/user-defined (type 4, incl. digits)/byte tokens (`<0xXX>` type 6),
  `add_bos_token` (default true), `add_space_prefix` (default true), prepend U+2581
  per raw fragment; decode suppresses control/unknown/unused and expands bytes.
  Exact parity vs llama-tokenize on ERNIE-4.5 chat prompt (38 ids).'''
assert old in t; t=t.replace(old,new,1)
old='''  `add_generation_prompt=true`, `enable_thinking`, `tools=[]`, `bos_token`/`eos_token`),
  falling back to the built-in Qwen3 ChatML formatter if the GGUF has no template.'''
new='''  `add_generation_prompt=true`, `enable_thinking`, `tools=[]`, `bos_token`/`eos_token`),
  falling back to the built-in Qwen3 ChatML formatter if the GGUF has no template.
  **Round 23:** for ERNIE templates, Python-style `.startswith`/`.endswith`
  guards are rewritten to minijinja functions (`startswith(s,p)`, `endswith(s,p)`);
  the `system_settings`/`tools` branches render with the same context.'''
assert old in t; t=t.replace(old,new,1)
anchor='''> **Measured revisions (M3/M4/M6, RX 6600M `gfx1032`, 16K ctx):** **round 22'''
assert anchor in t
r23='''> **Measured revisions (M3/M4/M6, RX 6600M `gfx1032`, 16K ctx):** **round 23
> (IQ prefill/profile + ERNIE-4.5-MoE):** 16x64 word-load IQ GEMMs
> (`gemm_iq_n64` + specialized IQ3_XXS/IQ3_S/IQ2_S; `gemm_q5k_n64`;
> `gemm_q8_0_n64`), sequential grouped IQ path fix, and a calibrated IQ3_XXS
> profile (8 prompts, 47,232 selections, 5 s) cut 30B p2/p8/p16 prefill to
> **785 / 1367 / 2106 ms (70.1 / 158.7 / 205.6 t/s)** (hits 73.7/58.4/50.3 %;
> ids unchanged); 64-gen p2/p8 26.7/28.0 t/s (37.5/35.7 ms, hits 80.7/64.1 %);
> same-window llama 30B IQ p2 64-gen 4532 ms prompt + 8307 ms gen -> **5.65x /
> 3.52x** (GPU window ~1.3x slower than round 21; Q4_K_M p2 64-gen 16.9 vs 22.3
> t/s); IQ prefill now at/above Q4_K_M in the same window. ERNIE-4.5-21B
> (8.89 GB, `ernie4_5-moe`, layer 0 dense IQ4_XS, 27 MoE layers 64 experts top-6
> + shared expert, router bias, tied output, NORM RoPE) with IQ4_XS (136 B/256) /
> IQ4_NL (18 B/32) and SentencePiece: deterministic greedy prompts match llama
> token-for-token (token + grouped paths); chat prompt 38 tokens 128-gen 895 ms
> prefill (42.4 t/s) + 6844 ms (18.7 t/s, 53.5 ms) vs llama 7.21 / 7.67 t/s
> (**5.9x / 2.44x**, ctx 4096 + profile; 5.2x / 2.07x default 16K ctx).
> **round 22'''
t=t.replace(anchor,r23,1)
# ADR append
old='''- **ADR-7 \u2014 wave32 forced via subgroup size control.** RDNA2's native wave32; all
  reduction code assumes 32 lanes.'''
new='''- **ADR-7 \u2014 wave32 forced via subgroup size control.** RDNA2's native wave32; all
  reduction code assumes 32 lanes.
- **ADR-8 \u2014 multi-architecture MoE surface, not one fixed graph.** `MoeEngine`
  covers Qwen3-MoE (`qwen3_moe`, top-8, no shared expert) and ERNIE-4.5-MoE
  (`ernie4_5-moe`: leading dense layers, top-6/64, per-layer router bias,
  always-on shared expert, NORM RoPE, tied output) with runtime role/type checks;
  `qwen35moe` (SSM hybrid) and Qwen4 remain out of scope until their own graphs.
- **ADR-9 \u2014 low-bit formats behind one table region.** IQ4_XS/IQ4_NL join
  IQ2_S/IQ3_XXS/IQ3_S in `iq_tables.rs` (2852-word region appended to weights and
  slots); per-layer types may mix freely inside ERNIE MoE experts and attention.'''
assert old in t; t=t.replace(old,new,1)
wr(p,t)

# ---- REQUIREMENTS ----
p='docs/REQUIREMENTS.md'; t=rd(p)
add='''

**Optimization round 23 (IQ prefill/profile pass + ERNIE-4.5-MoE; see [M6_RESULTS.md](M6_RESULTS.md) \u00a72.27 and [m6_validation.txt](m6_validation.txt) \u00a731).** Part 1: 16\u00d764 word-load IQ GEMMs (`gemm_iq_n64` + specialized IQ3_XXS/IQ3_S/IQ2_S), `gemm_q5k_n64`, `gemm_q8_0_n64`, `gemm_iq4xs_n64`, `gemm_iq4nl_n64`; n64 default for IQ; sequential grouped IQ path fixed (`ty` + slot table); calibrated IQ3_XXS profile (`inf calibrate`, 8 prompts, 47,232 selections, 5 s). 30B IQ3_XXS p2/p8/p16 prefill **785/1367/2106 ms (70.1/158.7/205.6 t/s)**, greedy ids unchanged; 64-gen p2/p8 26.7/28.0 t/s (hits 80.7/64.1 %); same-window llama p2 64-gen 4532 ms + 8307 ms -> 5.65\u00d7/3.52\u00d7 (GPU window ~1.3\u00d7 slower than round 21). Part 2: ERNIE-4.5-21B-A3B-Thinking-UD-IQ3_XXS (8.89 GB, `ernie4_5-moe`): 28 layers (dense layer 0 IQ4_XS, 27 MoE layers 64 experts top-6 + per-layer router bias + shared expert n_ff=3072), tied Q6_K output, NORM RoPE, GQA 20/4, no q/k norm; IQ4_XS/IQ4_NL formats; SentencePiece tokenizer + chat-template startswith/endswith; deterministic greedy prompts match llama token-for-token on token and grouped paths; chat prompt 38 tokens 128-gen 895 ms prefill (42.4 t/s) + 6844 ms (18.7 t/s, 53.5 ms) vs llama 7.21/7.67 t/s (**5.9\u00d7/2.44\u00d7**, ctx 4096 + profile). Limits: decode expert-miss bandwidth-bound; `qwen35moe`, Qwen4 split shards, Muse-Glimmer and other IQ recipes remain deferred; `cargo test --workspace` passes (incl. SPM test).
'''
t=t.rstrip('\n')+add
wr(p,t)

# ---- M4 ----
p='docs/M4_RESULTS.md'; t=rd(p)
if 'Round 23 note' not in t:
    t=t.rstrip('\n')+'''

> **Round 23 note (IQ prefill/profile + ERNIE-4.5-MoE):** 16\u00d764 word-load IQ
> GEMMs + Q5_K/Q8_0 n64 + calibrated IQ3_XXS profile: 30B p2/p8/p16 prefill
> **785/1367/2106 ms (70.1/158.7/205.6 t/s)**, 64-gen p2/p8 26.7/28.0 t/s
> (same-window llama 5.65\u00d7/3.52\u00d7); prefill now at/above Q4_K_M. ERNIE-4.5-21B
> (`ernie4_5-moe`, IQ4_XS/IQ4_NL, SPM) validated: deterministic greedy prompts
> exact vs llama; chat prompt 128-gen 42.4 t/s prefill / 18.7 t/s decode vs
> llama 7.21/7.67 (5.9\u00d7/2.44\u00d7). Local `qwen35moe`/Qwen4 split/Muse still
> deferred. Details in M6_RESULTS \u00a72.27.
'''
    wr(p,t)

# ---- M5 ----
p='docs/M5_RESULTS.md'; t=rd(p)
if 'Round 23 note' not in t:
    t=t.rstrip('\n')+'''

> **Round 23 note (tokenizer/chat-template + ERNIE):** SentencePiece tokenizer
> (`tokenizer.ggml.model=llama`: scores, highest-score bigram merge, byte/user-
> defined tokens, `add_bos_token`, `add_space_prefix`, decode) added with an SPM
> unit test; ERNIE chat templates render via minijinja after rewriting
> `.startswith`/`.endswith` guards to functions. Verified: 38-token ERNIE chat
> prompt ids match llama-tokenize exactly; non-raw `inf run` applies the ERNIE
> template and generates; deterministic raw/chat prompts match llama greedy ids.
> Calibration works for IQ/ERNIE models (`inf calibrate` on 30B IQ3_XXS: 8
> prompts, 47,232 selections, 5 s; ERNIE: 21,222 selections, 9 s).
'''
    wr(p,t)
print('arch/req/m4/m5 patched')
